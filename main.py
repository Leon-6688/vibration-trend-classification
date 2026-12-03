"""Vibration trend classifier.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log10 amplitude, stdlib only):
  * strip low inactive ("floor") readings by value clustering, with a
    guard so a long-lived baseline on both sides of a short spike is not
    mistaken for floor;
  * rules A/B for insufficient_data on the active readings (glitches count);
  * flag isolated glitches (a pair of elevated readings is an event);
  * binned model selection (flat / step / hinge / spike) with prefix-sum
    least squares, requiring the confirmed-change counts and spans;
  * hinge vs step decided by a decisive SSE win or a t-test on the
    post-split slope; rise onset by linear extrapolation of the binned
    rise back to the baseline;
  * a tail-only departure is handled by rule C, with transient-decay and
    return-to-earlier-regime checks first.
Deterministic, no network, no reads outside the input directory.
"""
import json
import math
import os
import statistics


def med(a):
    return statistics.median(a)


# ---------- floor stripping ----------
def strip_floor(t, v):
    idx = list(range(len(t)))
    lv = [math.log10(x) for x in v]
    # bounded: real series need only a couple of passes
    for _ in range(12):
        if len(idx) < 4:
            break
        s = sorted((lv[i], i) for i in idx)
        # gaps >= 0.15, lowest first: the bottom gap is the floor boundary.
        # (The largest gap can straddle a real step/spike and then the whole
        # pre-change baseline gets stripped as if it were floor.)
        gaps = [(s[j + 1][0] - s[j][0], j) for j in range(len(s) - 1)]
        gaps = [(g, j) for (g, j) in gaps if g >= 0.15]
        if not gaps:
            break
        stripped = False
        for best_gap, best_j in gaps:
            low = set(i for _, i in s[:best_j + 1])
            high = [i for _, i in s[best_j + 1:]]
            if len(low) < 1 or len(high) < 3:
                continue
            ml = med([lv[i] for i in low])
            mh = med([lv[i] for i in high])
            ratio = 10 ** (ml - mh)
            # run-based interleaving over current idx, in time order
            cur = sorted(idx, key=lambda i: t[i])
            segs = []
            for i in cur:
                l = i in low
                if segs and segs[-1][0] == l:
                    segs[-1] = (l, segs[-1][1] + 1)
                else:
                    segs.append((l, 1))
            merged = []
            for (l, c) in segs:
                if not l and c == 1 and merged and merged[-1][0]:
                    continue  # isolated high reading: ignore as a separator
                if merged and merged[-1][0] == l:
                    merged[-1] = (l, merged[-1][1] + c)  # coalesce runs
                else:
                    merged.append((l, c))
            low_segs = [(k, s_) for k, s_ in enumerate(merged) if s_[0]]
            interleaved = False
            if len(low_segs) >= 2:
                interleaved = True
            elif len(low_segs) == 1:
                k = low_segs[0][0]
                if 0 < k < len(merged) - 1:
                    interleaved = True
            is_floor = ratio <= 0.35 and (interleaved or ratio <= 0.12)
            if is_floor:
                # Guard: if the high group is a short transient (a spike) and
                # the low group is the long-lived baseline on both sides of
                # it, the low group is the baseline, not floor. Do not strip.
                # Spans are interdecile (robust to a stray outlier reading).
                def _span(idxs):
                    ts = sorted(t[i] for i in idxs)
                    if len(ts) < 3:
                        return ts[-1] - ts[0] if len(ts) > 1 else 0.0
                    a = ts[int(0.1 * (len(ts) - 1))]
                    b = ts[int(0.9 * (len(ts) - 1))]
                    return b - a

                lo_span = _span(low)
                hi_span = _span(high)
                if ratio > 0.15 and hi_span < 20.0 and lo_span > 3.0 * hi_span:
                    continue
                idx = high
                stripped = True
                break
        if not stripped:
            break
    keep = set(idx)
    return ([t[i] for i in range(len(t)) if i in keep],
            [v[i] for i in range(len(t)) if i in keep])


# ---------- glitch flagging ----------
def flag_glitches(t, y):
    n = len(y)
    flag = [False] * n
    if n < 5:
        return flag
    diffs = [abs(y[i] - y[i - 1]) for i in range(1, n)]
    sc = med(diffs) / 0.6745 if diffs else 0.05
    thr = max(0.22, 6 * 0.6745 * sc)
    for i in range(1, n - 1):
        # isolated excursion: both immediate neighbours agree with each other
        # but not with this reading (a pair of elevated readings is an event)
        if (abs(y[i] - y[i - 1]) > thr and abs(y[i] - y[i + 1]) > thr
                and abs(y[i - 1] - y[i + 1]) < thr * 0.5):
            flag[i] = True
    return flag


class PS:
    """Prefix sums for O(1) flat / linear SSE over any interval."""

    def __init__(self, t, y):
        n = len(t)
        self.n = n
        self.ct = [0.0] * (n + 1)
        self.cy = [0.0] * (n + 1)
        self.ctt = [0.0] * (n + 1)
        self.cty = [0.0] * (n + 1)
        self.cyy = [0.0] * (n + 1)
        for i in range(n):
            self.ct[i + 1] = self.ct[i] + t[i]
            self.cy[i + 1] = self.cy[i] + y[i]
            self.ctt[i + 1] = self.ctt[i] + t[i] * t[i]
            self.cty[i + 1] = self.cty[i] + t[i] * y[i]
            self.cyy[i + 1] = self.cyy[i] + y[i] * y[i]

    def _s(self, a, b):
        return (self.ct[b] - self.ct[a], self.cy[b] - self.cy[a],
                self.ctt[b] - self.ctt[a], self.cty[b] - self.cty[a],
                self.cyy[b] - self.cyy[a], b - a)

    def sse_flat(self, a, b):
        _, sy, _, _, syy, n = self._s(a, b)
        return max(0.0, syy - sy * sy / n) if n > 0 else 0.0

    def mean(self, a, b):
        _, sy, _, _, _, n = self._s(a, b)
        return sy / n if n else 0.0

    def sse_lin(self, a, b):
        st, sy, stt, sty, syy, n = self._s(a, b)
        if n < 2:
            return 0.0
        den = n * stt - st * st
        if den <= 1e-12:
            return self.sse_flat(a, b)
        sl = (n * sty - st * sy) / den
        ic = (sy - sl * st) / n
        return max(0.0, syy - 2 * ic * sy - 2 * sl * sty + n * ic * ic
                   + 2 * ic * sl * st + sl * sl * stt)

    def slope(self, a, b):
        st, sy, stt, sty, _, n = self._s(a, b)
        if n < 2:
            return 0.0
        den = n * stt - st * st
        return (n * sty - st * sy) / den if den > 1e-12 else 0.0


def make_bins(t, y):
    span = t[-1] - t[0]
    w = min(7.0, max(2.0, span / 15.0))
    bins = {}
    for ti, yi in zip(t, y):
        k = int((ti - t[0]) / w)
        bins.setdefault(k, []).append((ti, yi))
    cs, ms, ns = [], [], []
    for k in sorted(bins):
        pts = bins[k]
        cs.append(med([p[0] for p in pts]))
        ms.append(med([p[1] for p in pts]))
        ns.append(len(pts))
    return cs, ms, ns, w


def onset_from_split(t, t_hi):
    j = next((i for i in range(len(t)) if t[i] >= t_hi - 1e-9), len(t) - 1)
    if j == 0:
        return t[0]
    return (t[j - 1] + t[j]) / 2


def rise_onset(tc, vc):
    """Linear-space extrapolation of the rise back to the baseline value,
    fitted on binned medians after the first sustained exceedance."""
    n = len(tc)
    if n < 8:
        return None
    yc = [math.log10(x) for x in vc]
    bc, bm, bn, w = make_bins(tc, yc)
    vals = [10 ** m for m in bm]
    B = len(bc)
    b0 = med(vals[:max(2, B // 4)])
    e0 = med(vals[-max(2, B // 4):])
    if e0 - b0 < 0.05:
        return None
    lv15 = b0 + 0.15 * (e0 - b0)
    t_gate = None
    for i in range(n - 2):
        ok = True
        for k in range(3):
            seg = vc[max(0, i + k - 2):i + k + 3]
            if len(seg) < 3 or med(seg) <= lv15:
                ok = False
                break
        if ok:
            t_gate = tc[i]
            break
    if t_gate is None:
        return None
    lo_v = b0 + 0.05 * (e0 - b0)
    hi_v = b0 + 0.75 * (e0 - b0)
    pts = [(bc[i], vals[i]) for i in range(B)
           if lo_v <= vals[i] <= hi_v and bc[i] >= t_gate - 10.0]
    if len(pts) < 3:
        return None
    n2 = len(pts)
    st = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    stt = sum(p[0] ** 2 for p in pts)
    sty = sum(p[0] * p[1] for p in pts)
    den = n2 * stt - st * st
    if den <= 1e-12:
        return None
    sl = (n2 * sty - st * sy) / den
    if sl <= 0:
        return None
    ic = (sy - sl * st) / n2
    on = (b0 - ic) / sl
    if on < pts[0][0] - 20.0 or on > pts[-1][0]:
        return None
    return min(max(on, tc[0]), tc[-1])


def select_models(tc, yc, vc, t_full):
    nc = len(tc)
    if nc < 15 or tc[-1] - tc[0] < 14:
        # A/B already decided upstream on the pre-glitch count (glitches count
        # as active readings); here the cleaned data is just too thin to
        # confirm any change.
        return {"label": "no_change", "onset": None,
                "why": "n_clean=%d span=%.1f" % (nc, tc[-1] - tc[0])}
    bc, bm, bn, w = make_bins(tc, yc)
    B = len(bc)
    bps = PS(bc, bm)
    sse_flat_b = bps.sse_flat(0, B)
    cum = [0]
    for c in bn:
        cum.append(cum[-1] + c)

    def ok_split(k):
        # confirmed change: >=6 readings strictly before onset spanning >=10d,
        # >=7 readings at/after onset spanning >=14d (reading-based spans)
        if cum[k] < 6 or cum[B] - cum[k] < 7:
            return False
        r = cum[k]
        if r < 1 or r >= nc:
            return False
        if tc[r - 1] - tc[0] < 10.0:
            return False
        if tc[-1] - tc[r] < 14.0:
            return False
        return True

    best_step = (1e18, -1)
    for k in range(1, B):
        if not ok_split(k):
            continue
        s = bps.sse_flat(0, k) + bps.sse_flat(k, B)
        if s < best_step[0]:
            best_step = (s, k)
    best_hinge = (1e18, -1, 0.0)
    for k in range(1, B):
        if not ok_split(k):
            continue
        s = bps.sse_flat(0, k) + bps.sse_lin(k, B)
        sl = bps.slope(k, B)
        if s < best_hinge[0]:
            best_hinge = (s, k, sl)
    # ---- spike detection on raw data (moving median), SSE on raw data ----
    ps = PS(tc, yc)
    sse_flat_r = ps.sse_flat(0, nc)
    sm = []
    for i in range(nc):
        sm.append(med(yc[max(0, i - 1):i + 2]))
    base_r = med(yc[:max(3, nc // 4)])
    thr_r = base_r + 0.10
    runs = []
    i = 0
    while i < nc:
        if sm[i] > thr_r:
            j = i
            while j < nc and sm[j] > thr_r:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    runs2 = []
    for (a, b) in runs:
        start = a
        for k in range(a + 1, b):
            if tc[k] - tc[k - 1] > 10.0:
                runs2.append((start, k))
                start = k
        runs2.append((start, b))
    spike = None  # (ratio, k1, k2, sse)
    for (k1, k2) in runs2:
        if k1 < 6 or k2 - k1 < 2:
            continue
        if nc - k2 < 3:
            continue
        if (tc[k2 - 1] - tc[k1]) < 2.0 and (k2 - k1) < 4:
            # allow a short, very tall elevation (sparse sampling)
            if med(yc[k1:k2]) - base_r < 0.25:
                continue
        peak = med(yc[k1:k2])
        post = med(yc[k2:])
        if peak - post < 0.065 or peak - base_r < 0.065:
            continue
        if tc[-1] - tc[k1] < 14.0:
            continue  # unconfirmed: too little post-onset span
        s = ps.sse_flat(0, k1) + ps.sse_flat(k1, k2) + ps.sse_flat(k2, nc)
        ratio = s / sse_flat_r if sse_flat_r > 0 else 1.0
        if spike is None or ratio < spike[0]:
            spike = (ratio, k1, k2, s)
    IMP = 0.80
    MIN_D = 0.065
    cands = []  # (kind, ratio, k)
    if best_step[1] >= 0:
        d = bps.mean(best_step[1], B) - bps.mean(0, best_step[1])
        r = best_step[0] / sse_flat_b if sse_flat_b > 0 else 1.0
        if r < IMP and d >= MIN_D:
            cands.append(("step", r, best_step[1]))
    if best_hinge[1] >= 0:
        d = bps.mean(B - 2, B) - bps.mean(0, best_hinge[1])
        r = best_hinge[0] / sse_flat_b if sse_flat_b > 0 else 1.0
        if r < IMP and best_hinge[2] > 0 and d >= MIN_D:
            cands.append(("hinge", r, best_hinge[1]))
    if spike is not None and spike[0] < IMP:
        cands.append(("spike", spike[0], spike[1]))
    # validate step: the change must actually start at the split
    valid = []
    for (ckind, cr, ck) in cands:
        if ckind == "step":
            pre_lv = bps.mean(0, ck)
            d = bps.mean(ck, B) - pre_lv
            post_first = med(bm[ck:ck + max(1, (B - ck) // 2)])
            if post_first - pre_lv < 0.5 * d:
                continue
        valid.append((ckind, cr, ck))
    cands = valid
    if not cands:
        return {"label": "no_change", "onset": None, "why": "no model beats flat"}
    cands.sort(key=lambda c: c[1])
    kind, ratio, k = cands[0]
    # hinge vs step: a decisive SSE win settles it, else a t-test on the
    # post-split slope (raw data, from the step split)
    if kind in ("step", "hinge") and best_step[1] >= 0:
        if best_hinge[0] < 0.5 * best_step[0]:
            kind = "hinge"
        else:
            cand_s = [kk for kk in range(6, nc - 6)]
            bk_s = min(cand_s, key=lambda kk: ps.sse_flat(0, kk) + ps.sse_flat(kk, nc))
            t0 = tc[bk_s]
            t1 = tc[-1]
            cut = t0 + 0.2 * (t1 - t0)
            post = [(tc[i], yc[i]) for i in range(nc) if tc[i] >= cut]
            if len(post) >= 4:
                m = len(post)
                mt = sum(p[0] for p in post) / m
                my = sum(p[1] for p in post) / m
                sxx = sum((p[0] - mt) ** 2 for p in post)
                sxy = sum((p[0] - mt) * (p[1] - my) for p in post)
                if sxx > 1e-9:
                    sl = sxy / sxx
                    sse = sum((p[1] - my - sl * (p[0] - mt)) ** 2 for p in post)
                    sig2 = sse / max(1, m - 2)
                    se = math.sqrt(sig2 / sxx) if sig2 > 0 else 0.0
                    tstat = sl / se if se > 0 else 0.0
                    # total rise implied over the post span (guards against
                    # AR wander looking like a slope after a small step)
                    tot_rise = sl * (t1 - cut)
                    if sl > 0 and tstat > 2.0 and tot_rise >= 0.05:
                        kind = "hinge"
                    else:
                        kind = "step"
                        k = best_step[1]
            else:
                kind = "step"
                k = best_step[1]
    if kind == "step" and len(list(range(k, B))) >= 3:
        # spike masquerading as step: post starts high then falls back near pre
        post_bins = list(range(k, B))
        pre_lv = bps.mean(0, k)
        pf = med(bm[post_bins[0]:post_bins[0] + 2])
        pl = med(bm[post_bins[-2]:])
        if pf - pl >= 0.10 and abs(pl - pre_lv) <= 0.08 and pf - pre_lv >= 0.10:
            kind = "spike"
            spike = (ratio, k, min(B, k + 2))
    if kind in ("step", "hinge"):
        tau = bc[k] if k < B else bc[-1]
        lo_t, hi_t = tau - 1.5 * w, tau + 1.5 * w
        cand_k = [kk for kk in range(6, nc - 6) if lo_t <= tc[kk] <= hi_t]
        if not cand_k:
            cand_k = [kk for kk in range(6, nc - 6)]
        if kind == "step":
            bk = min(cand_k, key=lambda kk: ps.sse_flat(0, kk) + ps.sse_flat(kk, nc))
        else:
            bk = min(cand_k, key=lambda kk: ps.sse_flat(0, kk) + ps.sse_lin(kk, nc))
        on = onset_from_split(t_full, tc[bk])
        if kind == "hinge":
            on2 = rise_onset(tc, vc)
            if on2 is not None:
                on = on2
            return {"label": "sustained_rise", "onset": on, "k": bk}
        return {"label": "step_stable", "onset": on, "k": bk}
    # spike
    _, k1, k2, _ = spike
    tau = tc[k1]
    lo_t, hi_t = tau - 1.5 * w, tau + 1.5 * w
    cand_k = [kk for kk in range(6, nc - 6) if lo_t <= tc[kk] <= hi_t]
    if cand_k:
        bk1 = min(cand_k, key=lambda kk: ps.sse_flat(0, kk) + ps.sse_flat(kk, k2) + ps.sse_flat(k2, nc))
    else:
        bk1 = k1
    on = onset_from_split(t_full, tc[bk1])
    seg = yc[bk1:k2] if k2 > bk1 else []
    if seg:
        peak = max(seg)
        last = med(seg[-3:])
        # decay fraction in linear space
        base_v = 10 ** base_r
        frac = (10 ** last - base_v) / (10 ** peak - base_v) if 10 ** peak > base_v else 1.0
        if frac < 0.35 and (tc[min(k2, nc) - 1] - tc[bk1]) < 3.0:
            return {"label": "no_change", "onset": None, "why": "transient decay"}
    return {"label": "spike_recovery", "onset": on, "k1": bk1, "k2": k2}


def classify(t0, v0):
    t, v = strip_floor(t0, v0)
    n = len(t)
    if n < 15:
        return ("insufficient_data", None, {"why": "A n_active=%d" % n})
    if t[-1] - t[0] < 14:
        return ("insufficient_data", None, {"why": "B span=%.1f" % (t[-1] - t[0])})
    y = [math.log10(x) for x in v]
    gl = flag_glitches(t, y)
    tc = [t[i] for i in range(n) if not gl[i]]
    yc = [y[i] for i in range(n) if not gl[i]]
    vc = [v[i] for i in range(n) if not gl[i]]
    nc = len(tc)
    MIN_D = 0.065
    # ---- tail departure? elevated readings at the very end ----
    pre = med(yc[:max(3, nc - 5)])
    j = nc - 1
    while j >= 0 and yc[j] - pre >= MIN_D:
        j -= 1
    tail_len = nc - 1 - j
    tail_dep = False
    tail_on = None
    tail_start = None
    if 2 <= tail_len <= 5:
        run = yc[j + 1:]
        if med(run) - pre >= 0.07:
            tail_dep = True
            tail_on = onset_from_split(t, tc[j + 1])
            tail_start = j + 1
    elif tail_len <= 1:
        # last reading(s) decayed, but earlier tail readings are elevated
        # (use a 7-day window: a dense tail can pack many readings into
        # the last few, hiding the elevated ones from a count-based window)
        e2 = [i for i in range(nc)
              if tc[i] >= tc[-1] - 7.0 and yc[i] - pre >= MIN_D]
        if len(e2) >= 2:
            # the run must not extend beyond the last 5 readings
            jj = e2[0] - 1
            while jj >= 0 and yc[jj] - pre >= MIN_D:
                jj -= 1
            if e2[0] - 1 - jj <= 0:
                tail_dep = True
                tail_on = onset_from_split(t, tc[e2[0]])
                tail_len = e2[-1] - e2[0] + 1
                tail_start = e2[0]
    if tail_dep:
        # an earlier confirmed change takes precedence: search the bulk
        # (everything strictly before the tail departure, not just the
        # last few readings, so the tail event itself is not in the bulk)
        bi = [i for i in range(nc) if tc[i] < tail_on]
        if len(bi) > 20:
            btc = [tc[i] for i in bi]
            byc = [yc[i] for i in bi]
            bvc = [vc[i] for i in bi]
            res = select_models(btc, byc, bvc, t)
            if res["label"] in ("sustained_rise", "step_stable", "spike_recovery"):
                return (res["label"], res["onset"], res)
        # transient? last reading decayed toward baseline (linear fraction)
        # peak is over the whole tail departure, not just the last readings
        peak = max(yc[tail_start:]) if tail_start is not None else max(yc[nc - 5:])
        last = yc[-1]
        base_v = 10 ** pre
        frac = (10 ** last - base_v) / (10 ** peak - base_v) if 10 ** peak > base_v else 1.0
        if frac < 0.4:
            return ("no_change", None, {"why": "tail transient decay"})
        # return to an earlier high regime?
        early = med(yc[:max(3, nc // 4)])
        if abs(med(yc[j + 1:]) - early) < 0.05:
            return ("no_change", None, {"why": "tail return to earlier regime"})
        if t[-1] - tail_on < 7:
            return ("insufficient_data", None,
                    {"why": "C tail_len=%d tail=%.1f" % (tail_len, t[-1] - tail_on)})
        return ("step_stable", tail_on, {"why": "tail change, time>=7"})
    # no tail departure: full-data model selection
    res = select_models(tc, yc, vc, t)
    return (res["label"], res["onset"], res)


# ---------- I/O ----------
def solve_one(data):
    ts = data.get("timestamps", [])
    vs = data.get("values", [])
    m = min(len(ts), len(vs))
    pairs = []
    for i in range(m):
        try:
            tt = float(ts[i])
            vv = float(vs[i])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(tt) and math.isfinite(vv)):
            continue
        if vv <= 0:
            vv = 1e-9
        pairs.append((tt, vv))
    pairs.sort(key=lambda p: p[0])
    if len(pairs) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    label, onset, _info = classify(t, v)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset):
            onset = (t[0] + t[-1]) / 2.0
        onset = min(max(onset, t[0]), t[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.read())
        except (OSError, ValueError):
            data = {}
        out = solve_one(data if isinstance(data, dict) else {})
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
