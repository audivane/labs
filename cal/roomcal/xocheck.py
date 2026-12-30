"""Crossover-region checks for setups whose sub is not a separate design target.

`detect_dip`: look for a deep dip shared across positions in both channels. A declared
in-path sub and a hardware crossover frequency let the design hold boosts around a
suspected cancellation near that crossover. Other layouts get a dip advisory only.

`phase_score`: the measurement UI's phase-knob step: per knob setting, the level and the
ripple of L, R and L+R over 40-200 Hz, and a score that favours the fullest, smoothest
crossover region.

Both are heuristics with the thresholds below; dB are 10 log10 of power.
"""
import numpy as np

DIP_BAND = (40.0, 200.0)     # where the crossover dip is looked for (Hz)
DIP_DEPTH_DB = 6.5           # the weighted average's dip under its 2-octave smoothing
DIP_WIDTH_OCT = 1.0          # at most this wide where it is half as deep (fairly narrow)
DIP_RECOVER_DB = 3.0         # the response comes back up this much on both sides (not a roll-off)
POS_DEPTH_DB = 4.0           # a position "has" the dip: this deep within POS_SEARCH_OCT of it
POS_SEARCH_OCT = 1 / 6
POS_FRAC = 0.7               # weighted share of the positions that have it, in each channel
POS_SPREAD_OCT = 1 / 6       # the positions' dip frequencies agree within this (weighted std)
LR_AGREE_OCT = 1 / 3         # the L and R dips within this of each other
FINE_OCT = 1 / 3             # the response smoothing (fills a room's narrow nulls)
IN_PATH_FINE_OCT = 1 / 4     # preserve a dip close to the declared crossover
BASE_OCT = 2.0               # the reference smoothing the dip is measured against
CAP_MARGIN_OCT = 1 / 6       # the no-boost band: the dip's half-depth edges widened by this


def _smooth_db(f, power, width):
    from . import design as D
    return D.pdb(D.smooth_log(f, power, width))


def _minima(f, db, band):
    return [i for i in np.flatnonzero((f >= band[0]) & (f <= band[1]))
            if 0 < i < len(f) - 1 and db[i] < db[i - 1] and db[i] <= db[i + 1]]


def _shape(f, db, depth, i):
    j = k = i
    while j > 0 and depth[j - 1] >= depth[i] / 2:
        j -= 1
    while k < len(f) - 1 and depth[k + 1] >= depth[i] / 2:
        k += 1
    left = (f >= f[i] / 2) & (f <= f[i])
    right = (f >= f[i]) & (f <= f[i] * 2)
    return f[j], f[k], float(db[left].max() - db[i]), float(db[right].max() - db[i])


def _channel_candidates(f, power, weights, band, compare_pairs, fine_oct):
    avg = np.average(power, axis=0, weights=weights)
    db = _smooth_db(f, avg, fine_oct)
    depth = _smooth_db(f, avg, BASE_OCT) - db
    indices = sorted(_minima(f, db, band), key=lambda i: depth[i], reverse=True)
    if not compare_pairs:
        indices = indices[:1]
    if not indices:
        return [{"f_hz": float(np.sqrt(band[0] * band[1])), "depth_db": 0.0,
                 "width_oct": 0.0, "rise_db": [0.0, 0.0], "positions_frac": 0.0,
                 "f_spread_oct": None, "edges_hz": list(band), "why": ["no local minimum"]}]
    pos_depth = np.array([_smooth_db(f, p, BASE_OCT) - _smooth_db(f, p, fine_oct) for p in power])
    rows = []
    lf = np.log2(f)
    for i in indices:
        lo, hi, left, right = _shape(f, db, depth, i)
        near = np.flatnonzero(np.abs(lf - lf[i]) <= POS_SEARCH_OCT)
        best = pos_depth[:, near].argmax(axis=1)
        has = pos_depth[np.arange(len(weights)), near[best]] >= POS_DEPTH_DB
        share = np.average(has, weights=weights)
        width = np.log2(hi / lo)
        log_f = lf[near[best[has]]]
        w = weights[has]
        spread = float(np.sqrt(np.average((log_f - np.average(log_f, weights=w)) ** 2, weights=w))) if has.any() else None
        fails = []
        if depth[i] < DIP_DEPTH_DB:
            fails.append(f"dip {depth[i]:.1f} dB < {DIP_DEPTH_DB:g}")
        if width > DIP_WIDTH_OCT:
            fails.append(f"dip {width:.2f} oct wide > {DIP_WIDTH_OCT:g}")
        min_recovery = 2.0 if compare_pairs else DIP_RECOVER_DB
        if min(left, right) < min_recovery or max(left, right) < DIP_RECOVER_DB:
            fails.append("insufficient recovery on both sides")
        if share < POS_FRAC:
            fails.append(f"dip at {share:.0%} of the positions < {POS_FRAC:.0%}")
        if spread is not None and spread > POS_SPREAD_OCT:
            fails.append(f"dip frequency spread {spread:.2f} oct > {POS_SPREAD_OCT:.2f}")
        rows.append({"f_hz": float(f[i]), "depth_db": float(depth[i]), "width_oct": float(width),
                     "rise_db": [left, right], "positions_frac": float(share), "f_spread_oct": spread,
                     "edges_hz": [float(lo), float(hi)], "why": fails})
    return rows


def detect_dip(f, Y, weights, band=DIP_BAND, *, in_path=False, crossover_hz=None):
    """Find a common dip. Only a declared in-path sub with a hardware crossover can hold boosts."""
    w = np.asarray(weights, float)
    use = w > 0
    if not use.any():
        raise ValueError("detect_dip: every position has weight 0")
    crossover_hz = crossover_hz if in_path else None
    fine_oct = IN_PATH_FINE_OCT if crossover_hz is not None else FINE_OCT
    if crossover_hz is not None:
        band = (crossover_hz / np.sqrt(2), crossover_hz * np.sqrt(2))
    candidates = {}
    for ch in ("L", "R"):
        values = np.asarray(Y[ch])[use]
        power = np.abs(values) ** 2 if np.iscomplexobj(values) else values
        candidates[ch] = _channel_candidates(f, power, w[use], band, crossover_hz is not None, fine_oct)

    def separation(left, right):
        return abs(np.log2(left["f_hz"] / right["f_hz"]))

    L, R = candidates["L"][0], candidates["R"][0]
    if crossover_hz is not None:
        pairs = [(left, right) for left in candidates["L"] for right in candidates["R"]
                 if not left["why"] and not right["why"] and separation(left, right) <= LR_AGREE_OCT]
        if pairs:
            L, R = min(pairs, key=lambda pair: (
                abs(np.log2(np.sqrt(pair[0]["f_hz"] * pair[1]["f_hz"]) / crossover_hz)),
                -min(pair[0]["positions_frac"], pair[1]["positions_frac"])))
    fails = [f"{ch} {why}" for ch, row in (("L", L), ("R", R)) for why in row["why"]]
    if separation(L, R) > LR_AGREE_OCT:
        fails.append(f"L at {L['f_hz']:.0f} Hz, R at {R['f_hz']:.0f} Hz: dip frequencies differ")
    f0 = np.sqrt(L["f_hz"] * R["f_hz"])
    lo = min(L["edges_hz"][0], R["edges_hz"][0]) * 2 ** -CAP_MARGIN_OCT
    hi = max(L["edges_hz"][1], R["edges_hz"][1]) * 2 ** CAP_MARGIN_OCT
    channels = {}
    for ch, row in (("L", L), ("R", R)):
        channels[ch] = {key: round(value, 3) if isinstance(value, float) else value
                        for key, value in row.items() if key != "why"}
    held = [round(lo, 1), round(hi, 1)] if not fails and crossover_hz is not None else None
    return {"fired": not fails, "f_hz": round(float(f0), 1), "band_hz": held,
            "in_path": in_path, "configured_hz": crossover_hz,
            "search_hz": [round(float(x), 1) for x in band], "channels": channels, "why": fails}


def warning_text(r):
    c = r["channels"]
    text = (f"A {min(c['L']['depth_db'], c['R']['depth_db']):.0f} dB dip near {r['f_hz']:.0f} Hz in both channels "
            f"at most positions ({c['L']['positions_frac']:.0%} L, {c['R']['positions_frac']:.0%} R).")
    held = r.get("band_hz")
    if held and r.get("configured_hz"):
        return (text + " The sub and mains may be cancelling. Check the sub's phase, polarity and distance. "
                f"Automatic boost is held at 0 dB from {held[0]:.0f} to {held[1]:.0f} Hz.")
    return text


def heuristic_text(r):
    lo, hi = r["search_hz"]
    fine_oct = IN_PATH_FINE_OCT if r.get("configured_hz") else FINE_OCT
    recovery = "2 dB on the weaker flank and 3 dB on the stronger" if r.get("configured_hz") else "3 dB on both flanks"
    return (f"The weighted average ({fine_oct:.2g} oct smoothing) dips at least {DIP_DEPTH_DB:g} dB under its "
            f"{BASE_OCT:g}-octave smoothing in {lo:g}-{hi:g} Hz in both channels at the same "
            f"frequency (within {LR_AGREE_OCT:.2g} oct). It is at most {DIP_WIDTH_OCT:g} octave wide at half depth, "
            f"recovers by at least {recovery}, and at least {POS_FRAC:.0%} of the positions have it "
            f"({POS_DEPTH_DB:g} dB, their dip frequencies within {POS_SPREAD_OCT:.2g} oct)")


def no_boost(f, K, r):
    """K (channel -> dB) with every boost in the dip's band (r["band_hz"], 1/6-oct edges)
    held at 0 dB."""
    from . import design as D
    lo, hi = r["band_hz"]
    x = D.xfade(f, lo * 2 ** (-1 / 6), lo) * (1 - D.xfade(f, hi, hi * 2 ** (1 / 6)))
    return {ch: K[ch] - x * np.maximum(K[ch], 0.0) for ch in K}


PHASE_BAND = (40.0, 200.0)
RIPPLE_WEIGHT = 1.0          # score = level - RIPPLE_WEIGHT x ripple (dB), mean over L, R, L+R


PHASE_PRE_S = 0.030          # the window starts this long before the earliest arrival


def band_curve(ir, start, fs=48000, band=PHASE_BAND, n=1 << 16):
    """1/6-octave power-smoothed response (dB) of one IR over band, on a log grid
    (48 points per octave), a 500 ms window from sample `start`."""
    ir = np.asarray(ir, float)
    s = max(0, int(start))
    seg = ir[s: s + int(0.5 * fs)]
    k = len(seg) // 10
    if k > 1:
        seg = seg.copy()
        seg[-k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
    fr = np.fft.rfftfreq(n, 1 / fs)
    P = np.abs(np.fft.rfft(seg, n)) ** 2
    fg = band[0] * 2 ** (np.arange(int(np.log2(band[1] / band[0]) * 48) + 1) / 48)
    lo, hi = fg * 2 ** (-1 / 12), fg * 2 ** (1 / 12)
    c = np.cumsum(np.concatenate([[0.0], P]))
    il, ih = np.searchsorted(fr, lo), np.searchsorted(fr, hi)
    p = (c[np.maximum(ih, il + 1)] - c[il]) / np.maximum(ih - il, 1)
    return fg, 10 * np.log10(np.maximum(p, 1e-30))


def curve_stats(fg, y):
    """level: the mean power over the band (dB); ripple: the std (dB) of the curve about its
    straight-line trend in log f (a tilt is not ripple); dip: the deepest point under that
    trend (dB, Hz)."""
    x = np.log2(fg)
    tr = np.polyval(np.polyfit(x, y, 1), x)
    r = y - tr
    level = float(10 * np.log10(np.mean(10 ** (y / 10))))
    i = int(np.argmin(r))
    return {"level_db": round(level, 2), "ripple_db": round(float(np.std(r)), 2),
            "dip_db": round(float(-r[i]), 1), "dip_hz": round(float(fg[i]), 0)}


def phase_score(irs, fs=48000, earliest=None):
    """irs: {"L": (ir, t0), "R": (ir, t0)} of one knob setting (each main as it plays with the
    sub, or with ir_S added when the sub was measured on its own; t0 the main's arrival,
    samples). earliest: another source's arrival (the sub's, when known). One window for all
    three, from PHASE_PRE_S before the earliest arrival, so a sub that arrives first is in it
    and the sources keep their relative timing. Returns per L, R, L+R the stats, and the
    score: mean over the three of level - RIPPLE_WEIGHT x ripple (dB; L+R level less 6 dB so
    it weighs like one channel)."""
    out = {}
    t_first = min([irs["L"][1], irs["R"][1]] + ([earliest] if earliest is not None else []))
    start = t_first - PHASE_PRE_S * fs
    sets = {"L": irs["L"][0], "R": irs["R"][0], "L+R": np.asarray(irs["L"][0]) + np.asarray(irs["R"][0])}
    for ch, ir in sets.items():
        fg, y = band_curve(ir, start, fs)
        if ch == "L+R":
            y = y - 20 * np.log10(2)
        out[ch] = curve_stats(fg, y)
    score = np.mean([s["level_db"] - RIPPLE_WEIGHT * s["ripple_db"] for s in out.values()])
    return {"stats": out, "score_db": round(float(score), 2)}


def rank(results):
    """results: {setting: phase_score(...)}. Returns {setting: verdict} and the best setting:
    the highest score; a verdict names the gap to the best and a deep dip."""
    if not results:
        return {}, None
    best = max(results, key=lambda k: results[k]["score_db"])
    sb = results[best]["score_db"]
    out = {}
    for k, r in results.items():
        gap = sb - r["score_db"]
        dips = [f"{ch} dip {s['dip_db']:.0f} dB at {s['dip_hz']:.0f} Hz" for ch, s in r["stats"].items()
                if s["dip_db"] >= 6]
        if k == best:
            v = "best: fullest and smoothest"
        elif gap < 1.0:
            v = f"about as good ({gap:.1f} dB under the best)"
        elif gap < 3.0:
            v = f"worse ({gap:.1f} dB under the best)"
        else:
            v = f"poor ({gap:.1f} dB under the best): likely cancelling"
        out[k] = v + ("; " + ", ".join(dips) if dips else "")
    return out, best


def load_run(npz_path, json_path):
    """One `roomcal measure` run as phase_score's input: {"L": (ir, t0), "R": (ir, t0)}, t0
    each main's arrival (samples). A sub measured as its own target (ir_S) is added to each
    main (as if fed the same signal). Returns (irs, fs, note, the sub's arrival or None)."""
    import json
    with open(json_path) as fh:
        meta = json.load(fh)
    z = np.load(npz_path)
    fs = int(meta["cfg"]["fs"])
    pre = int(meta["info"]["ir_pre_samples"])
    s = np.asarray(z["ir_S"], float) if "ir_S" in z.files else None
    irs = {}
    for ch in ("L", "R"):
        ir = np.asarray(z[f"ir_{ch}"], float)
        if s is not None:
            ir = ir + s
        irs[ch] = (ir, pre + meta["targets"][ch]["peak_ms"] * fs / 1e3)
    t_s = pre + meta["targets"]["S"]["peak_ms"] * fs / 1e3 if s is not None and "S" in meta["targets"] else None
    return irs, fs, ("the sub's own run (S) added to each main" if s is not None else ""), t_s


def score_text():
    return (f"score = level - {RIPPLE_WEIGHT:g} x ripple over {PHASE_BAND[0]:g}-{PHASE_BAND[1]:g} Hz, mean of L, R and "
            "L+R (L+R less 6 dB). level: the mean power of the 1/6-octave response; ripple: its standard deviation "
            "(dB) about a straight-line trend in log frequency. Higher is fuller and smoother.")


if __name__ == "__main__":       # python -m roomcal.xocheck RUN.npz RUN.json: the phase score as JSON
    import json
    import sys
    irs, fs, note, t_s = load_run(sys.argv[1], sys.argv[2])
    print(json.dumps({**phase_score(irs, fs, t_s), "note": note}))
