"""Modal equalization from common poles (`--modal-eq`).

A room mode is a pole pair of the room's transfer function, the same at every position and
for every source: only the zeros (where a position sits in the mode's pattern, how a
speaker drives it) move. So the poles are estimated once from all the positions' IRs
together, and a long-ringing mode is corrected by a minimum-phase pole-zero section

    C(z) = (1 - p z^-1)(1 - p* z^-1) / ((1 - q z^-1)(1 - q* z^-1)),  |q| < |p|, arg q = arg p

whose zeros cancel the measured pole pair p and whose poles q put back the same mode with a
shorter decay (the target T60). The section only cuts (|C| <= 1, to +0.002 dB near
Nyquist), most at the mode, by about T60_measured / T60_new; a max-cut knob limits that.
In the design (`design3.design`) the sections go into each channel's path first and the
magnitude correction is then computed on what they leave, so the target, the boost caps and
the filter peak cap apply as before; `--ring-cut` keeps only its tail part with them.

Pole estimation: a multi-signal matrix pencil (ESPRIT with the Hankel matrices of all the
signals stacked, so one shift-invariant subspace, one set of poles, per-signal amplitudes)
in zoomed bands: each band of the IRs is moved to 0 Hz and decimated (a smooth FFT mask),
so a few poles per band suffice, and only the free decay is fitted (from just after the
direct sound to where it meets the noise floor). Why a pencil rather than iterative fits
(Steiglitz-McBride, common-pole LS): it is closed form (no start values, no convergence),
uses all the positions at once, and the free decay is exactly its model. A pole is
corrected only where both halves of the positions find it, it carries a good part of the
decay energy at the median position, and a noise-compensated narrow-band Schroeder decay
agrees that it rings long (a stationary hum is a pole too, but with no decay).
"""
import os
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.signal import butter, sosfilt

from .design import _pool

FS = 48000
LN1000 = np.log(1000.0)          # T60 = ln(1000) / sigma for an envelope e^(-sigma t)


@dataclass
class ModalParams:
    band: tuple = (30.0, 300.0)   # modes corrected here (Hz)
    t60: float = 0.0              # target decay (s); 0: the room's own bass T60 (from the data)
    max_cut_db: float = 10.0      # deepest cut of one section (at its mode)
    margin: float = 1.25          # correct a mode ringing longer than margin x the target
    min_share: float = 0.15       # its share of the band's decay energy, median over a channel's positions
    rt_oct: float = 1 / 6         # Schroeder T20 bandwidth (decay checks and the report)



def t20(y, t0, lo, hi, fs=FS, span=1.4, noise_from=1.0):
    """Narrow-band Schroeder decay time (s, T60 by a line through -5..-25 dB; -5..-20 when
    the noise allows no more) of IR y from index t0, band lo..hi Hz. The IR is filtered
    backwards in time (Jacobsen-Rindel), so the filter's own ringing lands before the
    arrival instead of lengthening the decay. The noise (its mean level from noise_from s
    after the arrival) is subtracted and the integration stops where the decay meets it
    (5 dB above), so a noise floor or a hum doesn't read as a long decay. nan where the
    decay is less than 25 dB above the noise."""
    sos = butter(2, (lo, hi), "bandpass", fs=fs, output="sos")
    k = int(round(t0))
    seg = y[max(k - int(0.02 * fs), 0):k + int(span * fs)]
    e = sosfilt(sos, seg[::-1])[::-1] ** 2
    nk = int(0.01 * fs)
    sm = np.convolve(e, np.ones(nk) / nk, mode="same")
    i0 = int(np.argmax(sm))                      # from the band's own peak
    n0 = min(k - max(k - int(0.02 * fs), 0) + int(noise_from * fs), len(e) - nk)
    noise = float(np.mean(e[n0:]))
    if sm[i0] < noise * 10 ** 2.5:
        return np.nan
    below = np.nonzero(sm[i0:] < noise * 10 ** 0.5)[0]
    ic = i0 + (int(below[0]) if len(below) else len(e) - i0)
    c = np.cumsum(np.maximum(e[i0:ic] - noise, 0.0)[::-1])[::-1]
    if len(c) < 2 or c[0] <= 0:
        return np.nan
    s = 10 * np.log10(np.maximum(c / c[0], 1e-30))
    lo_db = -25.0 if s[-1] <= -25.0 else -20.0
    i5 = int(np.argmax(s <= -5.0))
    i2 = int(np.argmax(s <= lo_db))
    if s[-1] > lo_db or i2 <= i5 + 2:
        return np.nan
    j = np.arange(i5, i2 + 1)
    k1 = np.polyfit(j / fs, s[i5:i2 + 1], 1)[0]  # dB/s
    return float(-60.0 / k1) if k1 < 0 else np.nan


def t20_median(irs, arrivals, f0, oct_w, fs=FS, pool=None):
    lo, hi = f0 * 2 ** (-oct_w / 2), f0 * 2 ** (oct_w / 2)
    if pool is None:
        v = [t20(y, t0, lo, hi, fs) for y, t0 in zip(irs, arrivals)]
    else:
        v = list(pool.map(partial(t20, lo=lo, hi=hi, fs=fs), irs, arrivals))
    return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan


def room_t60(irs, arrivals, lo=40.0, hi=300.0, fs=FS, pool=None):
    """The room's typical bass decay: the median over 1/3-octave bands lo..hi of each band's
    median T20 over the signals (modes stand out in a few bands; the median of the bands is
    the room's)."""
    fc = 1000.0 * 2.0 ** (np.arange(-15, 1) / 3)
    fc = fc[(fc >= lo) & (fc <= hi)]
    v = [t20_median(irs, arrivals, c, 1 / 3, fs, pool) for c in fc]
    return float(np.nanmedian(v)), dict(zip(np.round(fc, 1).tolist(), np.round(v, 3).tolist()))



def _zoom(y, t0, fc, half_oct, fs=FS, pre_s=0.03, span=1.45):
    """Band fc * 2^(+-half_oct) of IR y (from t0 - pre_s), moved to 0 Hz and decimated: the
    complex signal, its rate and the frequency the 0 Hz stands for. The mask is flat over
    the inner 2/3 of the band (in log f) with raised-cosine edges."""
    k = int(round(t0))
    a = max(k - int(pre_s * fs), 0)
    x = y[a:k + int(span * fs)]
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    X = np.fft.rfft(x, n)
    fl = np.fft.rfftfreq(n, 1 / fs)
    lo, hi = fc * 2 ** -half_oct, fc * 2 ** half_oct
    il, ih = fc * 2 ** (-half_oct / 3), fc * 2 ** (half_oct / 3)
    m = np.zeros(len(fl))
    up = (fl > lo) & (fl < il)
    m[up] = 0.5 - 0.5 * np.cos(np.pi * np.log(fl[up] / lo) / np.log(il / lo))
    m[(fl >= il) & (fl <= ih)] = 1.0
    dn = (fl > ih) & (fl < hi)
    m[dn] = 0.5 + 0.5 * np.cos(np.pi * np.log(fl[dn] / ih) / np.log(hi / ih))
    R = 1 << int(np.floor(np.log2(fs / (8.0 * (hi - lo)))))   # 4x oversampled
    nd = n // R
    kc = int(round(fc * n / fs))
    idx = np.nonzero(m)[0]
    Z = np.zeros(nd, complex)
    Z[(idx - kc) % nd] = X[idx] * m[idx]
    z = np.fft.ifft(Z) * (nd / n) * 2       # the analytic band signal, decimated by R
    return z, fs / R, kc * fs / n, (k - a) / R


def _pencil(sigs, order_db=35.0, max_order=None):
    """Multi-signal matrix pencil: poles (z-plane, at the signals' rate) common to the
    signals (complex, equal length). The pencil length is half the length; the model order
    is the number of singular values within order_db of the largest."""
    N = len(sigs[0])
    L = N // 2
    H = np.concatenate([np.lib.stride_tricks.sliding_window_view(s, L + 1) for s in sigs])
    _, sv, Vh = np.linalg.svd(H, full_matrices=False)
    M = int(np.sum(sv > sv[0] * 10 ** (-order_db / 20)))
    M = max(1, min(M, max_order or L - 1, L - 1))
    V = Vh[:M].T                 # rows of H (and of Vh) span the Vandermonde rows [1, z, z^2, ...]
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    return z


def _amps(sigs, z):
    """Least-squares amplitudes of each signal on the poles z: [signal, pole]."""
    n = np.arange(len(sigs[0]))
    Vm = z[None, :] ** n[:, None]
    A, *_ = np.linalg.lstsq(Vm, np.array(sigs).T, rcond=None)
    return A.T, Vm


def band_poles(irs, arrivals, weights, fc, half_oct=1 / 3, keep_oct=1 / 12, fs=FS,
               start_s=None, order_db=30.0, groups=None):
    """Poles common to the IRs in the band around fc: a list of dicts (f Hz, sigma 1/s,
    t60 s, shares: each signal's part of its fitted decay energy on this pole, halves:
    whether each of `groups` (index lists; default odd and even signals) alone finds it too,
    fit_s: the fitted span re the arrival). Only poles within keep_oct of fc are returned
    (the bands overlap). The fit runs from start_s after the arrival (default: when the
    band mask's own spread of the direct sound is over) to where the decay meets the floor
    (the pooled envelope within 10 dB of its level 1.05-1.35 s after the arrival)."""
    zs = [_zoom(y, t0, fc, half_oct, fs) for y, t0 in zip(irs, arrivals)]
    fsd, f_shift, i0 = zs[0][1], zs[0][2], zs[0][3]
    bw = fc * (2 ** half_oct - 2 ** (-half_oct / 3))      # edge width (Hz): the mask's time spread
    if start_s is None:
        start_s = max(0.03, 0.5 / bw)
    a = int(np.ceil(i0 + start_s * fsd))
    env = np.sum([w * np.abs(z[0]) ** 2 for z, w in zip(zs, weights)], axis=0)
    nk = max(1, int(0.05 * fsd))
    sm = np.convolve(env, np.ones(nk) / nk, mode="same")
    lim = min(int(i0 + 1.35 * fsd), len(sm))
    f0i = int(i0 + 1.05 * fsd)
    floor = float(np.mean(env[f0i:lim])) if lim > f0i else float(np.min(sm))
    above = np.nonzero(sm[a:lim] > floor * 10.0)[0]
    b = a + (above[-1] + 1 if len(above) else 0)
    if b - a < 12:
        return []
    sigs = [np.sqrt(w) * z[0][a:b] / (np.sqrt(np.mean(np.abs(z[0][a:b]) ** 2)) + 1e-30)
            for z, w in zip(zs, weights)]

    def to_hz(z):
        s = np.log(z) * fsd
        return f_shift + s.imag / (2 * np.pi), -s.real

    zall = _pencil(sigs, order_db)
    fz, sg = to_hz(zall)
    A, Vm = _amps(sigs, zall)
    e = np.abs(A) ** 2 * np.sum(np.abs(Vm) ** 2, axis=0)[None, :]     # energy per pole
    shares = e / (e.sum(1, keepdims=True) + 1e-30)
    if groups is None:
        groups = [np.arange(0, len(sigs), 2), np.arange(1, len(sigs), 2)]
    halves = [to_hz(_pencil([sigs[i] for i in g], order_db)) for g in groups]
    out = []
    for k in range(len(zall)):
        if not (abs(np.log2(max(fz[k], 1e-3) / fc)) <= keep_oct) or sg[k] <= 0:
            continue
        ok = True
        for fh, sh in halves:
            j = int(np.argmin(np.abs(fh - fz[k])))
            tol_f = max(0.3, 0.25 * sg[k] / np.pi)      # a quarter of the mode's -3 dB bandwidth
            if abs(fh[j] - fz[k]) > tol_f or not (0.7 < sh[j] / sg[k] < 1.4):
                ok = False
        out.append({"f": float(fz[k]), "sigma": float(sg[k]), "t60": float(LN1000 / sg[k]),
                    "shares": shares[:, k], "halves": ok,
                    "fit_s": (round((a - i0) / fsd, 3), round((b - i0) / fsd, 3))})
    return out


def common_poles(irs, arrivals, weights, band, fs=FS, step_oct=1 / 6, pool=None, groups=None):
    """band_poles over bands step_oct apart covering `band` (each keeps its central step)."""
    n = int(np.ceil(np.log2(band[1] / band[0]) / step_oct)) + 1
    fcs = band[0] * 2 ** (step_oct * np.arange(n))
    job = partial(band_poles, irs, arrivals, weights, keep_oct=step_oct / 2, fs=fs, groups=groups)
    res = list(pool.map(job, fcs)) if pool is not None else [job(c) for c in fcs]
    out = [q for r in res for q in r if band[0] <= q["f"] <= band[1]]
    return sorted(out, key=lambda q: q["f"])



def section(f, f0, sig_old, sig_new, fs=FS):
    """Complex response at f (Hz) of the section that moves the pole pair at f0 Hz from
    damping sig_old to sig_new (1/s): zeros on the old poles, poles at the new. Minimum
    phase; |C| < 1 everywhere for sig_new > sig_old (deepest at f0, ~ sig_old / sig_new)."""
    w0 = 2 * np.pi * f0 / fs
    p = np.exp(-sig_old / fs + 1j * w0)
    q = np.exp(-sig_new / fs + 1j * w0)
    zi = np.exp(-2j * np.pi * np.asarray(f, float) / fs)
    num = (1 - p * zi) * (1 - np.conj(p) * zi)
    den = (1 - q * zi) * (1 - np.conj(q) * zi)
    return num / den


def response(f, sections, fs=FS):
    """The product of the sections [(f0, sig_old, sig_new), ...] at f (1 for none)."""
    H = np.ones(len(np.atleast_1d(f)), complex)
    for f0, so, sn in sections:
        H = H * section(f, f0, so, sn, fs)
    return H


def plan(irs, arrivals, weights, mp, common_below, fs=FS, log=None):
    """The sections per channel. irs/arrivals: {ch: [per position]} (each channel's full
    path, crossover and sub alignment in, no correction); weights per position.

    Poles come from all the channels' IRs together (a room's poles are everyone's). A pole
    is corrected where it is found by both halves of the positions, carries at least
    min_share of the decay energy at the median position, and rings longer than margin x
    the target both by its own damping and by the channel's narrow-band Schroeder decay
    at it (median over positions); a pole ringing > 3 s is a stationary tone (hum), not a
    mode. Below common_below (Hz: where one correction serves both channels, the bass
    being the sub's) the decision is taken on both channels' IRs and the section goes on
    both, so the bass stays mono; above it per channel. The section's zeros sit at the
    shorter of the two decay estimates (a zero less damped than the true pole would cut
    deeper than the mode), its poles at the target decay, limited to max_cut_db at f0.
    Returns ({ch: [(f0, sig_old, sig_new)]}, info)."""
    log = log or (lambda m: None)
    chans = list(irs)
    npos = len(weights)
    pool = _pool()
    A = [y for ch in chans for y in irs[ch]]
    T = [t for ch in chans for t in arrivals[ch]]
    W = np.concatenate([np.asarray(weights, float)] * len(chans))
    if npos < 4:            # too few positions to tell common poles from one spot's
        if log:
            log(f"  modal eq: {npos} position(s), at least 4 needed; skipped")
        return {ch: [] for ch in chans}, None
    if mp.t60 > 0:
        target, bands = float(mp.t60), {}
    else:   # the room's bass decay over a fixed reference band, whatever band is corrected
        target, bands = room_t60(A, T, 40.0, 300.0, fs, pool)
        if not np.isfinite(target):
            if log:
                log("  modal eq: no finite bass decay in the data (noise?); skipped")
            return {ch: [] for ch in chans}, None
    thr = mp.margin * target
    pos_idx = np.arange(npos)
    groups = [np.concatenate([c * npos + pos_idx[0::2] for c in range(len(chans))]),
              np.concatenate([c * npos + pos_idx[1::2] for c in range(len(chans))])]
    poles = common_poles(A, T, W, mp.band, fs, pool=pool, groups=groups)
    sec = {ch: [] for ch in chans}
    found = []
    for q in poles:
        if not q["halves"] or q["t60"] <= thr or q["t60"] > 3.0:
            continue
        rows = []
        for c, ch in enumerate(chans):
            share = float(np.median(q["shares"][c * npos:(c + 1) * npos]))
            if share < mp.min_share:
                rows.append({"f": round(q["f"], 2), "channels": ch, "t60_pole": round(q["t60"], 3), "t20": None,
                             "share": round(share, 3), "target": round(target, 3), "applied": False})
                continue
            rt = t20_median(irs[ch], arrivals[ch], q["f"], mp.rt_oct, fs, pool)
            row = {"f": round(q["f"], 2), "channels": ch, "t60_pole": round(q["t60"], 3),
                   "t20": round(rt, 3) if np.isfinite(rt) else None, "share": round(share, 3),
                   "target": round(target, 3), "applied": False}
            if np.isfinite(rt) and rt > thr:
                t_old = min(q["t60"], rt)
                so = LN1000 / t_old
                sn = min(LN1000 / target, so * 10 ** (mp.max_cut_db / 20))
                if sn > so * 1.05:
                    row.update(applied=True, t60_from=round(t_old, 3), t60_to=round(float(LN1000 / sn), 3),
                               cut_db=round(float(-20 * np.log10(abs(section([q["f"]], q["f"], so, sn, fs)[0]))), 2),
                               _sec=(q["f"], so, sn))
            rows.append(row)
        if q["f"] < common_below and any(r["applied"] for r in rows):
            # one correction for both channels here: the section of the channel it suits best
            best = max((r for r in rows if r["applied"]), key=lambda r: r["share"])
            for c in chans:
                sec[c].append(best["_sec"])
            best = {**best, "channels": "+".join(chans), "from": best["channels"]}
            rows = [best]
        else:
            for r in rows:
                if r["applied"]:
                    sec[r["channels"]].append(r["_sec"])
        for r in rows:
            r.pop("_sec", None)
        found.extend(rows)
    for r in found:
        if r["applied"]:
            log(f"  modal eq {r['channels']} {r['f']:.1f} Hz: rings {r['t60_from']:.2f} s (pole {r['t60_pole']:.2f}, "
                f"T20 {r['t20']:.2f}) -> {r['t60_to']:.2f} s, -{r['cut_db']:.1f} dB at the mode")
    log(f"  modal eq: target T60 {target:.2f} s{' (the room, from the data)' if not mp.t60 else ''}, "
        f"{sum(r['applied'] for r in found)} sections, {len(poles)} poles estimated in {mp.band[0]:g}-{mp.band[1]:g} Hz")
    info = {"target_t60": round(target, 3), "room_t60_bands": bands, "threshold_t60": round(thr, 3),
            "modes": found, "sections": {ch: [list(map(float, s)) for s in sec[ch]] for ch in chans},
            "poles": [{"f": round(q["f"], 2), "t60": round(q["t60"], 3), "halves": q["halves"],
                       "share": round(float(np.median(q["shares"])), 3), "fit_s": q["fit_s"]} for q in poles]}
    return sec, info



def decay_table(f0s, states, oct_w=1 / 6, fs=FS):
    """Narrow-band T20 (median over positions) at each f0 per state: states is
    {name: {ch: ([IR], [arrival])}}. Returns {name: {ch: [T20 per f0]}}."""
    pool = _pool()
    return {name: {ch: [t20_median(y, t, f0, oct_w, fs, pool) for f0 in f0s] for ch, (y, t) in st.items()}
            for name, st in states.items()}


def decay_spectra(y, t0, times_ms, f, win_ms=300.0, fs=FS):
    """Cumulative spectral decay of IR y from arrival t0: at each start time the level (dB)
    on f of the IR from there, windowed by a half-Hann of win_ms (30 ms fade-in)."""
    out = []
    n = 1 << 16
    fr = np.fft.rfftfreq(n, 1 / fs)
    L = int(win_ms * fs / 1e3)
    w = np.hanning(2 * L)[L:]
    r = int(0.03 * fs)
    w[:r] *= np.hanning(2 * r)[:r]
    for t in times_ms:
        k = int(round(t0 + t * fs / 1e3))
        seg = y[k:k + L]
        X = np.abs(np.fft.rfft(seg * w[:len(seg)], n))
        out.append(20 * np.log10(np.interp(f, fr, X) + 1e-12))
    return np.array(out)


def plots(rep, table, f0s, rows, target, wf, plt, fmt_axis, FF):
    """06-modal-decay.png: T20 at each mode per state and channel; 07-modal-decay-p01.png:
    the centre position's cumulative spectral decay before/after."""
    names = list(table)
    chans = list(table[names[0]])
    fig, ax = plt.subplots(len(chans), 1, figsize=(13, 4.2 * len(chans)), squeeze=False)
    x = np.arange(len(f0s))
    wbar = 0.8 / len(names)
    for a, ch in zip(ax[:, 0], chans):
        for i, nme in enumerate(names):
            a.bar(x + (i - (len(names) - 1) / 2) * wbar, table[nme][ch], wbar, label=nme)
        a.axhline(target, color="k", ls="--", lw=1, label=f"target {target:.2f} s")
        a.set_xticks(x)
        a.set_xticklabels([f"{f:.0f} Hz" + ("*" if any(r["f"] == round(f, 2) and r["applied"] and ch in r["channels"]
                                                         for r in rows) else "") for f in f0s], fontsize=8)
        a.set_ylabel("T20 (s)")
        a.set_title(f"{ch}: narrow-band decay (Schroeder T20, 1/6 oct, noise-compensated) at the modes, median over "
                    "positions (* corrected on this channel)")
        a.grid(alpha=0.25, axis="y")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "06-modal-decay.png"), dpi=90)
    plt.close(fig)

    f, times, spec = wf["f"], wf["times_ms"], wf["spectra"]   # spectra: {state: {ch: [t, f]}}
    st = list(spec)
    fig, ax = plt.subplots(len(chans), len(st), figsize=(7 * len(st), 4.6 * len(chans)), squeeze=False, sharey=True)
    cmap = plt.get_cmap("viridis")
    for i, ch in enumerate(chans):
        ref = np.max(spec[st[0]][ch][0])
        for j, s in enumerate(st):
            a = ax[i, j]
            for k, t in enumerate(times):
                a.plot(f, spec[s][ch][k] - ref, color=cmap(k / max(1, len(times) - 1)), lw=1.1, label=f"{t:g} ms")
            a.set_title(f"{wf['position']} {ch}, {s}: level from t onwards (300 ms window)")
            a.set_ylim(-60, 8)
            a.set_ylabel("dB")
            fmt_axis(a, 20, 300, FF)
            a.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "07-modal-decay-p01.png"), dpi=90)
    plt.close(fig)


def report_lines(m):
    """The design report's modal eq part (Markdown lines) from design.json's "modal_eq"."""
    L = []
    L.append(f"Modal eq: target T60 {m['target_t60']:.2f} s, modes ringing longer than {m['threshold_t60']:.2f} s "
             "corrected (zeros on the measured poles, poles at the target):\n")
    L.append("| mode (Hz) | channels | T60 pole / T20 (s) | corrected | cut at the mode (dB) |\n|---|---|---|---|---|")
    for x in m["modes"]:
        L.append(f"| {x['f']:.1f} | {x['channels']} | {x['t60_pole']:.2f} / {x['t20'] if x['t20'] is not None else '-'} | "
                 + (f"{x['t60_from']:.2f} -> {x['t60_to']:.2f} s | {x['cut_db']:.1f} |" if x["applied"] else "no | |"))
    dd = m["decay"]
    L.append(f"\nT20 at the modes (1/6 oct, median over positions, `{dd['variant']}`; `06-modal-decay.png`):\n")
    L.append("| state | ch | " + " | ".join(f"{x:.0f} Hz" for x in dd["f_hz"]) + " |\n|---|---|" + "---|" * len(dd["f_hz"]))
    for st, t in dd["t20_s"].items():
        for ch, vals in t.items():
            L.append(f"| {st} | {ch} | " + " | ".join("-" if v is None else f"{v:.2f}" for v in vals) + " |")
    L.append("")
    return L


def evaluate_design(an, p, info, firs, gd, centre="p01", fs=FS):
    """The decay at the modes (narrow-band T20, median over positions) in three states:
    the crossover and sub alignment only, the design without its modal sections, and the
    design; and the centre position's cumulative spectral decay in the first and last.
    Returns ({"f_hz", "t20_s": {state: {ch: [..]}}}, waterfall data)."""
    from . import design3 as D3
    f, Dn = an.f, int(round(p.delay_ms * fs / 1e3))
    bare = D3.paths(an, p, info)
    nomodal = D3.paths(an, p, info, info["K"], gd)
    pool = _pool()
    states = {}
    first = "crossover only" if info["xm"] is not None else "no correction"   # no sub: the mains as measured
    for name, fi in ((first, bare), ("design without the modal sections", nomodal), ("design", firs)):
        jobs = {ch: pool.map(partial(D3.combined_ir, ch=ch, firs=fi, delay=Dn), an.positions) for ch in D3.MAINS}
        states[name] = {ch: (list(jobs[ch]), [q.arrival[ch] for q in an.positions]) for ch in D3.MAINS}
    rows = info["modal"]["modes"]
    f0s = sorted({r["f"] for r in rows if r["applied"]} | {r["f"] for r in rows})
    table = decay_table(f0s, states)
    names = [q.name for q in an.positions]
    k = names.index(centre) if centre in names else 0
    fw = np.geomspace(20, 300, 600)
    times = (0, 50, 100, 150, 200, 300)
    wf = {"f": fw, "times_ms": times, "position": names[k],
          "spectra": {s: {ch: decay_spectra(states[s][ch][0][k], states[s][ch][1][k], times, fw)
                          for ch in D3.MAINS} for s in (first, "design")}}
    out = {"f_hz": f0s, "t20_s": {s: {ch: [None if not np.isfinite(v) else round(float(v), 3) for v in vals]
                                      for ch, vals in t.items()} for s, t in table.items()}}
    return out, wf
