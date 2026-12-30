"""Decay-aware bass cuts (per channel), from the combined (main + sub) responses.

Two methods; the cut at each frequency is the larger of the two, capped:

- modal: resonances found as peaks in the late tail; each one's decay time (narrow-band
  Schroeder T20, median over the positions) against the room's at that frequency. A mode
  that rings longer gets a bell cut as wide as the mode itself (bandwidth 2.2 / T60 Hz,
  at least min_width_oct), deeper the longer it rings.
- tail: the late tail (100-400 ms) against the early sound (to 60 ms) per frequency,
  compared with the room's usual tail at that frequency (both channels, 1 octave
  smoothed), and with the other channel's. Where a channel's tail stands out from either,
  it is cut by a fraction of the excess.
"""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

FS = 48000


NOISE_MARGIN_DB = 6.0   # the late tail must clear the noise (its window before the arrival) by this


def _spectra(irs, arrivals, weights, f, fs=FS, noise=False):
    """Weighted mean early and tail power spectra on f. The tail has the noise (and any
    hum) taken out: the same-length window before the arrival is the noise reference,
    pooled over the positions before it is subtracted (a hum's phase differs from run to
    run, so its cross term with a ringing mode averages out over the positions instead of
    hiding the mode at one of them). noise=True: also the noise reference itself (None
    where no position has the room before its arrival)."""
    n = 1 << 16
    fr = np.fft.rfftfreq(n, 1 / fs)
    E = T = Nn = 0.0
    wn = 0.0
    for y, t0, w in zip(irs, arrivals, weights):
        k = int(round(t0))
        e = y[max(k - int(0.005 * fs), 0):k + int(0.060 * fs)]
        L = int(0.300 * fs)
        hw = np.hanning(L)
        t = y[k + int(0.100 * fs):k + int(0.100 * fs) + L]
        t = t * hw[:len(t)]
        a = k - int(0.040 * fs) - L
        if a >= 0:
            Nn = Nn + w * np.interp(f, fr, np.abs(np.fft.rfft(y[a:a + L] * hw, n)) ** 2)
            wn += w
        E = E + w * np.interp(f, fr, np.abs(np.fft.rfft(e, n)) ** 2)
        T = T + w * np.interp(f, fr, np.abs(np.fft.rfft(t, n)) ** 2)
    ws = float(np.sum(weights))
    T = T / ws
    N = Nn / wn if wn > 0 else None
    if N is not None:
        T = np.maximum(T - N, 0.01 * T)
    return (E / ws, T, N) if noise else (E / ws, T)


def _t20(y, t0, lo, hi, fs=FS):
    """Noise-compensated narrow-band T20 (`modal.t20`): a noise floor or a hum doesn't read
    as a long decay."""
    from .modal import t20
    return t20(y, t0, lo, hi, fs=fs)


def cuts(f, irs, arrivals, weights, band=(40.0, 400.0), cap_db=3.0, modal=True, tail=True,
         tail_frac=0.5, min_width_oct=1 / 12, smooth=None, log=None):
    """irs/arrivals: {ch: [IR per position]}, {ch: [arrival index per position]}.
    Returns ({ch: cut in dB on f (>= 0)}, findings)."""
    smooth = smooth or (lambda x, w: x)
    chans = list(irs)
    fg = np.geomspace(band[0] * 0.8, band[1] * 1.25, 1200)
    sp = {ch: _spectra(irs[ch], arrivals[ch], weights, fg, noise=True) for ch in chans}
    # where the late part is mostly noise (hum, the floor) the subtraction leaves a residue
    # that reads as decay: there no tail cut at all
    clear = {}
    for ch in chans:
        N = sp[ch][2]
        if N is None:
            clear[ch] = np.ones(len(fg), bool)
            continue
        raw = sp[ch][1] + N             # (the noise-compensated tail, or its 1 % floor) + noise
        margin = 10 * np.log10(np.maximum(raw, 1e-30) / np.maximum(N, 1e-30))
        clear[ch] = smooth(fg, margin, 1 / 12) >= NOISE_MARGIN_DB
    ring = {ch: 10 * np.log10(np.maximum(sp[ch][1], 1e-30) / np.maximum(sp[ch][0], 1e-30)) for ch in chans}
    ring_s = {ch: smooth(fg, ring[ch], 1 / 12) for ch in chans}
    ring_ref = smooth(fg, np.mean([ring[ch] for ch in chans], axis=0), 1.0)
    inband = (fg >= band[0]) & (fg <= band[1])
    out, found = {}, []
    for ch in chans:
        cut = np.zeros(len(fg))
        if tail:   # vs the room's usual tail, and vs the other channel (the side that rings more)
            # the other channel only where its own tail is above its noise (else unknown)
            others = [np.where(clear[c], ring_s[c], np.inf) for c in chans if c != ch]
            ex = ring_s[ch] - ring_ref
            if others:
                ex = np.maximum(ex, ring_s[ch] - np.max(others, axis=0))
            cut = np.maximum(cut, np.clip(tail_frac * ex, 0, cap_db) * inband * clear[ch])
        if modal:
            td = smooth(fg, 10 * np.log10(np.maximum(sp[ch][1], 1e-30)), 1 / 24)
            pk, _ = find_peaks(td, prominence=3.0)
            for i in pk:
                f0 = fg[i]
                if not band[0] <= f0 <= band[1]:
                    continue
                bw = max(f0 * (2 ** (1 / 24) - 2 ** (-1 / 24)), 1.5)
                rt = np.nanmedian([_t20(y, t0, f0 - bw / 2, f0 + bw / 2) for y, t0 in zip(irs[ch], arrivals[ch])])
                lo3, hi3 = f0 * 2 ** (-1 / 6), f0 * 2 ** (1 / 6)
                ref = np.nanmedian([_t20(y, t0, lo3, hi3) for c2 in chans for y, t0 in zip(irs[c2], arrivals[c2])])
                if not (np.isfinite(rt) and np.isfinite(ref)) or rt <= 1.25 * ref:
                    continue
                depth = min(cap_db, 4.0 * np.log2(rt / ref))
                w = max(np.log2((f0 + 1.1 / rt) / max(f0 - 1.1 / rt, 1e-3)), min_width_oct)
                cut = np.maximum(cut, depth * np.exp(-0.5 * (np.log2(fg / f0) / (w / 2.3548)) ** 2))
                found.append((ch, round(float(f0), 1), round(float(rt), 2), round(float(ref), 2), round(float(depth), 1)))
        out[ch] = np.interp(f, fg, cut, left=0.0, right=0.0)
    if log:
        for ch, f0, rt, ref, d in found:
            log(f"  mode {ch} {f0} Hz: rings {rt} s vs room {ref} s -> cut {d} dB")
    return out, found


def ear_balance(f, pos_irs, dts, Kdb, band=(100.0, 400.0), ear_frac=0.57, cap_db=1.5,
                side_ms=0.3, centre_ms=0.15, smooth=None, fs=FS):
    """Per-channel cuts (dB on f, >= 0) so a mono signal reaches both ear positions at the
    same level. pos_irs: [(yL, yR)] per position (each channel's full path, one run's time
    zero); dts: the R arrival minus the L arrival (ms) per position, which places it (left
    side > side_ms, right side < -side_ms, centre within centre_ms). The ears sit ear_frac
    of the way from the centre spots to the side spots (8.5 of 15 cm). Kdb: {ch: dB on f},
    the correction so far (magnitude). Returns ({ch: cut}, info)."""
    smooth = smooth or (lambda x, w: x)
    fg = np.geomspace(band[0] / 1.6, band[1] * 1.6, 500)
    n = 1 << 15
    fr = np.fft.rfftfreq(n, 1 / fs)
    gK = {ch: 10 ** (np.interp(fg, f, Kdb[ch]) / 20) for ch in ("L", "R")}
    groups = {"left": [], "ctr": [], "right": []}
    for (yl, yr), dt in zip(pos_irs, dts):
        g = "left" if dt > side_ms else "right" if dt < -side_ms else "ctr" if abs(dt) < centre_ms else None
        if g is None:
            continue
        k = int(min(np.argmax(np.abs(yl)), np.argmax(np.abs(yr))))
        a, b = max(k - int(0.005 * fs), 0), k + int(0.3 * fs)
        HL = np.interp(fg, fr, np.fft.rfft(yl[a:b], n).real) + 1j * np.interp(fg, fr, np.fft.rfft(yl[a:b], n).imag)
        HR = np.interp(fg, fr, np.fft.rfft(yr[a:b], n).real) + 1j * np.interp(fg, fr, np.fft.rfft(yr[a:b], n).imag)
        groups[g].append((HL * gK["L"], HR * gK["R"]))
    if not all(groups.values()):
        return {"L": np.zeros(len(f)), "R": np.zeros(len(f))}, {"groups": {k: len(v) for k, v in groups.items()}}
    gains = np.arange(-2 * cap_db, 2 * cap_db + 1e-9, 0.1)

    def lev(grp, g):   # mono level (dB) of a group with the R path changed by g dB
        p = np.mean([np.abs(hl + 10 ** (g / 20) * hr) ** 2 for hl, hr in groups[grp]], axis=0)
        return 10 * np.log10(smooth(fg, p, 1 / 6) + 1e-30)

    diff = []
    for g in gains:
        c = lev("ctr", g)
        r = c + ear_frac * (lev("right", g) - c)
        l = c + ear_frac * (lev("left", g) - c)
        diff.append(r - l)
    diff = np.array(diff)                      # [gain, f]: right ear minus left ear
    best = gains[np.argmin(np.abs(diff), axis=0)]
    best = smooth(fg, best, 1 / 3)
    x = np.exp(-0.5 * (np.log2(fg / np.sqrt(band[0] * band[1])) / (np.log2(band[1] / band[0]) / 2)) ** 8)
    best = np.clip(best * x, -cap_db, cap_db)  # < 0: cut R; > 0: cut L (by the same amount re R)
    cut = {"R": np.interp(f, fg, np.maximum(-best, 0), left=0, right=0),
           "L": np.interp(f, fg, np.maximum(best, 0), left=0, right=0)}
    before = diff[np.argmin(np.abs(gains))]
    return cut, {"groups": {k: len(v) for k, v in groups.items()},
                 "f": fg, "before": before, "gain": best}
