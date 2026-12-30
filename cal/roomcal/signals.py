"""Test signals and the stimulus timeline."""
import numpy as np


def ess(f1, f2, T, fs):
    """Synchronised exponential swept sine (Novak et al. 2015).

    f1*L is an integer, so the harmonic responses land exactly at -L*ln(n) with
    matching phase. Returns (signal, L, T_actual).
    """
    L = max(1, np.round(f1 * T / np.log(f2 / f1))) / f1
    T = L * np.log(f2 / f1)
    n = int(np.round(T * fs))
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * f1 * L * (np.exp(t / L) - 1))
    # fade in over the first ~cycle-rich stretch, out over the last 1/50 octave
    fi = int(min(n // 10, max(64, 3 * fs / f1)))  # ~3 cycles of f1
    fo = int(max(64, L * np.log(2 ** (1 / 50)) * fs))
    x[:fi] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(fi) / fi)
    x[n - fo:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(fo) / fo)
    return x, L, T


def ref_chirp(fs, f1=2000.0, f2=16000.0, dur=0.05):
    """Short Hann-windowed log chirp used as a timing reference (mostly tweeter band)."""
    n = int(dur * fs)
    t = np.arange(n) / fs
    L = dur / np.log(f2 / f1)
    x = np.sin(2 * np.pi * f1 * L * (np.exp(t / L) - 1))
    return x * np.hanning(n)


def pink(n, rng):
    """Pink-ish noise, normalised to unit RMS."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X))
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    x = np.fft.irfft(X, n)
    return x / np.sqrt(np.mean(x ** 2))


def build(cfg):
    """Build the stimulus (frames x play channels) and its event timeline.

    cfg keys: fs, play_ch, targets [(name, ch)], ref_ch, f1, f2, sweep_len, repeats,
    level_db, ref_level_db, preroll_s, preroll_db, noise_s, gap_s, tail_s, and optionally
    keepalive_db and peak_cap (a linear amplitude no sample may exceed: a part that would is
    scaled down to it, and so is the whole stimulus with its keepalive).
    Layout: [preroll noise][silence: noise floor][refA][gap][sweeps ... each + gap][refB][tail]
    """
    fs = cfg["fs"]
    sweep, L, T = ess(cfg["f1"], cfg["f2"], cfg["sweep_len"], fs)
    chirp = ref_chirp(fs)
    amp = 10 ** (cfg["level_db"] / 20)
    ramp = 10 ** (cfg.get("ref_level_db", cfg["level_db"]) / 20)
    rng = np.random.default_rng(1)

    gap = int(cfg["gap_s"] * fs)
    events = {"sweeps": []}
    blocks = []
    pos = 0

    cap = cfg.get("peak_cap")

    def put(ch, sig):
        pk = float(np.max(np.abs(sig))) if len(sig) else 0.0
        scale = 1.0
        if cap is not None and pk > cap:
            scale = cap / pk
            sig = sig * scale
        blocks.append((pos, ch, sig))
        return scale

    npre = int(cfg["preroll_s"] * fs)
    if npre:
        pn = pink(npre, rng) * 10 ** (cfg["preroll_db"] / 20)
        pn *= np.hanning(npre)
        for _, ch in cfg["targets"]:
            put(ch, pn)
        pos += npre
    nn = int(cfg["noise_s"] * fs)
    events["noise"] = [pos + nn // 10, pos + nn]
    pos += nn
    events["refA"] = pos
    put(cfg["ref_ch"], chirp * ramp)
    pos += len(chirp) + gap
    for name, ch in cfg["targets"]:
        for r in range(cfg["repeats"]):
            scale = put(ch, sweep * amp)
            events["sweeps"].append({"target": name, "ch": ch, "rep": r, "start": pos, "amp": amp * scale})
            pos += len(sweep) + gap
    events["refB"] = pos
    put(cfg["ref_ch"], chirp * ramp)
    pos += len(chirp) + int(cfg["tail_s"] * fs)

    stim = np.zeros((pos, cfg["play_ch"]))
    ka = cfg.get("keepalive_db")
    if ka is not None and np.isfinite(ka):
        # continuous low-level noise so DACs with auto-mute on digital silence stay awake
        stim += rng.standard_normal(stim.shape) * 10 ** (ka / 20)
    for p, ch, sig in blocks:
        stim[p:p + len(sig), ch] += sig
    if cap is not None:
        pk = float(np.max(np.abs(stim))) if stim.size else 0.0
        if pk > cap:
            stim *= cap / pk
            for sw in events["sweeps"]:
                sw["amp"] *= cap / pk
    events.update({"L": L, "T": T, "sweep_n": len(sweep), "chirp_n": len(chirp)})
    return stim, sweep, chirp, events
