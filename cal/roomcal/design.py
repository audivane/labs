"""Room-correction filter design from a multi-position session.

The building blocks of the design (`design3`), in the order it uses them:

- `load_session`: the positions' IRs (time zero = the run's reference chirp; each IR's own
  arrival from its envelope peak).
- `fdw`: frequency-dependent windowed response on a log grid (`cycles(f)` periods after the
  arrival, a fade-in before it); the phase is referenced to the arrival.
- `smooth_log`: fractional-octave smoothing on the log grid (width may vary with frequency).
- `average`: weighted power average over positions.
- `usable_low`: the system's low limit (where it rolls off), from the data.
- `correction_db`: the magnitude correction toward the target (mode cuts follow the fine
  response, boosts only fill the broad deficit, capped; heavily smoothed above the bass).
- `excess_phase`, `excess_gd`, `gd_correction`: per-position excess phase (measured /
  minimum phase), its common part over positions with a coherence (the length of the mean
  unit phasor), and the bass group-delay correction taken from it where it is coherent.
- `band_stats`: band statistics of predicted responses; `check_bundle`: a bundle checked as
  Audivane loads it.

The design itself (and the FIRs) is `design3`, for sessions with or without a sub.

Everything is at the design rate (48 kHz here). dB are 20 log10 |H| (10 log10 of power).
"""
import functools
import glob
import json
import os
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.signal import fftconvolve

from . import dsp

FS = 48000



@dataclass
class Position:
    name: str
    ir: dict            # channel -> IR (time zero at index `pre`)
    arrival: dict       # channel -> arrival index (float, the IR's envelope peak)
    pre: int
    weight: float = 1.0
    meta: dict = field(default_factory=dict)


def session_files(d, names=None):
    """The measurement .json paths of folder d: the named ones (in that order), else every
    `pNN` there."""
    if names:
        return [os.path.join(d, n + ".json") for n in names]
    return sorted(glob.glob(os.path.join(d, "p[0-9][0-9].json")))


def position_name(path):
    """A measurement's position name: its file name without the folder or extension.
    Design and verify both name positions this way, so `group/p01` is `p01` in both."""
    base = os.path.basename(str(path).rstrip("/"))
    return base[:-5] if base.endswith(".json") else base


def load_session(d, channels=("L", "R"), centre="p01", centre_weight=2.0, fs=FS, names=None, cal=None):
    """The measurements in folder d (the .json/.npz pairs `roomcal measure` writes): the
    named ones, else every `pNN`. cal: a mic calibration (frequencies, dB) removed from
    every IR (a minimum-phase filter, so the arrivals stay put)."""
    out = []
    h = cal_fir(cal, fs) if cal is not None else None
    seen = set()
    for js in session_files(d, names):
        base = js[:-5]
        if not os.path.isfile(js):
            raise FileNotFoundError(f"no measurement {os.path.relpath(base, d)} in {d}")
        with open(js) as fh:
            meta = json.load(fh)
        if meta["cfg"]["fs"] != fs:
            raise ValueError(f"{js}: rate {meta['cfg']['fs']} != {fs}")
        pre = int(meta["info"]["ir_pre_samples"])
        name = position_name(base)
        if name in seen:
            raise ValueError(f"two positions named {name}: position names are file names, so they must differ")
        seen.add(name)
        ir, arr = {}, {}
        with np.load(base + ".npz") as z:
            for ch in channels:
                ir[ch] = np.asarray(z[f"ir_{ch}"], float)
                if h is not None:
                    ir[ch] = fftconvolve(ir[ch], h)[:len(ir[ch])]
                arr[ch] = pre + meta["targets"][ch]["peak_ms"] * fs / 1e3
        out.append(Position(name, ir, arr, pre, centre_weight if name == position_name(centre) else 1.0, meta))
    if not out:
        raise FileNotFoundError(f"no pNN.json measurements in {d}")
    return out


def cal_fir(cal, fs=FS, n=8192):
    """The minimum-phase FIR (n taps) that removes a mic calibration: cal = (frequencies,
    dB) as cli.read_cal returns; outside the file's range its end values hold."""
    cf, cg = (np.asarray(x, float) for x in cal)
    f = np.fft.rfftfreq(n, 1 / fs)
    g = np.interp(np.log(np.maximum(f, 1e-3)), np.log(cf), cg)
    h = np.fft.irfft(minphase_spectrum(-g, n), n)
    k = n // 8
    h[-k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
    return h


def cal_id(cal):
    """A short fingerprint of a calibration (None: none), for caches."""
    if cal is None:
        return None
    import hashlib
    return hashlib.sha1(np.asarray(cal, float).tobytes()).hexdigest()[:12]



def grid(f1=10.0, f2=24000.0, ppo=96):
    return dsp.logspace_f(f1, f2, ppo)


def default_cycles(f):
    """15 periods in the bass (modal region: the modes' full build-up and decay) going to 8
    above 1 kHz (direct sound and early reflections: what stays put between positions)."""
    x = np.clip(np.log2(np.asarray(f) / 200.0) / np.log2(1000 / 200.0), 0, 1)
    return 15.0 + (8.0 - 15.0) * x


def fdw(h, t0, freqs, fs=FS, cycles=default_cycles, min_ms=2.5, max_ms=600.0, pre_cycles=1.0,
        pre_ms=(1.0, 30.0)):
    """Frequency-dependent windowed response of IR h at freqs.

    Per frequency f the window is flat from the arrival t0 (a float index) to half its length
    W = cycles(f)/f (clipped to [min_ms, max_ms]), then a cosine taper to zero at W. Before
    t0 a half-Hann fade-in over pre_cycles periods (clipped to pre_ms), so a filter's
    pre-response in the bass is counted. The phase is referenced to t0.
    """
    freqs = np.asarray(freqs, float)
    cyc = cycles(freqs) if callable(cycles) else np.full(len(freqs), float(cycles))
    W = np.clip(cyc / freqs, min_ms / 1e3, max_ms / 1e3) * fs
    NP = np.clip(pre_cycles / freqs, pre_ms[0] / 1e3, pre_ms[1] / 1e3) * fs
    return fdw_many([(h, t0)], freqs, fs, W=W, NP=NP)[0]


def fdw_many(jobs, freqs, fs=FS, W=None, NP=None, *, accelerator=None):
    """Evaluate (IR, arrival) pairs on the given grid with default or custom windows."""
    if not jobs:
        return []
    freqs = np.asarray(freqs, float)
    if not len(freqs):
        return [np.empty(0, complex) for _ in jobs]
    if W is None:
        W = np.clip(default_cycles(freqs) / freqs, 2.5e-3, 0.6) * fs
        NP = np.clip(1.0 / freqs, 1e-3, 30e-3) * fs
    if accelerator is not None:
        return accelerator.fdw_many(jobs, freqs, fs, W, NP)
    cost = W + NP
    n = cpu_count()
    per = max(1, (2 * n) // len(jobs)) if cost.sum() * len(jobs) >= 2e6 and n > 1 else 0
    futs = []
    for h, t0 in jobs:
        hh = np.ascontiguousarray(h[:min(len(h), int(np.ceil(t0 + W.max())) + 1)], float)
        if per == 0:
            futs.append([_fdw_chunk(hh, t0, freqs, W, NP, fs)])
            continue
        edges = np.searchsorted(np.cumsum(cost), np.linspace(0, cost.sum(), per + 1)[1:-1])
        futs.append([_pool().submit(_fdw_chunk, hh, t0, freqs[i], W[i], NP[i], fs)
                     for i in np.split(np.arange(len(freqs)), edges) if len(i)])
    return [np.concatenate([x if isinstance(x, np.ndarray) else x.result() for x in fs_])
            for fs_ in futs]


def _fdw_chunk(h, t0, freqs, W, NP, fs):
    out = np.empty(len(freqs), complex)
    for k in range(len(freqs)):
        f, w, npre = freqs[k], W[k], NP[k]
        i0 = max(0, int(np.floor(t0 - npre)))
        i1 = min(len(h), int(np.ceil(t0 + w)) + 1)
        t = np.arange(i0, i1) - t0
        win = np.ones(len(t))
        m = t < 0
        win[m] = 0.5 + 0.5 * np.cos(np.pi * np.clip(t[m] / npre, -1, 0))
        m = t > 0.5 * w
        win[m] = 0.5 + 0.5 * np.cos(np.pi * np.clip((t[m] - 0.5 * w) / (0.5 * w), 0, 1))
        out[k] = np.sum(h[i0:i1] * win * np.exp(-2j * np.pi * f * t / fs))
    return out


_POOL = None


def cpu_count():
    return int(os.environ.get("AUDIVANE_CPUS") or (os.cpu_count() or 4))


def free_threaded():
    import sys
    return not getattr(sys, "_is_gil_enabled", lambda: True)()


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
        n = cpu_count()
        if free_threaded():
            _POOL = ThreadPoolExecutor(max_workers=n)      # free-threaded build: threads scale
        else:
            import multiprocessing as mp
            _POOL = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("fork"))
    return _POOL


def smooth_log(f, y, width_oct):
    """Gaussian smoothing over log2 f with full width at half maximum `width_oct` (a number
    or an array per point). Smooth power (linear) for responses, dB for corrections."""
    f = np.asarray(f, float)
    wo = np.broadcast_to(np.asarray(width_oct, float), f.shape)
    return _smooth_kernel(f.tobytes(), np.ascontiguousarray(wo).tobytes()) @ np.asarray(y, float)


@functools.lru_cache(maxsize=64)
def _smooth_kernel(f_bytes, wo_bytes):
    lf = np.log2(np.frombuffer(f_bytes))
    sig = np.frombuffer(wo_bytes) / 2.3548
    d = lf[None, :] - lf[:, None]
    k = np.exp(-0.5 * (d / sig[:, None]) ** 2)
    k /= k.sum(axis=1, keepdims=True)
    return k


def average(spectra, weights):
    """Weighted power average of complex spectra (rows) -> power."""
    w = np.asarray(weights, float)
    p = np.abs(np.asarray(spectra)) ** 2
    return (w[:, None] * p).sum(0) / w.sum()


def width_profile(f, w_lo, w_hi, f_a, f_b):
    """Smoothing width going from w_lo below f_a to w_hi above f_b (log interpolation)."""
    x = np.clip(np.log2(np.asarray(f) / f_a) / np.log2(f_b / f_a), 0, 1)
    return w_lo + (w_hi - w_lo) * x


def xfade(f, f_a, f_b):
    """0 below f_a, 1 above f_b, raised cosine over log f between."""
    x = np.clip(np.log2(np.maximum(np.asarray(f, float), 1e-9) / f_a) / np.log2(f_b / f_a), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def pdb(power, xp=np):
    return 10 * xp.log10(xp.maximum(power, 1e-30))



@dataclass
class Params:
    tilt_db_oct: float = -0.7      # in-room target slope (re tilt_ref_hz)
    tilt_ref_hz: float = 1000.0
    bass_shelf_db: float = 0.0     # extra target level below ~120 Hz (a taste knob; 0: none)
    bass_shelf_band: tuple = (80.0, 200.0)  # the shelf: full below the first, none above the second
    norm_band: tuple = (500.0, 2000.0)
    bass_hi: tuple = (250.0, 400.0)     # crossfade bass -> tonal
    boost_max: float = 4.0         # bass boost cap (dB)
    cut_max: float = 15.0
    # usable low limit: the lowest f from which up to lo_scan_hz the response (lo_oct
    # smoothed) stays within lo_drop_db of its level over lo_ref_band (both re the target)
    lo_drop_db: float = 6.0
    lo_ref_band: tuple = (30.0, 200.0)
    lo_oct: float = 1 / 2
    lo_scan_hz: float = 60.0
    fine_oct: float = 1 / 24       # bass resolution (modes)
    # most bass is the same in both channels: below bass_hi each channel's design response is
    # blended (in dB) with the L+R sum's (less 6 dB, the in-phase sum), this much of the latter
    mono_weight: float = 0.5
    # bass L/R balance: after each channel's correction, the louder channel (corrected
    # responses smoothed over balance_oct) is cut to the quieter one below bass_hi; cuts only
    balance: bool = False   # off by default: can over-cut one channel at a mic-position dip
    balance_oct: float = 1 / 3
    env_oct: float = 2 / 3         # boosts follow this broad envelope (narrow dips ignored)
    tonal_oct: float = 1 / 3       # response smoothing above the bass
    tonal_g_oct: float = 1 / 2     # extra smoothing of the tonal correction itself
    tonal_range: tuple = (-6.0, 3.0)
    hf_hold: tuple = (6000.0, 8000.0)   # above: the correction is held at its value here...
    # ...plus the response's detailed shape there (the deviation minus its straight-line trend
    # in log f over hf_trend_band, at hf_shape_oct): an uncalibrated mic is off by a gentle
    # slope up there, not by sharp peaks and dips, so those are corrected and the slope isn't.
    hf_shape: bool = True
    hf_shape_oct: float = 1 / 6
    hf_trend_band: tuple = (5000.0, 19000.0)
    hf_shape_range: tuple = (-6.0, 4.0)
    hf_top: tuple = (19000.0, 21000.0)  # the shape fades out here (the speakers' roll-off)
    # also correct the treble's slope (the whole deviation at hf_shape_oct, not only its shape):
    # the result follows the target's slope up there instead of the speakers' own roll-off
    hf_trend: bool = False
    hf_balance_from: float = 0.0    # >0: above this (Hz) the louder channel is cut to the quieter
    # (lo, hi) Hz: match L/R on the direct sound (gated) from lo up (to hi, or to hf_balance_from
    # where that takes over), the louder channel cut; the image follows the first arrival
    direct_balance: tuple = ()
    direct_cycles: float = 3.0      # the direct sound's window (periods)
    balance_at: str = ""            # an npz (ir_L, ir_R) at the listener's seat: --direct-balance matches L/R there
    lr_equal_from: float = 0.0     # >0: from here up L and R get the same broad level (1-oct difference removed)
    lr_equal_oct: float = 1.0      # smoothing of that difference; 0: none (identical L/R filters)
    lr_keep: float = 0.0           # fraction of that L/R difference kept (0 none, 0.5 half)
    ring_cut_db: float = 0.0       # >0: decay-aware bass cuts per channel, capped here (roomcal/ringing.py)
    ring_methods: tuple = ("modal", "tail")
    ring_tail_frac: float = 0.5
    ring_floor_db: float = 2.0     # a ring cut never takes the response more than this under the target
    # with modal eq on, the ring cuts are made smooth: the floor is taken from the corrected
    # response smoothed over ring_floor_oct, and the cut itself is smoothed over ring_smooth_oct,
    # so no step in it is narrower than the mode it sits beside (a narrow step rings itself)
    ring_floor_oct: float = 1 / 3
    ring_smooth_oct: float = 1 / 6
    modal_eq: bool = False         # pole-zero modal equalization from common poles (roomcal/modal.py)
    modal_band: tuple = (30.0, 300.0)
    modal_t60: float = 0.0         # target decay (s); 0: the room's bass T60 from the data
    modal_max_cut: float = 10.0    # deepest cut of one modal section (dB)
    ear_balance: tuple = ()          # (lo, hi) Hz: mono reaches both ear positions at the same level
    align_lr: bool = False          # delay the earlier main so both arrive together at the centre position
    align_lr_ms: float = 0.0       # with align_lr: the R-minus-L arrival (ms) at the seat, measured elsewhere (0: the centre position's)
    listener: str = ""              # a listener balance file (JSON): personal L/R offsets per band, kept apart from the room's
    notches: tuple = ()             # ((ch, f_hz, cut_db, width_oct), ...): by-ear cuts on one channel
    lr_trim_db: float = 0.0         # by ear: >0 cuts the right by this much, <0 the left (all bands)
    hf_no_boost_above: float = 0.0  # >0: no boost above this (Hz), tapering over the 1/6 oct below
    peak_cap: float = 4.0          # overall filter peak gain (dB)
    # mixed phase: correct the common excess group delay (re its value in gd_ref_band)
    phase_hi: tuple = (250.0, 400.0)    # fade out (the fade in is from the low limit)
    coh_min: float = 0.80          # coherence where the weight starts
    coh_full: float = 0.95         # ... and is 1
    gd_oct: float = 1 / 3          # smoothing of the excess group delay
    gd_ref_band: tuple = (300.0, 600.0)
    adv_periods: float = 0.5       # largest advance at f: this many periods ...
    adv_max_ms: float = 12.0       # ... and never more than this
    taps: int = 32768
    delay_ms: float = 30.0
    nfft: int = 1 << 18
    target_knots: tuple = ()       # imported (Hz, relative dB) replacing tilt and shelf


def target_db(f, p):
    f = np.asarray(f, float)
    if p.target_knots:
        hz, db = np.asarray(p.target_knots).T
        return np.interp(np.log2(np.maximum(f, hz[0])), np.log2(hz), db)
    t = p.tilt_db_oct * np.log2(f / p.tilt_ref_hz)
    if p.bass_shelf_db:
        t = t + p.bass_shelf_db * (1 - xfade(f, *p.bass_shelf_band))
    return t


def response_db(f, power, p):
    """The response in dB for the design: the bass at `fine_oct`, going to `tonal_oct`
    above the bass band."""
    w = width_profile(f, p.fine_oct, p.tonal_oct, p.bass_hi[0], p.bass_hi[1] * 1.5)
    if p.hf_shape:   # the treble's detail (peaks, dips) at hf_shape_oct, for hf_shape_db
        x = xfade(f, *p.hf_hold)
        w = w * (1 - x) + p.hf_shape_oct * x
    return pdb(smooth_log(f, power, w))


def usable_low(f, power, t_db, p):
    """The system's low limit (Hz): scanning down from lo_scan_hz, the first frequency where
    the response (lo_oct smoothed, re the target) falls lo_drop_db below its median over
    lo_ref_band and stays there for half an octave below (so a broad dip isn't taken for the
    roll-off). Below it the correction leaves the response alone (the natural roll-off)."""
    # A custom bass roll-off must never extend the measured system's boost range.
    # Retain the stock reference for this check, including in the bass optimiser.
    if p.target_knots:
        t_db = target_db(f, Params())
    d = pdb(smooth_log(f, power, p.lo_oct)) - t_db
    m = (f >= p.lo_ref_band[0]) & (f <= p.lo_ref_band[1])
    ref = float(np.median(d[m]))
    idx = np.nonzero(f <= p.lo_scan_hz)[0][::-1]
    f_lo = float(f[idx[-1]])
    thr = ref - p.lo_drop_db
    for i in idx:
        below = (f >= f[i] / np.sqrt(2)) & (f <= f[i])
        if d[i] < thr and np.all(d[below] < thr):   # a roll-off stays down; a dip comes back
            # interpolate the crossing between i and i+1
            j = i + 1
            a, b = d[i] - thr, d[j] - thr
            x = a / (a - b) if a != b else 0.0
            f_lo = float(2 ** (np.log2(f[i]) + x * (np.log2(f[j]) - np.log2(f[i]))))
            break
    return f_lo


def boost_cap(f, f_lo, p):
    """No boost up to f_lo * 2^(1/3), the full cap from f_lo * 2^(2/3)."""
    return p.boost_max * xfade(f, f_lo * 2 ** (1 / 3), f_lo * 2 ** (2 / 3))


def low_fade(f, f_lo):
    """The correction goes to 0 dB (cuts too) between f_lo / sqrt(2) and f_lo."""
    return xfade(f, f_lo / np.sqrt(2), f_lo)


def correction_db(f, r_db, t_db, f_lo, p, bass_only=False):
    """Magnitude correction (dB) of response r_db toward the absolute target t_db.

    Bass: where the response is above the target the cut follows the fine response (modes);
    below it the boost only fills the broad deficit (the deficit clipped to boost_max, then
    smoothed over `env_oct`, so a narrow dip adds little), capped at boost_max and none near
    the low limit. Above: the smoothed deficit, smoothed again, limited to tonal_range, held above
    hf_hold. bass_only: 0 dB above the bass band.
    """
    f = np.asarray(f)
    cap = boost_cap(f, f_lo, p)
    # boosts: the deficit, clipped to the cap point by point, then smoothed over env_oct, so
    # a narrow dip (however deep) adds little and only a broad one gets near the cap
    deficit = np.clip(t_db - r_db, 0.0, p.boost_max)
    boost = np.minimum(smooth_log(f, deficit, p.env_oct), deficit)
    g_bass = np.where(r_db > t_db, t_db - r_db, boost)
    g_bass = np.clip(g_bass, -p.cut_max, cap)
    g_bass = smooth_log(f, g_bass, p.fine_oct)
    g_bass = np.minimum(g_bass, cap)

    if bass_only:
        g_hi = np.zeros_like(f)
    else:
        g_hi = smooth_log(f, t_db - r_db, p.tonal_g_oct)
        g_hi = np.clip(g_hi, *p.tonal_range)
        x = xfade(f, *p.hf_hold)
        if p.hf_trend:
            # the whole deviation at hf_shape_oct, held at its hf_top value above (the roll-off)
            d = np.clip(smooth_log(f, t_db - r_db, p.hf_shape_oct / 2), *p.hf_shape_range)
            top = xfade(f, *p.hf_top)
            d = d * (1 - top) + float(np.interp(p.hf_top[0], f, d)) * top
            g_hi = g_hi * (1 - x) + d * x
        else:
            m = (f >= p.hf_hold[0]) & (f <= p.hf_hold[1])
            hold = float(np.mean(g_hi[m]))
            g_hi = g_hi * (1 - x) + hold * x
            if p.hf_shape:
                g_hi = g_hi + x * (1 - xfade(f, *p.hf_top)) * hf_shape_db(f, r_db, t_db, p)
    if p.hf_no_boost_above:
        g_hi = np.minimum(g_hi, p.peak_cap * (1 - xfade(f, p.hf_no_boost_above * 2 ** (-1 / 6),
                                                         p.hf_no_boost_above)))
    x = xfade(f, *p.bass_hi)
    g = g_bass * (1 - x) + g_hi * x
    g = np.minimum(g, cap) * low_fade(f, f_lo)
    return np.minimum(g, p.peak_cap)


def hf_shape_db(f, r_db, t_db, p):
    """The treble's detailed shape to correct: the deficit (target - response) smoothed over
    hf_shape_oct, minus its straight-line fit in log2 f over hf_trend_band, clipped."""
    d = smooth_log(f, t_db - r_db, p.hf_shape_oct / 2)
    m = (f >= p.hf_trend_band[0]) & (f <= p.hf_trend_band[1])
    if m.sum() < 4:
        return np.zeros_like(f)
    k = np.polyfit(np.log2(f[m]), d[m], 1)
    return np.clip(d - np.polyval(k, np.log2(f)), *p.hf_shape_range)


def target_offset(f, r_db_list, p, weights=None):
    """The absolute target level: the offset that makes the correction average 0 dB over the
    normalisation band, over all channels (one target for both, so L/R levels match)."""
    t = target_db(f, p)
    m = (f >= p.norm_band[0]) & (f <= p.norm_band[1])
    w = np.ones(len(r_db_list)) if weights is None else np.asarray(weights, float)
    return float(sum(wi * np.mean(r[m] - t[m]) for wi, r in zip(w, r_db_list)) / w.sum())



def interp_logmag(f_log, mag_db, f_lin, lo_slope_db_oct=24.0, f_lo=None):
    """Log-grid dB magnitude onto linear bins: interpolated over log f; below the grid (or
    f_lo) it continues falling at lo_slope_db_oct (0: hold), above it holds."""
    f_lo = f_log[0] if f_lo is None else f_lo
    lf = np.log2(np.maximum(f_lin, 1e-3))
    y = np.interp(lf, np.log2(f_log), mag_db)
    v0 = float(np.interp(np.log2(f_lo), np.log2(f_log), mag_db))
    m = f_lin < f_lo
    y[m] = v0 - lo_slope_db_oct * (np.log2(f_lo) - lf[m])
    return np.maximum(y, -200.0)


def minphase_spectrum(mag_db_lin, nfft):
    """Minimum-phase spectrum (rfft bins of size nfft) with the given dB magnitude, by the
    folded real cepstrum."""
    logm = np.asarray(mag_db_lin, float) * (np.log(10) / 20)
    c = np.fft.irfft(logm, nfft)
    fold = np.zeros(nfft)
    fold[0] = c[0]
    fold[1:nfft // 2] = 2 * c[1:nfft // 2]
    fold[nfft // 2] = c[nfft // 2]
    return np.exp(np.fft.rfft(fold))


def minphase_phase_at(f_log, mag_db, freqs, fs=FS, nfft=1 << 18, lo_slope=24.0, f_lo=None):
    """Phase (rad, unwrapped) of the minimum-phase system with |H| = mag_db (log grid) at
    freqs."""
    fl = np.fft.rfftfreq(nfft, 1 / fs)
    H = minphase_spectrum(interp_logmag(f_log, mag_db, fl, lo_slope, f_lo), nfft)
    ph = np.unwrap(np.angle(H))
    return np.interp(freqs, fl, ph)


def excess_phase(f, spectra, weights, fs=FS, f_lo=18.0, nfft=1 << 18):
    """Excess phase per position (rows) and the common part.

    spectra: FDW complex responses (phase re each IR's own arrival) on log grid f. The
    minimum phase comes from each one's magnitude (1/24 octave smoothed, the low end
    continued at 24 dB/oct below f_lo). Returns (excess unit phasors [pos, f], the weighted
    mean phasor (complex; its angle is the common excess phase), coherence = |mean|).
    """
    E = []
    for H in spectra:
        mag = pdb(smooth_log(f, np.abs(H) ** 2, 1 / 24))
        phm = minphase_phase_at(f, mag, f, fs, nfft, 24.0, f_lo)
        e = H * np.exp(-1j * phm)
        E.append(e / (np.abs(e) + 1e-30))
    E = np.array(E)
    w = np.asarray(weights, float)
    mean = (w[:, None] * E).sum(0) / w.sum()
    return E, mean, np.abs(mean)


def phasor_gd(f, z):
    """Group delay (s) of a phasor sequence on grid f: -d(angle)/d(omega) from the angle
    between neighbours (no unwrapping), at the grid points (centred differences)."""
    z = np.asarray(z)
    dphi = np.angle(z[1:] * np.conj(z[:-1]))
    gd_mid = -dphi / (2 * np.pi * np.diff(f))
    out = np.empty(len(f))
    out[1:-1] = 0.5 * (gd_mid[1:] + gd_mid[:-1])
    out[0], out[-1] = gd_mid[0], gd_mid[-1]
    return out


def excess_gd(f, mean, coh, p):
    """The common excess group delay (s), smoothed over gd_oct with the coherence squared as
    weight (incoherent points, where the mean phasor's angle is noise, count little)."""
    gd = phasor_gd(f, mean)
    wt = np.maximum(coh, 1e-6) ** 2
    return smooth_log(f, gd * wt, p.gd_oct) / smooth_log(f, wt, p.gd_oct)


def advance_limit(f, p):
    """Maximum mixed-phase advance in seconds. At DC only the time cap applies."""
    limit = np.full_like(f, p.adv_max_ms / 1e3, dtype=float)
    return np.minimum(limit, np.divide(p.adv_periods, f, out=limit.copy(), where=f > 0))


def gd_correction(f, gd, coh, f_lo, p):
    """The mixed-phase bass correction as a group delay (s) on grid f: the common excess
    group delay above its reference (its median over gd_ref_band) is removed where the
    positions agree, fading out over phase_hi. Below 2 f_lo (the sub's lowest octave, where
    the roll-off makes the excess phase unreliable) the advance is held at its value there,
    down to DC: the whole low band moves together, so the correction stays smooth in
    frequency and short in time (an abrupt change in group delay spreads in time as 1/df).
    The advance is capped at adv_periods / f and adv_max_ms (pre-ringing) and smoothed
    over half an octave; nothing is delayed. Returns (correction gd, the weight, the
    reference gd)."""
    m = (f >= p.gd_ref_band[0]) & (f <= p.gd_ref_band[1])
    ref = float(np.median(gd[m]))
    cw = np.clip((coh - p.coh_min) / (p.coh_full - p.coh_min), 0, 1)
    cw = smooth_log(f, cw, 1 / 6)
    w = cw * (1 - xfade(f, *p.phase_hi))
    adv = np.maximum(gd - ref, 0.0) * w
    limit = advance_limit(f, p)
    adv = np.minimum(adv, limit)
    f_hold = 2 * f_lo
    i = int(np.searchsorted(f, f_hold))
    adv[:i] = adv[i]
    w[:i] = w[i]
    # Averaging across log frequency can lift the result above the 1/f cap.
    adv = np.minimum(smooth_log(f, adv, 1 / 2), limit)
    return -adv, w, ref



def allpass_phase(fl, gd, comp_band=(20500.0, 23500.0)):
    """Phase (rad) on the linear rfft bins fl with group delay gd (s, per bin), zero at DC.
    A real filter needs the phase at Nyquist to be a multiple of 2 pi as well, so the
    remainder (at most half a cycle) is put back as a group delay bump in comp_band
    (ultrasonic: at most +-0.17 ms there)."""
    df = fl[1] - fl[0]
    # The left-rule integral ends at Nyquist. The final bin has no
    # following interval, so it contributes neither delay nor compensation.
    cyc = float(np.sum(gd[:-1]) * df)                 # total phase / (-2 pi)
    bump = xfade(fl, comp_band[0], np.sqrt(comp_band[0] * comp_band[1])) * \
        (1 - xfade(fl, np.sqrt(comp_band[0] * comp_band[1]), comp_band[1]))
    bump /= np.sum(bump[:-1]) * df
    gd = gd + (np.round(cyc) - cyc) * bump
    phi = -2 * np.pi * (np.cumsum(gd) - gd) * df      # left-rule integral from DC
    return phi


MIN_AFTER_DELAY_MS = 100.0      # filter length kept after the bulk delay (before the fade-out)


def check_taps(p, extra_ms=0.0, fs=FS):
    """Raise ValueError when p.taps can't hold the bulk delay (+ extra_ms, e.g. the sub's
    alignment) plus MIN_AFTER_DELAY_MS of response before the last 10 % (the fade-out)."""
    need = (p.delay_ms + max(extra_ms, 0.0) + MIN_AFTER_DELAY_MS) * fs / 1e3
    if need > 0.9 * p.taps:
        raise ValueError(f"--taps {p.taps} ({p.taps / fs * 1e3:.0f} ms) too short for the {p.delay_ms:g} ms bulk delay"
                         + (f" + {extra_ms:g} ms" if extra_ms > 0 else "")
                         + f": needs at least {int(np.ceil(need / 0.9))} taps (or a shorter --delay-ms)")


def check_realised(h, H, fl, nfft, what="filter", tol_db=1.0):
    """After synthesis: the FIR's passband level (median over the bins within 20 dB of its
    peak, 20 Hz-16 kHz) against the designed spectrum H; RuntimeError beyond tol_db."""
    a = np.abs(H)
    m = (fl >= 20.0) & (fl <= 16000.0)
    m &= a >= 0.1 * np.max(a[m]) if m.any() and np.max(a[m]) > 0 else m
    if not m.any():
        return
    Hr = np.fft.rfft(h, nfft)
    err = float(np.median(pdb(np.abs(Hr[m]) ** 2) - pdb(a[m] ** 2)))
    if abs(err) > tol_db:
        raise RuntimeError(f"{what}: the synthesised FIR's passband is {err:+.1f} dB off the design "
                           f"({len(h)} taps): the delay or the response doesn't fit the filter length")


def fir_response(h, nfft=1 << 20, fs=FS):
    return np.fft.rfftfreq(nfft, 1 / fs), np.fft.rfft(h, nfft)


def fir_peak_db(h, nfft=1 << 20):
    """Largest gain of the FIR on a dense grid (a few bins per Hz: close to the engine's
    certified sine bound for these smooth filters)."""
    _, H = fir_response(h, nfft)
    return float(dsp.db(np.max(np.abs(H))))


def fir_gain_below(h, f_hz, nfft=1 << 20, fs=FS):
    """Largest gain (dB) of the FIR below f_hz (Audivane's subsonic warning: > 0.1 dB)."""
    fl, H = fir_response(h, nfft, fs)
    m = (fl > 0) & (fl < f_hz)
    return float(dsp.db(np.max(np.abs(H[m]))))


def gauss_lp(fl, f6):
    """Zero-phase Gaussian low-pass, -6 dB at f6 (an analysis view: about 1 ms long in time
    at f6 = 200 Hz, so it doesn't smear a pre-response)."""
    return np.exp(-np.log(2) * (np.asarray(fl) / f6) ** 2)


def pre_response(h, delay, fs=FS, lp_hz=None, env_ms=1.0):
    """Pre-response of a FIR before its bulk delay `delay` (samples): how early (ms before
    the delay) its envelope first reaches -40 and -60 dB re the envelope's peak, and the
    energy before `delay - 1 ms` re the total (dB). The envelope is the RMS over env_ms (a
    Hilbert envelope has 1/t tails around a low-passed pulse). lp_hz: look at the response
    low-passed there (Gaussian, -6 dB at lp_hz; the bass part's own pre-response)."""
    x = np.asarray(h, float)
    if lp_hz:
        n = 2 * len(x)
        fl = np.fft.rfftfreq(n, 1 / fs)
        x = np.fft.irfft(np.fft.rfft(x, n) * gauss_lp(fl, lp_hz), n)[: len(h)]
    k = max(1, int(env_ms * fs / 1e3))
    env = np.sqrt(np.convolve(x ** 2, np.ones(k) / k, mode="same"))
    rel = dsp.db(env / env.max())
    out = {}
    for lev in (40, 60):
        above = np.nonzero(rel[:delay] > -lev)[0]
        out[f"first_above_m{lev}_ms"] = float((delay - above[0]) / fs * 1e3) if len(above) else 0.0
    j = delay - int(fs / 1e3)
    out["energy_before_db"] = float(10 * np.log10(np.sum(x[:j] ** 2) / np.sum(x ** 2) + 1e-30))
    return out



def apply(ir, h, delay):
    """IR convolved with FIR h, shifted back by the filter's bulk delay (integer samples), so
    time zero stays where it was. Same length as ir."""
    y = fftconvolve(ir, h)
    return y[delay: delay + len(ir)]


BANDS = [(25, 40), (40, 80), (80, 160), (160, 300), (300, 1000), (1000, 4000), (4000, 8000),
         (8000, 16000)]


def band_stats(f, curves_db, t_db, weights, bands=BANDS, centre=0):
    """Per band, deviations from the target t_db (absolute, dB):
    dev_avg: RMS over the band of the weighted power average's deviation;
    dev_centre: the same for the centre position;
    dev_pos: RMS over positions and the band (each position's own deviation);
    spread: the positions' std (RMS over the band); a correction common to all positions
    cannot change it (only time-domain effects such as the mixed-phase part can).
    curves_db: [pos, f], already smoothed."""
    c = np.asarray(curves_db)
    w = np.asarray(weights, float)
    avg = pdb((w[:, None] * 10 ** (c / 10)).sum(0) / w.sum())
    out = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        out.append({
            "band": [lo, hi],
            "dev_avg_db": float(np.sqrt(np.mean((avg[m] - t_db[m]) ** 2))),
            "dev_centre_db": float(np.sqrt(np.mean((c[centre, m] - t_db[m]) ** 2))),
            "dev_pos_db": float(np.sqrt(np.mean((c[:, m] - t_db[m]) ** 2))),
            "spread_db": float(np.sqrt(np.mean(np.var(c[:, m], axis=0)))),
        })
    return out



def balance_bass(f, r_db, gains, f_lo, p):
    """Match L and R in the bass: where one corrected channel (response + correction, smoothed
    over balance_oct) is louder than the other, cut it by the difference, fading out over
    bass_hi and near the low limit. Cuts only, so the filters' boosts and peak don't grow."""
    c = {ch: smooth_log(f, r_db[ch] + gains[ch], p.balance_oct) for ch in gains}
    diff = c["L"] - c["R"]
    w = (1 - xfade(f, *p.bass_hi)) * low_fade(f, f_lo)
    out = dict(gains)
    out["L"] = gains["L"] - np.clip(diff, 0, None) * w
    out["R"] = gains["R"] - np.clip(-diff, 0, None) * w
    return out



def bundle_row_gains(cols, rate, below_hz):
    """Match the engine's certified row peak and sampled subsonic gain at this rate."""
    length = max(len(c) for c in cols)
    peak_grid = min(1 << 22, max(16, dsp.next_pow2(64 * length)))
    low_grid = min(1 << 21, max(16, dsp.next_pow2(max(4 * length, 2 * rate))))
    grid = max(peak_grid, low_grid)
    mag = np.zeros(grid // 2 + 1)
    for col in cols:
        if len(col) > grid:
            # Folding preserves the evaluation at every FFT bin.
            folded = col[:grid].copy()
            for offset in range(grid, len(col), grid):
                chunk = col[offset:offset + grid]
                folded[:len(chunk)] += chunk
            col = folded
        mag += np.abs(np.fft.rfft(col, grid))
    bins = max(1, min(low_grid // 2 + 1, int(np.ceil(below_hz * low_grid / rate))))
    low = mag[::grid // low_grid][:bins].max()
    if 4 * length > peak_grid:
        # The engine uses the row's L1 bound when it cannot use four bins per tap.
        return sum(np.abs(c).sum() for c in cols), None, low
    peak_bins = mag[::grid // peak_grid]
    k = int(np.argmax(peak_bins))
    # Bernstein's inequality bounds the squared peak between samples of the grid.
    x = np.pi * (length - 1) / peak_grid
    return peak_bins[k] / np.sqrt(1 - 0.5 * x * x), k * rate / peak_grid, low


BUNDLE_BOOST_CAP_DB = 12.0
BUNDLE_BOOST_TOLERANCE_DB = 0.01


def check_bundle(path, channels=2, max_boost_db=BUNDLE_BOOST_CAP_DB, subsonic_hz=20.0, main_device=None,
                 output_headroom_db=None):
    """Check a manifest the way Audivane's bundle_load does (shape, every IR a readable WAV
    with the channel it names, ranges; a follower names its device, each once, not the main
    device), plus the convolution guards on every part's rows (boost cap; subsonic warning:
    > 0.1 dB below subsonic_hz; a row sums its entries in phase, as the engine's bound does).
    Each row's headroom need: its peak gain on a full-scale sine (>= 0 dB); over
    output_headroom_db (the chain's output.headroom_db, when known) it warns of clipping
    with the limiter off, as the engine does. Returns (errors, warnings, info per part:
    "master" or the follower's device -> out -> peak)."""
    from scipy.io import wavfile
    errs, warns, rows = [], [], {}
    try:
        with open(path) as fh:
            m = json.load(fh)
    except (OSError, ValueError) as e:
        return [f"{path}: {e}"], [], {}
    if os.path.getsize(path) > (1 << 20):
        errs.append("manifest larger than 1 MiB")
    for k, typ in (("bundle_version", int), ("label", str), ("design_rate_hz", int), ("devices", list)):
        if not isinstance(m.get(k), typ):
            errs.append(f"{k} missing or not {typ.__name__}")
    if errs:
        return errs, warns, rows
    if m["bundle_version"] != 1:
        errs.append(f"bundle_version {m['bundle_version']} != 1")
    lab = m["label"].strip()
    if not (1 <= len(lab) <= 128) or any(ord(c) < 32 or 127 <= ord(c) < 160 for c in lab):
        errs.append("label must be 1 to 128 characters without control characters")
    if not (8000 <= m["design_rate_hz"] <= 768000):
        errs.append(f"design_rate_hz {m['design_rate_hz']} out of range")
    if "notes" in m and m["notes"] is not None and not isinstance(m["notes"], str):
        errs.append("notes must be a string")
    if not m["devices"]:
        errs.append("devices is empty")
    d0 = os.path.dirname(os.path.abspath(path))
    masters = 0
    followers = set()
    for i, d in enumerate(m["devices"]):
        at = f"devices[{i}]"
        if d.get("role") not in ("master", "follower"):
            errs.append(f"{at}.role must be master or follower")
            continue
        g = float(d.get("gain_db", 0.0))
        if not (-60 <= g <= 24):
            errs.append(f"{at}.gain_db out of -60..24")
        if d["role"] == "master":
            masters += 1
            if float(d.get("trim_ms", 0.0)) != 0.0:
                errs.append(f"{at}.trim_ms must be 0 on the master")
        else:
            dev = str(d.get("device") or "").strip()
            if not dev:
                errs.append(f"{at}.device is missing")
            elif dev in followers:
                errs.append(f"{at}: follower {dev} listed twice")
            elif dev == "master" or (main_device and dev == main_device):
                errs.append(f"{at}: follower {dev} is the main device")
            followers.add(dev)
            if abs(float(d.get("trim_ms", 0.0))) > 50:
                errs.append(f"{at}.trim_ms out of -50..50")
        mat = d.get("matrix")
        if not isinstance(mat, list) or not mat:
            errs.append(f"{at}.matrix is empty")
            continue
        seen = set()
        acc = {}
        for j, e in enumerate(mat):
            ate = f"{at}.matrix[{j}]"
            try:
                ii, oo = int(e["in"]), int(e["out"])
            except (KeyError, TypeError, ValueError):
                errs.append(f"{ate}: in/out missing")
                continue
            if not (0 <= ii < channels and 0 <= oo < channels):
                errs.append(f"{ate}: in {ii} out {oo} outside 0..{channels - 1}")
            if (ii, oo) in seen:
                errs.append(f"{ate}: in {ii} out {oo} listed twice")
            seen.add((ii, oo))
            eg = float(e.get("gain_db", 0.0))
            if not (-60 <= eg <= 24):
                errs.append(f"{ate}.gain_db out of -60..24")
            ir = e.get("ir")
            if not ir:
                errs.append(f"{ate}.ir is empty")
                continue
            p = ir if os.path.isabs(ir) else os.path.join(d0, ir)
            try:
                fs, x = wavfile.read(p)
            except (OSError, ValueError) as ex:
                errs.append(f"{ate}.ir {p}: {ex}")
                continue
            if fs != m["design_rate_hz"]:
                errs.append(f"{ate}: WAV rate {fs} != design_rate_hz {m['design_rate_hz']}")
                continue
            nch = 1 if x.ndim == 1 else x.shape[1]
            c = e.get("channel")
            if c is None and nch != 1:
                errs.append(f"{ate}: {p} has {nch} channels: name one with channel")
                continue
            if c is not None and c >= nch:
                errs.append(f"{ate}.channel {c}: {p} has {nch} channel(s)")
                continue
            col = (x if x.ndim == 1 else x[:, c]).astype(float)
            if x.dtype.kind == "i":
                col /= 2.0 ** (8 * x.dtype.itemsize - 1)
            col = col * 10 ** ((g + eg) / 20)
            acc.setdefault(oo, []).append(col)
        part = "master" if d["role"] == "master" else str(d.get("device") or f"follower {i}")
        pre = "" if d["role"] == "master" else f"follower {part}: "
        if acc:
            rows[part] = {}
            for oo, cols in acc.items():
                peak_lin, at_hz, low = bundle_row_gains(cols, m["design_rate_hz"], subsonic_hz)
                peak, sub = float(dsp.db(peak_lin)), float(dsp.db(low))
                rows[part][oo] = {"peak_db": peak, "below_subsonic_db": sub, "peak_hz": at_hz,
                                  "entries": len(cols), "headroom_needed_db": round(max(peak, 0.0), 2)}
                if output_headroom_db is not None and peak > output_headroom_db + 0.01:
                    near = f" (bin peak near {at_hz:.0f} Hz)" if at_hz is not None else ""
                    warns.append(f"{pre}out {oo}: needs up to {peak:.1f} dB headroom{near}, over the "
                                 f"{output_headroom_db:g} dB output headroom: loud passages can clip with the limiter off")
                if peak > max_boost_db + BUNDLE_BOOST_TOLERANCE_DB:
                    errs.append(f"{pre}out {oo}: boosts up to {peak:+.1f} dB, over the {max_boost_db:+.1f} dB cap")
                if sub > 0.1:
                    warns.append(f"{pre}out {oo}: {sub:+.2f} dB below {subsonic_hz:g} Hz (subsonic warning"
                                 + (f"; {len(cols)} entries summed in phase" if len(cols) > 1 else "") + ")")
    if masters > 1:
        errs.append("a second master part")
    return errs, warns, rows


def params_dict(p):
    params = asdict(p)
    if p.target_knots:
        for key in ("tilt_db_oct", "tilt_ref_hz", "bass_shelf_db", "bass_shelf_band"):
            del params[key]
    else:
        del params["target_knots"]  # preserve legacy snapshots and crossover keys
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}


__all__ = [n for n in dir() if not n.startswith("_")] + ["replace"]
