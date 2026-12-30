"""Turn a capture into time-referenced impulse responses.

Time zero is where the reference channel's timing chirp arrives at the detection input
(the mic for an acoustic reference, or a loopback/Y-split input for an electrical one).
The two chirps (before and after the sweeps) also give the playback-vs-capture clock
drift, which is removed by resampling the capture onto the stimulus timeline.
"""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import dsp, signals


@dataclass
class SweepBatch:
    """Shared stimulus and results for one take with one detector and window setup."""
    channels: list[int]
    sweep: np.ndarray
    chirp: np.ndarray
    events: dict
    results: dict = field(default_factory=dict, init=False, repr=False)
    _capture: np.ndarray | None = field(default=None, init=False, repr=False)
    _window: tuple | None = field(default=None, init=False, repr=False)


def process(cap, fs, cfg, mic_ch, det_ch=None, ir_pre_s=0.4, ir_len_s=1.5, harmonics=(2, 3), *, batch=None):
    det_ch = mic_ch if det_ch is None else det_ch
    if batch is None:
        batch = SweepBatch([mic_ch], *signals.build(cfg)[1:])
    window = (fs, det_ch, ir_pre_s, ir_len_s, tuple(harmonics), cfg["f1"], cfg["f2"], cfg["gap_s"])
    if batch.results and (batch._capture is not cap or batch._window != window):
        raise ValueError("a sweep batch is bound to one take, detector and analysis window")
    if not batch.results:
        batch._capture, batch._window = cap, window
        batch.results = _process_batch(cap, fs, cfg, batch, det_ch, ir_pre_s, ir_len_s, harmonics)
    return batch.results[mic_ch]


def _process_batch(cap, fs, cfg, batch, det_ch, ir_pre_s, ir_len_s, harmonics):
    sweep, chirp, ev = batch.sweep, batch.chirp, batch.events
    y_det = cap[:, det_ch]

    # the playback may start anywhere in the capture: take the first chirp found
    A, snrA = dsp.find_first_pulse(y_det, chirp)
    if snrA < 25:
        raise RuntimeError(f"timing chirp A not found (SNR {snrA:.0f} dB): muted DAC, wrong channel or level?")
    span = ev["refB"] - ev["refA"]
    guess = A + span
    win = int(500e-6 * span) + int(0.02 * fs)
    Bc, snrB = dsp.find_pulse(y_det, chirp, int(guess - win), int(guess + win + len(chirp)))
    if snrB < 25 or guess + win + len(chirp) > len(y_det):
        raise RuntimeError(f"timing chirp B not found (SNR {snrB:.0f} dB) or capture too short")
    # refine B-A by correlating the two captured chirps with each other
    pad = int(0.003 * fs)
    ia, ib = int(round(A)), int(round(Bc))
    # band-limited to the chirp's own band first: bass in these windows (a room's decay, the
    # sub's sweep tail) can be several times the chirp's level and pull a raw correlation
    # hundreds of samples off (seen as a few hundred ppm of false "drift")
    sos = butter(4, [1500.0, min(18000.0, 0.45 * fs)], "bandpass", fs=fs, output="sos")
    wa = sosfiltfilt(sos, y_det[ia - pad: ia + len(chirp) + pad])
    wb = sosfiltfilt(sos, y_det[ib - pad: ib + len(chirp) + pad])
    d = dsp.rel_delay(wa, wb)
    B = A + (ib - ia) + d  # d is relative to the windows, which start at the rounded positions
    drift = (B - A) / span - 1.0
    # the captured chirps are stretched by the clock drift; against the unstretched template
    # that biases the arrival by about drift x chirp length (0.09 samples at 37 ppm), so
    # re-detect A with the template stretched by the measured drift (B - A is unaffected)
    n_s = int(np.ceil(len(chirp) * (1 + drift))) + 1
    chirp_s = dsp.frac_interp(chirp, np.arange(n_s) / (1 + drift))
    A2, _ = dsp.find_pulse(y_det, chirp_s, ia - pad, ia + len(chirp) + pad)
    B, A = B + (A2 - A), A2
    timing = dict(refA_pos=float(A), refB_pos=float(B), drift_ppm=float(drift * 1e6),
                ref_snr_db=[snrA, snrB], refine_vs_coarse=float(B - Bc))

    def to_cap(s):
        return A + (np.asarray(s, float) - ev["refA"]) * (1 + drift)

    n0, n1 = ev["noise"]
    s_first = ev["sweeps"][0]["start"]
    s_last = ev["sweeps"][-1]["start"] + ev["sweep_n"]
    noise = slice(int(to_cap(n0)), int(to_cap(n1)))
    active = slice(int(to_cap(s_first)), int(to_cap(s_last)))

    L = ev["L"]
    pre = int((L * np.log(max(harmonics, default=2) + 0.6) + 0.1) * fs)
    pre = max(pre, int(ir_pre_s * fs) + 1)
    tail = int((ir_len_s + 0.05) * fs)
    gap = int(cfg["gap_s"] * fs)
    if pre >= gap or tail >= gap:
        raise ValueError(f"gap_s too short for the windows (pre {pre / fs:.2f}s, tail {tail / fs:.2f}s)")
    i_pre, i_len = int(ir_pre_s * fs), int(ir_len_s * fs)

    mics = cap[:, batch.channels].T
    per = {ch: {} for ch in batch.channels}
    for sw in ev["sweeps"]:
        s = sw["start"]
        idx = np.arange(s - pre, s + ev["sweep_n"] + tail)
        seg = dsp.frac_interp(mics, to_cap(idx))
        responses = dsp.deconvolve(seg, sweep * sw["amp"], cfg["f1"] * 0.5, cfg["f2"], fs)
        for ch, h in zip(batch.channels, responses):
            # Keep only the requested windows from the padded deconvolution.
            lin = h[pre - i_pre: pre + i_len].copy()
            harm = {}
            for n in harmonics:
                c = pre - int(round(L * np.log(n) * fs))
                lo = c - int(L * np.log((n + 0.5) / n) * fs)
                hi = c + int(L * np.log(n / (n - 0.5)) * fs)
                harm[n] = (h[lo:hi].copy(), c - lo)
            per[ch].setdefault(sw["target"], []).append((lin, harm))

    results = {}
    for ch, mic in zip(batch.channels, mics):
        info = dict(timing, ir_pre_samples=i_pre)
        info["noise_rms_dbfs"] = float(dsp.db(np.sqrt(np.mean(mic[noise] ** 2))))
        info["mic_peak_dbfs"] = float(dsp.db(np.max(np.abs(mic[active]))))
        info["clipped"] = bool(info["mic_peak_dbfs"] > -0.5)
        results[ch] = _summarise(per[ch], fs, harmonics, i_pre), info
    return results


def _summarise(per, fs, harmonics, i_pre):
    out = {}
    for name, reps in per.items():
        irs = np.array([r[0] for r in reps])
        avg = irs.mean(axis=0)
        harms = {n: np.stack([r[1][n][0] for r in reps]) for n in harmonics}
        hn = {n: windows.mean(axis=0) for n, windows in harms.items()}
        # peak = the IR's analytic-envelope maximum: polarity-independent, so a response with
        # two near-equal lobes of opposite sign (an inverting DAC) can't flip between them
        pk_f, _, pk_ph = dsp.envelope_peak(avg)
        pk = int(round(pk_f))
        tail_rms = np.sqrt(np.mean(avg[-int(0.2 * fs):] ** 2))
        out[name] = {
            "ir": avg, "irs": irs, "harm": hn, "harms": harms,
            "harm_c": {n: reps[0][1][n][1] for n in harmonics},
            "peak_ms": (pk_f - i_pre) / fs * 1e3,
            "peak_phase_deg": float(np.degrees(pk_ph)),
            "peak_to_tail_db": float(dsp.db(np.abs(avg[pk]) / (tail_rms + 1e-30))),
        }
    return out


def early_repeat_lags(irs, fs, peak):
    """Signed early arrival lags, indexed by the two repeat numbers being compared."""
    if len(irs) < 2 or fs <= 2500:
        return {}
    sos = butter(3, (1000, min(8000, 0.45 * fs)), "bandpass", fs=fs, output="sos")
    start = max(0, peak - round(0.024 * fs))
    stop = min(irs.shape[1], peak + round(0.006 * fs))
    tail = min(round(0.1 * fs), irs.shape[1] - stop)
    if stop - start < max(24, round(0.006 * fs)) or tail < round(0.01 * fs):
        return {}
    early = sosfiltfilt(sos, irs[:, start:stop], axis=1)
    noise = sosfiltfilt(sos, irs[:, -tail:], axis=1)
    # Ignore filter edge transients when measuring the noise.
    trim = round(0.002 * fs)
    noise_rms = np.sqrt(np.mean(noise[:, trim:-trim] ** 2, axis=1))
    before, after = round(0.00035 * fs), round(0.00165 * fs)
    narrow_limit, wide_limit = round(0.0005 * fs), round(0.002 * fs)
    lo = max(before + wide_limit, peak - start - round(0.020 * fs))
    hi = min(stop - start - after - wide_limit, peak - start + round(0.002 * fs))
    if hi <= lo:
        return {}

    onsets = []
    for ir, rms in zip(early, noise_rms):
        search = np.abs(ir[lo:hi])
        candidates = np.flatnonzero(search > max(0.25 * search.max(), 10 * rms))
        onsets.append(lo + int(candidates[0]) if len(candidates) else None)

    lags = {}
    for i, j in combinations(range(len(irs)), 2):
        a, b = early[i], early[j]
        onset = onsets[i]
        if onset is None:
            continue
        ref = a[onset - before:onset + after]
        search = b[onset - before - wide_limit:onset + after + wide_limit]
        energy = np.correlate(search ** 2, np.ones(len(ref)), mode="valid")
        norm = np.maximum(np.sqrt(np.dot(ref, ref) * energy), 1e-30)
        corr = np.correlate(search, ref, mode="valid") / norm
        pad = wide_limit - narrow_limit
        narrow = corr[pad:pad + 2 * narrow_limit + 1]
        k = int(np.argmax(narrow))
        if (0 < k < len(narrow) - 1 and narrow[k] >= 0.8
                and np.max(np.abs(search[pad + k:pad + k + len(ref)])) >= 10 * noise_rms[j]):
            lags[i, j] = float(dsp.real_peak(narrow, k) - narrow_limit)
            continue

        # A wider window can match a different room reflection. Require a
        # strong peak consistent with the two independently detected onsets.
        k = int(np.argmax(corr))
        if (0 < k < len(corr) - 1 and corr[k] >= 0.90 and onsets[j] is not None
                and abs((onsets[j] - onset) - (k - wide_limit)) <= round(0.00035 * fs)
                and np.max(np.abs(search[k:k + len(ref)])) >= 10 * noise_rms[j]):
            lags[i, j] = float(dsp.real_peak(corr, k) - wide_limit)
    return lags
