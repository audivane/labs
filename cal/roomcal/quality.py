"""Measurement quality from recovered impulse responses and capture levels."""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite, log

import numpy as np

from . import process

LOUD_SPIKE_DBFS = -6.0
MOVE_SAMPLES_48K = 2.0
COMMON_SHIFT_SAMPLES_48K = 1.0
GAIN_NOTICE_DB = 0.25
MIN_BAND_SNR_DB = 10.0
BAND_ERROR_MARGIN = 3.0
MAIN_BANDS = ((40, 80), (80, 160), (160, 1000), (1000, 16000))
SUB_BANDS = ((20, 40), (40, 80), (80, 160))


def finite_value(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def finite_values(values):
    return {key: number for key, value in values.items() if (number := finite_value(value)) is not None}


@dataclass
class BandLevel:
    bounds: tuple[int, int]
    db: np.ndarray
    snr_db: np.ndarray
    error_db: np.ndarray

    @property
    def name(self):
        return f"{self.bounds[0]}-{self.bounds[1]}"


def repeat_timing(repeats, targets, pre, fs):
    lags = {}
    if pre is not None:
        for name, irs in repeats.items():
            peak_ms = targets.get(name, {}).get("peak_ms")
            if name != "S" and peak_ms is not None and np.isfinite(peak_ms):
                peak = round(pre + peak_ms * fs / 1000)
                lags[name] = process.early_repeat_lags(irs, fs, peak)

    left, right = lags.get("L", {}), lags.get("R", {})
    paired = [(left[pair], right[pair]) for pair in left if pair in right]
    stats, problems, warnings = {}, [], []
    scale = fs / 48000
    stereo = "L" in targets and "R" in targets
    incomplete = False
    if stereo:
        count = max((len(a) for ch, a in repeats.items() if ch in ("L", "R")), default=0)
        for i, j in combinations(range(count), 2):
            pair = (i, j)
            label = f"repeats {i + 1} and {j + 1}"
            if pair in left and pair in right:
                continue
            incomplete = True
            if pair in left or pair in right:
                ch = "L" if pair in left else "R"
                warnings.append(f"Only {ch} arrival could be compared between {label} "
                                f"(shift {lags[ch][pair]:+.2f} samples).")
            else:
                warnings.append(f"L/R arrivals could not be compared between {label}.")
    if paired:
        differential = max((l - r for l, r in paired), key=abs)
        common = max(((l + r) / 2 for l, r in paired), key=abs)
        stats.update(lr_shift_samples=differential, common_shift_samples=common)
        if abs(differential) > MOVE_SAMPLES_48K * scale:
            problems.append(f"The mic moved between repeats (L/R arrival difference changed by "
                            f"{abs(differential):.2f} samples). Hold it still and retry.")
        if abs(common) > COMMON_SHIFT_SAMPLES_48K * scale and not problems:
            warnings.append(f"Both arrivals shifted by about {abs(common):.2f} samples between repeats. "
                            "Check capture timing if this repeats.")
    for name, a in repeats.items():
        if name == "S" or (stereo and name in ("L", "R")):
            continue
        for i, j in combinations(range(len(a)), 2):
            lag = lags.get(name, {}).get((i, j))
            label = f"repeats {i + 1} and {j + 1}"
            if lag is None:
                warnings.append(f"{name} arrival could not be compared between {label}.")
            elif abs(lag) > COMMON_SHIFT_SAMPLES_48K * scale:
                warnings.append(f"{name} arrival shifted by {abs(lag):.2f} samples between {label}. "
                                "Check capture timing and keep the mic still.")
    return stats, problems, warnings, incomplete


def band_levels(irs, fs, bands):
    """Band power and its uncertainty in each repeat, using the late IR as noise."""
    n = irs.shape[1]
    window_len = min(round(0.2 * fs), n // 8)
    if window_len < 2:
        return []
    f = np.fft.rfftfreq(n, 1 / fs)
    power = abs(np.fft.rfft(irs, axis=1)) ** 2 / n
    late = irs[:, -4 * window_len:].reshape(len(irs), 4, window_len)
    window = np.hanning(window_len)
    noise_f = np.fft.rfftfreq(window_len, 1 / fs)
    noise = abs(np.fft.rfft(late * window, axis=2)) ** 2 / max(np.sum(window ** 2), 1e-30)
    levels = []
    for lo, hi in bands:
        bins = (f >= lo) & (f < hi)
        noise_bins = (noise_f >= lo) & (noise_f < hi)
        if not bins.any() or not noise_bins.any():
            continue
        measured = np.maximum(power[:, bins].mean(axis=1), 1e-30)
        windows = noise[:, :, noise_bins].mean(axis=2)
        floor = np.maximum(windows.mean(axis=1), 1e-30)
        signal = np.maximum(measured - floor, 1e-30)
        # The first term is power variance across independent FFT bins. Late
        # windows add the measured dispersion of the floor in each repeat.
        variance = (floor ** 2 + 2 * floor * signal) / bins.sum() + windows.var(axis=1)
        error_db = (10 / log(10)) * np.sqrt(variance) / measured
        levels.append(BandLevel((lo, hi), 10 * np.log10(measured), 10 * np.log10(signal / floor), error_db))
    return levels


def separate_bands(a, b):
    return a[1] <= b[0] or b[1] <= a[0]


def reference_gain(anchors, candidate):
    """Return the gain and its margin from agreeing bands outside the candidate."""
    other = [(bounds, change, margin) for bounds, change, margin in anchors if separate_bands(bounds, candidate)]
    if len(other) < 2:
        return None
    centre = float(np.median([change for _, change, _ in other]))
    agreed = [anchor for anchor in other if abs(anchor[1] - centre) <= GAIN_NOTICE_DB + anchor[2]]
    if any(separate_bands(a, b) for (a, *_), (b, *_) in combinations(agreed, 2)):
        # Bound the median's uncertainty by the largest contributing margin.
        return float(np.median([change for _, change, _ in agreed])), max(margin for _, _, margin in agreed)
    return None


def repeat_levels(repeats, fs):
    levels = {ch: band_levels(irs, fs, SUB_BANDS if ch == "S" else MAIN_BANDS)
              for ch, irs in repeats.items()}
    raw, spread, notices, evidence = {}, {}, {}, {}
    gains, retries = [], []
    count = max((len(irs) for irs in repeats.values()), default=0)
    has_mains = any(ch != "S" for ch in repeats)
    for first, second in combinations(range(count), 2):
        bands, anchors, drift_anchors = [], [], []
        for ch, channel in levels.items():
            for band in channel:
                if second >= len(band.db):
                    continue
                change = float(band.db[second] - band.db[first])
                snr = min(band.snr_db[first], band.snr_db[second])
                margin = BAND_ERROR_MARGIN * np.hypot(band.error_db[first], band.error_db[second])
                if not all(isfinite(value) for value in (change, snr, margin)):
                    continue
                bands.append((ch, band, change, snr, margin))
                if snr >= MIN_BAND_SNR_DB and (ch != "S" or not has_mains):
                    anchors.append((band.bounds, change, margin))
                    if band.bounds[0] >= (40 if ch == "S" else 160):
                        drift_anchors.append(anchors[-1])
        # Prefer the passband. A low crossover can leave only the two
        # lowest bands above the noise. If all reliable ranges agree,
        # their common gain alone is not evidence of a change in shape.
        if len({bounds for bounds, *_ in drift_anchors}) < 2:
            drift_anchors = anchors
        shared_gain = None
        if any(separate_bands(a, b) for (a, *_), (b, *_) in combinations(drift_anchors, 2)):
            drift = float(np.median([change for _, change, _ in drift_anchors]))
            if all(abs(change - drift) <= GAIN_NOTICE_DB + margin for _, change, margin in drift_anchors):
                if abs(drift) >= GAIN_NOTICE_DB:
                    gains.append(drift)
                shared_gain = drift, max(margin for _, _, margin in drift_anchors)

        references = {bounds: reference_gain(anchors, bounds) for bounds in {band.bounds for _, band, *_ in bands}}
        strong = []
        for ch, band, change, snr, margin in bands:
            reference = references[band.bounds] or shared_gain
            gain, gain_margin = reference or (0.0, 0.0)
            residual = change - gain
            key = (ch, band.name)
            if abs(change) > abs(raw.get(key, 0)) or key not in raw:
                raw[key] = change
            spread[ch] = max(spread.get(ch, 0), abs(residual))
            minimum = 0.25 if ch != "S" and band.bounds[0] >= 160 else 0.6
            if abs(residual) <= minimum:
                continue
            confident = snr >= MIN_BAND_SNR_DB and abs(residual) > minimum + margin
            adjustment = " after accounting for overall level" if reference else ""
            measured = f"{ch} {band.name} Hz changed {residual:+.2f} dB between repeats{adjustment}."
            if confident:
                if abs(residual) > minimum + np.hypot(margin, gain_margin):
                    strong.append((band.bounds, measured))
                if abs(residual) > abs(evidence.get(key, 0)):
                    evidence[key] = residual
            previous = notices.get(key)
            if previous is None or (confident, abs(residual)) > previous[:2]:
                message = (f"{measured} Check the mic and nearby noise if it repeats." if confident
                           else f"{measured} Noise could explain the change. Recheck this band in a quieter room.")
                notices[key] = (confident, abs(residual), message)

        # Changes in the same frequency range on multiple channels are still a
        # single band change. A retry requires distinct bands in the same pair.
        for (a, left), (b, right) in combinations(strong, 2):
            if separate_bands(a, b):
                retries.append((left, right))
                break

    diagnostics = {ch: {"spread_db": round(value, 2)} for ch, value in spread.items()}
    for (ch, band), value in raw.items():
        diagnostics[ch][band] = round(value, 2)
    warnings = [message for _, _, message in notices.values()]
    if gains:
        gain = max(gains, key=abs)
        warnings.insert(0, f"Overall level drifted {gain:+.2f} dB between repeats. Check capture gain if it persists.")
    problems = []
    if retries:
        first, second = retries[0]
        problems.append(f"Repeat response changed across multiple bands. {first} {second} "
                        "Hold the mic still, quiet the room and retry.")
    return diagnostics, evidence, problems, warnings


def assess(meta, repeats, *, invalid_ir=()):
    """Assess a run from its metadata and individual IRs, without capture I/O."""
    info, targets = meta.get("info", {}), meta.get("targets", {})
    rate = finite_value(meta.get("cfg", {}).get("fs", 48000))
    peak = finite_value(info.get("mic_peak_dbfs"))
    noise = finite_value(info.get("noise_rms_dbfs"))
    clip = bool(info.get("clipped"))
    problems, warnings = [], []
    if rate is None or rate < 1:
        problems.append("The capture sample rate is invalid. Measure again.")
        rate = 48000
    fs = int(rate)
    if info.get("mic_peak_dbfs") is not None and peak is None:
        warnings.append("Mic peak level could not be verified. Check the capture level.")
    if info.get("noise_rms_dbfs") is not None and noise is None:
        warnings.append("Capture noise level could not be verified.")
    if clip:
        peak_text = "" if peak is None else f" (mic peak {peak:.1f} dBFS)"
        problems.append(f"clipped capture{peak_text}. Lower the level and retry.")
    elif peak is not None and peak > LOUD_SPIKE_DBFS:
        problems.append(f"loud spike (mic peak {peak:.1f} dBFS). Check the room and capture, then retry.")
    if not targets:
        problems.append("no measured targets in the run")
    bad_responses = set(invalid_ir)
    bad_responses.update(ch for ch, a in repeats.items() if a.ndim != 2 or not a.size or not np.isfinite(a).all())
    for ch in sorted(bad_responses):
        problems.append(f"{ch} response could not be read. Measure again.")
    repeats = {ch: a for ch, a in repeats.items() if ch not in bad_responses and len(a) >= 2}
    timings = {ch: {"peak_ms": finite_value(t.get("peak_ms"))} for ch, t in targets.items()}
    for ch, t in timings.items():
        if "peak_ms" in targets[ch] and t["peak_ms"] is None:
            warnings.append(f"{ch} arrival time could not be verified.")
    timing, timing_problems, timing_warnings, incomplete = repeat_timing(
        repeats, timings, finite_value(info.get("ir_pre_samples")), fs)
    diagnostics, band_evidence, band_problems, band_warnings = repeat_levels(repeats, fs)
    problems.extend(timing_problems + band_problems)
    warnings.extend(timing_warnings + band_warnings)
    if peak is not None and noise is not None and peak - noise < 30:
        warnings.append(f"low level over the noise ({peak - noise:.0f} dB). Raise the level or lower the noise.")
    arrivals = {ch: round(t["peak_ms"], 4) for ch, t in timings.items() if t["peak_ms"] is not None}
    shifts = [timing["lr_shift_samples"]] if timing else []
    return {"status": "bad" if problems else "good", "problems": problems, "warnings": warnings,
            "arrivals_ms": arrivals, "mic_peak_dbfs": None if peak is None else round(peak, 1),
            "repeats_db": diagnostics, "clip": clip, "shifts": shifts, "fs": fs, "repeat_timing": timing,
            "timing_move": bool(timing_problems), "timing_incomplete": incomplete, "band_retry": bool(band_problems),
            "responses_invalid": bool(bad_responses),
            "band_evidence": {f"{ch} {band}": value for (ch, band), value in band_evidence.items()}}
