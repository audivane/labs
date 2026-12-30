"""Compare decay using the rendered paths and a measured noise reference."""
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import resample_poly

from . import design as D, modal, ringing

DOWNSAMPLE = 16
RATE = D.FS // DOWNSAMPLE
FFT_SIZE = 8192
OCTAVE_WIDTH = 1 / 6
T20_MARGIN_S = 0.020

# Use overlapping 1/6-octave bands, with coverage beyond both ends of the ring range.
CENTRES = 40.0 * 2 ** (np.arange(-5, 43) / 12)
WINDOWS = ((0, 60), (100, 400), (-350, -50))


def frequencies(modal_info):
    modes = (modal_info or {}).get("modes", [])
    return np.unique(np.r_[CENTRES, [row["f"] for row in modes if CENTRES[0] <= row["f"] <= CENTRES[-1]]])


@dataclass
class DecayState:
    frequencies: np.ndarray
    early_power: np.ndarray
    late_power: np.ndarray
    clear: np.ndarray
    weights: np.ndarray
    irs: list = field(repr=False)
    arrivals: list = field(repr=False)
    _t20: dict = field(default_factory=dict, repr=False)

    def t20(self, i):
        if i not in self._t20:
            f = self.frequencies[i]
            lo, hi = f * 2 ** (-OCTAVE_WIDTH / 2), f * 2 ** (OCTAVE_WIDTH / 2)
            values = np.full(len(self.irs), np.nan)
            for pos in np.flatnonzero(self.clear[:, i]):
                values[pos] = modal.t20(self.irs[pos], self.arrivals[pos], lo, hi, fs=RATE)
            self._t20[i] = values
        return self._t20[i]


def measure(irs, arrivals, weights, f):
    """Per-position band powers and noise qualification for lazy T20 fits."""
    use = np.asarray(weights) > 0
    weights = np.asarray(weights, float)[use]
    irs = [resample_poly(y, 1, DOWNSAMPLE) for y, keep in zip(irs, use, strict=True) if keep]
    arrivals = [t / DOWNSAMPLE for t, keep in zip(arrivals, use, strict=True) if keep]
    bins = np.fft.rfftfreq(FFT_SIZE, 1 / RATE)
    lo = np.searchsorted(bins, f * 2 ** (-OCTAVE_WIDTH / 2))
    hi = np.searchsorted(bins, f * 2 ** (OCTAVE_WIDTH / 2))
    powers = np.full((len(WINDOWS), len(irs), len(f)), np.nan)
    for pos, (y, t) in enumerate(zip(irs, arrivals, strict=True)):
        anchor = int(round(t))
        for i, (a, b) in enumerate(WINDOWS):
            start, end = anchor + round(a * RATE / 1000), anchor + round(b * RATE / 1000)
            if start < 0 or end > len(y):
                continue
            window = np.hanning(end - start)
            if i == 0:
                # Include the direct arrival at full weight, then taper at the end.
                window[:len(window) // 2] = 1.0
            spectrum = np.fft.rfft(y[start:end] * window, FFT_SIZE)
            summed = np.r_[0.0, np.cumsum(np.abs(spectrum) ** 2)]
            powers[i, pos] = (summed[hi] - summed[lo]) / ((hi - lo) * np.sum(window ** 2))
    early, raw, noise = powers
    clear = np.isfinite(early) & (raw >= noise * 10 ** (ringing.NOISE_MARGIN_DB / 10)) & (raw > 0)
    return DecayState(f, early, raw - noise, clear, weights, irs, arrivals)


def paired_t20(before, after, i, within=None):
    """Use common fitted positions covering at least half the positions and weight."""
    t0, t1 = before.t20(i), after.t20(i)
    use = np.isfinite(t0) & np.isfinite(t1)
    if within is not None:
        use &= within
    if not use.any() or 2 * use.sum() < len(use) or 2 * before.weights[use].sum() < before.weights.sum():
        return None
    return use, float(np.median(t0[use])), float(np.median(t1[use]))


def metrics(before, after, i, use, t0, t1):
    w = before.weights[use]
    early0, early1 = (D.pdb(np.average(s.early_power[use, i], weights=w)) for s in (before, after))
    late0, late1 = (D.pdb(np.average(s.late_power[use, i], weights=w)) for s in (before, after))
    return {"frequency_hz": round(float(before.frequencies[i]), 2),
            "positions": int(use.sum()),
            "t20_before_s": round(t0, 4), "t20_after_s": round(t1, 4),
            "early_change_db": round(float(early1 - early0), 3),
            "late_change_db": round(float(late1 - late0), 3),
            "late_relative_before_db": round(float(late0 - early0), 3),
            "late_relative_after_db": round(float(late1 - early1), 3)}


def render(an, p, firs, f, channels=("L", "R")):
    from .design3 import combined_ir
    delay = int(round(p.delay_ms * D.FS / 1e3))
    return {ch: measure([combined_ir(q, ch, firs, delay, sub_outputs=an.sub_outputs,
                                     main_outputs=an.main_outputs) for q in an.positions],
                        [q.arrival[ch] for q in an.positions], an.weights, f)
            for ch in channels}


def advisory(an, p, designs, info):
    """Compare final decay with the uncorrected system and attribute material increases."""
    from . import design3 as D3
    f = frequencies(info["modal"])
    before = render(an, p, None, f)
    crossover = None
    plain = not info.get("bass_opt") or info["bass_opt"].get("plain")
    for v, item in designs.items():
        final = render(an, p, item["firs"], f)
        off = None if p.ring_cut_db else final
        without_modal = None
        response_stage = "response and phase correction" if item["gd"] is not None else "response correction"
        for ch in ("L", "R"):
            start, end = before[ch], final[ch]
            for i in np.flatnonzero((start.clear & end.clear).any(axis=0)):
                pair = paired_t20(start, end, i)
                if pair is None:
                    continue
                use, t0, t1 = pair
                if t1 - t0 < T20_MARGIN_S:
                    continue
                if off is None:
                    off = render(an, p, info["decay_reference"](v, include_modal=True), f)
                stages = {}
                correction = paired_t20(start, off[ch], i, within=use)
                if correction is None or correction[2] - correction[1] >= T20_MARGIN_S:
                    if plain and info["xm"] is not None and crossover is None:
                        crossover = render(an, p, D3.paths(an, p, info), f)
                    previous = start
                    if crossover is not None:
                        stages["crossover, alignment and sub level"] = paired_t20(previous, crossover[ch], i, within=use)
                        previous = crossover[ch]
                    if plain and any(info["modal_sections"].values()) and without_modal is None:
                        without_modal = render(an, p, info["decay_reference"](v, include_modal=False), f)
                    if without_modal is not None:
                        stages[response_stage] = paired_t20(previous, without_modal[ch], i, within=use)
                        stages["modal EQ"] = paired_t20(without_modal[ch], off[ch], i, within=use)
                    else:
                        name = response_stage if plain else "combined correction"
                        stages[name] = paired_t20(previous, off[ch], i, within=use)
                if p.ring_cut_db:
                    stages["ring cuts"] = paired_t20(off[ch], end, i, within=use)
                causes, stage_t20 = [], {}
                for name, stage in stages.items():
                    if stage is None:
                        continue
                    seats, a, b = stage
                    stage_t20[name] = {"positions": int(seats.sum()), "before_s": round(a, 4), "after_s": round(b, 4)}
                    if b - a >= T20_MARGIN_S:
                        causes.append(name)
                row = metrics(start, end, i, use, t0, t1)
                row.update(variant=v, channel=ch, causes=causes or ["combined correction"],
                           stage_t20_s=stage_t20)
                yield row


def warning_text(rows):
    """Describe the worst increase in each contiguous range with the same attribution."""
    groups = []
    for row in rows:
        current = groups[-1] if groups else []
        previous = current[-1] if current else None
        if (previous and all(row[k] == previous[k] for k in ("variant", "channel", "causes"))
                and row["frequency_hz"] / previous["frequency_hz"] <= 2 ** (1 / 8)):
            current.append(row)
        else:
            groups.append([row])
    for group in groups:
        worst = max(group, key=lambda r: r["t20_after_s"] - r["t20_before_s"])
        lo, hi = group[0]["frequency_hz"], group[-1]["frequency_hz"]
        band = f"{lo:.0f}-{hi:.0f} Hz (largest rise at {worst['frequency_hz']:.0f} Hz)" if lo != hi else f"{lo:.0f} Hz"
        cause = " and ".join(worst["causes"])
        yield (f"For {worst['variant']} {worst['channel']}, predicted T20 at {band} rises from "
               f"{worst['t20_before_s']:.3f} to {worst['t20_after_s']:.3f} s with {cause}. "
               f"Absolute late power changes {worst['late_change_db']:+.2f} dB.")
