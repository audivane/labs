"""Portable capture profiles (`.avcapture` v1) from a measured stereo session.

A capture profile is a privacy-preserving snapshot of what a system-plus-room
measured at a set of listening positions: the frequency-dependent-windowed
(FDW), weighted-power-averaged stereo response, normalised relative to the
500 Hz to 2 kHz band, plus per-channel balance, timing, reflection, decay and
repeatability summaries.

This module is standalone (`python -m roomcal.capture_profile`); it does not
touch `roomcal.cli`. An `.avcapture` file is a zip archive containing exactly
two entries, `manifest.json` and `target.csv`. The manifest is allowlisted:
only the fields validated in `_validate_manifest` may appear, and none of them
is a path, a device name, a serial, a timestamp or a personal identifier.

See `docs/capture-profiles.md` for the format and the method.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import re
import stat
import sys
import tempfile
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__, capture_guidance, design as D, modal

FORMAT = "avcapture"
FORMAT_VERSION = 1
CHANNELS = ("L", "R")

GRID_MIN_HZ = 10.0
GRID_MAX_HZ = 24000.0
GRID_PPO = 96
NORM_BAND_HZ = (500.0, 2000.0)
TARGET_MIN_POINTS = 2
TARGET_MAX_POINTS = 4096
TARGET_MAX_HZ = 24000.0
TARGET_CLIP_DB = 24.0
SMOOTH_BASS_OCT = 1.0 / 6.0
SMOOTH_TONAL_OCT = 1.0 / 3.0
SMOOTH_BASS_HI_HZ = (200.0, 1000.0)
NULL_SUPPRESS_ABOVE_HZ = 200.0
NULL_FLOOR_BELOW_BROAD_DB = 6.0
BROAD_OCT = 1.0

BAND_LABELS = tuple(f"{lo}-{hi}" for lo, hi in D.BANDS)
DECAY_CENTRES_HZ = (40, 50, 63, 80, 100, 125, 160, 200, 250)
DECAY_LABELS = tuple(str(c) for c in DECAY_CENTRES_HZ)

ARCHIVE_ENTRIES = ("manifest.json", "target.csv")
MAX_ARCHIVE_BYTES = 32 << 20
MAX_MANIFEST_BYTES = 1 << 20
MAX_TARGET_BYTES = 1 << 20

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


@dataclass
class CaptureProfile:
    manifest: dict
    frequencies: np.ndarray
    gains_db: np.ndarray


# --------------------------------------------------------------------------
# small helpers

def _r(value):
    """A finite float rounded for the manifest (and -0.0 normalised)."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"non-finite value {value!r}")
    v = round(v, 6)
    return 0.0 if v == 0 else v


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _check_keys(obj, allowed, where):
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: expected an object")
    keys = set(obj)
    if keys != set(allowed):
        missing = sorted(set(allowed) - keys)
        extra = sorted(keys - set(allowed))
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"unknown {extra}")
        raise ValueError(f"{where}: " + ", ".join(parts))


def _finite(value, where):
    if not _is_number(value):
        raise ValueError(f"{where}: expected a finite number")
    return float(value)


def _band_means_db(f, curve_db):
    out = {}
    for (lo, hi), label in zip(D.BANDS, BAND_LABELS, strict=True):
        m = (f >= lo) & (f < hi)
        if not m.any():
            raise ValueError(f"grid has no points in band {label}")
        out[label] = _r(np.mean(curve_db[m]))
    return out


def _stats(values):
    """Median and interquartile range of a non-empty finite sequence."""
    a = np.asarray(values, float)
    if not len(a) or not np.all(np.isfinite(a)):
        raise ValueError("summary of empty or non-finite values")
    return {"median": _r(np.median(a)),
            "iqr": _r(np.percentile(a, 75) - np.percentile(a, 25))}


# --------------------------------------------------------------------------
# response pipeline

def _suppressed_db(f, power):
    """dB of a power response with comb/null suppression.

    Gaussian smoothing in log frequency (1/6 octave in the bass to 1/3 octave
    in the treble), then, above 200 Hz, a floor 6 dB below the 1-octave broad
    level so a narrow reflection null cannot pull the profile down by more
    than that. The floor fades in between 200 and 400 Hz.
    """
    power = np.asarray(power, float)
    if power.shape != f.shape or not np.all(np.isfinite(power)) or np.any(power < 0):
        raise ValueError("power response must be finite, non-negative and on the grid")
    widths = D.width_profile(f, SMOOTH_BASS_OCT, SMOOTH_TONAL_OCT, *SMOOTH_BASS_HI_HZ)
    smoothed_db = D.pdb(D.smooth_log(f, power, widths))
    broad_db = D.pdb(D.smooth_log(f, power, BROAD_OCT))
    w = D.xfade(f, NULL_SUPPRESS_ABOVE_HZ, 400.0)
    return (1.0 - w) * smoothed_db + w * np.maximum(smoothed_db, broad_db - NULL_FLOOR_BELOW_BROAD_DB)


def _validate_ir(ir, where):
    a = np.asarray(ir, float)
    if a.ndim != 1 or len(a) < 1024:
        raise ValueError(f"{where}: IR must be 1-D with at least 1024 samples")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{where}: IR contains non-finite samples")
    return a


def _validate_positions(positions, fs):
    if not positions:
        raise ValueError("no positions")
    if len(positions) > 1000:
        raise ValueError("too many positions")
    for i, pos in enumerate(positions):
        where = f"position {i + 1}"
        weight = getattr(pos, "weight", 1.0)
        if not _is_number(weight) or float(weight) <= 0:
            raise ValueError(f"{where}: weight must be finite and positive")
        if not isinstance(getattr(pos, "ir", None), Mapping) or not isinstance(getattr(pos, "arrival", None), Mapping):
            raise ValueError(f"{where}: ir and arrival must be channel mappings")
        for ch in CHANNELS:
            if ch not in pos.ir or ch not in pos.arrival:
                raise ValueError(f"{where}: missing channel {ch}")
            ir = _validate_ir(pos.ir[ch], f"{where} {ch}")
            arrival = pos.arrival[ch]
            if not _is_number(arrival):
                raise ValueError(f"{where} {ch}: arrival is not finite")
            if not (0 <= float(arrival) <= len(ir) - int(0.08 * fs)):
                raise ValueError(f"{where} {ch}: arrival leaves no room for the direct sound and reflections")
            pos.ir[ch] = ir


def _reflection_stats(positions, fs):
    """Per channel, median over positions of early/late energy ratios and the
    strongest reflection in 5 to 80 ms after the direct sound (dB re the
    direct window's peak)."""
    direct_n = int(round(0.005 * fs))
    early_end = int(round(0.050 * fs))
    late_end = int(round(0.250 * fs))
    refl_end = int(round(0.080 * fs))
    per_channel = {ch: [] for ch in CHANNELS}
    for pos in positions:
        for ch in CHANNELS:
            ir = pos.ir[ch]
            a = int(round(float(pos.arrival[ch])))
            direct = ir[a:a + direct_n]
            energy = float(np.dot(direct, direct))
            if energy <= 0:
                raise ValueError("an IR has no direct sound at its arrival")
            early = ir[a + direct_n:a + early_end]
            late = ir[a + early_end:a + late_end]
            window = ir[a + direct_n:a + refl_end]
            if not len(window):
                raise ValueError("an IR is too short after its arrival for reflections")
            k = int(np.argmax(np.abs(window)))
            per_channel[ch].append({
                "early": 10.0 * math.log10(float(np.dot(early, early)) / energy + 1e-30),
                "late": 10.0 * math.log10(float(np.dot(late, late)) / energy + 1e-30),
                "strongest_db": 20.0 * math.log10(float(np.abs(window[k])) /
                                                   (float(np.max(np.abs(direct))) + 1e-30) + 1e-30),
                "strongest_delay_ms": (direct_n + k) / fs * 1e3,
            })
    out = {}
    for ch in CHANNELS:
        rows = per_channel[ch]
        out[ch] = {
            "early_ratio_db": _stats([r["early"] for r in rows]),
            "late_ratio_db": _stats([r["late"] for r in rows]),
            "strongest_reflection_db": _stats([r["strongest_db"] for r in rows]),
            "strongest_reflection_delay_ms": _stats([r["strongest_delay_ms"] for r in rows]),
        }
    return out


def _decay_stats(positions, fs):
    """Median narrow-band Schroeder T20 per channel and band, where measurable.

    A band is null (with a position count of 0) when no position has a tail
    long enough (1 s after the arrival) and a decay more than 25 dB above its
    noise floor (`roomcal.modal.t20`); it is not estimated from short data.
    """
    values = {ch: {label: [] for label in DECAY_LABELS} for ch in CHANNELS}
    for pos in positions:
        for ch in CHANNELS:
            ir = pos.ir[ch]
            arrival = float(pos.arrival[ch])
            if len(ir) - arrival < fs:
                continue
            for centre, label in zip(DECAY_CENTRES_HZ, DECAY_LABELS, strict=True):
                lo = centre * 2 ** (-1.0 / 6.0)
                hi = centre * 2 ** (1.0 / 6.0)
                try:
                    t20 = modal.t20(ir, arrival, lo, hi, fs=fs)
                except (ValueError, RuntimeError):
                    continue
                if t20 is not None and math.isfinite(float(t20)) and float(t20) > 0:
                    values[ch][label].append(float(t20))
    decay, counts = {}, {}
    for ch in CHANNELS:
        decay[ch] = {label: (_r(np.median(v)) if v else None) for label, v in values[ch].items()}
        counts[ch] = {label: len(v) for label, v in values[ch].items()}
    return decay, counts


def _band_rms_spread(f, curves_db):
    """RMS over each band of the per-frequency std across rows of curves_db."""
    if len(curves_db) < 2:
        return {label: 0.0 for label in BAND_LABELS}
    std = np.std(np.asarray(curves_db, float), axis=0, ddof=1)
    out = {}
    for (lo, hi), label in zip(D.BANDS, BAND_LABELS, strict=True):
        m = (f >= lo) & (f < hi)
        out[label] = _r(np.sqrt(np.mean(std[m] ** 2)))
    return out


def _repeatability(f, repeats, positions, fs):
    """Spread across repeated sweeps at the same position, where stored.

    `repeats` is aligned with `positions`; each entry maps a channel to its
    repeated IRs (possibly empty). Returns (manifest section, sweeps list).
    """
    sweeps = []
    jobs = []          # (pos index, channel, ir)
    for i, item in enumerate(repeats or []):
        if item is not None and not isinstance(item, Mapping):
            raise ValueError(f"repeats for position {i + 1} must be a channel mapping or None")
        counts = []
        for ch in CHANNELS:
            irs = (item or {}).get(ch) or []
            irs = [_validate_ir(y, f"repeat of position {i + 1} {ch}") for y in irs]
            counts.append(len(irs))
            if len(irs) >= 2:
                jobs.extend((i, ch, y) for y in irs)
        sweeps.append(max(counts) if counts else 0)
    while len(sweeps) < len(positions):
        sweeps.append(0)
    bands = {ch: {label: None for label in BAND_LABELS} for ch in CHANNELS}
    if jobs:
        for i, ch, y in jobs:
            if len(y) - float(positions[i].arrival[ch]) < int(0.08 * fs):
                raise ValueError(f"repeat of position {i + 1} {ch} is too short after its arrival")
        grouped = {}
        for (i, ch, _), spec in zip(jobs, D.fdw_many([(y, float(positions[i].arrival[ch]))
                                                      for i, ch, y in jobs], f, fs), strict=True):
            db = _suppressed_db(f, np.abs(spec) ** 2)
            m = (f >= NORM_BAND_HZ[0]) & (f <= NORM_BAND_HZ[1])
            grouped.setdefault((i, ch), []).append(db - float(np.mean(db[m])))
        per = {}
        for (i, ch), curves in grouped.items():
            per.setdefault(ch, []).append(_band_rms_spread(f, curves))
        positions_with = len({i for i, _ch in grouped})
        for ch, rows in per.items():
            for label in BAND_LABELS:
                bands[ch][label] = _r(np.median([row[label] for row in rows]))
    else:
        positions_with = 0
    section = {
        "available": positions_with > 0,
        "positions_with_repeats": int(positions_with),
        "sweeps_per_position": [int(n) for n in sweeps],
        "channels": {ch: {"bands_db": bands[ch]} for ch in CHANNELS},
    }
    return section, sweeps


def _ir_content_hash(positions, repeats):
    digest = hashlib.sha256()
    for pos in positions:
        for ch in CHANNELS:
            a = np.ascontiguousarray(pos.ir[ch], float)
            digest.update(len(a).to_bytes(8, "little"))
            digest.update(a.tobytes())
    for item in repeats or []:
        for ch in CHANNELS:
            for y in (item or {}).get(ch) or []:
                a = np.ascontiguousarray(y, float)
                digest.update(len(a).to_bytes(8, "little"))
                digest.update(a.tobytes())
    return digest.hexdigest()


def build_profile(positions, repeats=None, *, fs=D.FS, measurements_sha256=None, mic_cal=None):
    """Build (manifest, frequencies, gains_db) from design positions.

    `positions` are `roomcal.design.Position` objects (or duck-typed equivalents
    with `ir`, `arrival` and `weight`). `repeats`, when given, is aligned with
    them. The returned gains are the stereo (L+R power-averaged) response,
    suppressed and normalised so its mean over 500 Hz to 2 kHz is 0 dB, clipped
    to +-24 dB for `target.csv`.
    """
    if not isinstance(fs, int) or isinstance(fs, bool) or not (8000 <= fs <= 768000):
        raise ValueError(f"sample rate {fs!r} out of range")
    source = list(positions)
    positions = []
    for pos in source:
        copied = copy.copy(pos)
        if isinstance(getattr(pos, "ir", None), Mapping):
            copied.ir = dict(pos.ir)
        positions.append(copied)
    _validate_positions(positions, fs)
    repeats = list(repeats) if repeats is not None else [None] * len(positions)
    if len(repeats) != len(positions):
        raise ValueError("repeats must align with positions")

    grid = D.grid(GRID_MIN_HZ, GRID_MAX_HZ, GRID_PPO)
    grid = grid[grid <= GRID_MAX_HZ]  # design.grid's last point can pass the nominal edge
    weights = np.array([float(p.weight) for p in positions], float)
    jobs = [(pos.ir[ch], float(pos.arrival[ch])) for ch in CHANNELS for pos in positions]
    spectra = D.fdw_many(jobs, grid, fs)
    n = len(positions)
    per_position_power = {ch: np.array([np.abs(spectra[k * n + i]) ** 2 for i in range(n)])
                          for k, ch in enumerate(CHANNELS)}
    power = {ch: (weights[:, None] * per_position_power[ch]).sum(0) / weights.sum() for ch in CHANNELS}
    stereo_power = 0.5 * (power["L"] + power["R"])

    curve_db = {ch: _suppressed_db(grid, power[ch]) for ch in CHANNELS}
    stereo_db = _suppressed_db(grid, stereo_power)
    norm_mask = (grid >= NORM_BAND_HZ[0]) & (grid <= NORM_BAND_HZ[1])
    stereo_offset = float(np.mean(stereo_db[norm_mask]))

    frequencies = np.array([round(float(v), 6) for v in grid], float)
    gains = np.array([round(float(np.clip(v, -TARGET_CLIP_DB, TARGET_CLIP_DB)), 6)
                      for v in stereo_db - stereo_offset], float)
    _validate_target_arrays(frequencies, gains)

    # Per-position spread: each position normalised by its own norm-band mean.
    spread = {}
    for ch in CHANNELS:
        curves = []
        for i in range(n):
            db = _suppressed_db(grid, per_position_power[ch][i])
            curves.append(db - float(np.mean(db[norm_mask])))
        spread[ch] = _band_rms_spread(grid, curves)

    reflections = _reflection_stats(positions, fs)
    decay, decay_counts = _decay_stats(positions, fs)
    repeatability, _sweeps = _repeatability(grid, repeats, positions, fs)

    delays = [(float(p.arrival["R"]) - float(p.arrival["L"])) / fs * 1e3 for p in positions]
    delay_stats = _stats(delays)
    channel_band = {ch: _band_means_db(grid, curve_db[ch] - stereo_offset) for ch in CHANNELS}
    balance_bands = {label: _r(channel_band["L"][label] - channel_band["R"][label])
                     for label in BAND_LABELS}
    cal_info = mic_cal or {"used": False, "points": 0, "fingerprint_sha256": None}

    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "provenance": {
            "tool": "roomcal.capture_profile",
            "roomcal_version": str(__version__),
            "sample_rate_hz": int(fs),
            "measurements_sha256": measurements_sha256 or _ir_content_hash(positions, repeats),
            "mic_cal": cal_info,
        },
        "method": {
            "grid_min_hz": _r(GRID_MIN_HZ),
            "grid_max_hz": _r(GRID_MAX_HZ),
            "points_per_octave": GRID_PPO,
            "fdw": "roomcal.design.default_cycles",
            "average": "weighted_power",
            "smoothing_bass_oct": _r(SMOOTH_BASS_OCT),
            "smoothing_tonal_oct": _r(SMOOTH_TONAL_OCT),
            "smoothing_bass_hi_hz": [_r(SMOOTH_BASS_HI_HZ[0]), _r(SMOOTH_BASS_HI_HZ[1])],
            "null_suppression_above_hz": _r(NULL_SUPPRESS_ABOVE_HZ),
            "null_floor_below_broad_db": _r(NULL_FLOOR_BELOW_BROAD_DB),
            "broad_oct": _r(BROAD_OCT),
            "norm_band_hz": [_r(NORM_BAND_HZ[0]), _r(NORM_BAND_HZ[1])],
            "target_clip_db": _r(TARGET_CLIP_DB),
        },
        "target": {
            "file": "target.csv",
            "columns": ["frequency_hz", "gain_db"],
            "points": int(len(frequencies)),
            "min_hz": _r(frequencies[0]),
            "max_hz": _r(frequencies[-1]),
        },
        "positions": {
            "count": int(n),
            "weights": [_r(w) for w in weights],
        },
        "timing": {
            "lr_delay_ms_median": delay_stats["median"],
            "lr_delay_ms_iqr": delay_stats["iqr"],
            "lr_delay_ms_min": _r(min(delays)),
            "lr_delay_ms_max": _r(max(delays)),
            "per_position_ms": [_r(v) for v in delays],
        },
        "balance": {
            "norm_band_db": _r(float(np.mean(curve_db["L"][norm_mask] - curve_db["R"][norm_mask]))),
            "bands_db": balance_bands,
        },
        "channels": {
            ch: {
                "band_gain_db": channel_band[ch],
                "norm_offset_db": _r(float(np.mean(curve_db[ch][norm_mask])) - stereo_offset),
                "reflection": reflections[ch],
                "decay_t20_s": decay[ch],
                "decay_positions": decay_counts[ch],
                "position_spread_db": spread[ch],
            }
            for ch in CHANNELS
        },
        "repeatability": repeatability,
    }
    _validate_manifest(manifest)
    _validate_target_arrays(frequencies, gains)
    return manifest, frequencies, gains


# --------------------------------------------------------------------------
# validation of a manifest and a target curve

def _validate_target_arrays(frequencies, gains):
    f = np.asarray(frequencies, float)
    g = np.asarray(gains, float)
    if f.ndim != 1 or g.ndim != 1 or len(f) != len(g):
        raise ValueError("target: frequency/gain shape mismatch")
    if not (TARGET_MIN_POINTS <= len(f) <= TARGET_MAX_POINTS):
        raise ValueError(f"target: {len(f)} points outside {TARGET_MIN_POINTS}..{TARGET_MAX_POINTS}")
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(g)):
        raise ValueError("target: non-finite frequency or gain")
    if np.any(f <= 0) or np.any(f > TARGET_MAX_HZ):
        raise ValueError("target: frequencies must be > 0 and at most 24000 Hz")
    if len(f) > 1 and np.any(np.diff(f) <= 0):
        raise ValueError("target: frequencies must strictly increase")
    if np.any(np.abs(g) > TARGET_CLIP_DB):
        raise ValueError(f"target: gains must be within +- {TARGET_CLIP_DB:g} dB")


def _parse_target(text):
    lines = text.splitlines()
    if not lines or lines[0] != "frequency_hz,gain_db":
        raise ValueError("target.csv: header must be exactly 'frequency_hz,gain_db'")
    rows = lines[1:]
    if any(not line.strip() for line in rows):
        raise ValueError("target.csv: blank lines are not allowed")
    freqs, gains = [], []
    for i, line in enumerate(rows, 2):
        parts = line.split(",")
        if len(parts) != 2 or not all(_NUMBER_RE.match(p.strip()) for p in parts):
            raise ValueError(f"target.csv line {i}: expected '<frequency_hz>,<gain_db>'")
        freqs.append(float(parts[0]))
        gains.append(float(parts[1]))
    f = np.array(freqs, float)
    g = np.array(gains, float)
    _validate_target_arrays(f, g)
    return f, g


def _validate_manifest(m):
    _check_keys(m, ("format", "format_version", "provenance", "method", "target",
                    "positions", "timing", "balance", "channels", "repeatability"), "manifest")
    if m["format"] != FORMAT:
        raise ValueError(f"manifest.format must be {FORMAT!r}")
    if m["format_version"] != FORMAT_VERSION or isinstance(m["format_version"], bool):
        raise ValueError(f"manifest.format_version must be {FORMAT_VERSION}")

    prov = m["provenance"]
    _check_keys(prov, ("tool", "roomcal_version", "sample_rate_hz", "measurements_sha256", "mic_cal"),
                "provenance")
    if prov["tool"] != "roomcal.capture_profile":
        raise ValueError("provenance.tool is not roomcal.capture_profile")
    version = prov["roomcal_version"]
    if (not isinstance(version, str) or not version or len(version) > 32
            or any(ord(c) < 32 or c in "/\\" for c in version)):
        raise ValueError("provenance.roomcal_version is not a plain version string")
    rate = prov["sample_rate_hz"]
    if not isinstance(rate, int) or isinstance(rate, bool) or not (8000 <= rate <= 768000):
        raise ValueError("provenance.sample_rate_hz out of range")
    if not isinstance(prov["measurements_sha256"], str) or not _SHA256_RE.match(prov["measurements_sha256"]):
        raise ValueError("provenance.measurements_sha256 must be 64 lower-case hex characters")
    cal = prov["mic_cal"]
    _check_keys(cal, ("used", "points", "fingerprint_sha256"), "provenance.mic_cal")
    if not isinstance(cal["used"], bool) or not isinstance(cal["points"], int) or isinstance(cal["points"], bool):
        raise ValueError("provenance.mic_cal: used/points have the wrong type")
    if cal["used"]:
        if cal["points"] < 2 or not isinstance(cal["fingerprint_sha256"], str) \
                or not _SHA256_RE.match(cal["fingerprint_sha256"]):
            raise ValueError("provenance.mic_cal: a used calibration needs >= 2 points and a fingerprint")
    elif cal["points"] != 0 or cal["fingerprint_sha256"] is not None:
        raise ValueError("provenance.mic_cal: an unused calibration has 0 points and no fingerprint")

    meth = m["method"]
    _check_keys(meth, ("grid_min_hz", "grid_max_hz", "points_per_octave", "fdw", "average",
                       "smoothing_bass_oct", "smoothing_tonal_oct", "smoothing_bass_hi_hz",
                       "null_suppression_above_hz", "null_floor_below_broad_db", "broad_oct",
                       "norm_band_hz", "target_clip_db"), "method")
    expected_numbers = {
        "grid_min_hz": GRID_MIN_HZ, "grid_max_hz": GRID_MAX_HZ,
        "smoothing_bass_oct": SMOOTH_BASS_OCT, "smoothing_tonal_oct": SMOOTH_TONAL_OCT,
        "null_suppression_above_hz": NULL_SUPPRESS_ABOVE_HZ,
        "null_floor_below_broad_db": NULL_FLOOR_BELOW_BROAD_DB, "broad_oct": BROAD_OCT,
        "target_clip_db": TARGET_CLIP_DB,
    }
    for key, expected in expected_numbers.items():
        if abs(_finite(meth[key], f"method.{key}") - expected) > 1e-6:
            raise ValueError(f"method.{key} does not match the v1 method")
    if meth["points_per_octave"] != GRID_PPO:
        raise ValueError("method.points_per_octave does not match the v1 method")
    if meth["fdw"] != "roomcal.design.default_cycles" or meth["average"] != "weighted_power":
        raise ValueError("method: unknown averaging method for v1")
    for key, expected in (("smoothing_bass_hi_hz", SMOOTH_BASS_HI_HZ), ("norm_band_hz", NORM_BAND_HZ)):
        v = meth[key]
        if (not isinstance(v, list) or len(v) != 2 or not all(_is_number(x) for x in v)
                or abs(float(v[0]) - expected[0]) > 1e-6 or abs(float(v[1]) - expected[1]) > 1e-6):
            raise ValueError(f"method.{key} does not match the v1 method")

    tgt = m["target"]
    _check_keys(tgt, ("file", "columns", "points", "min_hz", "max_hz"), "target")
    if tgt["file"] != "target.csv" or tgt["columns"] != ["frequency_hz", "gain_db"]:
        raise ValueError("target: file/columns do not match the v1 format")
    if (not isinstance(tgt["points"], int) or isinstance(tgt["points"], bool)
            or not (TARGET_MIN_POINTS <= tgt["points"] <= TARGET_MAX_POINTS)):
        raise ValueError("target.points out of range")
    tmin = _finite(tgt["min_hz"], "target.min_hz")
    tmax = _finite(tgt["max_hz"], "target.max_hz")
    if not (0 < tmin < tmax <= TARGET_MAX_HZ):
        raise ValueError("target: min_hz/max_hz out of range")

    pos = m["positions"]
    _check_keys(pos, ("count", "weights"), "positions")
    count = pos["count"]
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 1000):
        raise ValueError("positions.count out of range")
    if (not isinstance(pos["weights"], list) or len(pos["weights"]) != count
            or not all(_is_number(w) and float(w) > 0 for w in pos["weights"])):
        raise ValueError("positions.weights must be one positive finite weight per position")

    tim = m["timing"]
    _check_keys(tim, ("lr_delay_ms_median", "lr_delay_ms_iqr", "lr_delay_ms_min",
                      "lr_delay_ms_max", "per_position_ms"), "timing")
    delays = tim["per_position_ms"]
    if not isinstance(delays, list) or len(delays) != count or not all(_is_number(v) for v in delays):
        raise ValueError("timing.per_position_ms must be one finite number per position")
    stats = _stats([float(v) for v in delays])
    checks = (("lr_delay_ms_median", stats["median"]), ("lr_delay_ms_iqr", stats["iqr"]),
              ("lr_delay_ms_min", min(float(v) for v in delays)),
              ("lr_delay_ms_max", max(float(v) for v in delays)))
    for key, expected in checks:
        if abs(_finite(tim[key], f"timing.{key}") - expected) > 2e-6:
            raise ValueError(f"timing.{key} is inconsistent with per_position_ms")

    chans = m["channels"]
    _check_keys(chans, CHANNELS, "channels")
    for ch in CHANNELS:
        c = chans[ch]
        _check_keys(c, ("band_gain_db", "norm_offset_db", "reflection", "decay_t20_s",
                        "decay_positions", "position_spread_db"), f"channels.{ch}")
        _check_keys(c["band_gain_db"], BAND_LABELS, f"channels.{ch}.band_gain_db")
        for label in BAND_LABELS:
            _finite(c["band_gain_db"][label], f"channels.{ch}.band_gain_db.{label}")
        _finite(c["norm_offset_db"], f"channels.{ch}.norm_offset_db")
        _check_keys(c["position_spread_db"], BAND_LABELS, f"channels.{ch}.position_spread_db")
        for label in BAND_LABELS:
            v = _finite(c["position_spread_db"][label], f"channels.{ch}.position_spread_db.{label}")
            if v < 0:
                raise ValueError(f"channels.{ch}.position_spread_db.{label} is negative")
        _check_keys(c["reflection"], ("early_ratio_db", "late_ratio_db",
                                      "strongest_reflection_db", "strongest_reflection_delay_ms"),
                    f"channels.{ch}.reflection")
        for key, st in c["reflection"].items():
            _check_keys(st, ("median", "iqr"), f"channels.{ch}.reflection.{key}")
            _finite(st["median"], f"channels.{ch}.reflection.{key}.median")
            if _finite(st["iqr"], f"channels.{ch}.reflection.{key}.iqr") < 0:
                raise ValueError(f"channels.{ch}.reflection.{key}.iqr is negative")
        delay = float(c["reflection"]["strongest_reflection_delay_ms"]["median"])
        if not (4.0 <= delay <= 81.0):
            raise ValueError(f"channels.{ch}.reflection.strongest_reflection_delay_ms out of range")
        _check_keys(c["decay_t20_s"], DECAY_LABELS, f"channels.{ch}.decay_t20_s")
        _check_keys(c["decay_positions"], DECAY_LABELS, f"channels.{ch}.decay_positions")
        for label in DECAY_LABELS:
            n = c["decay_positions"][label]
            v = c["decay_t20_s"][label]
            if not isinstance(n, int) or isinstance(n, bool) or not (0 <= n <= count):
                raise ValueError(f"channels.{ch}.decay_positions.{label} out of range")
            if v is None:
                if n != 0:
                    raise ValueError(f"channels.{ch}.decay_t20_s.{label}: null with supporting positions")
            elif not _is_number(v) or not (0 < float(v) < 3600):
                raise ValueError(f"channels.{ch}.decay_t20_s.{label} out of range")
            elif n == 0:
                raise ValueError(f"channels.{ch}.decay_t20_s.{label}: a value with no positions")

    bal = m["balance"]
    _check_keys(bal, ("norm_band_db", "bands_db"), "balance")
    _finite(bal["norm_band_db"], "balance.norm_band_db")
    _check_keys(bal["bands_db"], BAND_LABELS, "balance.bands_db")
    for label in BAND_LABELS:
        expected = float(chans["L"]["band_gain_db"][label]) - float(chans["R"]["band_gain_db"][label])
        if abs(_finite(bal["bands_db"][label], f"balance.bands_db.{label}") - expected) > 2e-6:
            raise ValueError(f"balance.bands_db.{label} is inconsistent with the channel gains")
    expected_norm = float(chans["L"]["norm_offset_db"]) - float(chans["R"]["norm_offset_db"])
    if abs(float(bal["norm_band_db"]) - expected_norm) > 2e-6:
        raise ValueError("balance.norm_band_db is inconsistent with the channel offsets")

    rep = m["repeatability"]
    _check_keys(rep, ("available", "positions_with_repeats", "sweeps_per_position", "channels"),
                "repeatability")
    if not isinstance(rep["available"], bool):
        raise ValueError("repeatability.available must be a boolean")
    sweeps = rep["sweeps_per_position"]
    if (not isinstance(sweeps, list) or len(sweeps) != count
            or not all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= 1000 for s in sweeps)):
        raise ValueError("repeatability.sweeps_per_position must be one count per position")
    npos = rep["positions_with_repeats"]
    if not isinstance(npos, int) or isinstance(npos, bool) or not (0 <= npos <= count):
        raise ValueError("repeatability.positions_with_repeats out of range")
    if rep["available"] != (npos > 0):
        raise ValueError("repeatability.available is inconsistent with positions_with_repeats")
    _check_keys(rep["channels"], CHANNELS, "repeatability.channels")
    for ch in CHANNELS:
        section = rep["channels"][ch]
        _check_keys(section, ("bands_db",), f"repeatability.channels.{ch}")
        _check_keys(section["bands_db"], BAND_LABELS, f"repeatability.channels.{ch}.bands_db")
        for label in BAND_LABELS:
            v = section["bands_db"][label]
            if v is None:
                continue
            if not _is_number(v) or float(v) < 0:
                raise ValueError(f"repeatability.channels.{ch}.bands_db.{label} out of range")
            if not rep["available"]:
                raise ValueError("repeatability: band values without available repeats")


# --------------------------------------------------------------------------
# archive reading and writing

def _no_duplicate_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"manifest: duplicate key {key!r}")
        out[key] = value
    return out


def _reject_constant(token):
    raise ValueError(f"manifest: non-finite constant {token} is not allowed")


def _read_archive(path):
    """(manifest_bytes, target_bytes) from a zip file or a directory archive."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"{p}: refusing a symlinked capture profile")
    if not p.exists():
        raise FileNotFoundError(f"no capture profile {p}")
    if p.suffix != ".avcapture":
        raise ValueError(f"{p}: a capture profile name must end in .avcapture")
    if p.is_dir():
        root = p.resolve()
        found = {}
        for dirpath, dirnames, filenames in os.walk(root):
            for name in dirnames + filenames:
                entry = Path(dirpath) / name
                if entry.is_symlink():
                    raise ValueError(f"{p}: symlinked entry {entry.relative_to(root)}")
            for name in filenames:
                rel = (Path(dirpath) / name).relative_to(root).as_posix()
                found[rel] = Path(dirpath) / name
        if set(found) != set(ARCHIVE_ENTRIES):
            raise ValueError(f"{p}: a directory capture profile holds exactly "
                             f"{sorted(ARCHIVE_ENTRIES)}")
        data = []
        for name in ARCHIVE_ENTRIES:
            entry = found[name]
            cap = MAX_MANIFEST_BYTES if name == "manifest.json" else MAX_TARGET_BYTES
            if not entry.is_file() or entry.stat().st_size > cap:
                raise ValueError(f"{p}: entry {name} is not a regular file within {cap} bytes")
            data.append(entry.read_bytes())
        return tuple(data)
    if not p.is_file():
        raise ValueError(f"{p}: not a regular file or directory")
    if p.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError(f"{p}: archive larger than {MAX_ARCHIVE_BYTES} bytes")
    try:
        with zipfile.ZipFile(p) as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            if sorted(names) != sorted(ARCHIVE_ENTRIES) or len(names) != len(set(names)):
                raise ValueError(f"{p}: archive must hold exactly {sorted(ARCHIVE_ENTRIES)}")
            out = []
            for name in ARCHIVE_ENTRIES:
                info = zf.getinfo(name)
                if info.is_dir() or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError(f"{p}: entry {name} has an unsupported form")
                if info.flag_bits & 0x1:
                    raise ValueError(f"{p}: entry {name} is encrypted")
                mode = info.external_attr >> 16
                if mode and (stat.S_ISLNK(mode) or not stat.S_ISREG(mode)):
                    raise ValueError(f"{p}: entry {name} is not a regular file")
                cap = MAX_MANIFEST_BYTES if name == "manifest.json" else MAX_TARGET_BYTES
                if info.file_size > cap:
                    raise ValueError(f"{p}: entry {name} is larger than {cap} bytes")
                with zf.open(info) as fh:
                    data = fh.read(cap + 1)
                if len(data) > cap:
                    raise ValueError(f"{p}: entry {name} is larger than {cap} bytes")
                out.append(data)
            return tuple(out)
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"{p}: not a readable .avcapture archive ({exc})") from exc


def load_profile(path):
    """Load and fully validate a `.avcapture` zip file (or directory form)."""
    profile, _ = load_profile_with_target(path)
    return profile


def load_profile_with_target(path):
    """Return the validated profile and its exact CSV text for session import."""
    manifest_bytes, target_bytes = _read_archive(path)
    if len(manifest_bytes) > MAX_MANIFEST_BYTES or len(target_bytes) > MAX_TARGET_BYTES:
        raise ValueError("archive entries are too large")
    try:
        manifest_text = manifest_bytes.decode("utf-8")
        target_text = target_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("archive entries must be UTF-8 text") from exc
    try:
        manifest = json.loads(manifest_text, object_pairs_hook=_no_duplicate_object,
                                parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"manifest.json: {exc}") from exc
    _validate_manifest(manifest)
    frequencies, gains = _parse_target(target_text)
    tgt = manifest["target"]
    if tgt["points"] != len(frequencies):
        raise ValueError("manifest target.points does not match target.csv")
    if abs(float(tgt["min_hz"]) - float(frequencies[0])) > 1e-6 * max(1.0, float(frequencies[0])) \
            or abs(float(tgt["max_hz"]) - float(frequencies[-1])) > 1e-6 * max(1.0, float(frequencies[-1])):
        raise ValueError("manifest target min/max does not match target.csv")
    return CaptureProfile(manifest, frequencies, gains), target_text


def _serialize(manifest, frequencies, gains):
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    lines = ["frequency_hz,gain_db"]
    lines.extend(f"{float(f):.6f},{float(g):.6f}" for f, g in zip(frequencies, gains, strict=True))
    return manifest_bytes, ("\n".join(lines) + "\n").encode()


def _write_archive(dest, manifest_bytes, target_bytes):
    dest = Path(dest)
    if dest.suffix != ".avcapture":
        raise ValueError(f"{dest}: destination must end in .avcapture")
    if dest.is_symlink() or dest.exists():
        raise ValueError(f"{dest}: destination already exists (refusing to overwrite)")
    parent = dest.parent if str(dest.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        raise ValueError(f"{dest}: destination already exists (refusing to overwrite)")
    fd, tmp_name = tempfile.mkstemp(prefix=".avcapture-", suffix=".tmp", dir=parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            with zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
                for name, data in zip(ARCHIVE_ENTRIES, (manifest_bytes, target_bytes), strict=True):
                    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                    info.create_system = 3
                    info.external_attr = 0o100600 << 16
                    info.compress_type = zipfile.ZIP_DEFLATED
                    zf.writestr(info, data)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp, dest)
    except FileExistsError as exc:
        raise ValueError(f"{dest}: destination already exists (refusing to overwrite)") from exc
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------
# session input

def _position_names(names):
    out = []
    for raw in names or []:
        for token in str(raw).split(","):
            token = token.strip()
            if token.endswith(".json"):
                token = token[:-5]
            if not _NAME_RE.match(token):
                raise ValueError(f"bad position name {token!r}: use letters, digits, '_' or '-'")
            out.append(token)
    if len(out) != len(set(out)):
        raise ValueError("duplicate position names")
    return out


def _safe_session(session, names):
    root = Path(session)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"session {root}: not a directory")
    root = root.resolve()
    centre = "p01"
    saved = root / "session.json"
    if saved.is_symlink() or (saved.exists() and not saved.is_file()):
        raise ValueError("session.json must be a regular file, not a symlink")
    if saved.is_file():
        from .server.session import Session
        # Query the saved measurements directly. No migration of verification
        # routes or access to external design bundles is needed here.
        try:
            state = Session(json.loads(saved.read_text(encoding="utf-8")))
            included, centre = state.design_positions()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid session.json: {exc}") from exc
        if not centre:
            raise ValueError("session needs an included, usable seat measurement")
        stems = _position_names(names) if names else _position_names(included)
        if not stems or not set(stems).issubset(included):
            raise ValueError("select only included, usable seat and spread measurements")
    elif names:
        stems = _position_names(names)
    else:
        stems = [p.stem for p in sorted(root.glob("p[0-9][0-9].json"))]
        if not stems:
            raise ValueError(f"session: no pNN.json measurements in {root}")
    digest = hashlib.sha256()
    for stem in stems:
        for suffix in (".json", ".npz"):
            path = root / f"{stem}{suffix}"
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"session: measurement {stem}{suffix} is missing, "
                                 "not a regular file, or a symlink")
            if path.resolve().parent != root:
                raise ValueError(f"session: measurement {stem}{suffix} escapes the session folder")
            digest.update(suffix.encode() + b"\0")
            with path.open("rb") as fh:
                digest.update(hashlib.file_digest(fh, "sha256").digest())
    return root, stems, centre, digest.hexdigest()


def _read_cal(path):
    """A validated REW-style mic calibration as (frequencies, dB)."""
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"calibration {p}: not a regular file (symlinks are refused)")
    freqs, gains = [], []
    for line in p.read_text(encoding="utf-8", errors="strict").splitlines():
        parts = line.replace(",", " ").split()
        try:
            value = [float(t) for t in parts[:2]]
        except (ValueError, IndexError):
            continue
        if len(value) == 2:
            freqs.append(value[0])
            gains.append(value[1])
    f = np.array(freqs, float)
    g = np.array(gains, float)
    if len(f) < 2 or not np.all(np.isfinite(f)) or not np.all(np.isfinite(g)):
        raise ValueError(f"calibration {p}: needs at least two finite frequency/gain points")
    if np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError(f"calibration {p}: frequencies must be positive and strictly increasing")
    return f, g


def _cal_info(cal):
    if cal is None:
        return {"used": False, "points": 0, "fingerprint_sha256": None}
    f, g = cal
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(f, float).tobytes())
    digest.update(b"\0")
    digest.update(np.ascontiguousarray(g, float).tobytes())
    return {"used": True, "points": int(len(f)), "fingerprint_sha256": digest.hexdigest()}


def _load_repeats(root, stems, cal):
    """Repeated-sweep IRs (`irs_L`/`irs_R`) from each position's npz, calibration removed."""
    h = D.cal_fir(cal, D.FS) if cal is not None else None
    out = []
    for stem in stems:
        item = {ch: [] for ch in CHANNELS}
        try:
            with np.load(root / f"{stem}.npz") as z:
                for ch in CHANNELS:
                    key = f"irs_{ch}"
                    if key not in z.files:
                        continue
                    arr = np.asarray(z[key], float)
                    if arr.ndim != 2 or arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
                        raise ValueError(f"stored repeats for {stem} {ch} are not finite 2-D IRs")
                    if h is not None:
                        from scipy.signal import fftconvolve
                        arr = np.array([fftconvolve(y, h)[:len(y)] for y in arr])
                    item[ch] = [np.array(y, float) for y in arr]
        except (OSError, ValueError) as exc:
            raise ValueError(f"session: cannot read repeats of {stem}: {exc}") from exc
        out.append(item)
    return out


def create_profile(session, dest, positions=None, cal=None):
    """Create DEST.avcapture from a session folder; returns the manifest."""
    dest = Path(dest)
    if dest.suffix != ".avcapture":
        raise ValueError(f"{dest}: destination must end in .avcapture")
    if dest.is_symlink() or dest.exists():
        raise ValueError(f"{dest}: destination already exists (refusing to overwrite)")
    root, stems, centre, measurements_sha256 = _safe_session(session, positions)
    if cal is None:
        default = root / "mic-cal.txt"
        if default.exists() or default.is_symlink():
            cal = default
    cal_pair = _read_cal(cal) if cal is not None and str(cal) != "none" else None
    try:
        loaded = D.load_session(root, names=stems, centre=centre, cal=cal_pair)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid session: {exc}") from exc
    if [p.name for p in loaded] != stems:
        raise ValueError("session: loaded positions do not match the requested positions")
    repeats = _load_repeats(root, stems, cal_pair)
    manifest, frequencies, gains = build_profile(
        loaded, repeats, fs=D.FS, measurements_sha256=measurements_sha256,
        mic_cal=_cal_info(cal_pair))
    manifest_bytes, target_bytes = _serialize(manifest, frequencies, gains)
    _write_archive(dest, manifest_bytes, target_bytes)
    return manifest


# --------------------------------------------------------------------------
# comparison

def _coerce_profile(value):
    if isinstance(value, CaptureProfile):
        _validate_manifest(value.manifest)
        _validate_target_arrays(value.frequencies, value.gains_db)
        tgt = value.manifest["target"]
        if tgt["points"] != len(value.frequencies) \
                or abs(float(tgt["min_hz"]) - float(value.frequencies[0])) > 1e-6 \
                or abs(float(tgt["max_hz"]) - float(value.frequencies[-1])) > 1e-6:
            raise ValueError("profile target arrays do not match its manifest")
        return value
    return load_profile(value)


def _target_bands(a, b):
    fa, ga = a.frequencies, a.gains_db
    fb, gb = b.frequencies, b.gains_db
    overlap = (fa >= fb[0]) & (fa <= fb[-1])
    gb_on_a = np.interp(np.log(fa[overlap]), np.log(fb), gb)
    diff = gb_on_a - ga[overlap]
    fo = fa[overlap]
    bands = {}
    for (lo, hi), label in zip(D.BANDS, BAND_LABELS, strict=True):
        m = (fo >= lo) & (fo < hi)
        if m.sum() >= 2:
            bands[label] = {"mean_delta_db": _r(np.mean(diff[m])),
                            "rms_delta_db": _r(np.sqrt(np.mean(diff[m] ** 2))),
                            "points": int(m.sum())}
        else:
            bands[label] = {"mean_delta_db": None, "rms_delta_db": None, "points": int(m.sum())}
    overall = {"mean_delta_db": (_r(np.mean(diff)) if len(diff) else None),
               "rms_delta_db": (_r(np.sqrt(np.mean(diff ** 2))) if len(diff) else None)}
    return overall, bands, int(overlap.sum())


def compare_profiles(first, second):
    """Structured B-minus-A comparison of two capture profiles.

    Accepts paths or loaded `CaptureProfile` objects. Raises ValueError when
    the captures are incomparable (for example different sample rates).
    """
    a = _coerce_profile(first)
    b = _coerce_profile(second)
    ma, mb = a.manifest, b.manifest
    rate_a = ma["provenance"]["sample_rate_hz"]
    rate_b = mb["provenance"]["sample_rate_hz"]
    if rate_a != rate_b:
        raise ValueError(f"incomparable: sample rates {rate_a} Hz and {rate_b} Hz differ")

    overall, target_bands, overlap_points = _target_bands(a, b)
    channels = {}
    for ch in CHANNELS:
        ca, cb = ma["channels"][ch], mb["channels"][ch]

        def repeat_delta(label, ch=ch):
            va = ma["repeatability"]["channels"][ch]["bands_db"][label]
            vb = mb["repeatability"]["channels"][ch]["bands_db"][label]
            return _r(vb - va) if va is not None and vb is not None else None

        channels[ch] = {
            "band_gain_delta_db": {label: _r(cb["band_gain_db"][label] - ca["band_gain_db"][label])
                                   for label in BAND_LABELS},
            "reflection_delta": {
                key: _r(cb["reflection"][key]["median"] - ca["reflection"][key]["median"])
                for key in ca["reflection"]},
            "decay_delta_s": {
                label: (_r(cb["decay_t20_s"][label] - ca["decay_t20_s"][label])
                        if ca["decay_t20_s"][label] is not None and cb["decay_t20_s"][label] is not None
                        else None)
                for label in DECAY_LABELS},
            "position_spread_delta_db": {
                label: _r(cb["position_spread_db"][label] - ca["position_spread_db"][label])
                for label in BAND_LABELS},
            "repeatability_delta_db": {label: repeat_delta(label) for label in BAND_LABELS},
        }
    same_count = ma["positions"]["count"] == mb["positions"]["count"]
    comparison = {
        "compatible": True,
        "sample_rate_hz": int(rate_a),
        "position_counts": [ma["positions"]["count"], mb["positions"]["count"]],
        "target": {"overall_mean_delta_db": overall["mean_delta_db"],
                   "overall_rms_delta_db": overall["rms_delta_db"],
                   "overlap_points": overlap_points,
                   "bands": target_bands},
        "norm_band_hz": list(NORM_BAND_HZ),
        "balance": {
            "norm_band_delta_db": _r(mb["balance"]["norm_band_db"] - ma["balance"]["norm_band_db"]),
            "bands_db": {label: _r(mb["balance"]["bands_db"][label] - ma["balance"]["bands_db"][label])
                         for label in BAND_LABELS},
        },
        "timing": {
            "a_median_ms": ma["timing"]["lr_delay_ms_median"],
            "b_median_ms": mb["timing"]["lr_delay_ms_median"],
            "median_delta_ms": _r(mb["timing"]["lr_delay_ms_median"] - ma["timing"]["lr_delay_ms_median"]),
            "per_position_delta_ms": ([_r(y - x) for x, y in zip(
                ma["timing"]["per_position_ms"], mb["timing"]["per_position_ms"], strict=True)]
                if same_count else None),
        },
        "channels": channels,
        "provenance": {
            "measurements_match": ma["provenance"]["measurements_sha256"] ==
                                  mb["provenance"]["measurements_sha256"],
            "mic_cal_match": ma["provenance"]["mic_cal"] == mb["provenance"]["mic_cal"],
            "method_match": ma["method"] == mb["method"],
        },
    }
    comparison["guidance"] = capture_guidance.guidance(comparison, ma, mb)
    return comparison


def _fmt(value, digits=2):
    return "unavailable" if value is None else f"{float(value):+.{digits}f}"


def format_comparison(comp, a, b):
    ma, mb = a.manifest, b.manifest
    lines = [
        "Capture profile comparison (B - A; each capture is 0 dB on average over 500-2000 Hz)",
        f"Sample rate {comp['sample_rate_hz']} Hz; positions "
        f"{comp['position_counts'][0]} -> {comp['position_counts'][1]}",
        "",
        "Target curve (stereo average) change by band:",
    ]
    for label in BAND_LABELS:
        row = comp["target"]["bands"][label]
        if row["rms_delta_db"] is None:
            lines.append(f"  {label:>8} Hz: unavailable")
        else:
            lines.append(f"  {label:>8} Hz: mean {_fmt(row['mean_delta_db'])} dB, "
                         f"RMS {abs(row['rms_delta_db']):.2f} dB")
    if comp["target"]["overall_rms_delta_db"] is None:
        lines.append("  overall: unavailable (no overlapping frequencies)")
    else:
        lines.append(f"  overall: mean {_fmt(comp['target']['overall_mean_delta_db'])} dB, "
                     f"RMS {abs(comp['target']['overall_rms_delta_db']):.2f} dB "
                     f"over {comp['target']['overlap_points']} overlapping points")
    lines.extend(["", "Channel balance (L - R) change:"])
    lines.append(f"  500-2000 Hz: {_fmt(comp['balance']['norm_band_delta_db'])} dB "
                 f"(A {ma['balance']['norm_band_db']:+.2f} dB -> B {mb['balance']['norm_band_db']:+.2f} dB)")
    for label in BAND_LABELS:
        lines.append(f"  {label:>8} Hz: {_fmt(comp['balance']['bands_db'][label])} dB")
    t = comp["timing"]
    lines.extend(["", "Timing (R minus L arrival):",
                  f"  median A {t['a_median_ms']:+.3f} ms -> B {t['b_median_ms']:+.3f} ms "
                  f"(delta {_fmt(t['median_delta_ms'], 3)} ms)"])
    if t["per_position_delta_ms"] is None:
        lines.append("  per-position deltas: unavailable (position counts differ)")
    else:
        lines.append("  per-position deltas (ms, in capture order): "
                     + ", ".join(f"{v:+.3f}" for v in t["per_position_delta_ms"]))
    lines.extend(["", "Reflections and decay (median over positions):"])
    refl_names = (("early_ratio_db", "early reflection ratio, dB"),
                  ("late_ratio_db", "late ratio, dB"),
                  ("strongest_reflection_db", "strongest reflection 5-80 ms, dB"),
                  ("strongest_reflection_delay_ms", "strongest reflection delay, ms"))
    for ch in CHANNELS:
        for key, name in refl_names:
            delta = comp["channels"][ch]["reflection_delta"][key]
            lines.append(f"  {ch} {name}: {_fmt(delta)} "
                         f"(A {ma['channels'][ch]['reflection'][key]['median']:+.2f} -> "
                         f"B {mb['channels'][ch]['reflection'][key]['median']:+.2f})")
        decay_bits = []
        for label in DECAY_LABELS:
            delta = comp["channels"][ch]["decay_delta_s"][label]
            decay_bits.append(f"{label} Hz: {_fmt(delta)} s")
        lines.append(f"  {ch} decay T20 change: " + ", ".join(decay_bits))
    lines.extend(["", "Spread (position-to-position, then repeat sweeps where stored):"])
    for ch in CHANNELS:
        lines.append(f"  {ch} position spread change by band (dB): "
                     + ", ".join(f"{label}: {_fmt(comp['channels'][ch]['position_spread_delta_db'][label])}"
                                 for label in BAND_LABELS))
        lines.append(f"  {ch} repeatability change by band (dB): "
                     + ", ".join(f"{label}: {_fmt(comp['channels'][ch]['repeatability_delta_db'][label])}"
                                 for label in BAND_LABELS))
    prov = comp["provenance"]
    lines.extend(["", "Provenance:",
                  f"  same measurement content: {'yes' if prov['measurements_match'] else 'no'}",
                  f"  same microphone calibration: {'yes' if prov['mic_cal_match'] else 'no'}",
                  f"  same method: {'yes' if prov['method_match'] else 'no'}"])
    if "guidance" in comp:
        lines.extend(capture_guidance.format_guidance(comp["guidance"]))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# CLI

def _flatten_positions(groups):
    if groups is None:
        return None
    names = _position_names([token for group in groups for token in group])
    if not names:
        raise ValueError("--positions needs at least one position name")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(prog="roomcal.capture_profile",
                                     description="Create and compare portable .avcapture v1 profiles.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    create = sub.add_parser("create", help="capture a profile from a measurement session")
    create.add_argument("session", help="session folder of pNN.json/.npz measurements")
    create.add_argument("dest", help="destination .avcapture file (must not already exist)")
    create.add_argument("--positions", action="append", nargs="*", default=None, metavar="NAME",
                        help="position names to include (repeatable, comma separated ok; "
                             "default: saved design positions or every pNN in a bare folder)")
    create.add_argument("--cal", default=None,
                        help="mic calibration file (default: session mic-cal.txt when present), or 'none' to disable")

    compare = sub.add_parser("compare", help="compare two .avcapture profiles (B - A)")
    compare.add_argument("a", help="first (before) .avcapture profile")
    compare.add_argument("b", help="second (after) .avcapture profile")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "create":
            manifest = create_profile(args.session, args.dest,
                                      positions=_flatten_positions(args.positions), cal=args.cal)
            print(f"wrote {args.dest}: {manifest['positions']['count']} position(s), "
                  f"{manifest['target']['points']} target points")
        else:
            a = load_profile(args.a)
            b = load_profile(args.b)
            print(format_comparison(compare_profiles(a, b), a, b), end="")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError) as exc:
        print(f"capture-profile: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
