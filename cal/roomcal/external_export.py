"""Export a Roomcal stereo bundle to Equalizer APO and CamillaDSP snippets.

Usage:
    python -m roomcal.external_export BUNDLE_JSON OUT_DIR [--max-peq N]

Input contract (strict, see docs/external-export.md): a bundle_version 1
manifest with exactly one master device, diagonal stereo entries only
(L->L, R->R), no follower/sub device, no cross terms, no trim/delay.
Device and entry gains are folded into the exported taps. Anything
unsupported is rejected before OUT_DIR is created.

Outputs (written atomically via a staging directory):
    equalizer_apo/roomcal_fir.txt   Preamp + per-channel Convolution
    equalizer_apo/roomcal_peq.txt   stereo Preamp + per-channel PK filters
    equalizer_apo/fir_L.wav, fir_R.wav
    camilladsp/roomcal_fir.yml      filters+pipeline fragment (Conv/Wav)
    camilladsp/roomcal_peq.yml      filters+pipeline fragment (Peaking)
    camilladsp/fir_L.wav, fir_R.wav
    report.json, report.md          preamp, L1 bounds, latency, errors

Host files are emitted in the syntax documented by each host project.
Nothing here claims a host accepts or behaves as expected on a given
system: no host was run. PEQ round-trip numbers assume the standard
RBJ peaking biquad for both hosts' PK/Peaking types.
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.optimize import least_squares

CHANNELS = ("L", "R")
BAND_LO_HZ = 20.0
BAND_HI_CAP_HZ = 20000.0
MAX_MANIFEST_BYTES = 1 << 20
MAX_TAPS = 1 << 22
TOP_KEYS = {"bundle_version", "label", "design_rate_hz", "devices", "notes"}
DEVICE_KEYS = {"role", "gain_db", "trim_ms", "matrix", "device"}
ENTRY_KEYS = {"in", "out", "ir", "channel", "gain_db"}


class ExportError(ValueError):
    pass


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(float(x)))


def _db(x, floor=1e-30):
    return 20.0 * np.log10(np.maximum(np.abs(x), floor))


def _next_pow2(n):
    return 1 << int(np.ceil(np.log2(max(2, int(n)))))


def _fmt(x):
    """Locale-free short decimal for host config numbers."""
    v = float(f"{float(x):.10g}")
    if v == 0.0:
        v = 0.0  # drop -0.0
    return np.format_float_positional(v, trim="-")


def _no_dup_object(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ExportError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


# ---------------------------------------------------------------- input

def _safe_ir_path(bundle_dir, raw, at):
    if not isinstance(raw, str) or not raw.strip():
        raise ExportError(f"{at}.ir is empty")
    if raw != raw.strip() or any(ord(c) < 32 for c in raw):
        raise ExportError(f"{at}.ir {raw!r}: control characters or surrounding space")
    if "\\" in raw or raw.startswith("~") or ":" in raw.split("/")[0]:
        raise ExportError(f"{at}.ir {raw!r}: unsafe path")
    if os.path.isabs(raw):
        raise ExportError(f"{at}.ir {raw!r}: absolute paths are not accepted")
    parts = raw.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ExportError(f"{at}.ir {raw!r}: empty, '.' or '..' components are not accepted")
    if not raw.lower().endswith(".wav"):
        raise ExportError(f"{at}.ir {raw!r}: only .wav IRs are accepted")
    path = os.path.join(bundle_dir, *parts)
    if os.path.islink(path):
        raise ExportError(f"{at}.ir {raw!r}: symlinks are not accepted")
    resolved = os.path.realpath(path)
    root = os.path.realpath(bundle_dir)
    if os.path.commonpath([resolved, root]) != root or resolved == root:
        raise ExportError(f"{at}.ir {raw!r}: escapes the bundle directory")
    if not os.path.isfile(resolved):
        raise ExportError(f"{at}.ir {raw!r}: file not found in the bundle directory")
    return resolved


def _read_ir(path, fs_want, at):
    try:
        fs, x = wavfile.read(path)
    except (OSError, ValueError) as e:
        raise ExportError(f"{at}: cannot read IR {path}: {e}")
    if int(fs) != int(fs_want):
        raise ExportError(f"{at}: WAV rate {fs} != design_rate_hz {fs_want}")
    if x.ndim != 1:
        raise ExportError(f"{at}: IR must be mono, got {x.ndim} channels")
    if len(x) == 0 or len(x) > MAX_TAPS:
        raise ExportError(f"{at}: IR has {len(x)} taps (1..{MAX_TAPS} accepted)")
    h = x.astype(np.float64)
    if x.dtype == np.uint8:
        h = (h - 128.0) / 128.0
    elif x.dtype.kind == "i":
        h = h / (2.0 ** (8 * x.dtype.itemsize - 1))
    elif x.dtype.kind != "f":
        raise ExportError(f"{at}: unsupported IR encoding {x.dtype}")
    if not np.all(np.isfinite(h)):
        raise ExportError(f"{at}: IR contains non-finite samples")
    return h


def load_bundle(bundle_path):
    """Validate the bundle strictly. Returns (meta, {0: h, 1: h} gain-folded)."""
    if not os.path.isfile(bundle_path):
        raise ExportError(f"bundle not found: {bundle_path}")
    if os.path.getsize(bundle_path) > MAX_MANIFEST_BYTES:
        raise ExportError("manifest larger than 1 MiB")
    try:
        with open(bundle_path) as fh:
            m = json.load(fh, object_pairs_hook=_no_dup_object)
    except ExportError:
        raise
    except (OSError, ValueError) as e:
        raise ExportError(f"{bundle_path}: {e}")
    if not isinstance(m, dict):
        raise ExportError("manifest must be a JSON object")
    unknown = set(m) - TOP_KEYS
    if unknown:
        raise ExportError(f"unsupported manifest keys: {sorted(unknown)}")
    for k, typ in (("bundle_version", int), ("label", str), ("design_rate_hz", int), ("devices", list)):
        v = m.get(k)
        ok = _is_int(v) if typ is int else isinstance(v, typ)
        if not ok:
            raise ExportError(f"{k} missing or not {typ.__name__}")
    if m["bundle_version"] != 1:
        raise ExportError(f"bundle_version {m['bundle_version']} != 1")
    lab = m["label"].strip()
    if not (1 <= len(lab) <= 128) or any(ord(c) < 32 or 127 <= ord(c) < 160 for c in lab):
        raise ExportError("label must be 1..128 chars without control characters")
    fs = m["design_rate_hz"]
    if not (8000 <= fs <= 768000):
        raise ExportError(f"design_rate_hz {fs} out of range")
    if "notes" in m and m["notes"] is not None and not isinstance(m["notes"], str):
        raise ExportError("notes must be a string")
    if isinstance(m.get("notes"), str) and any(ord(c) < 32 and c not in "\n\t" for c in m["notes"]):
        raise ExportError("notes contain control characters")
    devices = m["devices"]
    if len(devices) != 1:
        raise ExportError(
            f"exactly one master device is supported, got {len(devices)} devices "
            "(sub/follower bundles are not supported)")
    d = devices[0]
    if not isinstance(d, dict):
        raise ExportError("devices[0] must be an object")
    unknown = set(d) - DEVICE_KEYS
    if unknown:
        raise ExportError(f"devices[0]: unsupported keys {sorted(unknown)}")
    if d.get("role") != "master":
        raise ExportError("devices[0].role must be 'master' (follower/sub devices are not supported)")
    if "device" in d:
        raise ExportError("devices[0].device: a named device/follower is not supported")
    dev_gain = d.get("gain_db", 0.0)
    if not _is_num(dev_gain) or not (-60.0 <= float(dev_gain) <= 24.0):
        raise ExportError("devices[0].gain_db out of -60..24")
    trim = d.get("trim_ms", 0.0)
    if not _is_num(trim) or float(trim) != 0.0:
        raise ExportError("devices[0].trim_ms must be 0 (delay/trim is not supported)")
    mat = d.get("matrix")
    if not isinstance(mat, list) or not mat:
        raise ExportError("devices[0].matrix is empty")

    bundle_dir = os.path.dirname(os.path.realpath(bundle_path))
    found = {}
    for j, e in enumerate(mat):
        at = f"devices[0].matrix[{j}]"
        if not isinstance(e, dict):
            raise ExportError(f"{at}: entry must be an object")
        unknown = set(e) - ENTRY_KEYS
        if unknown:
            raise ExportError(f"{at}: unsupported keys {sorted(unknown)}")
        ii, oo = e.get("in"), e.get("out")
        if not _is_int(ii) or not _is_int(oo):
            raise ExportError(f"{at}: in/out must be integers")
        if ii != oo or oo not in (0, 1):
            raise ExportError(
                f"{at}: only diagonal stereo entries (0->0, 1->1) are supported, "
                f"got {ii}->{oo} (cross/sub routing is rejected)")
        if oo in found:
            raise ExportError(f"{at}: duplicate entry for out {oo}")
        eg = e.get("gain_db", 0.0)
        if not _is_num(eg) or not (-60.0 <= float(eg) <= 24.0):
            raise ExportError(f"{at}.gain_db out of -60..24")
        ch = e.get("channel", 0)
        if not _is_int(ch) or ch != 0:
            raise ExportError(f"{at}.channel: only mono channel 0 is supported")
        path = _safe_ir_path(bundle_dir, e.get("ir"), at)
        h = _read_ir(path, fs, at)
        folded = float(dev_gain) + float(eg)
        h = h * (10.0 ** (folded / 20.0))
        if not np.all(np.isfinite(h)) or float(np.max(np.abs(h))) == 0.0:
            raise ExportError(f"{at}: folded IR is silent or non-finite")
        found[oo] = (h, folded, os.path.basename(path))
    if set(found) != {0, 1}:
        raise ExportError(f"stereo bundle must have exactly 0->0 and 1->1 entries, got outs {sorted(found)}")
    meta = {"label": lab, "fs": int(fs), "bundle_file": os.path.basename(bundle_path),
            "device_gain_db": float(dev_gain),
            "notes_present": isinstance(m.get("notes"), str)}
    return meta, {k: v[0] for k, v in found.items()}, {k: (v[1], v[2]) for k, v in found.items()}


def _check_out_dir(bundle_path, out_dir):
    bundle_real = os.path.realpath(bundle_path)
    bundle_dir = os.path.dirname(bundle_real)
    out_real = os.path.realpath(out_dir)
    if out_real == os.sep:
        raise ExportError("OUT_DIR must not be the filesystem root")
    def inside(child, parent):
        return os.path.commonpath([child, parent]) == parent
    if inside(out_real, bundle_dir):
        raise ExportError("OUT_DIR must not be inside the bundle directory")
    if inside(bundle_real, out_real):
        raise ExportError("OUT_DIR must not contain the bundle")
    if os.path.lexists(out_dir):
        if os.path.islink(out_dir) or not os.path.isdir(out_dir):
            raise ExportError(f"OUT_DIR {out_dir} exists and is not a directory")
        if os.listdir(out_dir):
            raise ExportError(f"OUT_DIR {out_dir} is not empty")


# ---------------------------------------------------------------- numbers

def _sine_peak_db(h, fs):
    """Peak |H(f)| in dB for a full-scale sine, mirroring design.bundle_row_gains
    (dense zero-padded grid + Bernstein correction; L1 bound if the grid is short)."""
    n = len(h)
    grid = min(1 << 22, max(16, _next_pow2(64 * n)))
    peak = float(np.max(np.abs(np.fft.rfft(h, grid))))
    if 4 * n > grid:
        return float(_db(np.sum(np.abs(h)))), "l1_bound"
    x = math.pi * (n - 1) / grid
    peak = peak / math.sqrt(max(1.0 - 0.5 * x * x, 1e-12))
    return float(_db(peak)), "fft_grid_bernstein"


def _latency_stats(h, fs):
    e = h * h
    tot = float(e.sum())
    centroid = float(np.dot(np.arange(len(h)), e) / tot) if tot > 0 else 0.0
    nfft = _next_pow2(max(65536, 4 * len(h)))
    nfft = min(nfft, 1 << 22)
    H = np.fft.rfft(h, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    w = 2 * np.pi * f
    gd = -np.gradient(np.unwrap(np.angle(H)), w) * fs  # samples
    ref = min(1000.0, 0.4 * fs)
    gd_1k = float(np.interp(ref, f, gd))
    return {"peak_tap": int(np.argmax(np.abs(h))),
            "energy_centroid_samples": centroid,
            "group_delay_1khz_samples": gd_1k}


def _trim_exact(h):
    nz = np.flatnonzero(h)
    lead = int(nz[0])
    trail = int(len(h) - 1 - nz[-1])
    return h[lead:len(h) - trail if trail else len(h)].copy(), lead, trail


def _response_errors(ref_h, rec_complex_at_grid, freqs, fs):
    """Magnitude/phase errors of rec vs ref over the audible band. dB/phase
    stats are restricted to bins where |ref| is within 50 dB of the in-band
    peak (phase of a null is meaningless); linear stats are unrestricted."""
    band_hi = min(BAND_HI_CAP_HZ, 0.45 * fs)
    m = (freqs >= BAND_LO_HZ) & (freqs <= band_hi)
    ref = ref_h[m]
    rec = rec_complex_at_grid[m]
    peak = float(np.max(np.abs(ref))) if ref.size else 0.0
    ok = np.abs(ref) >= peak * 10 ** (-50.0 / 20.0)
    mag_err = (_db(rec[ok]) - _db(ref[ok])) if np.any(ok) else np.array([0.0])
    ph_err = np.angle(rec[ok] / ref[ok]) if np.any(ok) else np.array([0.0])
    lin = rec - ref
    return {
        "band_hz": [BAND_LO_HZ, float(band_hi)],
        "mag_db_max_abs_err": float(np.max(np.abs(mag_err))),
        "mag_db_rms_err": float(np.sqrt(np.mean(mag_err ** 2))),
        "phase_rad_max_abs_err": float(np.max(np.abs(ph_err))),
        "phase_rad_rms_err": float(np.sqrt(np.mean(ph_err ** 2))),
        "linear_max_abs_err": float(np.max(np.abs(lin))) if lin.size else 0.0,
        "linear_rms_err": float(np.sqrt(np.mean(np.abs(lin) ** 2))) if lin.size else 0.0,
        "ref_peak_linear": peak,
    }


# ---------------------------------------------------------------- PEQ fit

def peaking_coeffs(freq, gain_db, q, fs):
    """RBJ peaking biquad, normalized a0=1. Returns (b0,b1,b2,a1,a2)."""
    A = 10.0 ** (gain_db / 40.0)
    w = 2.0 * math.pi * freq / fs
    alpha = math.sin(w) / (2.0 * q)
    cosw = math.cos(w)
    b = np.array([1 + alpha * A, -2 * cosw, 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * cosw, 1 - alpha / A])
    return tuple(float(v) for v in np.concatenate([b / a[0], (a / a[0])[1:]]))


def _biquad_response(coeffs, freqs, fs):
    b0, b1, b2, a1, a2 = coeffs
    zinv = np.exp(-2j * np.pi * freqs / fs)
    return (b0 + b1 * zinv + b2 * zinv ** 2) / (1.0 + a1 * zinv + a2 * zinv ** 2)


def _pole_radius(a1, a2):
    return float(np.max(np.abs(np.roots([1.0, a1, a2]))))


def _quantize(p):
    return {"freq_hz": float(f"{p['freq_hz']:.10g}"),
            "gain_db": float(f"{p['gain_db']:.10g}"),
            "q": float(f"{p['q']:.10g}")}


def fit_peq(h, fs, max_filters=10):
    """Greedy + bounded least-squares fit of RBJ peaking biquads to |H| (dB,
    log-frequency grid). Returns (params, info); raises if any fit is unstable."""
    band_hi = min(BAND_HI_CAP_HZ, 0.45 * fs)
    nfft = min(max(_next_pow2(max(1 << 18, 8 * len(h))), 1 << 18), 1 << 22)
    H = np.fft.rfft(h, nfft)
    f_fft = np.fft.rfftfreq(nfft, 1.0 / fs)
    ppo = 48
    npts = int(np.ceil(np.log2(band_hi / BAND_LO_HZ) * ppo)) + 1
    grid = BAND_LO_HZ * 2.0 ** (np.arange(npts) / ppo)
    target = np.interp(np.log(grid), np.log(f_fft[1:]), _db(np.abs(H[1:])))
    nyq = 0.95 * (fs / 2.0)

    def resp_db(params):
        out = np.zeros_like(grid)
        for p in params:
            out += _db(np.abs(_biquad_response(peaking_coeffs(p["freq_hz"], p["gain_db"], p["q"], fs), grid, fs)))
        return out

    params = []
    resid = target.copy()
    while len(params) < max_filters:
        i = int(np.argmax(np.abs(resid)))
        if abs(resid[i]) < 0.3:
            break
        g = float(np.clip(resid[i], -12.0, 12.0))
        sign = np.sign(resid[i]) or 1.0
        lo = i
        while lo > 0 and resid[lo - 1] * sign >= abs(g) / 2:
            lo -= 1
        hi = i
        while hi < len(grid) - 1 and resid[hi + 1] * sign >= abs(g) / 2:
            hi += 1
        bw = float(np.clip(np.log2(grid[hi] / grid[lo]) if hi > lo else 0.3, 0.2, 2.5))
        q = float(np.clip(math.sqrt(2 ** bw) / max(2 ** bw - 1, 1e-9), 0.3, 10.0))
        p = {"freq_hz": float(np.clip(grid[i], BAND_LO_HZ, nyq)), "gain_db": g, "q": q}
        params.append(p)
        resid = target - resp_db(params)

    def pack(ps):
        x = []
        for p in ps:
            x += [math.log2(p["freq_hz"]), p["gain_db"], math.log(p["q"])]
        return np.array(x, float)

    def unpack(x):
        return [{"freq_hz": float(2 ** x[3 * k]), "gain_db": float(x[3 * k + 1]),
                 "q": float(math.exp(x[3 * k + 2]))} for k in range(len(x) // 3)]

    if params:
        lo_b = np.tile([math.log2(15.0), -18.0, math.log(0.2)], len(params))
        hi_b = np.tile([math.log2(nyq), 18.0, math.log(12.0)], len(params))

        def fun(x):
            return resp_db(unpack(x)) - target

        try:
            sol = least_squares(fun, pack(params), bounds=(lo_b, hi_b), max_nfev=1000)
            if float(np.sum(fun(sol.x) ** 2)) <= float(np.sum(fun(pack(params)) ** 2)):
                params = unpack(sol.x)
        except Exception:
            pass  # keep the greedy fit

    params = [_quantize(p) for p in params]
    max_pole = 0.0
    for p in params:
        if not (0 < p["freq_hz"] < fs / 2 and p["q"] > 0 and math.isfinite(p["gain_db"])):
            raise ExportError(f"fitted PEQ filter out of range: {p}")
        r = _pole_radius(*peaking_coeffs(p["freq_hz"], p["gain_db"], p["q"], fs)[3:])
        max_pole = max(max_pole, r)
        if not r < 1.0:
            raise ExportError(f"fitted PEQ filter is unstable (pole radius {r}): {p}")
    fit = resp_db(params) if params else np.zeros_like(grid)
    err = fit - target
    info = {"n_filters": len(params), "max_pole_radius": max_pole,
            "grid_mag_db_max_abs_err": float(np.max(np.abs(err))) if err.size else 0.0,
            "grid_mag_db_rms_err": float(np.sqrt(np.mean(err ** 2))) if err.size else 0.0}
    return params, info


def _cascade_response(params, freqs, fs):
    out = np.ones(len(freqs), dtype=complex)
    for p in params:
        out = out * _biquad_response(peaking_coeffs(p["freq_hz"], p["gain_db"], p["q"], fs), freqs, fs)
    return out


# ---------------------------------------------------------------- writers

def _write_wav(path, fs, h):
    wavfile.write(path, int(fs), np.asarray(h, dtype=np.float32))


def _apo_fir_text(preamp_db, delays):
    lines = ["# Generated by roomcal.external_export from a Roomcal stereo bundle.",
             "# FIR taps are in fir_L.wav / fir_R.wav next to this file.",
             "Channel: L R", f"Preamp: {_fmt(preamp_db)} dB", ""]
    for i, name in enumerate(CHANNELS):
        lines.append(f"Channel: {name}")
        if delays[name] > 0:
            lines.append(f"Delay: {delays[name]} samples")
        lines.append(f"Convolution: fir_{name}.wav")
        lines.append("")
    return "\n".join(lines + ["Channel: all", ""])


def _apo_peq_text(preamp_db, peq_by_ch):
    lines = ["# Generated by roomcal.external_export from a Roomcal stereo bundle.",
             "# Fitted RBJ peaking filters (magnitude approximation; see report.json).",
             "Channel: L R", f"Preamp: {_fmt(preamp_db)} dB"]
    for name in CHANNELS:
        if not peq_by_ch[name]:
            continue
        lines += ["", f"Channel: {name}"]
        for k, p in enumerate(peq_by_ch[name], 1):
            lines.append(f"Filter {k}: ON PK Fc {_fmt(p['freq_hz'])} Hz "
                         f"Gain {_fmt(p['gain_db'])} dB Q {_fmt(p['q'])}")
    return "\n".join(lines + ["", "Channel: all", ""])


def _camilla_fir_text(preamp_db, delays):
    lines = ["# Generated by roomcal.external_export from a Roomcal stereo bundle.",
             "# Fragment: merge filters+pipeline into a CamillaDSP config with your",
             "# own devices block. FIR files sit next to this file.",
             "filters:",
             "  roomcal_preamp:",
             "    type: Gain",
             "    parameters:",
             "      gain: " + _fmt(preamp_db),
             "      scale: dB"]
    for name in CHANNELS:
        if delays[name] > 0:
            lines += [f"  roomcal_delay_{name}:",
                      "    type: Delay",
                      "    parameters:",
                      f"      delay: {delays[name]}",
                      "      unit: samples",
                      "      subsample: false"]
        lines += [f"  roomcal_fir_{name}:",
                  "    type: Conv",
                  "    parameters:",
                  "      type: Wav",
                  f'      filename: "fir_{name}.wav"',
                  "      channel: 0"]
    lines += ["", "pipeline:",
              "  - type: Filter",
              "    channels: [0, 1]",
              "    names: [roomcal_preamp]"]
    for i, name in enumerate(CHANNELS):
        names = ([f"roomcal_delay_{name}"] if delays[name] > 0 else []) + [f"roomcal_fir_{name}"]
        lines += ["  - type: Filter",
                  f"    channels: [{i}]",
                  "    names: [" + ", ".join(names) + "]"]
    lines.append("")
    return "\n".join(lines)


def _camilla_peq_text(preamp_db, peq_by_ch):
    lines = ["# Generated by roomcal.external_export from a Roomcal stereo bundle.",
             "# Fragment: merge filters+pipeline into a CamillaDSP config with your",
             "# own devices block. Fitted RBJ peaking filters (magnitude only).",
             "filters:",
             "  roomcal_peq_preamp:",
             "    type: Gain",
             "    parameters:",
             f"      gain: {_fmt(preamp_db)}",
             "      scale: dB"]
    for name in CHANNELS:
        for k, p in enumerate(peq_by_ch[name], 1):
            lines += [f"  roomcal_peq_{name}_{k}:",
                      "    type: Biquad",
                      "    parameters:",
                      "      type: Peaking",
                      f"      freq: {_fmt(p['freq_hz'])}",
                      f"      gain: {_fmt(p['gain_db'])}",
                      f"      q: {_fmt(p['q'])}"]
    lines += ["", "pipeline:",
              "  - type: Filter",
              "    channels: [0, 1]",
              "    names: [roomcal_peq_preamp]"]
    for i, name in enumerate(CHANNELS):
        names = [f"roomcal_peq_{name}_{k}" for k in range(1, len(peq_by_ch[name]) + 1)]
        if not names:
            continue
        lines += ["  - type: Filter",
                  f"    channels: [{i}]",
                  "    names: [" + ", ".join(names) + "]"]
    lines.append("")
    return "\n".join(lines)


def _report_md(report):
    p = report["preattenuation"]
    L = ["# External export report", "",
         f"- Bundle: `{report['bundle']['file']}` ({report['bundle']['label']})",
         f"- Sample rate: {report['bundle']['sample_rate_hz']} Hz",
         f"- FIR preamp (sine peak): {p['fir_common_db']:.2f} dB",
         f"- Stereo PEQ preamp {p['peq_common_db']:.2f} dB",
         f"- L1 bound (worst case, reported only): "
         + ", ".join(f"{c} {p['l1_db'][c]:.2f} dB" for c in CHANNELS), "",
         "## Latency mapping", ""]
    for c in CHANNELS:
        ch = report["channels"][c]
        L.append(f"- {c}: leading trim {ch['leading_trim_samples']} samples compensated by host delay, "
                 f"{ch['exported_taps']} taps exported of {ch['original_taps']}, "
                 f"energy centroid {ch['energy_centroid_samples']:.1f} samples, "
                 f"group delay at 1 kHz {ch['group_delay_1khz_samples']:.1f} samples")
    L += ["", "## Round-trip errors", ""]
    for c in CHANNELS:
        f = report["verification"]["fir"][c]
        q = report["verification"]["peq"][c]
        L.append(f"- {c} FIR: mag {f['mag_db_max_abs_err']:.4f} dB max, phase {f['phase_rad_max_abs_err']:.4f} rad max")
        L.append(f"- {c} PEQ ({q['n_filters']} filters): mag {q['mag_db_max_abs_err']:.3f} dB max, "
                 f"phase {q['phase_rad_max_abs_err']:.3f} rad max, max pole radius {q['max_pole_radius']:.6f}")
    if report["warnings"]:
        L += ["", "## Warnings"] + [f"- {w}" for w in report["warnings"]]
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- export

def export_bundle(bundle_path, out_dir, max_peq=10):
    if not _is_int(max_peq) or not (0 <= max_peq <= 20):
        raise ExportError("--max-peq must be an integer in 0..20")
    _check_out_dir(bundle_path, out_dir)
    meta, taps, folded = load_bundle(bundle_path)
    fs = meta["fs"]

    trimmed, delays, per_ch = {}, {}, {}
    sine_peak_db, l1_db = {}, {}
    for i, name in enumerate(CHANNELS):
        h = taps[i]
        th, lead, trail = _trim_exact(h)
        trimmed[name], delays[name] = th, lead
        pk, method = _sine_peak_db(h, fs)
        sine_peak_db[name] = pk
        l1_db[name] = float(_db(np.sum(np.abs(h))))
        per_ch[name] = {"original_taps": len(h), "leading_trim_samples": lead,
                        "trailing_trim_samples": trail, "exported_taps": len(th),
                        "folded_gain_db": folded[i][0], "source_ir": folded[i][1],
                        "sine_peak_db": pk, "sine_peak_method": method,
                        "l1_db": l1_db[name], **_latency_stats(h, fs)}
    fir_preamp = -max(0.0, max(sine_peak_db.values()))

    peq_by_ch, peq_info = {}, {}
    eval_n = min(max(_next_pow2(max(65536, 4 * max(len(taps[0]), len(taps[1])))), 65536), 1 << 22)
    eval_f = np.fft.rfftfreq(eval_n, 1.0 / fs)
    # One gain for both channels, including an identity side with no filters.
    cascades, peq_peaks = {}, {}
    for i, name in enumerate(CHANNELS):
        params, info = fit_peq(taps[i], fs, max_peq)
        peq_by_ch[name], peq_info[name] = params, info
        cascades[name] = _cascade_response(params, eval_f, fs)
        peq_peaks[name] = float(_db(np.max(np.abs(cascades[name]))))
    peq_preamp = float(_fmt(-max(0.0, *peq_peaks.values())))
    peq_gain = 10 ** (peq_preamp / 20)
    warnings = []
    fir_verif, peq_verif = {}, {}
    for i, name in enumerate(CHANNELS):
        h = taps[i]
        params, info = peq_by_ch[name], peq_info[name]
        ref_grid = np.fft.rfft(h, eval_n)
        # FIR round trip: float32 WAV taps, host delay restored, common preamp on both sides.
        recon = np.zeros(len(h))
        lead = delays[name]
        recon[lead:lead + len(trimmed[name])] = trimmed[name].astype(np.float32).astype(np.float64)
        fir_verif[name] = _response_errors(ref_grid * (10 ** (fir_preamp / 20)),
                                           np.fft.rfft(recon, eval_n) * (10 ** (fir_preamp / 20)), eval_f, fs)
        if fir_verif[name]["linear_max_abs_err"] > 1e-3 * max(fir_verif[name]["ref_peak_linear"], 1e-12):
            raise ExportError(f"{name}: FIR round-trip linear error too large: {fir_verif[name]}")
        peqv = _response_errors(ref_grid * peq_gain, cascades.pop(name) * peq_gain, eval_f, fs)
        peqv.update({"n_filters": len(params), "max_pole_radius": info["max_pole_radius"],
                     "preamp_db": peq_preamp, "params": params,
                     "grid_mag_db_max_abs_err": info["grid_mag_db_max_abs_err"]})
        peq_verif[name] = peqv
        if peqv["mag_db_max_abs_err"] > 1.0:
            warnings.append(f"{name} PEQ magnitude fit exceeds 1 dB (max {peqv['mag_db_max_abs_err']:.2f} dB): "
                            "it is only an approximation of the FIR")
        if peqv["phase_rad_max_abs_err"] > 0.5:
            warnings.append(f"{name} PEQ phase differs from the FIR by up to {peqv['phase_rad_max_abs_err']:.2f} rad: "
                            "PEQ snippets are magnitude-only approximations")
    if l1_db["L"] + fir_preamp > 0 or l1_db["R"] + fir_preamp > 0:
        warnings.append("the L1 (worst-case) bound still exceeds 0 dB after the sine-peak preamp: "
                        "transient peaks are not bounded by the sine-peak preattenuation")

    dc = per_ch["L"]["energy_centroid_samples"] - per_ch["R"]["energy_centroid_samples"]
    report = {
        "tool": "roomcal.external_export",
        "bundle": {"file": meta["bundle_file"], "label": meta["label"],
                   "sample_rate_hz": fs, "device_gain_db_folded": meta["device_gain_db"]},
        "stereo": True,
        "preattenuation": {
            "fir_common_db": fir_preamp,
            "fir_sine_peak_db": sine_peak_db,
            "l1_db": l1_db,
            "basis": "Each export uses -max(0, L peak, R peak) dB. FIR uses the sine peak, "
                     "PEQ the fitted grid peak. L1 is reported separately.",
            "peq_common_db": peq_preamp,
            "peq_grid_peak_db": peq_peaks,
            "peq_db": dict.fromkeys(CHANNELS, peq_preamp),
        },
        "channels": per_ch,
        "interchannel": {"energy_centroid_L_minus_R_samples": dc,
                         "host_delay_compensation_samples": delays},
        "verification": {"fir": fir_verif, "peq": peq_verif},
        "peq_fit": peq_info,
        "warnings": warnings,
        "notes": "FIR snippets are exact (float32 WAV quantisation aside) with leading-zero "
                 "trim compensated by a host delay. PEQ snippets are fitted magnitude "
                 "approximations. No host application was run; syntax follows the public "
                 "Equalizer APO configuration reference and CamillaDSP documentation.",
    }

    # Write via staging; OUT_DIR appears only on full success.
    parent = os.path.dirname(os.path.realpath(out_dir)) or "."
    os.makedirs(parent, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".external_export-", dir=parent)
    try:
        apo = os.path.join(staging, "equalizer_apo")
        cam = os.path.join(staging, "camilladsp")
        os.makedirs(apo)
        os.makedirs(cam)
        for name in CHANNELS:
            _write_wav(os.path.join(apo, f"fir_{name}.wav"), fs, trimmed[name])
            _write_wav(os.path.join(cam, f"fir_{name}.wav"), fs, trimmed[name])
        with open(os.path.join(apo, "roomcal_fir.txt"), "w") as fh:
            fh.write(_apo_fir_text(fir_preamp, delays))
        with open(os.path.join(apo, "roomcal_peq.txt"), "w") as fh:
            fh.write(_apo_peq_text(peq_preamp, peq_by_ch))
        with open(os.path.join(cam, "roomcal_fir.yml"), "w") as fh:
            fh.write(_camilla_fir_text(fir_preamp, delays))
        with open(os.path.join(cam, "roomcal_peq.yml"), "w") as fh:
            fh.write(_camilla_peq_text(peq_preamp, peq_by_ch))
        # Post-write reread: the WAVs on disk must reproduce the trimmed taps.
        for name in CHANNELS:
            for sub in (apo, cam):
                rfs, x = wavfile.read(os.path.join(sub, f"fir_{name}.wav"))
                if rfs != fs or x.ndim != 1 or not np.array_equal(x, trimmed[name].astype(np.float32)):
                    raise ExportError(f"{name}: exported WAV does not reread identically")
        with open(os.path.join(staging, "report.json"), "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        with open(os.path.join(staging, "report.md"), "w") as fh:
            fh.write(_report_md(report))
        if os.path.isdir(out_dir):
            os.rmdir(out_dir)  # verified empty above
        os.rename(staging, out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roomcal.external_export",
                                 description="Export a Roomcal stereo bundle to Equalizer APO / CamillaDSP snippets.")
    ap.add_argument("bundle", help="Roomcal bundle.json")
    ap.add_argument("out_dir", help="output directory (must not exist or be empty)")
    ap.add_argument("--max-peq", type=int, default=10, help="max fitted peaking filters per channel (0..20)")
    a = ap.parse_args(argv)
    try:
        report = export_bundle(a.bundle, a.out_dir, max_peq=a.max_peq)
    except ExportError as e:
        print(f"external_export: {e}", file=sys.stderr)
        return 2
    print(f"wrote {a.out_dir} (FIR preamp {report['preattenuation']['fir_common_db']:.2f} dB, "
          f"PEQ filters L={report['verification']['peq']['L']['n_filters']} "
          f"R={report['verification']['peq']['R']['n_filters']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
