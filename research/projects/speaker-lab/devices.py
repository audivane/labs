#!/usr/bin/env python3
"""Optional offline NAM devices for the speaker lab (48 kHz, mono).

The supported ``.nam`` architectures and weight layouts follow the upstream
Neural Amp Modeler source (``nam/models/linear.py``,
``nam/models/recurrent.py``, ``nam/models/sequential.py`` and
``nam/models/_from_nam.py`` in sdatkinson/neural-amp-modeler):

- ``Linear``: a causal FIR. Upstream flips the stored weights into a
  ``Conv1d`` kernel, so the stored list is in delay order: tap ``d``
  multiplies the sample ``d`` steps in the past, plus an optional bias.
- ``LSTM``: PyTorch LSTM cells in gate order i, f, g, o. Each layer stores
  one combined ``(4H, in+H)`` matrix, one merged bias (input and hidden
  biases summed, as upstream exports them), then the learned initial
  hidden and cell states. A single linear head produces the output.
- ``Sequential``: the canonical container (upstream format v0.7.0). The
  wrapper weights are empty and ``config.models`` holds complete child
  model objects, applied in order.

Everything else (``WaveNet``, ``ConvNet``, ``PackedWaveNet``, parametric
or slimmable variants, the legacy bare-config ``Sequential``) is rejected.
Only 48 kHz models are accepted; a missing ``sample_rate`` is read as
48 kHz, per the upstream file specification. Evaluation is float64;
``nam()`` needs only NumPy. The WAV CLI additionally needs SciPy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

SR = 48000
SUPPORTED_ARCHITECTURES = ("Linear", "LSTM", "Sequential")
_MAX_DEPTH = 32


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _validate_audio(x, name="x"):
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real audio")
    arr = np.asarray(x)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be real numeric audio, got dtype {arr.dtype}")
    arr = arr.astype(np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be mono (1-D), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(name, value):
    if not _is_int(value) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _weights(doc, where):
    raw = doc["weights"]
    if not isinstance(raw, list):
        raise ValueError(f"{where}: weights must be a list of numbers")
    for w in raw:
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError(f"{where}: weights must be numbers, got {w!r}")
        if not math.isfinite(w):
            raise ValueError(f"{where}: weights must be finite")
    return np.asarray(raw, dtype=np.float64)


def _sample_rate(doc, where):
    """Effective rate, plus the raw value (None when absent)."""
    if "sample_rate" not in doc:
        return SR, None
    raw = doc["sample_rate"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ValueError(f"{where}: sample_rate must be a number, got {raw!r}")
    if raw != SR:
        raise ValueError(
            f"{where}: unsupported sample_rate {raw!r}, expected {SR} "
            "(no resampling is performed)"
        )
    return SR, raw


# --------------------------------------------------------------------------
# Parsing (mirrors upstream export/import layouts)
# --------------------------------------------------------------------------

def _parse_linear(config, weights, where):
    unknown = set(config) - {"receptive_field", "bias"}
    if unknown:
        raise ValueError(f"{where}: unsupported Linear config keys {sorted(unknown)}")
    if "receptive_field" not in config:
        raise ValueError(f"{where}: Linear config requires receptive_field")
    rf = _positive_int(f"{where} receptive_field", config["receptive_field"])
    bias_flag = config.get("bias", False)
    if not isinstance(bias_flag, bool):
        raise ValueError(f"{where}: Linear bias must be a boolean, got {bias_flag!r}")
    expected = rf + (1 if bias_flag else 0)
    if weights.size != expected:
        raise ValueError(
            f"{where}: Linear expects {expected} weights for receptive_field {rf}"
            f"{' plus bias' if bias_flag else ''}, got {weights.size}"
        )
    return {
        "architecture": "Linear",
        "taps": weights[:rf].copy(),
        "bias": float(weights[rf]) if bias_flag else None,
    }


def _parse_lstm(config, weights, where):
    unknown = set(config) - {"input_size", "hidden_size", "num_layers"}
    if unknown:
        raise ValueError(f"{where}: unsupported LSTM config keys {sorted(unknown)}")
    for key in ("hidden_size", "num_layers"):
        if key not in config:
            raise ValueError(f"{where}: LSTM config requires {key}")
    hidden = _positive_int(f"{where} hidden_size", config["hidden_size"])
    layers = _positive_int(f"{where} num_layers", config["num_layers"])
    input_size = _positive_int(f"{where} input_size", config.get("input_size", 1))
    if input_size != 1:
        raise ValueError(
            f"{where}: unsupported LSTM input_size {input_size}, only mono (1) is supported"
        )

    parsed_layers = []
    offset = 0
    in_dim = 1
    for layer in range(layers):
        matrix_n = 4 * hidden * (in_dim + hidden)
        bias_n = 4 * hidden
        total = matrix_n + bias_n + 2 * hidden
        if offset + total > weights.size:
            raise ValueError(f"{where}: LSTM weights truncated at layer {layer}")
        matrix = weights[offset:offset + matrix_n].reshape(4 * hidden, in_dim + hidden)
        offset += matrix_n
        bias = weights[offset:offset + bias_n].copy()
        offset += bias_n
        h0 = weights[offset:offset + hidden].copy()
        offset += hidden
        c0 = weights[offset:offset + hidden].copy()
        offset += hidden
        parsed_layers.append({
            "Wih": np.ascontiguousarray(matrix[:, :in_dim]),
            "Whh": np.ascontiguousarray(matrix[:, in_dim:]),
            "b": bias,
            "h0": h0,
            "c0": c0,
        })
        in_dim = hidden
    if weights.size - offset != hidden + 1:
        raise ValueError(
            f"{where}: LSTM expects {offset + hidden + 1} weights "
            f"({layers} layers, hidden {hidden}, head), got {weights.size}"
        )
    return {
        "architecture": "LSTM",
        "layers": parsed_layers,
        "head_w": weights[offset:offset + hidden].copy(),
        "head_b": float(weights[offset + hidden]),
        "hidden_size": hidden,
    }


def _parse(doc, where, depth):
    if depth > _MAX_DEPTH:
        raise ValueError(f"{where}: model nesting too deep")
    if not isinstance(doc, dict):
        raise ValueError(f"{where}: model must be a JSON object")
    for key in ("version", "architecture", "config", "weights"):
        if key not in doc:
            raise ValueError(f"{where}: missing required key {key!r}")
    version = doc["version"]
    if not isinstance(version, str) or not version:
        raise ValueError(f"{where}: version must be a non-empty string, got {version!r}")
    _, raw_rate = _sample_rate(doc, where)
    architecture = doc["architecture"]
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"{where}: unsupported architecture {architecture!r}, "
            f"supported architectures are {', '.join(SUPPORTED_ARCHITECTURES)}"
        )
    config = doc["config"]
    if not isinstance(config, dict):
        raise ValueError(f"{where}: config must be an object")
    weights = _weights(doc, where)

    if architecture == "Linear":
        node = _parse_linear(config, weights, where)
    elif architecture == "LSTM":
        node = _parse_lstm(config, weights, where)
    else:  # Sequential
        unknown = set(config) - {"models"}
        if unknown:
            raise ValueError(f"{where}: unsupported Sequential config keys {sorted(unknown)}")
        if weights.size != 0:
            raise ValueError(
                f"{where}: Sequential top-level weights must be empty; "
                "weights belong to the child models"
            )
        children_raw = config.get("models")
        if not isinstance(children_raw, list) or not children_raw:
            raise ValueError(f"{where}: Sequential config requires a non-empty models list")
        children = []
        child_rates = []
        for i, child_doc in enumerate(children_raw):
            child_where = f"{where} child {i}"
            child = _parse(child_doc, child_where, depth + 1)
            children.append(child)
            child_rates.append(child["raw_sample_rate"])
        # Mirrors upstream: every child must carry the same sample rate,
        # and a top-level rate must match it.
        if any(rate != child_rates[0] for rate in child_rates):
            raise ValueError(f"{where}: Sequential children have inconsistent sample rates")
        if raw_rate is not None and raw_rate != child_rates[0]:
            raise ValueError(f"{where}: Sequential sample rate does not match its children")
        node = {"architecture": "Sequential", "children": children}

    node["version"] = version
    node["raw_sample_rate"] = raw_rate
    node["sample_rate"] = SR
    return node


def _load_model(path):
    """Parse and validate a .nam file; return (node, manifest info)."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        raise
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p}: invalid .nam JSON: {exc}") from exc
    node = _parse(doc, str(p), depth=0)
    name = None
    metadata = doc.get("metadata") if isinstance(doc, dict) else None
    if isinstance(metadata, dict) and isinstance(metadata.get("name"), str):
        name = metadata["name"]
    info = {
        "architecture": node["architecture"],
        "version": node["version"],
        "sample_rate": node["sample_rate"],
        "name": name,
    }
    return node, info


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def _fir(x, taps, bias):
    n = x.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if taps.size == 1:
        y = taps[0] * x
    elif n * taps.size <= 4_000_000:
        y = np.convolve(x, taps)[:n]
    else:
        nfft = 1 << int(math.ceil(math.log2(n + taps.size - 1)))
        y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(taps, nfft), nfft)[:n]
    if bias is not None:
        y = y + bias
    return y


def _sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def _run_lstm(node, x):
    hidden = node["hidden_size"]
    inp = x.reshape(-1, 1)
    out = inp
    for layer in node["layers"]:
        h = layer["h0"].copy()
        c = layer["c0"].copy()
        seq = np.empty((x.size, hidden), dtype=np.float64)
        for start in range(0, x.size, 65535):
            stop = min(start + 65535, x.size)
            pre = inp[start:stop] @ layer["Wih"].T + layer["b"]
            for t in range(stop - start):
                gates = pre[t] + layer["Whh"] @ h
                i = _sigmoid(gates[0:hidden])
                f = _sigmoid(gates[hidden:2 * hidden])
                g = np.tanh(gates[2 * hidden:3 * hidden])
                o = _sigmoid(gates[3 * hidden:4 * hidden])
                c = f * c + i * g
                h = o * np.tanh(c)
                seq[start + t] = h
        out = seq
        inp = seq
    return out @ node["head_w"] + node["head_b"]


def _run(node, x):
    architecture = node["architecture"]
    if architecture == "Linear":
        return _fir(x, node["taps"], node["bias"])
    if architecture == "LSTM":
        return _run_lstm(node, x)
    y = x
    for child in node["children"]:
        y = _run(child, y)
    return y


def nam(x, path):
    """Render mono 48 kHz audio through a ``.nam`` model, offline.

    ``x`` is a 1-D real finite array (samples at 48 kHz, float64 after
    conversion; no amplitude bound is imposed, NAM models are
    level-sensitive). ``path`` is a ``.nam`` file with a supported
    architecture (``Linear``, ``LSTM``, or a canonical ``Sequential`` of
    those) and an effective sample rate of 48 kHz. Returns a float64
    array with the same length as ``x``. Zero-length input returns
    zero-length output. Raises ``ValueError`` for unsupported rates or
    architectures, malformed files, and non-finite input or weights;
    ``RuntimeError`` if the model produces non-finite output.
    """
    audio = _validate_audio(x)
    node, _info = _load_model(path)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        y = _run(node, audio)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != audio.shape:
        raise RuntimeError("NAM model changed the signal length")
    if not np.all(np.isfinite(y)):
        raise RuntimeError("NAM model produced non-finite output")
    return y


# --------------------------------------------------------------------------
# Two-render level matching and WAV CLI
# --------------------------------------------------------------------------

def level_match_pair(a, b, peak_dbfs=-1.0):
    """Apply one shared gain to both renders under a joint peak bound.

    The gain is ``bound / joint_peak`` when the louder of the two peaks
    exceeds ``bound``, else 1 (never boosts). The same gain applies to
    both, so their relative level is untouched. Returns
    ``(a_scaled, b_scaled, gain)``.
    """
    if isinstance(peak_dbfs, bool) or not isinstance(peak_dbfs, (int, float)):
        raise ValueError(f"peak_dbfs must be a number, got {peak_dbfs!r}")
    if not math.isfinite(peak_dbfs) or peak_dbfs > 0.0:
        raise ValueError(f"peak_dbfs must be finite and <= 0, got {peak_dbfs!r}")
    left = _validate_audio(a, "a")
    right = _validate_audio(b, "b")
    if left.shape != right.shape:
        raise ValueError(f"a and b must have the same shape, got {left.shape} and {right.shape}")
    bound = 10.0 ** (float(peak_dbfs) / 20.0)
    joint_peak = 0.0
    if left.size:
        joint_peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))))
    gain = 1.0 if joint_peak == 0.0 or joint_peak <= bound else bound / joint_peak
    return left * gain, right * gain, gain


def _read_wav_mono(path):
    from scipy.io import wavfile

    rate, data = wavfile.read(path)
    if rate != SR:
        raise ValueError(f"{path}: unsupported sample rate {rate}, expected {SR}")
    arr = np.asarray(data)
    if arr.ndim != 1:
        raise ValueError(f"{path}: expected mono WAV, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{path}: WAV has no frames")
    if arr.dtype.kind == "f":
        out = arr.astype(np.float64)
    elif arr.dtype.kind == "i":
        out = arr.astype(np.float64) / float(2 ** (8 * arr.dtype.itemsize - 1))
    elif arr.dtype.kind == "u" and arr.dtype.itemsize == 1:
        out = (arr.astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"{path}: unsupported WAV sample dtype {arr.dtype}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{path}: WAV samples must be finite")
    return out


def _write_wav(path, x):
    from scipy.io import wavfile

    path = Path(path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), SR, x.astype(np.float32))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stats(x):
    return {
        "peak": float(np.max(np.abs(x))) if x.size else 0.0,
        "rms": float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0,
    }


def render_pair(input_wav, nam_path, out_a, out_b, manifest_path, peak_dbfs=-1.0):
    """Render dry/NAM pair WAVs with joint peak bounding; write a manifest.

    Render A is the dry input, render B is the ``.nam`` output. Both get
    the same gain from :func:`level_match_pair`. The manifest is a local
    JSON record for ABX use (hashes, peaks, gain, model identity); it
    names the roles, so keep it local and do not publish it with blind
    clips. Returns the manifest dict.
    """
    if isinstance(peak_dbfs, bool) or not isinstance(peak_dbfs, (int, float)) \
            or not math.isfinite(peak_dbfs) or peak_dbfs > 0.0:
        raise ValueError(f"peak_dbfs must be finite and <= 0, got {peak_dbfs!r}")
    dry = _read_wav_mono(input_wav)
    _node, info = _load_model(nam_path)
    wet = nam(dry, nam_path)
    scaled_a, scaled_b, gain = level_match_pair(dry, wet, peak_dbfs)
    bound = 10.0 ** (float(peak_dbfs) / 20.0)
    joint_peak = max(_stats(dry)["peak"], _stats(wet)["peak"])

    _write_wav(out_a, scaled_a)
    _write_wav(out_b, scaled_b)

    manifest = {
        "format_version": 1,
        "kind": "nam-abx-pair",
        "local_only": True,
        "sample_rate": SR,
        "source_wav": {
            "path": str(input_wav),
            "sha256": _sha256(input_wav),
            "frames": int(dry.size),
            "channels": 1,
            **_stats(dry),
        },
        "model": {
            "path": str(nam_path),
            "sha256": _sha256(nam_path),
            "architecture": info["architecture"],
            "version": info["version"],
            "sample_rate": info["sample_rate"],
            "name": info["name"],
        },
        "renders": {
            "a": {
                "path": str(out_a),
                "role": "dry",
                "sha256": _sha256(out_a),
                **_stats(scaled_a),
            },
            "b": {
                "path": str(out_b),
                "role": "nam",
                "sha256": _sha256(out_b),
                **_stats(scaled_b),
            },
        },
        "level_matching": {
            "method": "joint_peak_bound",
            "peak_bound_dbfs": float(peak_dbfs),
            "peak_bound": bound,
            "joint_peak_before": joint_peak,
            "gain": gain,
            "gain_dbfs": 20.0 * math.log10(gain) if gain > 0.0 else 0.0,
        },
    }
    manifest_path = Path(manifest_path)
    if manifest_path.parent != Path("."):
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="devices.py",
        description="Offline speaker-lab devices (48 kHz mono).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    pair = sub.add_parser(
        "render-pair",
        help="write a dry/NAM WAV pair with joint peak bounding, plus a local ABX manifest",
    )
    pair.add_argument("input_wav", help="mono 48 kHz WAV input")
    pair.add_argument("nam_file", help=".nam model file (Linear, LSTM, or Sequential)")
    pair.add_argument("out_a", help="output WAV for render A (dry)")
    pair.add_argument("out_b", help="output WAV for render B (NAM)")
    pair.add_argument("--manifest", required=True, help="local ABX manifest JSON path")
    pair.add_argument(
        "--peak-dbfs", type=float, default=-1.0,
        help="joint peak bound in dBFS (default: -1.0)",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "render-pair":
            render_pair(
                args.input_wav, args.nam_file, args.out_a, args.out_b,
                args.manifest, peak_dbfs=args.peak_dbfs,
            )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
