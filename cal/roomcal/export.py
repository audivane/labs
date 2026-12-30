"""Write per-route FIRs as an Audivane convolution item (a FIR matrix).

Audivane's matrix item (docs/control-plane.md, "Convolution chain"):
    {"name", "enabled", "gain_db", "matrix": [{"in", "out", "ir_path", "channel"?, "gain_db"?}]}
with out_j = sum_i F_ji * in_i over the chain's channels. One item describes one device's
chain (the main device's; a follower runs a copy of it until per-follower chains exist).
No filter design here: this only packages filters.
"""
import json
import os
import shlex

import numpy as np
from scipy.io import wavfile

DEFAULT_CHANNELS = {"L": 0, "R": 1}


def _index(key, names, what):
    if isinstance(key, (int, np.integer)):
        return int(key)
    if key in names:
        return names[key]
    if str(key).isdigit():
        return int(key)
    raise ValueError(f"unknown {what} channel {key!r} (known: {', '.join(names) or 'none'})")


def write_wav(path, fs, h):
    """Mono 32-bit float WAV (Audivane reads 16/24/32-bit int or 32-bit float)."""
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 1 or len(h) == 0 or not np.all(np.isfinite(h)):
        raise ValueError(f"{path}: a filter must be a non-empty 1-D array of finite samples")
    wavfile.write(path, int(fs), h.astype(np.float32))


def matrix_item(entries, name=None, gain_db=0.0, enabled=True):
    """entries: [(in_index, out_index, path, channel or None, gain_db)] -> the item dict."""
    seen = set()
    matrix = []
    for i, o, path, ch, g in entries:
        if (i, o) in seen:
            raise ValueError(f"two filters for in {i} -> out {o}")
        seen.add((i, o))
        e = {"in": int(i), "out": int(o), "ir_path": os.path.abspath(path)}
        if ch is not None:
            e["channel"] = int(ch)
        if g:
            e["gain_db"] = float(g)
        matrix.append(e)
    matrix.sort(key=lambda e: (e["out"], e["in"]))
    item = {"name": name, "enabled": bool(enabled), "gain_db": float(gain_db), "matrix": matrix}
    if name is None:
        del item["name"]
    return item


def write_matrix(filters, out_dir, fs, inputs=None, outputs=None, name=None, gain_db=0.0, prefix="F"):
    """Write each FIR as a mono WAV and return the matrix item.

    filters: {(out, in): taps}, out/in channel names (looked up in outputs/inputs, default
    L=0, R=1) or indices, e.g. {("L", "L"): f_ll, ("R", "R"): f_rr}. The files are named
    <prefix>_<out><in>.wav like the maths (F_LR: from R into L).
    """
    inputs = DEFAULT_CHANNELS if inputs is None else inputs
    outputs = DEFAULT_CHANNELS if outputs is None else outputs
    os.makedirs(out_dir, exist_ok=True)
    entries = []
    for (o, i), h in filters.items():
        path = os.path.join(out_dir, f"{prefix}_{o}{i}.wav")
        write_wav(path, fs, h)
        entries.append((_index(i, inputs, "input"), _index(o, outputs, "output"), path, None, 0.0))
    return matrix_item(entries, name=name, gain_db=gain_db)


def conv_set_command(item, avdsp="avdsp"):
    """The `avdsp ctl conv set IN:OUT[:CH]=PATH ...` line for a matrix item (per-entry gains
    have no CLI form: those need the JSON item)."""
    if any(e.get("gain_db") for e in item["matrix"]):
        raise ValueError("per-entry gain_db can't be given on the avdsp command line; use the JSON item")
    args = [avdsp, "ctl", "conv", "set"]
    for e in item["matrix"]:
        spec = f"{e['in']}:{e['out']}" + (f":{e['channel']}" if "channel" in e else "")
        args.append(f"{spec}={e['ir_path']}")
    if item.get("gain_db"):
        args.append(f"--gain-db={item['gain_db']:g}")
    if item.get("name"):
        args += ["--name", item["name"]]
    return " ".join(shlex.quote(a) for a in args)


def parse_filter_arg(s):
    """'IN:OUT[:CH]=PATH' with IN/OUT channel names or indices -> (in, out, ch, path)."""
    spec, sep, path = s.partition("=")
    parts = spec.split(":")
    if not sep or not path or len(parts) not in (2, 3) or not all(parts):
        raise ValueError(f"bad filter {s!r}: expected IN:OUT[:CH]=FILE.wav")
    ch = int(parts[2]) if len(parts) == 3 else None
    return parts[0], parts[1], ch, path


def item_from_files(args, inputs=None, outputs=None, name=None, gain_db=0.0, copy_to=None):
    """Matrix item from 'IN:OUT[:CH]=FILE.wav' arguments. With copy_to, each filter (its
    channel CH) is rewritten there as a mono float WAV named F_<OUT><IN>.wav."""
    inputs = DEFAULT_CHANNELS if inputs is None else inputs
    outputs = DEFAULT_CHANNELS if outputs is None else outputs
    entries = []
    for a in args:
        i, o, ch, path = parse_filter_arg(a)
        fs, x = wavfile.read(path)
        nch = 1 if x.ndim == 1 else x.shape[1]
        if ch is None and nch != 1:
            raise ValueError(f"{path} has {nch} channels: give IN:OUT:CH=FILE")
        if ch is not None and ch >= nch:
            raise ValueError(f"{path} has {nch} channel(s), no channel {ch}")
        ii, oi = _index(i, inputs, "input"), _index(o, outputs, "output")
        if copy_to:
            os.makedirs(copy_to, exist_ok=True)
            col = x if x.ndim == 1 else x[:, ch]
            if col.dtype.kind == "i":
                col = col.astype(np.float64) / (2.0 ** (8 * col.dtype.itemsize - 1))
            path = os.path.join(copy_to, f"F_{o}{i}.wav")
            write_wav(path, fs, col)
            ch = None
        entries.append((ii, oi, path, ch, 0.0))
    return matrix_item(entries, name=name, gain_db=gain_db)


def dump(item):
    return json.dumps(item, indent=2)
