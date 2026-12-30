"""Offline Circuit Lab mono 48 kHz bridge."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

_DEFAULT = Path(__file__).resolve().parent / "amp/target/release/speaker-amp"


def render(x, amp, hz, z, *, primary_h=None):
    """Return (terminal volts, JSON-compatible diagnostics) at fixed stock 8-ohm drive."""
    if amp not in ("set", "set_tube", "pp", "ss"):
        raise ValueError("expected set, set_tube, pp or ss")
    if primary_h is not None and (amp not in ("set", "set_tube") or not 1 <= primary_h <= 500):
        raise ValueError("primary_h requires SET and 1 to 500 H")
    if np.iscomplexobj(x) or np.iscomplexobj(hz):
        raise ValueError("real samples and frequencies required")
    x = np.asarray(x, dtype="<f8")
    hz = np.asarray(hz, dtype=float)
    z = np.asarray(z, dtype=complex)
    if x.ndim != 1 or not x.size or not np.all(np.abs(x) <= 1):
        raise ValueError("expected nonempty normalized mono audio")
    if (hz.ndim != 1 or hz.shape != z.shape or not 3 <= hz.size <= 2000
            or not np.all(np.diff(hz) > 0) or not 2 <= hz[0] <= 20
            or hz[-1] != 20000 or not np.all(np.isfinite(z)) or np.any(z.real < 0)
            or np.any(np.abs(z) < .1) or np.any(np.abs(z) > 100000)):
        raise ValueError("invalid passive impedance curve, expected 2 to 20000 Hz")
    with TemporaryDirectory() as tmp:
        curve, src, dst = (Path(tmp) / name for name in ("load.json", "in", "out"))
        curve.write_text(json.dumps(np.column_stack((hz, z.real, z.imag)).tolist()))
        x.tofile(src)
        args = [os.environ.get("SPEAKER_AMP", _DEFAULT), amp, curve, src, dst]
        if primary_h is not None:
            args.append(str(float(primary_h)))
        proc = subprocess.run(args, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout + proc.stderr)
        stats = json.loads(proc.stdout)
        y = np.fromfile(dst, dtype="<f8")
        if y.shape != x.shape or not np.isfinite(y).all():
            raise RuntimeError("invalid terminal waveform")
        return y, stats
