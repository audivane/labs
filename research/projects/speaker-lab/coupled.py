"""Sample-synchronous load feedback at 192 or 384 kHz, before propagation."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy import signal

import circuit
import physical

CHANNELS = ('woofer', 'tweeter', 'volts', 'current', 'coil')
SKIRT = 39  # each side, in 48 kHz frames, as in Circuit Lab's 110 dB filter


def render(drive, config, *, factor=4, radiators_only=False):
    """Solve one cold path. Input is a normalized source with drive already applied."""
    return _solve(drive, config, factor, False, radiators_only)


def render_stereo(drive, config, *, factor=4, radiators_only=False):
    """Simultaneous stereo. Return frames by two for each trace and two stats maps."""
    return _solve(drive, dict(config, supply="shared"), factor, True, radiators_only)


def parameters(c, factor):
    """Electrical job fields shared by the solver and offline export after lab.design."""
    if type(factor) is not int or factor not in (4, 8):
        raise ValueError('Use 4x or 8x electrical oversampling')
    driver, scales = physical._parameters(c)
    return dict(amp=c['amp'], primary_h=c['primary_h'], factor=factor, driver=asdict(driver),
                scales=scales, crossover_hz=c['crossover_hz'], tweeter=c['tweeter'],
                shared=c['supply'] == 'shared')


def _solve(drive, config, factor, shared, radiators_only):
    channels = CHANNELS[:2] if radiators_only else CHANNELS
    from lab import design

    c = design(config)
    cfg = parameters(c, factor)
    if np.iscomplexobj(drive):
        raise ValueError('Expected a real source')
    x = np.asarray(drive, dtype=float)
    if shared != (c["supply"] == "shared"):
        raise ValueError('Shared supply requires stereo input')
    lanes = 2 if shared else 1
    if (x.ndim != (2 if shared else 1) or (shared and x.shape[1] != 2)
            or not 0 < len(x) <= 12*physical.RATE or not np.all(abs(x) <= 1.000001)):
        raise ValueError(f'Expected up to 12 s of finite normalized {lanes}-channel input')
    cfg['radiators_only'] = radiators_only
    # Preserve both skirts during the nonlinear step, then remove the common
    # delay after decimation. No per-channel or per-clip alignment.
    taps = signal.firwin(2*SKIRT*factor+1, 1/factor, window=('kaiser', signal.kaiser_beta(110)))
    up = signal.resample_poly(np.pad(x, ((SKIRT, SKIRT), (0, 0)) if shared else SKIRT), factor, 1, window=taps)
    with TemporaryDirectory() as tmp:
        job, src, dst = (Path(tmp) / name for name in ('load.json', 'in', 'out'))
        job.write_text(json.dumps(cfg, allow_nan=False))
        up.astype('<f8', copy=False).tofile(src)
        process = subprocess.run([os.environ.get('SPEAKER_AMP', circuit._DEFAULT),
                                  'coupled', job, src, dst], capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError('Coupled solve failed. ' + (process.stderr or process.stdout)[:400])
        stats = json.loads(process.stdout)
        samples = np.fromfile(dst, dtype='<f8')
    if samples.size != len(up)*lanes*len(channels) or not np.isfinite(samples).all():
        raise RuntimeError('Invalid coupled outputs')
    reports = stats if shared else [stats]
    if len(reports) != lanes or any(r['solver_rate'] != physical.RATE * factor or
                                   not np.isfinite(list(r.values())).all() for r in reports):
        raise RuntimeError('Invalid coupled telemetry')
    signals = samples.reshape(len(up), lanes, len(channels))
    values = signal.resample_poly(signals, 1, factor, axis=0, window=taps)[SKIRT:-SKIRT]
    result = {key: values[:, :, i] if shared else values[:, 0, i]
              for i, key in enumerate(channels)}
    if np.any(x) and not np.any(result['woofer' if radiators_only else 'volts']):
        raise RuntimeError('Unexpected silent amplifier output')
    return dict(result, stats=stats)
