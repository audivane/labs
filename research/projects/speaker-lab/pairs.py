"""Private, level-matched stereo comparisons of two saved Speaker Lab designs."""
import io
import json
import math
import zipfile

import numpy as np
from scipy.io import wavfile

import lab


def render_pair(player, x, designs):
    """Return two float32 WAVs and a private key. Only trim after rendering."""
    if not isinstance(designs, dict) or designs.keys() != {'A', 'B'}:
        raise ValueError('Save both A and B designs before exporting a pair')
    configs = {side: lab.design(designs[side]) for side in ('A', 'B')}
    if not np.any(x):
        raise ValueError('Cannot match a silent input')

    audio, sides = {}, {}
    for side, config in configs.items():
        y, telemetry = player.render(x, config)
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError(f'Invalid {side} render')
        rms = math.sqrt(float(np.mean(np.square(y, dtype=np.float64))))
        if not rms:
            raise ValueError(f'Cannot match silent {side} render')
        peak = float(np.max(np.abs(y)))
        attenuation = float(telemetry['attenuation_db'])
        # Raw levels describe the signal before Playback.render's output trim.
        sides[side] = dict(config=config, render_attenuation_db=attenuation,
                           raw_rms_db=20*math.log10(rms) + attenuation,
                           raw_peak_db=20*math.log10(peak) + attenuation,
                           render_rms=rms, render_peak=peak)
        if config['coupling'] == 'fitted':
            from coupled_fit import profile_id
            sides[side]['fit_id'] = profile_id(player.fit)
        audio[side] = y

    # One gain per file preserves channel balance. Limit the common RMS to
    # the quieter render and to the available peak headroom on both sides.
    target = min(s['render_rms'] * min(1., .5/s['render_peak']) for s in sides.values())
    # The session can override an ideal amp with a NAM or replace the room.
    # Record the actual routing without copying private model or session paths.
    routing = {key: getattr(player, key, None) is not None
               for key in ('brir', 'headphones', 'correction')}
    routing['nam'] = getattr(player, 'nam_path', None) is not None
    manifest = dict(sample_rate_hz=lab.RATE, channels=2, frames=len(x),
                    matched_rms=target, routing=routing, sides=sides)
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as archive:
        for side, values in sides.items():
            gain = target / values['render_rms']
            values['match_trim_db'] = 20*math.log10(gain)  # signed gain, never positive
            samples = (audio[side]*gain).astype('<f4')
            if not np.any(samples):
                raise ValueError(f'Silent {side} export at float32 precision')
            wav = io.BytesIO()
            wavfile.write(wav, lab.RATE, samples)
            archive.writestr(side+'.wav', wav.getvalue())
        archive.writestr('manifest.json', json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    return output.getvalue()
