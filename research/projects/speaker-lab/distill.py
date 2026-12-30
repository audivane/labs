"""Fit a compact residual around each cold radiator, before propagation."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy import signal
from scipy.io import wavfile

import physical

RATE = physical.RATE
OUT = Path(__file__).resolve().parent / 'results'
BOXES = {'sealed': {'vented': False}, 'vented': {'vented': True}}
RIDGE = (1e-8, 1e-5, 1e-3, .03, .3)
DUAL = ((43, 983), (79, 1531))
BURST = ((37, 930, .08), (67, 1270, .45))


def grid(split):
    """Yield unique cold voltage clips. All levels are full-clip peak volts."""
    if split in ('fit', 'validation'):
        t = np.arange(RATE)/RATE
        valid = split == 'validation'
        for i, level in enumerate((3, 7) if valid else (1, 4, 8)):
            rng = np.random.default_rng(1450 + i + 100*valid)
            phase = rng.uniform(0, 360)
            x = signal.chirp(t, 22, t[-1], 2600, method='logarithmic', phi=phase)
            freqs = (31, 71, 181, 521, 1051, 2333) if valid else (27, 53, 101, 347, 1129, 2027)
            y = sum(np.sin(2*np.pi*f*t+rng.uniform(0, 2*np.pi)) for f in freqs)
            y *= .65 + .35*np.sin(2*np.pi*(3 if valid else 2)*t)
            for kind, data in [('sweep', x), ('sparse', y)]:
                yield kind, level, (), drive(data, level)
    elif split == 'test':
        t = np.arange(2*RATE)/RATE
        for level in (2, 6, 12):
            for a, b in DUAL:
                x = np.sin(2*np.pi*a*t) + .2*np.sin(2*np.pi*b*t + .7)
                yield 'dual', level, (a, b), drive(x, level)
            for a, b, duration in BURST:
                gate = np.clip(np.minimum(t-.35, .35+duration-t)/.005, 0, 1)
                x = gate*np.sin(2*np.pi*a*t) + .04*np.sin(2*np.pi*b*t+.3)
                yield 'burst', level, (a, b, duration), drive(x, level)
    else:
        raise ValueError('unknown split')


def drive(x, level):
    tapered = x * signal.windows.tukey(len(x), .02)
    return tapered * (level/np.max(abs(tapered)))


def features(volts, config):
    """Expose only linear states and dynamics, never nonlinear teacher states."""
    driver, _ = physical._parameters(config)
    apply = physical._filters(driver)
    i, x, v, u, linear = apply(volts)
    z = x/.004
    odd, even = z/(1+z*z), z*z/(1+z*z)
    # One-pole current power, strictly prior samples. No state across files.
    def power(seconds):
        a = np.exp(-1/(RATE*seconds))
        return signal.lfilter([0., 1-a], [1., -a], i*i)
    banks = [[i*odd, i*even, v*odd, v*even, i*power(.08), i*power(4.)],
             [x*odd, x*even, i*odd, i*even, i*i, i*i*even]]
    if driver.vented:
        w = u/(physical.PORT_AREA*8.)
        banks.append([u*w*w/(1+w*w)])
    return linear, banks, apply


def design(volts, config):
    linear, banks, apply = features(volts, config)
    zero = np.zeros_like(linear)
    columns = [apply(*([zero]*k + [f]))[-1] for k, bank in enumerate(banks) for f in bank]
    return linear, np.column_stack(columns)


def predict(volts, config, weights):
    linear, banks, apply = features(volts, config)
    if len(weights) != sum(map(len, banks)) or not np.isfinite(weights).all():
        raise ValueError('wrong coefficients')
    it = iter(weights)
    drives = [sum(next(it)*f for f in bank) for bank in banks]
    return linear + apply(*drives)[-1]


def relative(e, y):
    ratio = np.linalg.norm(e)/np.linalg.norm(y)
    if not np.isfinite(ratio):
        raise ValueError('invalid reference or response')
    return float(20*np.log10(max(ratio, 1e-15)))


def solve(g, rhs, penalty):
    scale = np.sqrt(np.diag(g))
    a = g / scale[:, None] / scale[None, :]
    return np.linalg.solve(a + penalty*np.eye(len(g)), rhs/scale)/scale


def fit(config):
    gram = rhs = 0
    for _, _, _, volts in grid('fit'):
        y, _ = physical.render(volts, config)
        linear, f = design(volts, config)
        # Every file contributes its own squared relative error.
        gram += f.T @ f / (y@y)
        rhs += f.T @ (y-linear) / (y@y)
    candidates = [solve(gram, rhs, p) for p in RIDGE]
    scores = []
    for _, _, _, volts in grid('validation'):
        y, _ = physical.render(volts, config)
        linear, f = design(volts, config)
        scores.append([relative(y-linear-f@w, y) for w in candidates])
    means = np.mean(scores, axis=0)
    best = int(means.argmin())
    return dict(coefficients=candidates[best].tolist(), selected_penalty=RIDGE[best],
                validation_db=dict(zip(map(str, RIDGE), means.tolist())))


def metrics(y, p, kind, probe):
    e = y-p
    row = dict(residual_db=relative(e, y), level_db=relative(p, y),
               sideband_dbc=None, recovery_db=None)
    if kind == 'dual':
        a, b = probe
        sl = slice(RATE//2, RATE*3//2)
        bins = [b-a, b+a, b-2*a, b+2*a]
        row['sideband_dbc'] = relative(np.fft.rfft(e[sl])[bins], np.fft.rfft(y[sl])[[b]])
    elif kind == 'burst':
        end = round((.35+probe[2])*RATE)
        sl = slice(end, end+RATE//10)
        row['recovery_db'] = relative(e[sl], y[sl])
    return row


def export_pair(folder, y, p):
    # Scale ONLY after both renders, preserving the driven operating point.
    audio = np.stack([y, p])
    norms = np.linalg.norm(audio, axis=1)
    if not np.isfinite(audio).all() or np.any(norms == 0):
        raise ValueError('missing listening signal')
    gains = 1/norms
    gains *= .5 / np.max(abs(audio*gains[:, None]))
    folder.mkdir(parents=True, exist_ok=True)
    for name, x, g in zip(('physical', 'fitted'), audio, gains):
        wavfile.write(folder/f'{name}.wav', RATE, (x*g).astype('f4'))
    return gains.tolist()


def main(abx):
    OUT.mkdir(exist_ok=True)
    info, rows = {}, []
    for name, config in BOXES.items():
        start = time.monotonic()
        profile = fit(config)
        profile['fit_validate_s'] = time.monotonic()-start
        profile['parameters'] = physical.DEFAULTS | config
        profile['abx_gains'] = {}
        info[name] = profile
        seconds = dict(physical=0., linear=0., behavioral=0., fitted=0.)
        for kind, level, probe, x in grid('test'):
            start = time.monotonic()
            y, telemetry = physical.render(x, config)
            seconds['physical'] += time.monotonic()-start
            for model in ('linear', 'behavioral', 'fitted'):
                start = time.monotonic()
                p = (predict(x, config, profile['coefficients']) if model == 'fitted'
                     else physical.render(x, config, model)[0])
                seconds[model] += time.monotonic()-start
                rows.append(dict(box=name, family=kind, peak_v=level, bass_hz=probe[0],
                                 probe_hz=probe[1], model=model, **metrics(y, p, kind, probe),
                                 excursion_mm=telemetry['peak_excursion_mm'],
                                 temp_rise_c=telemetry['peak_temp_rise_c']))
                if abx and model == 'fitted' and level == 6:
                    label = f'{kind}-{probe[0]}'
                    profile['abx_gains'][label] = export_pair(abx/name/label, y, p)
        profile['render_s_for_24s'] = seconds
        print(name, profile['selected_penalty'], seconds, flush=True)
    (OUT/'distill.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    with (OUT/'distill.csv').open('w') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--abx', type=Path, help='write post-drive RMS-matched pairs outside Git')
    main(parser.parse_args().abx)
