"""Speaker Lab. Mono electrical paths remain separate until propagation."""
from dataclasses import dataclass, asdict
import base64
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

import circuit
import field
import physical
import space

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RATE = 48000
DEFAULT = dict(physical.DEFAULTS, amp="ideal", tier="linear", coupling="fixed",
               supply="independent", tweeter="flat", field="geometric", primary_h=9.92, width_m=4.5, length_m=6.,
               height_m=2.8, distance_m=2., spacing_m=1.8, toe_deg=24., absorption=.55,
               wet=.3, decay_s=.32, radius_m=.15, crossover_hz=2200., drive_db=-12.)
LIMITS = {k: (*v, .01 if k in ('qes', 'le_mh') else .1 if k in ('qms', 're_ohm',
          'tuning_hz', *physical.MECHANISMS) else 1) for k, v in physical.LIMITS.items()}
LIMITS.update(primary_h=(1, 500, .01), width_m=(2, 12, .1), length_m=(2, 16, .1), height_m=(2, 6, .1),
              spacing_m=(.4, 5, .05), distance_m=(.6, 8, .05), toe_deg=(0, 75, 1),
              absorption=(.05, 1, .01), wet=(0, 1, .01), decay_s=(0, 1.5, .01),
              radius_m=(0, .45, .05), crossover_hz=(0, 6000, 100), drive_db=(-48, 0, 1))
CHOICES = dict(supply=['independent', 'shared'], tweeter=['flat', 'physical'],
               field=['geometric', 'hybrid'], coupling=['fixed', 'coupled', 'fitted'], amp=['ideal', 'set', 'set_tube', 'pp', 'ss'], tier=['linear', 'behavioral', 'physical'])


def recovery_workers():
    """Cap parallel teacher renders at both the launcher and job budgets."""
    budgets = [int(os.environ[k]) for k in ('AUDIVANE_CPUS', 'RIGPACE_CPUS') if k in os.environ]
    return max(1, min(2, min(budgets, default=1)))


def design(values):
    # The optional field engine is a per-render choice. Keep old fit configs intact.
    if not isinstance(values, dict) or values.keys() - DEFAULT.keys() - {'field_backend'}:
        raise ValueError("Unknown design field")
    if 'field_backend' in values and values['field_backend'] not in ('cpu', 'gpu'):
        raise ValueError("Expected CPU or GPU for the hybrid field")
    c = DEFAULT | values
    for key, (lo, hi, _) in LIMITS.items():
        if type(c[key]) not in (int, float) or not lo <= c[key] <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
    if type(c['vented']) is not bool or any(c[k] not in v for k, v in CHOICES.items()):
        raise ValueError("Unknown amplifier, tier or enclosure")
    if c['spacing_m'] >= c['width_m'] or .55+c['distance_m']+c['radius_m'] >= c['length_m']:
        raise ValueError("Speaker and listening positions must fit inside the room")
    return c


def network(f, c):
    """Ideal source at the terminals. Series L to woofer, series C to resistive tweeter."""
    z = physical.impedance(f, c)
    if not c['crossover_hz']:
        return z, np.ones_like(z), np.zeros_like(z)
    s = 1j * f / c['crossover_hz']
    zw = z + s * c['re_ohm']
    if c.get('tweeter') == 'physical':
        import tweeter
        branch, pressure = tweeter.network(f, c)
        # Return the effective drive for the plot and cold preview (0.4 Pa/V).
        return 1/(1/zw + 1/branch), z/zw, pressure/.40
    high = s / (1+s)
    return 1/(1/zw + high/8), z/zw, high


def paths(c):
    # Sample the voltage dividers on a bilinear grid for a causal discrete response.
    freq = np.fft.rfftfreq(65536, 1/RATE)
    _, low, high = network(RATE/np.pi * np.tan(np.pi*freq/RATE), c)
    return tuple(np.fft.irfft(h)[:16384] for h in (low, high))


def location(c):
    return np.array([c['width_m']/2, 1.2, .55+c['distance_m']])


def room(c, seat, side, tweeter):
    angle = np.deg2rad(c['toe_deg'])
    source = [c['width_m']/2 + side*c['spacing_m']/2, 1.2 if tweeter else 1., .55]
    return space.room_ir(source, seat, [-side*np.sin(angle), 0, np.cos(angle)],
                         .013 if tweeter else math.sqrt(c['sd_cm2']*1e-4/np.pi),
                         (c['width_m'], c['height_m'], c['length_m']),
                         c['absorption'], c['decay_s'], c['wet'])


def render_room(c, seat, side, tweeter):
    """The wave solver runs on full renders only, never during slider edits."""
    geometric = room(c, seat, side, tweeter)
    if c['field'] == 'hybrid' and c['wet']:
        return field.hybrid(c, seat, side, tweeter, geometric)
    return geometric


def convolve(x, h):
    return signal.oaconvolve(x, h)[:len(x)]


def wav(path, channels):
    rate, data = wavfile.read(path)
    if rate != RATE or data.ndim != 2 or data.shape[1] != channels or not 0 < len(data) <= RATE*6:
        raise ValueError(f"Expected 48 kHz WAV with {channels} channels and up to 6 seconds")
    if data.dtype.kind not in 'if' or not np.isfinite(data).all():
        raise ValueError("Use finite float or signed PCM")
    if data.dtype.kind == 'i':
        return data.astype(float) / -float(np.iinfo(data.dtype).min)
    return data.astype(float)


def destination(session, names=None):
    """Fit B to neutral once. A is already rendered, never apply its target twice."""
    sys.path.insert(0, str(ROOT / 'cal'))
    from roomcal import design as d, design3 as d3
    p = d.Params(tilt_db_oct=0., bass_shelf_db=0.)
    p3 = d3.Params3()
    from roomcal.server import session as sessions, miccal
    base = Path(session)
    manifest = base / 'session.json'
    if manifest.is_file():
        included, centre = sessions.load(manifest).design_positions()
        if not centre or (names and (not set(names) <= set(included) or centre not in names)):
            raise ValueError('Use included measurements and the active seat')
        names = names or included
    else:
        centre = names[0] if names else 'p01'
    calibration = base / 'mic-cal.txt'
    cal = miccal.parse(calibration.read_text()) if calibration.exists() else None
    session = str(session)
    if d3.session_has_sub(session, names):
        raise ValueError('Lab playback requires stereo mains. Use Roomcal design for sub routing.')
    an = d3.analyse(session, p, p3, positions=names, centre=centre, cal=cal)
    if any('--active' in (q.meta.get('measure_play') or {}).get('command', [])
           or q.meta.get('info', {}).get('clipped') or set(q.meta['targets']) != {'L','R'}
           for q in an.positions):
        raise ValueError('Use unclipped L/R-only calibration measurements')
    y, mono = d3.combined_spectra(an, None, p)
    curves = d3.combined_correction(an, y, mono, p, None, p3)[0]
    filters = tuple(d3.build(an.f, curves[ch], p) for ch in 'LR')
    if any(not np.isfinite(h).all() or d.fir_peak_db(h) > p.peak_cap + .25 for h in filters):
        raise ValueError("Destination filter exceeds the allowed boost")
    return filters


def _response_db(power, hz):
    smooth = gaussian_filter1d(power, 3.4, axis=1, mode='nearest')
    db = 10*np.log10(np.maximum(smooth.mean(axis=0), 1e-15))
    db -= db[(hz >= 500) & (hz <= 2000)].mean()
    return db, smooth


def _bass_f3(hz, db):
    """Low-side -3 dB crossing of the displayed bass peak, on a log Hz axis."""
    peak = np.argmax(db[hz <= 200])
    threshold = db[peak] - 3
    below = np.flatnonzero(db[:peak] < threshold)
    if not below.size:
        return None
    i = below[-1]
    fraction = (threshold - db[i]) / (db[i+1] - db[i])
    return float(hz[i] * (hz[i+1] / hz[i])**fraction)


@dataclass
class Playback:
    correction: tuple | None = None
    brir: np.ndarray | None = None
    headphones: np.ndarray | None = None
    nam_path: Path | None = None
    fit: dict | None = None

    def __post_init__(self):
        if self.fit is not None and self.nam_path is not None:
            raise ValueError('An amp-only capture and a coupled fit cannot be combined')
        if self.brir is not None and self.correction is not None:
            raise ValueError('Choose a speaker destination OR binaural reproduction')
        if self.headphones is not None and self.brir is None:
            raise ValueError('Headphone correction requires a raw BRIR')

    def model(self, values, *, live=False):
        c = design(values)
        lo, hi = paths(c)
        bass, _ = physical.render(np.pad(lo, (0, 8192)), c, 'linear')
        treble = hi * .40  # illustrative flat tweeter, Pa/V at one metre
        center = location(c)
        seats = [center]
        if c['radius_m']:
            seats.extend(space.seat_grid(center, c['radius_m'], 4))
        # Retain the original 80 samples per decade and exact Roomcal grid.
        target_hz = np.geomspace(20, 20000, 241)
        f = np.r_[np.geomspace(10, 20, 24, endpoint=False), target_hz]
        powers, preview, post, tweeter = [], [], [], []
        for j, seat in enumerate(seats):
            # Mirrored geometry. The four offset seats include both horizontal directions.
            woofer_path = room(c, seat, -1, False)
            h = signal.oaconvolve(bass, woofer_path)
            if c['crossover_hz']:
                t = signal.oaconvolve(treble, room(c, seat, -1, True))
                h[:len(t)] += t
            if j == 0:
                for filt in self.correction or ([1.], [1.]):
                    preview.append(signal.oaconvolve(h, filt))
                    if live and self.brir is None:
                        post.append(signal.oaconvolve(woofer_path, filt))
                        if c['crossover_hz']:
                            tweeter.append(signal.oaconvolve(t, filt))
            n = max(131072, len(h))
            power = abs(np.fft.rfft(h, n))**2
            powers.append(np.interp(f, np.fft.rfftfreq(n, 1/RATE), power))
        # Average power before log smoothing. Clamp only the exported target.
        powers = np.asarray(powers)
        db, smooth = _response_db(powers, f)
        # Smooth the export separately to keep the original edge condition at 20 Hz.
        target_db, _ = _response_db(powers[:, -len(target_hz):], target_hz)
        spread = np.ptp(10*np.log10(np.maximum(smooth, 1e-15)), axis=0)
        z = network(f, c)[0]
        csv = 'frequency_hz,gain_db\n' + ''.join(
            f'{hz:.5f},{gain:.5f}\n' for hz, gain in zip(target_hz, np.clip(target_db, -24, 24)))
        if self.brir is not None:
            # Four paths in Web Audio true-stereo order. BRIR replaces the simulated room.
            mono = bass.copy()
            mono[:len(treble)] += treble
            post = list(self.brir.T)
            if self.headphones is not None:
                post = [signal.oaconvolve(h, self.headphones[:, i % 2])
                        for i, h in enumerate(post)]
            preview = [signal.oaconvolve(mono, path) for path in post]
            if c['crossover_hz']:
                tweeter = [treble]
        scale = max(1., max(np.max(abs(np.fft.rfft(h, max(131072, len(h)))))
                            for h in preview)) * (2 if self.brir is not None else 1)
        def packed(channels):
            return [base64.b64encode(np.asarray(h, dtype='<f4')).decode('ascii') for h in channels]

        if live:
            driver, scales = physical._parameters(c)
            transport = dict(compute=dict(render_workers=1, recovery_workers=recovery_workers(),
                                          field_gpu_available=field.gpu_available()),
                             ir=packed([h / scale for h in preview]),
                             low=packed([lo]) if c['crossover_hz'] else [],
                             post=packed(post), high=packed(tweeter),
                             solver=dict(driver=asdict(driver), scales=scales))
        else:
            transport = dict(ir=[(h / scale).tolist() for h in preview])
        return dict(hz=f.tolist(), db=db.tolist(), ohm=abs(z).tolist(), spread=spread.tolist(),
                    **transport,
                    f3_hz=_bass_f3(f, db), target_csv=csv, preview_scale=float(scale))

    def _radiators(self, c):
        """Build the per-channel renderer once, keeping all room paths downstream."""
        if c['coupling'] != 'fixed':
            if self.nam_path is not None or c['tier'] != 'physical':
                raise ValueError('Load feedback requires the Physical tier without a NAM device')
            if c['coupling'] == 'fitted':
                if self.fit is None:
                    raise ValueError('Start the lab with --fit to use a coupled profile')
                from coupled_fit import predict

                def fitted(drive):
                    low, high = predict(self.fit, drive, c)
                    return low, high, {}
                return fitted
            import coupled

            def solve(drive):
                result = coupled.render(drive, c, radiators_only=True)
                return result['woofer'], result['tweeter'], result['stats']
            return solve

        lo, hi = paths(c)
        hz = np.geomspace(2, 20000, 481)
        z = network(hz, c)[0]

        def fixed(drive):
            if self.nam_path:
                if c['amp'] != 'ideal':
                    raise ValueError('Select ideal to use a NAM amplifier instead of Circuit Lab')
                from devices import nam
                drive = nam(drive, self.nam_path)
            if c['amp'] == 'ideal':
                volts = drive * 5
            else:
                primary = c['primary_h'] if c['amp'] in ('set', 'set_tube') else None
                volts, _ = circuit.render(drive, c['amp'], hz, z, primary_h=primary)
            pa, telemetry = physical.render(convolve(volts, lo), c, c['tier'])
            return pa, convolve(volts, hi) * .40, telemetry
        return fixed

    def render(self, x, values):
        c = design(values)
        if (np.iscomplexobj(x) or x.ndim != 2 or x.shape[1] != 2 or not 0 < len(x) <= 12*RATE
                or not np.all(np.abs(x) <= 1.000001)):
            raise ValueError('Expected finite stereo samples within full scale, up to 12 s')
        shared = c['supply'] == 'shared'
        if (shared or c['tweeter'] == 'physical') and c['coupling'] != 'coupled':
            raise ValueError('Shared supply and physical tweeter require the coupled solver')
        if shared and c['amp'] == 'ideal':
            raise ValueError('Select a circuit for a shared supply')
        if self.brir is not None and c['field'] == 'hybrid':
            raise ValueError('A measured BRIR replaces the simulated room')
        radiators = self._radiators(c)
        drive = x.astype(float) * 10**(c['drive_db']/20)
        if shared:
            import coupled
            pair = coupled.render_stereo(drive, c, radiators_only=True)
            paths = ((pair['woofer'][:, i], pair['tweeter'][:, i], pair['stats'][i])
                     for i in range(2))
        else:
            paths = (radiators(ch) for ch in drive.T)
        outputs, stats = [], []
        for i, (pa, high, telemetry) in enumerate(paths):
            stats.append(telemetry)
            if self.brir is not None:
                out = pa + high
            else:
                out = convolve(pa, render_room(c, location(c), 2*i-1, False))
                if c['crossover_hz']:
                    out += convolve(high, render_room(c, location(c), 2*i-1, True))
                if self.correction:
                    out = convolve(out, self.correction[i])
            outputs.append(out)
        y = np.column_stack(outputs)
        if self.brir is not None:
            y = space.binaural(y, self.brir, self.headphones)
        if not np.isfinite(y).all():
            raise ValueError('Nonfinite playback result')
        attenuation = max(1., np.max(abs(y))/.80)
        meta = {k: max(s[k] for s in stats) for k in stats[0]}
        meta['attenuation_db'] = float(20*np.log10(attenuation))
        return y/attenuation, meta
