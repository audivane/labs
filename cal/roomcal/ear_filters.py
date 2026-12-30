"""Offline processing of QC-passed, matched binaural captures."""
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.io import wavfile

from .ears import MAX_LEVEL
from .dsp import rel_delay, smooth_oct

FS = 48000


@dataclass
class Capture:
    ir: np.ndarray
    positions: np.ndarray
    kind: str
    placement: str
    settings: dict


def _source(path):
    return (path / "capture.npz" if path.is_dir() else path).resolve()


def _output(path, suffix):
    if path.suffix != suffix:
        raise ValueError(f"{path}: expected {suffix} output")
    if path.exists() or path.is_symlink():
        raise ValueError(f"{path}: refusing to overwrite an existing output")


def _load(path):
    path = _source(path)
    with path.open("rb") as stream:
        data = np.load(stream, allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError(f"{path}: expected capture.npz")
        with data:
            def scalar(key, types="U"):
                x = data[key]
                if x.shape or x.dtype.kind not in types:
                    raise ValueError(f"{path}: invalid {key}")
                value = x.item()
                if not (value.strip() if isinstance(value, str) else np.isfinite(value)):
                    raise ValueError(f"{path}: invalid {key}")
                return value

            if not scalar("passed", "b") or scalar("fs", "iu") != FS:
                raise ValueError(f"{path}: need a QC-passed 48 kHz capture")
            kind, placement = scalar("kind"), scalar("placement")
            settings = {k: scalar(k) for k in ("setup_id", "gain_note", "calibration_id", "timing")}
            settings.update(pre=scalar("pre", "iu"), level_db=scalar("level_db", "iuf"),
                            synthetic=scalar("synthetic", "b"), det_ch=scalar("det_ch", "iu"))
            mics = data["mic_channels"]
            if (mics.shape != (2,) or mics.dtype.kind not in "iu" or mics[0] == mics[1]
                    or min(*mics, settings["det_ch"]) < 0 or max(*mics, settings["det_ch"]) >= 64
                    or (settings["det_ch"] in mics) != (settings["timing"] == "acoustic")):
                raise ValueError(f"{path}: invalid microphone or timing channels")
            settings["mic_channels"] = tuple(mics.tolist())
            gate, ir, pos = data["gate_ms"], data["ir"], data["positions"]
    if (kind not in ("brir", "headphone", "direction", "reference")
            or placement not in ("open_entrance", "blocked_canal")
            or settings["timing"] not in ("external", "acoustic")):
        raise ValueError(f"{path}: invalid capture metadata")
    directional = kind in ("direction", "reference")
    if not -120 <= settings["level_db"] <= MAX_LEVEL:
        raise ValueError(f"{path}: invalid stimulus level")
    if (ir.ndim != 3 or ir.shape[0] != (1 if directional else 2) or ir.shape[1] != 2 or ir.dtype.kind != "f"
            or not 0 <= settings["pre"] < ir.shape[2] or not np.isfinite(ir).all()
            or not np.any(ir[[0, 1], [0, 1]] if kind == "headphone" else ir, axis=-1).all()):
        raise ValueError(f"{path}: invalid or silent IR")
    if (pos.shape != (len(ir), 3) or pos.dtype.kind not in "iuf" or not np.isfinite(pos).all()
            or np.any(np.abs(pos[:, 0]) > 180) or np.any(np.abs(pos[:, 1]) > 90) or np.any(pos[:, 2] <= 0)):
        raise ValueError(f"{path}: invalid positions")
    if gate.shape != ((2,) if directional else (0,)) or gate.dtype.kind not in "iuf" or not np.isfinite(gate).all():
        raise ValueError(f"{path}: invalid gate")
    if directional and (settings["timing"] != "external" or not -30 <= gate[0] < gate[1] <= 500
                        or float(gate[1]) - float(gate[0]) < 1):
        raise ValueError(f"{path}: invalid directional timing or gate")
    settings["gate_ms"] = tuple(gate.tolist())
    return Capture(ir.astype(float), pos, kind, placement, settings)


def _match(a, b, *, positions=True, placement=True):
    for key in a.settings:
        if a.settings[key] != b.settings[key]:
            raise ValueError(f"mismatched {key}")
    if placement and a.placement != b.placement:
        raise ValueError("mismatched placement")
    if a.ir.shape != b.ir.shape or (positions and not np.array_equal(a.positions, b.positions)):
        raise ValueError("mismatched capture shape or positions")


def _divide(signal, reference):
    # Weight the complex ratio by p² / (p² + floor²). The inverse tends
    # to zero in deep nulls and is unchanged at the reference peak.
    p = np.abs(reference) ** 2
    floor = 1e-3 * p.max(axis=-1, keepdims=True)
    return signal * reference.conj() * p / (p**2 + floor**2)


def _transfer(a):
    _output(a.out, ".npz")
    op, blocked = _load(a.open), _load(a.blocked)
    _match(op, blocked, placement=False)
    if (op.kind != blocked.kind or op.kind == "reference"
            or op.placement != "open_entrance" or blocked.placement != "blocked_canal"):
        raise ValueError("expected matching open_entrance and blocked_canal measurements in that order")
    # Cross-ear leakage can be zero for isolated headphones.
    a_ir, b_ir = op.ir, blocked.ir
    if op.kind == "headphone":
        a_ir, b_ir = (h[[0, 1], [0, 1]] for h in (a_ir, b_ir))
    ratio = _divide(np.fft.rfft(a_ir), np.fft.rfft(b_ir))
    if not np.isfinite(ratio).all():
        raise ValueError("invalid transfer")
    np.savez(a.out, open_over_blocked=ratio, frequency_hz=np.fft.rfftfreq(op.ir.shape[-1], 1 / FS),
             positions=op.positions, kind=op.kind, fs=FS, **op.settings)


def _headphone(a):
    _output(a.out, ".wav")
    files = [_source(p) for p in a.captures]
    if len(files) < 5 or len({(s.st_dev, s.st_ino) for s in map(Path.stat, files)}) != len(files):
        raise ValueError("need at least five distinct headphone reseatings")
    if not 0 <= a.max_boost_db <= 6:
        raise ValueError("max boost must be between 0 and 6 dB")
    n = 16384
    f = np.fft.rfftfreq(n, 1 / FS)
    responses = []
    for path in files:
        cap = _load(path)
        if cap.kind != "headphone":
            raise ValueError("expected headphone captures")
        if responses:
            _match(first, cap)
        else:
            first = cap
        ears = cap.ir[[0, -1], [0, 1]]
        size = max(n, ears.shape[-1])
        power = abs(np.fft.rfft(ears, size)) ** 2
        smoothed = np.array([smooth_oct(np.fft.rfftfreq(size, 1 / FS), p, 6, f) for p in power])
        db = 10 * np.log10(np.maximum(smoothed, smoothed.max(axis=1, keepdims=True) * 1e-10))
        # Preserve the measured channel imbalance. Keep the quieter ear's
        # mid-band correction within the available boost.
        levels = np.median(db[:, (f >= 500) & (f <= 2000)], axis=1)
        target = min(levels.mean(), levels.min() + a.max_boost_db)
        responses.append(db - target)
    # Real cepstrum: fold the negative quefrencies onto the causal side.
    weight = np.interp(f, [30, 80, 8000, 12000], [0, 1, 1, 0])
    gain = np.clip(-np.median(responses, axis=0), -12, a.max_boost_db) * weight
    cep = np.fft.irfft(gain * np.log(10) / 20)
    cep[:, 1:n // 2] *= 2
    cep[:, n // 2 + 1:] = 0
    fir = np.fft.irfft(np.exp(np.fft.rfft(cep)))[:, :4096]
    fir[:, -512:] *= np.hanning(1024)[512:]
    # Enforce the ceiling again on the actual windowed FIR.
    peak = abs(np.fft.rfft(fir, n * 8)).max()
    fir /= max(1, peak / 10 ** (a.max_boost_db / 20))
    _wav(a.out, fir)


def _wav(path, channels):
    samples = channels.T.astype(np.float32)
    if not np.isfinite(samples).all() or not np.any(samples, axis=0).all():
        raise ValueError("invalid filter samples")
    wavfile.write(path, FS, samples)


def _gated(cap):
    gate = cap.settings["gate_ms"]
    if gate[1] - gate[0] > 30:
        raise ValueError("HRTF gate must be at most 30 ms wide")
    start, end = [cap.settings["pre"] + round(t * FS / 1000) for t in gate]
    if not 0 <= start < end <= cap.ir.shape[-1]:
        raise ValueError("gate outside capture")
    # The capture stage already windowed the IR. Discard only the zero padding.
    if np.any(cap.ir[..., :start]) or np.any(cap.ir[..., end:]):
        raise ValueError("IR contains samples outside the declared gate")
    return cap.ir[..., start:end]


def _center_reference(probes):
    left, right = probes[0]
    if left @ right <= 0:
        raise ValueError("empty-head reference channels are uncorrelated or cancel")
    levels = np.linalg.norm(probes[0], axis=-1)
    # Account for roundoff at the strict rejection boundaries.
    if levels.max() >= levels.min() * 10 ** ((1 - 1e-9) / 20):
        raise ValueError("empty-head reference channels must differ by less than 1 dB RMS")
    if abs(rel_delay(left, right)) >= 0.5 - 1e-9:
        raise ValueError("empty-head reference channels must differ by less than 0.5 sample")
    return probes.mean(axis=1, keepdims=True)


def _hrtf(a):
    if not a.free_field:
        raise ValueError("confirm free-field geometry and a gate before the first reflection with --free-field")
    for path, suffix in ((a.out, ".npz"), (a.sofa, ".sofa"), (a.wav, ".wav")):
        if path:
            _output(path, suffix)
    rows, positions = [], []
    directions = set()
    for direction, reference in a.pair:
        head, empty = _load(direction), _load(reference)
        if head.kind != "direction" or empty.kind != "reference":
            raise ValueError("expected direction and empty-head reference")
        _match(head, empty)
        if rows:
            _match(first, head, positions=False)
        else:
            first = head
        az, el, _ = head.positions[0].tolist()
        # Azimuth is undefined at the poles. Keep signed source coordinates
        # in every export, but treat +180 and -180 as the same direction.
        key = (0 if abs(el) == 90 else az % 360, el)
        if key in directions:
            raise ValueError("duplicate source direction")
        directions.add(key)
        ears, center = _gated(head), _center_reference(_gated(empty))
        # Same complex inverse for both ears. Put zero lag midway through
        # the padded impulse so earlier arrivals retain their negative lags.
        n = 2 * ears.shape[-1]
        h = _divide(np.fft.rfft(ears, n), np.fft.rfft(center, n))
        row = np.roll(np.fft.irfft(h), n // 2, axis=-1)
        # Suppress circular deconvolution tails at both ends. The same
        # flat-topped window keeps the origin and interaural timing intact.
        fade = min(24, n // 8)
        ramp = np.hanning(2 * fade)[:fade]
        row[..., :fade] *= ramp
        row[..., -fade:] *= ramp[::-1]
        rows.append(row)
        positions.append(head.positions)
    ir, pos = np.concatenate(rows), np.concatenate(positions)
    if not np.isfinite(ir).all() or not np.any(ir, axis=-1).all():
        raise ValueError("invalid HRIR")
    if a.wav:
        if a.select is None or len(set(a.select)) != 2 or not all(0 <= i < len(ir) for i in a.select):
            raise ValueError("--wav requires --select with two different valid zero-based direction indices")
    elif a.select:
        raise ValueError("--select requires --wav")
    if a.sofa:
        try:
            import sofar
        except ImportError:
            raise ValueError("SOFA export requires sofar") from None
        sofa = sofar.Sofa("SimpleFreeFieldHRIR")
        sofa.Data_IR = ir
        sofa.SourcePosition = pos.astype(float)
        sofa.ReceiverPosition = np.array([[0, .09, 0], [0, -.09, 0]])[:, :, None]
        sofa.Data_SamplingRate = FS
        sofa.Data_Delay = np.zeros((1, 2))
        sofa.GLOBAL_Comment = (f"{first.placement}, synthetic={first.settings['synthetic']}, "
                               f"zero lag at sample {n // 2}, nominal receiver positions")
        sofar.write_sofa(str(a.sofa), sofa)
    if a.wav:
        _wav(a.wav, ir[a.select].reshape(4, n))
    np.savez(a.out, hrir=ir, positions=pos, fs=FS, zero_lag=n // 2,
             placement=first.placement, **first.settings)


def _run(a):
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            a.process(a)
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, ArithmeticError) as exc:
        raise SystemExit(f"ear-filters: {exc}") from None


def add_parser(sub):
    parser = sub.add_parser("ear-filters", help="derive filters from matched in-ear captures")
    commands = parser.add_subparsers(required=True)
    t = commands.add_parser("transfer", help="complex open / blocked transfer per path")
    t.add_argument("open", type=Path)
    t.add_argument("blocked", type=Path)
    hp = commands.add_parser("headphone", help="minimum-phase stereo headphone correction")
    hp.add_argument("captures", type=Path, nargs="+")
    hp.add_argument("--max-boost-db", type=float, default=3)
    h = commands.add_parser("hrtf", help="derive free-field HRIRs")
    h.add_argument("--pair", type=Path, nargs=2, action="append", required=True,
                   metavar=("DIRECTION", "REFERENCE"))
    h.add_argument("--free-field", action="store_true", help="assert reflection-free gates and paired center references")
    h.add_argument("--sofa", type=Path)
    h.add_argument("--wav", type=Path)
    h.add_argument("--select", type=int, nargs=2, metavar=("LEFT_INDEX", "RIGHT_INDEX"))
    for command, process in ((t, _transfer), (hp, _headphone), (h, _hrtf)):
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(fn=_run, process=process)
