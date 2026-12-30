"""Offline per-design surrogate for coupled.render, upstream of propagation."""
import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy import signal

import distill
import lab
import physical

RATE = physical.RATE
VERSION = "coupled-fit-1"
HARDWARE = (*physical.DEFAULTS, "amp", "primary_h", "crossover_hz")
OUTPUTS = ("woofer", "tweeter")
TAPS = 16384
PRE = 128  # keep the precursor of the teacher's delay-compensated resampling
AMP_FEATURES = 7
RIDGES = (None, 1e-6, 1e-4, .01, .1, 1.)
MAX_FILE = 2 << 20


def _config(config):
    # The independent Lab graph can also consume the pre-room signals.
    fields = dict(config)
    fields.pop("coupling", None)
    c = lab.design(fields)
    if c["supply"] != "independent" or c["tweeter"] != "flat":
        raise ValueError("This fit requires an independent supply and a flat tweeter")
    return dict(c, tier="physical", coupling="coupled")


def _peak(value):
    if type(value) not in (int, float) or not 0 < value <= 1:
        raise ValueError("Expected peak drive in (0, 1]")
    return float(value)


def _teacher(x, config):
    import coupled
    sample = coupled.render(x, config)
    for key in (*OUTPUTS, "volts", "current"):
        y = np.asarray(sample[key])
        if y.shape != x.shape or np.iscomplexobj(y) or not np.isfinite(y).all():
            raise ValueError(f"Invalid teacher trace: {key}")
    return sample


def _quiet(c, peak):
    # A symmetric finite difference removes startup offsets and even distortion.
    # Both independent renders begin cold. Keep all paths on the same clock.
    impulse = np.zeros(round(.4*RATE))
    start = 2400
    amplitude = min(.002, .05*peak)
    impulse[start] = amplitude
    pos, neg = _teacher(impulse, c), _teacher(-impulse, c)
    window = slice(start-PRE, start+TAPS)
    fir = {k: (pos[k][window]-neg[k][window])/(2*amplitude) for k in (*OUTPUTS, "volts")}
    for key, taps in fir.items():
        if key == "tweeter" and not c["crossover_hz"]:
            taps.fill(0)
        elif not np.any(taps) or not np.isfinite(taps).all():
            raise ValueError(f"Missing quiet {key} response")
    stats = pos.get("stats", {})
    return fir, {k: stats[k] for k in ("solver_rate", "drive_peak_v") if k in stats}


def _revision(directory):
    """Record checkout identity without embedding local paths or requiring Git."""
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(directory), *args], stderr=subprocess.DEVNULL,
            text=True, timeout=3).strip()

    try:
        return dict(head=git("rev-parse", "HEAD"),
                    dirty=bool(git("status", "--porcelain", "--", ".")))
    except (OSError, subprocess.SubprocessError):
        return None


def _filter(x, taps):
    return signal.oaconvolve(x, taps)[PRE:PRE+len(x)]


def _amp_features(x):
    def past(y, seconds):
        a = math.exp(-1/(RATE*seconds))
        return signal.lfilter([0., 1-a], [1., -a], y)

    bass = past(x, 1/(2*np.pi*100))
    return (x*x, x*x*x, x*bass, x*bass*bass, bass*bass,
            x*past(x*x, .005), x*past(x*x, .08))


def _drive_voltage(x, fir, c):
    terminal = _filter(x, fir["volts"])
    if not c["crossover_hz"]:
        return terminal
    return lab.convolve(terminal, lab.paths(c)[0])


def _matrix(x, fir, c):
    terms = _amp_features(x)
    _, driver = distill.design(_drive_voltage(x, fir, c), c)
    for ch in OUTPUTS:
        if ch == "tweeter" and not c["crossover_hz"]:
            continue
        columns = [_filter(v, fir[ch]) for v in terms]
        if ch == "woofer":
            columns.append(driver)
        yield ch, _filter(x, fir[ch]), np.column_stack(columns)


def _ridge(gram, rhs, penalty):
    w = np.zeros_like(rhs)
    if penalty is not None:
        active = np.diag(gram) > 1e-30
        if np.any(active):
            w[active] = distill.solve(gram[np.ix_(active, active)], rhs[active], penalty)
    return w


def _clip(seconds, peak, kind, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds*RATE))/RATE
    if kind == "sweep":
        raw = signal.chirp(t, 24, t[-1], 19000, method="logarithmic")
    elif kind == "noise":
        raw = rng.standard_normal(len(t))
        raw += 4 * signal.sosfilt(signal.butter(2, 800, fs=RATE, output="sos"), raw)
    elif kind == "sparse":
        freqs = (29, 73, 181, 521, 1109, 2777, 7331, 15401)
        raw = sum(np.sin(2*np.pi*f*t + rng.uniform(0, 2*np.pi)) for f in freqs)
        raw *= .65 + .35*np.sin(2*np.pi*3*t)
    elif kind == "burst":
        gate = np.clip(np.minimum(t-.10, .50-t)/.005, 0, 1)
        raw = gate*np.sin(2*np.pi*61*t) + .08*np.sin(2*np.pi*3730*t)
    else:
        raise ValueError(kind)
    return distill.drive(raw, peak)


def _probes(peak, validation=False):
    specs = (("noise", .025), ("noise", .7), ("sparse", .85)) if validation else (
        ("sweep", .4), ("sweep", 1.), ("noise", .9), ("sparse", 1.), ("burst", .8))
    for i, (kind, ratio) in enumerate(specs):
        yield _clip(.6 if validation else .8, peak*ratio, kind, 917+i+100*validation)


def fit(config, *, peak=.5):
    """Fit once per hardware configuration. Input is already scaled by drive_db."""
    c, peak = _config(config), _peak(peak)
    fir, calibration = _quiet(c, peak)
    gram, rhs = {}, {}
    for x in _probes(peak):
        truth = _teacher(x, c)
        for ch, linear, features in _matrix(x, fir, c):
            y = truth[ch]
            energy = y @ y
            if energy <= 0:
                raise ValueError(f"Silent teacher output: {ch}")
            gram[ch] = gram.get(ch, 0.) + features.T @ features / energy
            rhs[ch] = rhs.get(ch, 0.) + features.T @ (y-linear) / energy
    choices = {ch: np.column_stack([_ridge(g, rhs[ch], r) for r in RIDGES])
               for ch, g in gram.items()}
    scores = {ch: [] for ch in choices}
    for x in _probes(peak, validation=True):
        truth = _teacher(x, c)
        for ch, linear, features in _matrix(x, fir, c):
            y = truth[ch]
            scores[ch].append([distill.relative(y-linear-delta, y)
                               for delta in (features @ choices[ch]).T])
    weights, validation = {}, {}
    for ch, rows in scores.items():
        mean = np.mean(rows, axis=0)
        best = int(mean.argmin())
        weights[ch] = choices[ch][:, best].tolist()
        validation[ch] = dict(ridge=RIDGES[best], quiet_db=float(mean[0]),
                              fitted_db=float(mean[best]))
    source = dict(lab=_revision(lab.HERE), dsp=_revision(lab.ROOT / "dsp"),
                  custom_binary="SPEAKER_AMP" in os.environ)
    return dict(version=VERSION, rate=RATE, config=c, peak=peak, validation=validation,
                source=source, calibration=calibration,
                fir={ch: h.tolist() for ch, h in fir.items()}, weights=weights)


def _compatible(profile, config):
    if profile["version"] != VERSION or profile["rate"] != RATE:
        raise ValueError("Unsupported fit version or sample rate")
    c = _config(config)
    changed = [k for k in HARDWARE if c[k] != profile["config"][k]]
    if changed:
        raise ValueError("Fit hardware changed: " + ", ".join(changed))
    return c


def predict(profile, drive, config):
    """Return (woofer, tweeter) Pa. No teacher call, room, normalization or gain."""
    c = _compatible(profile, config)
    if np.iscomplexobj(drive):
        raise ValueError("Expected real mono drive")
    x = np.asarray(drive, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite mono drive")
    if np.max(abs(x)) > _peak(profile["peak"]):
        raise ValueError("Drive exceeds fitted peak. Reduce drive or refit.")
    fir, weights = profile["fir"], profile["weights"]
    terms = _amp_features(x)
    out = {}
    for ch in OUTPUTS:
        if ch == "tweeter" and not c["crossover_hz"]:
            out[ch] = np.zeros_like(x)
            continue
        w = weights[ch]
        # Convolve the weighted sum once per radiator, rather than every basis.
        y = _filter(x + sum(a*f for a, f in zip(w[:AMP_FEATURES], terms, strict=True)), fir[ch])
        if ch == "woofer" and any(w[AMP_FEATURES:]):
            _, banks, apply = distill.features(_drive_voltage(x, fir, c), c)
            it = iter(w[AMP_FEATURES:])
            y += apply(*(sum(next(it)*f for f in bank) for bank in banks))[-1]
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite surrogate output")
        out[ch] = y
    return out["woofer"], out["tweeter"]


def _check(profile):
    try:
        c = _compatible(profile, profile["config"])
        # Early v1 designs predate the three optional simulation selectors.
        supplied = profile["config"]
        if c != (dict(supply="independent", tweeter="flat", field="geometric") | supplied):
            raise ValueError("Incomplete fit configuration")
        _peak(profile["peak"])
        expected = {"woofer": AMP_FEATURES + (13 if c["vented"] else 12)}
        if c["crossover_hz"]:
            expected["tweeter"] = AMP_FEATURES
        for key, sizes in (("fir", dict.fromkeys((*OUTPUTS, "volts"), TAPS+PRE)),
                           ("weights", expected)):
            if set(profile[key]) != set(sizes):
                raise ValueError(f"Wrong {key} channels")
            for ch, n in sizes.items():
                x = np.asarray(profile[key][ch])
                if x.shape != (n,) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
                    raise ValueError(f"Invalid {key} for {ch}")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed fit profile") from exc


def profile_id(profile):
    data = json.dumps(profile, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def encode(profile):
    """Encode the same data-only profile for disk and the local browser."""
    _check(profile)
    data = json.dumps({"profile": profile, "sha256": profile_id(profile)}, allow_nan=False).encode()
    if len(data) > MAX_FILE:
        raise ValueError("Fit profile too large")
    return data


def save(profile, path):
    """Write a data-only JSON profile with a checksum and atomic replacement."""
    path = Path(path)
    data = encode(profile)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def load(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_FILE+1)
    if len(raw) > MAX_FILE:
        raise ValueError("Fit profile too large")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or set(obj) != {"profile", "sha256"} or obj["sha256"] != profile_id(obj["profile"]):
        raise ValueError("Fit checksum mismatch")
    _check(obj["profile"])
    return obj["profile"]


def _held(peak):
    t = np.arange(2*RATE)/RATE
    x = np.sin(2*np.pi*43*t) + .18*np.sin(2*np.pi*3911*t+.7)
    yield "dual", (43, 3911), distill.drive(x, .75*peak)
    t = t[:round(1.5*RATE)]
    gate = np.clip(np.minimum(t-.35, .80-t)/.005, 0, 1)
    x = gate*np.sin(2*np.pi*67*t) + .04*np.sin(2*np.pi*1270*t+.3)
    yield "burst", (67, 1270, .45), distill.drive(x, .95*peak)
    yield "noise", (), _clip(.6, .6*peak, "noise", 7311)


def evaluate(profile, config):
    c = _compatible(profile, config)
    report = dict(config=c, peak=profile["peak"], profile_id=profile_id(profile),
                  validation=profile["validation"], cases=[])
    for kind, probe, x in _held(profile["peak"]):
        start = time.perf_counter()
        truth = _teacher(x, c)
        middle = time.perf_counter()
        fitted = predict(profile, x, c)
        end = time.perf_counter()
        row = dict(kind=kind, peak=float(max(abs(x))), teacher_s=middle-start, fitted_s=end-middle)
        for ch, yhat in zip(OUTPUTS, fitted, strict=True):
            if ch not in profile["weights"]:
                continue
            ref = truth[ch]
            quiet = _filter(x, profile["fir"][ch])
            row[ch] = {key: distill.metrics(ref, y, kind, probe)
                       for key, y in (("quiet", quiet), ("fitted", yhat))}
        report["cases"].append(row)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="JSON design overrides, default SET vented")
    parser.add_argument("--peak", type=float)
    parser.add_argument("--reuse", action="store_true", help="evaluate an existing profile")
    args = parser.parse_args()
    if args.profile.resolve() == args.report.resolve():
        parser.error("use separate profile and report paths")
    config = {"amp": "set", "vented": True}
    if args.config:
        config.update(json.loads(args.config.read_text()))
    fit_s = None
    if args.reuse:
        if args.peak is not None:
            parser.error("--peak only applies when fitting")
        profile = load(args.profile)
        config = profile["config"] if not args.config else config
    else:
        start = time.perf_counter()
        profile = fit(config, peak=.5 if args.peak is None else args.peak)
        fit_s = time.perf_counter()-start
        save(profile, args.profile)
        profile = load(args.profile)
    report = evaluate(profile, config)
    report["fit_validate_s"] = fit_s
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
