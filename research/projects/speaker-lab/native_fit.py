"""Prepare a checked Speaker Lab fit for the native 48 kHz stereo stage."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import signal

import coupled_fit as fit
import lab
import physical


MAX_ROOM_TAPS = 12 * fit.RATE
MAX_LIVE_ROOM_TAPS = 131_072
MAX_PROFILE_BYTES = 64 << 20


def _pair(z):
    return [z.real, z.imag]


def _room_path(c, side, tweeter, correction):
    if tweeter and not c["crossover_hz"]:
        return [0.]
    h = lab.render_room(c, lab.location(c), side, tweeter)
    taps = len(h) + (len(correction) - 1 if correction is not None else 0)
    if not len(h) or taps > MAX_ROOM_TAPS:
        raise ValueError(f"Native room paths must have 1 to {MAX_ROOM_TAPS} taps each")
    if correction is not None:
        # Keep the full tail. lab.convolve crops to the source length for playback.
        h = signal.oaconvolve(h, correction, mode="full")
    return h.tolist()


def _room_fields(c, correction):
    model = {}
    if correction is not None:
        correction = tuple(np.asarray(h) for h in correction)
        if len(correction) != 2 or any(
                h.ndim != 1 or not h.size or h.dtype.kind not in "fiu" or not np.isfinite(h).all()
                for h in correction):
            raise ValueError("Expected finite left and right destination filters")
    filters = correction if correction is not None else (None, None)
    model["room"] = {
        ch: [_room_path(c, side, ch == "tweeter", h)
             for side, h in zip((-1, 1), filters, strict=True)] for ch in fit.OUTPUTS}
    if correction is not None:
        model["destination"] = "neutral-roomcal"
    return model


def physical_model(config, *, factor=4, correction=None):
    """Freeze the coupled job and its stereo propagation without fitting."""
    import coupled

    c = lab.design(config)
    if (c['tier'], c['coupling']) != ('physical', 'coupled'):
        raise ValueError('Choose Physical and Coupled solver for offline export.')
    if c['supply'] == 'shared' and c['amp'] == 'ideal':
        raise ValueError('Select a circuit for a shared supply.')
    if c['tweeter'] == 'physical' and not c['crossover_hz']:
        raise ValueError('Enable the crossover for a physical tweeter.')
    return dict(version='speaker-physical-1', rate=lab.RATE, peak=1.0,
                **coupled.parameters(c, factor), **_room_fields(c, correction))


def coefficients(profile, *, room=False, config=None, correction=None):
    """Freeze complex modes and any propagation on the control thread."""
    if correction is not None and not room:
        raise ValueError("Native destination correction requires room paths")
    fit._check(profile)
    c = fit._compatible(profile, profile["config"] if config is None else config)
    model = {k: profile[k] for k in ("version", "rate", "peak", "fir", "weights")}
    d, _ = physical._parameters(c)
    poles, inputs, outputs, feed = physical._modes(d)
    model.update(modes=[], feed=feed[-1].tolist())
    for j, pole in enumerate(poles):
        if pole.imag < 0:
            continue
        gain = 1/(2*fit.RATE-pole)
        model["modes"].append(dict(
            gain=_pair(gain), feedback=_pair((2*fit.RATE+pole)*gain),
            inputs=list(map(_pair, inputs[j])),
            outputs=list(map(_pair, outputs[:, j] * (2 if pole.imag else 1)))))
    if c["crossover_hz"]:
        model["low"] = lab.paths(c)[0].tolist()
    if room:
        model.update(_room_fields(c, correction))
    return model


def encode(model, *, live=False):
    if live and any(len(h) > MAX_LIVE_ROOM_TAPS
                    for pair in model.get("room", {}).values() for h in pair):
        raise ValueError(f"Desktop playback allows {MAX_LIVE_ROOM_TAPS:,} taps per path. "
                         "Shorten the room decay or use separate Roomcal correction.")
    payload = json.dumps(model, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > MAX_PROFILE_BYTES:
        raise ValueError("Native profile exceeds 64 MiB")
    return payload


def export(model, path):
    payload = encode(model)
    with Path(path).open("xb") as stream:
        stream.write(payload)


def check(profile, model, executable):
    """Exercise stdin/stdout with a non-block-aligned, asymmetric cold source."""
    t = np.arange(48211)/fit.RATE
    x = profile["peak"] * np.column_stack((
        .7*np.sin(2*np.pi*63*t)+.17*np.sin(2*np.pi*2811*t),
        np.random.default_rng(11).uniform(-.6, .6, len(t))))
    expected = []
    for i, lane in enumerate(x.T):
        outputs = fit.predict(profile, lane, profile["config"])
        if "room" in model:
            outputs = [lab.convolve(y, model["room"][k][i])
                       for y, k in zip(outputs, fit.OUTPUTS, strict=True)]
        expected.append(sum(outputs))
    target = np.column_stack(expected)
    data = x.astype("<f8").tobytes()
    errors = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"coefficients.json"
        export(model, path)
        for blocks in ("128", "1,64,193,512,17"):
            raw = subprocess.check_output([executable, path, "-", "-", blocks, "--drain"], input=data)
            y = np.frombuffer(raw, dtype="<f8").reshape(-1, 2)
            if y.shape != (len(target)+fit.PRE, 2) or np.any(y[:fit.PRE]):
                raise RuntimeError("Incorrect native stream latency or length")
            error = np.linalg.norm(y[fit.PRE:]-target)/np.linalg.norm(target)
            if not error < 1e-10:
                raise RuntimeError(f"Native error {error} on blocks {blocks}")
            errors[blocks] = float(error)
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("output", type=Path, help="new native coefficient file")
    p.add_argument("--room", action="store_true", help="bake in the saved room and placement")
    p.add_argument("--session", type=Path, help="bake neutral Roomcal correction into --room")
    p.add_argument("--check", type=Path, help="verify using the compiled coupled_fit client")
    args = p.parse_args()
    if args.session and not args.room:
        p.error("--session requires --room")
    profile = fit.load(args.profile)
    correction = lab.destination(args.session) if args.session else None
    model = coefficients(profile, room=args.room, correction=correction)
    if args.check:
        print(json.dumps(check(profile, model, args.check)))
    export(model, args.output)


if __name__ == "__main__":
    main()
