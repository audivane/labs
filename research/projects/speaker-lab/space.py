#!/usr/bin/env python3
"""48 kHz shoebox room propagation for the speaker lab.

Coordinate convention: ``x`` right, ``y`` up, ``z`` towards the listener.
The room is the shoebox ``[0, Lx] x [0, Ly] x [0, Lz]`` in metres, with
``dimensions = (Lx, Ly, Lz)``. Positions
are xyz tuples inside that box. ``axis`` is the loudspeaker forward axis
(unit vector expected; it is normalised internally).

Model, in order:

1. Direct sound from a baffled piston of radius ``radius_m`` at the source,
   with fractional-sample delay and ``1/r`` spreading relative to 1 m.
2. Finite specular image sources (Allen and Berkley style) up to total
   reflection order :data:`MAX_REFLECTION_ORDER`. Each image is mirrored
   back into the shoebox to recover the emitted direction, so piston
   directivity applies per path. Wall absorption ``alpha`` gives a
   per-bounce pressure reflection factor ``sqrt(1 - alpha)``.
3. Piston directivity ``D(theta, f) = 2 J1(k a sin(theta)) / (k a sin(theta))``
   applied in the frequency domain, grouped by ``sin(theta)`` bins so each
   group gets one filter. ``D = 1`` on axis and at DC for every angle.
4. If ``decay_s`` (the RT60) is positive, a modal tail below the Schroeder
   frequency (capped at 300 Hz) plus a deterministic decaying diffuse tail
   fill the period after the last specular arrival out to ``decay_s``
   seconds. Both tails scale with ``sqrt(1 - alpha)`` and vanish in a fully
   absorbing room.
5. ``wet`` blends only the room part (reflections and tails): the direct
   sound is always present at full strength, so ``wet = 0`` is the free
   field with delay and ``wet = 1`` is direct plus room.

Everything is deterministic: repeated calls with the same arguments return
bit-identical arrays.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import fft as _fft
from scipy import signal as _signal
from scipy import special as _special

SR = 48000
C_AIR = 343.0

MAX_REFLECTION_ORDER = 6
EARLY_WINDOW_S = 0.25          # IR length scale when decay_s == 0 and wet > 0
_FRACTIONAL_HALF = 32          # windowed-sinc half length, samples
_PISTON_BINS = 32              # sin(theta) bins for the directivity filter
_MODAL_MAX_HZ = 300.0
_DIFFUSE_CUTOFF_HZ = 6000.0
_DIFFUSE_GAIN = 0.35           # RMS at room entry, relative to a 1 m direct peak
_MODAL_GAIN = 0.5              # per-mode scale before coupling / mode count
_DIFFUSE_SEED = 987654321
_LN1000 = math.log(1000.0)     # amplitude decay for -60 dB at t = decay_s


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _as_vec3(name, value):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite xyz triple, got {value!r}")
    return arr


def _as_scalar(name, value, lo, hi):
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a scalar in [{lo}, {hi}]") from exc
    if arr.size != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a scalar in [{lo}, {hi}], got {value!r}")
    out = float(arr.reshape(()))
    if not lo <= out <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {out}")
    return out


def _check_inside(name, pos, dims):
    if np.any(pos < 0.0) or np.any(pos > dims):
        raise ValueError(f"{name} {pos} is outside the room [0, {dims}]")


# --------------------------------------------------------------------------
# Fractional delay impulses and piston directivity
# --------------------------------------------------------------------------

def _add_fractional_impulse(train, delay_samples, amplitude):
    """Add a Blackman-windowed sinc impulse at a fractional sample delay."""
    n = train.shape[0]
    centre = int(round(delay_samples))
    lo = centre - _FRACTIONAL_HALF
    hi = centre + _FRACTIONAL_HALF + 1
    idx = np.arange(max(lo, 0), min(hi, n))
    if idx.size == 0:
        return
    delta = idx - delay_samples
    window = np.blackman(2 * _FRACTIONAL_HALF + 1)[idx - lo]
    train[idx] += amplitude * np.sinc(delta) * window


def _piston_response(freqs_hz, radius_m, sin_theta):
    """Baffled-piston far-field factor 2 J1(x)/x, x = k a sin(theta)."""
    freqs = np.asarray(freqs_hz, dtype=float)
    x = (2.0 * np.pi * freqs / C_AIR) * radius_m * float(sin_theta)
    out = np.ones_like(x)
    big = np.abs(x) > 1e-6
    out[big] = 2.0 * _special.j1(x[big]) / x[big]
    # Series limit for tiny x: 2 J1(x)/x = 1 - x^2/8 + x^4/192 - ...
    small = ~big
    out[small] = 1.0 - x[small] ** 2 / 8.0
    return out


def _apply_piston(trains, radius_m):
    """Filter sin(theta)-binned impulse trains by the piston response.

    ``trains`` has shape ``(bins, n_samples)``. Zero padding by one IR
    length keeps the (zero phase) filtering from wrapping the tail of the
    impulse responses back to the start.
    """
    n = trains.shape[1]
    nfft = _fft.next_fast_len(2 * n)
    spectra = _fft.rfft(trains, n=nfft, axis=1)
    freqs = _fft.rfftfreq(nfft, d=1.0 / SR)
    for b in range(trains.shape[0]):
        if not np.any(trains[b]):
            continue
        sin_centre = (b + 0.5) / _PISTON_BINS
        spectra[b] *= _piston_response(freqs, radius_m, sin_centre)
    return _fft.irfft(spectra, n=nfft, axis=1)[:, :n].sum(axis=0)


def _bin_index(sin_theta):
    return min(int(abs(float(sin_theta)) * _PISTON_BINS), _PISTON_BINS - 1)


# --------------------------------------------------------------------------
# Image sources
# --------------------------------------------------------------------------

def _axis_images(source_coord, length):
    """Image coordinates and reflection counts along one axis.

    Images sit at ``2 l L +/- s`` for integer ``l``; the unfolded path to an
    image crosses ``|2 l - q|`` walls of this axis, where ``q`` selects the
    sign. Only counts up to the order cap are kept.
    """
    positions = []
    counts = []
    for ell in range(-(MAX_REFLECTION_ORDER // 2) - 1, MAX_REFLECTION_ORDER // 2 + 2):
        for q in (0, 1):
            count = abs(2 * ell - q)
            if count > MAX_REFLECTION_ORDER:
                continue
            positions.append(2.0 * ell * length + (source_coord if q == 0 else -source_coord))
            counts.append(count)
    return np.asarray(positions), np.asarray(counts)


def _specular_paths(source, listener, dims, beta, max_distance_m):
    """Reflection paths as (amplitude, delay_samples, sin(theta), is_direct).

    The direct path (order zero, image at the source itself) is included
    with flag ``True`` so callers can keep it unscaled by ``wet``.
    """
    per_axis = [_axis_images(source[i], dims[i]) for i in range(3)]
    grids = np.meshgrid(*[p[0] for p in per_axis], indexing="ij")
    positions = np.stack([g.ravel() for g in grids], axis=1)
    count_grids = np.meshgrid(*[p[1] for p in per_axis], indexing="ij")
    orders = sum(c.ravel() for c in count_grids)

    keep = orders <= MAX_REFLECTION_ORDER
    positions = positions[keep]
    orders = orders[keep]

    delta = listener - positions
    dist = np.linalg.norm(delta, axis=1)
    keep = (dist >= 1e-9) & ((orders == 0) | (dist <= max_distance_m))
    positions, orders, delta, dist = positions[keep], orders[keep], delta[keep], dist[keep]
    if positions.size == 0:
        empty = np.zeros((0, 3))
        return empty, np.zeros(0, dtype=int), empty.copy(), np.zeros(0), np.zeros(0, dtype=bool), empty.copy()

    is_direct = orders == 0
    # Mirrored tile parity flips the image axis component per axis.
    tile = np.floor(positions / dims).astype(int)
    flip = np.where(tile % 2 == 0, 1.0, -1.0)
    return positions, orders, delta, dist, is_direct, flip


# --------------------------------------------------------------------------
# Modal and diffuse tails
# --------------------------------------------------------------------------

def _modal_tail(dims, source, listener, n_samples, t_start_s, decay_s, absorption):
    out = np.zeros(n_samples)
    if decay_s <= 0.0 or absorption >= 1.0 or n_samples <= 0:
        return out
    volume = float(np.prod(dims))
    f_schroeder = 2000.0 * math.sqrt(decay_s / volume)
    f_max = min(_MODAL_MAX_HZ, max(80.0, f_schroeder))

    freqs = []
    amps = []
    limits = [int(math.floor(2.0 * f_max * dims[i] / C_AIR)) for i in range(3)]
    for nx in range(limits[0] + 1):
        for ny in range(limits[1] + 1):
            for nz in range(limits[2] + 1):
                if nx == ny == nz == 0:
                    continue
                f = 0.5 * C_AIR * math.sqrt(
                    (nx / dims[0]) ** 2 + (ny / dims[1]) ** 2 + (nz / dims[2]) ** 2
                )
                if f > f_max or f <= 0.0:
                    continue
                coupling = (
                    math.cos(nx * math.pi * source[0] / dims[0])
                    * math.cos(ny * math.pi * source[1] / dims[1])
                    * math.cos(nz * math.pi * source[2] / dims[2])
                    * math.cos(nx * math.pi * listener[0] / dims[0])
                    * math.cos(ny * math.pi * listener[1] / dims[1])
                    * math.cos(nz * math.pi * listener[2] / dims[2])
                )
                if abs(coupling) < 1e-9:
                    continue
                freqs.append(f)
                amps.append(coupling)
    if not freqs:
        return out
    freqs = np.asarray(freqs)
    amps = np.asarray(amps) * (_MODAL_GAIN * math.sqrt(1.0 - absorption) / math.sqrt(len(freqs)))

    start = int(round(t_start_s * SR))
    times = np.arange(start, n_samples) / SR
    envelope = np.exp(-_LN1000 * times / decay_s)
    local = times - t_start_s
    built = np.zeros(times.shape[0])
    for lo in range(0, len(freqs), 64):
        f_chunk = freqs[lo:lo + 64, None]
        a_chunk = amps[lo:lo + 64, None]
        built += (a_chunk * np.sin(2.0 * np.pi * f_chunk * local[None, :])).sum(axis=0)
    out[start:] = built * envelope
    return out


def _diffuse_tail(n_samples, t_start_s, decay_s, absorption):
    out = np.zeros(n_samples)
    if decay_s <= 0.0 or absorption >= 1.0 or n_samples <= 0:
        return out
    start = int(round(t_start_s * SR))
    if start >= n_samples:
        return out
    rng = np.random.default_rng(_DIFFUSE_SEED)
    noise = rng.standard_normal(n_samples - start)
    sos = _signal.butter(2, _DIFFUSE_CUTOFF_HZ, fs=SR, output="sos")
    noise = _signal.sosfilt(sos, noise)
    rms = float(np.sqrt(np.mean(noise ** 2))) if noise.size else 0.0
    if rms <= 0.0:
        return out
    noise /= rms
    times = np.arange(start, n_samples) / SR
    envelope = np.exp(-_LN1000 * times / decay_s)
    gain = _DIFFUSE_GAIN * math.sqrt(1.0 - absorption)
    out[start:] = gain * noise * envelope
    return out


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def room_ir(source, listener, axis, radius_m, dimensions, absorption, decay_s, wet):
    """Mono shoebox room impulse response at 48 kHz, relative to 1 m.

    Parameters
    ----------
    source, listener : xyz triples in metres, inside the room.
    axis : loudspeaker forward axis, xyz unit vector.
    radius_m : piston radius in metres (piston directivity).
    dimensions : ``(Lx, Ly, Lz)`` room size in metres.
    absorption : scalar wall absorption coefficient in [0, 1].
    decay_s : RT60 of the modal/diffuse tail in seconds, [0, 1.5].
        ``0`` disables the tail and uses a fixed early-reflection window.
    wet : room mix in [0, 1]. ``0`` is the free field (direct sound with
        delay only); ``1`` adds all reflections and tails at full level.

    Returns a 1-D float64 array. The direct tap sits at
    ``distance / C_AIR`` seconds with on-axis gain ``1 / distance`` (gain
    1 at 1 m), so distances act purely as the relative-to-1 m law.
    """
    src = _as_vec3("source", source)
    lst = _as_vec3("listener", listener)
    dims = _as_vec3("dimensions", dimensions)
    ax = _as_vec3("axis", axis)
    if np.any(dims <= 0.0):
        raise ValueError(f"dimensions must be positive, got {dimensions!r}")
    _check_inside("source", src, dims)
    _check_inside("listener", lst, dims)
    norm = float(np.linalg.norm(ax))
    if norm <= 0.0:
        raise ValueError("axis must be a non-zero vector")
    ax = ax / norm

    try:
        radius = float(np.asarray(radius_m, dtype=float).reshape(()))
    except (TypeError, ValueError) as exc:
        raise ValueError("radius_m must be a positive scalar") from exc
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"radius_m must be positive, got {radius_m!r}")

    alpha = _as_scalar("absorption", absorption, 0.0, 1.0)
    decay = _as_scalar("decay_s", decay_s, 0.0, 1.5)
    wet_level = _as_scalar("wet", wet, 0.0, 1.0)

    direct_vec = lst - src
    direct_dist = float(np.linalg.norm(direct_vec))
    if direct_dist < 1e-9:
        raise ValueError("source and listener coincide; 1/r level is undefined")
    direct_delay_s = direct_dist / C_AIR

    if wet_level == 0.0:
        n_samples = int(math.ceil(direct_delay_s * SR)) + 2 * _FRACTIONAL_HALF + 1
        horizon_s = direct_delay_s
    else:
        horizon_s = decay if decay > 0.0 else EARLY_WINDOW_S
        horizon_s = max(horizon_s, direct_delay_s + 2 * _FRACTIONAL_HALF / SR)
        n_samples = int(math.ceil(horizon_s * SR)) + 1

    beta = math.sqrt(1.0 - alpha)
    positions, orders, delta, dist, is_direct, flip = _specular_paths(
        src, lst, dims, beta, C_AIR * horizon_s
    )

    trains = np.zeros((_PISTON_BINS, n_samples))
    direct_trains = np.zeros((_PISTON_BINS, n_samples))
    last_reflection_s = direct_delay_s
    for pos, order, dvec, r, direct, flips in zip(positions, orders, delta, dist, is_direct, flip):
        amp = (beta ** int(order)) / r
        if amp == 0.0:
            continue
        image_axis = ax * flips
        cos_theta = float(np.dot(image_axis, dvec) / r)
        sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        delay = r / C_AIR * SR
        _add_fractional_impulse(trains[_bin_index(sin_theta)], delay, amp)
        if direct:
            _add_fractional_impulse(direct_trains[_bin_index(sin_theta)], delay, amp)
        elif r / C_AIR > last_reflection_s:
            last_reflection_s = r / C_AIR

    direct_ir = _apply_piston(direct_trains, radius) if np.any(direct_trains) else np.zeros(n_samples)
    if wet_level == 0.0:
        return direct_ir[:n_samples].astype(np.float64)

    full_specular = _apply_piston(trains, radius) if np.any(trains) else np.zeros(n_samples)
    tail_start_s = min(last_reflection_s, horizon_s)
    tail = _modal_tail(dims, src, lst, n_samples, tail_start_s, decay, alpha)
    tail += _diffuse_tail(n_samples, tail_start_s, decay, alpha)
    room_part = (full_specular - direct_ir) + tail
    return (direct_ir + wet_level * room_part)[:n_samples].astype(np.float64)


def seat_grid(center, radius_m, count=8):
    """``count`` seat positions on a horizontal circle around ``center``.

    Seats lie in the ``y = center[1]`` plane at distance ``radius_m`` from
    the centre, at angles ``2 pi i / count`` starting on ``+x``. Returns an
    array of shape ``(count, 3)`` suitable as ``listener`` arguments.
    """
    ctr = _as_vec3("center", center)
    try:
        radius = float(np.asarray(radius_m, dtype=float).reshape(()))
        count_f = float(np.asarray(count, dtype=float).reshape(()))
    except (TypeError, ValueError) as exc:
        raise ValueError("radius_m and count must be scalars") from exc
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(f"radius_m must be non-negative, got {radius_m!r}")
    if not math.isfinite(count_f) or count_f != int(count_f) or count_f < 1:
        raise ValueError(f"count must be a positive integer, got {count!r}")
    angles = 2.0 * np.pi * np.arange(int(count_f)) / int(count_f)
    seats = np.empty((int(count_f), 3))
    seats[:, 0] = ctr[0] + radius * np.cos(angles)
    seats[:, 1] = ctr[1]
    seats[:, 2] = ctr[2] + radius * np.sin(angles)
    return seats


def binaural(stereo, brir, headphone=None):
    """Four-path binaural convolution with optional headphone correction.

    ``stereo`` has shape ``[frames, 2]`` (L, R), ``brir`` shape
    ``[taps, 4]`` in the order LL, LR, RL, RR (source first: the first
    letter is the loudspeaker channel, the second the ear). The optional
    ``headphone`` correction has shape ``[taps, 2]`` (L, R) and is applied
    once per ear after the four paths are summed, never per path.

    Returns float64 ``[frames, 2]``, truncated to the input length.
    Convert WAV samples to float in [-1, 1] before calling.
    """
    sig = np.asarray(stereo, dtype=float)
    paths = np.asarray(brir, dtype=float)
    if sig.ndim != 2 or sig.shape[1] != 2:
        raise ValueError(f"stereo must have shape [frames, 2], got {sig.shape}")
    if paths.ndim != 2 or paths.shape[1] != 4:
        raise ValueError(f"brir must have shape [taps, 4], got {paths.shape}")
    if not np.all(np.isfinite(sig)) or not np.all(np.isfinite(paths)):
        raise ValueError("stereo and brir must be finite")
    corr = None
    if headphone is not None:
        corr = np.asarray(headphone, dtype=float)
        if corr.ndim != 2 or corr.shape[1] != 2 or corr.shape[0] < 1:
            raise ValueError(f"headphone must have shape [taps, 2], got {corr.shape}")
        if not np.all(np.isfinite(corr)):
            raise ValueError("headphone must be finite")

    n_frames = sig.shape[0]
    if n_frames == 0:
        return np.zeros((0, 2), dtype=np.float64)

    from scipy.signal import fftconvolve

    left = fftconvolve(sig[:, 0], paths[:, 0]) + fftconvolve(sig[:, 1], paths[:, 2])
    right = fftconvolve(sig[:, 0], paths[:, 1]) + fftconvolve(sig[:, 1], paths[:, 3])
    out = np.stack([left[:n_frames], right[:n_frames]], axis=1)
    if corr is not None:
        out[:, 0] = fftconvolve(out[:, 0], corr[:, 0])[:n_frames]
        out[:, 1] = fftconvolve(out[:, 1], corr[:, 1])[:n_frames]
    return out.astype(np.float64)
