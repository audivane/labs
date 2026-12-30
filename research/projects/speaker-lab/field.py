"""Offline, cell-centred 3D pressure solver and Speaker Lab bass crossover."""
from dataclasses import dataclass
from functools import lru_cache
import math
from threading import Lock

import numpy as np
from scipy import signal

import space

C, SR = space.C_AIR, space.SR
MAX_CELLS = 250_000
MAX_UPDATES = 240_000_000
MAX_RECEIVERS = 64
MAX_BOXES = 32


@dataclass(frozen=True)
class Response:
    pressure: np.ndarray  # [receiver, time], impulse weights at SR / stride
    shape: tuple
    spacing: tuple
    stride: int
    backend: str

    @property
    def rate(self):
        return SR / self.stride

    @property
    def band_hz(self):
        return C / (12 * max(self.spacing))


def _geometry(dimensions, cell_m, duration_s):
    dims = space._as_vec3("dimensions", dimensions)
    if np.any(dims < .1) or np.any(dims > 100):
        raise ValueError("Room sides must be in [0.1, 100] m")
    cell = space._as_scalar("cell_m", cell_m, .01, .5)
    duration = space._as_scalar("duration_s", duration_s, .001, 1.5)
    shape = tuple(max(2, math.ceil(d / cell)) for d in dims)
    spacing = dims / shape
    # Use the largest whole number of audio samples satisfying the CFL margin.
    stride = math.floor(.95 * SR / (C * np.linalg.norm(1 / spacing)))
    if stride < 1:
        raise ValueError("Grid too fine at 48 kHz")
    steps = math.ceil(duration * SR / stride) + 1
    if math.prod(shape) > MAX_CELLS or math.prod(shape) * steps > MAX_UPDATES:
        raise ValueError("Field budget exceeded, increase cell_m or shorten duration_s")
    return dims, shape, spacing, stride, steps


def _boxes(obstacles, dims):
    if len(obstacles) > MAX_BOXES:
        raise ValueError("Too many obstacles")
    boxes = []
    for lo, hi in obstacles:
        lo = space._as_vec3("lower corner", lo)
        hi = space._as_vec3("upper corner", hi)
        if np.any(lo < 0) or np.any(lo >= hi) or np.any(hi > dims):
            raise ValueError("Obstacle must have positive size and fit in the room")
        boxes.append((tuple(lo), tuple(hi)))
    return tuple(boxes)


def _grid(shape, spacing, boxes, stride, alpha):
    air = np.ones(shape, dtype=bool)
    for lo, hi in boxes:
        # Include a cell iff its centre is in [lo, hi).
        start = np.ceil(np.array(lo) / spacing - .5).astype(int)
        end = np.ceil(np.array(hi) / spacing - .5).astype(int)
        if np.any(start == end):
            raise ValueError("Unresolved obstacle, increase size or refine the grid")
        air[tuple(map(slice, start, end))] = False

    beta = math.sqrt(1 - alpha)
    admittance = (1 - beta) / (1 + beta)
    loss = np.zeros(shape)
    faces = np.zeros((3, *shape))
    for axis, courant in enumerate(C * stride / (SR * spacing)):
        a = air.swapaxes(0, axis)
        # Each face contributes equal and opposite flux to its two cells.
        faces[axis].swapaxes(0, axis)[:-1] = courant**2 * (a[:-1] & a[1:])
        b = loss.swapaxes(0, axis)
        b[0] += .5 * courant * admittance
        b[-1] += .5 * courant * admittance
    return air, faces.reshape(3, -1), loss.ravel()


_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T


def _stencil(point, dims, spacing, air, boxes):
    p = space._as_vec3("position", point)
    space._check_inside("position", p, dims)
    cell = tuple(np.minimum((p / spacing).astype(int), np.array(air.shape) - 1))
    if not air[cell] or any(np.all(lo <= p) and np.all(p < hi) for lo, hi in boxes):
        raise ValueError("Source or receiver inside an obstacle")
    x = np.clip(p / spacing - .5, 0, np.array(air.shape) - 1)
    base = np.minimum(x.astype(int), np.array(air.shape) - 2)
    idx = np.ravel_multi_index((base + _CORNERS).T, air.shape)
    weights = np.prod(np.where(_CORNERS, x - base, 1 - (x - base)), axis=1)
    weights *= air.ravel()[idx]
    return idx.astype(np.int32), weights / weights.sum()


def _cpu(current, faces, loss, inv_denom, offsets, idx, weights, steps):
    out = np.zeros((len(idx), steps))
    previous = np.zeros_like(current)
    flux = np.empty_like(current)
    has_loss = bool(np.any(loss))
    old_weight = loss - 1.0
    pairs = tuple((face[:-o], o) for face, o in zip(faces, offsets))
    for t in range(1, steps):
        out[:, t] = (current[idx] * weights).sum(axis=1)
        if has_loss:
            previous *= old_weight
        else:
            np.negative(previous, out=previous)
        np.multiply(current, 2.0, out=flux)
        previous += flux
        for f_w, offset in pairs:
            f = flux[:-offset]
            np.subtract(current[offset:], current[:-offset], out=f)
            f *= f_w
            previous[:-offset] += f
            previous[offset:] -= f
        if has_loss:
            previous *= inv_denom
        current, previous = previous, current
    return out


_GPU_KERNEL_SRC = r'''
extern "C" __global__ void step(const double * __restrict__ p, double * __restrict__ old,
        const double * __restrict__ faces, const double * __restrict__ inv_denom,
        int n, int dx, int dy, const int * __restrict__ idx,
        const double * __restrict__ weights, int receivers,
        double * __restrict__ out, int t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < receivers) {
        double value = 0.0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            value += p[idx[8 * i + j]] * weights[8 * i + j];
        out[t * receivers + i] = value;
    }
    if (i >= n) return;
    double pi = p[i];
    double v = 2.0 * pi;
    int offsets[3] = {dx, dy, 1};
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        int d = offsets[a];
        if (i + d < n) v += faces[a * n + i] * (p[i + d] - pi);
        if (i >= d) v -= faces[a * n + i - d] * (pi - p[i - d]);
    }
    double inv = inv_denom[i];
    old[i] = v * inv + (1.0 - 2.0 * inv) * old[i];
}
'''
_gpu_lock = Lock()
_gpu_cache = (None, None)


def _gpu_kernel(cp):
    global _gpu_cache
    with _gpu_lock:
        mod, kernel = _gpu_cache
        if mod is not cp or kernel is None:
            kernel = cp.RawKernel(_GPU_KERNEL_SRC, 'step')
            _gpu_cache = (cp, kernel)
        return kernel


def _gpu(cp, current, faces, inv_denom, offsets, idx, weights, steps):
    # Read only the current time slice for both receiver gathering and flux.
    kernel = _gpu_kernel(cp)
    with cp.cuda.Device(0):
        p = cp.asarray(current)
        old = cp.zeros_like(p)
        d_faces = cp.asarray(faces)
        d_inv = cp.asarray(inv_denom)
        d_idx = cp.asarray(idx)
        d_weights = cp.asarray(weights)
        out = cp.zeros((steps, len(idx)), dtype=cp.float64)
        n32 = np.int32(p.size)
        dx32 = np.int32(offsets[0])
        dy32 = np.int32(offsets[1])
        r32 = np.int32(len(idx))
        grid = ((p.size + 255) // 256,)
        block = (256,)
        for t in range(1, steps):
            kernel(grid, block, (p, old, d_faces, d_inv, n32, dx32, dy32,
                                 d_idx, d_weights, r32, out, np.int32(t)))
            old, p = p, old
        return out.get().T


def gpu_available():
    """Probe the optional CUDA runtime without dispatching a solve."""
    try:
        import cupy as cp
        return bool(cp.cuda.is_available())
    except (ImportError, OSError, RuntimeError):
        return False


def solve(dimensions, source, receivers, *, cell_m=.15, duration_s=.32,
          absorption=.55, obstacles=(), backend="auto"):
    """Impulse response of one monopole at many receivers, in xyz metres.

    Obstacles are pairs of lower and upper corners of rigid boxes. Native
    traces include the cavity zero mode. See FIELD.md before using as audio.
    """
    if not 1 <= len(receivers) <= MAX_RECEIVERS or backend not in ("auto", "cpu", "gpu"):
        raise ValueError("Expected 1..64 receivers and backend auto, cpu or gpu")
    dims, shape, spacing, stride, steps = _geometry(dimensions, cell_m, duration_s)
    alpha = space._as_scalar("absorption", absorption, 0., 1.)
    boxes = _boxes(obstacles, dims)
    air, faces, loss = _grid(shape, spacing, boxes, stride, alpha)
    inv_denom = 1.0 / (1.0 + loss)
    src, strength = _stencil(source, dims, spacing, air, boxes)
    idx, weights = map(np.stack, zip(*(_stencil(r, dims, spacing, air, boxes) for r in receivers)))
    # At t=0 both states are zero. Seed p[1] for a unit impulse at t=0.
    current = np.zeros(air.size)
    current[src] = strength * (4 * np.pi * (C * stride / SR)**2 / np.prod(spacing)) * inv_denom[src]
    offsets = (shape[1] * shape[2], shape[2], 1)
    if backend != "cpu" and not gpu_available():
        if backend == "gpu":
            raise ValueError("The hybrid field GPU is unavailable. Select CPU.")
        backend = "cpu"
    if backend == "auto":
        backend = "gpu"
    if backend == "gpu":
        import cupy as cp
        try:
            pressure = _gpu(cp, current, faces, inv_denom, offsets, idx, weights, steps)
        except (OSError, RuntimeError, MemoryError) as exc:
            raise RuntimeError("Hybrid field GPU solve failed. Select CPU and try again.") from exc
    else:
        pressure = _cpu(current, faces, loss, inv_denom, offsets, idx, weights, steps)
    if not np.isfinite(pressure).all():
        raise ArithmeticError("Nonfinite field pressure")
    return Response(pressure, shape, tuple(spacing), stride, backend)


# The lab may request all seats separately and concurrently. Retain only
# native receiver traces and serialize cache misses to bound working memory.
_lock = Lock()


@lru_cache(maxsize=12)
def _traces(dims, source, seats, alpha, duration, boxes, backend):
    cell = max(.15, (math.prod(dims) / 45_000) ** (1/3))
    return solve(dims, source, seats, cell_m=cell, absorption=alpha,
                 duration_s=duration, obstacles=boxes, backend=backend)


def _hybrid_filters(band_hz):
    """Causal matched 8 Hz subsonic HP and 4th-order Linkwitz-Riley split."""
    subsonic = signal.butter(2, 8, fs=SR, btype='highpass', output='sos')
    cutoff = .8 * band_hz
    lp2 = signal.butter(2, cutoff, fs=SR, btype='lowpass', output='sos')
    hp2 = signal.butter(2, cutoff, fs=SR, btype='highpass', output='sos')
    return subsonic, np.vstack([lp2, lp2]), np.vstack([hp2, hp2])


def hybrid(c, seat, side, tweeter, geometric_ir):
    """Replace the wet geometric bass, preserving the 48 kHz travel clock."""
    geometric = np.asarray(geometric_ir, dtype=float)
    if (geometric.ndim != 1 or not 0 < geometric.size <= 2*SR
            or not np.isfinite(geometric).all()):
        raise ValueError("Expected a finite mono geometric IR of at most two seconds")
    wet = c['wet']
    dims = (c['width_m'], c['height_m'], c['length_m'])
    boxes = _boxes(c.get('obstacles', ()), np.asarray(dims))
    if wet == 0 or (c['absorption'] == 1 and not boxes):
        return geometric.copy()

    source = (dims[0]/2 + side*c['spacing_m']/2, 1.2 if tweeter else 1., .55)
    center = (dims[0]/2, 1.2, .55+c['distance_m'])
    seats = (center,)
    if c.get('radius_m', 0):
        seats += tuple(map(tuple, space.seat_grid(center, c['radius_m'], 4)))
    position = tuple(space._as_vec3("seat", seat))
    # Empty shoebox rooms with uniform wall absorption are mirror-symmetric in x.
    if not boxes and side > 0:
        wave_source = (dims[0]/2 - side*c['spacing_m']/2, source[1], source[2])
        mirrored = (dims[0] - position[0], position[1], position[2])
        if position in seats:
            match = min(seats, key=lambda s: max(abs(a - b) for a, b in zip(s, mirrored)))
            wave_pos = match if max(abs(a - b) for a, b in zip(match, mirrored)) < 1e-12 else mirrored
        else:
            wave_pos = mirrored
    else:
        wave_source = source
        wave_pos = position
    wave_seats = seats if (wave_pos in seats and not boxes) else (wave_pos,)

    duration = min(.4, len(geometric) / SR)
    with _lock:
        field = _traces(dims, wave_source, wave_seats, c['absorption'], duration,
                        boxes, c.get('field_backend', 'auto'))
    raw = field.pressure[wave_seats.index(wave_pos)]

    # Causal conditioning: zero-stuff native weights onto the 48 kHz clock
    # (preserve impulse area and origin, then suppress spectral images with LR4)
    # and apply the same 8 Hz subsonic HP to wave, dry and geometric paths so
    # wet/dry mixing and the LR4 crossover remain phase-coherent with no gate.
    subsonic, lp4, hp4 = _hybrid_filters(field.band_hz)
    n_wave = min(len(geometric), len(raw) * field.stride)
    wave = np.zeros(len(geometric))
    wave[:n_wave:field.stride] = raw[:(n_wave - 1) // field.stride + 1]
    wave[:n_wave] = signal.sosfilt(subsonic, wave[:n_wave])
    fade = min(n_wave // 4, SR // 20)
    if fade:
        wave[n_wave - fade:n_wave] *= np.cos(np.linspace(0, np.pi/2, fade))**2

    target = wet * wave
    if wet < 1:
        angle = np.deg2rad(c['toe_deg'])
        direct = space.room_ir(source, seat, [-side*np.sin(angle), 0, np.cos(angle)],
                               .013 if tweeter else math.sqrt(c['sd_cm2']*1e-4/np.pi),
                               dims, c['absorption'], c['decay_s'], 0.)
        direct_pad = np.zeros(len(geometric))
        n_direct = min(len(direct), len(geometric))
        direct_pad[:n_direct] = direct[:n_direct]
        target += (1 - wet) * signal.sosfilt(subsonic, direct_pad)

    result = (signal.sosfilt(lp4, target)
              + signal.sosfilt(np.vstack([subsonic, hp4]), geometric))
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite hybrid response")
    return result
