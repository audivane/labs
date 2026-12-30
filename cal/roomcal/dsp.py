"""Low-level DSP helpers: interpolation, deconvolution, peaks, smoothing."""
import numpy as np
from scipy.signal import fftconvolve, hilbert
from scipy.special import i0


def db(x, floor=1e-30):
    return 20 * np.log10(np.maximum(np.abs(x), floor))


def next_pow2(n):
    return 1 << int(np.ceil(np.log2(max(2, n))))


def frac_interp(x, pos, half=32, beta=10.0, chunk=1 << 12):
    """Kaiser-windowed sinc interpolation of a signal or rows of signals at `pos`.

    Samples outside `x` count as zero. Flat to about 0.9 x Nyquist with half=32.
    """
    x = np.asarray(x, float)
    pos = np.asarray(pos, float)
    k = np.arange(-half + 1, half + 1)
    off = half + 1
    xp = np.pad(np.atleast_2d(x), ((0, 0), (off, off)))
    out = np.empty((len(xp), len(pos)))
    i0b = i0(beta)
    for i in range(0, len(pos), chunk):
        p = pos[i:i + chunk]
        base = np.floor(p).astype(np.int64)
        frac = p - base
        # With locked clocks a whole block can use the exact same kernel.
        if np.all(frac == frac[0]):
            frac = frac[:1]
        d = k[None, :] - frac[:, None]
        w = np.sinc(d) * i0(beta * np.sqrt(np.clip(1 - (d / half) ** 2, 0, 1))) / i0b
        idx = np.clip(base[:, None] + k[None, :] + off, 0, xp.shape[1] - 1)
        for row, dst in zip(xp, out):
            dst[i:i + chunk] = np.sum(row[idx] * w, axis=1)
    return out[0] if x.ndim == 1 else out


def parabolic(y, i):
    """Sub-sample peak position and value from a parabola through y[i-1..i+1]."""
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    if den == 0:
        return float(i), float(b)
    p = 0.5 * (a - c) / den
    return i + p, b - 0.25 * (a - c) * p


def envelope_peak(c, i=None, half=24, step=1 / 64, analytic=None):
    """Sub-sample peak of |analytic(c)| near index i (default: the global maximum).

    The envelope does not depend on the waveform's polarity or phase, so it cannot jump
    between two near-equal lobes of opposite sign (a polarity-inverted DAC). The real and
    imaginary parts are band-limited, so they are sinc-interpolated on a fine grid around the
    coarse peak and the envelope's maximum is refined with a parabola there.
    Returns (position, envelope value, phase in radians of the analytic signal there).
    """
    a = hilbert(c) if analytic is None else analytic
    if i is None:
        env = np.abs(a)
        i = int(np.argmax(env[1:-1])) + 1
    lo, hi = max(0, i - 2 * half), min(len(c), i + 2 * half + 1)
    t = np.arange(-2.0, 2.0 + step / 2, step) + (i - lo)
    re, im = frac_interp([a.real[lo:hi], a.imag[lo:hi]], t, half=half)
    e = np.hypot(re, im)
    k = int(np.argmax(e[1:-1])) + 1
    p, v = parabolic(e, k)
    pos = lo + t[0] + p * step
    ph = float(np.angle(complex(np.interp(p, np.arange(len(re)), re), np.interp(p, np.arange(len(im)), im))))
    return float(pos), float(v), ph


def find_pulse(y, pulse, lo=0, hi=None):
    """Position (sub-sample) where `pulse` starts inside y[lo:hi], by matched filtering.

    The position is the peak of the correlation's analytic envelope (the pulse's group
    delay in its band), not the largest real-correlation lobe: with a polarity-inverted
    system the two lobes either side of the envelope peak are nearly equal, and picking the
    larger moved time zero by half a period between runs. Returns (position, peak_to_median_db).
    """
    hi = len(y) if hi is None else min(hi, len(y))
    lo = max(0, lo)
    seg = y[lo:hi]
    c = fftconvolve(seg, pulse[::-1], mode="full")[len(pulse) - 1:]
    a = hilbert(c)
    env = np.abs(a)
    i = int(np.argmax(env[1:-1])) + 1
    p, _, _ = envelope_peak(c, i, analytic=a)
    snr = db(env[i] / (np.median(env) + 1e-30))
    return lo + p, float(snr)


def find_first_pulse(y, pulse, rel=0.5):
    """Like find_pulse over the whole of y, but returns the earliest arrival whose envelope
    reaches `rel` of the strongest one. The timing chirps before and after the sweeps are
    identical, and the playback can start at a variable time in the capture (Audivane's
    measure_play waits for its devices to settle), so the first match is chirp A."""
    c = fftconvolve(y, pulse[::-1], mode="full")[len(pulse) - 1:]
    a = hilbert(c)
    env = np.abs(a)
    top = float(np.max(env))
    first = int(np.argmax(env >= rel * top))
    w = len(pulse) // 2
    lo, hi = max(1, first - w), min(len(env) - 1, first + w)
    i = lo + int(np.argmax(env[lo:hi]))
    p, _, _ = envelope_peak(c, i, analytic=a)
    snr = db(env[i] / (np.median(env) + 1e-30))
    return p, float(snr)


def real_peak(c, i, half=24, step=1 / 64):
    """Sub-sample maximum of the band-limited real sequence c near index i (sinc-interpolated
    on a fine grid, then a parabola): a plain parabola through three samples is biased by up
    to a few tenths of a sample for signals with energy near Nyquist."""
    lo, hi = max(0, i - 2 * half), min(len(c), i + 2 * half + 1)
    t = np.arange(-1.5, 1.5 + step / 2, step) + (i - lo)
    v = frac_interp(c[lo:hi], t, half=half)
    k = int(np.argmax(v[1:-1])) + 1
    p, _ = parabolic(v, k)
    return lo + t[0] + p * step


def rel_delay(a, b):
    """Sub-sample delay of b relative to a (two copies of the same waveform, same polarity)."""
    c = fftconvolve(b, a[::-1], mode="full")
    i = int(np.argmax(c[1:-1])) + 1
    return real_peak(c, i) - (len(a) - 1)


def deconvolve(y, x, f1, f2, fs, reg_in=1e-9, reg_out=1.0):
    """Regularised spectral division y / x, sharing x across rows of y."""
    if not (np.isfinite(reg_in) and np.isfinite(reg_out) and reg_in >= 0 and reg_out >= 0):
        raise ValueError("Regularisation must be finite and nonnegative")
    n = next_pow2(np.shape(y)[-1] + len(x))
    X = np.fft.rfft(x, n)
    Y = np.fft.rfft(y, n)
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(X) ** 2
    peak = p.max()
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("Deconvolution needs a finite, non-silent excitation")
    # smooth regularisation profile: small in band, large outside
    lo, hi = f1 * 1.0, f2 * 1.0
    t = np.ones_like(f)
    t[(f >= lo) & (f <= hi)] = 0.0
    edge = 1 / 3  # third-octave transition
    m = (f > lo * 2 ** -edge) & (f < lo)
    t[m] = 0.5 - 0.5 * np.cos(np.pi * np.log2(lo / f[m]) / edge)
    m = (f > hi) & (f < hi * 2 ** edge)
    t[m] = 0.5 - 0.5 * np.cos(np.pi * np.log2(f[m] / hi) / edge)
    eps = peak * (reg_in * (1 - t) + reg_out * t)
    # With regularisation disabled an unexcited bin is unconstrained.
    # Use the minimum-norm value there instead of contaminating the entire IR.
    H = np.divide(Y * np.conj(X), p + eps, out=np.zeros_like(Y), where=p > 0)
    return np.fft.irfft(H, n)


def smooth_oct(f, power, frac, fout=None):
    """Fractional-octave smoothing of a power spectrum on a linear grid.

    frac: e.g. 6 for 1/6 octave. Returns power at fout (default: f).
    """
    fout = f if fout is None else fout
    cs = np.concatenate([[0.0], np.cumsum(power, dtype=float)])
    df = f[1] - f[0]
    k = 2 ** (1 / (2 * frac))
    a = np.clip(np.floor(fout / k / df).astype(int), 0, len(f) - 1)
    b = np.clip(np.ceil(fout * k / df).astype(int) + 1, 1, len(f))
    b = np.maximum(b, a + 1)
    sums = np.asarray(cs[b] - cs[a])
    # A loud passband can make the prefix sums indistinguishable in a
    # quiet stopband. Sum those windows locally to retain their power.
    for i in np.flatnonzero(sums < 1e-8 * cs[b]):
        sums.flat[i] = np.sum(power[a.flat[i]:b.flat[i]], dtype=float)
    return sums / (b - a)


def logspace_f(f1=10, f2=24000, ppo=48):
    n = int(np.ceil(np.log2(f2 / f1) * ppo)) + 1
    return f1 * 2 ** (np.arange(n) / ppo)
