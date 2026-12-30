"""Optional CUDA backend for the offline filter designer."""
import numpy as np


class CudaUnavailable(RuntimeError):
    pass


# One block per (IR, frequency). Work only over the window's support and reduce the
# complex sum within the block, without materialising a frequency-by-time matrix.
_FDW = r"""
extern "C" __global__
void fdw(const double* samples, const long long* offsets, const double* arrivals,
         const double* frequencies, const double* windows, const double* pre_windows,
         int nfreq, double fs, double2* result)
{
    constexpr double pi = 3.14159265358979323846;
    const int job = blockIdx.y, k = blockIdx.x, lane = threadIdx.x;
    const double t0 = arrivals[job], w = windows[k], pre = pre_windows[k];
    const long long offset = offsets[job];
    const int length = offsets[job + 1] - offset;
    const int start = max(0, (int)floor(t0 - pre));
    const int stop = min(length, (int)ceil(t0 + w) + 1);
    const double rate = -2.0 * pi * frequencies[k] / fs;
    double re = 0.0, im = 0.0;
    for (int i = start + lane; i < stop; i += blockDim.x) {
        const double t = i - t0;
        double win = 1.0;
        if (t < 0.0)
            win = t <= -pre ? 0.0 : 0.5 + 0.5 * cos(pi * t / pre);
        else if (t > 0.5 * w)
            win = t >= w ? 0.0 : 0.5 + 0.5 * cos(pi * (t - 0.5 * w) / (0.5 * w));
        double sn, cs;
        sincos(rate * t, &sn, &cs);
        const double x = samples[offset + i] * win;
        re += x * cs;
        im += x * sn;
    }

    __shared__ double re_sum[128], im_sum[128];
    re_sum[lane] = re;
    im_sum[lane] = im;
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (lane < stride) {
            re_sum[lane] += re_sum[lane + stride];
            im_sum[lane] += im_sum[lane + stride];
        }
    }
    if (lane == 0)
        result[(long long)job * nfreq + k] = make_double2(re_sum[0], im_sum[0]);
}
"""


class Cuda:
    def __init__(self, index):
        try:
            import cupy as cp
        except ImportError as exc:
            raise CudaUnavailable("CuPy is required for --cuda. See the CUDA setup in README.md.") from exc
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise CudaUnavailable(f"CUDA could not enumerate devices: {exc}") from exc
        if not 0 <= index < count:
            raise CudaUnavailable(f"CUDA device {index} is unavailable ({count} visible devices).")
        self.cp = cp
        self.device = cp.cuda.Device(index)
        self.fdw_kernel = cp.RawKernel(_FDW, "fdw")
        try:
            with self.device:
                self.fdw_kernel.compile()
        except (cp.cuda.compiler.CompileException, OSError, RuntimeError) as exc:
            raise CudaUnavailable(f"CUDA could not initialise device {index}: {exc}") from exc

    def fdw_many(self, jobs, freqs, fs, W, NP):
        cp = self.cp
        w_max = float(np.max(W))
        samples = [np.asarray(h[:max(0, int(np.ceil(t0 + w_max)) + 1)], float) for h, t0 in jobs]
        packed = np.concatenate(samples)
        offsets = np.cumsum([0, *(len(h) for h in samples)], dtype=np.int64)
        arrivals = np.array([t0 for _, t0 in jobs], dtype=np.float64)
        grid = tuple(np.ascontiguousarray(x, dtype=np.float64) for x in (freqs, W, NP))
        with self.device:
            args = tuple(cp.asarray(x) for x in (packed, offsets, arrivals, *grid))
            out = cp.empty((len(jobs), len(freqs)), dtype=cp.complex128)
            self.fdw_kernel((len(freqs), len(jobs)), (128,),
                            (*args, np.int32(len(freqs)), np.float64(fs), out))
            return list(out.get())
