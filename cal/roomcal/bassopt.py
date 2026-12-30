"""Joint low-band optimisation of the three bass sources (mains L, R and the sub).

The plain design splits the bass with a fixed Linkwitz-Riley crossover and moves the sub
(delay, polarity) for the best summation with each main. Here each source gets a low-band
path of its own, found jointly from the coherent per-position IRs (one time zero for L, R
and S at every position), as a multi-sub optimiser does:

    input i -> main i:   HP(f) + LP(f) b_i(f)       (HP, LP: the LR crossover at fc)
    input i -> sub:      LP(f) b_S(f)
    input i -> main j:   LP(f) b_j(f)               (cross feed, `cross`: every source plays
                                                     both channels' bass)

    b_s(f) = a_s e^(-j 2 pi f tau_s) prod_k PEQ_k(f)   (mains also x a 2nd-order high-pass
                                                       at their own low limit)

a_s is a signed linear gain (polarity, and 0: off), tau_s a delay re the bulk delay (within
half a period at fc of the plain alignment), the PEQs analogue-prototype peaking sections
(minimum phase, Q <= 3). With b_L = b_R = 0 and b_S = +-delay this is exactly the plain
crossover + alignment, which seeds the search (so it never ends worse than that, by the
objective).

The objective, over the low band (20-200 Hz, from the sub's limit) and the positions (the
design's weights), for L alone, R alone and L+R (mono) each:

- deviation from the target after the design's own correction (simulated the way
  `design3.combined_correction` makes it: cuts follow the response, boosts fill broad
  deficits, capped; common below the crossover), each position's 1/12-octave response;
- the positions' spread (weighted variance in dB);
- decay: the late energy (100-400 ms after the arrival, 1/24 oct, power average over the
  positions, with the correction) re the target, its excess over the room's usual (the
  plain design's, running median over +-1/2 oct): energy that rings on is cancelled between
  the sources, not only cut. The filters are taken as short against that window (the late
  part of a filtered IR = the filtered late part: a linear mix of the sources' late spectra).

Power averages over positions are quadratic forms in the per-source path values (3 x 3
cross-spectra per frequency), so only the per-position responses cost per candidate.

Constraints (penalties): every path under the boost cap (boost_max; none near the source's
own low limit: the sub's from the design, each main's from its own data), a main's whole path
no more than a 2nd-order high-pass at its limit below it, no path gain below the grid (to
5 Hz); the design then clamps correction x path to peak_cap.

Search: SciPy differential evolution with population scoring on a CPU thread pool or
CUDA, then CPU L-BFGS-B from the best seed with batched finite differences.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from copy import copy

import numpy as np
from scipy.optimize import differential_evolution, minimize

from . import design as D

FS = D.FS
SRC = ("L", "R", "S")


class Opt:
    band = (20.0, 250.0)       # objective band (the low end at least the sub's limit)
    ppo = 48                   # fine grid (the sources' spectra)
    smooth_pos = 1 / 12        # each position's response (deviation, spread)
    # decay: the late energy (late_ms after the arrival, 1/24 oct, power average over the
    # positions, with the correction) re the target, its excess over the room's usual (the
    # plain design's, running median over +-ref_med_oct)
    late_ms = (100.0, 400.0)
    early_ms = (-5.0, 60.0)
    noise_gap_ms = 40.0
    smooth_late = 1 / 24
    smooth_early = 1 / 3
    ref_med_oct = 0.5
    # late re early never worse than the plain crossover's in this band (beyond the tolerance)
    worse_band = (35.0, 160.0)
    decay_tol_db = 0.5
    w_worse = 3.0
    # the whole design is checked against the plain crossover's (design_checked): late re
    # early at most check_tol_db worse in worse_band, else the paths are blended back
    check_tol_db = 1.0
    check_floor_db = -50.0     # late re early below this counts as this (no audible tail)
    check_alphas = (1.0, 0.5, 0.25)
    # mono at the two ears equal (after the correction, ear_phase): positions grouped by the
    # L/R arrival difference (ms, R - L: left side > ear_side_ms, right side < -ear_side_ms,
    # as ringing.ear_balance); an ear 0.57 of the way from the centre to the side spots, so
    # ear difference = 0.57 x the side groups' (1/6 oct). The lever: an all-pass on one
    # main's whole path (phase only, so the per-channel correction doesn't undo it)
    ear_band = (120.0, 280.0)
    ear_side_ms = 0.3
    ear_frac = 0.57
    ear_f = (100.0, 320.0)
    ear_q = (0.5, 2.0)
    ear_db = (-3.0, 2.0)        # the bell (dB)
    ear_min_gain = 0.3          # kept only if it takes this fraction off the ear difference (RMS)
    ear_mono_w = 0.5            # ... weighed against the change of the mono average (80-400 Hz)
    ear_own_w = 0.25            # ... and the bell's change of the channel's own response
    n_peq = 3                  # per source
    w_dev, w_spread, w_decay = 1.0, 1.0, 1.0
    w_modes = {"L": 1.0, "R": 1.0, "M": 1.0}
    gain_lin = {"L": (-2.0, 2.0), "R": (-2.0, 2.0), "S": (-1.0, 1.0)}
    tau_ms = {"L": (-8.0, 12.0), "R": (-8.0, 12.0), "S": (-12.0, 10.0)}
    tau_periods = 0.5          # ... and within this many periods at fc of the plain alignment
    peq_f = (20.0, 2.5)        # Hz, and times fc
    peq_db = (-15.0, 6.0)
    peq_q = (0.5, 3.0)         # a sharper section rings into the late window itself
    main_hp_q = 0.7071
    main_lo_ref = (40.0, 200.0)   # each main's own low limit: usable_low over this band ...
    main_lo_factor = 1.0          # ... times this: their low-band paths' high-pass
    popsize = 12
    maxiter = 250
    seeds = 2


NP_SRC = 2 + 3 * Opt.n_peq


def n_params():
    return 3 * NP_SRC



def _unpack(theta, xp=np):
    """theta [S, n] -> per source dict of arrays (a, tau_s, f[k], db[k], q[k])."""
    theta = xp.atleast_2d(theta)
    out = {}
    for i, s in enumerate(SRC):
        x = theta[:, i * NP_SRC:(i + 1) * NP_SRC]
        pk = x[:, 2:].reshape(len(x), Opt.n_peq, 3)
        out[s] = {"a": x[:, 0], "tau": x[:, 1] * 1e-3, "f": 2 ** pk[:, :, 0], "db": pk[:, :, 1],
                  "q": 2 ** pk[:, :, 2]}
    return out


def allpass(fr, f0, q):
    """2nd-order analogue all-pass(es): fr [F]; f0, q [S] -> [S, F]."""
    s = 2j * np.pi * np.asarray(fr)[None, :]
    w0 = 2 * np.pi * np.atleast_1d(f0)[:, None]
    Q = np.atleast_1d(q)[:, None]
    return (s * s - s * w0 / Q + w0 * w0) / (s * s + s * w0 / Q + w0 * w0)


def peq(fr, f0, gdb, q, *, xp=np):
    """Analogue peaking section(s): fr [F]; f0, gdb, q [S] -> [S, F]."""
    s = 1j * xp.asarray(fr)[None, :]
    w0 = 2 * np.pi * xp.asarray(f0)[:, None]
    A = 10 ** (xp.asarray(gdb)[:, None] / 40)
    Q = xp.asarray(q)[:, None]
    s = 2 * np.pi * s
    return (s * s + s * w0 * A / Q + w0 * w0) / (s * s + s * w0 / (A * Q) + w0 * w0)


def hp2(fr, fc, q, *, xp=np):
    s = 1j * xp.asarray(fr) / fc
    return s * s / (s * s + s / q + 1)


def b_paths(theta, fr, f_lo_main, *, xp=np):
    """b_s(f) [S, F] per source for parameter rows theta."""
    u = _unpack(theta, xp)
    out = {}
    for s in SRC:
        x = u[s]
        b = x["a"][:, None] * xp.exp(-2j * np.pi * fr[None, :] * x["tau"][:, None])
        for k in range(Opt.n_peq):
            b = b * peq(fr, x["f"][:, k], x["db"][:, k], x["q"][:, k], xp=xp)
        if s != "S":
            b = b * hp2(fr, f_lo_main[s], Opt.main_hp_q, xp=xp)[None, :]
        out[s] = b
    return out


def path_coeffs(theta, fr, fc, xo_order, f_lo_main, cross, with_b=False, *, xp=np):
    """A[i][s] [S, F]: input i (L, R) -> source s, the low-band paths and the crossover."""
    from .design3 import lr_response
    hp = lr_response(fr, fc, True, xo_order, xp=xp)[None, :]
    lp = lr_response(fr, fc, False, xo_order, xp=xp)[None, :]
    b = b_paths(theta, fr, f_lo_main, xp=xp)
    A = {}
    for i in ("L", "R"):
        o = "R" if i == "L" else "L"
        A[i] = {i: hp + lp * b[i], "S": lp * b["S"],
                o: lp * b[o] if cross else xp.zeros_like(b[o])}
    return (A, b) if with_b else A


def fir_keys(cross):
    return ("LL", "RR", "SL", "SR") + (("RL", "LR") if cross else ())


def shapes(theta, fc, xo_order, f_lo_main, cross):
    """{filter key (out + in): callable fl -> complex}, for design3.build."""
    def one(key):
        def fn(fl):
            A = path_coeffs(theta[None, :], np.asarray(fl, float), fc, xo_order, f_lo_main, cross)
            return A[key[1]][key[0]][0]
        return fn
    return {k: one(k) for k in fir_keys(cross)}



def running_median(f, y, half_oct):
    lf = np.log2(f)
    return np.array([np.median(y[np.abs(lf - x) <= half_oct]) for x in lf])


def _smooth_matrix(f_in, f_out, width_oct):
    """Gaussian over log2 f (FWHM width_oct) from grid f_in to points f_out (rows sum to 1)."""
    d = np.log2(f_out)[:, None] - np.log2(f_in)[None, :]
    k = np.exp(-0.5 * (d / (width_oct / 2.3548)) ** 2)
    return k / k.sum(1, keepdims=True)


class Problem:
    """The sources' spectra at every position and what the objective needs, on one grid."""

    xp = np

    def __init__(self, an, p, p3, fc, cross=False, log=None, sub_db=0.0):
        """sub_db: the design's sub level step (design3.sub_level): the sub, as a source, is
        taken with it (its filters carry it, outside the paths searched here)."""
        self.p, self.p3, self.fc, self.cross = p, p3, fc, cross
        self.n_positions = len(an.positions)
        lo = max(Opt.band[0], an.f_lo)
        self.band = (lo, Opt.band[1])
        fg = D.grid(lo / 1.5, Opt.band[1] * 1.6, Opt.ppo)
        self.fg = fg
        w = an.weights
        self.w = w / w.sum()
        # each main's own low limit (its high-pass in b_s)
        from dataclasses import replace
        pm = replace(p, lo_ref_band=Opt.main_lo_ref)
        self.f_lo_main = {ch: Opt.main_lo_factor * float(D.usable_low(an.f, an.power[ch], an.t_db, pm))
                          for ch in ("L", "R")}
        # spectra: one time zero per position (the earlier main's arrival)
        pos = an.positions
        jobs = [(q.ir[s], min(q.arrival["L"], q.arrival["R"])) for q in pos for s in SRC]
        H = np.array(D.fdw_many(jobs, fg, accelerator=an.accelerator)).reshape(len(pos), 3, len(fg))
        from .design3 import sub_level_response
        g_sub = sub_level_response(fg, sub_db, an.f_lo, p)     # minimum phase, as its filters
        H[:, 2, :] *= g_sub
        c64 = np.complex64        # memory-bound: single precision is plenty here
        self.H = H.astype(c64)                         # [pos, src, F]
        ww = (w / w.sum())[:, None, None, None]
        self.QH = (ww * H[:, :, None, :] * np.conj(H[:, None, :, :])).sum(0).astype(c64)   # [src, src, F]
        fo = D.grid(lo, Opt.band[1], 24)
        # early, late and noise windows as ringing._spectra: the late part (300 ms, Hann,
        # from 100 ms) has the noise (the same window before the arrival) taken out
        e0, e1 = (int(round(x * FS / 1e3)) for x in Opt.early_ms)
        l0 = int(round(Opt.late_ms[0] * FS / 1e3))
        Lw = int(round((Opt.late_ms[1] - Opt.late_ms[0]) * FS / 1e3))
        n0 = -int(round(Opt.noise_gap_ms * FS / 1e3)) - Lw
        dft = lambda a, n, win: win[:, None] * np.exp(-2j * np.pi * np.arange(a, a + n)[:, None] * fg[None, :] / FS)  # noqa: E731
        hw = np.hanning(Lw)
        mats = {"E": (e0, dft(e0, e1 - e0, np.ones(e1 - e0))), "T": (l0, dft(l0, Lw, hw)), "N": (n0, dft(n0, Lw, hw))}
        frac, has_noise = [], []
        segs = {k: [] for k in mats}
        for q in pos:
            t0 = min(q.arrival["L"], q.arrival["R"])
            k = int(round(t0))
            frac.append(t0 - k)
            has_noise.append(k + n0 >= 0)
            for key, (a, Mx) in mats.items():
                n_ = len(Mx)
                if key == "N" and k + a < 0:       # too little before the arrival: no noise reference
                    segs[key] += [np.zeros(n_) for _ in SRC]
                    continue
                segs[key] += [np.pad(q.ir[s_], (n_, n_))[n_ + k + a:2 * n_ + k + a] for s_ in SRC]
        ph = np.exp(2j * np.pi * np.outer(np.repeat(frac, 3), fg) / FS)
        wn = w * np.array(has_noise, float)
        wn = (wn / wn.sum() if wn.sum() > 0 else wn)[:, None, None, None]
        Qx = {}
        for key, (a, Mx) in mats.items():
            X = ((np.array(segs[key]) @ Mx) * ph).reshape(H.shape)
            X[:, 2, :] *= g_sub
            Qx[key] = ((wn if key == "N" else ww) * X[:, :, None, :] * np.conj(X[:, None, :, :])).sum(0).astype(c64)
        self.QE, self.QT, self.QN = Qx["E"], Qx["T"], Qx["N"]
        self.Kearly = _smooth_matrix(fg, fo, Opt.smooth_early)
        self.Klate = _smooth_matrix(fg, fo, Opt.smooth_late)
        from .design3 import lr_response
        self.lp = lr_response(fg, fc, False, p3.xo_order)
        # objective points (coarse) and smoothing matrices fine -> coarse
        self.fo = fo
        self.Kpos = _smooth_matrix(fg, fo, Opt.smooth_pos).astype(np.float32)
        # the design's correction, on the fine grid then sampled at fo
        self.t_fine = np.interp(np.log2(fg), np.log2(an.f), an.t_db)
        self.t = np.interp(np.log2(fo), np.log2(an.f), an.t_db)
        self.Kresp = D._smooth_kernel(fg.tobytes(), np.full(len(fg), p.fine_oct).tobytes())
        self.Kenv = D._smooth_kernel(fg.tobytes(), np.full(len(fg), p.env_oct).tobytes())
        self.cap_fine = D.boost_cap(fg, an.f_lo, p)
        self.lowfade = D.low_fade(fg, an.f_lo)
        from .design3 import fade_in
        self.xin = fade_in(fg, fc, p3)
        self.mono_x = p.mono_weight * (1 - D.xfade(fg, *p.bass_hi)) if p.mono_weight else None
        # path caps: no boost near a source's own low limit, boost_max above; a main's whole
        # path no more than a 2nd-order high-pass at its limit below it (-3 dB there)
        self.caps = {"S": D.boost_cap(fg, an.f_lo, p),
                     "L": D.boost_cap(fg, self.f_lo_main["L"], p),
                     "R": D.boost_cap(fg, self.f_lo_main["R"], p)}
        # below the grid down to 5 Hz: no source path gains (the subsonic guard: <= 0 dB)
        self.f_sub = np.geomspace(5.0, fg[0], 12)
        self.main_caps = {ch: np.minimum(self.caps[ch], D.pdb(np.abs(hp2(fg, self.f_lo_main[ch], Opt.main_hp_q)) ** 2))
                          for ch in ("L", "R")}
        self.r_ref = None
        self.re_ref = None

        lo_w, hi_w = Opt.worse_band
        self.dec_w = ((fo >= lo_w) & (fo <= hi_w)).astype(float)[None, :] * len(fo) / max(1, ((fo >= lo_w) & (fo <= hi_w)).sum())
        self.tau_centre_ms = 0.0      # the plain alignment's sub delay (set by optimise)

    # -- the design's correction, vectorized over rows (bass branch of correction_db)
    def _corr(self, r):                       # r [S, F] dB on fg -> [S, F]
        xp = self.xp
        p = self.p
        t = self.t_fine[None, :]
        cap = self.cap_fine[None, :]
        deficit = xp.clip(t - r, 0.0, p.boost_max)
        boost = xp.minimum(deficit @ self.Kenv.T, deficit)
        g = xp.where(r > t, t - r, boost)
        g = xp.clip(g, -p.cut_max, cap)
        g = g @ self.Kresp.T
        g = xp.minimum(g, cap) * self.lowfade[None, :]
        return xp.minimum(g, p.peak_cap)

    def _quad(self, c, Q):
        xp = self.xp
        return xp.einsum("xsf,stf,xtf->xf", c, Q, xp.conj(c)).real

    def late(self, c):
        """The noise-compensated late power average (as ringing._spectra) [S, F]."""
        t = self._quad(c, self.QT)
        n = self._quad(c, self.QN)
        return self.xp.maximum(t - n, 0.01 * t)

    def ratio_no_corr(self, theta):
        """Late (1/24 oct) re early (1/3 oct), dB on fo, per mode, without the correction."""
        A = path_coeffs(np.atleast_2d(theta), self.fg, self.fc, self.p3.xo_order, self.f_lo_main, self.cross)
        C = {i: np.stack([A[i][s] for s in SRC], 1) for i in ("L", "R")}
        C["M"] = C["L"] + C["R"]
        return {m: D.pdb(self.late(c) @ self.Klate.T) - D.pdb(self._quad(c, self.QE) @ self.Kearly.T)
                for m, c in C.items()}

    def evaluate(self, theta, detail=False):
        xp = self.xp

        def pdb(power):
            return D.pdb(power, xp=xp)

        theta = xp.atleast_2d(theta)
        S = len(theta)
        fg = self.fg
        A, b = path_coeffs(theta, fg, self.fc, self.p3.xo_order, self.f_lo_main, self.cross, with_b=True, xp=xp)
        w = self.w
        C = {i: xp.stack([A[i][s] for s in SRC], 1).astype(xp.complex64) for i in ("L", "R")}  # [S, src, F]
        # weighted power averages over positions need only the sources' cross-spectra:
        # sum_p w |sum_s c_s X_ps|^2 = sum_st c_s Q_st c_t*  (Q 3 x 3 per frequency)
        # the design's correction (combined_correction, bass part): common below fc
        avg = {i: self._quad(C[i], self.QH) for i in C}
        avgM = self._quad(C["L"] + C["R"], self.QH)
        rdb = {i: pdb(avg[i] @ self.Kresp.T) for i in avg}
        both = pdb((0.5 * (avg["L"] + avg["R"])) @ self.Kresp.T)
        if self.mono_x is not None:
            mono = pdb(avgM @ self.Kresp.T) - 20 * np.log10(2)
            x = self.mono_x[None, :]
            rdb = {i: (1 - x) * rdb[i] + x * mono for i in rdb}
            both = (1 - x) * both + x * mono
        gc = self._corr(both)
        xin = self.xin[None, :]
        K = {i: gc * (1 - xin) + self._corr(rdb[i]) * xin for i in rdb}
        # the filters' peak: correction + path <= peak_cap (as the design clamps it)
        pk = xp.stack([pdb(xp.abs(A[i][s]) ** 2) for i in A for s in SRC]).max(axis=0)
        lim = self.p.peak_cap - pk
        K = {i: xp.minimum(K[i], lim) for i in K}
        g = {i: (10 ** (K[i] / 20)).astype(xp.float32)[:, None, :] for i in K}
        cm = {"L": C["L"] * g["L"], "R": C["R"] * g["R"]}
        cm["M"] = cm["L"] + cm["R"]

        J = xp.zeros(S)
        parts = {"K": K}
        for m, c in cm.items():
            tt = self.t + (20 * np.log10(2) if m == "M" else 0.0)
            Ym = c[:, None, 0] * self.H[None, :, 0] + c[:, None, 1] * self.H[None, :, 1] + c[:, None, 2] * self.H[None, :, 2]
            P = pdb((Ym.real ** 2 + Ym.imag ** 2) @ self.Kpos.T)     # [S, pos, Fo]
            dev = xp.einsum("p,xpf->x", w, (P - tt) ** 2) / P.shape[2]
            mu = xp.einsum("p,xpf->xf", w, P)
            var = xp.einsum("p,xpf->x", w, (P - mu[:, None, :]) ** 2) / P.shape[2]
            # late energy (the filters taken as short against the window: a linear mix of the
            # sources' late spectra), re the target (the steady state is held there)
            lt = pdb(self.late(c) @ self.Klate.T)
            R = lt - tt                                                  # [S, Fo]
            ref = self.r_ref[m][None] if self.r_ref is not None else running_median(self.fo, R[0], Opt.ref_med_oct)[None]
            dec = xp.mean(xp.maximum(R - ref, 0.0) ** 2, axis=1)
            # ... and re the early sound (1/3 oct), with the correction: a source mix that
            # evens the steady state while a mode rings on leaves the correction nothing to
            # cut, so this is held to the plain crossover's, band by band
            Re = lt - pdb(self._quad(c, self.QE) @ self.Kearly.T)
            if self.re_ref is not None:
                worse = xp.mean(self.dec_w * xp.maximum(Re - self.re_ref[m][None] - Opt.decay_tol_db, 0.0) ** 2, axis=1)
            else:
                worse = xp.zeros(S)
            J += Opt.w_modes[m] * (Opt.w_dev * dev + Opt.w_spread * var + Opt.w_decay * dec + Opt.w_worse * worse)
            if detail:
                parts[m] = {"dev_db": xp.sqrt(dev), "spread_db": xp.sqrt(var), "decay_db": xp.sqrt(dec),
                            "worse_db": xp.sqrt(worse), "ratio_db": R, "ratio_early_db": Re, "P": P}
        # constraints: every path under its cap (main paths: the low-band part's own cap)
        pen = xp.zeros(S)
        lp_paths = [(A["L"]["S"], self.caps["S"])]
        lp = self.lp[None, :]
        for s in ("L", "R"):
            o = "R" if s == "L" else "L"
            lp_paths.append((lp * b[s], self.caps[s]))
            lp_paths.append((A[s][s] + A[o][s], xp.minimum(self.main_caps[s], self.p.boost_max)))  # + cross feed
        for a, cap in lp_paths:
            ex = xp.maximum(pdb(xp.abs(a) ** 2) - cap[None, :], 0.0)
            pen += 30.0 * xp.mean(ex ** 2, axis=1) + 100.0 * xp.max(ex, axis=1) ** 2
        As = path_coeffs(theta, self.f_sub, self.fc, self.p3.xo_order, self.f_lo_main, self.cross, xp=xp)
        ex = xp.maximum(xp.stack([pdb(xp.abs(As[i][s]) ** 2) for i in As for s in SRC]).max(axis=0), 0.0)
        pen += 100.0 * xp.max(ex, axis=1) ** 2
        J = J + pen
        if detail:
            return J, parts, pen
        return J

    def batch(self, X):
        """Score in chunks of about 32 rows to bound working memory.
        GIL builds parallelise independent searches rather than chunks within a search."""
        X = np.atleast_2d(X)
        if len(X) <= 32:
            return self.evaluate(X)
        chunks = np.array_split(X, int(np.ceil(len(X) / 32)))
        results = _pool().map(self.evaluate, chunks) if D.free_threaded() else map(self.evaluate, chunks)
        return np.concatenate(list(results))

    def cuda_batch(self, accelerator):
        """Upload the fixed objective data once, after setting the plain-design references."""
        cp = accelerator.cp
        device_problem = copy(self)
        device_problem.xp = cp
        with accelerator.device:
            for name in ("fg", "w", "H", "QH", "QE", "QT", "QN", "Kearly", "Klate", "lp", "Kpos",
                         "t_fine", "t", "Kresp", "Kenv", "cap_fine", "lowfade", "xin", "f_sub", "dec_w"):
                setattr(device_problem, name, cp.asarray(getattr(self, name)))
            if self.mono_x is not None:
                device_problem.mono_x = cp.asarray(self.mono_x)
            for name in ("caps", "main_caps", "r_ref", "re_ref"):
                setattr(device_problem, name, {k: cp.asarray(v) for k, v in getattr(self, name).items()})
            cp.cuda.get_current_stream().synchronize()

        # Bound the largest candidate-by-position-by-frequency intermediate.
        rows = max(1, 4_000_000 // (self.n_positions * len(self.fg)))

        def score(X):
            X = np.atleast_2d(X)
            J = np.empty(len(X))
            with accelerator.device:
                for start in range(0, len(X), rows):
                    Z = X[start:start + rows]
                    J[start:start + len(Z)] = device_problem.evaluate(cp.asarray(Z)).get()
            return J

        return score

    def bounds(self):
        out = []
        half = Opt.tau_periods / self.fc * 1e3
        for s in SRC:
            c = self.tau_centre_ms if s == "S" else 0.0
            if s == "S":    # the alignment's range; the sub's advance within the bulk delay
                lo, hi = self.p3.tau_range_ms
                lo = max(lo, -(self.p.delay_ms - self.p.adv_max_ms - 3.0))
                lo, hi = min(lo, c), max(hi, c)    # the plain alignment always inside
            else:
                lo, hi = Opt.tau_ms[s]
            t = (max(lo, c - half), min(hi, c + half))
            if t[1] - t[0] < 0.1:
                t = (t[0] - 0.05, t[1] + 0.05)
            out += [Opt.gain_lin[s], t]
            for _ in range(Opt.n_peq):
                out += [(np.log2(Opt.peq_f[0]), np.log2(Opt.peq_f[1] * self.fc)), Opt.peq_db,
                        (np.log2(Opt.peq_q[0]), np.log2(Opt.peq_q[1]))]
        return out

    def plain(self, tau_s, sign):
        """The plain crossover + alignment as a parameter row."""
        th = []
        for s in SRC:
            a = float(sign) if s == "S" else 0.0
            t = tau_s * 1e3 if s == "S" else 0.0
            th += [a, t]
            for k in range(Opt.n_peq):
                th += [np.log2(40.0 * 1.5 ** k), 0.0, 0.0]
        th = np.array(th)
        lo, hi = np.array(self.bounds()).T
        return np.clip(th, lo, hi)


_POOL = None


def _pool():
    """Threads: numpy releases the GIL in these array operations (and the free-threaded
    build has none), and the work is memory-bound, so threads share the arrays."""
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=D.cpu_count())
    return _POOL


def _de_run(seed, prob, x0, score=None):
    if score is None:
        score = prob.batch
    rng = np.random.default_rng(seed)
    lo, hi = np.array(prob.bounds()).T
    npop = Opt.popsize * len(lo)
    init = lo + (hi - lo) * rng.random((npop, len(lo)))
    # PEQs start neutral in half the population (gain 0): small moves from the plain design
    init[: npop // 2, :] = x0 + 0.15 * (hi - lo) * rng.standard_normal((npop // 2, len(lo)))
    init = np.clip(init, lo, hi)
    init[0] = x0
    r = differential_evolution(lambda X: score(X.T), list(zip(lo, hi)), init=init,
                               maxiter=Opt.maxiter, tol=1e-7, atol=0, mutation=(0.5, 1.0),
                               recombination=0.7, seed=seed, polish=False, vectorized=True,
                               updating="deferred")
    return r.x, float(r.fun)


def _refine(prob, x):
    lo, hi = np.array(prob.bounds()).T
    h = 2e-3 * (hi - lo)        # the objective is single precision

    def fg(z):
        X = np.vstack([z, z + np.diag(h)])
        J = prob.batch(X)
        return J[0], (J[1:] - J[0]) / h

    r = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                 options={"maxiter": 300})
    return r.x, float(r.fun)


def optimise(an, p, p3, fc, al, log=None):
    """The low-band paths at crossover fc, starting from the plain alignment `al`
    (design3.stage1). Returns {"theta", "shapes", "cross", "f_lo_main", "J", "J_plain",
    "parts", "plain_parts", "time_s"}."""
    log = log or (lambda m: print(m, file=sys.stderr))
    t0 = time.time()
    prob = Problem(an, p, p3, fc, cross=p3.bass_opt_cross, log=log, sub_db=al.get("sub_db", 0.0))
    prob.tau_centre_ms = al["tau_s"] * 1e3
    x0 = prob.plain(al["tau_s"], al["sign"])
    _, parts0, _ = prob.evaluate(x0, detail=True)
    prob.r_ref = {m: running_median(prob.fo, parts0[m]["ratio_db"][0], Opt.ref_med_oct) for m in ("L", "R", "M")}
    prob.re_ref = {m: parts0[m]["ratio_early_db"][0] for m in ("L", "R", "M")}
    J0 = float(prob.evaluate(x0)[0])
    log(f"  bass-opt: mains' low limits L {prob.f_lo_main['L']:.0f} Hz, R {prob.f_lo_main['R']:.0f} Hz; "
        f"plain crossover J {J0:.2f}; searching ({Opt.seeds} runs, {n_params()} parameters) ...")
    accelerator = an.accelerator
    seeds = range(1000, 1000 + Opt.seeds)
    n = min(Opt.seeds, D.cpu_count())
    if accelerator is not None:
        score = prob.cuda_batch(accelerator)
        runs = [_de_run(seed, prob, x0, score) for seed in seeds]
        runs = [(x, float(prob.evaluate(x)[0])) for x, _ in runs]
    elif n == 1:
        runs = [_de_run(seed, prob, x0) for seed in seeds]
    else:
        # Parallelise across seeds on GIL builds. Each worker scores its own population
        # in the same chunks, without creating a second executor.
        executor = (ThreadPoolExecutor(max_workers=n) if D.free_threaded()
                    else ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")))
        with executor as ex:
            runs = list(ex.map(partial(_de_run, prob=prob, x0=x0), seeds))
    runs.sort(key=lambda r: r[1])
    log("  bass-opt: DE runs J " + ", ".join(f"{j:.2f}" for _, j in runs))
    x, J = _refine(prob, runs[0][0])
    if J > J0:
        x, J = x0, J0
    bo = _result(prob, x, J0, parts0, t0)
    bo["x0"] = x0
    log(f"  bass-opt: J {bo['J']:.2f} (plain {J0:.2f}), penalty {bo['penalty']:.3f}, {time.time() - t0:.0f} s")
    return bo


def _result(prob, x, J0, parts0, t0):
    J, parts, pen = prob.evaluate(x, detail=True)
    return {"theta": x, "shapes": shapes(x, prob.fc, prob.p3.xo_order, prob.f_lo_main, prob.cross),
            "cross": prob.cross, "f_lo_main": prob.f_lo_main, "J": float(J[0]), "J_plain": J0,
            "penalty": float(pen[0]), "parts": parts, "plain_parts": parts0, "fo": prob.fo, "problem": prob,
            "time_s": time.time() - t0}


CHECK = (("L", "L"), ("R", "R"), ("L+R", "M"))


def design_checked(an, p, p3, fc, variants, design_fn, log=None):
    """Search, then guard: the whole design (every step after this one included: ring-cut,
    modal eq, ...) with the paths found must decay no worse than the plain crossover's at the
    same settings: late re early (as the report plots it) at most check_tol_db above it
    anywhere in worse_band, for L, R and L+R. Those later steps re-plan from the source
    mix, which the search's model doesn't follow, so the real designs decide: the paths are
    blended toward the plain crossover's (parameters x0 + a (found - x0); only blends the
    search's objective rates better than plain are built) and the largest a of check_alphas
    that passes is kept; a=0 is the plain crossover's design itself."""
    from dataclasses import replace
    from . import design3 as D3
    log = log or (lambda m: print(m, file=sys.stderr))
    t0 = time.time()
    xm, xs, al = D3.stage1(an, p, p3, fc)
    al = {**al, "sub_db": D3.sub_level(an, p, p3, fc, xm, xs, al, log=log)["db"]}
    plain_params = replace(p3, bass_opt=False, bass_opt_cross=False)
    if D.free_threaded() and D.cpu_count() > 1 and an.accelerator is None:
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(design_fn, an, p, plain_params, fc, variants)
            bo = optimise(an, p, p3, fc, al, log)
            plain, plain_info = fut.result()
    else:
        bo = optimise(an, p, p3, fc, al, log)
        plain, plain_info = design_fn(an, p, plain_params, fc, variants)
    prob, x0, xs, J_found = bo["problem"], bo["x0"], bo["theta"], bo["J"]
    plain_ratios = {v: ratio_curves(an, plain[v]["firs"], p) for v in variants}
    fr = plain_ratios[variants[0]]["f"]
    band = (fr >= Opt.worse_band[0]) & (fr <= Opt.worse_band[1])

    def at(a):
        b = _result(prob, x0 + a * (xs - x0), bo["J_plain"], bo["plain_parts"], t0)
        b["x0"], b["alpha"] = x0, a
        return b

    def check(a):
        b = at(a)
        out, info = design_fn(an, p, p3, fc, variants, bass_opt=b)
        fl = Opt.check_floor_db
        worst = None
        for variant in variants:
            rp = plain_ratios[variant]
            ro = ratio_curves(an, out[variant]["firs"], p)
            for ch, _ in CHECK:
                excess = np.where(band, np.maximum(ro[ch], fl) - np.maximum(rp[ch], fl), -np.inf)
                k = int(np.argmax(excess))
                if worst is None or excess[k] > worst["worst_db"]:
                    worst = {"alpha": a, "variant": variant, "worst_db": float(excess[k]), "channel": ch,
                             "at_hz": round(float(fr[k]), 1), "level_db": round(float(ro[ch][k]), 1),
                             "plain_db": round(float(rp[ch][k]), 1)}
        return worst, (b, out, dict(info))

    # only blends that the search's own objective rates better than the plain crossover
    # (a blend of the parameters can pass through a muted or cancelling sub on the way)
    cand = [a for a in Opt.check_alphas if a > 0 and at(a)["J"] < bo["J_plain"]]
    skipped = [a for a in Opt.check_alphas if a > 0 and a not in cand]
    if skipped:
        log("  bass-opt: blends a=" + ", ".join(f"{a:g}" for a in skipped) + " no better than the plain crossover: not built")
    # Whole designs carry local response functions and may already use a worker pool.
    if len(cand) > 1 and D.free_threaded() and an.accelerator is None:
        with ThreadPoolExecutor(max_workers=min(len(cand), D.cpu_count())) as ex:
            res = dict(zip(cand, ex.map(check, cand)))
    else:
        res = {a: check(a) for a in cand}
    # a=0: the plain crossover's design itself (no low-band shaping, no ear step)
    b0 = at(0.0)
    b0["plain"] = True
    res[0.0] = (None, (b0, plain, dict(plain_info)))
    hist = [res[a][0] for a in cand]
    for h in hist:
        log(f"  bass-opt check a={h['alpha']:g}: late re early at most {h['worst_db']:+.1f} dB re the plain "
            f"crossover ({h['variant']}, {h['channel']} {h['at_hz']:g} Hz: {h['plain_db']:+.1f} -> {h['level_db']:+.1f} dB, "
            f"{Opt.worse_band[0]:g}-{Opt.worse_band[1]:g} Hz)")
    ok = [h["alpha"] for h in hist if h["worst_db"] <= Opt.check_tol_db]
    a = max(ok) if ok else 0.0
    log(f"  bass-opt: paths at a={a:g} of the way from the plain crossover's to the ones found")
    bo, out, info = res[a][1]
    info["bass_opt"] = bo
    bo["check"] = hist
    bo["theta_found"], bo["J_found"] = xs, J_found
    bo["plain_design"] = (plain, plain_info)
    bo["time_s"] = time.time() - t0
    return out, info


def ratio_curves(an, firs, p):
    """Late (100-400 ms, noise taken out, 1/24 oct) re early (to 60 ms, 1/3 oct) energy per
    channel and for L+R, power average over the positions (ringing._spectra), dB on "f"."""
    from . import design3 as D3
    from . import ringing
    Dn = int(round(p.delay_ms * FS / 1e3))
    irs = {ch: [D3.combined_ir(q, ch, firs, Dn) for q in an.positions] for ch in D3.MAINS}
    irs["L+R"] = [a + b for a, b in zip(irs["L"], irs["R"])]
    arr = {ch: [q.arrival[ch] for q in an.positions] for ch in D3.MAINS}
    arr["L+R"] = [min(a, b) for a, b in zip(arr["L"], arr["R"])]
    fgr = D.grid(15.0, 320.0, 96)
    out = {"f": fgr, "_irs": irs, "_arr": arr}
    for ch in irs:
        E, T = ringing._spectra(irs[ch], arr[ch], an.weights, fgr)
        out[ch] = D.pdb(D.smooth_log(fgr, T, Opt.smooth_late)) - D.pdb(D.smooth_log(fgr, E, Opt.smooth_early))
        out["_late_" + ch] = T
    return out


def ear_phase(an, p, pre, K, shp, log=None, lr_delay=None):
    """After the correction: mono (L+R) reaching both ears at the same level. The two side
    groups (by the L/R arrival difference) differ by 0.57 x their power averages' (1/6 oct)
    at the ears. Levers on one main's whole path: a bell (level; the per-channel correction
    is already made, so it stays) and an all-pass (phase: how L and R add at either side).
    Searched on the real responses (pre x K) for each main, weighed against changing the
    mono average and the channel's own response; kept if it takes ear_min_gain off the ear
    difference (RMS over ear_band). Returns (shapes, info)."""
    from scipy.optimize import differential_evolution as de
    from . import design3 as D3
    log = log or (lambda m: print(m, file=sys.stderr))
    f = an.f
    m = (f >= 60.0) & (f <= 450.0)
    fm = f[m]
    Dn = int(round(p.delay_ms * FS / 1e3))
    pos = an.positions
    dts = np.array([(q.arrival["R"] - q.arrival["L"]) / FS * 1e3 for q in pos])
    side = {"left": dts > Opt.ear_side_ms, "right": dts < -Opt.ear_side_ms}
    if not all(x.any() for x in side.values()):
        return shp, None
    jobs = [(D3.combined_ir(q, ch, pre, Dn), min(q.arrival["L"], q.arrival["R"])) for ch in D3.MAINS for q in pos]
    Y = np.array(D.fdw_many(jobs, fm, accelerator=an.accelerator)).reshape(2, len(pos), len(fm))
    for i, ch in enumerate(D3.MAINS):   # the correction, minimum phase
        Y[i] = Y[i] * 10 ** (K[ch][m] / 20) * np.exp(1j * D.minphase_phase_at(f, K[ch], fm))
        if lr_delay and lr_delay.get(ch):   # --align-lr's delay, applied to the FIRs afterwards
            Y[i] = Y[i] * np.exp(-2j * np.pi * fm * lr_delay[ch] / FS)
    eb = (fm >= Opt.ear_band[0]) & (fm <= Opt.ear_band[1])
    mb = (fm >= 80.0) & (fm <= 400.0)
    w = an.weights / an.weights.sum()
    Ks = _smooth_matrix(fm, fm, 1 / 6)

    def lever(X):                       # X [n, 6]: log2 f0, dB, width oct, log2 f_ap, log2 Q_ap, ap on
        bell = peq(fm, 2 ** X[:, 0], X[:, 1], bell_q(X[:, 2]))      # minimum phase (no pre-ring)
        ap = np.where((X[:, 5] > 0.5)[:, None], allpass(fm, 2 ** X[:, 3], 2 ** X[:, 4]), 1.0)
        return np.abs(bell), bell * ap

    def ev(X, ch):
        bell, G = lever(X)
        YL = Y[0][None] * (G[:, None] if ch == "L" else 1.0)
        YR = Y[1][None] * (G[:, None] if ch == "R" else 1.0)
        M = np.abs(YL + YR) ** 2
        lv = {g: D.pdb(M[:, s_].mean(1) @ Ks.T) for g, s_ in side.items()}
        d = Opt.ear_frac * (lv["right"] - lv["left"])
        am = D.pdb(np.einsum("p,cpf->cf", w, M) @ Ks.T)
        ear = np.mean(d[:, eb] ** 2, axis=1)
        return (ear + Opt.ear_mono_w * np.mean((am - a0)[:, mb] ** 2, axis=1)
                + Opt.ear_own_w * np.mean(D.pdb(bell ** 2)[:, mb] ** 2, axis=1)), np.sqrt(ear)

    a0 = D.pdb(np.einsum("p,pf->f", w, np.abs(Y[0] + Y[1]) ** 2) @ Ks.T)[None]
    none = np.array([[np.log2(200.0), 0.0, 0.5, np.log2(200.0), 0.0, 0.0]])
    _, before = ev(none, "L")
    before = float(before[0])
    bounds = [tuple(np.log2(Opt.ear_f)), Opt.ear_db, (1 / 6, 1.0), tuple(np.log2(Opt.ear_f)), tuple(np.log2(Opt.ear_q)), (0.0, 1.0)]
    best = None
    for ch in D3.MAINS:
        r = de(lambda X: ev(X.T, ch)[0], bounds, vectorized=True, popsize=15, maxiter=150, seed=7, polish=False,
               updating="deferred", init="sobol")
        c, e = ev(r.x[None], ch)
        if best is None or c[0] < best[0]:
            best = (float(c[0]), float(e[0]), ch, r.x)
    c, after, ch, x = best
    info = {"before_db": round(before, 2), "best_db": round(after, 2), "allpass": None, "bell": None}
    desc = (f"{ch}: bell {2 ** x[0]:.0f} Hz {x[1]:+.1f} dB {x[2]:.2f} oct"
            + (f", all-pass {2 ** x[3]:.0f} Hz Q {2 ** x[4]:.2f}" if x[5] > 0.5 else ""))
    if after > (1 - Opt.ear_min_gain) * before:
        log(f"  bass-opt ear balance: {before:.2f} dB RMS at the ears ({Opt.ear_band[0]:g}-{Opt.ear_band[1]:g} Hz); "
            f"the best within the limits ({desc}) only {after:.2f} dB: left as is")
        info["best"] = desc
        return shp, info
    log(f"  bass-opt ear balance: {before:.2f} -> {after:.2f} dB RMS at the ears ({desc})")
    out = ear_wrap(shp, ch, x)
    info.update(after_db=round(after, 2), main=ch, bell={"f_hz": round(2 ** x[0], 1), "gain_db": round(x[1], 2), "width_oct": round(x[2], 3)},
                allpass={"f_hz": round(2 ** x[3], 1), "q": round(2 ** x[4], 2)} if x[5] > 0.5 else None)
    return out, info


def bell_q(width_oct):
    """A peaking section's Q from its bandwidth (oct)."""
    b = 2.0 ** np.asarray(width_oct)
    return np.sqrt(b) / (b - 1)


def ear_wrap(shp, ch, x):
    """The ear step's levers (x: log2 f0, dB, width oct, log2 f_ap, log2 Q_ap, ap on) on
    every path input ch drives (its main, the sub, the other main with the cross terms), so
    the crossover stays complementary: keys are out + in."""
    x = np.array(x, float)

    def wrap(fn):
        def g(fl):
            fl = np.asarray(fl, float)
            b = peq(fl, np.array([2 ** x[0]]), np.array([x[1]]), np.array([bell_q(x[2])]))[0]
            a = allpass(fl, 2 ** x[3], 2 ** x[4])[0] if x[5] > 0.5 else 1.0
            return fn(fl) * b * a
        return g
    return {k: (wrap(fn) if k[1] == ch else fn) for k, fn in shp.items()}


def describe(theta):
    """The chosen per-source parameters, readable."""
    u = _unpack(theta, np)
    out = {}
    for s in SRC:
        x = u[s]
        a = float(x["a"][0])
        out[s] = {"gain_db": round(float(D.pdb(a * a)), 2), "polarity": "inverted" if a < 0 else "normal",
                  "delay_ms": round(float(x["tau"][0]) * 1e3, 3),
                  "peq": [{"f_hz": round(float(x["f"][0, k]), 1), "gain_db": round(float(x["db"][0, k]), 2),
                           "q": round(float(x["q"][0, k]), 2)} for k in range(Opt.n_peq)
                          if abs(float(x["db"][0, k])) >= 0.05]}
    return out


def clamp(f, K, shp, p):
    """The corrections limited so that correction x path stays under peak_cap on every
    filter: one limit for both channels (below the crossover their correction is common)."""
    fl = np.asarray(f, float)
    pk = np.max([D.pdb(np.abs(fn(fl)) ** 2) for fn in shp.values()], axis=0)
    lim = p.peak_cap - pk
    return {ch: np.minimum(K[ch], lim) for ch in K}


def positions_xyz(session_dir, names):
    """Map selected measurement names to their estimated or planned position in cm."""
    import json
    from .server import session

    if not session_dir:
        return {}
    path = os.path.join(session_dir, "session.json")
    try:
        try:
            measurements = session.load(path).measurements
        except FileNotFoundError:
            path = os.path.normpath(session_dir) + ".ui.json"
            with open(path) as fh:
                legacy = json.load(fh)
            data, lines = session.migrate_ui(legacy, os.path.basename(os.path.normpath(session_dir)))
            for line in lines:
                print(line, file=sys.stderr)
            measurements = data["measurements"]
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"Skipping positions from {os.path.basename(path)}: {exc}", file=sys.stderr)
        return {}

    selected = set(names)
    positions = {}
    for measurement in measurements:
        try:
            name = measurement["id"]
            if name in selected:
                position = session.pos_xyz(measurement)
                if position is not None:
                    xyz = tuple(float(position[axis]) for axis in "xyz")
                    if not np.isfinite(xyz).all():
                        raise ValueError("non-finite coordinates")
                    positions[name] = xyz
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            print(f"Skipping a position from {os.path.basename(path)}: {exc}", file=sys.stderr)
    return positions


METRIC_BAND = (20.0, 200.0)
DECAY_F = (48.0, 59.0)


def metrics(an, firs, p, ci=0, pred=None):
    """What the bass is judged by, from the real filters (convolved with every IR). pred:
    design3.predict(an, firs, p, 1/6) if already made."""
    from . import design3 as D3
    from . import ringing
    curves, mono, _ = pred or D3.predict(an, firs, p, 1 / 6)
    f, w = an.f, an.weights
    out = {"band_hz": list(METRIC_BAND)}
    tm = an.t_db + 20 * np.log10(2)
    bands = [METRIC_BAND, (20.0, 80.0), (80.0, 200.0), (150.0, 250.0)]
    for name, c, t in (("L", curves["L"], an.t_db), ("R", curves["R"], an.t_db), ("L+R", mono, tm)):
        s = D.band_stats(f, c, t, w, bands, ci)
        out[name] = {f"{int(b['band'][0])}-{int(b['band'][1])}": {
            "dev_pos_db": round(b["dev_pos_db"], 2), "dev_avg_db": round(b["dev_avg_db"], 2),
            "spread_db": round(b["spread_db"], 2)} for b in s}
    # decay: late (100-400 ms) re early (to 60 ms) energy, and T20, at the long modes
    rc = ratio_curves(an, firs, p)
    irs, arr, fgr = rc["_irs"], rc["_arr"], rc["f"]
    out["decay"] = {}
    out["ratio_curve"] = {"f": fgr}
    for ch in irs:
        T = rc["_late_" + ch]
        r = rc[ch]
        out["ratio_curve"][ch] = r
        d = {}
        for f0 in DECAY_F:
            d[f"{f0:g}"] = {"late_re_early_db": round(float(np.interp(f0, fgr, r)), 2)}
            for key, o in (("t20_s", 1 / 12), ("t20_24_s", 1 / 24)):   # T20 median, 1/12 and 1/24 oct bands
                bw = f0 * (2 ** (o / 2) - 2 ** (-o / 2))
                d[f"{f0:g}"][key] = round(float(np.nanmedian([ringing._t20(y, t0, f0 - bw / 2, f0 + bw / 2)
                                                              for y, t0 in zip(irs[ch], arr[ch])])), 2)
        m = (fgr >= METRIC_BAND[0]) & (fgr <= METRIC_BAND[1])
        d["band_median_late_re_early_db"] = round(float(np.median(r[m])), 2)
        tl = D.pdb(D.smooth_log(fgr, T, 1 / 24)) - np.interp(fgr, f, an.t_db)
        for f0 in DECAY_F:
            d[f"{f0:g}"]["late_re_target_db"] = round(float(np.interp(f0, fgr, tl)), 2)
        out["decay"][ch] = d
    out["max_boost_db"] = round(max(D.fir_peak_db(h) for h in firs.values()), 2)
    out["filters_peak_db"] = {k: round(D.fir_peak_db(h), 2) for k, h in firs.items()}
    # Mono L/R balance across spots left and right of the listening position.
    names = [q.name for q in an.positions]
    xyz = positions_xyz(getattr(an, "session_dir", ""), names)
    left = [k for k, n in enumerate(names) if n in xyz and xyz[n][0] < 0] if xyz else []
    right = [k for k, n in enumerate(names) if n in xyz and xyz[n][0] > 0] if xyz else []
    if left and right:
        pl = D.pdb(np.mean(10 ** (mono[left] / 10), 0))
        pr = D.pdb(np.mean(10 ** (mono[right] / 10), 0))
        d = pr - pl
        eb = {"positions": {"left": len(left), "right": len(right)}, "curve": d}
        for lo, hi in bands:
            m = (f >= lo) & (f < hi)
            eb[f"{int(lo)}-{int(hi)}"] = {"mean_db": round(float(np.mean(d[m])), 2),
                                          "rms_db": round(float(np.sqrt(np.mean(d[m] ** 2))), 2),
                                          "max_abs_db": round(float(np.max(np.abs(d[m]))), 2)}
        out["ear_balance_right_minus_left"] = eb
    out["_curves"] = {"L": curves["L"], "R": curves["R"], "L+R": mono}
    return out


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if not k.startswith("_") and k not in ("curve", "ratio_curve")}
    return x


def report(rep, design_json, an, p, p3, fc, designs, info, variants, plots=True, preds=None):
    """The plain crossover (same flags) against --bass-opt: metrics into design.json
    ("bass_opt"), a section in report.md, plots 06-08."""
    import json
    from dataclasses import replace
    from . import design3 as D3
    v = variants[0]
    names = [q.name for q in an.positions]
    ci = names.index("p01") if "p01" in names else 0
    bo = info["bass_opt"]
    if bo.get("plain_design") and v in bo["plain_design"][0]:
        ref, ref_info = bo["plain_design"]
    else:
        print("bass-opt: the plain crossover at the same settings, for comparison ...", file=sys.stderr)
        ref, ref_info = D3.design(an, p, replace(p3, bass_opt=False, bass_opt_cross=False), fc, [v])
    m0 = metrics(an, ref[v]["firs"], p, ci)
    m1 = metrics(an, designs[v]["firs"], p, ci, (preds or {}).get(v))
    params = describe(bo["theta"])
    al = ref_info["align"]
    js = {"variant": v, "cross": bo["cross"], "mains_low_limit_hz": {k: round(x, 1) for k, x in bo["f_lo_main"].items()},
          "objective": {"plain": round(bo["J_plain"], 3), "bass_opt": round(bo["J"], 3),
                        "found": round(bo["J_found"], 3)},
          "search_s": round(bo["time_s"], 1), "params": params, "theta": [float(x) for x in bo["theta"]],
          "plain_alignment": {"tau_ms": round(al["tau_s"] * 1e3, 3), "sign": al["sign"]},
          "check": bo.get("check"), "alpha": bo.get("alpha"), "ear_phase": bo.get("ear"),
          "theta_found": [float(x) for x in bo.get("theta_found", bo["theta"])],
          "plain": _clean(m0), "bass_opt": _clean(m1)}
    with open(design_json) as fh:
        dj = json.load(fh)
    dj["bass_opt"] = js
    with open(design_json, "w") as fh:
        json.dump(dj, fh, indent=1)
    L = ["", "## Joint bass optimisation (--bass-opt" + (" --bass-opt-cross" if bo["cross"] else "") + ")\n",
         f"Compared with the plain crossover + alignment at the same settings (`{v}`; LR{p3.xo_order} at {fc:g} Hz, "
         f"sub {al['tau_s'] * 1e3:+.2f} ms {'inverted' if al['sign'] < 0 else 'normal'}). "
         f"Objective {bo['J_plain']:.1f} -> {bo['J']:.1f}; search and checks {bo['time_s']:.0f} s. Mains' low limits "
         f"L {bo['f_lo_main']['L']:.0f} Hz, R {bo['f_lo_main']['R']:.0f} Hz (their low-band paths high-passed there).\n",
         "Checked against the plain crossover, the whole design (late re early, " + f"{Opt.worse_band[0]:g}-"
         f"{Opt.worse_band[1]:g} Hz, at most {Opt.check_tol_db:g} dB worse), the paths blended from the plain "
         "crossover's (a=0) to the ones found (a=1): " + "; ".join(
             f"a={h['alpha']:g}: {h['worst_db']:+.1f} dB ({h['variant']}, {h['channel']} {h['at_hz']:g} Hz)" for h in (bo.get("check") or []))
         + f"; kept a={bo.get('alpha', 1.0):g}.\n",
         "Ear balance (mono at the ears, after the correction, " + f"{Opt.ear_band[0]:g}-{Opt.ear_band[1]:g} Hz RMS): " + (
             ("not run (the plain crossover's design kept)" if bo.get("plain") else "not measured") if not bo.get("ear") else
             f"{bo['ear']['before_db']:.2f} dB; best within the limits {bo['ear']['best_db']:.2f} dB ({bo['ear'].get('best', '')}): left as is"
             if "after_db" not in bo["ear"] else
             f"{bo['ear']['before_db']:.2f} -> {bo['ear']['after_db']:.2f} dB: on {bo['ear']['main']}, bell {bo['ear']['bell']}, "
             f"all-pass {bo['ear']['allpass']}") + ".\n",
         "| | plain | bass-opt |", "|---|---|---|"]
    for ch in ("L", "R", "L+R"):
        for b in ("20-200", "20-80", "80-200"):
            a0, a1 = m0[ch][b], m1[ch][b]
            L.append(f"| {ch} {b} Hz: deviation, every position (dB) | {a0['dev_pos_db']:.2f} | {a1['dev_pos_db']:.2f} |")
            L.append(f"| {ch} {b} Hz: spread over positions (dB) | {a0['spread_db']:.2f} | {a1['spread_db']:.2f} |")
    for ch in ("L", "R", "L+R"):
        for f0 in DECAY_F:
            a0, a1 = m0["decay"][ch][f"{f0:g}"], m1["decay"][ch][f"{f0:g}"]
            L.append(f"| {ch} {f0:g} Hz: late (100-400 ms) re early (1/3 oct) (dB) | {a0['late_re_early_db']:+.1f} | {a1['late_re_early_db']:+.1f} |")
            L.append(f"| {ch} {f0:g} Hz: late (100-400 ms) re the target, bass-opt - plain (dB) | | "
                     f"{a1['late_re_target_db'] - a0['late_re_target_db']:+.1f} |")
            L.append(f"| {ch} {f0:g} Hz: T20 median, 1/12 / 1/24 oct band (s) | {a0['t20_s']:.2f} / {a0['t20_24_s']:.2f} | "
                     f"{a1['t20_s']:.2f} / {a1['t20_24_s']:.2f} |")
    fr_ = m0["ratio_curve"]["f"]
    mb = (fr_ >= 40.0) & (fr_ <= 150.0)
    for ch in ("L", "R", "L+R"):
        d = m1["ratio_curve"][ch] - m0["ratio_curve"][ch]
        i = int(np.argmax(np.where(mb, d, -np.inf)))
        L.append(f"| {ch}: late re early, worst bass-opt - plain in 40-150 Hz (dB) | | {d[i]:+.1f} at {fr_[i]:.0f} Hz |")
    if "ear_balance_right_minus_left" in m0:
        for b in ("20-200", "20-80", "80-200", "150-250"):
            a0, a1 = m0["ear_balance_right_minus_left"][b], m1["ear_balance_right_minus_left"][b]
            L.append(f"| L+R {b} Hz: x=+15 re x=-15 cm, mean / RMS (dB) | {a0['mean_db']:+.2f} / {a0['rms_db']:.2f} | "
                     f"{a1['mean_db']:+.2f} / {a1['rms_db']:.2f} |")
    L.append(f"| filters' max gain (dB) | {m0['max_boost_db']:+.2f} | {m1['max_boost_db']:+.2f} |")
    L.append("\nPer-source low-band paths (b_s; the mains' also high-passed at their limit):\n")
    L.append("| source | gain (dB) | polarity | delay (ms re bulk) | PEQs (Hz, dB, Q) |\n|---|---|---|---|---|")
    for s, x in params.items():
        L.append(f"| {s} | {x['gain_db']:+.1f} | {x['polarity']} | {x['delay_ms']:+.2f} | "
                 + ", ".join(f"{q['f_hz']:g}/{q['gain_db']:+.1f}/{q['q']:g}" for q in x["peq"]) + " |")
    L.append("")
    with open(os.path.join(rep, "report.md"), "a") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L), file=sys.stderr)
    if plots:
        _plots(rep, an, p, fc, m0, m1, bo, designs[v]["firs"], ref[v]["firs"], ci)
    return js


def _plots(rep, an, p, fc, m0, m1, bo, firs, firs0, ci):
    from .design_run import _fmt_axis, _plt
    plt, FF = _plt()
    f, t, w = an.f, an.t_db, an.weights
    # 06: every position, low band, plain vs bass-opt
    fig, ax = plt.subplots(3, 2, figsize=(15, 13), sharex=True, sharey="row")
    for r, ch in enumerate(("L", "R", "L+R")):
        tt = t + (20 * np.log10(2) if ch == "L+R" else 0)
        for c, (m, lab) in enumerate(((m0, "plain crossover"), (m1, "bass-opt"))):
            a = ax[r, c]
            cur = m["_curves"][ch]
            for k, y in enumerate(cur):
                a.plot(f, y, color="C0" if c == 0 else "C3", lw=1.6 if k == ci else 0.5, alpha=1 if k == ci else 0.5)
            a.plot(f, D.pdb(np.sum(w[:, None] * 10 ** (cur / 10), 0) / w.sum()), "k", lw=2, label="weighted average")
            a.plot(f, tt, "k--", lw=1, label="target")
            s = m[ch]["20-200"]
            a.set_title(f"{ch}, {lab}: 20-200 Hz deviation {s['dev_pos_db']:.2f} dB, spread {s['spread_db']:.2f} dB")
            a.axvline(fc, color="orange", ls=":")
            m_ = (f > 15) & (f < 300)
            a.set_ylim(np.min(tt[m_]) - 25, np.max(tt[m_]) + 12)
            a.legend(fontsize=8)
            _fmt_axis(a, 15, 300, FF)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "06-bassopt-positions.png"), dpi=90)
    plt.close(fig)
    # 07: decay (late re early) and the ear-side balance
    fig, ax = plt.subplots(2, 1, figsize=(13, 10))
    fr = m0["ratio_curve"]["f"]
    for k, ch in enumerate(("L", "R", "L+R")):
        ax[0].plot(fr, m0["ratio_curve"][ch], color=f"C{k}", ls="--", lw=1, label=f"{ch} plain")
        ax[0].plot(fr, m1["ratio_curve"][ch], color=f"C{k}", lw=1.6, label=f"{ch} bass-opt")
    for f0 in DECAY_F:
        ax[0].axvline(f0, color="grey", ls=":")
    ax[0].set_title("Decay: energy 100-400 ms after the arrival (1/24 oct) re the first 60 ms (1/3 oct), weighted over positions")
    ax[0].set_ylabel("dB")
    ax[0].legend(fontsize=8, ncol=3)
    _fmt_axis(ax[0], 15, 300, FF)
    if "ear_balance_right_minus_left" in m0:
        ax[1].plot(f, m0["ear_balance_right_minus_left"]["curve"], "C0--", label="plain")
        ax[1].plot(f, m1["ear_balance_right_minus_left"]["curve"], "C3", label="bass-opt")
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].set_ylim(-8, 8)
        ax[1].set_title("L+R (mono): the x = +15 cm spots re the x = -15 cm spots (power average each, 1/6 oct)")
        ax[1].set_ylabel("dB")
        ax[1].legend(fontsize=8)
    _fmt_axis(ax[1], 15, 300, FF)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "07-bassopt-decay.png"), dpi=90)
    plt.close(fig)
    # 08: the paths and the filters
    fig, ax = plt.subplots(2, 1, figsize=(13, 10))
    fl = D.grid(10.0, 1000.0, 96)
    cols = {"LL": "C0", "RR": "C3", "SL": "C2", "SR": "C8", "LR": "C4", "RL": "C5"}
    for k, fn in bo["shapes"].items():
        ax[0].plot(fl, D.pdb(np.abs(fn(fl)) ** 2), color=cols[k], lw=1.4, label=f"path F_{k} (before the correction)")
    ax[0].set_ylim(-40, 10)
    ax[0].set_title("Low-band paths chosen (magnitude)")
    ax[0].legend(fontsize=8)
    _fmt_axis(ax[0], 10, 1000, FF)
    for k, h in firs.items():
        fr2, H = D.fir_response(h, 1 << 18)
        ax[1].plot(fr2[1:], D.pdb(np.abs(H[1:]) ** 2), color=cols[k], lw=1.3, label=f"bass-opt F_{k}")
    for k, h in firs0.items():
        fr2, H = D.fir_response(h, 1 << 18)
        ax[1].plot(fr2[1:], D.pdb(np.abs(H[1:]) ** 2), color=cols[k], lw=0.8, ls="--", label=f"plain F_{k}")
    ax[1].set_ylim(-40, 10)
    ax[1].set_title("Filters (with the correction)")
    ax[1].legend(fontsize=7, ncol=2)
    _fmt_axis(ax[1], 10, 1000, FF)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "08-bassopt-filters.png"), dpi=90)
    plt.close(fig)
