"""Cold + warm training for the coupled-fit-1 radiator readout."""
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np

import coupled_fit as F
import lab
from recovery_fit import INDEX, prior, stimulus

RATE = F.RATE
# Bass Hz, pilot Hz, fraction of peak, hot duration in seconds.
TRAIN = ((41, 870, .88, 3.5), (85, 3180, .74, 2.5))
VALIDATE = ((54, 1020, .62, 2.2), (77, 2150, .94, 4.), (103, 3680, .8, 3.))
AMP_80 = F.AMP_FEATURES - 1
COIL_80 = INDEX - 1


def _windows(duration):
    end = round((.3+duration)*RATE)
    return slice(end-RATE-RATE//10, end-RATE//10), slice(end+RATE//5, end+2*RATE)


def _data(peak, validation):
    for x in F._probes(peak, validation):
        yield x, None
    for bass, pilot, fraction, duration in VALIDATE if validation else TRAIN:
        yield stimulus(bass, pilot, peak*fraction, duration), _windows(duration)


def _renders(c, peak, validation, workers):
    """Keep the fit deterministic and retain at most two full trace sets."""
    def render(item):
        x, windows = item
        return x, windows, F._teacher(x, c)

    items = iter(_data(peak, validation))
    if workers == 1:
        yield from map(render, items)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(render, next(items))
        for item in items:
            current, pending = pending, pool.submit(render, item)
            yield current.result()
        yield pending.result()


def _train(c, fir, peak, workers=1):
    gram, rhs = {}, {}
    heat_cross = heat_energy = 0.
    for x, windows, teacher in _renders(c, peak, False, workers):
        for ch, linear, a in F._matrix(x, fir, c):
            y = teacher[ch]
            if windows and ch == "woofer" and c["heat"]:
                # Same source, load and initial state. The difference includes
                # changes in terminal voltage caused by finite source impedance.
                recovery = windows[1]
                off = F._teacher(x, c | {"heat": 0.})
                delta = (y-off[ch])[recovery]
                basis = a[recovery, INDEX]*prior(c)
                heat_cross += basis @ delta
                heat_energy += basis @ basis
            # Give quiet recovery a voice even when pilot error is ~40 dB
            # below the hot error, both measured relative to their own signals.
            parts = ((slice(None), 1.),) if not windows else zip(windows, (1., 1e4))
            for sl, weight in parts:
                ref, features = y[sl], a[sl]
                energy = ref @ ref
                if energy <= 0:
                    raise ValueError(f"Silent teacher output: {ch}")
                gram[ch] = gram.get(ch, 0.) + (features.T @ features)*(weight/energy)
                rhs[ch] = rhs.get(ch, 0.) + (features.T @ (ref-linear[sl]))*(weight/energy)
    scale = float(np.clip(heat_cross/heat_energy, 0., 1.)) if heat_energy else 0.
    return gram, rhs, prior(c)*scale


def _candidates(ch, g, rhs, heat):
    """Quiet fallback, physical term alone, then fixed heat + residual ridge."""
    fixed = np.zeros_like(rhs)
    free = np.ones(len(rhs), dtype=bool)
    free[AMP_80] = False
    if ch == "woofer":
        free[[COIL_80, INDEX]] = False
        fixed[INDEX] = heat
    partial = rhs-g@fixed
    cols = [np.zeros_like(rhs), fixed]
    for low_only in (False, True) if ch == "woofer" else (False,):
        if low_only:
            # Retain bass-squared and motion-dependent terms. Drop broadband
            # x², x³, x*bass, x*P5 and the displacement-independent i² force.
            free[[0, 1, 2, 5, F.AMP_FEATURES+6+4]] = False
        for penalty in F.RIDGES[1:]:
            w = fixed.copy()
            w[free] = F._ridge(g[np.ix_(free, free)], partial[free], penalty)
            cols.append(w)
    return np.column_stack(cols)


def _db(errors, target):
    # Candidate axes follow the time dimension.
    norm = np.linalg.norm(target)
    if not norm:
        raise ValueError("Silent validation reference")
    return 20*np.log10(np.maximum(np.linalg.norm(errors, axis=0)/norm, 1e-15))


def _sum_db(a, b, target):
    """Pairwise errors without a time × woofer × tweeter temporary."""
    energy = target @ target
    if not energy:
        raise ValueError("Silent validation reference")
    aa = np.einsum("ij,ij->j", a, a)[:, None]
    bb = np.einsum("ij,ij->j", b, b)[None, :]
    power = aa + bb + 2*(a.T @ b)
    # Recompute near-cancelling pairs directly, one vector at a time.
    for i, j in zip(*np.nonzero(power <= 1e-8*(aa+bb))):
        e = a[:, i]+b[:, j]
        power[i, j] = e @ e
    return 10*np.log10(np.maximum(power/energy, 1e-30))


def _validate(c, fir, peak, choices, workers):
    """Score radiator combinations jointly so cancellation in the sum counts."""
    scores = {ch: [] for ch in choices}
    recovery = []
    for x, windows, y in _renders(c, peak, True, workers):
        errors = {}
        for ch, linear, a in F._matrix(x, fir, c):
            errors[ch] = (linear-y[ch])[:, None] + a@choices[ch]
            sl = windows[0] if windows else slice(None)
            scores[ch].append(_db(errors[ch][sl], y[ch][sl]))
        if windows:
            sl = windows[1]
            rows = {ch: _db(e[sl], y[ch][sl]) for ch, e in errors.items()}
            if "tweeter" in errors:
                rows["sum"] = _sum_db(errors["woofer"][sl], errors["tweeter"][sl],
                                      y["woofer"][sl]+y["tweeter"][sl])
            recovery.append(rows)
    return {ch: np.mean(rows, axis=0) for ch, rows in scores.items()}, recovery


def _select(scores, recovery):
    cost = scores["woofer"][:, None] + scores.get("tweeter", np.zeros(1))[None, :]
    for row in recovery:
        cost[row["woofer"] > row["woofer"][0], :] = np.inf
        if "sum" in row:
            cost[:, row["tweeter"] > row["tweeter"][0]] = np.inf
            cost[row["sum"] > row["sum"][0, 0]] = np.inf
    i, j = map(int, np.unravel_index(cost.argmin(), cost.shape))
    return {"woofer": i, "tweeter": j, "sum": (i, j)}


def fit(config, *, peak=.5, workers=None):
    """Return a standard coupled-fit-1 profile, including validation diagnostics."""
    c, peak = F._config(config), F._peak(peak)
    limit = lab.recovery_workers()
    if workers is None:
        workers = limit
    if type(workers) is not int or not 1 <= workers <= limit:
        raise ValueError(f"Recovery fit requires 1 to {limit} CPU workers")
    fir, calibration = F._quiet(c, peak)
    gram, rhs, heat = _train(c, fir, peak, workers)
    choices = {ch: _candidates(ch, g, rhs[ch], heat) for ch, g in gram.items()}
    scores, recovery = _validate(c, fir, peak, choices, workers)
    best = _select(scores, recovery)
    weights, validation = {}, {}
    for ch, cols in choices.items():
        i = best[ch]
        weights[ch] = cols[:, i].tolist()
        ridge = F.RIDGES[1:][(i-2) % (len(F.RIDGES)-1)] if i >= 2 else None
        validation[ch] = dict(ridge=ridge, quiet_fallback=i == 0, low_only=i > len(F.RIDGES),
                              quiet_db=float(scores[ch][0]), fitted_db=float(scores[ch][i]))
    guard = [{ch: [float(v.flat[0]), float(v[best[ch]])] for ch, v in row.items()}
             for row in recovery]
    source = dict(lab=F._revision(lab.HERE), dsp=F._revision(lab.ROOT / "dsp"),
                  custom_binary="SPEAKER_AMP" in os.environ)
    return dict(version=F.VERSION, rate=RATE, config=c, peak=peak, source=source,
                validation=validation, calibration=calibration, weights=weights,
                thermal=dict(prior=prior(c), projected=heat, recovery_db=guard),
                fir={ch: h.tolist() for ch, h in fir.items()})
