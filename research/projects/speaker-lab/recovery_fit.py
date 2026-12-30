"""Experimental constrained readout. Never writes a fitted profile."""
import json

import numpy as np

import coupled_fit as F
import physical
from coupled_history import HERE, PROFILE
from distill import RATE, relative

INDEX = F.AMP_FEATURES + 5  # sixth voltage term, i times the prior 4 s power
PROBES = ((48, 1110, .18, 1.2), (72, 2510, .33, 2.4), (94, 4070, .47, 4.8))


def prior(c):
    return -physical.COPPER*c["re_ohm"]**2*physical.COOLING_TIME/physical.HEAT_CAPACITY*c["heat"]


def check_mapping(profile):
    """Check sign, units, state timing and column index against the heat-only tier."""
    c = profile["config"]
    x = .24*np.sin(2*np.pi*83*np.arange(16000)/RATE)
    v = F._drive_voltage(x, profile["fir"], c)
    thermal = c | dict.fromkeys(physical.MECHANISMS, 0.) | {"heat": c["heat"]}
    heated = physical.render(v, thermal, "behavioral")[0]
    linear = physical.render(v, thermal, "linear")[0]
    ch, _, basis = next(F._matrix(x, profile["fir"], c))
    diff = heated-linear
    if ch != "woofer" or not np.any(diff):
        raise ValueError("Missing heated woofer control")
    error = np.linalg.norm(diff-basis[:, INDEX]*prior(c))/np.linalg.norm(diff)
    if not error < 1e-7:
        raise ValueError(f"Heat coefficient check failed: {error}")
    return float(error)


def constrained(gram, rhs, penalty, fixed):
    free = np.arange(len(rhs)) != INDEX
    partial = rhs[free] - gram[free, INDEX]*fixed
    w = np.zeros_like(rhs)
    w[INDEX] = fixed
    w[free] = F._ridge(gram[np.ix_(free, free)], partial, penalty)
    return w


def refit(profile):
    """Only the residual woofer weights change. Reuse the original split."""
    c, fir, peak = profile["config"], profile["fir"], profile["peak"]
    g = rhs = 0.
    for x in F._probes(peak):
        y = F._teacher(x, c)["woofer"]
        _, base, a = next(F._matrix(x, fir, c))
        g += a.T @ a / (y @ y)
        rhs += a.T @ (y-base) / (y @ y)
    # Detect teacher or feature drift relative to the frozen experiment.
    free = F._ridge(g, rhs, profile["validation"]["woofer"]["ridge"])
    np.testing.assert_allclose(free, profile["weights"]["woofer"], rtol=1e-5, atol=1e-8)
    choices = [constrained(g, rhs, penalty, prior(c)) for penalty in F.RIDGES]
    validation = []
    for x in F._probes(peak, validation=True):
        y = F._teacher(x, c)["woofer"]
        _, base, a = next(F._matrix(x, fir, c))
        validation.append([relative(y-base-a@w, y) for w in choices])
    mean = np.mean(validation, axis=0)
    best = int(mean.argmin())
    candidate = profile | {"weights": profile["weights"] | {"woofer": choices[best].tolist()}}
    return candidate, {"ridge": F.RIDGES[best], "validation_db": float(mean[best])}


def stimulus(bass, carrier, level, duration):
    end = .3+duration
    t = np.arange(round((end+2.1)*RATE))/RATE
    gate = np.clip(np.minimum(t-.3, end-t)/.01, 0, 1)
    x = gate*np.sin(2*np.pi*bass*t) + .07*np.sin(2*np.pi*carrier*t+.33)
    return x*(level/np.max(abs(x)))


def metrics(y, p, bass, carrier, duration):
    e = p-y
    end = round((.3+duration)*RATE)
    recovery = slice(end+RATE//5, end+2*RATE)
    steady = slice(end-RATE-RATE//10, end-RATE//10)
    bins = [carrier+i*bass for i in (-2, -1, 1, 2)]
    return dict(whole_db=relative(e, y), recovery_db=relative(e[recovery], y[recovery]),
                sideband_dbc=relative(np.fft.rfft(e[steady])[bins], np.fft.rfft(y[steady])[[carrier]]))


def experiment():
    profile = F.load(PROFILE)
    c = profile["config"]
    if c["amp"] != "set" or c["heat"] != 1 or not c["vented"]:
        raise ValueError("Expected the original vented SET profile")
    mapping = check_mapping(profile)
    fixed, selection = refit(profile)
    rows = []
    for bass, carrier, level, duration in PROBES:
        x = stimulus(bass, carrier, level, duration)
        teacher = F._teacher(x, c)
        predictions = {"off": tuple(F._filter(x, profile["fir"][ch]) for ch in F.OUTPUTS),
                       "free": F.predict(profile, x, c), "prior": F.predict(fixed, x, c)}
        row = dict(bass_hz=bass, carrier_hz=carrier, peak=level, burst_s=duration)
        for ch in ("woofer", "sum"):
            y = teacher["woofer"] if ch == "woofer" else teacher["woofer"]+teacher["tweeter"]
            row[ch] = {key: metrics(y, pair[0] if ch == "woofer" else sum(pair), bass, carrier, duration)
                       for key, pair in predictions.items()}
        rows.append(row)
    return dict(profile_sha256=F.profile_id(profile), free_coefficient=profile["weights"]["woofer"][INDEX],
                prior_coefficient=prior(c), mapping_relative_error=mapping, selection=selection, cases=rows)


if __name__ == "__main__":
    result = experiment()
    (HERE/"results/recovery-fit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))
