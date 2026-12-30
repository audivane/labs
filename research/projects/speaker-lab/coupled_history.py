"""Cold-to-warm SET challenge for a frozen coupled fit. Offline, no fitting."""
import argparse
import json
from pathlib import Path

import numpy as np

import coupled
import coupled_fit as fit
from distill import RATE, relative

HERE = Path(__file__).resolve().parent
PROFILE = HERE / "set-fit.json"
BASS, PROBE = 60, 1390
START, END, LENGTH = .3, 4.3, 6.4
WINDOWS = {
    "whole": (0, LENGTH),
    "initial_probe": (.1, START),
    "burst": (START, END),
    "warm": (END-.6, END-.1),
    "release": (END, END+.1),
    "recovery": (END+.2, END+2),
    "late_recovery": (END+1.5, END+2),
}


def stimulus():
    t = np.arange(round(LENGTH*RATE)) / RATE
    gate = np.clip(np.minimum(t-START, END-t)/.01, 0, 1)
    return .46*gate*np.sin(2*np.pi*BASS*t) + .02*np.sin(2*np.pi*PROBE*t)


def _pressure(woofer, tweeter):
    # Same 1 m reference and time base, before the two propagation paths diverge.
    return {"woofer": woofer, "tweeter": tweeter, "sum": woofer+tweeter}


def _scores(warm, disabled, quiet, fitted, bounds):
    start, stop = (round(t*RATE) for t in bounds)
    cycles, rem = divmod((stop-start)*PROBE, RATE)
    if rem:
        raise ValueError("Noncoherent probe window")
    osc = np.exp(-2j*np.pi*cycles*np.arange(stop-start)/(stop-start))
    rows = {}
    for key in warm:
        y, off = warm[key][start:stop], disabled[key][start:stop]
        probe_on, probe_off = abs(y @ osc), abs(off @ osc)
        if min(probe_on, probe_off) <= 0:
            raise ValueError("Missing probe")
        row = {"heat_residual_db": relative(y-off, y),
               "probe_on_minus_off_db": float(20*np.log10(probe_on/probe_off))}
        if key != "volts":
            for name, estimate in (("quiet", quiet), ("fitted", fitted)):
                e = estimate[key][start:stop] - y
                row[name+"_db"] = relative(e, y)
        rows[key] = row
    return rows


def compare(path=PROFILE):
    profile = fit.load(path)
    c = profile["config"]
    x = stimulus()
    peak = float(np.max(abs(x)))
    if (c["amp"] != "set" or not c["vented"] or c["heat"] != 1 or not c["crossover_hz"]
            or not peak < .5 or peak > profile["peak"]):
        raise ValueError("Expected a heated vented two-way SET fit covering the drive")
    # Two fresh cold solvers. Never restart at a window boundary.
    on = coupled.render(x, c)
    off = coupled.render(x, c | {"heat": 0.})
    stats = {name: {k: result["stats"][k] for k in (
        "peak_temp_rise_c", "final_temp_rise_c", "max_kcl_a", "solver_rate")}
        for name, result in (("on", on), ("off", off))}
    if (not stats["on"]["peak_temp_rise_c"] > stats["on"]["final_temp_rise_c"] > 0
            or stats["off"]["peak_temp_rise_c"] != 0
            or any(s["max_kcl_a"] >= 1e-6 for s in stats.values())):
        raise ValueError(f"Unexpected thermal or solver state: {stats}")
    warm, disabled = [_pressure(y["woofer"], y["tweeter"]) | {"volts": y["volts"]}
                      for y in (on, off)]
    quiet = _pressure(*(fit._filter(x, profile["fir"][k]) for k in fit.OUTPUTS))
    fitted = _pressure(*fit.predict(profile, x, c))
    windows = {name: _scores(warm, disabled, quiet, fitted, bounds)
               for name, bounds in WINDOWS.items()}
    return dict(profile_sha256=fit.profile_id(profile), sample_rate_hz=RATE, cold_start=True,
                input_peak=peak, profile_peak=profile["peak"], bass_hz=BASS, probe_hz=PROBE,
                gate_s=[START, END], windows_s=WINDOWS, teacher=stats, scores=windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    args = parser.parse_args()
    report = compare(args.profile)
    (HERE / "results/coupled-history.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["teacher"])
    for name, rows in report["scores"].items():
        print(name, rows["sum"])
