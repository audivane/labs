"""Capture and compare the numeric results of finished offline designs."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import design as D
from .design_run import MONO_GAIN_DB, PLOT_SMOOTH, wavg_db

SCHEMA = 1


def load_json(path):
    with path.open() as fh:
        return json.load(fh)


def _finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    return value


def measurement_hash(session, paths):
    """Hash the named measurement pairs without including the session path or file times."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        for suffix in (".json", ".npz"):
            name = Path(path).with_suffix(suffix).as_posix()
            digest.update(name.encode() + b"\0")
            with (session / name).open("rb") as fh:
                digest.update(hashlib.file_digest(fh, "sha256").digest())
    return digest.hexdigest()


def channel_metrics(f, curves, target, weights, centre):
    bands = [(lo, hi) for lo, hi in D.BANDS if np.any((f >= lo) & (f < hi))]
    stats = D.band_stats(f, curves, target, weights, bands, centre)
    bass = (f >= 30) & (f < 90)
    return {
        "bands_hz": {f"{lo}-{hi}": {k: row[k] for k in ("dev_avg_db", "dev_centre_db", "spread_db")}
                     for (lo, hi), row in zip(bands, stats)},
        "median_30_90_db": float(np.median(wavg_db(curves, weights)[bass] - target[bass])) if bass.any() else None,
    }


def variant_metrics(output, report, predicted, centre):
    f, target, weights = (predicted[k] for k in ("f", "target", "weights"))
    variants = {}
    for variant in report["variants"]:
        channels = {}
        for channel, suffix, offset in (("L", "L", 0), ("R", "R", 0), ("L+R", "mono", MONO_GAIN_DB)):
            key = f"{variant}_{suffix}"
            if channel != "L+R" or key in predicted:
                channels[channel] = channel_metrics(f, predicted[key], target + offset, weights, centre)
        bundle = report.get("bundles", {}).get(variant, {})
        warnings = bundle.get("warnings")
        if warnings is None:
            path = output / "bundles" / variant / "bundle.json"
            errors, warnings, _ = D.check_bundle(path, output_headroom_db=report.get("design_inputs", {}).get(
                "output_headroom_db"))
            if errors:
                raise ValueError(f"{path}: {'; '.join(errors)}")
        variants[variant] = {
            "channels": channels,
            "filter_peak_db": {k: meta["peak_db"] for k, meta in report["filters"][variant].items()
                               if isinstance(meta, dict) and "peak_db" in meta},
            "bundle_warnings": sorted(warnings),
        }
    decay = (report.get("modal_eq") or {}).get("decay")
    if decay:
        variants[decay["variant"]]["modal_t20_s"] = {
            state: {channel: dict(zip(map(str, decay["f_hz"]), values)) for channel, values in channels.items()}
            for state, channels in decay["t20_s"].items()
        }
    return variants


def capture(output, session=None, centre=None):
    report = load_json(output / "report" / "design.json")
    inputs = report.get("design_inputs", {})
    source_session = (output / report["session"]).resolve()
    session = session if session is not None else source_session
    crossover = report.get("crossover")
    bass_opt = report.get("bass_opt")
    level = report.get("sub_level")
    alignment = report.get("sub_alignment")
    paths = inputs.get("measurement_paths")
    alpha = bass_opt.get("alpha") if bass_opt else None
    if alignment:
        alignment = {k: alignment[k] for k in ("tau_ms", "sign")}
        if alpha is not None and alpha > 0:
            sub = bass_opt["params"]["S"]
            alignment.update(tau_ms=sub["delay_ms"], sign=-1 if sub["polarity"] == "inverted" else 1)
    with np.load(output / "report" / "predicted.npz") as predicted:
        smooth = float(predicted["smooth_oct"]) if "smooth_oct" in predicted else PLOT_SMOOTH
        if not math.isclose(smooth, PLOT_SMOOTH):
            raise ValueError(f"expected 1/6-octave predictions, found {smooth:g} octaves")
        names = predicted["positions"].tolist()
        weights = predicted["weights"]
        if centre is None:
            weighted = [name for name, weight in zip(names, weights) if weight != 1.0]
            centre = inputs.get("centre") or (weighted[0] if len(weighted) == 1 else
                                             ("p01" if "p01" in names else names[0]))
        if centre not in names:
            raise ValueError(f"centre position {centre!r} is absent from predictions")
        variants = variant_metrics(output, report, predicted, names.index(centre))
        mic_cal = D.cal_id((predicted["cal_f"], predicted["cal_db"])) if "cal_f" in predicted else None

    if paths is None:
        paths = [name + ".json" for name in names]
    return {
        "schema": SCHEMA,
        "roomcal": report["roomcal"],
        "inputs": {
            "session_id": source_session.name,
            "measurements_sha256": measurement_hash(session, paths),
            "params": report["params"],
            "params3": report["params3"],
            "centre": centre,
            "weights": dict(zip(names, weights.tolist())),
            "position_order": names,
            "variants": list(variants),
            "mic_cal": mic_cal,
            "xo_hz": inputs.get("xo_hz", crossover["fc_hz"] if crossover and
                                crossover["chosen_from"] == "given (--xo-hz)" else None),
            "bass_opt_tol_db": inputs.get("bass_opt_tol_db"),
            "output_headroom_db": inputs.get("output_headroom_db"),
            "sub_inputs": inputs.get("sub_inputs"),
            "cuda": inputs.get("cuda"),
        },
        "metrics": {
            "variants": variants,
            "crossover": {k: crossover[k] for k in ("fc_hz", "order")} if crossover else None,
            "sub_alignment": alignment,
            "sub_level": {"chosen_db": level.get("chosen_db", level["db"]), "used_db": level["db"],
                          **({"amplifier_gain_db": level["amplifier_gain_db"]} if "amplifier_gain_db" in level else {})}
                         if level else None,
            "low_limits_hz": {"system": report["usable_low_hz"],
                              **(bass_opt.get("mains_low_limit_hz", {}) if bass_opt else {})},
            **({"response_regressions": report["response_regressions"]} if "response_regressions" in report else {}),
            # Older dip reports can contain Infinity for positions with no supporting dip.
            **({"crossover_dip": _finite_json(report["crossover_dip"])} if "crossover_dip" in report else {}),
            **({"decay_regressions": report["decay_regressions"]} if "decay_regressions" in report else {}),
            "bass_opt": {"objective": bass_opt["objective"], "alpha": alpha,
                         "accepted": alpha > 0 if alpha is not None else None} if bass_opt else None,
        },
    }


def leaves(data, prefix=""):
    if not isinstance(data, dict) or not data:
        return {prefix: data}
    out = {}
    for key, value in data.items():
        path = f"{prefix}/{key}" if prefix else key
        out.update(leaves(value, path))
    return out


MISSING = object()


def changed(before, after):
    a, b = leaves(before), leaves(after)
    for key in sorted(a.keys() | b.keys()):
        old, new = a.get(key, MISSING), b.get(key, MISSING)
        if old != new or isinstance(old, bool) != isinstance(new, bool):
            yield key, old, new


def display(value):
    if value is MISSING:
        return "(missing)"
    if isinstance(value, float):
        return format(value, ".12g")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def tolerance(key):
    # Both baseline runs agreed on every captured metric. Allow only floating-point
    # noise in the unrounded band calculations; the report values are already rounded.
    return 1e-6 if "/channels/" in key else 0.0


def compare(before, after, overrides=None, out=None):
    """Print input changes first, then changed metrics. Return 1 for a regression."""
    if before.get("schema") != SCHEMA or after.get("schema") != SCHEMA:
        raise ValueError(f"expected two schema {SCHEMA} snapshots")
    out = out if out is not None else sys.stdout
    overrides = overrides or {}
    known = {key for snap in (before, after) for key, value in leaves(snap["metrics"]).items() if numeric(value)}
    for key in overrides:
        if key not in known:
            raise ValueError(f"unknown numeric metric {key!r}")
    inputs = list(changed(before["inputs"], after["inputs"]))
    print("Inputs", file=out)
    if before["roomcal"] != after["roomcal"]:
        print(f"  roomcal revision: {before['roomcal']} -> {after['roomcal']}", file=out)
    for key, old, new in inputs:
        print(f"  {key}: {display(old)} -> {display(new)}", file=out)
    if not inputs:
        print("  Design inputs match.", file=out)
    print("\nMetric | Before | After | Delta | Relative | Abs tolerance | Result", file=out)
    failed = bool(inputs)
    metrics = list(changed(before["metrics"], after["metrics"]))
    if not metrics:
        print("No metric changes.", file=out)
    for key, old, new in metrics:
        delta_text, relative, limit_text = "-", "-", "-"
        if numeric(old) and numeric(new):
            delta = new - old
            limit = overrides.get(key, tolerance(key))
            exceeds = abs(delta) > limit
            delta_text = f"{delta:+.6g}"
            relative = f"{100 * delta / abs(old):+.4g}%" if old else "-"
            limit_text = f"{limit:g}"
        else:
            exceeds = True
        failed |= exceeds
        result = "changed" if exceeds else "within tolerance"
        print(f"{key} | {display(old)} | {display(new)} | {delta_text} | {relative} | {limit_text} | {result}",
              file=out)
    return int(failed)


def parse_tolerance(text):
    try:
        key, raw = text.rsplit("=", 1)
        limit = float(raw)
        if not key or not math.isfinite(limit) or limit < 0:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected METRIC=NONNEGATIVE_NUMBER") from exc
    return key, limit


def run_create(a):
    try:
        snapshot = capture(a.design, a.session, a.centre)
        data = json.dumps(snapshot, indent=2, allow_nan=False) + "\n"
        a.out.write_text(data, encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"snapshot: {exc}") from exc


def run_compare(a):
    try:
        status = compare(load_json(a.before), load_json(a.after), dict(a.tolerance))
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"snapshot compare: {exc}") from exc
    if status:
        raise SystemExit(status)
