"""Read saved design reports and matching verification without changing the session."""
import copy
import json
import math
import re
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ..design_run import MONO_GAIN_DB
from . import app as A
from . import session as S

BASELINE = "no calibration"
CHANNELS = {"L": "L", "R": "R", "L+R": "mono"}
UNREADABLE = (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError,
              OverflowError, EOFError, BadZipFile)


def _file(root, rel):
    path = root / rel
    if not path.is_file() or path.resolve() != path:
        raise ValueError("missing or redirected report file")
    return path


def _snapshot(app, ids):
    with app.lock:
        session = app._need_session()
        records = []
        for did in ids:
            _, d = app._design(did)
            if d["status"] != "done" or d["dir"] != f"designs/{did}":
                raise A.bad(f"{did} is not a finished session design")
            runs = {}
            for variant in d["variants"]:
                if not re.fullmatch(r"[a-zA-Z0-9_-]+", variant):
                    raise A.bad(f"invalid variant in {did}")
                key = {"design": did, "variant": variant}
                runs[variant] = {m["verify"]["of"]: m["file"] for m in session.verify_runs(key)}
            records.append((copy.deepcopy(d), runs))
        return Path(app.dir), session.name, records, copy.deepcopy(session.d.get("verify"))


def read(app, designs):
    ids = list(dict.fromkeys(designs.split(",")))
    if not all(re.fullmatch(r"d[0-9]+", did) for did in ids):
        raise A.bad("designs: comma-separated session design IDs")
    parent, name, records, plan = _snapshot(app, ids)
    root = parent.resolve() / name
    if not S.valid_name(name) or root.is_symlink():
        raise A.bad("invalid session directory")
    warnings, results = [], []
    first = records[0][0]
    if any(set(d["positions"]) != set(first["positions"]) or d["centre"] != first["centre"]
           for d, _ in records):
        warnings.append("Designs use different positions or centres. Compare coverage before comparing errors.")
    reference = None
    for d, runs in records:
        result = {k: d[k] for k in ("id", "centre", "positions")}
        if "target_csv" in d:
            result["target_csv"] = d["target_csv"]
        result.update(warnings=list(d.get("warnings", [])), variants=[])
        results.append(result)
        try:
            grid = _report(root, result, d["variants"], runs, plan)
        except UNREADABLE:
            result["warnings"].append("Missing, invalid or mismatched design report. Comparison is incomplete.")
            continue
        if reference is None:
            reference = grid
        elif any(not np.array_equal(x, y) for x, y in zip(reference, grid)):
            message = "Targets or frequency grids differ. Errors are relative to each design's own target."
            if message not in warnings:
                warnings.append(message)
    return {"warnings": warnings, "designs": results}


def _array(value, shape):
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError("invalid curve")
    return data.astype(float)


def _report(root, result, variants, runs, plan):
    folder = f"designs/{result['id']}/report"
    report = json.loads(_file(root, f"{folder}/design.json").read_text())
    positions, centre = result["positions"], result["centre"]
    if (report["positions"] != positions or centre not in positions or len(set(positions)) != len(positions)
            or report.get("design_inputs", {}).get("centre", centre) != centre):
        raise ValueError("wrong positions")
    prediction = _file(root, f"{folder}/predicted.npz")
    with np.load(prediction, allow_pickle=False) as z:
        if z["positions"].tolist() != positions:
            raise ValueError("wrong prediction positions")
        f = z["f"]
        f = _array(f, (len(f),))
        target = _array(z["target"], f.shape)
        keep = np.flatnonzero((f >= 15) & (f <= 20000))[::4]
        if not keep.size or np.any(np.diff(f) <= 0):
            raise ValueError("invalid frequency grid")
        for variant in [BASELINE, *variants]:
            try:
                if variant != BASELINE and variant not in report.get("variants", variants):
                    raise ValueError("missing variant")
                stats = report["band_stats"][variant]
                row = _variant(z, variant, stats, f, target, positions, centre, keep, result["warnings"])
            except UNREADABLE:
                result["warnings"].append(f"{variant}: missing or invalid prediction or band statistics.")
                continue
            result["variants"].append(row)
            if variant != BASELINE:
                try:
                    row["verify"] = _verify(root, result["id"], variant, runs[variant], plan, positions,
                                            prediction, row)
                except UNREADABLE:
                    result["warnings"].append(f"{variant}: verification is stale, incomplete or mismatched.")
        return f, target


def _variant(z, variant, stats, f, target, positions, centre, keep, warnings):
    prefix = "before" if variant == BASELINE else variant
    curves = {"target": target[keep].tolist()}
    row = {"variant": variant, "bands": [], "f": f[keep].tolist(), "curves": curves}
    for channel, key in CHANNELS.items():
        if channel not in stats or f"{prefix}_{key}" not in z:
            warnings.append(f"{variant}: missing {channel} coverage.")
            continue
        data = _array(z[f"{prefix}_{key}"], (len(positions), len(f)))
        goal = target + MONO_GAIN_DB if key == "mono" else target
        if key == "mono":
            curves["L+R target"] = goal[keep].tolist()
        for pos, values in zip(positions, data):
            curves[f"{pos} {channel}"] = values[keep].tolist()
        for band in stats[channel]:
            lo, hi = band["band"]
            mask = (f >= lo) & (f < hi)
            if not mask.any() or not (0 < lo < hi < math.inf):
                raise ValueError("invalid band")
            errors = data[:, mask] - goal[mask]
            rms = np.sqrt(np.mean(errors ** 2, axis=1))
            worst = float(rms.max())
            if math.isfinite(band["dev_centre_db"]) and not math.isclose(
                    band["dev_centre_db"], rms[positions.index(centre)], abs_tol=1e-5):
                raise ValueError("report does not match predictions")
            values = [band["dev_centre_db"], band["dev_avg_db"], worst]
            row["bands"].append({"label": f"{channel} {lo:g}-{hi:g} Hz",
                                 "centre_db": values[0] if math.isfinite(values[0]) else None,
                                 "average_db": values[1] if math.isfinite(values[1]) else None,
                                 "worst_db": worst if math.isfinite(worst) else None})
            if not all(map(math.isfinite, values)):
                warnings.append(f"{variant}: unavailable {channel} error in {lo:g}-{hi:g} Hz.")
    if not row["bands"]:
        raise ValueError("no bands")
    return row


def _verify(root, did, variant, runs, plan, positions, prediction, row):
    # The active plan must have completed analysis. For earlier plans only
    # the canonical output and still-valid runs survive in the session.
    f = row["f"]
    folder = f"verify/{did}-{variant}"
    rel = f"{folder}/verify.json"
    active = plan and (plan["design"], plan["variant"]) == (did, variant)
    if not (root / rel).exists() and not (active and plan.get("json")) and not runs:
        return None
    if active and plan.get("json") != rel:
        raise ValueError("unanalysed plan")
    path = _file(root, rel)
    saved = json.loads(path.read_text())
    stamp = path.stat().st_mtime_ns
    covered = saved["positions"]
    expected = set(runs).intersection(plan["plan"]) if active else set(runs)
    if (saved["variant"] != variant or not covered or sorted(saved["curves"]) != covered
            or not set(covered) <= expected or (active and set(covered) != expected)
            or stamp < prediction.stat().st_mtime_ns
            or not np.allclose(_array(saved["f"], (len(f),)), f, rtol=0, atol=0.00501)):
        raise ValueError("stale verification")
    curves = {}
    for pos in covered:
        if pos not in positions or not re.fullmatch(r"p[0-9]+", pos) or runs[pos] != f"{folder}/{pos}":
            raise ValueError("unmatched run")
        for ext in (".json", ".npz"):
            if _file(root, runs[pos] + ext).stat().st_mtime_ns > stamp:
                raise ValueError("newer run")
        for channel in CHANNELS:
            key = f"{pos} {channel}"
            if key not in row["curves"]:
                continue
            pair = saved["curves"][pos][channel]
            target = "L+R target" if channel == "L+R" else "target"
            # write_verify_json rounds frequencies and dB to two decimals.
            for field, name in (("predicted", key), ("target", target)):
                values = _array(pair[field], (len(f),))
                if not np.allclose(values, row["curves"][name], rtol=0, atol=0.00501):
                    raise ValueError("wrong prediction")
            curves[key] = _array(pair["measured"], (len(f),)).tolist()
    return {"f": saved["f"], "curves": curves,
            "note": f"Level-matched verification at {len(covered)} of {len(positions)} positions: {', '.join(covered)}."}
