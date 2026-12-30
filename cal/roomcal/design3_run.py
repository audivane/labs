"""`roomcal design`: on a three-source session (mains L, R on the master, sub S on a
follower) pick the crossover, design, predict, plot, write the report and one calibration
bundle (master + follower part) per variant. A session without a sub target runs the same
design with full-range mains (no crossover, no sub alignment) and a master-only bundle."""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

from . import design as D
from . import design3 as D3
from . import dsp, target
from .design_run import MONO_GAIN_DB, PLOT_SMOOTH, _fmt_axis, _plt, git_version, wavg_db

KEYS = ("LL", "RR", "SL", "SR")


def lr_note(p):
    if not p.lr_equal_from:
        return ""
    if p.lr_keep:
        return f", {100 * p.lr_keep:g} pct of the L/R difference from {p.lr_equal_from:g} Hz"
    if not p.lr_equal_oct:
        return f", identical L/R filters from {p.lr_equal_from:g} Hz"
    return f", L/R same broad level from {p.lr_equal_from:g} Hz"


def prediction_stats(an, curves, mono, centre):
    stats = {ch: D.band_stats(an.f, curves[ch], an.t_db, an.weights, centre=centre) for ch in D3.MAINS}
    stats["L+R"] = D.band_stats(an.f, mono, an.t_db + MONO_GAIN_DB, an.weights, D.BANDS[:5], centre=centre)
    return stats


def response_regressions(summary, threshold_db=1.0):
    """Advisories for final predictions whose band RMS rises against the uncorrected system."""
    before = summary["no calibration"]
    rows = []
    for variant, channels in summary.items():
        if variant == "no calibration":
            continue
        for ch, stats in channels.items():
            for base, final in zip(before[ch], stats, strict=True):
                avg = final["dev_avg_db"] - base["dev_avg_db"]
                seat = final["dev_centre_db"] - base["dev_centre_db"]
                if max(avg, seat) >= threshold_db:
                    lo, hi = final["band"]
                    rows.append({"variant": variant, "channel": ch, "band_hz": [lo, hi],
                                 "average_change_db": round(avg, 3), "seat_change_db": round(seat, 3),
                                 "warning": f"{variant} {ch} has higher predicted RMS error at {lo:g}-{hi:g} Hz "
                                            f"than no correction ({avg:+.1f} dB on average and {seat:+.1f} dB at the seat)."})
    return rows


def follower_peak_db(firs, outputs):
    # Certify the rows as exported, including rounding to 32-bit WAV samples.
    cols = [firs[key].astype(np.float32).astype(float) for key in ("SL", "SR")]
    rows = [cols] if len(outputs) == 1 else [[col] for col in cols]
    return max(float(dsp.db(D.bundle_row_gains(row, D.FS, D3.SUBSONIC_HZ)[0])) for row in rows)


def amplifier_gain_db(designs, info, outputs):
    level = info.get("sub_level")
    if not level or level["given"] or level["db"] <= 0:
        return 0.0
    cap = D.BUNDLE_BOOST_CAP_DB
    limit = cap + D.BUNDLE_BOOST_TOLERANCE_DB
    peak = max(follower_peak_db(d["firs"], outputs) for d in designs.values())
    if peak <= limit:
        return 0.0
    # Use one setting for every variant. Round the trim up to a hundredth of a dB.
    gain = math.ceil((peak - cap) * 100) / 100
    if gain > level["db"]:
        return 0.0
    # Rebuild with the same correction and no level curve to isolate the step's effect.
    if any(follower_peak_db(info["without_sub_level"](v), outputs) > limit for v in designs):
        return 0.0
    return gain


def run_design3(a):
    t_start = time.time()
    shape = {}
    if getattr(a, "target_csv", None) is not None:
        try:
            shape["target_knots"] = target.load(a.target_csv)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--target-csv: {exc}") from exc
    else:
        shape.update(tilt_db_oct=a.tilt, bass_shelf_db=a.bass_shelf,
                     bass_shelf_band=tuple(float(x) for x in a.bass_shelf_band.split(",")))
    p = D.Params(**shape, boost_max=a.boost_max,
                 peak_cap=a.peak_cap, delay_ms=a.delay_ms, taps=a.taps, mono_weight=a.mono_weight,
                 balance=False, hf_trend=a.hf_trend, hf_no_boost_above=a.hf_no_boost_above, hf_balance_from=a.hf_balance_from,
                 notches=tuple((n.split(':')[0], *map(float, n.split(':')[1:])) for n in a.notch),
                 modal_eq=a.modal_eq, modal_band=tuple(float(x) for x in a.modal_band.split(",")),
                 modal_t60=a.modal_t60, modal_max_cut=a.modal_max_cut,
                 ring_cut_db=a.ring_cut, ring_methods=tuple(a.ring_methods.split(',')), ring_tail_frac=a.ring_tail_frac, ring_floor_db=a.ring_floor,
                 ear_balance=tuple(float(x) for x in a.ear_balance.split(',')) if a.ear_balance else (),
                 align_lr=a.align_lr, align_lr_ms=a.align_lr_ms, balance_at=a.balance_at, listener=a.listener,
                 lr_trim_db=a.lr_trim, lr_equal_from=a.lr_equal_from, lr_equal_oct=a.lr_equal_oct, lr_keep=a.lr_keep,
                 direct_balance=tuple(float(x) for x in a.direct_balance.split(',')) if a.direct_balance else ())
    positions = design_positions(a)
    cal_path, cal = design_cal(a)
    if positions and a.centre not in positions:
        raise SystemExit(f"--centre {a.centre} is not one of --positions")
    a.centre = D.position_name(a.centre)        # positions are named by file name (as verify names them)
    sub_inputs = getattr(a, "sub_inputs", None)
    try:
        routing = D3.design_routing(a.session, positions, sub_inputs=sub_inputs)
    except (OSError, ValueError) as e:
        raise SystemExit(str(e)) from e
    has_sub = routing.follower is not None
    if routing.missing_trim:
        print(f"warning: no recorded follower trim for {', '.join(routing.missing_trim)}. "
              f"Using {routing.sub_trim_ms:+g} ms for the bundle", file=sys.stderr)
    if a.balance and has_sub:
        print("--balance: ignored with a sub (the bass below the crossover is mono)", file=sys.stderr)
    elif a.balance:
        p = D.replace(p, balance=True)
    if getattr(a, "bass_opt_tol", None) is not None:
        from . import bassopt
        bassopt.Opt.check_tol_db = float(a.bass_opt_tol)
        bassopt.Opt.check_alphas = (1.0, 0.5, 0.25, 0.1)
    p3 = D3.Params3(xo_order=a.xo_order, bass_opt=getattr(a, "bass_opt", False) or getattr(a, "bass_opt_cross", False),
                    bass_opt_cross=getattr(a, "bass_opt_cross", False), sub_level=getattr(a, "sub_level", None),
                    sub_level_max=getattr(a, "sub_level_max", 6.0), listener_bass=getattr(a, "listener_bass", False), **({"tau_range_ms": tuple(float(x) for x in a.sub_delay_range.split(","))} if a.sub_delay_range else {}))
    try:                    # the bulk delay + the sub's latest alignment fit the filters
        D.check_taps(p, p3.tau_range_ms[1] if has_sub else 0.0)
    except ValueError as e:
        raise SystemExit(str(e))
    accelerator = None
    if getattr(a, "cuda", None) is not None:
        from .cuda import Cuda, CudaUnavailable
        try:
            accelerator = Cuda(a.cuda)
        except CudaUnavailable as e:
            raise SystemExit(str(e)) from e
        print(f"using CUDA device {a.cuda} for offline design", file=sys.stderr)
    out = a.out or a.session
    rep = os.path.join(out, "report")
    os.makedirs(rep, exist_ok=True)
    variants = [v.strip() for v in (a.variants or "full,minphase").split(",") if v.strip()]
    VAR = D3.VARIANTS if has_sub else D3.VARIANTS_NOSUB
    for v in variants:
        if v not in VAR:
            raise SystemExit(f"unknown variant {v!r} (known: {', '.join(VAR)})")
    print(f"analysing {a.session} ({'mains + sub' if has_sub else 'mains only, no separate sub'}) ...", file=sys.stderr)
    if cal is not None:
        print(f"mic calibration {cal_path}: {len(cal[0])} points, {cal[0][0]:g} Hz to {cal[0][-1]:g} Hz",
              file=sys.stderr)
    an = D3.analyse(a.session, p, p3, centre=a.centre, centre_weight=a.centre_weight, positions=positions, cal=cal,
                    accelerator=accelerator, sub_outputs=routing.sub_outputs,
                    main_outputs=routing.main_outputs, in_path_xo_hz=a.xo_hz if not has_sub else None)
    follower = (a.follower or routing.follower) if has_sub else None
    if has_sub and not follower:
        raise SystemExit("the session names no follower device for S: pass --follower")
    sub_wiring = ("in 0 -> out 0, in 1 -> out 1"
                  if len(routing.sub_outputs) == 2 else f"both inputs -> out {routing.sub_outputs[0]}") if has_sub else ""
    if sub_inputs == "both-from-one":
        sub_wiring += "; --sub-inputs both-from-one, response measured on one input"
    names = [q.name for q in an.positions]
    ci = names.index(a.centre) if a.centre in names else 0
    version = git_version()

    # the crossover: given, or the candidate whose minimum-phase design leaves every position
    # closest to the target in 40-300 Hz (L, R and the L+R sum)
    xo_table = []
    scoring = D3.replace(p3, bass_opt=False, bass_opt_cross=False)
    cached = None
    if has_sub and not a.xo_hz:
        inputs = {}
        for name, path in (("listener", p.listener), ("balance_at", p.balance_at if p.direct_balance else "")):
            if path:
                with open(path, "rb") as fh:
                    inputs[name] = hashlib.file_digest(fh, "sha256").hexdigest()
        xo_key = D3.cache_key(an, {"kind": "xo", "p3": D3.asdict(scoring), "p": D.params_dict(p),
                                  "inputs": inputs})
        if not getattr(a, "xo_search", False):
            cached = D3.cache_get(an, xo_key)
    if not has_sub:
        fc = None
    elif a.xo_hz:
        fc = float(a.xo_hz)
    elif cached:
        xo_table, fc = cached["table"], cached["fc_hz"]
        print(f"crossover {fc:g} Hz (from this session's earlier search; --xo-search searches again)",
              file=sys.stderr)
    else:
        for fx in p3.xo_candidates:
            print(f"crossover {fx:g} Hz ...", file=sys.stderr)
            o, info = D3.design(an, p, scoring, fx, ["minphase"])
            c, m, _ = D3.predict(an, o["minphase"]["firs"], p, PLOT_SMOOTH)
            al = info["align"]
            xo_table.append({"fc_hz": fx, "score_db": round(D3.xo_score(an, c, m, ci), 3),
                             "tau_ms": round(al["tau_s"] * 1e3, 3), "sign": al["sign"],
                             "J_db": round(al["J_db"], 3)})
        fc = min(xo_table, key=lambda r: r["score_db"])["fc_hz"]
        D3.cache_put(an, xo_key, {"fc_hz": fc, "table": xo_table})
    print(f"designing at {fc:g} Hz ..." if has_sub else "designing ...", file=sys.stderr)
    designs, info = D3.design(an, p, p3, fc, variants)
    amp_gain = amplifier_gain_db(designs, info, routing.sub_outputs)
    amp_warning = (f"To fit the follower headroom cap, the sub filters were trimmed by {amp_gain:.2f} dB. "
                   f"With the bundle loaded, raise the sub amplifier's gain about {amp_gain:.2f} dB above its "
                   "measurement setting, then run Verify to check the level."
                   if amp_gain else None)
    # Keep the design predictions at the intended acoustic level after the amplifier
    # adjustment. Only the exported sub FIRs need the inverse gain.
    sub_scale = 10 ** (-amp_gain / 20)
    al = info["align"]
    tau_ms = al["tau_s"] * 1e3 if has_sub else 0.0
    before, mono0, xgd0 = D3.predict(an, None, p, PLOT_SMOOTH)
    preds = {v: D3.predict(an, designs[v]["firs"], p, PLOT_SMOOTH) for v in variants}

    summary = {"no calibration": prediction_stats(an, before, mono0, ci)}
    for v in variants:
        summary[v] = prediction_stats(an, preds[v][0], preds[v][1], ci)

    filt, bundles = {}, {}
    bo = info.get("bass_opt") or {}
    plain_kept = bool(p3.bass_opt and bo.get("plain"))   # bass-opt fell back to the plain crossover
    if p3.bass_opt and not plain_kept:      # the sub's delay is inside its path (bassopt)
        from . import bassopt
        sub_ms = bassopt.describe(bo["theta"])["S"]["delay_ms"]
    else:
        sub_ms = tau_ms
    for v in variants:
        firs = designs[v]["firs"]
        if amp_gain:
            firs = {k: h * sub_scale if k.startswith("S") else h for k, h in firs.items()}
        fi = {}
        for k in firs:
            h = firs[k]
            fr, H = D.fir_response(h)
            dl = p.delay_ms + (sub_ms if k[0] == "S" else 0.0)
            fi[k] = {"taps": len(h), "delay_ms": round(dl, 3), "peak_db": round(D.fir_peak_db(h), 2),
                     "peak_hz": round(float(fr[np.argmax(np.abs(H))]), 1),
                     "below_20hz_db": round(D.fir_gain_below(h, 20.0), 3),
                     "pre_response": {x: round(y, 1) for x, y in
                                      D.pre_response(h, int(round(dl * D.FS / 1e3))).items()}}
            if k[0] != "S":
                fi[k]["level_500_2k_db"] = round(float(dsp.db(np.sqrt(np.mean(
                    np.abs(H[(fr >= 500) & (fr <= 2000)]) ** 2)))), 2)
        if has_sub:
            fr, HL = D.fir_response(firs["SL"])
            _, HR = D.fir_response(firs["SR"])
            mb = (fr > 10) & (fr < fc)
            fi["SL_vs_SR_below_fc_db"] = round(float(np.max(np.abs(dsp.db(HL[mb]) - dsp.db(HR[mb])))), 3)
        filt[v] = fi
        label = f"{a.label} {v}"
        notes = (nosub_notes(version, v, p, info, an, names, a) if not has_sub else
                 f"roomcal {version} design, {time.strftime('%Y-%m-%d')}: {D3.VARIANTS[v]['about']}. "
                 f"Mains L/R on the master, sub on follower {follower} ({sub_wiring}). "
                 f"LR{p3.xo_order} at {fc:g} Hz; sub {tau_ms:+.3f} ms re the mains, polarity "
                 f"{'inverted' if al['sign'] < 0 else 'normal'} (in the IRs, follower trim {routing.sub_trim_ms:+g} ms as measured)"
                 + (f", sub level step {info['sub_level']['db']:+.2f} dB" if info.get("sub_level") else "")
                 + (" before the follower trim" if amp_gain else "")
                 + ". "
                 + opts_text(p, info) + ", "
                 + f"low limit {an.f_lo:.0f} Hz (the sub's), boosts <= {p.boost_max:g} dB, filter peak <= {p.peak_cap:g} dB, "
                 f"500 Hz-2 kHz at 0 dB. {len(names)} positions ({a.centre} x{a.centre_weight:g}). "
                 f"Latency {p.delay_ms:g} ms (every variant). Designed at 48 kHz.")
        if plain_kept:
            notes += (" Bass: --bass-opt" + ("-cross" if p3.bass_opt_cross else "") + " checked; the plain "
                      "crossover and sub alignment above kept (the joint paths decayed worse).")
        elif p3.bass_opt:
            notes += (" Bass: --bass-opt" + ("-cross" if p3.bass_opt_cross else "") + ", joint per-source low-band "
                      "paths (gain, polarity, delay, PEQs) in place of the sub alignment above (its starting point).")
        if amp_warning:
            notes += " " + amp_warning
        path = D3.write_bundle(os.path.join(out, "bundles", v), firs, follower, label, notes,
                               main_outputs=routing.main_outputs, sub_outputs=routing.sub_outputs,
                               sub_trim_ms=routing.sub_trim_ms)
        errs, warns, rows = D.check_bundle(path, output_headroom_db=getattr(a, "output_headroom", None))
        need = max((r["headroom_needed_db"] for part in rows.values() for r in part.values()), default=0.0)
        print(f"  bundle {v}: needs {need:.1f} dB output headroom (the loudest row, a full-scale sine)"
              + "".join(f"\n  warning: {w}" for w in warns), file=sys.stderr)
        bundles[v] = {"path": os.path.relpath(path, out), "errors": errs, "warnings": warns, "rows": rows,
                      "label": label}
        if errs:
            raise SystemExit(f"bundle {path} failed its check: {errs}")

    if has_sub and info.get("sub_level"):     # what the step costs at the follower, and how to get it back
        lv = info["sub_level"]
        head = {v: max((x["headroom_needed_db"] for part, rr in bundles[v]["rows"].items() if part != "master"
                        for x in rr.values()), default=0.0) for v in variants}
        sub_level_info = {**lv, "follower_headroom_db": head}
        if amp_gain:
            sub_level_info["amplifier_gain_db"] = amp_gain
        elif lv["db"] > 0:
            print(f"  sub level {lv['db']:+.2f} dB: the follower needs "
                  + ", ".join(f"{h:.1f} dB ({v})" for v, h in head.items())
                  + f" output headroom. Raising the sub amplifier's gain by {lv['db']:.1f} dB and measuring again "
                  "lets the design drop the step and recover headroom.", file=sys.stderr)
    else:
        sub_level_info = None
    np.savez(os.path.join(rep, "predicted.npz"), f=an.f, target=an.t_db, positions=np.array(names),
             weights=an.weights, smooth_oct=PLOT_SMOOTH,
             **{f"before_{ch}": before[ch] for ch in D3.MAINS}, before_mono=mono0,
             **{f"{v}_{ch}": preds[v][0][ch] for v in variants for ch in D3.MAINS},
             **{f"{v}_mono": preds[v][1] for v in variants},
             **({"cal_f": cal[0], "cal_db": cal[1]} if cal is not None else {}))

    fx_gd = (30, 40, 50, 60, 80, 100, 120, 160, 200, 300)
    params = D.params_dict(p)
    for key in ("balance_at", "listener"):
        if params[key]:
            params[key] = os.path.relpath(params[key], out)
    result = {
        "roomcal": version, "session": os.path.relpath(a.session, out), "positions": names,
        "weights": an.weights.tolist(), "params": params,
        "design_inputs": {
            "centre": names[ci],
            "measurement_paths": [os.path.relpath(path, a.session) for path in D.session_files(a.session, positions)],
            "xo_hz": a.xo_hz,
            "bass_opt_tol_db": getattr(a, "bass_opt_tol", None),
            "output_headroom_db": getattr(a, "output_headroom", None),
            "sub_inputs": sub_inputs,
            "cuda": getattr(a, "cuda", None),
        },
        "params3": {k: (list(x) if isinstance(x, tuple) else x) for k, x in vars(p3).items()},
        "physical_destinations": routing.physical_destinations,
        "follower": follower, "follower_trim_ms": routing.sub_trim_ms, "target_offset_db": an.offset, "usable_low_hz": round(an.f_lo, 1),
        "filters": filt, "bundles": bundles, "band_stats": summary,
        "excess_gd_ms": {k: {ch: {str(x): round(float(np.interp(x, an.f, g[ch])) * 1e3, 2) for x in fx_gd}
                             for ch in g}
                         for k, g in [("no calibration", xgd0)] + [(v, preds[v][2]) for v in variants]},
        "variants": {v: VAR[v]["about"] for v in variants},
        "mic_cal": os.path.basename(cal_path) if cal is not None else None,
    }
    if p.target_knots:
        sweeps = [pos.meta["cfg"] for pos in an.positions]
        lo = max([an.f[0], *(cfg["f1"] for cfg in sweeps if "f1" in cfg)])
        hi = min([an.f[-1], *(cfg["f2"] for cfg in sweeps if "f2" in cfg)])
        result["target_limits"] = (
            f"Treat the target outside {lo:g}-{hi:g} Hz as unsupported by the design grid or sweep. "
            f"Correction boost is disabled below {an.f_lo * 2 ** (1 / 3):.1f} Hz. "
            f"Treble slope correction fades out from {p.hf_top[0] if p.hf_trend else p.hf_hold[0]:g} Hz. "
            f"Detail correction fades out by {p.hf_top[1]:g} Hz.")
    result["response_regressions"] = response_regressions(summary)
    result["design_warnings"] = [amp_warning] if amp_warning else []
    result["design_warnings"].extend(row["warning"] for row in result["response_regressions"])
    from . import decay_check
    result["decay_regressions"] = list(decay_check.advisory(an, p, designs, info))
    result["design_warnings"].extend(decay_check.warning_text(result["decay_regressions"]))
    for warning in result["design_warnings"]:
        print(f"  warning: {warning}", file=sys.stderr)
    if has_sub:
        result["crossover"] = {"fc_hz": fc, "order": p3.xo_order, "chosen_from": xo_table or "given (--xo-hz)"}
        result["sub_level"] = sub_level_info
        result["sub_alignment"] = {"tau_ms": round(tau_ms, 3), "sign": al["sign"], "J_db": round(al["J_db"], 3),
                                   "runner_up": {"tau_ms": round(al["runner_up"]["tau_s"] * 1e3, 3),
                                                 "sign": al["runner_up"]["sign"],
                                                 "J_db": round(al["runner_up"]["J_db"], 3)},
                                   "per_position_J_db": per_position_J(an, info, p3)}
    else:
        dip = dict(info["xo_dip"])
        dip["channels"] = {ch: {k: x for k, x in c.items()} for ch, c in dip["channels"].items()}
        result["crossover_dip"] = dip
    modal_wf = None
    if info.get("modal"):
        from . import modal
        ev, modal_wf = modal.evaluate_design(an, p, info, designs[variants[0]]["firs"], designs[variants[0]]["gd"], a.centre)
        result["modal_eq"] = {**info["modal"], "decay": {"variant": variants[0], **ev}}
    with open(os.path.join(rep, "design.json"), "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    if not a.no_plots:
        print("plotting ...", file=sys.stderr)
        plots(rep, an, p, info, before, mono0, designs, preds, variants, ci)
        if modal_wf is not None:
            plt, FF = _plt()
            m = result["modal_eq"]
            modal.plots(rep, m["decay"]["t20_s"], m["decay"]["f_hz"], m["modes"], m["target_t60"], modal_wf,
                        plt, _fmt_axis, FF)
    write_verify_script(out, a.session, variants, follower)
    if has_sub:
        write_report(rep, result, variants, a, p, p3)
    else:
        write_report_nosub(rep, result, variants, a, p)
    if p3.bass_opt:         # before (the plain crossover, same flags) / after, plots, parameters
        from . import bassopt
        bassopt.report(rep, os.path.join(rep, "design.json"), an, p, p3, fc, designs, info, variants,
                       plots=not a.no_plots, preds=preds if PLOT_SMOOTH == 1 / 6 else None)
    print(f"done in {time.time() - t_start:.0f} s: {rep}/report.md, bundles in {os.path.join(out, 'bundles')}",
          file=sys.stderr)


def design_positions(a):
    """--positions as a list of measurement names, or None (every pNN)."""
    s = getattr(a, "positions", None)
    out = [x.strip() for x in s.split(",") if x.strip()] if s else None
    if out:
        names = [D.position_name(x) for x in out]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise SystemExit(f"--positions: {', '.join(dup)} named twice (positions are named by file name, "
                             "as verify finds them)")
    return out


def design_cal(a):
    """(path, (frequencies, dB)) of the mic calibration: --cal FILE, else the session's
    mic-cal.txt when there; --cal none: (None, None)."""
    from .cli import read_cal
    path = getattr(a, "cal", None)
    if path == "none":
        return None, None
    if path is None:
        path = os.path.join(a.session, "mic-cal.txt")
        if not os.path.isfile(path):
            return None, None
    f, g = read_cal(path)
    if len(f) < 2:
        raise SystemExit(f"{path}: no calibration data (lines of 'frequency dB')")
    return path, (f, g)


def target_text(p, *, bundle=False):
    if p.target_knots:
        digest = hashlib.sha256(json.dumps(p.target_knots).encode()).hexdigest()[:12]
        return (f"Target CSV {digest}, {len(p.target_knots)} points "
                f"({p.target_knots[0][0]:g}-{p.target_knots[-1][0]:g} Hz), "
                "log-frequency interpolation with endpoints held")
    if not bundle:
        return (f"Target {p.tilt_db_oct:+.1f} dB/oct re 1 kHz"
                + (f", bass shelf {p.bass_shelf_db:+g} dB" if p.bass_shelf_db else ""))
    note = f"Target {p.tilt_db_oct:+.1f} dB/oct (re 1 kHz)"
    if p.bass_shelf_db:
        note += ", bass shelf %+.1f dB (%g-%g Hz)" % ((p.bass_shelf_db,) + tuple(p.bass_shelf_band))
    return note


def opts_text(p, info):
    """The target and the options in use, for the bundle notes."""
    return f"{target_text(p, bundle=True)}{', treble slope corrected' if p.hf_trend else ''}{', no boost above %g Hz' % p.hf_no_boost_above if p.hf_no_boost_above else ''}{', L/R matched on the direct sound from %g Hz%s' % (p.direct_balance[0], ' at the listening position' if p.balance_at else '') if p.direct_balance else ''}{', L/R matched above %g Hz' % p.hf_balance_from if p.hf_balance_from else ''}{lr_note(p)}{', listener balance %s' % os.path.basename(p.listener) if p.listener else ''}{', L/R arrivals matched at the centre (%s +%.3f ms)' % (('R', info['lr_delay']['R'] / 48) if info['lr_delay']['R'] else ('L', info['lr_delay']['L'] / 48)) if p.align_lr else ''}{', mono balanced at the ears %g-%g Hz' % p.ear_balance if p.ear_balance else ''}{', modal eq (%d pole-zero sections)' % sum(len(x) for x in info['modal_sections'].values()) if p.modal_eq else ''}{', decay-aware bass cuts <= %g dB (%s)' % (p.ring_cut_db, '+'.join(p.ring_methods)) if p.ring_cut_db else ''}{''.join(', %s -%g dB at %g Hz' % (c, abs(d), fq) for c, fq, d, w in p.notches)}{', right %+.1f dB by ear' % -p.lr_trim_db if p.lr_trim_db > 0 else (', left %+.1f dB by ear' % p.lr_trim_db if p.lr_trim_db < 0 else '')}"


def nosub_notes(version, v, p, info, an, names, a):
    dip = info.get("xo_dip") or {}
    from . import xocheck
    return (f"roomcal {version} design, {time.strftime('%Y-%m-%d')}: {D3.VARIANTS_NOSUB[v]['about']}. "
            "Mains L/R on the master, no separate sub (a sub fed the mains' signal is part of what was measured). "
            + opts_text(p, info) + ", "
            + f"low limit {an.f_lo:.0f} Hz, boosts <= {p.boost_max:g} dB, filter peak <= {p.peak_cap:g} dB, "
            f"500 Hz-2 kHz at 0 dB. {len(names)} positions ({a.centre} x{a.centre_weight:g}). "
            f"Latency {p.delay_ms:g} ms (every variant). Designed at 48 kHz."
            + (f" {xocheck.warning_text(dip)}" if dip.get("fired") else ""))


def per_position_J(an, info, p3):
    """The alignment's summation gain (dB, weighted over the overlap band as `align`) at
    each position alone, per channel. None means no local main/sub overlap."""
    f = an.f
    Pm, Ps = D3.lr_response(f, *info["xm"]), D3.lr_response(f, *info["xs"])
    al = info["align"]
    rot = al["sign"] * np.exp(-2j * np.pi * f * al["tau_s"])
    out = {}
    for k, q in enumerate(an.positions):
        r = {}
        for ch in D3.MAINS:
            try:
                j = D3.align(f, {ch: an.Hm[ch][k:k + 1] * Pm}, {ch: an.Hs[ch][k:k + 1] * Ps * rot}, [1.0],
                             info["fc"], p3, taus=np.array([0.0]))
            except D3.NoOverlapError:
                r[ch] = None
            else:
                r[ch] = round(j["curves"][1][1][0], 2)
        out[q.name] = r
    return out



def plots(rep, an, p, info, before, mono0, designs, preds, variants, ci):
    plt, FF = _plt()
    f, t, w = an.f, an.t_db, an.weights
    names = [q.name for q in an.positions]
    fc = info["fc"]
    cols = {"L": "C0", "R": "C3", "S": "C2"}

    if fc is None:          # no sub: the mains as measured
        fig, ax = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
        for axx, ch in zip(ax, D3.MAINS):
            for c in before[ch]:
                axx.plot(f, c, color=cols[ch], lw=0.4, alpha=0.4)
            axx.plot(f, D.pdb(D.smooth_log(f, an.power[ch], PLOT_SMOOTH)), color=cols[ch], lw=2.2,
                     label=f"{ch} (weighted power avg)")
            axx.plot(f, t, "k--", label="target")
            axx.axvline(an.f_lo, color="grey", ls=":", label=f"low limit {an.f_lo:.0f} Hz")
            dip = info.get("xo_dip")
            if dip and dip["band_hz"]:
                axx.axvspan(*dip["band_hz"], color="orange", alpha=0.15, label="crossover boost held")
            axx.set_ylim(np.min(t[(f > 15) & (f < 1000)]) - 35, np.max(t) + 15)
            axx.set_title(f"{ch} as measured (1/6 oct), every position thin")
            axx.set_ylabel("dB")
            axx.legend(fontsize=8)
            _fmt_axis(axx, 15, 20000, FF)
        fig.tight_layout()
        fig.savefig(os.path.join(rep, "01-sources.png"), dpi=90)
        plt.close(fig)
    else:
        plots_sources(rep, an, info, plt, FF)
        plots_alignment(rep, info, plt)
    plots_rest(rep, an, p, info, before, mono0, designs, preds, variants, ci, plt, FF)


def plots_sources(rep, an, info, plt, FF):
    f, t, w = an.f, an.t_db, an.weights
    fc = info["fc"]
    cols = {"L": "C0", "R": "C3", "S": "C2"}
    # 1. the three sources as measured, and what the crossover makes of them
    fig, ax = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
    for ch in ("L", "R", "S"):
        H = an.Hm[ch] if ch != "S" else an.Hs["L"]
        for c in H:
            ax[0].plot(f, D.pdb(D.smooth_log(f, np.abs(c) ** 2, PLOT_SMOOTH)), color=cols[ch], lw=0.4, alpha=0.4)
        ax[0].plot(f, D.pdb(D.smooth_log(f, an.power[ch], PLOT_SMOOTH)), color=cols[ch], lw=2.2,
                   label=f"{ch} alone (weighted power avg)")
    ax[0].plot(f, t, "k--", label="target")
    ax[0].axvline(an.f_lo, color="grey", ls=":", label=f"low limit {an.f_lo:.0f} Hz (sub)")
    ax[0].axvline(fc, color="orange", ls="--", label=f"crossover {fc:g} Hz")
    ax[0].set_ylim(np.min(t[(f > 15) & (f < 1000)]) - 35, np.max(t) + 15)
    ax[0].set_title("The three sources as measured (1/6 oct), every position thin")
    ax[0].set_ylabel("dB")
    ax[0].legend(fontsize=8)
    Pm, Ps = D3.lr_response(f, *info["xm"]), D3.lr_response(f, *info["xs"])
    for ch in D3.MAINS:
        ax[1].plot(f, D.pdb(D.smooth_log(f, D.average(an.Hm[ch] * Pm, w), PLOT_SMOOTH)), color=cols[ch], lw=1.5,
                   label=f"{ch} through its high-pass")
    ax[1].plot(f, D.pdb(D.smooth_log(f, D.average(an.Hs["L"] * Ps, w), PLOT_SMOOTH)), color=cols["S"], lw=1.5,
               label="sub through its low-pass")
    ax[1].plot(f, t + D3.lr_db(f, fc, True), "k:", lw=1, label="target x LR high-pass")
    ax[1].plot(f, t + D3.lr_db(f, fc, False), "k-.", lw=1, label="target x LR low-pass")
    ax[1].set_ylim(np.min(t[(f > 15) & (f < 500)]) - 30, np.max(t) + 12)
    ax[1].set_title("Crossover alone (before the corrections)")
    ax[1].set_ylabel("dB")
    ax[1].legend(fontsize=8)
    for axx in ax:
        _fmt_axis(axx, 15, 1000, FF)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "01-sources.png"), dpi=90)
    plt.close(fig)


def plots_alignment(rep, info, plt):
    fc = info["fc"]
    # 2. alignment search
    al = info["align"]
    fig, axx = plt.subplots(figsize=(13, 5))
    for s, (taus, j) in al["curves"].items():
        axx.plot(taus * 1e3, j, label=f"sub polarity {'normal' if s > 0 else 'inverted'}")
    axx.axvline(al["tau_s"] * 1e3, color="k", ls=":", label=f"chosen {al['tau_s'] * 1e3:+.2f} ms, "
                f"{'inverted' if al['sign'] < 0 else 'normal'}")
    axx.set_xlabel("sub delay re the mains (ms)")
    axx.set_ylabel("dB")
    axx.set_title(f"Summation of L+S and R+S over the overlap band around {fc:g} Hz, power average over positions "
                  "(+3 dB: fully coherent)")
    axx.grid(alpha=0.25)
    axx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "02-alignment.png"), dpi=90)
    plt.close(fig)


def plots_rest(rep, an, p, info, before, mono0, designs, preds, variants, ci, plt, FF):
    f, t, w = an.f, an.t_db, an.weights
    names = [q.name for q in an.positions]
    fc = info["fc"]
    cols = {"L": "C0", "R": "C3", "S": "C2"}
    # 3. filters
    fig, ax = plt.subplots(3, 1, figsize=(13, 13))
    Dn = int(round(p.delay_ms * D.FS / 1e3))
    for v in variants:
        ls = {"full": "-", "minphase": "--"}.get(v, "-")
        for k in designs[v]["firs"]:
            h = designs[v]["firs"][k]
            fr, H = D.fir_response(h)
            c = {"LL": "C0", "RR": "C3", "SL": "C2", "SR": "C8", "LR": "C4", "RL": "C5"}[k]
            ax[0].plot(fr[1:], dsp.db(H[1:]), color=c, ls=ls, lw=1.1, label=f"{v} F_{k}")
            if v == variants[0]:
                tt = (np.arange(len(h)) - Dn) / D.FS * 1e3
                env = np.sqrt(np.convolve(h ** 2, np.ones(48) / 48, mode="same"))
                ax[2].plot(tt, dsp.db(env / env.max()), color=c, lw=0.8, label=f"{v} F_{k}")
            if v == "full" and k in ("LL", "SL"):
                ph = np.unwrap(np.angle(H))
                gdl = -np.gradient(ph, 2 * np.pi * fr) * 1e3 - p.delay_ms
                ax[1].plot(fr[1:], gdl[1:], color=c, label=f"full F_{k}")
            if v == "minphase" and k in ("LL", "SL"):
                ph = np.unwrap(np.angle(H))
                gdl = -np.gradient(ph, 2 * np.pi * fr) * 1e3 - p.delay_ms
                ax[1].plot(fr[1:], gdl[1:], color=c, ls="--", label=f"minphase F_{k}")
    ax[0].set_ylim(-40, 8)
    ax[0].set_ylabel("dB")
    ax[0].set_title("Filters: magnitude")
    ax[0].legend(ncol=4, fontsize=7)
    _fmt_axis(ax[0], 10, 24000, FF)
    ax[1].set_ylim(-20, 25)
    ax[1].set_ylabel("ms")
    ax[1].set_title("Group delay re the bulk delay" + (" (the sub's includes its alignment offset)" if fc else ""))
    ax[1].legend(fontsize=8)
    _fmt_axis(ax[1], 10, 1000, FF)
    ax[2].set_xlim(-30, 150)
    ax[2].set_ylim(-100, 3)
    ax[2].set_xlabel("ms re the bulk delay")
    ax[2].set_ylabel("dB")
    ax[2].set_title(f"{variants[0]} filters in time (1 ms RMS envelope)")
    ax[2].grid(alpha=0.25)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "03-filters.png"), dpi=90)
    plt.close(fig)

    # 4. predicted per variant: L, R, L+R
    for v in variants:
        cur, mono, _ = preds[v]
        fig, ax = plt.subplots(3, 1, figsize=(13, 14), sharex=True)
        rows = [("L", before["L"], cur["L"], t), ("R", before["R"], cur["R"], t),
                ("L+R", mono0, mono, t + MONO_GAIN_DB)]
        for axx, (ch, b, c, tt) in zip(ax, rows):
            for y in b:
                axx.plot(f, y, color="grey", lw=0.4, alpha=0.5)
            for k, y in enumerate(c):
                axx.plot(f, y, color=cols.get(ch, "C2"), lw=1.4 if k == ci else 0.5,
                         alpha=1 if k == ci else 0.6)
            axx.plot(f, wavg_db(b, w), color="k", lw=1.3, label="no calibration, average")
            axx.plot(f, wavg_db(c, w), color=cols.get(ch, "C2"), lw=2.4, label="predicted average")
            axx.plot(f, tt, "k--", lw=1.2, label="target" + (" + 6 dB" if ch == "L+R" else ""))
            axx.set_title(f"{v}, {ch}: predicted at every position ({names[ci]} thick) vs no calibration (grey), 1/6 oct")
            axx.set_ylabel("dB")
            m = (f > 15) & (f < 20000)
            axx.set_ylim(np.min(tt[m]) - 25, np.max(tt[m]) + 15)
            axx.legend(fontsize=8)
            _fmt_axis(axx, 15, 20000, FF)
        fig.tight_layout()
        fig.savefig(os.path.join(rep, f"04-predicted-{v}.png"), dpi=90)
        plt.close(fig)

    # 5. bass close-up, all variants
    fig, ax = plt.subplots(3, 1, figsize=(13, 13), sharex=True)
    for axx, (ch, b) in zip(ax, [("L", before["L"]), ("R", before["R"]), ("L+R", mono0)]):
        tt = t + (MONO_GAIN_DB if ch == "L+R" else 0)
        axx.plot(f, wavg_db(b, w), color="k", lw=1.3, label="no calibration")
        for k, v in enumerate(variants):
            c = preds[v][1] if ch == "L+R" else preds[v][0][ch]
            axx.plot(f, wavg_db(c, w), color=f"C{k + 1}", lw=1.5, label=v)
            axx.fill_between(f, np.min(c, 0), np.max(c, 0), color=f"C{k + 1}", alpha=0.08)
        axx.plot(f, tt, "k--", lw=1, label="target")
        if fc:
            axx.axvline(fc, color="orange", ls=":")
        axx.set_title(f"{ch}: weighted average and the positions' range (shaded), 1/6 oct")
        axx.set_ylabel("dB")
        axx.legend(fontsize=8)
        _fmt_axis(axx, 15, 500, FF)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "05-bass.png"), dpi=90)
    plt.close(fig)



def _table(summary, keys, ch, field):
    bands = [b["band"] for b in summary[keys[0]][ch]]
    head = "| band (Hz) | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys) + "\n"
    rows = ""
    for i, b in enumerate(bands):
        rows += f"| {b[0]:g}-{b[1]:g} | " + " | ".join(f"{summary[k][ch][i][field]:.1f}" for k in keys) + " |\n"
    return head + rows


def _sub_level_lines(r, p):
    lv = r.get("sub_level")
    if not lv:
        return []
    lo, hi = lv["band_hz"]
    if not lv.get("fit", True):
        out = [f"- Sub level **{lv['db']:+.2f} dB** ("
               + ("given (--sub-level)" if lv["given"] else "no automatic step") + f"): {lv['note']}."]
        if lv["db"] > 0 and lv.get("follower_headroom_db"):
            out.append("  The follower needs " + ", ".join(f"{h:.1f} dB (`{v}`)" for v, h in lv["follower_headroom_db"].items())
                       + " output headroom.")
        return out
    how = ("given (--sub-level)" if lv["given"] else
           f"found from the data, capped at {lv['cap_db']:g} dB (+{lv['auto_db']:.2f} dB wanted)"
           if lv["auto_db"] is not None and lv["auto_db"] > (lv.get("chosen_db") or lv["db"]) + 1e-6 else
           f"capped at {lv['cap_db']:g} dB, the target not reached by {lv['cap_db']:g} dB" if lv["auto_db"] is None else
           "found from the data")
    trim = " before the headroom adjustment" if lv.get("amplifier_gain_db") else ""
    out = [f"- Sub level step **{lv['db']:+.2f} dB** ({how}){trim}, from the sub's low limit up (none below "
           f"20 Hz): the bass {lo:.0f}-{hi:g} Hz with the crossover, median {lv['median_before_db']:+.2f} -> "
           f"{lv['median_after_db']:+.2f} dB re the target (after the correction {lv['corrected_before_db']:+.2f} -> "
           f"{lv['corrected_after_db']:+.2f} dB: it cuts what is above the target)."]
    if lv.get("chosen_db") is not None:
        out.append(f"  Backed off from {lv['chosen_db']:+.2f} dB: the built sub filters peaked over the engine's 12 dB "
                   "boost cap less a 0.2 dB margin.")
    if lv["db"] > 0 and lv.get("follower_headroom_db"):
        out.append("  The follower needs " + ", ".join(f"{h:.1f} dB (`{v}`)" for v, h in lv["follower_headroom_db"].items())
                   + " output headroom.")
        if not lv.get("amplifier_gain_db"):
            out.append(f"  Raising the sub amplifier's gain by {lv['db']:.1f} dB and measuring again "
                       "lets the design drop the step and recover headroom.")
    return out


def write_report(rep, r, variants, a, p, p3):
    keys = ["no calibration"] + variants
    s = r["band_stats"]
    xo, al = r["crossover"], r["sub_alignment"]
    L = [f"# Room calibration (mains + sub): {a.label}\n",
         f"roomcal {r['roomcal']}, {time.strftime('%Y-%m-%d')}. Session `{r['session']}`, "
         f"{len(r['positions'])} positions ({a.centre} x{a.centre_weight:g}). Sub on follower `{r['follower']}`.\n",
         "## Design\n",
         f"- Crossover LR{xo['order']} at **{xo['fc_hz']:g} Hz**: high-pass on the mains, low-pass on the sub.",
         f"- Sub **{al['tau_ms']:+.2f} ms** re the mains (inside its IRs, follower trim {r['follower_trim_ms']:+g} ms as measured), polarity "
         f"**{'inverted' if al['sign'] < 0 else 'normal'}**: the best summation of L+S and R+S over the overlap "
         f"band, power-averaged over positions ({al['J_db']:+.2f} dB over the power sum, weighted to where both "
         f"play; runner-up {al['runner_up']['tau_ms']:+.2f} ms {'inverted' if al['runner_up']['sign'] < 0 else 'normal'}, "
         f"{al['runner_up']['J_db']:+.2f} dB).",
         *_sub_level_lines(r, p),
         f"- Below the crossover the bass is the sub's (mono): its multi-position response corrected to the target "
         f"(modes cut, broad dips filled <= +{p.boost_max:g} dB, none below ~{r['usable_low_hz'] * 2 ** (1 / 3):.0f} Hz: "
         f"the sub's low limit is {r['usable_low_hz']:.0f} Hz).",
         f"- Above it, each channel's combined response (main + sub) corrected to the target as the one-device design "
         f"(bass blended {p.mono_weight:.0%} with the L+R sum, tonal shaping above, 500 Hz-2 kHz at 0 dB). The "
         "correction multiplies both of the channel's paths, so F_SL and F_SR differ above the crossover only "
         f"(below {xo['fc_hz']:g} Hz by <= {max(r['filters'][v]['SL_vs_SR_below_fc_db'] for v in variants):.2f} dB).",
         f"- {target_text(p)}"
         + "; no L/R bass balance.",
         "- `full` also removes the common excess group delay (one all-pass on all four filters); `minphase` is "
         f"minimum phase. Same {p.delay_ms:g} ms bulk delay in both (time-aligned A/B).\n"]
    if "target_limits" in r:
        L.append(r["target_limits"] + "\n")
    if isinstance(xo["chosen_from"], list):
        L.append("Crossover choice (minimum-phase design at each; score: each position's RMS deviation from the "
                 "target over 40-300 Hz, mean of L, R and L+R):\n")
        L.append("| fc (Hz) | score (dB) | sub delay (ms) | polarity | summation (dB) |\n|---|---|---|---|---|")
        for x in xo["chosen_from"]:
            L.append(f"| {x['fc_hz']:g} | {x['score_db']:.2f} | {x['tau_ms']:+.2f} | "
                     f"{'inv' if x['sign'] < 0 else 'norm'} | {x['J_db']:+.2f} |")
        L.append("")
    if r.get("modal_eq"):
        from . import modal
        L.extend(modal.report_lines(r["modal_eq"]))
    L.extend(design_check_lines(r))
    L.append("## Filters and bundles\n")
    L.append("| variant | filter | delay (ms) | peak (dB @ Hz) | < 20 Hz (dB) | pre-response -40 dB (ms) |\n|---|---|---|---|---|---|")
    for v in variants:
        for k in [k for k in r["filters"][v] if len(k) == 2]:
            x = r["filters"][v][k]
            L.append(f"| {v} | F_{k} | {x['delay_ms']:.2f} | {x['peak_db']:+.1f} @ {x['peak_hz']:g} | "
                     f"{x['below_20hz_db']:+.2f} | {x['pre_response']['first_above_m40_ms']:.1f} |")
    L.append("")
    for v in variants:
        b = r["bundles"][v]
        L.append(f"- `{v}`: `{b['path']}`" + (f" (check warnings: {'; '.join(b['warnings'])})" if b["warnings"] else ""))
    L.append("")
    L.append("## Predicted result\n")
    L.append("RMS deviation from the target per band (dB). 'no calibration': each main plus the sub as wired "
             "(the follower passing L and R, no filters).\n")
    if (r.get("sub_level") or {}).get("amplifier_gain_db"):
        L.append("The calibrated predictions assume the sub amplifier gain adjustment.\n")
    for ch in ("L", "R", "L+R"):
        L.append(f"**{ch}{' (target + 6 dB)' if ch == 'L+R' else ''}: weighted average over positions**\n")
        L.append(_table(s, keys, ch, "dev_avg_db"))
        L.append(f"**{ch}: centre ({a.centre})**\n")
        L.append(_table(s, keys, ch, "dev_centre_db"))
        L.append(f"**{ch}: every position (RMS over positions)**\n")
        L.append(_table(s, keys, ch, "dev_pos_db"))
        L.append(f"**{ch}: spread between positions (std)**\n")
        L.append(_table(s, keys, ch, "spread_db"))
    def score(db):
        return "no overlap" if db is None else f"{db:+.1f}"

    L.append("Per-position summation at the chosen alignment (dB over the power sum, L / R): " + ", ".join(
        f"{n} {score(x['L'])}/{score(x['R'])}" for n, x in al["per_position_J_db"].items()) + "\n")
    L.append("## Verify\n")
    L.append("The verification script (`bundles/verify.sh` in the design output) loads the bundle, re-measures p01, p02, p03, p05 with L and R each through master and "
             "follower (`--target L=master:0+<sub>:0`, `--active`), then `roomcal verify` (L, R and L+R).\n")
    L.append("## Plots\n")
    for png in sorted(f for f in os.listdir(rep) if f.endswith(".png")):
        L.append(f"![{png}]({png})\n")
    with open(os.path.join(rep, "report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def write_verify_script(out, session, variants, follower):
    rel = os.path.relpath(out)
    sess = os.path.relpath(session)
    if follower is None:
        return _write_verify_nosub(out, rel, sess, variants)
    text = f"""#!/bin/sh
# Re-measure 4 positions with a mains + sub calibration loaded and compare with the prediction.
# usage (from the roomcal folder): CAP_DEV=hw:CARD=USB,DEV=0 sh {rel}/bundles/verify.sh [VARIANT]   ({' | '.join(variants)}; default {variants[0]})
# Before: switch off other corrections (PEQ presets, other convolution items). Same mic, stand and
# pointing as {sess}; use the same subwoofer settings as during the original measurements.
set -e
: "${{CAP_DEV:?set CAP_DEV to the capture device, for example CAP_DEV=hw:CARD=USB,DEV=0}}"
v=${{1:-{variants[0]}}}
out={sess}/verify-$v
avdsp ctl bundle load {rel}/bundles/$v/bundle.json
avdsp ctl conv list
printf 'Only the "Room calibration" item should be enabled above (the follower plays its part). Enter to go on, Ctrl-C to stop. '; read _
for p in p01 p02 p03 p05; do
  printf 'Mic at %s (as in {sess}), then Enter. ' "$p"; read _
  rm -rf "$out/$p.json" "$out/$p.npz" "$out/$p.work"
  .venv/bin/python -m roomcal measure --out "$out/$p" --active \\
    --target 'L=master:0+{follower}:0' --target 'R=master:1+{follower}:1' --ref L \\
    --cap-backend alsa --cap-dev "$CAP_DEV" --cap-ch 10 --mic-ch 0 --level -24
done
.venv/bin/python -m roomcal verify {rel}/report/predicted.npz "$out/p01" "$out/p02" "$out/p03" "$out/p05" \\
  --variant "$v" --png "$out/verify.png"
"""
    path = os.path.join(out, "bundles", "verify.sh")
    with open(path, "w") as fh:
        fh.write(text)
    os.chmod(path, 0o755)


def _write_verify_nosub(out, rel, sess, variants):
    text = f"""#!/bin/sh
# Re-measure 4 positions with a calibration loaded (mains only) and compare with the prediction.
# usage (from the roomcal folder): CAP_DEV=hw:CARD=USB,DEV=0 sh {rel}/bundles/verify.sh [VARIANT]   ({' | '.join(variants)}; default {variants[0]})
# Before: switch off other corrections (PEQ presets, other convolution items). Same mic, stand and
# pointing as {sess}; any sub on the same outputs set as then.
set -e
: "${{CAP_DEV:?set CAP_DEV to the capture device, for example CAP_DEV=hw:CARD=USB,DEV=0}}"
v=${{1:-{variants[0]}}}
out={sess}/verify-$v
avdsp ctl bundle load {rel}/bundles/$v/bundle.json
avdsp ctl conv list
printf 'Only the "Room calibration" item should be enabled above. Enter to go on, Ctrl-C to stop. '; read _
for p in p01 p02 p03 p05; do
  printf 'Mic at %s (as in {sess}), then Enter. ' "$p"; read _
  rm -rf "$out/$p.json" "$out/$p.npz" "$out/$p.work"
  .venv/bin/python -m roomcal measure --out "$out/$p" --active \\
    --target L=master:0 --target R=master:1 --ref L \\
    --cap-backend alsa --cap-dev "$CAP_DEV" --cap-ch 10 --mic-ch 0 --level -24
done
.venv/bin/python -m roomcal verify {rel}/report/predicted.npz "$out/p01" "$out/p02" "$out/p03" "$out/p05" \\
  --variant "$v" --png "$out/verify.png"
"""
    path = os.path.join(out, "bundles", "verify.sh")
    with open(path, "w") as fh:
        fh.write(text)
    os.chmod(path, 0o755)


def design_check_lines(report):
    if not report["design_warnings"]:
        return []
    return ["## Design checks\n", *(f"- **Warning:** {w}" for w in report["design_warnings"]), ""]


def write_report_nosub(rep, r, variants, a, p):
    keys = ["no calibration"] + variants
    s = r["band_stats"]
    dip = r["crossover_dip"]
    L = [f"# Room calibration (mains only): {a.label}\n",
         f"roomcal {r['roomcal']}, {time.strftime('%Y-%m-%d')}. Session `{r['session']}`, "
         f"{len(r['positions'])} positions ({a.centre} x{a.centre_weight:g}). No separate sub: each main is "
         "corrected as a full-range speaker (a sub fed the mains' signal on the same outputs is part of what "
         "was measured, and per-channel correction is all the filters can do for it).\n",
         "## Design\n",
         f"- Each channel's response corrected to the target (modes cut, broad dips filled <= +{p.boost_max:g} dB, "
         f"none below ~{r['usable_low_hz'] * 2 ** (1 / 3):.0f} Hz: the low limit is {r['usable_low_hz']:.0f} Hz), "
         f"bass blended {p.mono_weight:.0%} with the L+R sum, tonal shaping above, 500 Hz-2 kHz at 0 dB.",
         f"- {target_text(p)}"
         + (", bass L/R balanced (--balance)" if p.balance else "") + ".",
         "- `full` also removes the common excess group delay of both channels (one all-pass on both filters); "
         f"`minphase` is minimum phase. Same {p.delay_ms:g} ms bulk delay in both (time-aligned A/B).\n",
         "## Bass dip check\n"]
    if "target_limits" in r:
        L.insert(-1, r["target_limits"] + "\n")
    c = dip["channels"]
    from . import xocheck
    if dip["fired"]:
        L.append("**Warning:** " + xocheck.warning_text(dip) + "\n")
    else:
        lo, hi = dip["search_hz"]
        L.append(f"No qualifying shared dip in {lo:g}-{hi:g} Hz.\n")
    L.append(xocheck.heuristic_text(dip) + ".\n")
    L.append("| ch | f (Hz) | depth (dB) | width (oct) | positions | spread (oct) |\n|---|---|---|---|---|---|")
    for ch in ("L", "R"):
        x = c[ch]
        spread = "-" if x["f_spread_oct"] is None else f"{x['f_spread_oct']:.2f}"
        L.append(f"| {ch} | {x['f_hz']:g} | {x['depth_db']:.1f} | {x['width_oct']:.2f} | {x['positions_frac']:.0%} | "
                 f"{spread} |")
    L.append("")
    if r.get("modal_eq"):
        from . import modal
        L.extend(modal.report_lines(r["modal_eq"]))
    L.extend(design_check_lines(r))
    L.append("## Filters and bundles\n")
    L.append("| variant | filter | delay (ms) | peak (dB @ Hz) | < 20 Hz (dB) | pre-response -40 dB (ms) |\n|---|---|---|---|---|---|")
    for v in variants:
        for k in [k for k in r["filters"][v] if len(k) == 2]:
            x = r["filters"][v][k]
            L.append(f"| {v} | F_{k} | {x['delay_ms']:.2f} | {x['peak_db']:+.1f} @ {x['peak_hz']:g} | "
                     f"{x['below_20hz_db']:+.2f} | {x['pre_response']['first_above_m40_ms']:.1f} |")
    L.append("")
    for v in variants:
        b = r["bundles"][v]
        L.append(f"- `{v}`: `{b['path']}`" + (f" (check warnings: {'; '.join(b['warnings'])})" if b["warnings"] else ""))
    L.append("")
    L.append("## Predicted result\n")
    L.append("RMS deviation from the target per band (dB).\n")
    for ch in ("L", "R", "L+R"):
        L.append(f"**{ch}{' (target + 6 dB)' if ch == 'L+R' else ''}: weighted average over positions**\n")
        L.append(_table(s, keys, ch, "dev_avg_db"))
        L.append(f"**{ch}: centre ({a.centre})**\n")
        L.append(_table(s, keys, ch, "dev_centre_db"))
        L.append(f"**{ch}: every position (RMS over positions)**\n")
        L.append(_table(s, keys, ch, "dev_pos_db"))
        L.append(f"**{ch}: spread between positions (std)**\n")
        L.append(_table(s, keys, ch, "spread_db"))
    L.append("## Verify\n")
    L.append("The verification script (`bundles/verify.sh` in the design output) loads the bundle, re-measures p01, p02, p03, p05 through it (`--active`), then `roomcal verify`.\n")
    L.append("## Plots\n")
    for png in sorted(f for f in os.listdir(rep) if f.endswith(".png")):
        L.append(f"![{png}]({png})\n")
    with open(os.path.join(rep, "report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
