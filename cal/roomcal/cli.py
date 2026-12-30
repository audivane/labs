"""roomcal command line: measure, reprocess, report, conv-item, design, verify."""
import argparse
import json
import math
import shutil
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import audio_io, dsp, export, process, quality, signals


def parse_targets(s):
    out = []
    for item in s.split(","):
        name, ch = item.split("=")
        out.append((name.strip(), int(ch)))
    return out


def parse_route(s):
    """'NAME=DEV:CH[+DEV:CH...]' -> (NAME, [(DEV, CH), ...]). The name ends at the first '=',
    routes are split at '+', each route's channel follows its last ':', so a device may
    contain '=', ':' and ',' (hw:CARD=USB_1,DEV=0). Every route of a target plays the same
    stimulus column (one source through several devices' chains, e.g. a main and the sub)."""
    name, sep, rest = s.partition("=")
    if not sep or not name.strip() or not rest:
        raise argparse.ArgumentTypeError(f"bad target {s!r}: expected NAME=DEVICE:CHANNEL[+DEVICE:CHANNEL...]")
    routes = []
    for r in rest.split("+"):
        dev, sep2, ch = r.rpartition(":")
        if not sep2 or not dev:
            raise argparse.ArgumentTypeError(f"bad route {r!r} in target {s!r}: expected DEVICE:CHANNEL")
        try:
            routes.append((dev, int(ch)))
        except ValueError:
            raise argparse.ArgumentTypeError(f"bad channel in target {s!r}") from None
    return name.strip(), routes


def audivane_routes(a):
    """Audivane playback targets: [(name, [(device, channel), ...])]. --target
    NAME=DEV:CH[+DEV:CH] (repeatable) wins; otherwise --targets NAME=CH,... means the main
    device ('master')."""
    if a.target:
        return a.target
    return [(name, [("master", ch)]) for name, ch in parse_targets(a.targets)]


def make_cfg(a):
    routes = audivane_routes(a)
    # One stimulus column per target, played on each of its routes.
    targets = [(name, k) for k, (name, _) in enumerate(routes)]
    flat = [r for _, rs in routes for r in rs]
    if len(set(flat)) != len(flat):
        raise SystemExit("each (device, channel) route may appear once over all targets")
    if len({n for n, _ in targets}) != len(targets):
        raise SystemExit("target names must be unique")
    names = dict(targets)
    ref = names.get(a.ref, None)
    ref_ch = ref if ref is not None else int(a.ref)
    # Audivane runs its own keepalive (lead-in to the file's end): don't add roomcal's as well
    cfg = {
        "fs": a.fs, "play_ch": len(targets), "targets": targets, "ref_ch": ref_ch,
        "f1": a.f1, "f2": a.f2, "sweep_len": a.sweep_len, "repeats": a.repeats,
        "level_db": a.level, "ref_level_db": a.ref_level if a.ref_level is not None else a.level,
        "preroll_s": a.preroll, "preroll_db": a.preroll_db, "noise_s": 1.0,
        "gap_s": a.gap, "tail_s": 1.0, "keepalive_db": None,
    }
    cfg["routes"] = {name: [[dev, ch] for dev, ch in rs] for name, rs in routes}
    ka = a.keepalive_db
    if ka is not None and not math.isfinite(ka):
        ka = None
    cap_db = getattr(a, "peak_cap", None)
    if cap_db is not None:
        try:
            peak = 10 ** (cap_db / 20)
        except OverflowError:
            peak = math.inf
        if not math.isfinite(peak) or peak <= 0:
            raise SystemExit("--peak-cap must give a finite, positive stimulus amplitude")
        # Turn off the daemon's noise when it would use more than 10% of the quiet file's peak.
        if ka is not None and ka + 10 * math.log10(3) > cap_db - 20:
            ka = None
        margin = math.sqrt(3.0) * 10 ** (ka / 20) if ka is not None else 0.0
        cfg["peak_cap"] = peak - margin
    cfg["audivane_keepalive_db"] = ka
    return cfg


def audivane_columns(cfg, stim):
    """Audivane plays file column k on route k: each target's stimulus column repeated for
    each of its routes. Returns (the file's columns, [(device, channel)])."""
    cols = [k for n, k in cfg["targets"] for _ in cfg["routes"][n]]
    routes = [tuple(r) for n, _ in cfg["targets"] for r in cfg["routes"][n]]
    return stim[:, cols], routes


def save(out_base, cfg, res, info, extra):
    os.makedirs(os.path.dirname(out_base) or ".", exist_ok=True)
    arrays = {}
    meta = {"cfg": cfg, "info": info, "targets": {}, **extra}
    for name, r in res.items():
        arrays[f"ir_{name}"] = r["ir"]
        arrays[f"irs_{name}"] = r["irs"]
        for n, h in r["harm"].items():
            arrays[f"h{n}_{name}"] = h
        for n, repeats in r.get("harms", {}).items():
            arrays[f"h{n}s_{name}"] = repeats
        meta["targets"][name] = {k: r[k] for k in ("peak_ms", "peak_phase_deg", "peak_to_tail_db")}
        meta["targets"][name]["harm_c"] = {str(n): int(c) for n, c in r["harm_c"].items()}
    np.savez_compressed(out_base + ".npz", **arrays)
    with open(out_base + ".json", "w") as f:
        json.dump(meta, f, indent=2)


def summary(cfg, res, info):
    lines = [f"drift {info['drift_ppm']:+.2f} ppm | ref SNR {info['ref_snr_db'][0]:.0f}/{info['ref_snr_db'][1]:.0f} dB"
             f" | mic peak {info['mic_peak_dbfs']:.1f} dBFS{' CLIPPED' if info['clipped'] else ''}"
             f" | noise {info['noise_rms_dbfs']:.1f} dBFS rms"]
    for name, r in res.items():
        lines.append(f"  {name}: peak {r['peak_ms']:+.4f} ms | peak/tail {r['peak_to_tail_db']:.0f} dB")
    result = quality.assess({"cfg": cfg, "info": info, "targets": res}, {name: r["irs"] for name, r in res.items()})
    timing = result["repeat_timing"]
    if timing:
        lines.append(f"  Repeat timing | L/R difference changed by {timing['lr_shift_samples']:+.2f} samples"
                     f" | common shift {timing['common_shift_samples']:+.2f} samples")
    lines.extend(f"  Retry needed. {message}" for message in result["problems"])
    lines.extend(f"  Warning. {message}" for message in result["warnings"])
    return "\n".join(lines)


def cmd_measure(a):
    if a.cap_backend == "alsa" and not a.cap_dev:
        sys.exit("--cap-dev is required with --cap-backend alsa, for example --cap-dev hw:CARD=USB,DEV=0")
    cfg = make_cfg(a)
    stim, *_ = signals.build(cfg)
    work = a.out + ".work"
    stim, routes = audivane_columns(cfg, stim)
    play = dict(routes=routes, avdsp=a.avdsp, socket=a.avdsp_socket, active=a.active,
                keepalive_db=cfg["audivane_keepalive_db"], lead_in_ms=a.lead_in_ms, run_id=a.run_id,
                ceiling_dbfs=a.ceiling_dbfs, expect_main_device=a.expect_main_device,
                expect_output_pairs=a.expect_output_pair, expect_calibration_revision=a.expect_calibration_revision)
    if a.run_id is None and (a.ceiling_dbfs is not None or a.expect_main_device or a.expect_output_pair
                             or a.expect_calibration_revision):
        sys.exit("--ceiling-dbfs and --expect-* need --run-id (from avdsp ctl measure reserve, or '-')")
    if a.expect_calibration_revision and not a.active:
        sys.exit("--expect-calibration-revision is for --active runs")
    if a.ceiling_dbfs is not None and not (math.isfinite(a.ceiling_dbfs) and a.ceiling_dbfs <= -1.0):
        sys.exit(f"--ceiling-dbfs {a.ceiling_dbfs:g}: Audivane takes a finite ceiling at most -1 dBFS")
    cap = {"backend": a.cap_backend, "device": a.cap_dev, "channels": a.cap_ch}
    print(f"stimulus {len(stim) / a.fs:.1f} s, {len(cfg['targets'])} target(s) x {a.repeats}", file=sys.stderr)
    # A run whose capture lost or gained frames mid-sweep shows a clock "drift" of hundreds of
    # ppm (real DAC/ADC pairs differ by well under 100): run it again, up to twice.
    # Failed attempts are kept (<out>.work.failN) as evidence; after three, the run fails.
    # A given run id plays once: no second attempt (`--run-id -` asks for one per attempt).
    attempts = 1 if a.run_id not in (None, "-") else 3
    for attempt in range(attempts):
        rp, played = audio_io.play_record(stim, a.fs, play, cap, work, after_s=a.after)
        fs, x = audio_io.read_wav(rp)
        assert fs == a.fs, f"capture rate {fs} != {a.fs}"
        res, info = process.process(x, fs, cfg, a.mic_ch, a.det_ch)
        if abs(info["drift_ppm"]) <= a.max_drift_ppm:
            break
        keep = f"{work}.fail{attempt + 1}"
        shutil.rmtree(keep, ignore_errors=True)
        shutil.copytree(work, keep)
        with open(os.path.join(keep, "drift.txt"), "w") as fh:
            fh.write(f"{info['drift_ppm']:+.3f} ppm\n")
        print(f"drift {info['drift_ppm']:+.0f} ppm: frames lost or gained mid-run (kept in {keep})"
              + ("; measuring again" if attempt < attempts - 1 else ""), file=sys.stderr)
    else:
        raise SystemExit(f"{a.out}: {attempts} attempt(s) over {a.max_drift_ppm:g} ppm drift; nothing saved")
    routes = cfg["routes"]
    if a.active:
        matrix = played.pop("calibration_outputs", {})
        routes = {n: [(d, out) for d, ch in rs for out in matrix.get(d, {}).get(ch, [])]
                  for n, rs in routes.items()}
    if destinations := audio_io.physical_destinations(routes, played.pop("output_pairs", {}),
                                                     played.pop("main_device", None)):
        cfg["physical_destinations"] = destinations
    extra = {"mic_ch": a.mic_ch, "det_ch": a.det_ch, "capture": rp, "time": time.time(), "note": a.note,
             "play_backend": "audivane", "measure_play": played}
    save(a.out, cfg, res, info, extra)
    print(summary(cfg, res, info))


def cmd_reprocess(a):
    with open(a.meta) as f:
        meta = json.load(f)
    cfg = meta["cfg"]
    cfg["targets"] = [tuple(t) for t in cfg["targets"]]
    fs, x = audio_io.read_wav(a.capture or meta["capture"])
    res, info = process.process(x, fs, cfg, meta["mic_ch"], meta["det_ch"])
    base = a.meta[:-5]
    save(base, cfg, res, info, {k: meta[k] for k in ("mic_ch", "det_ch", "capture", "time", "note", "play_backend", "measure_play")
                            if k in meta})
    print(summary(cfg, res, info))


def load(base):
    with open(base + ".json") as f:
        meta = json.load(f)
    z = np.load(base + ".npz")
    return meta, z


def read_cal_lines(lines):
    """REW-style calibration: lines of 'freq dB [phase]', other lines ignored."""
    fr, g = [], []
    for line in lines:
        p = line.replace(",", " ").split()
        try:
            v = [float(t) for t in p[:2]]
        except (ValueError, IndexError):
            continue
        if len(v) == 2:
            fr.append(v[0]); g.append(v[1])
    return np.array(fr), np.array(g)


def read_cal(path):
    """REW-style calibration file: lines of 'freq dB [phase]', other lines ignored."""
    with open(path) as f:
        return read_cal_lines(f)


def response(ir, fs, pre, cal=None, n=1 << 17):
    """Magnitude/phase with a short raised-cosine fade at both ends of the IR window."""
    h = ir.copy()
    fi = max(1, pre // 2)
    h[:fi] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(fi) / fi)
    fo = len(h) // 10
    h[-fo:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(fo) / fo)
    f = np.fft.rfftfreq(n, 1 / fs)
    H = np.fft.rfft(h, n) * np.exp(2j * np.pi * f * pre / fs)  # t=0 at the reference
    if cal is not None:
        cf, cg = cal
        H = H / 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log(cf), cg) / 20)
    return f, H


def cmd_report(a):
    meta, z = load(a.base)
    cfg, fs = meta["cfg"], meta["cfg"]["fs"]
    pre = meta["info"]["ir_pre_samples"]
    cal = read_cal(a.cal) if a.cal else None
    print(json.dumps({k: meta["info"][k] for k in ("drift_ppm", "ref_snr_db", "mic_peak_dbfs", "noise_rms_dbfs")}))
    fl = dsp.logspace_f(20, min(20000, cfg["f2"]), 24)
    curves = {}
    for name, t in meta["targets"].items():
        f, H = response(z[f"ir_{name}"], fs, pre, cal)
        p = dsp.smooth_oct(f, np.abs(H) ** 2, a.smooth, fl)
        mag = 10 * np.log10(p)
        ref = np.interp(1000, fl, mag)
        curves[name] = (mag, ref)
        dev = mag - ref
        thd = []
        for n in (2, 3):
            if f"h{n}_{name}" not in z:
                continue
            hh = z[f"h{n}_{name}"]
            c = t["harm_c"][str(n)]
            fh, Hh = response(hh, fs, c)
            ph = dsp.smooth_oct(fh, np.abs(Hh) ** 2, a.smooth, fl * n)
            thd.append(10 * np.log10(ph / p))
        band = (fl >= 20) & (fl <= 20000)
        msg = f"{name}: peak {t['peak_ms']:+.4f} ms, level@1k {ref:+.2f} dB, 20-20k dev {dev[band].min():+.3f}/{dev[band].max():+.3f} dB"
        if thd:
            i1k = np.argmin(np.abs(fl - 1000))
            msg += "  H2@1k {:.0f} dB H3@1k {:.0f} dB".format(thd[0][i1k], thd[1][i1k] if len(thd) > 1 else np.nan)
        print(msg)
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(11, 8))
        for name, (mag, ref) in curves.items():
            ax[0].semilogx(fl, mag - (ref if a.norm else 0), label=name)
            ir = z[f"ir_{name}"]
            tt = (np.arange(len(ir)) - pre) / fs * 1e3
            e = dsp.db(np.abs(ir) / np.max(np.abs(ir)))
            ax[1].plot(tt, e, lw=0.6, label=name)
        ax[0].set(xlabel="Hz", ylabel="dB", title=f"{a.base}  (1/{a.smooth} oct)", xlim=(20, 20000))
        ax[0].grid(True, which="both", alpha=0.3); ax[0].legend()
        ax[1].set(xlabel="ms from reference", ylabel="dB (ETC)", ylim=(-120, 3), xlim=(-5, 300))
        ax[1].grid(True, alpha=0.3); ax[1].legend()
        fig.tight_layout(); fig.savefig(a.png, dpi=110)
        print("wrote", a.png)


def parse_names(s):
    return {name.strip(): int(ch) for name, ch in parse_targets(s)}


def cmd_conv_item(a):
    try:
        item = export.item_from_files(a.filters, parse_names(a.inputs), parse_names(a.outputs),
                                      name=a.name, gain_db=a.gain_db, copy_to=a.copy_to)
    except (ValueError, OSError) as e:
        raise SystemExit(f"conv-item: {e}")
    text = export.dump(item)
    if a.json_out:
        with open(a.json_out, "w") as f:
            f.write(text + "\n")
        print("wrote", a.json_out, file=sys.stderr)
    else:
        print(text)
    try:
        print(export.conv_set_command(item, a.avdsp), file=sys.stderr)
    except ValueError as e:
        print(f"(no avdsp line: {e})", file=sys.stderr)


# design flags that need a sub (an S target): refused on a session without one
SUB_ONLY = ("xo_hz", "xo_search", "xo_order", "sub_delay_range", "bass_opt", "bass_opt_tol", "bass_opt_cross",
            "follower", "sub_inputs", "sub_level", "sub_level_max", "listener_bass")


def cmd_design(a):
    """One design for every session: with a sub target (S, on a follower) the three-source
    design; without one each main is a full-range speaker (the same per-channel steps)."""
    from . import design3, design3_run
    if not design3.session_has_sub(a.session, design3_run.design_positions(a)):
        dflt = getattr(a, "_design_defaults", {})
        bad = [k for k in SUB_ONLY if k in dflt and getattr(a, k, dflt[k]) != dflt[k]]
        if "xo_hz" in bad and design3.session_has_in_path_sub(a.session):
            if not 0 < a.xo_hz < design3.FS / 2:
                raise SystemExit("--xo-hz must be a positive hardware crossover below Nyquist")
            bad.remove("xo_hz")
        if bad:
            raise SystemExit("this session has no sub (no S target): each main is designed as a full-range "
                             "speaker, so these need a sub: " + ", ".join("--" + k.replace("_", "-") for k in bad))
    design3_run.run_design3(a)


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


def design_flags():
    """{flag: takes a value} of `roomcal design`'s options (for the UI's free-text args)."""
    sub = next(x for x in build_parser()._actions if isinstance(x, argparse._SubParsersAction))
    g = sub.choices["design"]
    return {s: x.nargs != 0 for x in g._actions for s in x.option_strings if s.startswith("--")}


def build_parser():
    p = argparse.ArgumentParser(prog="roomcal")
    sub = p.add_subparsers(dest="cmd", required=True)

    from . import ears, ear_filters
    ears.add_parser(sub)
    ear_filters.add_parser(sub)

    m = sub.add_parser("measure", help="play sweeps, record, extract time-referenced IRs")
    m.add_argument("--out", required=True, help="output base path (writes .json/.npz)")
    m.add_argument("--targets", default="L=0,R=1",
                   help="name=channel,... on the Audivane main device")
    m.add_argument("--target", action="append", type=parse_route, default=[], metavar="NAME=DEV:CH[+DEV:CH]",
                   help="a target on Audivane output DEV ('master' or a "
                        "follower's device, e.g. hw:CARD=USB_1,DEV=0), channel CH; repeat per target, "
                        "in place of --targets. Several routes joined by '+' all play the target's "
                        "sweep (with --active: one input through several devices' chains)")
    m.add_argument("--ref", default="L", help="target name or play channel for the timing chirp")
    m.add_argument("--fs", type=int, default=48000)
    m.add_argument("--avdsp", default=os.environ.get("ROOMCAL_AVDSP", "avdsp"),
                   help="avdsp executable (default $ROOMCAL_AVDSP or avdsp)")
    m.add_argument("--avdsp-socket", default=os.environ.get("ROOMCAL_AVDSP_SOCKET"),
                   help="Audivane control socket (default $ROOMCAL_AVDSP_SOCKET, else avdsp's own "
                        "default: $AUDIVANE_DSP_SOCKET or $XDG_RUNTIME_DIR/audivane-dsp.sock)")
    m.add_argument("--max-drift-ppm", type=float, default=200.0,
                   help="a run whose measured clock drift exceeds this is redone (up to twice)")
    m.add_argument("--active", action="store_true",
                   help="play through the chain (verification), not bypassed")
    m.add_argument("--lead-in-ms", type=float, default=None,
                   help="keepalive alone before the file (avdsp default 2000)")
    m.add_argument("--after", type=float, default=1.5,
                   help="seconds to keep capturing after playback")
    m.add_argument("--cap-backend", choices=["alsa", "pw"], default="alsa")
    m.add_argument("--cap-dev", default=None,
                   help="capture device; required with --cap-backend alsa (for example hw:CARD=USB,DEV=0)")
    m.add_argument("--cap-ch", type=int, default=10)
    m.add_argument("--mic-ch", type=int, default=0)
    m.add_argument("--det-ch", type=int, default=None, help="capture channel for the timing chirp (default: mic)")
    m.add_argument("--f1", type=float, default=10.0)
    m.add_argument("--f2", type=float, default=20000.0)
    m.add_argument("--sweep-len", type=float, default=6.0)
    m.add_argument("--repeats", type=int, default=2)
    m.add_argument("--level", type=float, default=-12.0, help="sweep peak, dBFS")
    m.add_argument("--ref-level", type=float, default=None)
    m.add_argument("--preroll", type=float, default=2.0)
    m.add_argument("--preroll-db", type=float, default=-50.0)
    m.add_argument("--gap", type=float, default=2.5)
    m.add_argument("--keepalive-db", type=float, default=-100.0,
                   help="Audivane keepalive noise under the stimulus (-140 to -60 dBFS); 'nan' disables it")
    m.add_argument("--peak-cap", type=float, default=None, metavar="DB",
                   help="no stimulus sample (with Audivane's keepalive under it) above DB dBFS: a preroll, "
                        "chirp or sweep that would peak higher is scaled down (the measurement UI passes its "
                        "level). Default: no cap")
    m.add_argument("--run-id", default=None, metavar="ID",
                   help="play as this reserved run (from `avdsp ctl measure reserve`; "
                        "it plays once, so no drift retry), or '-' to print '" + audio_io.RESERVE_MARK + "' once "
                        "the capture runs and read 'id ID' (or 'refuse WHY') from stdin, per attempt. "
                        "Default: an unscoped play")
    m.add_argument("--ceiling-dbfs", type=float, default=None, metavar="DB",
                   help="with --run-id: Audivane ends the run (over_ceiling) before its output peaks over DB dBFS")
    m.add_argument("--expect-main-device", default=None, metavar="NAME",
                   help="with --run-id: Audivane refuses the run unless NAME is still its main device")
    m.add_argument("--expect-output-pair", action="append", default=[], metavar="DEVICE:LEFT:RIGHT",
                   help="with --run-id: require this physical channel pair, once per routed device")
    m.add_argument("--expect-calibration-revision", default=None, metavar="REV",
                   help="with --run-id and --active: Audivane refuses the run unless this calibration revision "
                        "plays")
    m.add_argument("--note", default="")
    m.set_defaults(fn=cmd_measure)

    r = sub.add_parser("reprocess", help="re-run the analysis on a saved capture")
    r.add_argument("meta", help="path to the measurement .json")
    r.add_argument("--capture", default=None)
    r.set_defaults(fn=cmd_reprocess)

    q = sub.add_parser("report", help="print and plot a measurement")
    q.add_argument("base", help="measurement base path (without .json)")
    q.add_argument("--cal", default=None, help="mic calibration file")
    q.add_argument("--smooth", type=int, default=6)
    q.add_argument("--png", default=None)
    q.add_argument("--norm", action="store_true")
    q.set_defaults(fn=cmd_report)

    c = sub.add_parser("conv-item", help="package FIR WAVs as an Audivane convolution matrix item",
                       description="Writes the item JSON (Audivane's ConvolutionConfig with a 'matrix') "
                                   "and prints the matching 'avdsp ctl conv set' line on stderr. "
                                   "out_j = sum_i F_ji * in_i; one item is one device's chain.")
    c.add_argument("filters", nargs="+", metavar="IN:OUT[:CH]=FILE.wav",
                   help="filter from input IN to output OUT (names from --inputs/--outputs, or "
                        "indices); CH: the WAV's channel, else the file must be mono. "
                        "e.g. L:L=f_ll.wav R:R=f_rr.wav")
    c.add_argument("--inputs", default="L=0,R=1", help="input channel names (default L=0,R=1)")
    c.add_argument("--outputs", default="L=0,R=1", help="output channel names (default L=0,R=1)")
    c.add_argument("--name", default=None)
    c.add_argument("--gain-db", type=float, default=0.0)
    c.add_argument("--copy-to", default=None, help="rewrite each filter there as a mono float WAV F_<OUT><IN>.wav")
    c.add_argument("--json-out", default=None, help="write the item here (default stdout)")
    c.add_argument("--avdsp", default=os.environ.get("ROOMCAL_AVDSP", "avdsp"), help="binary name in the printed line")
    c.set_defaults(fn=cmd_conv_item)

    g = sub.add_parser("design", help="design room-correction filters from a multi-position session "
                       "and write the report and one Audivane calibration bundle per variant")
    g.add_argument("session", help="folder with pNN.json/.npz measurements (roomcal measure)")
    g.add_argument("--out", default=None, help="writes OUT/report/ and OUT/bundles/<variant>/ (default: the session)")
    g.add_argument("--variants", default=None, help="full, minphase or both (default both)")
    g.add_argument("--label", default="Room calibration", help="bundle label prefix (the variant is appended)")
    g.add_argument("--positions", default=None, metavar="LIST",
                   help="the measurements to design from, comma-separated names relative to the session "
                        "(default: every pNN there)")
    g.add_argument("--cal", default=None, metavar="FILE",
                   help="mic calibration (lines of 'frequency dB') removed from every response (default: the "
                        "session's mic-cal.txt when there; 'none': no calibration)")
    g.add_argument("--centre", default="p01", help="the centre position (weighted)")
    g.add_argument("--centre-weight", type=float, default=2.0)
    g.add_argument("--target-csv", metavar="FILE",
                   help="frequency_hz,gain_db CSV or .avcapture profile in place of tilt and bass shelf "
                        "(log-frequency interpolation, endpoints held)")
    g.add_argument("--tilt", type=float, default=-0.7, help="target slope, dB/octave re 1 kHz")
    g.add_argument("--bass-shelf", type=float, default=0.0, help="extra target level below ~120 Hz, dB")
    g.add_argument("--bass-shelf-band", default="80,200", metavar="LO,HI",
                   help="the shelf is full below LO and gone above HI (Hz)")
    g.add_argument("--hf-no-boost-above", type=float, default=0.0, metavar="HZ",
                   help="never boost above HZ (cuts still apply)")
    g.add_argument("--hf-balance-from", type=float, default=0.0, metavar="HZ",
                   help="match L/R above HZ by cutting the louder channel")
    g.add_argument("--direct-balance", default="", metavar="LO,HI",
                   help="match L/R on the direct sound from LO Hz (to HI, or to --hf-balance-from)")
    g.add_argument("--lr-equal-from", type=float, default=0.0, metavar="HZ",
                   help="from HZ up give L and R the same broad level (no broad L/R cut; finer detail stays)")
    g.add_argument("--lr-equal-oct", type=float, default=1.0, metavar="OCT",
                   help="with --lr-equal-from: smoothing of the L/R difference removed; 0 = identical L/R filters")
    g.add_argument("--lr-keep", type=float, default=0.0, metavar="FRAC",
                   help="with --lr-equal-from: keep this fraction of the measured L/R difference (0.5: half)")
    g.add_argument("--ring-cut", type=float, default=0.0, metavar="DB",
                   help="decay-aware bass cuts per channel (modes that ring long; a late tail that stands out), at most DB")
    g.add_argument("--ring-tail-frac", type=float, default=0.5, metavar="F",
                   help="with --ring-cut: cut this fraction of a tail excess (dB per dB)")
    g.add_argument("--ring-floor", type=float, default=2.0, metavar="DB",
                   help="with --ring-cut: never cut the response more than DB under the target (-1: no floor)")
    g.add_argument("--ring-methods", default="modal,tail", metavar="LIST", help="with --ring-cut: modal, tail or both")
    g.add_argument("--modal-eq", action="store_true",
                   help="modal equalization: shorten the decay of bass modes that ring longer than the room "
                        "(pole-zero sections from the poles common to all positions; takes over --ring-cut's modal part)")
    g.add_argument("--modal-band", default="30,300", metavar="LO,HI", help="with --modal-eq: modes corrected in LO..HI Hz")
    g.add_argument("--modal-t60", type=float, default=0.0, metavar="S",
                   help="with --modal-eq: target decay (s); 0 = the room's bass T60 from the data")
    g.add_argument("--modal-max-cut", type=float, default=10.0, metavar="DB",
                   help="with --modal-eq: deepest cut of one mode's section")
    g.add_argument("--ear-balance", default="", metavar="LO,HI",
                   help="balance mono at the two ear positions (from the side spots) over LO..HI Hz")
    g.add_argument("--align-lr", action="store_true",
                   help="delay the main that arrives first at the centre position, so both arrive together there")
    g.add_argument("--align-lr-ms", type=float, default=0.0, metavar="MS",
                   help="with --align-lr: the seat's R-minus-L arrival (ms), e.g. from a later measurement")
    g.add_argument("--balance-at", default="", metavar="NPZ",
                   help="with --direct-balance: match L/R at this measured spot (the seat) instead of over the positions")
    g.add_argument("--listener", default="", metavar="JSON",
                   help="listener balance: personal L/R offsets per band ({bands: [{lo, hi, db}]}; db > 0 moves the image left)")
    g.add_argument("--listener-bass", action="store_true",
                   help="with a sub: apply the listener balance below the crossover too (default: above it only, the bass there being mono)")
    g.add_argument("--notch", action="append", default=[], metavar="CH:HZ:DB:OCT",
                   help="cut one channel (L or R) by DB at HZ, OCT octaves wide; repeat for more")
    g.add_argument("--lr-trim", type=float, default=0.0, metavar="DB",
                   help="by ear: cut the right by DB (negative: the left), all bands")
    g.add_argument("--hf-trend", action="store_true",
                   help="correct the treble's slope above 6 kHz too (not only its peaks and dips)")
    g.add_argument("--boost-max", type=float, default=4.0, help="largest bass boost, dB")
    g.add_argument("--peak-cap", type=float, default=4.0, help="largest filter gain, dB")
    g.add_argument("--mono-weight", type=float, default=0.5,
                   help="bass design: share of the L+R sum in each channel's response (0: per channel only)")
    g.add_argument("--balance", action="store_true",
                   help="without a sub: also match L and R in the bass (cut the louder channel to the quieter, "
                        "1/3 octave); ignored with a sub (the bass below the crossover is mono)")
    g.add_argument("--delay-ms", type=float, default=30.0, help="bulk delay (latency) of every variant")
    g.add_argument("--taps", type=int, default=32768)
    g.add_argument("--output-headroom", type=float, default=None, metavar="DB",
                   help="the player's output headroom (output.headroom_db, default 3 there): warn when a "
                        "filter row needs more (clipping with the limiter off)")
    g.add_argument("--no-plots", action="store_true")
    g.add_argument("--cuda", type=int, default=None, metavar="DEVICE",
                   help="accelerate offline design on this visible CUDA device (default: CPU)")
    g.add_argument("--xo-hz", type=float, default=None,
                   help="design crossover for a separate sub (default search 60-120 Hz). With a declared "
                        "in-path sub, give its hardware crossover frequency for the dip check")
    g.add_argument("--xo-search", action="store_true",
                   help="with a sub: search the crossover again even if this session has one cached")
    g.add_argument("--xo-order", type=int, default=4, choices=[2, 4], help="with a sub: Linkwitz-Riley order")
    g.add_argument("--sub-delay-range", default="", metavar="LO,HI",
                   help="with a sub: search its delay re the mains only in LO..HI ms (default -20,20)")
    g.add_argument("--sub-inputs", choices=["both-from-one"],
                   help="send to both equivalent follower inputs using an S take that drove just one")
    g.add_argument("--sub-level", type=float, default=None, metavar="DB",
                   help="with a sub: its level step in dB (in its filters; default: found from the data, the step "
                        "that puts the median of the bass below the crossover on the target)")
    g.add_argument("--sub-level-max", type=float, default=6.0, metavar="DB",
                   help="with a sub: the largest level step found from the data (default 6)")
    g.add_argument("--bass-opt", action="store_true",
                   help="with a sub: optimise the three bass sources jointly (per-source gain, polarity, delay, "
                        "PEQs below the crossover; seat spread and modal decay) instead of the plain alignment")
    g.add_argument("--bass-opt-tol", type=float, default=None, metavar="DB",
                   help="with --bass-opt: how much worse (dB) the late re early energy may get than the plain "
                        "crossover's in 35-160 Hz (default 1); also tries a blend at 0.1")
    g.add_argument("--bass-opt-cross", action="store_true",
                   help="with --bass-opt: each main also plays the other channel's bass (matrix cross terms)")
    g.add_argument("--follower", default=None,
                   help="with a sub: the follower device in the bundle (default: the session's route for S)")
    g.set_defaults(fn=cmd_design, _design_defaults={x.dest: x.default for x in g._actions})

    from . import snapshot
    snap = sub.add_parser("snapshot", help="capture or compare numeric design results")
    actions = snap.add_subparsers(dest="snapshot_action", required=True)
    create = actions.add_parser("create", help="capture a finished design")
    create.add_argument("design", type=Path, help="design output folder")
    create.add_argument("--out", required=True, type=Path, help="snapshot JSON file")
    create.add_argument("--session", type=Path, help="measurement folder override for a moved session")
    create.add_argument("--centre", help="centre position override for an older report")
    create.set_defaults(fn=snapshot.run_create)
    diff = actions.add_parser("compare", help="compare two snapshots")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    diff.add_argument("--tolerance", action="append", default=[], type=snapshot.parse_tolerance,
                      metavar="METRIC=ABS", help="override the absolute tolerance for a metric (repeatable)")
    diff.set_defaults(fn=snapshot.run_compare)

    v = sub.add_parser("verify", help="compare measurements made through a loaded bundle (measure --active) "
                       "with the design's prediction for the same positions")
    v.add_argument("predicted", help="the design's report/predicted.npz")
    v.add_argument("measurements", nargs="+", help="measurement base paths named like the design's positions (pNN)")
    v.add_argument("--variant", default="full")
    v.add_argument("--png", default=None)
    v.add_argument("--json", default=None, metavar="FILE", help="also write the table and the curves as JSON")
    v.add_argument("--cal", default=None, metavar="FILE",
                   help="mic calibration removed from the measurements (default: the one the design used, "
                        "kept in predicted.npz; 'none': no calibration)")
    v.set_defaults(fn=lambda a: __import__("roomcal.design_run", fromlist=["x"]).run_verify(a))

    u = sub.add_parser("ui", help="the measurement web UI: setup, measure, design, load and verify from a "
                       "browser or a phone on the same network")
    u.add_argument("--dir", default=None, help="sessions folder (default $XDG_DATA_HOME/roomcal, "
                   "usually ~/.local/share/roomcal)")
    u.add_argument("--port", type=int, default=8790, help="port (taken: the next free one; 0: any free port)")
    u.add_argument("--local", action="store_true", help="listen on 127.0.0.1 only (no phone; for a proxy or "
                   "embedding)")
    u.add_argument("--no-browser", action="store_true", help="do not open the desktop browser")
    u.add_argument("--new-key", action="store_true", help="make a new access key (old links and bookmarks stop "
                   "working); the key is kept in $XDG_CONFIG_HOME/roomcal/key")
    u.add_argument("--https", nargs=2, default=None, metavar=("CERT", "KEY"),
                   help="serve HTTPS with this certificate and key (PEM)")
    u.add_argument("--dry-run", default=None, metavar="SESSION",
                   help="no sound: runs are replayed from SESSION (a folder of pNN runs), or made up from "
                        "the entered room with 'synthetic'")
    u.set_defaults(fn=lambda a: __import__("roomcal.server.http", fromlist=["x"]).main(a))

    return p


if __name__ == "__main__":
    main()
