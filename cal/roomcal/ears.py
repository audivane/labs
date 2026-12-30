"""Simultaneous paired microphone acquisition on one sweep timeline."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

from . import audio_io, design, dsp, process, quality, signals

FS = 48000
PRE_S = 0.03
DIRECTIONAL = ("direction", "reference")
MAX_LEVEL = -12


def default_level(kind):
    return -40 if kind == "headphone" else MAX_LEVEL


def add_parser(sub):
    p = sub.add_parser("ears", allow_abbrev=False, help="measure two ears together or simulate a take offline")
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--demo", action="store_true", help="generate and analyse a synthetic recording, no devices")
    modes.add_argument("--generate", action="store_true", help="write stimulus only, no devices")
    modes.add_argument("--process-recording", type=Path, metavar="WAV", help="analyse an existing take, no devices")
    modes.add_argument("--capture", action="store_true", help="record and PLAY one reserved run, never retry")
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--kind", choices=("brir", "headphone", *DIRECTIONAL), default="brir")
    p.add_argument("--placement", choices=("open_entrance", "blocked_canal"))
    p.add_argument("--position", nargs=3, type=float, action="append", metavar=("AZ", "EL", "M"),
                   help="per source, left first, azimuth positive left, elevation degrees, distance metres")
    p.add_argument("--setup-id", help="stable identifier for matched hardware, routing and geometry")
    p.add_argument("--gain-note", help="record playback and input gains, including mic sensitivity offsets")
    p.add_argument("--cal-left", type=Path, help="left microphone frequency and response dB table")
    p.add_argument("--cal-right", type=Path, help="right microphone frequency and response dB table")
    p.add_argument("--gate-ms", nargs=2, type=float, metavar=("START", "END"),
                   help="direction/reference only, relative to electrical timing zero")
    p.add_argument("--level", type=float, help="sweep and chirp peak dBFS, default -12 (-40 for headphones)")
    p.add_argument("--mic-left", type=int, default=0, help="zero-based recording channel")
    p.add_argument("--mic-right", type=int, default=1, help="zero-based recording channel")
    p.add_argument("--det-ch", type=int, help="shared timing input, defaults to left mic or 2 for direction/reference")
    live = p.add_argument_group("one-shot capture")
    live.add_argument("--run-id", help="existing avdsp measurement reservation ID")
    live.add_argument("--expect-main-device", help="expected Audivane playback device")
    live.add_argument("--expect-output-pair", type=int, nargs=2, metavar=("LEFT", "RIGHT"),
                      help="confirmed zero-based physical output channels on the main device")
    live.add_argument("--ceiling-dbfs", type=float, help="explicit Audivane output ceiling in dBFS")
    live.add_argument("--cap-backend", choices=("alsa", "pw"), default="alsa")
    live.add_argument("--cap-dev", help="explicit recording device")
    live.add_argument("--cap-ch", type=int, help="recording channel count, defaults to highest used index + 1")
    live.add_argument("--avdsp", default=os.environ.get("ROOMCAL_AVDSP", "avdsp"))
    live.add_argument("--avdsp-socket", default=os.environ.get("ROOMCAL_AVDSP_SOCKET"))
    p.set_defaults(fn=run)


def _calibration(path):
    from .cli import read_cal
    freq, gain = read_cal(path)
    if (len(freq) < 2 or not np.isfinite(freq).all() or freq[0] <= 0 or np.any(np.diff(freq) <= 0)
            or not np.isfinite(gain).all() or np.any(np.abs(gain) > 60)):
        raise ValueError(f"{path} needs increasing positive frequencies and finite response within +/-60 dB")
    return freq, gain


def _plan(a):
    directional = a.kind in DIRECTIONAL
    sources = "L" if directional else "LR"
    mics = [a.mic_left, a.mic_right]
    det = a.det_ch if a.det_ch is not None else (2 if directional else mics[0])
    count = max(*mics, det) + 1
    if len(set(mics)) != 2 or min(*mics, det) < 0 or count > 64:
        raise ValueError("use distinct left/right mic inputs and channel indices in 0..63")
    if directional and det in mics:
        raise ValueError("direction/reference need a separate electrical timing channel")
    if a.level is None:
        a.level = default_level(a.kind)
    if not -120 <= a.level <= MAX_LEVEL:
        raise ValueError("--level must be between -120 and -12 dBFS")
    if a.capture:
        if not (a.run_id == "-" and getattr(a, "_server_reserve", False)) and (
                not (a.run_id or "").strip() or a.run_id.strip().startswith("-")):
            raise ValueError("--capture requires a reserved --run-id")
        if not (a.expect_main_device or "").strip() or not (a.cap_dev or "").strip():
            raise ValueError("--capture requires --expect-main-device and --cap-dev")
        if a.expect_main_device.strip() == "master" or not audio_io.valid_output_pair(a.expect_output_pair):
            raise ValueError("provide a resolved main device and --expect-output-pair LEFT RIGHT")
        if a.ceiling_dbfs is None or not a.level <= a.ceiling_dbfs <= MAX_LEVEL:
            raise ValueError("--capture requires --ceiling-dbfs between --level and -12 dBFS")
        if a.cap_ch is not None and not count <= a.cap_ch <= 64:
            raise ValueError("--cap-ch must include every used channel and be at most 64")
    if a.demo:
        if a.cal_left or a.cal_right:
            raise ValueError("--demo uses synthetic flat calibration")
        a.placement = a.placement or "open_entrance"
        a.setup_id = a.setup_id or "synthetic"
        a.gain_note = a.gain_note or "synthetic unity inputs"
        a.position = a.position or ([[30, 0, 1]] if directional else [[30, 0, 1], [-45, 0, 1]])
        if directional and not a.gate_ms:
            a.gate_ms = [0, 10]
    if not a.placement or not (a.setup_id or "").strip() or not (a.gain_note or "").strip():
        raise ValueError("supply --placement, --setup-id and --gain-note")
    if len(a.position or []) != len(sources):
        raise ValueError(f"supply one --position per source ({len(sources)} required)")
    for az, el, distance in a.position:
        if not (-180 <= az <= 180 and -90 <= el <= 90 and 0 < distance and np.isfinite(distance)):
            raise ValueError("invalid --position, expected azimuth +/-180, elevation +/-90, positive metres")
    if directional:
        if not a.gate_ms or not -30 <= a.gate_ms[0] < a.gate_ms[1] <= 500 or a.gate_ms[1] - a.gate_ms[0] < 1:
            raise ValueError("supply --gate-ms START END within -30..500 ms, at least 1 ms wide")
    elif a.gate_ms:
        raise ValueError("--gate-ms is for direction/reference only")
    if a.demo:
        cals = [None, None]
    else:
        if not (a.cal_left and a.cal_right):
            raise ValueError("supply both --cal-left and --cal-right")
        cals = [_calibration(path) for path in (a.cal_left, a.cal_right)]

    # Channel 1 carries only electrical sync in the single-source arrangement.
    # Leave resampling headroom even when the ceiling equals the requested
    # level. The sweep event log retains its actual amplitude for inversion.
    peak_db = min(a.level, a.ceiling_dbfs - .2) if a.capture else a.level
    cfg = dict(fs=FS, play_ch=2, targets=list(zip(sources, range(len(sources)))), ref_ch=int(directional),
               f1=20, f2=20000, sweep_len=2, repeats=2, level_db=a.level, ref_level_db=a.level,
               preroll_s=0, noise_s=1, gap_s=1.25, tail_s=0.5, peak_cap=10 ** (peak_db / 20))
    info = dict(fs=FS, kind=a.kind, placement=a.placement, setup_id=a.setup_id, gain_note=a.gain_note,
                level_db=float(a.level), positions=a.position, mic_channels=mics, det_ch=det,
                timing="acoustic" if det in mics else "external", gate_ms=a.gate_ms or [],
                calibration_id=":".join(design.cal_id(c) or "flat" for c in cals),
                synthetic=a.demo)
    return cfg, info, cals


def _demo(stim, info):
    """Exercise the same deconvolution and quality checks as a recording."""
    left, right = info["mic_channels"]
    det = info["det_ch"]
    cap = np.zeros((len(stim), max(left, right, det) + 1))
    for source, (az, el, distance) in enumerate(info["positions"]):
        centre = max(1, round(FS * (distance / 343)))
        lateral = np.sin(np.radians(az)) * np.cos(np.radians(el))
        if info["kind"] == "reference":
            lateral = 0
        # At headphone distances the near-side delay cannot precede the stimulus.
        itd = round(min(29, 2 * (centre - 1)) * lateral)
        for ch, delay, side in [(left, centre - itd // 2, 1), (right, centre + itd - itd // 2, -1)]:
            if not 0 < delay < len(stim):
                raise ValueError("demo source distance puts an arrival outside the recording")
            gain = 0.4 + side * 0.2 * lateral
            if info["kind"] == "headphone" and (ch == left) != (source == 0):
                gain *= 0.05
            cap[delay:, ch] += gain * stim[:-delay, source]
            if info["kind"] == "brir":
                echo = delay + 600
                cap[echo:, ch] += 0.1 * stim[:-echo, source]
    if det not in (left, right):
        cap[:, det] = stim[:, int(info["kind"] in DIRECTIONAL)]
    return cap


def _acquire(a, stim, info):
    out = a.out
    if a.capture:
        play = dict(routes=[("master", 0), ("master", 1)], run_id=a.run_id, active=False, keepalive_db=None,
                    expect_main_device=a.expect_main_device, expect_output_pair=a.expect_output_pair,
                    ceiling_dbfs=a.ceiling_dbfs,
                    avdsp=a.avdsp, socket=a.avdsp_socket)
        cap = dict(backend=a.cap_backend, device=a.cap_dev,
                   channels=a.cap_ch or 1 + max(*info["mic_channels"], info["det_ch"]))
        path, played = audio_io.play_record(stim, FS, play, cap, str(out))
        status = played["status"]
        # play_record already matches the reply against the actual id it received on stdin.
        if (not isinstance(status, dict) or status.get("result") != "done" or not status.get("run_id")
                or (a.run_id != "-" and status["run_id"] != a.run_id)):
            raise RuntimeError("reserved playback did not finish successfully")
        info.update(mode="capture", measure_play=played, capture=cap, ceiling_dbfs=a.ceiling_dbfs)
    elif a.demo:
        path = out / "rec.wav"
        wavfile.write(path, FS, _demo(stim, info).astype(np.float32))
        info.update(mode="demo")
    else:
        path = a.process_recording
        info.update(mode="process-recording")
    info["recording"] = str(path)
    fs, cap = audio_io.read_wav(path)
    if fs != FS or cap.shape[1] <= max(*info["mic_channels"], info["det_ch"]):
        raise ValueError("expected a simultaneous 48 kHz recording containing all selected channels")
    if len(cap) < len(stim) - FS // 2 or not np.isfinite(cap).all():
        raise ValueError("recording truncated or contains non-finite samples")
    return cap


def _sweep_snr(samples, events, stats, source):
    """Worst repeat's recorded RMS over the quiet lead, away from chirp and sweep edges."""
    def rms(start, end):
        scale = 1 + stats["drift_ppm"] * 1e-6
        lo, hi = [round(stats["refA_pos"] + (t - events["refA"]) * scale) for t in (start, end)]
        if not 0 <= lo < hi <= len(samples):
            raise ValueError("incomplete quiet lead or sweep")
        return np.sqrt(np.mean(samples[lo:hi] ** 2))

    noise = rms(events["noise"][0], events["noise"][1] - FS // 10)
    level = min(rms(sw["start"] + FS // 10, sw["start"] + events["sweep_n"] - FS // 10)
                for sw in events["sweeps"] if sw["target"] == source)
    return float(dsp.db(level / (noise + 1e-30)))


def _check_path(name, result, pre, snr, errors):
    repeats = result["irs"]
    peak = round(pre + result["peak_ms"] * FS / 1000)
    lags = process.early_repeat_lags(repeats, FS, peak)
    shift = lags.get((0, 1))
    if shift is None or abs(shift) > quality.MOVE_SAMPLES_48K:
        errors.append(f"{name} repeat movement or unresolved arrival")
    # Use both repeats. The weaker of the two must clear the late floor.
    floor = np.sqrt(np.mean(repeats[:, -FS // 10:] ** 2, axis=1))
    peaks = np.max(np.abs(repeats), axis=1)
    peak_to_tail = float(np.min(dsp.db(peaks / (floor + 1e-30))))
    if snr < 15:
        errors.append(f"{name} low sweep SNR")
    if peak_to_tail < 35:
        errors.append(f"{name} low peak-to-tail SNR")
    gain_change = float(np.diff(dsp.db(peaks))[0])
    if abs(gain_change) > 1:
        errors.append(f"{name} gain changed between repeats")
    return dict(peak_ms=result["peak_ms"], snr_db=snr, peak_to_tail_db=peak_to_tail,
                repeat_shift_samples=shift, gain_change_db=gain_change)


def _analyse(cap, cfg, info, cals, events, sweep, chirp):
    det = info["det_ch"]
    errors, warnings, paths, ears = [], [], {}, []
    left, right = info["mic_channels"]
    if not info["synthetic"] and np.array_equal(cap[:, left], cap[:, right]):
        errors.append("Identical left and right samples. Check for duplicated mono audio and record two independent inputs.")
    for ch in sorted({*info["mic_channels"], det}):
        if np.max(np.abs(cap[:, ch])) >= 10 ** (-0.5 / 20):
            errors.append(f"input {ch} clipped or within 0.5 dB of clipping")
    batch = process.SweepBatch(info["mic_channels"], sweep, chirp, events)
    for ear, ch, cal in zip("LR", info["mic_channels"], cals):
        result, stats = process.process(cap, FS, cfg, ch, det_ch=det, ir_pre_s=PRE_S, batch=batch,
                                        ir_len_s=1 if info["kind"] == "brir" else 0.5, harmonics=())
        pre = stats["ir_pre_samples"]
        if ear == "L":
            info.update(pre=pre, drift_ppm=stats["drift_ppm"], ref_snr_db=stats["ref_snr_db"],
                        refA_pos=stats["refA_pos"], refB_pos=stats["refB_pos"])
            if abs(stats["drift_ppm"]) > 200:
                errors.append("clock drift exceeds 200 ppm")
        elif any(info[key] != stats[key] for key in ("refA_pos", "refB_pos")):
            raise RuntimeError("ears do not share a timing reference")
        info.setdefault("inputs", {})[ear] = stats
        if not np.isfinite(stats["noise_rms_dbfs"]):
            raise ValueError("incomplete pre-sweep noise floor")
        irs = []
        for source, _ in cfg["targets"]:
            name = ear if info["kind"] in DIRECTIONAL else source + ear
            r = result[source]
            snr = _sweep_snr(cap[:, ch], events, stats, source)
            # Isolation is normal for headphones. Keep cross leakage as a
            # diagnostic without rejecting direct paths used for correction.
            advisory = info["kind"] == "headphone" and source != ear
            paths[name] = _check_path(name, r, pre, snr, warnings if advisory else errors)
            irs.append(r["ir"])
        if cal is not None:
            correction = design.cal_fir(cal)
            irs = [fftconvolve(ir, correction)[:len(ir)] for ir in irs]
        ears.append(irs)
    ir = np.stack(ears, axis=1)
    if info["kind"] == "headphone":
        # Both sources arriving at least 6 dB louder on the opposite ear
        # indicates swapped inputs or outputs. Do not design EQ from leakage.
        levels = np.linalg.norm(ir, axis=-1)
        if np.all(levels[[0, 1], [1, 0]] > 2*levels.diagonal()):
            errors.append("headphone paths appear reversed, check the left and right channels")
    if info["gate_ms"]:
        start, end = (pre + round(ms * FS / 1000) for ms in info["gate_ms"])
        fade = min(24, (end - start) // 4)
        for peak in np.argmax(np.abs(ir[0]), axis=1):
            if not start + fade <= peak < end - fade:
                errors.append("arrival outside flat part of shared gate")
        window = np.zeros(ir.shape[-1])
        window[start:end] = 1
        window[start:start + fade] = np.hanning(2 * fade)[:fade]
        window[end - fade:end] = window[start:start + fade][::-1]
        ir *= window
    if not np.isfinite(ir).all():
        raise ValueError("non-finite calibrated response")
    channels = ["L", "R"] if len(ir) == 1 else ["LL", "LR", "RL", "RR"]
    for left, right in zip(channels[::2], channels[1::2]):
        if info["kind"] == "headphone":
            continue
        dl, dr = (paths[name]["repeat_shift_samples"] for name in (left, right))
        if dl is not None and dr is not None and abs(dl - dr) > quality.MOVE_SAMPLES_48K:
            errors.append(f"{left}/{right} interaural delay changed between repeats")
    info.update(channels=channels, paths=paths, errors=errors, warnings=warnings, passed=not errors)
    return ir.astype(np.float32)


def _write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(a):
    try:
        cfg, info, cals = _plan(a)
        stim, sweep, chirp, events = signals.build(cfg)
        a.out.mkdir(parents=True, exist_ok=False)
        if not a.capture and not a.process_recording:
            wavfile.write(a.out / "stim.wav", FS, stim.astype(np.float32))
        if a.generate:
            _write_json(a.out / "stimulus.json", dict(info, cfg=cfg, events=events, mode="generate"))
            return
        cap = _acquire(a, stim, info)
        ir = _analyse(cap, cfg, info, cals, events, sweep, chirp)
        fields = ("fs", "pre", "kind", "placement", "positions", "setup_id", "level_db", "passed",
                  "timing", "det_ch", "mic_channels", "gain_note", "calibration_id", "gate_ms", "synthetic")
        np.savez(a.out / "capture.npz", ir=ir, **{key: info[key] for key in fields})
        _write_json(a.out / "capture.json", dict(info, cfg=cfg))
        if not info["passed"]:
            raise ValueError("capture rejected: " + ", ".join(info["errors"]))
        wavfile.write(a.out / "ir.wav", FS, ir.reshape(-1, ir.shape[-1]).T.copy())
        print(f"{a.out}  {' '.join(info['channels'])}  drift {info['drift_ppm']:+.2f} ppm")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"ears: {exc}") from exc


def _server_args(argv):
    """Private UI child. Ask its parent for a reservation only once the recorder runs."""
    from .cli import build_parser
    a = build_parser().parse_args(["ears", *argv])
    if not a.capture or a.run_id is not None:
        raise ValueError("expected a server-owned capture")
    a._server_reserve = True
    a.run_id = "-"
    if a.level is None:
        a.level = default_level(a.kind)
    a.ceiling_dbfs = a.level
    a.avdsp_socket = None  # same ctl endpoint the parent reserves and stops on
    return a


if __name__ == "__main__":
    import sys
    run(_server_args(sys.argv[1:]))
