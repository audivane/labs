"""Play sweeps through Audivane and record through ALSA or PipeWire."""
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np
from scipy.io import wavfile


def _write(path, fs, x):
    wavfile.write(path, fs, x.astype(np.float32))


def read_wav(path):
    fs, x = wavfile.read(path)
    if x.dtype == np.int32:
        x = x.astype(np.float64) / 2 ** 31
    elif x.dtype == np.int16:
        x = x.astype(np.float64) / 2 ** 15
    else:
        x = x.astype(np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return fs, x


def _rec_cmd(cap, fs, rp, dur=None):
    if cap["backend"] == "alsa":
        # 2 s buffer: a busy system can overrun the default buffer, dropping capture
        # frames mid-sweep and skewing the clock drift estimate.
        cmd = ["arecord", "-q", "-D", cap["device"], "-c", str(cap["channels"]), "-f", "S32_LE",
               "-r", str(fs), "-t", "wav", "--buffer-time=2000000", "--period-time=50000"]
        if dur is not None:
            cmd += ["-d", str(math.ceil(dur))]
        return cmd + [rp]
    cmd = ["pw-record", "--rate", str(fs), "--channels", str(cap["channels"]), "--format", "f32"]
    if cap.get("device"):
        cmd += ["--target", cap["device"]]
    return cmd + [rp]


def _stop(rec, timeout=10):
    if rec.poll() is None:
        rec.send_signal(signal.SIGINT)
        try:
            rec.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rec.kill()
            rec.wait()


RESERVE_MARK = "@roomcal reserve"   # `--run-id -`: the line asking the caller for a run id


def avdsp_ctl(play):
    cmd = [play.get("avdsp") or "avdsp", "ctl"]
    if play.get("socket"):
        cmd += ["--socket", play["socket"]]
    return cmd


def avdsp_measure_cmd(play, stim_path, run_id=None):
    """The `avdsp ctl measure play` command line for play dict `play`:
    routes [(device, channel)] in stimulus column order, avdsp, socket, active, keepalive_db,
    and with run_id (from `avdsp ctl measure reserve`) ceiling_dbfs, expect_main_device and
    expect_calibration_revision."""
    cmd = avdsp_ctl(play) + ["measure", "play", stim_path, "--json"]
    for dev, ch in play["routes"]:
        cmd += ["--route", f"{dev}:{ch}"]
    if play.get("active"):
        cmd += ["--active"]
    if run_id is not None:
        cmd += ["--id", run_id]
        if play.get("ceiling_dbfs") is not None:
            ceiling = play["ceiling_dbfs"]
            # Paired takes pin this to the requested level. Six significant
            # digits could round it upward, above the confirmed ceiling.
            value = str(float(ceiling)).removesuffix(".0") if "expect_output_pair" in play else f"{ceiling:g}"
            cmd += ["--ceiling-dbfs", value]
        if play.get("expect_main_device"):
            cmd += ["--expect-main-device", play["expect_main_device"]]
        for pair in play.get("expect_output_pairs", ()):
            cmd += ["--expect-output-pair", pair]
        if "expect_output_pair" in play:
            left, right = play["expect_output_pair"]
            cmd += ["--expect-output-pair", f"{play['expect_main_device']}:{left}:{right}"]
        if play.get("expect_calibration_revision"):
            cmd += ["--expect-calibration-revision", play["expect_calibration_revision"]]
    ka = play.get("keepalive_db")
    if ka is None or not math.isfinite(ka):
        cmd += ["--no-keepalive"]
    else:
        cmd += ["--keepalive-db", f"{ka:g}"]
    if play.get("lead_in_ms") is not None:
        cmd += ["--lead-in-ms", f"{play['lead_in_ms']:g}"]
    return cmd


def ask_run_id():
    """`--run-id -`: prints RESERVE_MARK on stdout once the capture runs and reads the
    caller's answer from stdin: `id <ID>` or `refuse <why>` (SystemExit)."""
    print(RESERVE_MARK, flush=True)
    line = sys.stdin.readline().strip()
    if line.startswith("id ") and line[3:].strip():
        return line[3:].strip()
    raise SystemExit("not played: " + (line[7:].strip() if line.startswith("refuse ") else "no run id"))


def run_avdsp(argv, timeout=10):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", str(e)


def avdsp_status(ctl, run=run_avdsp):
    code, out, err = run([*ctl, "--json", "status"])
    if code != 0:
        return None, (err.strip() or out.strip() or f"avdsp exited {code}")[:300]
    try:
        status = json.loads(out)
    except ValueError:
        status = None
    if not isinstance(status, dict):
        return None, "avdsp ctl --json status printed no status object"
    if "output_channels" not in status:
        # Older daemons expose the main pair separately through ctl device.
        status["output_channels"] = None
        code, out, _ = run([*ctl, "--json", "device"])
        if code == 0:
            try:
                device = json.loads(out)
                if device["device"] == status.get("device"):
                    status["output_channels"] = device["output_channels"]
            except (ValueError, TypeError, KeyError):
                pass
    elif status["output_channels"] is None:
        status["output_channels"] = [0, 1]
    return status, None


def valid_output_pair(pair):
    return (isinstance(pair, (list, tuple)) and len(pair) == 2
            and all(type(c) is int and 0 <= c < 64 for c in pair) and pair[0] != pair[1])


def calibration_follower_bindings(names, calibration):
    """Audivane reports the follower parts in manifest order, even when removed."""
    parts = (calibration or {}).get("devices")
    if not names:
        return {}
    if not isinstance(parts, list) or any(not isinstance(part, dict) for part in parts):
        return None
    followers = [part for part in parts if part.get("role") == "follower"]
    if len(followers) != len(names) or any(part.get("installed") is not True for part in followers):
        return None
    devices = [part.get("device") for part in followers]
    if any(not isinstance(device, str) or not device or device == "master" for device in devices):
        return None
    if len(set(devices)) != len(devices):
        return None
    return dict(zip(names, devices))


def calibration_outputs(parts, bindings):
    """The outputs reached by each input on each installed device."""
    outputs = {}
    for part in parts:
        device = "master" if part["role"] == "master" else bindings[part["device"]]
        matrix = {}
        for entry in part["matrix"]:
            matrix.setdefault(entry["in"], set()).add(entry["out"])
        outputs[device] = {ch: sorted(destinations) for ch, destinations in matrix.items()}
    return outputs


def active_calibration_outputs(calibration, main):
    """Best effort for standalone CLI takes. The UI uses its confirmed destinations."""
    if not isinstance(calibration, dict) or not calibration.get("enabled") or not calibration.get("path"):
        return {}
    try:
        with open(calibration["path"]) as fh:
            parts = json.load(fh)["devices"]
        followers = [p["device"] for p in parts if p["role"] == "follower"]
        bindings = calibration_follower_bindings(followers, calibration)
        if bindings is None:
            return {}
        outputs = calibration_outputs(parts, bindings)
    except (OSError, TypeError, KeyError, ValueError):
        return {}
    if "master" in outputs and main:
        outputs[main] = outputs["master"]
    return outputs


def routed_output_pairs(status, routes):
    """{device: [left, right]} output pairs of the routed devices in an `avdsp ctl status`
    snapshot. Audivane omits an unset follower pair, which means channels 0 and 1."""
    main = status.get("device")
    routed = {main if d == "master" else d for d, _ in routes}
    followers = (status.get("outputs") or {}).get("followers") or []
    pairs = {f["device"]: f.get("output_channels") or [0, 1] for f in followers if f.get("device") in routed}
    if main and main in routed:
        pairs[main] = status.get("output_channels")
    return pairs


def physical_destinations(targets, outputs, main):
    """Resolve known routes to device, engine channel and physical channel."""
    known = {}
    for name, routes in targets.items():
        for device, ch in routes:
            device = main if device == "master" else device
            pair = outputs.get(device)
            if device and ch in (0, 1) and valid_output_pair(pair):
                known.setdefault(name, []).append([device, ch, pair[ch]])
    return known


def play_record(stim, fs, play, cap, workdir, lead_s=0.7, after_s=1.5):
    """Capture first, then `avdsp ctl measure play` (blocks until the file has left every
    DAC), then stop the capture after_s later with SIGINT. Stimulus column k plays on
    play['routes'][k]. Audivane mutes the other streams and runs its own keepalive.
    play['run_id']: a reserved run id, "-" to ask the caller for one once the capture runs
    (ask_run_id), or None (an unscoped play)."""
    os.makedirs(workdir, exist_ok=True)
    sp = os.path.join(workdir, "stim.wav")
    rp = os.path.join(workdir, "rec.wav")
    if stim.shape[1] != len(play["routes"]):
        raise ValueError(f"{stim.shape[1]} stimulus channels for {len(play['routes'])} routes")
    _write(sp, fs, stim)  # float32; the daemon reads the file itself, so use an absolute path
    rcmd = _rec_cmd(cap, fs, rp)
    rec = subprocess.Popen(rcmd)
    try:
        time.sleep(lead_s)
        if rec.poll() is not None:
            raise RuntimeError(f"recorder exited early ({rec.returncode}): {' '.join(rcmd)}")
        ctl = avdsp_ctl(play)
        snapshot, err = avdsp_status(ctl)
        if err:
            print(f"warning: playback settings could not be recorded: {err}", file=sys.stderr)
        snapshot = snapshot or {}
        followers = (snapshot.get("outputs") or {}).get("followers") or []
        main = snapshot.get("device")
        routed = {main if d == "master" else d for d, _ in play["routes"]}
        pairs = routed_output_pairs(snapshot, play["routes"])
        follower_trims = {f["device"]: f["trim_ms"] for f in followers
                          if f.get("device") in routed and isinstance(f.get("trim_ms"), (int, float))}
        run_id = ask_run_id() if play.get("run_id") == "-" else play.get("run_id")
        pcmd = avdsp_measure_cmd(play, os.path.abspath(sp), run_id)
        try:
            if "expect_output_pair" in play and rec.poll() is not None:
                raise RuntimeError("Recorder stopped during reservation. Playback cancelled.")
            out = subprocess.run(pcmd, capture_output=True, text=True, timeout=len(stim) / fs + 120)
            with open(os.path.join(workdir, "measure_play.json"), "w") as f:
                f.write(out.stdout)
            try:
                status = json.loads(out.stdout)
            except ValueError:
                status = None
            if isinstance(status, dict) and status.get("result") == "status":
                status = status.get("status")
            if out.returncode or not isinstance(status, dict):
                raise RuntimeError(f"avdsp measure play failed (exit {out.returncode}): "
                                   f"{out.stderr.strip() or out.stdout.strip()}\n  {' '.join(pcmd)}")
            if "expect_output_pair" in play and (
                    status.get("result") != "done" or status.get("run_id") != run_id):
                raise RuntimeError("reserved playback did not return a matching completion")
        except BaseException as failure:
            # A lost ctl reply does not imply a stopped DAC. Only cancel our
            # own reservation. Preserve legacy timeout handling for unscoped runs.
            if (run_id and "expect_output_pair" in play) or isinstance(failure, subprocess.TimeoutExpired):
                stop = ["measure", "stop"] + (["--id", run_id] if run_id else [])
                try:
                    subprocess.run(ctl + stop, capture_output=True, timeout=30, check=True)
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"Playback stop unconfirmed: {error}", file=sys.stderr)
            raise
        time.sleep(after_s)
        _stop(rec)
    finally:
        if rec.poll() is None:
            rec.kill()
            rec.wait()
    played = {"command": pcmd, "status": status, "follower_trims_ms": follower_trims}
    played["output_pairs"] = pairs
    played["main_device"] = main
    if play.get("active"):
        played["calibration_outputs"] = active_calibration_outputs(snapshot.get("calibration"), main)
    return rp, played
