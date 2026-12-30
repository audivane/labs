"""The rig: device discovery, measurements, noise bursts, the idle level probe and stop.

`LocalRig` runs everything on this machine: playback through Audivane DSP's scoped
measurement runs (`avdsp ctl measure reserve/play/status/stop`, required), capture with
ALSA (`arecord`) or PipeWire (`pw-record`). `DryRig` makes no sound: it replays another
session's runs, or makes runs up from the entered room ("synthetic"). Run quality always
comes from the saved .json/.npz, never from stdout.

Every child and every Audivane run id belongs to a run (its owner token), and stop, settle
and release act on one run only. Playback needs a run id, reserved by the server once the
stimulus file is written and the capture runs (for a sweep the `roomcal measure` child
asks for it on stdout, `--run-id -`), after the run's cancel event was checked under the
rig lock. Stop (called once the event is set) reads the run's ids under the same lock, so
it either sees an id or the reservation sees the event and revokes the id itself. Stop
asks Audivane to stop each of the run's ids (sound first: a reservation not yet played is
revoked, a run playing is faded and drained, and Audivane replies once its output ended),
then signals only that run's process groups (each child runs in a new session). Audivane
ends a run at the selected level (its ceiling) rather than play louder.
"""
import copy
import glob
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import zlib

import numpy as np

from .. import audio_io, quality, signals

FS = 48000
BURST_S = 1.0
BURST_BAND = (40.0, 10000.0)
BURST_LEAD_IN_MS = 1500.0     # Audivane takes a lead-in of 1500 to 10000 ms
MIC_PEAK_TARGET_DBFS = -18.0
SNR_WIRING_DB = 10.0
SILENCE_DBFS = -120.0
CLIP_DBFS = -0.5
TOOLS = {"arecord": "arecord", "pw_record": "pw-record",
         "pw_dump": "pw-dump"}
RUN_SLACK_S = 180.0         # a run may take this much over its expected length
PEAK_MARGIN_DB = 0.2        # every UI stimulus file peaks this far under the selected level (its ceiling)
OVER_MARGIN_DB = 1.0        # a retry after over_ceiling plays this much further under the overshoot
STOP_WAIT_S = 5.0           # one deadline for a Stop or a settle, avdsp calls included
RESERVE_TIMEOUT_S = 6.0     # one deadline for a reserve, its retries included
IN_FLIGHT = ("unknown", "roomcal's reservation request is still on its way to Audivane DSP")
RESERVE_TRY_S = 2.0         # one reserve call; a lost reply is retried with the same nonce
CEILING_MAX_DBFS = -1.0     # the highest ceiling Audivane accepts
ALL = object()              # stop(ALL): every run (server exit)
BURST_PLAY_TIMEOUT_S = 60.0
BURST_CAPTURE_TIMEOUT_S = 95.0  # includes the fresh device check, reservation and a drain
CLIENT = "roomcal"          # the label Audivane shows other clients while roomcal measures
AVDSP_HINT = ("Start Audivane DSP (systemctl --user start audivane-dsp, or open the Audivane app) and "
              "press Rescan.")
UPDATE_AVDSP = "Update Audivane DSP to use room calibration"


def child_env():
    """The environment for `python -m roomcal ...` children: this roomcal first on the path,
    unbuffered output."""
    env = dict(os.environ)
    pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


class RigError(Exception):
    pass


class PlaybackBlocked(RigError):
    """A playback precondition with an actionable, user-facing message."""


class CaptureError(RigError):
    pass


class Cancelled(Exception):
    pass


class PlayRefused(RigError):
    """Audivane DSP refused a run or ended it early: `code` is its typed error (busy,
    over_ceiling, precondition_failed ...), the message the UI text, `status` the run's
    status from the reply (or None), `reason` the error's reason (precondition_failed:
    main_device, calibration or configuration; or None)."""

    def __init__(self, code, text, status=None, reason=None):
        super().__init__(text)
        self.code, self.status, self.reason = code, status, reason


def play_refusal(reply, prefix=""):
    """PlayRefused for a parsed play_reply that was not ok."""
    _, code, msg, st, why = reply
    return PlayRefused(code, prefix + play_error_text(code, msg, st, why), st, why)


def ceiling_arg(spec):
    """The run's ceiling (spec ceiling_dbfs, default its level) as --ceiling-dbfs takes it.
    Audivane refuses one that is not finite or above CEILING_MAX_DBFS, so roomcal never
    sends one: RigError."""
    try:
        cap = float(spec.get("ceiling_dbfs", spec["level_dbfs"]))
    except (TypeError, ValueError):
        cap = math.nan
    if not math.isfinite(cap) or cap > CEILING_MAX_DBFS:
        raise RigError(f"not played: the run's level ({spec.get('ceiling_dbfs', spec.get('level_dbfs'))} dBFS) "
                       f"is not a valid ceiling (at most {CEILING_MAX_DBFS:g} dBFS)")
    return f"{cap:g}"


def output_pair_args(spec, routes):
    """Pin the physical channels of exactly the devices this run routes to."""
    if "confirmed_output_pairs" not in spec:
        return []  # standalone rig callers without a route snapshot
    pairs = spec["confirmed_output_pairs"]
    args = []
    for device in sorted({r["device"] for r in routes}):
        pair = pairs.get(device)
        if not audio_io.valid_output_pair(pair):
            raise PlaybackBlocked("Rescan the output channels.")
        args += ["--expect-output-pair", f"{device}:{pair[0]}:{pair[1]}"]
    return args


def file_dbfs(spec):
    """The peak (dBFS) a run's stimulus file may have: the selected level (Audivane's
    ceiling for the run) less PEAK_MARGIN_DB (its resampler can overshoot slightly), for an
    active run less the loaded filters' largest boost (spec boost_db, an estimate: Audivane
    holds the ceiling), and less spec lower_db (a retry after over_ceiling)."""
    return round(float(spec["level_dbfs"]) - PEAK_MARGIN_DB - max(0.0, float(spec.get("boost_db") or 0.0))
                 - max(0.0, float(spec.get("lower_db") or 0.0)), 2)


def _devices(status):
    return [d for d in (status or {}).get("devices") or [] if isinstance(d, dict)]


def output_peak_dbfs(status):
    """The largest PCM sample (dBFS) Audivane submitted on any of a run's devices, from its
    status (peak_dbfs per device), or None (silent or not reported)."""
    pk = [float(d["peak_dbfs"]) for d in _devices(status)
          if isinstance(d.get("peak_dbfs"), (int, float)) and math.isfinite(d["peak_dbfs"])]
    return round(max(pk), 2) if pk else None


def overrun(status):
    """{device, ceiling_dbfs, pre_cap_peak_dbfs, at_s, by_db} of a run Audivane ended at its
    ceiling (the device furthest over; at_s from that device's lead-in), from the status's
    devices' over_ceiling or a refusal's ceiling_preflight; None when it reports none."""
    best = None
    st = status or {}
    cands = [(d.get("device"), d.get("over_ceiling")) for d in _devices(st)]
    pf = st.get("ceiling_preflight")
    if isinstance(pf, dict):
        cands.append((pf.get("device"), {"ceiling_dbfs": pf.get("ceiling_dbfs"),
                                         "pre_cap_peak_dbfs": pf.get("estimated_peak_dbfs"), "at_s": 0.0}))
    for dev, oc in cands:
        if not isinstance(oc, dict):
            continue
        try:
            cap, pre, at = float(oc["ceiling_dbfs"]), float(oc["pre_cap_peak_dbfs"]), float(oc["at_s"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(map(math.isfinite, (cap, pre, at))):
            continue
        o = {"device": str(dev or "?"), "ceiling_dbfs": round(cap, 2), "pre_cap_peak_dbfs": round(pre, 2),
             "at_s": round(at, 2), "by_db": round(max(0.0, pre - cap), 2)}
        if best is None or o["by_db"] > best["by_db"]:
            best = o
    return best


def retry_lower_db(over, lower_db=0.0):
    """How far under its usual file level a retry after `over` plays: the run's own
    lowering plus the reported overshoot (the first block over the ceiling, so a lower
    bound: a sweep into a boost can cross again later) plus OVER_MARGIN_DB, and at least
    double the run's own lowering when it was already a retry (a sweep rising into a
    boost crosses a little later each time, so small steps waste takes), rounded up to
    0.1 dB and at most 40 dB."""
    lower = max(0.0, float(lower_db or 0.0))
    db = max(lower + over["by_db"] + OVER_MARGIN_DB, 2.0 * lower)
    return min(40.0, round(math.ceil(db * 10 - 1e-9) / 10, 1))


def _reason(*objs):
    for o in objs:
        if isinstance(o, dict) and isinstance(o.get("reason"), str) and o["reason"]:
            return o["reason"]
    return None


def play_reply(obj):
    """(ok, code, message, status, reason) of a reply `avdsp ctl --json measure ...` printed.
    A run's final status ({"result": "status", "status": ...}, what a blocking `play --id`
    prints): ok when status.result is done, else its error_code (or stopped, cancelled).
    An operation error ({"result": "error", ...}: refused, or a command failure): its code,
    message, status and reason (precondition_failed: on the error or its status)."""
    if not isinstance(obj, dict):
        return False, "no_reply", "avdsp printed no reply", None, None
    st = obj.get("status") if isinstance(obj.get("status"), dict) else None
    if obj.get("result") == "status" and st is not None:
        res = st.get("result")
        if res == "done":
            return True, None, "", st, None
        code = st.get("error_code") or (res if res in ("stopped", "cancelled") else "playback_failed")
        return False, str(code), str(st.get("error") or res or "ended early"), st, _reason(st)
    if obj.get("result") == "error":
        return False, str(obj.get("code") or "error"), str(obj.get("message") or ""), st, _reason(obj, st)
    return False, "unexpected", f"an unexpected reply ({json.dumps(obj)[:120]})", None, None


def play_error_text(code, message="", status=None, reason=None):
    """What the UI says when Audivane refused or ended a run with `code` (and reason)."""
    st = status or {}
    reason = reason or _reason(st)
    if code == "busy":
        return f"Audivane DSP is busy: {st.get('client') or 'another app'} is measuring. Try again once it is done"
    if code in ("cancelled", "stopped"):
        return "stopped before it played" if code == "cancelled" else "stopped"
    if code == "reservation_expired":
        return "it took too long to start and Audivane DSP let the run go: try again"
    if code == "duplicate_id":
        return "Audivane DSP had already used this run's id: try again"
    if code == "unknown_id":
        if reason == "evicted":
            return "Audivane DSP had already ended this run: try again"
        return "Audivane DSP did not issue this run (did it restart?): try again"
    if code == "over_ceiling":
        o = overrun(st)
        if o:
            return (f"Audivane DSP stopped the run before its output went over the selected level: it first "
                    f"reached {o['pre_cap_peak_dbfs']:.1f} dBFS, over the {o['ceiling_dbfs']:.1f} dBFS ceiling "
                    f"(on {o['device']}, {o['at_s']:.1f} s in), and later parts may go higher. Nothing was kept")
        return "Audivane DSP stopped the run before its output went over the selected level. Nothing was kept"
    if code == "precondition_failed":
        if reason == "main_device":
            return "The main device changed. Rescan."
        if reason == "calibration":
            return "Audivane's calibration changed since it was loaded: load it again"
        return "Audivane's setup changed as the run started: check it and try again"
    if code == "route_invalid":
        return f"Audivane DSP refused the routes ({message}). Rescan."
    if code == "device_lost":
        return f"an output device was lost during the run ({message})"
    if code == "stop_unconfirmed":
        return "Audivane DSP could not confirm the sound stopped: turn the amplifier down"
    if code == "unsupported":
        return UPDATE_AVDSP
    return f"Audivane DSP: {message or code}"


def bundle_boost_db(manifest):
    """A bundle's filters' largest gain (dB) on any output: per device, its gain_db plus the
    peak over frequency of the in-phase sum of every row feeding one output (each row's IR
    channel and gain_db as Audivane plays them). The initial attenuation of a Verify sweep
    (an estimate: Audivane's ceiling holds the level). Raises RigError when the bundle
    cannot be read."""
    try:
        with open(manifest) as fh:
            b = json.load(fh)
        base = os.path.dirname(os.path.abspath(manifest))
        worst = -math.inf
        for dev in b["devices"]:
            outs = {}
            for row in dev["matrix"]:
                _, h = audio_io.read_wav(os.path.join(base, row["ir"]))
                ch = row.get("channel")
                if ch is None and h.shape[1] != 1:
                    raise ValueError(f"{row['ir']} has {h.shape[1]} channels and the row names none")
                h = h[:, int(ch or 0)] * 10 ** (float(row.get("gain_db", 0.0)) / 20)
                n = 1 << max(16, int(math.ceil(math.log2(max(2, 4 * len(h))))))
                mag = np.abs(np.fft.rfft(h, n))
                k = int(row["out"])
                outs[k] = mag if k not in outs else outs[k] + mag
            g = float(dev.get("gain_db", 0.0))
            for mag in outs.values():
                worst = max(worst, g + _db(float(np.max(mag))))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        raise RigError(f"cannot read the bundle's filters ({e})")
    if not math.isfinite(worst):
        raise RigError("the bundle has no filters")
    return round(worst, 2)


def keepalive_peak(keepalive_db):
    """The largest sample of Audivane's keepalive noise (uniform, at keepalive_db RMS)."""
    return 0.0 if keepalive_db is None else math.sqrt(3.0) * 10 ** (keepalive_db / 20)


def file_peak(level_dbfs, keepalive_db=-100.0):
    """The peak a stimulus file may have so that the file plus Audivane's keepalive under
    it stays at or under level_dbfs."""
    return 10 ** (level_dbfs / 20) - keepalive_peak(keepalive_db)


def avdsp_path():
    """$ROOMCAL_AVDSP, else avdsp on PATH, else None."""
    env = os.environ.get("ROOMCAL_AVDSP")
    if env:
        return env if os.path.isfile(env) and os.access(env, os.X_OK) else shutil.which(env)
    return shutil.which("avdsp")



def parse_proc_asound(pcm_text, cards_text):
    """(playback, capture) lists of {backend: "alsa", id, label, channels, rate_ok} from
    /proc/asound/pcm and /proc/asound/cards, ids as hw:CARD=<id>,DEV=<n>."""
    cards = {}
    for m in re.finditer(r"^\s*(\d+)\s+\[(\S+)\s*\]:\s*(.*?)\s*$", cards_text, re.M):
        num, cid, rest = m.groups()
        cards[int(num)] = (cid, rest.split(" - ", 1)[-1].strip() or cid)
    play, cap = [], []
    for line in pcm_text.splitlines():
        m = re.match(r"^(\d+)-(\d+):\s*(.*)$", line.strip())
        if not m:
            continue
        card, dev, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        parts = [p.strip() for p in rest.split(":")]
        name = parts[1] if len(parts) > 1 and parts[1] else (parts[0] if parts else "")
        cid, clabel = cards.get(card, (str(card), str(card)))
        entry = {"backend": "alsa", "id": f"hw:CARD={cid},DEV={dev}",
                 "label": f"{clabel}: {name}" if name and name != clabel else clabel,
                 "channels": None, "rate_ok": None}
        if any(p.startswith("playback") for p in parts):
            play.append({k: entry[k] for k in ("backend", "id", "label", "channels")})
        if any(p.startswith("capture") for p in parts):
            cap.append(dict(entry))
    return play, cap


def parse_pw_dump(text):
    """(sinks, sources) of {backend: "pw", id (node.name), label, channels} from pw-dump."""
    try:
        objs = json.loads(text)
    except ValueError:
        return [], []
    sinks, sources = [], []
    for o in objs if isinstance(objs, list) else []:
        if o.get("type") != "PipeWire:Interface:Node":
            continue
        p = (o.get("info") or {}).get("props") or {}
        cls = p.get("media.class")
        if cls not in ("Audio/Sink", "Audio/Source"):
            continue
        name = p.get("node.name")
        if not name:
            continue
        ch = p.get("audio.channels")
        e = {"backend": "pw", "id": name, "label": p.get("node.description") or p.get("node.nick") or name,
             "channels": int(ch) if isinstance(ch, (int, float)) or (isinstance(ch, str) and ch.isdigit()) else None}
        if cls == "Audio/Sink":
            sinks.append(e)
        else:
            sources.append(dict(e, rate_ok=True))     # PipeWire resamples a source to any rate
    return sinks, sources


def alsa_hw_caps(text):
    """Advertised capture counts (up to 64) and whether the rate includes 48 kHz."""
    def values(key):
        m = re.search(rf"^{key}:\s*(.+)$", text, re.M)
        if not m:
            return None
        v = m.group(1).strip()
        nums = [int(x) for x in re.findall(r"\d+", v)]
        if not nums:
            return None
        if v.startswith(("[", "(")):
            return range(nums[0] + (v[0] == "("), nums[-1] + v.endswith("]"))
        return nums

    ch, rates = values("CHANNELS"), values("RATE")
    return ([c for c in range(1, 65) if c in ch] if ch is not None else None,
            FS in rates if rates is not None else None)


def parse_hw_params(text):
    """(channels_min, channels_max, rate 48 kHz ok or None) from `arecord --dump-hw-params`."""
    ch, ok = alsa_hw_caps(text)
    return (ch[0], ch[-1], ok) if ch else (None, None, ok)


def parse_avdsp_status(st):
    """Devices.audivane from `avdsp ctl --json status` (parsed JSON). Each output's
    `resolved` is the device it plays on now: the main device's name for "master" (None
    when the status names none). measure_run: Audivane has the scoped measurement runs
    roomcal plays through (else its error says to update)."""
    main = st.get("device") if isinstance(st.get("device"), str) and st.get("device") else None
    outs = [{"device": "master", "label": main or "main output", "role": "master",
             "state": str(st.get("state") or "unknown"), "resolved": main,
             "output_channels": st.get("output_channels", [0, 1])}]
    for f in (st.get("outputs") or {}).get("followers") or []:
        dev = f.get("device") if isinstance(f.get("device"), str) and f.get("device") else None
        outs.append({"device": dev or "?", "label": dev or "?", "role": "follower",
                     "state": str(f.get("state") or ("on" if f.get("enabled") else "off")), "resolved": dev,
                     "output_channels": f.get("output_channels") or [0, 1]})
    volume = st.get("volume") or {}
    vol = volume.get("volume_db")
    err = st.get("error")
    if st.get("state") == "error" and not err:
        err = "the engine is in an error state"
    if st.get("dsp_enabled") is False:
        err = (err + "; " if err else "") + "DSP is off: turn it on in Audivane (measurements need it)"
    scoped = st.get("measure_run") is True
    if not scoped:
        err = (err + "; " if err else "") + UPDATE_AVDSP
    return {"running": st.get("state") != "error", "error": err, "measure_run": scoped,
            "muted": bool(volume.get("muted")), "hardware_muted": bool(volume.get("hardware_muted")),
            "dsp_enabled": st.get("dsp_enabled") is not False,
            "volume_db": float(vol) if isinstance(vol, (int, float)) else None, "outputs": outs}


def mute_issue(aud):
    # The hardware switch is sampled when the DAC opens. A rescan alone cannot refresh it.
    if aud.get("hardware_muted"):
        return ("The hardware output was muted when Audivane opened it. Turn the amplifier down, "
                "unmute the output in the system mixer, reopen the output in Audivane and rescan.")
    if aud.get("muted"):
        return "Audivane is muted. Turn the amplifier down, unmute Audivane and rescan."
    return None


def default_targets(audivane, sub):
    """Setup.playback.targets for a fresh Setup: L and R on the master's first two channels,
    S on the first follower's channel 0 when the sub is its own target."""
    t = {"L": [{"device": "master", "channel": 0}], "R": [{"device": "master", "channel": 1}]}
    fol = [o for o in (audivane or {}).get("outputs", []) if o["role"] == "follower"]
    if sub == "separate" and fol:
        t["S"] = [{"device": fol[0]["device"], "channel": 0}]
    return t



def run_quality(meta, z):
    """Quality of one saved run, including Audivane's captured digital peak."""
    repeats = {ch: np.asarray(z[f"irs_{ch}"], float)
               for ch in meta.get("targets", {}) if f"irs_{ch}" in z.files}
    invalid = [ch for ch in meta.get("targets", {}) if f"ir_{ch}" in z.files and not np.isfinite(z[f"ir_{ch}"]).all()]
    return quality.assess(meta, repeats, invalid_ir=invalid) | {
        "output_peak_dbfs": output_peak_dbfs((meta.get("measure_play") or {}).get("status"))}


class Arrays(dict):
    """A run's .npz read whole (the file is closed), with NpzFile's `files`."""
    @property
    def files(self):
        return list(self)


def load_run(base):
    """(the run's .json content, its .npz arrays) of base (a path without extension)."""
    with open(base + ".json") as fh:
        meta = json.load(fh)
    with np.load(base + ".npz") as z:
        return meta, Arrays({k: z[k] for k in z.files})



def burst_signal(level_dbfs, fs=FS, seconds=BURST_S, band=BURST_BAND, seed=7, keepalive_db=None):
    """Pink noise band-limited to `band`, `seconds` long with 20 ms fades, peaking at
    level_dbfs (less the keepalive's peak, with keepalive_db: the sum stays under it)."""
    n = int(seconds * fs)
    x = signals.pink(n, np.random.default_rng(seed))
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    X[(f < band[0]) | (f > band[1])] = 0
    x = np.fft.irfft(X, n)
    k = int(0.02 * fs)
    x[:k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    x[-k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
    return x / np.max(np.abs(x)) * file_peak(level_dbfs, keepalive_db)


def _db(v):
    return float(20 * np.log10(max(float(v), 1e-10)))


def analyse_burst(x, fs, mic_ch, target, level_dbfs, block_s=0.05):
    """A BurstResult from a capture (frames x channels) holding one burst: per channel the
    peak and the noise floor (the quietest blocks' RMS), and on the mic channel the SNR (the
    loudest half second's RMS over the noise) and the advice."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    b = max(1, int(block_s * fs))
    if x.ndim != 2 or not 0 <= mic_ch < x.shape[1] or len(x) < b or not np.isfinite(x).all():
        raise CaptureError("capture is incomplete or invalid")
    nb = len(x) // b
    blocks = x[: nb * b].reshape(nb, b, x.shape[1])
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))                 # [block, ch]
    srt = np.sort(rms, axis=0)
    quiet = max(1, nb // 10)
    noise = np.sqrt(np.mean(srt[:quiet] ** 2, axis=0))
    loud = max(1, min(nb, int(0.5 / block_s)))
    sig = np.sqrt(np.mean(srt[-loud:] ** 2, axis=0))
    peak = np.max(np.abs(x), axis=0)
    mc = mic_ch
    snrs = [_db(s) - _db(n) for s, n in zip(sig, noise)]
    snr = snrs[mc]
    pk = _db(peak[mc])
    clip = pk > CLIP_DBFS
    if pk <= SILENCE_DBFS or snr < SNR_WIRING_DB:
        advice = "check_wiring"
    elif clip or pk > MIC_PEAK_TARGET_DBFS + 8:
        advice = "quieter"
    elif pk < MIC_PEAK_TARGET_DBFS - 12:
        advice = "louder"
    else:
        advice = "ok"
    return {"at": int(time.time() * 1000), "target": target, "level_dbfs": float(level_dbfs),
            "peak_dbfs": [round(_db(v), 1) for v in peak], "noise_dbfs": [round(_db(v), 1) for v in noise],
            "snr_db": [round(v, 1) for v in snrs], "mic_snr_db": round(snr, 1), "clip": bool(clip), "advice": advice}


def suggested_level(burst, mic_ch, lo=-60.0, hi=-6.0):
    """The sweep level that puts the mic peak near MIC_PEAK_TARGET_DBFS, from a burst."""
    if not 0 <= mic_ch < len(burst["peak_dbfs"]):
        return None
    pk = burst["peak_dbfs"][mic_ch]
    if pk <= SILENCE_DBFS or burst["snr_db"][mic_ch] < SNR_WIRING_DB:
        return None
    return round(min(hi, max(lo, burst["level_dbfs"] + MIC_PEAK_TARGET_DBFS - pk)), 1)



def stimulus_seconds(n_targets, sweep_s, gap_s, preroll_s, f1, f2=20000.0, repeats=2):
    """The stimulus length `roomcal measure` plays (signals.build's layout)."""
    L = max(1, round(f1 * sweep_s / math.log(f2 / f1))) / f1
    T = L * math.log(f2 / f1)
    return preroll_s + 1.0 + 0.05 + gap_s + n_targets * repeats * (T + gap_s) + 0.05 + 1.0


def min_gap_s(sweep_s, f1, f2=20000.0):
    """The shortest gap process.process accepts (its pre and tail windows)."""
    L = max(1, round(f1 * sweep_s / math.log(f2 / f1))) / f1
    return max(L * math.log(3.6) + 0.1, 1.55) + 0.05


def expected_seconds(spec):
    n = len(spec["targets"])
    return round(stimulus_seconds(n, spec["sweep_s"], spec["gap_s"], spec["preroll_s"], spec["f1_hz"])
                 + 2.0 + 0.7 + 1.5 + 4.0, 1)       # Audivane lead-in, capture lead and tail, analysis



class _Base:
    kind = "base"

    def __init__(self):
        self._lock = threading.Lock()       # held to start a child, to record a run id and to read them
        self._stop_lock = threading.Lock()  # one stop or settle at a time
        self._procs = {}                    # child -> owner (a run's token; None: the level probe)
        self._runs = {}                     # owner -> its Audivane run ids not yet confirmed ended
        self._inst = {}                     # run id -> the Audivane instance that reserved it
        self._nonces = {}                   # owner -> reserve nonces whose reply never came
        self._inflight = set()              # nonces whose reserve attempts still run

    @property
    def procs(self):
        with self._lock:
            return list(self._procs)

    # child processes, each in its own session (process group)
    def _popen(self, argv, cancel=None, owner=None, **kw):
        """Starts a child for run `owner`. With cancel: refused (Cancelled) once it is set.
        The check and the start hold the lock stop() reads the children under, so a Stop
        that set the event first keeps the child from starting, and one that came later
        sees it."""
        with self._lock:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            p = subprocess.Popen(argv, start_new_session=True, **kw)
            self._procs[p] = owner
        return p

    def _forget(self, p):
        with self._lock:
            self._procs.pop(p, None)

    def release(self, owner):
        """The run is over and Audivane confirmed each of its ids ended: forget them."""
        with self._lock:
            for rid in self._runs.pop(owner, ()):
                self._inst.pop(rid, None)
            self._nonces.pop(owner, None)

    def run_ids(self, owner=ALL):
        with self._lock:
            return [i for o, ids in self._runs.items() if owner is ALL or o == owner for i in ids]

    def _targets(self, owner):
        """What a Stop or settle of run `owner` ends: ("id", run id) for each id it holds,
        ("nonce", nonce) for each reservation it may hold without knowing the id."""
        with self._lock:
            return ([("id", i) for o, ids in self._runs.items() if owner is ALL or o == owner for i in ids]
                    + [("nonce", n) for o, ns in self._nonces.items() if owner is ALL or o == owner for n in ns])

    def _forget_target(self, owner, target, sent_inflight=False):
        """Forgets a settled target. A nonce whose reserve attempts still run, or ran when
        the revoke that settled it was sent (sent_inflight), stays: that reserve may yet
        make a reservation, so an unknown_id from then proves nothing (its own revoke, or
        the next Stop or settle pass, ends it)."""
        with self._lock:
            kind, v = target
            if kind == "nonce" and (sent_inflight or v in self._inflight):
                return False
            for o, held in list((self._runs if kind == "id" else self._nonces).items()):
                if (owner is ALL or o == owner) and v in held:
                    held.remove(v)
            if kind == "id":
                self._inst.pop(v, None)
            return True

    def _kill_ours(self, wait_s=5.0, owner=ALL):
        """SIGTERM to the live process groups of run `owner` (ALL: every child), SIGKILL
        after wait_s. Returns the children that did not exit."""
        with self._lock:
            procs = [p for p, o in self._procs.items() if owner is ALL or o == owner]
        for p in procs:
            if p.poll() is None:            # the leader is alive, so the group is ours
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
        left = []
        for p in procs:
            try:
                p.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    p.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    left.append(p)
        return left

    def volume_db(self):
        return None


class LocalRig(_Base):
    """This machine: Audivane DSP plays, ALSA or PipeWire captures."""
    kind = "local"
    run_slack_s = RUN_SLACK_S

    def __init__(self):
        super().__init__()
        self.avdsp = avdsp_path()

    _run = staticmethod(audio_io.run_avdsp)

    def audivane_status(self):
        if not self.avdsp:
            return None, "avdsp not found: install Audivane DSP (or set $ROOMCAL_AVDSP)"
        return audio_io.avdsp_status([self.avdsp, "ctl"], self._run)

    def live(self):
        """Audivane now, asked fresh: {"audivane": Devices.audivane, "calibration": the
        status's calibration or None}. RigError when Audivane does not answer."""
        self._need_avdsp()
        st, err = self.audivane_status()
        if st is None:
            raise RigError(f"Audivane DSP did not answer: {err}")
        cal = st.get("calibration")
        return {"audivane": parse_avdsp_status(st), "calibration": cal if isinstance(cal, dict) else None}

    def discover(self, capture=None):
        tools = {k: shutil.which(v) is not None for k, v in TOOLS.items()}
        tools["avdsp"] = self.avdsp
        st, err = self.audivane_status()
        if st is not None:
            aud = parse_avdsp_status(st)
        elif self.avdsp:
            aud = {"running": False, "error": f"{err}. {AVDSP_HINT}", "measure_run": False, "volume_db": None,
               "outputs": []}
        else:
            aud = None
        cap = []
        try:
            with open("/proc/asound/pcm") as a, open("/proc/asound/cards") as b:
                _, cap = parse_proc_asound(a.read(), b.read())
        except OSError:
            pass
        if tools["pw_dump"]:
            code, out, _ = self._run(["pw-dump"], timeout=10)
            if code == 0:
                cap += parse_pw_dump(out)[1]
        if capture and capture.get("backend") == "alsa" and capture.get("device") and tools["arecord"]:
            for c in cap:
                if c["id"] == capture["device"]:
                    counts, c["rate_ok"] = self.probe_capture(capture["device"])
                    c["channel_counts"], c["channels"] = counts, max(counts) if counts else None
        # Audivane DSP plays every measurement: plain PipeWire/ALSA playback is not offered
        return {"scanned_at": int(time.time() * 1000), "tools": tools, "audivane": aud, "playback": [],
                "capture": cap}

    def probe_capture(self, device):
        """(channel counts, 48 kHz ok) of an ALSA capture device, None where unknown (busy)."""
        _, out, err = self._run(["arecord", "-D", device, "--dump-hw-params", "-f", "S32_LE", "-r", str(FS),
                                    "-d", "1", "/dev/null"], timeout=8)
        return alsa_hw_caps(out + "\n" + err)

    def volume_db(self):
        st, _ = self.audivane_status()
        v = ((st or {}).get("volume") or {}).get("volume_db")
        return float(v) if isinstance(v, (int, float)) else None

    def _need_avdsp(self):
        if not self.avdsp:
            raise RigError("Audivane DSP is required for playback: avdsp not found. " + AVDSP_HINT)

    @staticmethod
    def measure_argv(spec, avdsp="avdsp"):
        """The `roomcal measure` command line for a run spec. Its stimulus file plus
        Audivane's keepalive peaks PEAK_MARGIN_DB under the run's level, less the loaded
        filters' largest boost for an active (Verify) run and spec lower_db: --level and
        --peak-cap are file_dbfs(spec). Audivane holds the run's level as its ceiling
        (ceiling_arg: spec ceiling_dbfs, default the level; RigError if not valid). Routes go by the device names in spec (the
        resolved ones). `--run-id -`: the child asks for a run id once its capture runs."""
        lv = file_dbfs(spec)
        argv = [sys.executable, "-m", "roomcal", "measure", "--out", spec["base"],
                "--avdsp", avdsp]
        for name, routes in spec["targets"].items():
            argv += ["--target", f"{name}=" + "+".join(f"{r['device']}:{int(r['channel'])}" for r in routes)]
        cap = spec["capture"]
        argv += ["--ref", spec.get("ref", "L"), "--cap-backend", cap["backend"], "--cap-dev", cap["device"] or "",
                 "--cap-ch", str(int(cap["channels"])), "--mic-ch", str(int(cap["mic_ch"])),
                 "--level", f"{lv:g}", "--peak-cap", f"{lv:g}",
                 "--f1", f"{spec['f1_hz']:g}",
                 "--sweep-len", f"{spec['sweep_s']:g}", "--gap", f"{spec['gap_s']:g}",
                 "--preroll", f"{spec['preroll_s']:g}",
                 "--run-id", "-", "--ceiling-dbfs", ceiling_arg(spec)]
        if spec.get("expect_main_device"):
            argv += ["--expect-main-device", spec["expect_main_device"]]
        argv += output_pair_args(spec, (r for routes in spec["targets"].values() for r in routes))
        if spec.get("active"):
            argv.append("--active")
            if spec.get("calibration_revision"):
                argv += ["--expect-calibration-revision", spec["calibration_revision"]]
        if spec.get("note"):
            argv += ["--note", spec["note"]]
        return argv

    def _env(self):
        return child_env()

    def _avdsp(self, args, timeout):
        """`avdsp ctl --json ARGS`: (the JSON object it printed last, None) or (None, why)."""
        code, out, err = self._run([self.avdsp, "ctl", "--json", *args], timeout=max(0.2, timeout))
        for ln in reversed((out or "").strip().splitlines()):
            try:
                obj = json.loads(ln)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj, None
        return None, ((err or "").strip() or (out or "").strip() or f"avdsp exited {code}")[:200]

    def reserve(self, owner, cancel):
        """Reserves Audivane's measurement slot for run `owner`; returns the run id (it
        expires unplayed after a few seconds). One fresh nonce per call: a reply lost on
        its way (no reply, a transport error) is asked again with the same nonce, which
        returns the same live reservation, within RESERVE_TIMEOUT_S. Refused (Cancelled)
        once cancel is set: the check holds the lock Stop reads the run ids under. The id
        (and the instance that issued it) is recorded under that lock too, and a cancel that
        came while the reserve was on its way revokes the id here (that Stop may not have
        seen it). PlayRefused when Audivane refuses (busy). The nonce stays tracked
        (Stop and settle revoke by it) from the first attempt until an id arrives or a
        revoke after the last attempt confirms no reservation stands."""
        nonce = secrets.token_hex(16)
        with self._lock:
            if cancel.is_set():
                raise Cancelled()
            self._nonces.setdefault(owner, []).append(nonce)   # until the id is known: Stop revokes by it
            self._inflight.add(nonce)
        args = ["measure", "reserve", "--client", CLIENT, "--nonce", nonce]
        end = time.monotonic() + RESERVE_TIMEOUT_S
        lost = False
        try:
            while True:
                obj, err = self._avdsp(args, min(RESERVE_TRY_S, end - time.monotonic()))
                if obj is not None and not (obj.get("result") == "error" and obj.get("code") == "transport_error"):
                    break
                lost = True
                if obj is not None:
                    err = str(obj.get("message") or "transport error")
                if cancel.is_set() or time.monotonic() + 0.3 >= end:
                    break
                time.sleep(0.1)
        finally:
            with self._lock:
                self._inflight.discard(nonce)
                if nonce not in self._nonces.get(owner, ()):    # kept until settled below
                    self._nonces.setdefault(owner, []).append(nonce)
        if obj is None or obj.get("code") == "transport_error":
            # a reservation may stand without its id: revoke it by nonce (the attempts are
            # over) so the next try is not busy. If that fails, Stop and settle try again.
            if self._revoke(nonce, STOP_WAIT_S) is None:
                self._forget_target(owner, ("nonce", nonce))
            if cancel.is_set():
                raise Cancelled()
            raise RigError(f"not played: Audivane DSP did not reserve the run ({err})")
        rid = obj.get("run_id")
        if obj.get("result") != "reserved" or not isinstance(rid, str) or not rid:
            if not lost or self._revoke(nonce, STOP_WAIT_S) is None:
                self._forget_target(owner, ("nonce", nonce))      # else kept: Stop and settle try again
            raise play_refusal(play_reply(obj), "not played: ")
        with self._lock:
            self._runs.setdefault(owner, []).append(rid)
            self._inst[rid] = obj.get("instance")
            if nonce in self._nonces.get(owner, ()):
                self._nonces[owner].remove(nonce)
            late = cancel.is_set()
        if late:
            self._stop_id(rid, STOP_WAIT_S)
            raise Cancelled()
        return rid

    def _reserved(self, owner, cancel, after_reserve=None):
        """reserve(), then after_reserve() (the caller's last check before the id goes to
        a play): when it raises, the id is revoked at once (settle confirms it) and the
        error goes on."""
        rid = self.reserve(owner, cancel)
        if after_reserve is not None:
            try:
                after_reserve()
            except BaseException:
                self._stop_id(rid, STOP_WAIT_S)
                raise
        return rid

    def measure(self, spec, cancel, on_line=lambda s: None, before_play=None, after_reserve=None):
        """Runs `roomcal measure` for spec and returns run_quality of the saved run. Once
        the child's capture runs it asks for a run id: before_play() runs (it raises to
        refuse), then the server reserves one (reserve), after_reserve() runs (it raises to
        refuse: the id is revoked) and the id is handed over, per attempt.
        The run's time limit holds whatever the child prints: a silent child is stopped
        too. Audivane refusing or ending the run raises PlayRefused (from the play reply the
        child keeps in <base>.work/measure_play.json)."""
        self._need_avdsp()
        os.makedirs(os.path.dirname(spec["base"]), exist_ok=True)
        work = spec["base"] + ".work"
        try:
            os.remove(os.path.join(work, "measure_play.json"))
        except OSError:
            pass
        argv = self.measure_argv(spec, self.avdsp)
        code, tail = self._capture_child(argv, spec.get("owner"), cancel, expected_seconds(spec),
                                         before_play, after_reserve, on_line)
        if code != 0 or not os.path.isfile(spec["base"] + ".json"):
            refusal = self._play_failure(work)
            if refusal is not None:
                raise refusal
            err = [ln for ln in tail if re.search(r"error|Error|failed|not found", ln)]
            raise RigError(f"roomcal measure failed (exit {code})" + (": " + err[-1][:300] if err else ""))
        meta, arrays = load_run(spec["base"])
        if spec.get("physical_destinations"):
            meta["cfg"]["physical_destinations"] = spec["physical_destinations"]
            path = spec["base"] + ".json"
            with open(path + ".tmp", "w") as fh:
                json.dump(meta, fh, indent=2)
            os.replace(path + ".tmp", path)
        return run_quality(meta, arrays)

    def _capture_child(self, argv, owner, cancel, expected_s, before_play, after_reserve,
                       on_line=lambda s: None, *, one_shot=False):
        """Run a capture child, answering its reservation requests only after the live checks.
        Room measurements may repeat on drift. Ear measurements get exactly one attempt."""
        p = self._popen(argv, cancel=cancel, owner=owner, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, env=self._env())
        tail, refused = [], []
        asked = False

        def answer():
            nonlocal asked
            try:
                if one_shot and asked:
                    raise RigError("only one playback is allowed for an ear capture")
                asked = True
                if before_play is not None:
                    before_play()
                reply = "id " + self._reserved(owner, cancel, after_reserve)
            except Cancelled:
                refused.append(Cancelled())
                reply = "refuse stopped"
            except RigError as e:
                refused.append(e)
                reply = "refuse " + " ".join(str(e).split())
            except Exception as e:          # a bug: refused, and reported
                refused.append(RigError(f"not played: {type(e).__name__}: {e}"))
                reply = "refuse error"
            try:
                p.stdin.write(reply + "\n")
                p.stdin.flush()
            except (OSError, ValueError):
                pass

        def pump():
            try:
                for line in p.stdout:
                    line = line.rstrip()
                    if line == audio_io.RESERVE_MARK:
                        answer()
                        continue
                    tail.append(line)
                    del tail[:-20]
                    on_line(line)
            except (OSError, ValueError):
                pass
        rd = threading.Thread(target=pump, daemon=True)
        rd.start()
        timed_out = False
        try:
            try:
                p.wait(timeout=expected_s + self.run_slack_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                self.stop(owner)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            rd.join(5)
        finally:
            self._forget(p)
            for f in (p.stdin, p.stdout):
                try:
                    f.close()
                except (OSError, ValueError):
                    pass
        if cancel.is_set():
            raise Cancelled()
        if timed_out:
            raise RigError("the run did not finish in time: stopped")
        if refused:
            raise refused[-1]
        return p.returncode, tail

    def ears(self, argv, out, run, check):
        """Run the private one-shot child with the same owner and reservation as Stop."""
        self._need_avdsp()
        cmd = [sys.executable, "-m", "roomcal.ears", *argv, "--avdsp", self.avdsp]
        code, tail = self._capture_child(cmd, run["token"], run["_cancel"], run["expected_s"],
                                         check, check, one_shot=True)
        if code != 0 or not (out / "ir.wav").is_file():
            refusal = self._play_failure(out)
            if refusal is not None:
                raise refusal
            why = next((ln for ln in reversed(tail) if ln.startswith("ears:")), f"child exited {code}")
            raise RigError(why[:500])

    @staticmethod
    def _play_failure(work):
        """PlayRefused from the play reply a failed child kept in `work`, or None."""
        try:
            with open(os.path.join(work, "measure_play.json")) as fh:
                obj = json.load(fh)
        except (OSError, ValueError):
            return None
        reply = play_reply(obj)
        return None if reply[0] else play_refusal(reply)

    def burst(self, spec, cancel, on_line=lambda s: None, before_play=None, after_reserve=None):
        """One noise burst on spec's target routes; returns a BurstResult. The burst file
        plus Audivane's keepalive peaks PEAK_MARGIN_DB under the burst level, which
        Audivane holds as the run's ceiling. The run id is reserved once the file is
        written and any requested capture runs.
        after_reserve() runs right before the play (it
        raises to refuse: the id is revoked)."""
        self._need_avdsp()
        cap_arg = ceiling_arg(spec)
        owner = spec.get("owner")
        work = spec["work"]
        os.makedirs(work, exist_ok=True)
        sp, rp = os.path.join(work, "burst.wav"), os.path.join(work, "rec.wav")
        burst = burst_signal(spec["level_dbfs"] - PEAK_MARGIN_DB, keepalive_db=-100.0)
        audio_io._write(sp, FS, burst[:, None])
        cap = spec["capture"]
        pcmd = [self.avdsp, "ctl", "measure", "play", os.path.abspath(sp), "--json", "--lead-in-ms",
                f"{BURST_LEAD_IN_MS:g}", "--keepalive-db", "-100"]
        for r in spec["routes"]:
            pcmd += ["--route", f"{r['device']}:{int(r['channel'])}"]
        pcmd += output_pair_args(spec, spec["routes"])
        rec = None
        if cap is not None:
            try:
                rcmd = audio_io._rec_cmd(cap, FS, rp, BURST_CAPTURE_TIMEOUT_S if cap["backend"] == "alsa" else None)
                rec = self._popen(rcmd, cancel=cancel, owner=owner, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except OSError as e:
                raise CaptureError("could not open the microphone") from e
        deadline = time.monotonic() + BURST_CAPTURE_TIMEOUT_S
        try:
            if cancel.is_set() or (rec is not None and cancel.wait(0.5)):
                raise Cancelled()
            if rec is not None and rec.poll() is not None:
                raise CaptureError(f"capture exited early: {rec.stderr.read().decode(errors='replace')[:200]}")
            if before_play is not None:
                before_play()
            pcmd += ["--id", self._reserved(owner, cancel, after_reserve), "--ceiling-dbfs", cap_arg]
            if spec.get("expect_main_device"):
                pcmd += ["--expect-main-device", spec["expect_main_device"]]
            if rec is not None and rec.poll() is not None:
                raise CaptureError("capture exited before the burst could play")
            remaining = deadline - time.monotonic() - 0.4
            if remaining <= 0:
                raise RigError("capture timed out before the burst could play")
            pl = self._popen(pcmd, cancel=cancel, owner=owner, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
            try:
                out, err = pl.communicate(timeout=min(BURST_PLAY_TIMEOUT_S, remaining))
            except subprocess.TimeoutExpired:
                self.stop(owner)
                raise RigError("the burst did not finish in time: stopped")
            finally:
                self._forget(pl)
            if cancel.is_set():
                raise Cancelled()
            try:
                reply = json.loads((out or "").strip().splitlines()[-1])
            except (ValueError, IndexError):
                reply = None
            if reply is None:
                raise RigError(f"avdsp measure play failed: {(err or out or '').strip()[:300]}")
            parsed = play_reply(reply)
            if not parsed[0]:
                raise play_refusal(parsed)
            if rec is None:
                return None
            if cancel.wait(0.4):
                raise Cancelled()
            if rec.poll() is not None:
                raise CaptureError("capture exited before the burst recording finished")
            rec.send_signal(signal.SIGINT)
            try:
                rec.wait(timeout=max(0, min(5, deadline - time.monotonic())))
            except subprocess.TimeoutExpired as e:
                raise CaptureError("capture did not finish in time") from e
        finally:
            if rec is not None:
                self._forget(rec)
                if rec.stderr is not None:
                    rec.stderr.close()
            if rec is not None and rec.poll() is None:
                try:
                    os.killpg(rec.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    rec.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        try:
            fs, x = audio_io.read_wav(rp)
        except (OSError, ValueError) as e:
            raise CaptureError("could not read the microphone recording") from e
        if fs != FS or (x.shape[1] if x.ndim == 2 else 1) != cap["channels"]:
            raise CaptureError("unexpected capture format")
        return analyse_burst(x, fs, cap["mic_ch"], spec["target"], spec["level_dbfs"])

    def _stop_id(self, rid, timeout):
        """`avdsp ctl measure stop --id RID`: Audivane stops that run only (a reservation is
        revoked, a playing run faded and drained, an ended one reports so) and replies once
        its output ended (status.output_ended true). None when it confirmed that, or when
        the id cannot play: unknown_id evicted (this instance issued it and its result aged
        out), or never_issued from another instance than the one that reserved it (Audivane
        restarted). Else (state, what failed): state "playing" (it still plays) or "unknown"
        (no reply, stop_unconfirmed, or an answer that confirms nothing)."""
        obj, err = self._avdsp(["measure", "stop", "--id", rid], timeout)
        if obj is None:
            return "unknown", f"could not ask Audivane DSP to stop roomcal's run ({err})"
        res = obj.get("result")
        st = obj.get("status") if isinstance(obj.get("status"), dict) else {}
        if res in ("stopped", "already_ended", "cancelled_before_start"):
            if st.get("output_ended") is not True:
                return "unknown", play_error_text("stop_unconfirmed")
            return None
        if res == "error" and obj.get("code") == "unknown_id":
            with self._lock:
                inst = self._inst.get(rid)
            if obj.get("reason") == "evicted":
                return None
            if obj.get("reason") == "never_issued" and inst and obj.get("instance") and obj["instance"] != inst:
                return None
            return "unknown", (f"Audivane DSP does not know roomcal's run {rid} "
                               f"({obj.get('reason') or 'no reason'}, instance {obj.get('instance')})")
        if res == "error":                   # stop_unconfirmed, no answer from the daemon ...
            return "unknown", play_error_text(str(obj.get("code")), str(obj.get("message") or ""), st, _reason(obj))
        if st.get("state") in ("reserved", "preparing", "lead_in", "playing", "tail"):
            return "playing", f"Audivane DSP still plays roomcal's run ({st.get('state')})"
        return "unknown", f"Audivane DSP gave an unexpected reply to stop ({json.dumps(obj)[:120]})"

    def _revoke(self, nonce, timeout):
        """`avdsp ctl measure stop --nonce N --client roomcal`: revokes the live reservation
        a reserve with that nonce made, whose id roomcal never learned. None when no such
        reservation stands any more (revoked now: cancelled_before_start; or unknown_id:
        none matched, it expired, or a play claimed it, and roomcal holds that id), else
        ("unknown", what failed)."""
        obj, err = self._avdsp(["measure", "stop", "--nonce", nonce, "--client", CLIENT], timeout)
        if obj is None:
            return "unknown", f"could not ask Audivane DSP to revoke roomcal's reservation ({err})"
        st = obj.get("status") if isinstance(obj.get("status"), dict) else {}
        if obj.get("result") == "cancelled_before_start" and st.get("output_ended") is True:
            return None
        if obj.get("result") == "error" and obj.get("code") == "unknown_id":
            return None
        return "unknown", (play_error_text(str(obj.get("code")), str(obj.get("message") or ""), st, _reason(obj))
                           if obj.get("result") == "error" else
                           f"Audivane DSP gave an unexpected reply to revoke ({json.dumps(obj)[:120]})")

    def _end_nonce(self, owner, nonce, timeout):
        """Revokes by nonce and forgets it when that settles it: None, or (state, what
        failed). A revoke sent while the reserve was still in flight settles nothing."""
        with self._lock:
            inflight = nonce in self._inflight
        e = self._revoke(nonce, timeout)
        if e:
            return e
        if not self._forget_target(owner, ("nonce", nonce), sent_inflight=inflight):
            return IN_FLIGHT
        return None

    def stop(self, owner=ALL):
        """Stops run `owner` (ALL: every run): sound first (each of its run ids by targeted
        stop, which never touches another run, and each reservation whose id it never
        learned by its nonce), then its processes. One deadline, STOP_WAIT_S, bounds the
        avdsp calls. Returns None, or what failed (the sound may still play)."""
        with self._stop_lock:
            end = time.monotonic() + STOP_WAIT_S
            errs = []
            if self.avdsp:
                for kind, v in self._targets(owner):
                    if kind == "nonce":
                        # a nonce whose reserve is still in flight stays tracked (not a
                        # failure: nothing plays yet; settle ends it)
                        e = self._end_nonce(owner, v, end - time.monotonic())
                        if e is IN_FLIGHT:
                            e = None
                    else:
                        e = self._stop_id(v, end - time.monotonic())
                    if e:
                        errs.append(e[1])
            left = self._kill_ours(owner=owner)
            if left:
                errs.append(f"{len(left)} roomcal child process(es) did not exit")
            return "; ".join(dict.fromkeys(errs)) or None

    def settle(self, owner, wait_s=STOP_WAIT_S):
        """After a run's rig call returned: None once Audivane confirms each of the run's
        ids ended (a targeted stop: a finished run reports so, a reservation never played is
        revoked, a run still on its way is stopped; a reservation whose id it never learned is
        revoked by its nonce). Holds the stop lock, so it never runs
        beside a Stop. When wait_s (one deadline, avdsp calls included) runs out first:
        (state, what failed), state "playing" or "unknown"."""
        with self._stop_lock:
            end = time.monotonic() + wait_s
            if not self.avdsp:
                return None
            while True:
                # read each pass: a reserve still in flight may have turned its nonce into an id
                ids = self._targets(owner)
                if not ids:
                    return None
                last = None
                for kind, v in ids:
                    if kind == "nonce":
                        e = self._end_nonce(owner, v, end - time.monotonic())
                    else:
                        e = self._stop_id(v, end - time.monotonic())
                        if not e:
                            self._forget_target(owner, (kind, v))
                    last = e or last
                if last is None and not self._targets(owner):
                    return None
                if time.monotonic() >= end:
                    return last or IN_FLIGHT
                time.sleep(min(0.2, max(0.0, end - time.monotonic())))

    def level_probe(self, capture):
        return LevelProbe(self, capture)

    def _bundle_command(self, action):
        self._need_avdsp()
        code, out, err = self._run([self.avdsp, "ctl", "--json", "bundle", action], timeout=60)
        if code:
            raise RigError(f"bundle {action} failed: {(err or out).strip()[:300]}")
        try:
            reply = json.loads(out)
        except ValueError:
            raise RigError(f"invalid reply to bundle {action}") from None
        if reply is not None and not isinstance(reply, dict):
            raise RigError(f"invalid reply to bundle {action}")
        return reply

    def show_bundle(self):
        """Only an explicit JSON null means no calibration."""
        cal = self._bundle_command("show")
        if cal is not None and not cal.get("calibration_revision"):
            raise RigError("Audivane DSP did not report the current calibration revision")
        return cal

    def get_config(self):
        self._need_avdsp()
        code, out, _ = self._run([self.avdsp, "ctl", "--json", "config", "get"])
        if not code:
            try:
                config = json.loads(out)
            except ValueError:
                config = None
            if isinstance(config, dict):
                return config
        raise RigError("Could not read the saved follower settings from Audivane DSP.")

    def unload_bundle(self, on_line=lambda s: None):
        reply = self._bundle_command("unload")
        if reply is not None:
            if not isinstance(reply.get("notes"), list):
                raise RigError("invalid reply to bundle unload")
            for note in reply["notes"]:
                on_line(str(note))

    def load_bundle(self, manifest, on_line=lambda s: None):
        """Load the bundle and return its CalibrationStatus, including the Verify revision."""
        self._need_avdsp()
        code, out, err = self._run([self.avdsp, "ctl", "--json", "bundle", "load", manifest], timeout=60)
        if code != 0:
            for ln in (out + err).splitlines():
                on_line(ln)
            raise RigError(f"bundle load failed: {(err or out).strip()[:300]}")
        try:
            cal = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            cal = {}
        cal = cal if isinstance(cal, dict) else {}
        on_line(f"loaded {cal.get('label') or os.path.basename(os.path.dirname(manifest))}")
        for w in cal.get("warnings") or []:
            on_line(f"warning: {w}")
        rev = cal.get("calibration_revision")
        if not isinstance(rev, str) or not rev or not isinstance(cal.get("devices"), list):
            st, _ = self.audivane_status()
            current = (st or {}).get("calibration")
            if (isinstance(current, dict) and current.get("path") == os.path.realpath(manifest)
                    and (not rev or rev == current.get("calibration_revision"))):
                cal = current
                rev = cal.get("calibration_revision")
        if not isinstance(rev, str) or not rev:
            raise RigError(f"Audivane DSP reports no calibration revision: {UPDATE_AVDSP}")
        code, out, err = self._run([self.avdsp, "ctl", "conv", "list"], timeout=20)
        for ln in out.splitlines():
            on_line(ln)
        return cal


class LevelProbe:
    """The live mic level while idle: a capture streaming raw S32 frames, read in 0.2 s
    blocks. close() stops it (ALSA capture is exclusive, so before every run)."""

    def __init__(self, rig, capture, block_s=0.2):
        self.rig, self.cap = rig, capture
        self.n = int(block_s * FS)
        ch = int(capture["channels"])
        if capture["backend"] == "alsa":
            argv = ["arecord", "-q", "-D", capture["device"], "-c", str(ch), "-f", "S32_LE", "-r", str(FS), "-t", "raw"]
        else:
            argv = ["pw-record", "--rate", str(FS), "--channels", str(ch), "--format", "s32", "--raw"]
            if capture.get("device"):
                argv += ["--target", capture["device"]]
            argv.append("-")
        self.p = rig._popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.ch = ch

    def read(self):
        want = self.n * self.ch * 4
        buf = b""
        while len(buf) < want:
            chunk = self.p.stdout.read(want - len(buf))
            if not chunk:
                return None
            buf += chunk
        x = np.frombuffer(buf, dtype="<i4").reshape(-1, self.ch)[:, min(int(self.cap["mic_ch"]), self.ch - 1)]
        x = x.astype(np.float64) / 2 ** 31
        pk = float(np.max(np.abs(x)))
        return {"t": int(time.time() * 1000), "peak_dbfs": round(_db(pk), 1),
                "rms_dbfs": round(_db(np.sqrt(np.mean(x ** 2))), 1), "clip": pk > 10 ** (CLIP_DBFS / 20)}

    def close(self):
        if self.p.poll() is None:
            try:
                os.killpg(self.p.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait(timeout=5)
        self.rig._forget(self.p)



DRY_CAPTURE = "hw:CARD=USB,DEV=0"
DRY_MAIN = "hw:CARD=USB,DEV=0"
DRY_FOLLOWER = "hw:CARD=USB_1,DEV=0"
DRY_GAIN_DB = 6.0          # the made-up mic peak sits this far over the played level
DRY_NOISE_DBFS = -70.0


def _seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def _frac_impulse(n, pos, amp, half=16):
    """A band-limited impulse at fractional index pos (windowed sinc)."""
    out = np.zeros(n)
    i0 = int(np.floor(pos))
    k = np.arange(i0 - half, i0 + half + 1)
    k = k[(k >= 0) & (k < n)]
    t = k - pos
    out[k] = amp * np.sinc(t) * (0.5 + 0.5 * np.cos(np.pi * np.clip(t / (half + 1), -1, 1)))
    return out


def synthetic_ir(src, mic, t0_ms, fs=FS, pre=int(0.4 * FS), n=int(1.9 * FS), sub=False, seed=0):
    """A made-up room response from speaker position src to mic position mic (cm): the
    direct sound, a floor and a back-wall reflection, two slowly decaying room modes and a
    noise tail; time zero at index pre is t0_ms after the sound leaves (the reference's
    arrival). A sub is low-passed at 100 Hz, a main high-passed at 45 Hz."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed)
    c = 34.3                                            # cm per ms

    def tap(p, gain):
        d = math.dist(p, mic)
        return pre + (d / c - t0_ms) * fs / 1e3, gain * 100.0 / max(d, 10.0)
    s = (src["x"], src["y"], src["z"])
    h = np.zeros(n)
    for p, g in ((s, 1.0), ((s[0], s[1], -2 * 110 - s[2]), 0.5), ((s[0], -2 * 150 - s[1], s[2]), 0.35)):
        pos, a = tap(p, g)
        if 0 <= pos < n - 20:
            h += _frac_impulse(n, pos, a)
    t = (np.arange(n) - pre) / fs
    arr = tap(s, 1.0)[0]
    on = np.arange(n) >= arr
    for f0, t60, a in ((47.0, 0.5, 0.08), (113.0, 0.35, 0.05)):
        amp = a * (0.6 + 0.4 * math.cos(2 * math.pi * (mic[0] / 120 + mic[1] / 170) * f0 / 50))
        h += on * amp * np.sin(2 * np.pi * f0 * (t - t[int(min(arr, n - 1))])) * 10 ** (-3 * np.maximum(t, 0) / t60)
    h += on * rng.standard_normal(n) * 2e-3 * 10 ** (-3 * np.maximum(t, 0) / 0.4)
    sos = butter(4, 100.0, "lowpass", fs=fs, output="sos") if sub else butter(2, 45.0, "highpass", fs=fs, output="sos")
    return sosfilt(sos, h)


class DryRig(_Base):
    """No sound. source: a folder of pNN runs to replay in turn, or "synthetic" (runs made
    up from Setup's room and the planned spot). run_s: how long a made-up run takes.

    It keeps the local rig's promises in its own terms: a pretend playback starts only under
    the lock after a cancel check (`plays` records each one, its owner, start and end), and
    stop(owner) ends only that run's playback and returns once none of it plays.
    `main_device` stands for Audivane's main device and `calibration` for the loaded bundle,
    so tests can change them; a run checks its expectations (main device, calibration
    revision) against them as Audivane does at arm. `stop_fails` makes stop() fail and
    settle() report sound; `fail_next` (code, message, status) makes the next pretend
    playback end as Audivane would with that error; `measure_run` False stands for an
    Audivane without scoped measurement runs."""
    kind = "dry"

    def __init__(self, source="synthetic", run_s=4.0, burst_s=1.5):
        super().__init__()
        self.source = source
        self.run_s, self.burst_s = run_s, burst_s
        self._cv = threading.Condition(self._lock)
        self._n = 0
        self.stop_fails = False       # Audivane keeps playing: stop() fails, settle() says playing
        self.status_unknown = False   # Audivane does not answer: settle() says unknown
        self.plays = []               # {"what", "owner", "start", "end"} per pretend playback
        self.main_device = DRY_MAIN
        self.calibration = None
        self.followers = [self._follower(DRY_FOLLOWER)]
        self._bundle_added = set()
        self.measure_run = True
        self.fail_next = None         # (code, message, status): the next playback ends so
        self._instance = secrets.token_hex(8)
        self._rev = 0
        self.runs = []
        if source and source != "synthetic":
            self.runs = sorted(p[:-5] for p in glob.glob(os.path.join(source, "p[0-9]*.json"))
                               if os.path.isfile(p[:-5] + ".npz"))
            if not self.runs:
                raise RigError(f"--dry-run {source}: no pNN.json/.npz runs there")

    def discover(self, capture=None):
        return {"scanned_at": int(time.time() * 1000),
                "tools": {**{k: False for k in TOOLS}, "avdsp": None},
                "audivane": self._audivane(),
                "playback": [],
                "capture": [{"backend": "alsa", "id": DRY_CAPTURE, "label": "dry run: USB Audio", "channels": 2,
                             "rate_ok": True}]}

    def _audivane(self):
        return {"running": True, "error": None if self.measure_run else UPDATE_AVDSP, "measure_run": self.measure_run,
                "volume_db": -10.0, "outputs": [
            {"device": "master", "label": "dry run: main output", "role": "master", "state": "ready",
             "resolved": self.main_device, "output_channels": [0, 1]}] + [
            {"device": f["device"], "label": "dry run: follower", "role": "follower", "state": "locked",
             "resolved": f["device"], "output_channels": [0, 1], "trim_ms": 0.0} for f in self.followers]}

    def live(self):
        return {"audivane": self._audivane(), "calibration": copy.deepcopy(self.calibration)}

    def volume_db(self):
        return -10.0

    def _sleep(self, s, cancel, rec):
        end = time.time() + s
        while time.time() < end:
            if cancel.is_set() or rec["stopped"]:
                raise Cancelled()
            time.sleep(min(0.05, max(0.0, end - time.time())))

    def _pretend(self, what, seconds, cancel, owner=None):
        """A pretend playback of `seconds` for run `owner`: started under the lock after the
        cancel check, recorded in `plays`."""
        with self._lock:
            if cancel.is_set():
                raise Cancelled()
            rec = {"what": what, "owner": owner, "start": time.time(), "end": None, "stopped": False}
            self.plays.append(rec)
            del self.plays[:-200]
        try:
            self._sleep(seconds, cancel, rec)
        finally:
            with self._lock:
                rec["end"] = time.time()
                self._cv.notify_all()

    def _playing(self, owner):
        return [r for r in self.plays if r["end"] is None and (owner is ALL or r["owner"] == owner)]

    def stop(self, owner=ALL):
        """Ends run owner's pretend playback (ALL: every run's) and returns once none of it
        plays (None), or what failed."""
        with self._stop_lock, self._lock:
            for r in self._playing(owner):
                r["stopped"] = True
            if self.stop_fails:
                return "the dry run did not stop"
            ok = self._cv.wait_for(lambda: not self._playing(owner), timeout=2.0)
        return None if ok else "the dry run did not stop"

    def settle(self, owner, wait_s=STOP_WAIT_S):
        with self._stop_lock:
            if self.status_unknown:
                time.sleep(min(wait_s, 0.2))
                return "unknown", "could not ask the dry run what it plays"
            with self._lock:
                if self.stop_fails or not self._cv.wait_for(lambda: not self._playing(owner), timeout=wait_s):
                    return "playing", "the dry run still plays"
            return None

    def release(self, owner):
        pass

    def _armed(self, spec):
        """Audivane's checks at arm and the test's fail_next: PlayRefused, or None."""
        if not self.measure_run:
            return PlayRefused("unsupported", "not played: " + UPDATE_AVDSP)
        want = spec.get("expect_main_device")
        if want and want != self.main_device:
            return PlayRefused("precondition_failed", play_error_text("precondition_failed", reason="main_device"),
                               reason="main_device")
        rev = spec.get("calibration_revision")
        if spec.get("active") and rev and rev != (self.calibration or {}).get("calibration_revision"):
            return PlayRefused("precondition_failed", play_error_text("precondition_failed", reason="calibration"),
                               reason="calibration")
        return None

    def _played(self, spec):
        """The pretend playback's end: PlayRefused for fail_next (consumed), or None."""
        f, self.fail_next = self.fail_next, None
        if f is None:
            return None
        code, msg, st = f
        return PlayRefused(code, play_error_text(code, msg, st), st, _reason(st))

    def measure(self, spec, cancel, on_line=lambda s: None, before_play=None, after_reserve=None):
        os.makedirs(os.path.dirname(spec["base"]), exist_ok=True)
        on_line(f"dry run: {spec['id']} ({', '.join(spec['targets'])})")
        if before_play is not None:
            before_play()
        if after_reserve is not None:
            after_reserve()
        e = self._armed(spec)
        if e:
            raise e
        self._pretend(("measure", spec["id"]), self.run_s, cancel, spec.get("owner"))
        e = self._played(spec)
        if e:
            raise e
        if self.runs:
            self._replay(spec)
        else:
            self._synthesise(spec)
        on_line("dry run: saved")
        return run_quality(*load_run(spec["base"]))

    def _status(self, spec, level):
        """The play reply a dry run keeps: done, its run id and its file's peak."""
        self._n_id = getattr(self, "_n_id", 0) + 1
        routed = {r["device"] for rs in spec["targets"].values() for r in rs}
        trims = {o["resolved"]: o["trim_ms"] for o in self._audivane()["outputs"]
                 if o.get("role") == "follower" and o.get("resolved") in routed and "trim_ms" in o}
        return {"command": ["dry"], "follower_trims_ms": trims, "status": {
            "run": self._n_id, "run_id": f"dry-{self._n_id}", "instance": "dry", "client": CLIENT, "result": "done",
            "state": "done", "error": None, "ceiling_dbfs": spec.get("ceiling_dbfs", spec["level_dbfs"]),
            "devices": [{"device": self.main_device, "role": "master", "peak_dbfs": round(level, 2), "drained": True}]}}

    def _replay(self, spec):
        src = self.runs[self._n % len(self.runs)]
        self._n += 1
        with open(src + ".json") as fh:
            meta = json.load(fh)
        z = np.load(src + ".npz")
        arrays = {k: z[k] for k in z.files}
        if spec.get("setting") is not None and "ir_S" in arrays:
            deg = setting_degrees(spec["setting"])
            for ch in ("L", "R"):
                if f"ir_{ch}" in arrays:
                    arrays[f"ir_{ch}"] = arrays[f"ir_{ch}"] + _rotate(arrays["ir_S"], deg)
            arrays = {k: v for k, v in arrays.items() if not k.endswith("_S")}
            meta["targets"].pop("S", None)
        meta.update(time=time.time(), note=f"dry run, replayed {os.path.basename(src)}", capture=None,
                    measure_play=self._status(spec, file_dbfs(spec)))
        np.savez(spec["base"] + ".npz", **arrays)
        with open(spec["base"] + ".json", "w") as fh:
            json.dump(meta, fh)

    def _synthesise(self, spec):
        room = spec["room"]
        p = spec.get("planned") or {"x": 0.0, "y": 0.0, "z": 0.0}
        rng = np.random.default_rng(_seed(spec["id"], self._n))
        self._n += 1
        if spec.get("planned") is None:            # a free spot: somewhere near the seat
            p = {"x": float(rng.uniform(-25, 25)), "y": 0.0, "z": 0.0}
        mic = (p["x"] + rng.normal(0, 1.0), p["y"] + rng.normal(0, 1.0), p["z"] + rng.normal(0, 0.5))
        srcs = {"L": room["L"], "R": room["R"], "S": room.get("S") or {"x": 0.0, "y": 180.0, "z": -60.0}}
        names = [n for n in spec["targets"] if n in srcs]
        t_ref = math.dist((srcs["L"]["x"], srcs["L"]["y"], srcs["L"]["z"]), mic) / 34.3
        arrays, tg = {}, {}
        sub_in_path = spec.get("sub") == "in_path"
        for n in names:
            h = synthetic_ir(srcs[n], mic, t_ref, sub=(n == "S"), seed=_seed(spec["id"], n))
            if n in ("L", "R") and (sub_in_path or (spec.get("active") and len(spec["targets"][n]) > 1)):      # the sub plays the same signal in the mains' path
                hs = synthetic_ir(srcs["S"], mic, t_ref, sub=True, seed=_seed(spec["id"], "S"))
                h = h + _rotate(hs, setting_degrees(spec.get("setting") or 0))
            d = math.dist((srcs[n]["x"], srcs[n]["y"], srcs[n]["z"]), mic) / 34.3
            peak_ms = d - t_ref + (1.2 if n == "S" else 0.0)
            if n == "S":
                h = len(spec["targets"][n]) * np.roll(h, int(round(1.2 * FS / 1e3)))
            r2 = h + rng.standard_normal(len(h)) * 1e-6
            arrays[f"ir_{n}"] = h
            arrays[f"irs_{n}"] = np.array([h, r2])
            tg[n] = {"peak_ms": peak_ms, "peak_phase_deg": 0.0, "peak_to_tail_db": 60.0, "harm_c": {}}
        level = float(spec["level_dbfs"])
        cfg = {"fs": FS, "targets": [[n, k] for k, n in enumerate(names)], "f1": spec["f1_hz"], "f2": 20000.0,
               "sweep_len": spec["sweep_s"], "repeats": 2, "level_db": level, "gap_s": spec["gap_s"],
               "preroll_s": spec["preroll_s"],
               "routes": {n: [[r["device"], r["channel"]] for r in spec["targets"][n]] for n in names}}
        if spec.get("physical_destinations"):
            cfg["physical_destinations"] = spec["physical_destinations"]
        meta = {"cfg": cfg, "info": {"drift_ppm": 0.0, "ref_snr_db": [60.0, 60.0], "noise_rms_dbfs": DRY_NOISE_DBFS,
                                     "mic_peak_dbfs": round(level + DRY_GAIN_DB, 1),
                                     "clipped": level + DRY_GAIN_DB > CLIP_DBFS, "ir_pre_samples": int(0.4 * FS)},
                "targets": tg, "mic_ch": spec["capture"]["mic_ch"], "det_ch": None, "capture": None,
                "time": time.time(), "note": "dry run, synthetic room", "play_backend": "dry",
                "dry_mic_cm": [round(v, 2) for v in mic], "measure_play": self._status(spec, file_dbfs(spec))}
        np.savez(spec["base"] + ".npz", **arrays)
        with open(spec["base"] + ".json", "w") as fh:
            json.dump(meta, fh)

    def burst(self, spec, cancel, on_line=lambda s: None, before_play=None, after_reserve=None):
        if before_play is not None:
            before_play()
        if after_reserve is not None:
            after_reserve()
        e = self._armed(spec)
        if e:
            raise e
        self._pretend(("burst", spec["target"]), self.burst_s, cancel, spec.get("owner"))
        e = self._played(spec)
        if e:
            raise e
        cap = spec["capture"]
        if cap is None:
            return None
        ch = max(1, int(cap["channels"]))
        rng = np.random.default_rng(_seed(spec["target"], spec["level_dbfs"]))
        n = int(3.0 * FS)
        x = rng.standard_normal((n, ch)) * 10 ** (DRY_NOISE_DBFS / 20)
        b = burst_signal(spec["level_dbfs"] + DRY_GAIN_DB)
        s0 = int(1.0 * FS)
        x[s0:s0 + len(b), min(int(cap["mic_ch"]), ch - 1)] += b
        return analyse_burst(np.clip(x, -1, 1), FS, cap["mic_ch"], spec["target"], spec["level_dbfs"])

    def level_probe(self, capture):
        return DryProbe(capture)

    def show_bundle(self):
        if self.status_unknown:
            raise RigError("Audivane DSP did not answer")
        return copy.deepcopy(self.calibration)

    def get_config(self):
        config = {"outputs": {"followers": copy.deepcopy(self.followers)}}
        if self.calibration:
            parts = [{"device": p["device"], "restore": {"added": p["device"] in self._bundle_added}}
                     for p in self.calibration["devices"] if p["role"] == "follower"]
            config["calibration"] = {"path": self.calibration["path"], "followers": parts}
        return config

    @staticmethod
    def _follower(name):
        return {"device": name, "enabled": True, "volume_db": 0.0, "trim_ms": 0.0,
                "follow_volume": True, "chain_patch": {}}

    def _replace_followers(self, devices):
        wanted = [p["device"] for p in devices if p["role"] == "follower"]
        self.followers = [f for f in self.followers if f["device"] not in self._bundle_added or f["device"] in wanted]
        self._bundle_added.intersection_update(wanted)
        for name in wanted:
            if not any(f["device"] == name for f in self.followers):
                self.followers.append(self._follower(name))
                self._bundle_added.add(name)

    def unload_bundle(self, on_line=lambda s: None):
        self._replace_followers([])
        self._rev += 1
        self.calibration = None
        on_line("dry run: would unload the calibration")

    def load_bundle(self, manifest, on_line=lambda s: None):
        with open(manifest) as fh:
            bundle = json.load(fh)
        label = bundle.get("label", "?")
        devices = [{"role": p["role"], "device": self.main_device if p["role"] == "master" else p["device"],
                    "gain_db": p.get("gain_db", 0.0), "manifest_gain_db": p.get("gain_db", 0.0),
                    "trim_ms": p.get("trim_ms", 0.0), "installed": True} for p in bundle["devices"]]
        lines = [f"dry run: would load {os.path.basename(os.path.dirname(manifest))} ({label})",
                 f"0: Room calibration: {label}  [on] (calibration)"]
        self._rev += 1
        self._replace_followers(devices)
        self.calibration = {"label": label, "path": os.path.realpath(manifest), "enabled": True,
                            "calibration_revision": f"dry:{self._instance}:{self._rev}", "devices": devices}
        for ln in lines:
            on_line(ln)
        return copy.deepcopy(self.calibration)


class DryProbe:
    def __init__(self, capture):
        self.rng = np.random.default_rng(1)

    def read(self):
        time.sleep(0.2)
        rms = DRY_NOISE_DBFS + 5 + float(self.rng.normal(0, 1.5))
        return {"t": int(time.time() * 1000), "peak_dbfs": round(rms + 10, 1), "rms_dbfs": round(rms, 1),
                "clip": False}

    def close(self):
        pass


def setting_degrees(st):
    t = str(st).strip().lower()
    if t in ("inv", "inverted", "invert", "-", "reverse"):
        return 180.0
    try:
        return float(t.rstrip("°").replace("deg", ""))
    except ValueError:
        return 0.0


def _rotate(s, deg):
    s = np.asarray(s, float)
    n = 2 * len(s)
    sp = np.fft.rfft(s, n) * np.exp(-1j * np.deg2rad(deg))
    sp[0] = sp[0].real
    return np.fft.irfft(sp, n)[: len(s)]


def make(dry_source=None):
    return DryRig(dry_source) if dry_source else LocalRig()
