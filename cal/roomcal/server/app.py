"""The measurement UI's state and commands: one open session, the run scheduler (countdown,
one run at a time, stop), Setup checks, jobs and the event hub.

A run (a burst or a sweep run) is one state machine, `self.run`, changed only under
`self.lock`: a command checks the session and plan, snapshots the outputs and reserves the
run in one locked step. Each run has its own token: the rig's children and stimulus folders
belong to it, and a countdown's ready acks name it. A countdown starts only when a page
whose event stream is still open acknowledged it in its last READY_FINAL_MS
(`/api/run/ready`). Right before playback the worker asks Audivane for its outputs (and, in
Verify, its calibration) and checks them against the run under the lock. Audivane checks
the main device, output pairs and calibration revision again at arm and enforces the
selected level as the ceiling. Stop sets the run's cancel
event under the lock before it asks the rig to stop that run, and the rig reserves an
Audivane run id only after checking that event under its own lock. After its rig call the
worker holds the run (phase stopping) until Audivane confirms each of the run's ids ended,
so no next run starts while one might play; Stop works again meanwhile. The run stays
reserved until every Stop call made for it has returned (`_stops`), and the rig runs
settle and stop one at a time; Stop and settle name the run's ids, so they never touch
another run. The worker always clears its run when it exits.

The HTTP layer (http.py) only parses requests and calls `command`, `snapshot`,
`response` and `subscribe`. Every reply is a dict; errors raise ApiError.
"""
import copy
import json
import os
import queue
import secrets
import shutil
import threading
import time

import numpy as np

from .. import __version__, audio_io, quality
from . import geometry, miccal, recovery, rig as RG, session as S
from .api import ApiError, _int, _num, bad
from .calibration import CalibrationCommands
from .events import EventStreams
from .jobs import BackgroundJobs

# Preserve existing imports from roomcal.server.app.
from .calibration import DESIGN_RESERVED as DESIGN_RESERVED, VARIANTS as VARIANTS, design_warnings as design_warnings
from .events import STATE_MIN_INTERVAL_S as STATE_MIN_INTERVAL_S
from .jobs import JOB_TIMEOUT_S as JOB_TIMEOUT_S, JOBS_KEEP as JOBS_KEEP

LOG_SHOW = 40
LEVEL_PROBE_BACKOFF_S = 2.0
TARGET_NAMES = ("L", "R", "S")
READY_FINAL_MS = 500               # a countdown starts on a ready ack from its last 0.5 s ...
READY_GRACE_MS = 3000               # ... or up to this long past starts_at, else it lapses
VERIFY_NEAR_CLIP_DBFS = -3.0        # a verify capture over this mic peak gets a warning


def deep_merge(base, patch, replace=("targets", "phase_settings", "L", "R", "S")):
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in replace:
            out[k] = deep_merge(out[k], v, replace)
        else:
            out[k] = copy.deepcopy(v)
    return out


def home_short(path):
    home = os.path.expanduser("~")
    p = os.path.abspath(path)
    return "~" + p[len(home):] if p == home or p.startswith(home + os.sep) else p


class App(EventStreams, BackgroundJobs, CalibrationCommands):
    def __init__(self, sessions_dir, rig, dry=False, urls=None, secure=False, auto_open=True):
        self.dir = os.path.abspath(sessions_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.rig = rig
        self.dry = dry
        self.urls = urls or {"local": "", "lan": []}
        self.secure = secure
        self.lock = threading.RLock()
        self.ear_work = threading.Lock()
        self._stops_done = threading.Condition(self.lock)   # a Stop call for the run returned
        self.rev = 0
        self.sess = None
        self.devices = None
        self.burst_error = None
        self.run = None                  # the snapshot's run plus private keys (leading _)
        self.jobs = []
        self.srv_log = []
        self.fail_streak = 0
        self.subs = []                   # [(queue, wants level)]
        self._dirty = threading.Event()
        self._quit = threading.Event()
        self._probe = None
        self._probe_lock = threading.Lock()
        self._resp_cache = {}
        self._sess_list = (0.0, [])
        self._threads = []
        self._job_procs = []
        self._active_designs = set()
        if auto_open:
            ss = sorted(S.list_sessions(self.dir), key=lambda x: x["modified"])
            if ss:
                try:
                    self._open(ss[-1]["name"])
                except (OSError, ValueError, KeyError) as e:
                    self.log(f"could not open {ss[-1]['name']}: {e}")

    def start(self):
        for fn in (self._broadcaster, self._ticker, self._leveller):
            t = threading.Thread(target=fn, daemon=True, name=fn.__name__)
            t.start()
            self._threads.append(t)
        self.scan()

    def shutdown(self):
        """Stops a run or countdown (sound first), the level probe and the threads."""
        self._quit.set()
        with self.lock:
            r = self.run
        if r is not None:
            r["_cancel"].set()
            if r["phase"] != "countdown":
                err = self.rig.stop()
                if err:
                    self.log(f"STOP FAILED: {err}")
        self._close_probe()
        if r is not None and r.get("_thread"):
            r["_thread"].join(15)
        self._kill_jobs()
        for q, _ in list(self.subs):
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        self._dirty.set()
        for t in self._threads:
            t.join(2)

    def log(self, text):
        with self.lock:
            if self.sess:
                self.sess.log(text)
            else:
                self.srv_log = (self.srv_log + [{"t": S.now_ms(), "text": text}])[-LOG_SHOW:]
        self.changed()

    def _save(self):
        if self.sess:
            self._sess_list = (0.0, [])
            S.save(S.path_of(self.dir, self.sess.name), self.sess)

    def session_dir(self):
        return os.path.join(self.dir, self.sess.name) if self.sess else None

    def _need_session(self):
        if not self.sess:
            raise ApiError(400, "invalid", "no session open")
        return self.sess

    def _sessions(self):
        now = time.time()
        if now - self._sess_list[0] > 2.0:
            self._sess_list = (now, S.list_sessions(self.dir))
        return copy.deepcopy(self._sess_list[1])

    def _setup(self):
        return self.sess.setup if self.sess else self._default_setup()

    def _default_setup(self):
        st = S.default_setup()
        if self.dry:
            st["playback"]["backend"] = "dry"
            st["capture"].update(backend="dry", device=RG.DRY_CAPTURE)
        return st

    def run_level(self, role=None):
        st = self._setup()
        if role is None:
            role = "verify" if self.sess and self.sess.d["step"] == "verify" else "seat"
        return st["verify_level_dbfs"] if role == "verify" else st["level_dbfs"]

    def resolved_routes(self, aud=None, role=None):
        """The physical outputs of each target's sweep."""
        if self._is_verify(role):
            targets = (self.sess.d.get("loaded") or {}).get("destinations")
        else:
            targets = self._run_targets(role)
        return self._resolve_targets(targets, aud)

    @staticmethod
    def _keepalive_routes(destinations, inputs):
        """Physical outputs with keepalive but no sweep for each Verify target."""
        if not destinations or not inputs or inputs.keys() != destinations.keys():
            return {}
        return {n: extra for n, rs in inputs.items()
                if (extra := [r for r in rs if r not in destinations[n]])}

    def _resolve_targets(self, targets, aud=None):
        """{target: [[device, engine channel, physical channel]]}: the live route mapping
        ("master" as the main device's name), from `aud` (Devices.audivane) or the last scan.
        None when a route's device is unknown (no scan, Audivane down, a missing follower)."""
        aud = aud if aud is not None else (self.devices or {}).get("audivane")
        if not aud or not aud.get("running"):
            return None
        dev = {o["device"]: o for o in aud.get("outputs", [])}
        dev.update({o["resolved"]: o for o in aud.get("outputs", []) if o.get("resolved")})
        if not targets:
            return None
        out = {}
        for n, rs in sorted(targets.items()):
            row = []
            for r in rs:
                o = dev.get(r["device"], {})
                d, pair = o.get("resolved"), o.get("output_channels")
                ch = r["channel"]
                if not d or ch not in (0, 1) or not audio_io.valid_output_pair(pair):
                    return None
                row.append([d, ch, pair[ch]])
            out[n] = row
        return out

    def main_device(self, aud=None):
        """The main device's name ("master" resolved) in `aud` (default: the last scan), or None."""
        aud = aud if aud is not None else (self.devices or {}).get("audivane")
        return next((o.get("resolved") for o in (aud or {}).get("outputs", []) if o.get("role") == "master"), None)

    def _output_pairs(self, routes, aud=None, *, keepalive=None):
        aud = aud if aud is not None else (self.devices or {}).get("audivane")
        devices = {r[0] for mapping in (routes, keepalive or {}) for rs in mapping.values() for r in rs}
        return {o["resolved"]: list(o["output_channels"]) for o in (aud or {}).get("outputs", [])
                if o.get("resolved") in devices}

    def _pair_warning(self, loaded, aud):
        measured = loaded.get("physical_destinations") or {}
        if not measured or not (aud or {}).get("running"):
            return None
        pairs = {o["resolved"]: o["output_channels"] for o in aud.get("outputs", []) if o.get("resolved")}
        main = self.main_device(aud)
        bindings = loaded.get("follower_bindings") or {}
        differences = []
        for target, routes in measured.items():
            for device, ch, jack in routes:
                follower = target == "S"
                current = bindings.get(device, device) if follower else main
                pair = pairs.get(current)
                if (follower or current == device) and audio_io.valid_output_pair(pair) and jack == pair[ch]:
                    continue
                where = f"{current} output {pair[ch] + 1}" if audio_io.valid_output_pair(pair) else "unknown"
                differences.append(f"{target} measured on {device} output {jack + 1}, now {where}")
        if differences:
            return "Physical outputs differ from the design. " + ". ".join(differences) + "."
        return None

    def _capture_source(self, cap):
        return next((d for d in (self.devices or {}).get("capture", [])
                     if d["backend"] == cap["backend"] and d["id"] == cap["device"]), None)

    def _mic_ready(self, cap):
        """Use the last scan. A busy ALSA device may have unknown capabilities."""
        count = cap["channels"]
        if (not isinstance(cap["device"], str) or not cap["device"].strip()
                or type(count) is not int or not 1 <= count <= 64
                or type(cap["mic_ch"]) is not int or not 0 <= cap["mic_ch"] < count):
            return False
        if cap["backend"] == "dry":
            return self.dry
        tool = {"alsa": "arecord", "pw": "pw_record"}.get(cap["backend"])
        if not tool or (not self.dry and (self.devices or {}).get("tools", {}).get(tool) is False):
            return False
        source = self._capture_source(cap)
        if not source or source.get("rate_ok") is False:
            return False
        counts = source.get("channel_counts")
        if counts is not None:
            return count in counts
        return source.get("channels") in (None, count)

    def setup_done(self):
        st = self._setup()
        chk = self.sess.d["checks"] if self.sess else {"mic": None, "level": {}, "heard": {}}
        t = st["playback"]["targets"]
        need = ["L", "R"] + (["S"] if st["sub"] == "separate" else [])
        aud = (self.devices or {}).get("audivane")
        if self.dry or st["playback"]["backend"] == "dry":
            play_ok = (aud or {}).get("measure_run", True) is not False
        else:
            play_ok = st["playback"]["backend"] == "audivane" and bool(aud and aud["running"] and aud.get("measure_run"))
        devices = (play_ok and not RG.mute_issue(aud or {}) and (aud or {}).get("dsp_enabled") is not False
                   and all(t.get(n) for n in need))
        mic = self._mic_ready(st["capture"])
        level = bool(t) and all((chk["level"].get(n) or {}).get("advice") == "ok" for n in t)
        return {"devices": devices, "mic": mic, "room": not st["room"]["assumed"], "level": level,
                "heard": True, "safety": True}

    def snapshot(self):
        with self.lock:
            s = self.sess
            run = None
            if self.run:
                run = {k: v for k, v in self.run.items() if not k.startswith("_")}
            ph = None
            if s and s.phase_results():
                from .. import xocheck
                verdicts, best = xocheck.rank(s.phase_results())
                ph = {"best": best, "verdicts": verdicts, "how": xocheck.score_text()}
            log = (s.d["log"] if s else self.srv_log)[-LOG_SHOW:]
            verify = copy.deepcopy(s.d["verify"]) if s else None
            if verify:
                verify["blocked"] = [i for i in verify["plan"] if s.verify_position(verify, i) is None]
            routes = self.resolved_routes()
            safety = {"min_dbfs": S.LEVEL_MIN_DBFS, "max_dbfs": S.LEVEL_MAX_DBFS,
                      "confirmed": None, "needs_confirm": False, "reason": None,
                      "level_dbfs": self.run_level(), "routes": routes}
            if self._is_verify(None):
                inputs = self._resolve_targets(self._run_targets("verify"))
                if keepalive := self._keepalive_routes(routes, inputs):
                    safety["keepalive_routes"] = keepalive
            loaded = s.d.get("loaded") if s else None
            pair_warning = self._pair_warning(loaded, (self.devices or {}).get("audivane")) if loaded else None
            return {
                "rev": self.rev, "server_time": S.now_ms(),
                "server": {"version": __version__, "urls": self.urls, "secure": self.secure, "dry": self.dry,
                           "dir": home_short(self.dir)},
                "session": {"name": s.name, "migrated_from": s.d.get("migrated_from")} if s else None,
                "sessions": self._sessions(),
                "step": s.d["step"] if s else "setup",
                "setup": copy.deepcopy(self._setup()),
                "devices": copy.deepcopy(self.devices),
                "checks": copy.deepcopy(s.d["checks"]) if s else {"mic": None, "level": {}, "heard": {}},
                "setup_done": self.setup_done(),
                "burst_error": self.burst_error,
                "safety": safety,
                "run": run,
                "next": s.next() if s else None,
                "recentre_cm": (s.d.get("recentre") or {}).get("cm") if s else None,
                "measurements": [contract_measurement(m, self._retry_offer(s, m)) for m in s.measurements] if s else [],
                "phase_rank": ph,
                "designs": [dict(copy.deepcopy(d), position_guidance=copy.deepcopy(s.position_guidance(d)))
                            for d in s.d["designs"]] if s else [],
                "loaded": ({k: loaded[k] for k in ("design", "variant", "at", "boost_db", "calibration_revision")}
                           | {"verify_atten_db": self._verify_atten_db(s), "pair_warning": pair_warning,
                              "verify_note": loaded.get("verify_note")}) if loaded else None,
                "restore": recovery.offer(s.d) if s else None,
                "verify": verify,
                "jobs": [{k: v for k, v in j.items() if not k.startswith("_")} for j in self.jobs],
                "log": copy.deepcopy(log),
            }

    def command(self, path, body, query=None):
        fn = ROUTES.get(path)
        if fn is None:
            raise ApiError(404, "not_found", path)
        if not isinstance(body, dict) and path not in ("/api/mic-cal", "/api/target-capture"):
            raise bad("the body must be a JSON object")
        out = fn(self, body, query or {})
        self.changed()
        return {"ok": True, **(out or {})}

    def measurement_command(self, mid, delete, body):
        if not isinstance(body, dict):
            raise bad("the body must be a JSON object")
        out = self.cmd_delete(mid, body) if delete else self.cmd_edit(mid, body)
        self.changed()
        return {"ok": True, **(out or {})}

    def _busy(self):
        with self.lock:
            if self.run is not None:
                raise ApiError(409, "busy", "a run is in progress")
            if any(j["status"] == "running" and j["kind"] == "load" for j in self.jobs):
                raise ApiError(409, "busy", "a calibration is loading")

    def _open(self, name):
        with self.lock:
            sj = S.path_of(self.dir, name)
            if os.path.isfile(sj):
                s = S.load(sj)
            elif os.path.isfile(os.path.join(self.dir, name + ".ui.json")):
                s = S.migrate_folder(self.dir, name)
            else:
                raise ApiError(404, "not_found", f"no session {name}")
            interrupted = [d for d in s.d["designs"] if d.get("status") == "running"
                           and (s.name, d["id"]) not in self._active_designs]
            for d in interrupted:
                d["status"] = "failed"
                d["warnings"].append("design interrupted before completion: run design again")
            if interrupted:
                S.save(sj, s)
            self.sess = s
            if self.devices:
                self._refresh_capture()
            self.burst_error = None
            self._sess_list = (0.0, [])
            self.fail_streak = 0
            self._resp_cache.clear()
        self.log(f"opened {name}" + (f" (migrated from {s.d['migrated_from']})" if s.d.get("migrated_from") else ""))

    def cmd_create(self, body, q):
        name = body.get("name")
        if not S.valid_name(name):
            raise bad("a session name is 1 to 64 letters, digits, '.', '_' or '-'")
        with self.lock:                  # no run can start between the check and the switch
            self._busy()
            if os.path.exists(os.path.join(self.dir, name)):
                raise ApiError(409, "exists", f"{name} exists: open it instead")
            s = S.Session(S.new_data(name))
            s.d["setup"] = self._default_setup()
            if self.devices and self.devices.get("audivane"):
                s.setup["playback"]["targets"] = RG.default_targets(self.devices["audivane"], s.setup["sub"])
            S.save(S.path_of(self.dir, name), s)
            self._open(name)

    def cmd_open(self, body, q):
        name = body.get("name")
        if not S.valid_name(name):
            raise bad("bad session name")
        with self.lock:
            self._busy()
            self._open(name)

    def cmd_rename_session(self, body, q):
        new_name = body.get("new_name")
        if not S.valid_name(new_name) or new_name == body.get("name"):
            raise bad("Choose a different session name using letters, digits, dots, underscores or hyphens.")
        self._edit_draft(body, new_name)

    def cmd_delete_session(self, body, q):
        if body.get("confirm") is not True:
            raise bad("Confirm deletion of this draft.")
        self._edit_draft(body, None)

    def _edit_draft(self, body, new_name):
        name = body.get("name")
        if not S.valid_name(name) or not body.get("draft") or "session" not in body:
            raise bad("Select an empty draft first.")
        with self.lock:
            self._busy()
            if self.ear_work.locked() or self._active_designs or any(
                    j["status"] == "running" and j["kind"] != "scan" for j in self.jobs):
                raise ApiError(409, "busy", "Wait for the current operation to finish.")
            current = self.sess.name if self.sess else None
            self._sess_list = (0.0, [])
            try:
                data, _, version = S.read_session(os.path.join(self.dir, name))
            except (ValueError, OSError):
                data, version = {}, None
            if (current != body["session"] or version != body["draft"]
                    or (current == name and (not S.empty_draft(self.sess.d, name)
                                             or self.sess.d["created"] != data["created"]))):
                self.changed()
                raise ApiError(409, "changed", "The session changed. Select an empty draft again.")
            try:
                S.move_draft(self.dir, name, data, new_name)
            except FileExistsError:
                raise ApiError(409, "exists", "That session name is already in use.")
            except OSError:
                raise ApiError(409, "invalid", "Could not move this draft.")
            if current == name:
                self._resp_cache.clear()
                self.fail_streak = 0
                if new_name is None:
                    self.sess = None
                else:
                    self.sess.d.update(name=new_name, safety={"confirmed": None})

    def scan(self):
        def job(on_line):
            d = self.rig.discover()
            with self.lock:
                # A busy PCM cannot be probed again. Preserve known limits for
                # ALSA devices still present, never for a different source.
                for item in d["capture"]:
                    if item["backend"] == "alsa":
                        previous = self._capture_source({"backend": "alsa", "device": item["id"]})
                        if previous:
                            for key in ("channels", "channel_counts", "rate_ok"):
                                if item.get(key) is None and previous.get(key) is not None:
                                    item[key] = previous[key]
                self.devices = d
                if self.sess and self.run is None:
                    self._refresh_capture()
            aud = d.get("audivane")
            on_line("Audivane DSP: " + ("running" if aud and aud["running"] else
                                        (aud["error"] if aud else "not installed")))
            on_line(f"{len(d['capture'])} capture device(s)")
        return self._job("scan", job)

    def cmd_scan(self, body, q):
        return {"job": self.scan()}

    def _refresh_capture(self):
        cap = self.sess.setup["capture"]
        counts = self._probe_capture(cap)
        new = dict(cap)
        self._select_capture_count(new, counts)
        if new != cap:
            self.sess.setup["capture"] = new
            self.sess.d["checks"].update(mic=None, level={})
            self._save()

    def _probe_capture(self, capture):
        """Probe the selected ALSA PCM while holding the session lock and owning capture."""
        if capture["backend"] != "alsa" or not capture["device"].strip() or not hasattr(self.rig, "probe_capture"):
            return None
        item = self._capture_source(capture)
        if not item or (not self.dry and self.devices.get("tools", {}).get("arecord") is False):
            return None
        self._close_probe()
        counts, rate_ok = self.rig.probe_capture(capture["device"])
        if counts is not None:
            item.update(channel_counts=counts, channels=max(counts) if counts else None)
        if rate_ok is not None:
            item["rate_ok"] = rate_ok
        return counts

    @staticmethod
    def _select_capture_count(capture, counts):
        if counts and capture["channels"] not in counts:
            capture["channels"] = 2 if 2 in counts else counts[0]
            capture["mic_ch"] = min(capture["mic_ch"], capture["channels"] - 1)

    def _validate_setup(self, st):
        allowed = set(S.default_setup())
        extra = set(st) - allowed
        if extra:
            raise bad(f"unknown Setup fields: {', '.join(sorted(extra))}")
        pb = st["playback"]
        ok_play = ("audivane", "dry") if self.dry else ("audivane",)
        if pb.get("backend") not in ok_play:
            raise bad("playback goes through Audivane DSP (backend 'audivane')")
        tg = pb.get("targets")
        if not isinstance(tg, dict) or set(tg) - set(TARGET_NAMES):
            raise bad("targets are L, R and S, each a list of routes")
        seen = set()
        for n, routes in tg.items():
            if not isinstance(routes, list) or not routes:
                raise bad(f"target {n} needs at least one route")
            for r in routes:
                if not isinstance(r, dict) or not isinstance(r.get("device"), str) or not r["device"]:
                    raise bad(f"target {n}: a route is {{device, channel}}")
                _int(r.get("channel"), 0, 1, f"target {n} engine channel")
                key = (r["device"], r["channel"])
                if key in seen:
                    raise bad(f"route {r['device']}:{r['channel']} is used twice")
                seen.add(key)
        cap = st["capture"]
        ok_cap = ("alsa", "pw", "dry") if self.dry else ("alsa", "pw")
        if cap.get("backend") not in ok_cap:
            raise bad("capture backend is 'alsa' or 'pw'")
        if not isinstance(cap.get("device"), str):
            raise bad("capture device must be a string")
        _int(cap.get("channels"), 1, 64, "capture channels")
        _int(cap.get("mic_ch"), 0, cap["channels"] - 1, "mic channel")
        if st["sub"] not in ("separate", "in_path", "none"):
            raise bad("sub is 'separate', 'in_path' or 'none'")
        for k in ("level_dbfs", "verify_level_dbfs", "burst_dbfs"):
            _num(st[k], S.LEVEL_MIN_DBFS, S.LEVEL_MAX_DBFS, k)
        _num(st["f1_hz"], 10.0, 40.0, "f1_hz")
        if st["f1_hz"] < 20.0 and st["sub"] == "none":
            raise bad("sweeps start under 20 Hz only with a sub")
        _num(st["sweep_s"], 1.0, 15.0, "sweep_s")
        mg = RG.min_gap_s(st["sweep_s"], st["f1_hz"])
        _num(st["gap_s"], round(mg, 2), 10.0, "gap_s")
        _num(st["preroll_s"], 0.0, 5.0, "preroll_s")
        _int(st["countdown_s"], 0, 120, "countdown_s")
        if not isinstance(st["auto_next"], bool):
            raise bad("auto_next must be true or false")
        if st["sub_phase"] is not None and not isinstance(st["sub_phase"], str):
            raise bad("sub_phase must be a string or null")
        ps = st["phase_settings"]
        if not isinstance(ps, list) or not 1 <= len(ps) <= 12 or not all(isinstance(x, str) and x.strip() for x in ps):
            raise bad("phase_settings: 1 to 12 labels")
        if st["pattern"] not in ("ring", "line", "free"):
            raise bad("pattern is 'ring', 'line' or 'free'")
        _num(st["reach_cm"], 5.0, 200.0, "reach_cm")
        _num(st["step_cm"], 2.0, 100.0, "step_cm")
        room = st["room"]
        if not isinstance(room, dict) or set(room) - {"L", "R", "S", "assumed"}:
            raise bad("room has L, R, S and assumed")
        for n in ("L", "R", "S"):
            p = room.get(n)
            if p is None and n == "S":
                continue
            if not isinstance(p, dict) or set(p) != {"x", "y", "z"}:
                raise bad(f"room.{n} is {{x, y, z}} in cm" + (" or null" if n == "S" else ""))
            for k in "xyz":
                _num(p[k], -2000.0, 2000.0, f"room.{n}.{k}")
        if not isinstance(room.get("assumed"), bool):
            raise bad("room.assumed must be true or false")

    def cmd_setup(self, body, q):
        with self.lock:
            s = self._need_session()
            if self.run is not None:
                raise ApiError(409, "busy", "Setup is locked during a run")
            if "mic_cal" in body:
                raise bad("upload or remove the mic calibration with /api/mic-cal")
            old = s.setup
            new = deep_merge(old, body)
            if "room" in body and "assumed" not in body["room"]:
                new["room"]["assumed"] = False
            self._validate_setup(new)
            prev, cap = old["capture"], new["capture"]
            source = ("backend", "device")
            if any(prev[k] != cap[k] for k in source):
                self._select_capture_count(cap, self._probe_capture(cap))
            elif cap["backend"] == "alsa" and prev["channels"] != cap["channels"]:
                counts = (self._capture_source(cap) or {}).get("channel_counts")
                if counts and cap["channels"] not in counts:
                    raise bad(f"capture channels for this device: {', '.join(map(str, counts))}")
            if any(prev[k] != cap[k] for k in (*source, "channels")):
                s.d["checks"].update(mic=None, level={})
            elif prev["mic_ch"] != cap["mic_ch"]:
                s.d["checks"]["level"] = {}
            burst_changed = old["burst_dbfs"] != new["burst_dbfs"]
            if burst_changed or old["playback"]["targets"] != new["playback"]["targets"]:
                s.d["checks"]["level"], s.d["checks"]["heard"] = {}, {}
            if burst_changed or old["capture"] != cap or old["playback"] != new["playback"]:
                self.burst_error = None
            sub_phase_changed = old["sub_phase"] != new["sub_phase"]
            s.d["setup"] = new
            if sub_phase_changed:
                s.set_sub_phase(new["sub_phase"])
            self._save()
        if old["capture"] != new["capture"] and new["capture"]["device"]:
            self._close_probe()
        return {}

    def cmd_mic_cal(self, body, q):
        s = self._need_session()
        if q.get("_method") == "DELETE":
            miccal.remove(self.session_dir())
            with self.lock:
                s.setup["mic_cal"] = None
                self._resp_cache.clear()
                self._save()
            self.log("mic calibration removed")
            return {}
        if not isinstance(body, str):
            raise bad("send the calibration file as the request body")
        try:
            mc = miccal.store(self.session_dir(), body, q.get("name") or miccal.FILE)
        except miccal.CalError as e:
            raise bad(str(e))
        with self.lock:
            s.setup["mic_cal"] = mc
            self._resp_cache.clear()
            self._save()
        self.log(f"mic calibration {mc['name']}: {mc['points']} points, {mc['lo_hz']:g} Hz to {mc['hi_hz']:g} Hz")
        return {"mic_cal": mc}

    def _playback_snapshot(self, role, aud=None):
        """Pin physical destinations and the inputs used to drive them for one sound."""
        main = self.main_device(aud)
        routes = self.resolved_routes(aud, role)
        inputs = self._resolve_targets(self._run_targets(role), aud) if self._is_verify(role) else routes
        if (not main or not routes or not inputs or inputs.keys() != routes.keys()
                or not all(routes.values()) or not all(inputs.values())):
            raise bad("Check the output routes and rescan.")
        keepalive = self._keepalive_routes(routes, inputs)
        return {"_main_device": main, "_routes": routes, "_keepalive_routes": keepalive,
                "_output_pairs": self._output_pairs(routes, aud, keepalive=keepalive),
                "_inputs": {n: [{"device": d, "channel": c} for d, c, _ in rs] for n, rs in inputs.items()}}

    def _check_play(self, run):
        """Recheck the session, live outputs, Verify calibration and Stop page before reservation."""
        try:
            live = self.rig.live()
        except RG.RigError as e:
            raise RG.RigError(f"not played: {e}")
        with self.lock:
            if self.devices is not None and live.get("audivane") is not None:
                self.devices = dict(self.devices, audivane=live["audivane"])
            if self.run is not run or run["_cancel"].is_set() or self.sess is not run["_sess"]:
                raise RG.Cancelled()
            aud = live.get("audivane") or {}
            if issue := RG.mute_issue(aud):
                raise RG.PlaybackBlocked(issue)
            if aud.get("running") is False:
                raise RG.PlaybackBlocked("Audivane DSP is unavailable. Open Audivane and rescan.")
            if aud.get("dsp_enabled") is False:
                raise RG.PlaybackBlocked("Turn on DSP in Audivane and rescan.")
            if not aud.get("measure_run"):
                raise RG.PlaybackBlocked(RG.UPDATE_AVDSP)
            role = run.get("_plan", {}).get("role", "seat")
            try:
                current = self._playback_snapshot(role, aud)
            except ApiError as e:
                raise RG.PlaybackBlocked("not played: " + e.detail) from e
            if any(run.get(k) != v for k, v in current.items()):
                raise RG.PlaybackBlocked("not played: the outputs changed. Rescan and try again.")
            if run.get("_capture") is not None and not self._mic_ready(run["_capture"]):
                raise RG.PlaybackBlocked("Check the mic and rescan.")
            v = run.get("_verify")
            if v:
                why = self._need_loaded(self.sess, v)
                if why:
                    raise RG.RigError("not played: " + why)
                cal = live.get("calibration") or {}
                loaded = self.sess.d["loaded"]
                bindings = loaded.get("follower_bindings") or {}
                if (not cal.get("enabled") or cal.get("calibration_revision") != run["_revision"]
                        or loaded["calibration_revision"] != run["_revision"]
                        or audio_io.calibration_follower_bindings(bindings, cal) != bindings):
                    raise RG.RigError(f"not played: Audivane's setup changed since {v['design']}-{v['variant']} "
                                      "was loaded: load it again")
        self._check_watched(run)
        self.changed()

    def _check_watched(self, run):
        """A page still watches `run` (one with a Stop button): the stream that acknowledged
        its countdown is open, or, for a run started by its request (`now`, a burst), some
        page is connected. Checked before the reservation and again right after it, before
        the id goes to a play (the rig revokes it when this raises). Raises Cancelled or
        RigError."""
        with self.lock:
            if self.run is not run or run["_cancel"].is_set():
                raise RG.Cancelled()
            ack = run.get("_ack")
            subs = [q for q, _ in self.subs]
        if ack and ack[0] != "request":
            if not self.conn_live(ack[0]):
                raise RG.RigError("not played: the page that acknowledged the countdown closed")
        elif not any(self.conn_live(getattr(q, "conn", None)) for q in subs):
            raise RG.RigError("not played: no page is open to stop it")

    @staticmethod
    def _verify_carry_db(s):
        """Extra lowering for Verify runs with the loaded bundle: what an earlier Verify
        spot needed to stay under the ceiling (an over_ceiling retry that then ran good).
        Tied to the load's calibration revision, so a new load starts from 0."""
        lo, c = s.d.get("loaded") or {}, s.d.get("verify_carry") or {}
        if lo.get("calibration_revision") and c.get("revision") == lo.get("calibration_revision"):
            return max(0.0, float(c.get("db") or 0.0))
        return 0.0

    @staticmethod
    def _retry_offer(s, m):
        """The lowering measurement m's over_ceiling offers a retry of its spot (Measure on
        that spot takes it; the page shows it as m.retry_lower_db), else None. A Verify
        run's offer holds only under the calibration revision it was made under: after a
        new load the spot starts from that load's own level."""
        over = (m or {}).get("over_ceiling")
        if not isinstance(over, dict) or m.get("stale") or not isinstance(over.get("lower_db"), (int, float)):
            return None
        if m.get("role") == "verify":
            rev = (s.d.get("loaded") or {}).get("calibration_revision")
            if not rev or over.get("calibration_revision") != rev:
                return None
        return round(min(40.0, max(0.0, float(over["lower_db"]))), 2)

    def _verify_atten_db(self, s):
        """How far under the selected level a Verify sweep file plays (before a retry's own
        lowering): the loaded filters' largest gain, cuts counting as 0, plus the carry from
        an earlier spot of the same load."""
        boost = float((s.d.get("loaded") or {}).get("boost_db") or 0.0)
        return round(max(0.0, boost) + self._verify_carry_db(s), 2)

    def _need_loaded(self, s, v):
        """Why a verify run of `v` cannot play (its bundle is not the loaded one), or None."""
        lo = s.d.get("loaded")
        if lo and (lo["design"], lo["variant"]) == (v["design"], v["variant"]):
            if not isinstance(lo.get("boost_db"), (int, float)) or not isinstance(lo.get("calibration_revision"), str):
                return (f"load {v['design']}-{v['variant']} again: roomcal records its filters' gain and Audivane's "
                        "calibration revision when it loads")
            if lo.get("verify_note"):
                return lo["verify_note"]
            if not lo.get("routes") or not all((lo.get("destinations") or {}).get(n) for n in "LR"):
                return f"load {v['design']}-{v['variant']} again to resolve its Verify routes"
            return None
        return (f"{v['design']}-{v['variant']} is not the loaded calibration"
                + (f" ({lo['design']}-{lo['variant']} is)" if lo else "") + ": load it first")

    def cmd_burst(self, body, q):
        target, purpose = body.get("target"), body.get("purpose")
        if purpose not in ("mic", "level", "heard"):
            raise bad("Choose a mic, level or output check.")
        with self.lock:
            s = self._need_session()
            st = s.setup
            if not isinstance(target, str) or target not in self._run_targets("seat"):
                raise bad(f"no target {target!r} in Setup")
            done = self.setup_done()
            if not done["devices"]:
                raise bad("Check Audivane DSP and the output routes.")
            if purpose != "heard" and not done["mic"]:
                raise bad("Select a mic and channel.")
            self._busy()
            _num(st["burst_dbfs"], S.LEVEL_MIN_DBFS, S.LEVEL_MAX_DBFS, "burst_dbfs")
            snapshot = self._playback_snapshot("seat")
            rid = f"burst-{S.now_ms()}"
            tok = secrets.token_hex(8)
            spec = {"target": target, "routes": snapshot["_inputs"][target], "owner": tok,
                    "capture": None if purpose == "heard" else dict(st["capture"]),
                    "level_dbfs": st["burst_dbfs"], "ceiling_dbfs": st["burst_dbfs"],
                    "expect_main_device": snapshot["_main_device"],
                    "confirmed_output_pairs": snapshot["_output_pairs"],
                    "work": os.path.join(self.session_dir(), ".work", "burst", tok)}
            now = S.now_ms()
            run = {"id": rid, "token": tok, "stop_status": None, "kind": "burst", "phase": "running",
                   "starts_at": now,
                   "cue_until": now - 2000, "started_at": now,
                   "expected_s": round(RG.BURST_S + RG.BURST_LEAD_IN_MS / 1e3 + 3.0, 1),
                   "target": target, "purpose": purpose, "_cancel": threading.Event(), "_purpose": purpose,
                   "_sess": s, "_level": st["burst_dbfs"], "_capture": spec["capture"], **snapshot}
            self.burst_error = None
            if purpose == "mic":
                s.d["checks"]["mic"] = None
            elif purpose == "level":
                s.d["checks"]["level"].pop(target, None)
            self.run = run
            t = threading.Thread(target=self._do_burst, args=(run, spec), daemon=True)
            run["_thread"] = t
            t.start()
        return {"id": rid}

    def _do_burst(self, run, spec):
        try:
            self._close_probe()
            r = err = None
            message = "Playback failed. Check Audivane DSP and rescan."
            try:
                r = self.rig.burst(spec, run["_cancel"], before_play=lambda: self._check_play(run),
                                   after_reserve=lambda: self._check_watched(run))
            except RG.Cancelled:
                err, message = "stopped", "Check stopped."
            except (RG.RigError, OSError, ValueError) as e:
                err = f"failed: {e}"
                if isinstance(e, RG.PlaybackBlocked):
                    message = str(e)
                elif isinstance(e, RG.CaptureError):
                    message = "Could not record the mic. Check the input and try its PipeWire source."
                elif isinstance(e, RG.PlayRefused):
                    message = {
                        "over_ceiling": "Audivane stopped playback at the output ceiling. Pause other audio and retry at the same level.",
                        "busy": "Another measurement is using Audivane. Try again when it finishes.",
                        "unsupported": RG.UPDATE_AVDSP,
                        "precondition_failed": "The outputs changed. Rescan and try again.",
                        "stop_unconfirmed": "Audivane could not confirm playback stopped. Turn the amplifier down.",
                    }.get(e.code, message)
            finally:
                self._settle(run)
            with self.lock:
                if self.sess is run["_sess"]:
                    chk = self.sess.d["checks"]
                    p = run["_purpose"]
                    if err:
                        self.burst_error = {"purpose": p, "target": spec["target"], "message": message}
                    elif p == "mic":
                        chk["mic"] = r
                    elif p == "level":
                        chk["level"][spec["target"]] = r
                    self._save()
            if err:
                self.log(f"burst on {spec['target']} {err}")
            elif spec["capture"] is None:
                self.log(f"burst on {spec['target']}: playback complete")
            else:
                self.log(f"burst on {spec['target']} ({run['_purpose']}): mic SNR {r['mic_snr_db']:.0f} dB, "
                         f"peak {r['peak_dbfs'][spec['capture']['mic_ch']]:.0f} dBFS, "
                         f"{r['advice'].replace('_', ' ')}")
        except Exception as e:
            with self.lock:
                self.burst_error = {"purpose": run["_purpose"], "target": spec["target"],
                                    "message": "The check could not finish. Check the devices and try again."}
            self.log(f"burst on {spec['target']} failed: {type(e).__name__}: {e}")
        finally:
            shutil.rmtree(spec["work"], ignore_errors=True)
            self._end_run(run)

    def cmd_step(self, body, q):
        s = self._need_session()
        if body.get("step") not in S.STEPS:
            raise bad(f"step is one of {', '.join(S.STEPS)}")
        with self.lock:
            s.d["step"] = body["step"]
            self._save()
        return {}

    def cmd_measure(self, body, q):
        """A run (countdown first, or at once with `now`). `redo`: measure that spot again;
        with `lower_db` the retry's stimulus plays that much under its usual file level (a
        retry after Audivane stopped a run at the ceiling: m.over_ceiling.lower_db), under
        the same ceiling. Measure (no redo) on a Verify spot
        whose run has such an offer takes its lower_db."""
        redo = body.get("redo")
        now = bool(body.get("now"))
        lower = body.get("lower_db")
        if lower is not None:
            if redo is None:
                raise bad("lower_db is for a retry: name the measurement in redo")
            lower = _num(lower, 0.0, 40.0, "lower_db")
        with self.lock:
            s = self._need_session()
            self._busy()
            plan = self._plan(s, redo, lower)
            mid = plan["redo"] or s.new_id(plan["role"], verify=plan["verify"], commit=False,
                                           taken=self._taken_files())
            self._schedule(s, mid, plan, now)
            return {"id": mid}

    def _plan(self, s, redo=None, lower=None):
        """The run plan for a redo of `redo`, else for s.next(), after the Verify and retry
        checks (ApiError). Retrying a verify spot that has a run replaces that run. The
        retry's lowering (plan lower_db) is `lower`, else, for the next spot, the offer of
        its run (_retry_offer)."""
        if redo is not None:
            m = s.get(redo)
            if m is None:
                raise ApiError(404, "not_found", f"no measurement {redo}")
            plan = {"role": m["role"], "planned": m["planned"], "setting": m["setting"],
                    "verify": copy.deepcopy(m.get("verify")), "redo": redo}
        else:
            n = s.next()
            if n is None:
                raise bad("nothing to measure in this step")
            v = None
            if n["role"] == "verify":
                v = {"design": s.d["verify"]["design"], "variant": s.d["verify"]["variant"], "of": n["verify_of"]}
            plan = {"role": n["role"], "planned": n["planned"], "setting": n["setting"], "verify": v,
                    "redo": None}
            if v and s.get(s.new_id("verify", verify=v)) is not None:
                plan["redo"] = s.new_id("verify", verify=v)
        if plan["role"] == "verify":
            v = plan["verify"]
            p = s.verify_position(v, v["of"])
            if p is None:
                raise bad(f"no original position guidance for {v['of']}: choose a different Verify spot or make a new design")
            plan["planned"] = p
            why = self._need_loaded(s, v)
            if why:
                raise bad(why)
        if lower is None and redo is None and plan["redo"]:
            lower = self._retry_offer(s, s.get(plan["redo"]))       # Measure takes the spot's offer
        plan["lower_db"] = lower or 0.0
        return plan

    def _taken_files(self):
        d = self.session_dir()
        try:
            return {f[:-5] for f in os.listdir(d) if f.endswith(".json")}
        except OSError:
            return set()

    def _schedule(self, s, mid, plan, now, *, previous=None):
        """Reserves a countdown run (under the lock). `now`: it starts at once, the request
        itself being the page's ready ack."""
        st = s.setup
        done = self.setup_done()
        missing = [k for k in ("devices", "mic") if not done[k]]
        if missing:
            raise bad("finish Setup first: " + ", ".join(missing))
        t = S.now_ms()
        starts = t if now else t + int(st["countdown_s"] * 1000)
        level = _num(self.run_level(plan["role"]), S.LEVEL_MIN_DBFS, S.LEVEL_MAX_DBFS, "level_dbfs")
        snapshot = self._playback_snapshot(plan["role"])
        # Compare both the ceiling and the actual sweep level. Verify can carry
        # a retry's attenuation to the next spot without changing either.
        verify = plan["verify"]
        boost = self._verify_atten_db(s) if verify else 0.0
        file_dbfs = RG.file_dbfs(dict(level_dbfs=level, boost_db=boost, lower_db=plan.get("lower_db")))
        snapshot.update(_level=level, _file_dbfs=file_dbfs, _capture=dict(st["capture"]), _role=plan["role"],
                        _bundle=verify and (verify["design"], verify["variant"]),
                        _revision=verify and s.d["loaded"]["calibration_revision"])
        if previous is not None and any(previous[k] != v for k, v in snapshot.items()):
            raise bad("The measurement setup changed.")
        n_t = len(self._run_targets(plan["role"]))
        spec_s = {"targets": [0] * n_t, "sweep_s": st["sweep_s"], "gap_s": st["gap_s"], "preroll_s": st["preroll_s"],
                  "f1_hz": st["f1_hz"]}
        self.run = {"id": mid, "token": secrets.token_hex(8), "stop_status": None, "kind": "measure",
                    "phase": "countdown",
                    "starts_at": starts, "cue_until": starts - 2000, "started_at": None,
                    "expected_s": RG.expected_seconds(spec_s), "target": None, "purpose": None,
                    "_cancel": threading.Event(), "_plan": plan, "_sess": s,
                    "_verify": verify, "_boost_db": boost, "_ack": ("request", t) if now else None, **snapshot}

    def cmd_ready(self, body, q):
        """A page saw the end of the countdown with this token (`id`, `token`) on its open
        event stream (`conn`, from the stream's hello). Only such an ack counts, and only
        until READY_GRACE_MS past starts_at."""
        with self.lock:
            r = self.run
            t = S.now_ms()
            if (r is None or r["kind"] != "measure" or r["phase"] != "countdown" or r["id"] != body.get("id")
                    or r["token"] != body.get("token") or t > r["starts_at"] + READY_GRACE_MS):
                return {"ready": False}
            conn = body.get("conn")
            if not isinstance(conn, str) or not self.conn_live(conn):
                return {"ready": False}
            r["_ack"] = (conn, t)
        return {"ready": True}

    def _is_verify(self, role):
        return bool(self.sess and (role == "verify" or (role is None and self.sess.d["step"] == "verify")))

    def _run_targets(self, role):
        if self._is_verify(role):
            return (self.sess.d.get("loaded") or {}).get("routes") or {}
        st = self._setup()
        t = st["playback"]["targets"]
        names = [n for n in TARGET_NAMES if n in t]
        if st["sub"] != "separate":
            names = [n for n in names if n != "S"]
        return {n: t[n] for n in names}

    def _ticker(self):
        """Starts a countdown at starts_at once a page acknowledged it (`/api/run/ready`) in
        its last READY_FINAL_MS on an event stream that is still open (`now`: the request
        was the ack); drops it when no page is connected or none did by READY_GRACE_MS
        after."""
        while not self._quit.wait(0.05):
            start = None
            with self.lock:
                r = self.run
                t = S.now_ms()
                if r and r["kind"] == "measure" and r["phase"] == "countdown" and t >= r["starts_at"]:
                    if r["_cancel"].is_set():
                        self.run = None
                    elif not self.subs:
                        self.run = None
                        self._log_locked("no page was connected when the countdown ended: the run did not start")
                    elif self._acked(r):
                        r["phase"], r["started_at"] = "running", t
                        start = r
                    elif t >= r["starts_at"] + READY_GRACE_MS:
                        self.run = None
                        self._log_locked("no page acknowledged the end of the countdown: the run did not start")
                if start:
                    th = threading.Thread(target=self._do_measure, args=(start,), daemon=True)
                    start["_thread"] = th
                    th.start()
            if start:
                self.changed()

    def _acked(self, r):
        ack = r["_ack"]
        if ack is None:
            return False
        conn, at = ack
        return conn == "request" or (at >= r["starts_at"] - READY_FINAL_MS and self.conn_live(conn))

    def _settle(self, run):
        """After a run's rig call: holds the run (phase stopping) until Audivane confirms
        each of its run ids ended (a targeted stop). While it does not, `stop_status` says
        whether Audivane still plays ("playing") or could not say ("unknown": no reply, or
        stop_unconfirmed). Logs that once and keeps trying (the run stays busy, so nothing
        new plays) until Audivane confirms or the server stops."""
        tok = run.get("token")
        warned = None
        while True:
            r = self.rig.settle(tok)
            if r is None:
                break
            state, why = r
            with self.lock:
                if self.run is run:
                    run["phase"], run["stop_status"] = "stopping", state
            if warned != state:
                warned = state
                self.log(f"STOP FAILED: {why} ({run['kind']} {run['id']}). Turn the amplifier down; roomcal "
                         "keeps checking and blocks new sounds until Audivane DSP confirms the run ended")
            else:
                self.changed()
            if self._quit.is_set():
                return
        with self.lock:
            run["stop_status"] = None
        if warned:
            self.log(f"Audivane DSP plays nothing of {run['id']} now")
        self.rig.release(tok)

    def _clear_run(self, run):
        """Clears `run` once every Stop call made for it returned (under the lock)."""
        self._stops_done.wait_for(lambda: not run.get("_stops"))
        if self.run is run:
            self.run = None

    def _log_locked(self, text):
        if self.sess:
            self.sess.log(text)
        else:
            self.srv_log = (self.srv_log + [{"t": S.now_ms(), "text": text}])[-LOG_SHOW:]
        self.rev += 1
        self._dirty.set()

    def _end_run(self, run):
        with self.lock:
            self._sess_list = (0.0, [])  # Work directory cleanup can restore draft status.
            self._clear_run(run)
        self.changed()

    def _trash(self, s, mid):
        """Moves a measurement's files within its owning session."""
        d = os.path.join(self.dir, s.name)
        base = os.path.join(d, mid)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        flat = mid.replace("/", "_")
        moved = []
        for ext in (".json", ".npz", ".work"):
            src = base + ext
            if os.path.exists(src):
                os.makedirs(os.path.join(d, "trash"), exist_ok=True)
                dst = os.path.join(d, "trash", f"{stamp}-{flat}{ext}")
                k = 1
                while os.path.exists(dst):
                    dst = os.path.join(d, "trash", f"{stamp}-{flat}-{k}{ext}")
                    k += 1
                shutil.move(src, dst)
                moved.append(os.path.basename(dst))
        return moved

    def _place_redo(self, s, old, m, staged, keep_new):
        """A finished redo replaces `old`: its files go to trash/ and the staged ones take
        their place (paths inside the run's .json rewritten to the new place), then the
        row, all or nothing: a failed move puts every file back. A stopped, failed or
        refused redo, a bad one over a good run, or one that could not be published
        leaves `old` as it was (the staged files, if any, go to trash/). The session save is
        part of the publication: a failed save puts the row and files back. Returns True when
        the redo replaced `old`, False when it should have but could not, None when it was
        not meant to. Under the lock."""
        d = os.path.join(self.dir, s.name)
        top = os.path.dirname(staged)
        final = os.path.join(d, old["file"])
        stamp = time.strftime("%Y%m%d-%H%M%S")
        flat = old["id"].replace("/", "_")
        try:
            if keep_new and os.path.exists(staged + ".json") and os.path.exists(staged + ".npz"):
                done = []
                try:
                    _rewrite_paths(staged + ".json", staged, final)
                    for ext in (".json", ".npz", ".work"):
                        if os.path.exists(final + ext):
                            os.makedirs(os.path.join(d, "trash"), exist_ok=True)
                            dst = _free(os.path.join(d, "trash", f"{stamp}-{flat}{ext}"))
                            shutil.move(final + ext, dst)
                            done.append((final + ext, dst))
                    for ext in (".json", ".npz", ".work"):
                        if os.path.exists(staged + ext):
                            shutil.move(staged + ext, final + ext)
                            done.append((staged + ext, final + ext))
                    i = s.measurements.index(old)
                    s.measurements[i] = m
                    if self.sess is s:
                        try:
                            self._save()        # the row and its files land together, or neither
                        except (OSError, ValueError):
                            s.measurements[i] = old
                            raise
                except (OSError, ValueError) as e:
                    for src, dst in reversed(done):
                        try:
                            shutil.move(dst, src)
                        except OSError as e2:
                            self._log_locked(f"{old['id']}: could not put {os.path.basename(dst)} back ({e2})")
                    try:
                        _rewrite_paths(staged + ".json", final, staged)
                    except (OSError, ValueError):
                        pass
                    self._log_locked(f"{old['id']}: could not publish the redo ({e}), the previous run stays")
                else:
                    self._resp_cache.clear()
                    moved = [os.path.basename(x[1]) for x in done if x[1].startswith(os.path.join(d, "trash"))]
                    self._log_locked(f"{m['id']} replaces the previous run"
                                     + (f" (now in trash/: {', '.join(moved)})" if moved else ""))
                    return True
            kept = []
            if os.path.exists(staged + ".json"):
                os.makedirs(os.path.join(d, "trash"), exist_ok=True)
                for ext in (".json", ".npz", ".work"):
                    if os.path.exists(staged + ext):
                        dst = _free(os.path.join(d, "trash", f"{stamp}-{flat}-redo{ext}"))
                        try:
                            shutil.move(staged + ext, dst)
                            kept.append(os.path.basename(dst))
                        except OSError as e:
                            self._log_locked(f"{old['id']}: could not keep the redo's {ext} ({e})")
            self._log_locked(f"{m['id']}: the redo was {m['status']}, the previous run stays"
                             + (f" (the redo is in trash/: {', '.join(kept)})" if kept else ""))
            return False if keep_new else None
        finally:
            shutil.rmtree(top, ignore_errors=True)
            try:
                os.rmdir(os.path.dirname(top))     # .work/redo, once empty
            except OSError:
                pass

    def _do_measure(self, run):
        try:
            self._measure_run(run)
        except Exception as e:           # a bug or a failed save: logged, and the run still ends
            self.log(f"run {run['id']} failed: {type(e).__name__}: {e}")
        finally:
            self._end_run(run)

    def _measure_run(self, run):
        plan = run["_plan"]
        self._close_probe()
        vol = self.rig.volume_db()
        with self.lock:
            s = run["_sess"]
            if self.sess is not s or self.run is not run or run["_cancel"].is_set():
                return
            if not self._mic_ready(run["_capture"]):
                self._log_locked("Measurement held. Check the mic and rescan.")
                return
            st = s.setup
            mid = plan["redo"] or s.new_id(plan["role"], verify=plan["verify"], taken=self._taken_files())
            old = s.get(mid)             # a redo, or a verify spot's retry: replaced only by a finished run
            run["id"] = mid
            loaded = s.d.get("loaded")
            active = plan["role"] == "verify"
            routes = run["_inputs"]
            m = S.new_measurement(mid, plan["role"], plan["planned"], setting=plan["setting"], verify=plan["verify"],
                                  conditions={"sub_phase": st["sub_phase"], "active": active,
                                              "bundle": f"{loaded['design']}-{loaded['variant']}" if loaded else None,
                                              "volume_db": vol})
            if active:
                m["conditions"]["verify_routes"] = routes
            if old is None:
                s.measurements.append(m)
                base = os.path.join(self.session_dir(), mid)
            else:                        # staged apart until it finished
                base = os.path.join(self.session_dir(), ".work", "redo", run["token"], mid)
            spec = {"id": mid, "base": base, "owner": run["token"], "targets": routes,
                    "capture": run["_capture"], "level_dbfs": run["_level"], "ceiling_dbfs": run["_level"],
                    "physical_destinations": run["_routes"],
                    "boost_db": run["_boost_db"], "lower_db": plan.get("lower_db") or 0.0,
                    "expect_main_device": run["_main_device"],
                    "confirmed_output_pairs": run["_output_pairs"],
                    "calibration_revision": run["_revision"],
                    "f1_hz": st["f1_hz"], "sweep_s": st["sweep_s"], "gap_s": st["gap_s"],
                    "preroll_s": st["preroll_s"], "planned": plan["planned"], "room": copy.deepcopy(st["room"]),
                    "sub": st["sub"], "setting": plan["setting"], "active": active,
                    "note": f"roomcal ui {plan['role']}"}
            self._save()
            self._log_locked(f"measuring {mid} ({plan['role']}"
                             + (f", sub phase {plan['setting']}" if plan["setting"] else "") + ")")
        t0 = time.time()
        q = err = refused = None
        cancelled = False
        try:
            q = self.rig.measure(spec, run["_cancel"], before_play=lambda: self._check_play(run),
                                 after_reserve=lambda: self._check_watched(run))
        except RG.Cancelled:
            cancelled = True
        except RG.PlayRefused as e:
            err, refused = str(e), e
            cancelled = e.code == "stopped" and run["_cancel"].is_set()
        except (RG.RigError, OSError, ValueError, KeyError) as e:
            err = str(e)
        finally:
            self._settle(run)
        with self.lock:
            if self.run is run:
                run["phase"] = "analysing"
        self.changed()
        try:
            extra = self._analyse(m, spec, q) if q and not cancelled else {}
        except (OSError, ValueError, KeyError) as e:
            extra, err = {}, f"analysis failed: {e}"
        auto = False
        with self.lock:
            m["took_s"] = round(time.time() - t0, 1)
            if cancelled:
                m.update(status="cancelled", include=False)
                self._log_locked(f"{mid} stopped")
            elif err or q is None:
                m.update(status="bad", include=False, problems=[err or "the run failed"])
                over = RG.overrun(refused.status) if refused is not None and refused.code == "over_ceiling" else None
                if refused is not None:
                    m["output_peak_dbfs"] = RG.output_peak_dbfs(refused.status)
                if over:
                    m["over_ceiling"] = dict(over, lower_db=RG.retry_lower_db(over, spec["lower_db"]),
                                             calibration_revision=spec["calibration_revision"])
                    m["problems"][0] += f": retry {m['over_ceiling']['lower_db']:g} dB lower"
                    if old is not None:  # the spot's row stays; it offers the retry
                        old["over_ceiling"] = m["over_ceiling"]
                        self._log_locked(f"{mid}: {m['problems'][0]}")
            else:
                m.update(status=q["status"], include=q["status"] == "good", problems=q["problems"],
                         warnings=q["warnings"] + extra.get("warnings", []), arrivals_ms=q["arrivals_ms"],
                         mic_peak_dbfs=q["mic_peak_dbfs"], repeats_db=q["repeats_db"], pos=extra.get("pos"),
                         phase_score=extra.get("phase_score"), output_peak_dbfs=q.get("output_peak_dbfs"))
                if q.get("repeat_timing"):
                    m["repeat_timing"] = q["repeat_timing"]
                if extra.get("problem"):
                    m["problems"].append(extra["problem"])
                pk = q.get("mic_peak_dbfs")
                if spec["active"] and pk is not None and pk > VERIFY_NEAR_CLIP_DBFS and not q.get("clip"):
                    m["warnings"].append(f"the mic peaked at {pk:.1f} dBFS, near clipping: lower the verify level")
            placed = None
            if old is not None:
                placed = self._place_redo(s, old, m, spec["base"], keep_new=not cancelled and not err and q is not None
                                          and (m["status"] == "good" or old["status"] != "good"))
            stopped = run["_cancel"].is_set()        # Stop during the analysis: keep the run, go no further
            if not cancelled and placed is not False:    # an unpublished redo: no recentre, no auto-next
                lo = s.d.get("loaded") or {}
                if (spec["active"] and m["status"] == "good" and spec["lower_db"] > 0
                        and spec.get("calibration_revision") and spec["calibration_revision"] == lo.get("calibration_revision")):
                    carry = round(self._verify_carry_db(s) + spec["lower_db"], 1)
                    s.d["verify_carry"] = {"revision": spec["calibration_revision"], "db": carry}
                    self._log_locked(f"{mid}: later Verify spots with this load start {carry:g} dB lower")
                st = self.sess.setup if self.sess is s else None
                if m["status"] == "good":
                    self.fail_streak = 0
                else:
                    self.fail_streak += 1
                if st is not None:
                    if q and q.get("clip") and st["auto_next"]:
                        st["auto_next"] = False
                        self._log_locked(f"{mid}: the capture clipped, auto-next is off: lower the level")
                    elif self.fail_streak >= 2 and st["auto_next"]:
                        st["auto_next"] = False
                        self._log_locked("two failed runs in a row: auto-next is off")
                    if m["role"] == "seat" and m["status"] == "good":
                        off = s.seat_offset(m)
                        s.d["recentre"] = {"cm": off, "seat": mid if off is not None else None}
                    self._log_locked(f"{mid}: " + (m["status"] if not m["problems"] else
                                                   "BAD: " + "; ".join(m["problems"]))
                                     + ("" if not m["warnings"] else " (" + "; ".join(m["warnings"]) + ")"))
                    n = s.next() if self.sess is s else None
                    auto = (st["auto_next"] and m["status"] == "good" and n is not None
                            and n["role"] in ("spread", "verify") and not (n["role"] == "spread" and n["planned"] is None
                                                                           and st["pattern"] != "free"))
                    if auto and stopped:
                        auto = False
                        self._log_locked("stopped: auto-next held")
            self._clear_run(run)
            try:
                if self.sess is s:
                    self._save()
            finally:
                if auto and not self._quit.is_set() and self.run is None and self.sess is s:
                    try:
                        plan2 = self._plan(s)
                        self._schedule(s, plan2["redo"] or s.new_id(plan2["role"], verify=plan2["verify"],
                                                                    commit=False, taken=self._taken_files()),
                                       plan2, False, previous=run)
                    except ApiError as e:
                        self._log_locked(f"auto-next held: {e.detail}")
        self.changed()

    def _analyse(self, m, spec, q):
        """Position, off-plan warning and phase score of a finished run."""
        out = {"warnings": []}
        st = self.sess.setup
        if m["role"] != "phase":
            free = m["role"] == "spread" and m["planned"] is None and st["pattern"] == "free"
            pos, warning = geometry.estimate(q["arrivals_ms"], q["shifts"], q["fs"], m["planned"], st["room"],
                                             timing_incomplete=q.get("timing_incomplete", False),
                                             free_span=self.sess.free_span() if free else None)
            out["pos"] = pos
            if warning:
                out["warnings"].append(warning)
            off = geometry.off_plan_cm(pos, m["planned"])
            if off is not None:
                out["warnings"].append(f"the mic looks {abs(off):.0f} cm {'right' if off > 0 else 'left'} of the "
                                       "planned spot")
        elif not q.get("responses_invalid"):
            from .. import xocheck
            irs, fs, note, t_s = xocheck.load_run(spec["base"] + ".npz", spec["base"] + ".json")
            sc = xocheck.phase_score(irs, fs, t_s)
            out["phase_score"] = {"score_db": sc["score_db"], "stats": sc["stats"], "note": note}
        return out

    def cmd_stop(self, body, q):
        """Cancels the countdown, or stops the run: the cancel event is set under the lock
        first (no player starts after it), then the rig stops what that run plays (and
        only that run's). A stop that did not take is a 500 stop_failed; Stop works again
        while the run is still stopping."""
        with self.lock:
            r = self.run
            if r is None:
                return {"stopped": None}
            r["_cancel"].set()
            if r["phase"] == "countdown":
                self.run = None
                self._log_locked("countdown stopped")
                return {"stopped": "countdown"}
            r["_stops"] = r.get("_stops", 0) + 1      # the run stays reserved until this call returns
        try:
            err = self.rig.stop(r["token"])
        finally:
            with self.lock:
                r["_stops"] -= 1
                self._stops_done.notify_all()
        if err:
            self.log(f"STOP FAILED: {err}. Turn the amplifier down")
            raise ApiError(500, "stop_failed", f"{err}. Turn the amplifier down now.")
        return {"stopped": r["kind"]}

    def cmd_recentre(self, body, q):
        s = self._need_session()
        keep = body.get("keep")
        if not isinstance(keep, bool):
            raise bad("keep must be true or false")
        with self.lock:
            rc = s.d.get("recentre") or {}
            if rc.get("cm") is None:
                raise bad("no recentre offered")
            if keep:
                s.d["recentre"] = {"cm": None, "seat": None}
                self._log_locked("the seat stays where it was measured")
            else:
                seat = s.get(rc.get("seat"))
                if seat is not None:
                    seat["include"] = False
                    seat["note"] = (seat["note"] + " " if seat["note"] else "") + "replaced by a recentred seat run"
                s.d["step"] = "seat"
                self._log_locked(f"move the mic {abs(rc['cm']):.0f} cm {'left' if rc['cm'] > 0 else 'right'} and "
                                 "measure the seat again")
            self._save()
        return {}

    def _measurement(self, mid):
        s = self._need_session()
        m = s.get(mid)
        if m is None:
            raise ApiError(404, "not_found", f"no measurement {mid}")
        return s, m

    def cmd_edit(self, mid, body):
        s, m = self._measurement(mid)
        extra = set(body) - {"include", "role", "note"}
        if extra:
            raise bad(f"editable: include, role, note (not {', '.join(sorted(extra))})")
        with self.lock:
            if "include" in body:
                if not isinstance(body["include"], bool):
                    raise bad("include must be true or false")
                if body["include"] and m["status"] != "good":
                    raise bad("only a good run can be included")
                m["include"] = body["include"]
            if "role" in body:
                if m["role"] not in ("seat", "spread") or body["role"] not in ("seat", "spread"):
                    raise bad("only seat and spread runs change role, to seat or spread")
                m["role"] = body["role"]
            if "note" in body:
                if not isinstance(body["note"], str) or len(body["note"]) > 500:
                    raise bad("note: text up to 500 characters")
                m["note"] = body["note"]
            self._save()
        return {}

    def cmd_delete(self, mid, body):
        with self.lock:
            s = self._need_session()
            if body.get("session") != s.name:
                raise ApiError(409, "changed", f"session {s.name} is open now: review the delete again")
            _, m = self._measurement(mid)
            if self.run and self.run["id"] == mid:
                raise ApiError(409, "busy", f"{mid} is running")
            moved = self._trash(s, m["file"])
            s.measurements.remove(m)
            if (s.d.get("recentre") or {}).get("seat") == mid:
                s.d["recentre"] = {"cm": None, "seat": None}
            self._save()
            self._log_locked(f"{mid} moved to trash/" + (f" ({', '.join(moved)})" if moved else ""))
        return {}

    def cmd_motion(self, body, q):
        s, m = self._measurement(body.get("id"))
        with self.lock:
            w = "the phone moved during the run"
            if w not in m["warnings"]:
                m["warnings"].append(w)
            self._save()
        return {}

    def response(self, mid):
        """{f, curves}: 1/6-octave dB of each target's IR, 15 Hz to 20 kHz (about 240
        points), mic calibration applied. Cached per file and calibration."""
        from .. import cli, dsp
        s, m = self._measurement(mid)
        base = os.path.join(self.session_dir(), m["file"])
        cal = miccal.path(self.session_dir())
        try:
            key = (mid, os.path.getmtime(base + ".npz"), os.path.getmtime(cal) if cal else None)
        except OSError:
            raise ApiError(404, "not_found", f"{mid} has no saved run")
        hit = self._resp_cache.get(key)
        if hit:
            return hit
        meta, z = RG.load_run(base)
        fs, pre = int(meta["cfg"]["fs"]), int(meta["info"]["ir_pre_samples"])
        calv = cli.read_cal(cal) if cal else None
        fl = dsp.logspace_f(15, 20000, 23)
        fl = fl[fl <= 20000.0]
        curves = {}
        for k in z.files:
            if k.startswith("ir_"):
                f, H = cli.response(np.asarray(z[k], float), fs, pre, calv)
                p = dsp.smooth_oct(f, np.abs(H) ** 2, 6, fl)
                curves[k[3:]] = [round(float(v), 2) for v in 10 * np.log10(np.maximum(p, 1e-30))]
        out = {"f": [round(float(v), 2) for v in fl], "curves": curves}
        if len(self._resp_cache) > 128:
            self._resp_cache.clear()
        self._resp_cache[key] = out
        return out

    def file_path(self, rel):
        """The absolute path of a file in the open session, or ApiError."""
        self._need_session()
        parts = rel.split("/")
        if not rel or any(p in ("", ".", "..") for p in parts) or rel.startswith("/"):
            raise ApiError(400, "invalid", "bad path")
        root = os.path.realpath(self.session_dir())
        full = os.path.realpath(os.path.join(root, *parts))
        # Session internals, including the recovery chain, stay on the server.
        if full in (os.path.join(root, "session.json"), os.path.join(root, "session.json.tmp")):
            raise ApiError(404, "not_found", rel)
        if not full.startswith(root + os.sep) or not os.path.isfile(full):
            raise ApiError(404, "not_found", rel)
        return full

    def _close_probe(self):
        with self._probe_lock:
            p, self._probe = self._probe, None
            if p is not None:
                p.close()

    def _leveller(self):
        backoff = 0.0
        while not self._quit.is_set():
            p = None
            with self.lock:
                want = (any(lv for _, lv in self.subs) and self.sess is not None and self.run is None
                        and not any(j["status"] == "running" and j["kind"] == "load" for j in self.jobs))
                cap = dict(self.sess.setup["capture"]) if want else None
                if cap and self._mic_ready(cap) and time.time() >= backoff:
                    # Keep the idle decision and the PCM open in the same critical section.
                    # A run reserves itself under self.lock before it closes the probe.
                    with self._probe_lock:
                        if self._probe is not None and self._probe.cap != cap:
                            self._probe.close()
                            self._probe = None
                        if self._probe is None:
                            try:
                                self._probe = self.rig.level_probe(cap)
                                self._probe.cap = cap
                            except (OSError, ValueError) as e:
                                backoff = time.time() + LEVEL_PROBE_BACKOFF_S
                                self._log_locked(f"level probe failed: {e}")
                        p = self._probe
            if p is None:
                self._close_probe()
                self._quit.wait(0.2)
                continue
            v = p.read()
            if v is None:
                backoff = time.time() + LEVEL_PROBE_BACKOFF_S
                self._close_probe()
                continue
            with self.lock:
                if self.run is not None or self._probe is not p:
                    continue
            self._emit("level", v, level_only=True)


def _free(path):
    """path, or path with -1, -2 ... before its extension when it exists."""
    root, ext = os.path.splitext(path)
    k, out = 1, path
    while os.path.exists(out):
        out, k = f"{root}-{k}{ext}", k + 1
    return out


def _rewrite_paths(meta_path, old_base, new_base):
    """Rewrites every path under old_base (the run's base, its .work folder) inside the run's
    .json to new_base (the capture, the measure_play command), so `roomcal reprocess`
    finds them after a move."""
    with open(meta_path) as fh:
        meta = json.load(fh)

    def fix(v):
        if isinstance(v, str) and (v == old_base or v.startswith(old_base + ".") or v.startswith(old_base + os.sep)):
            return new_base + v[len(old_base):]
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fix(x) for x in v]
        return v
    tmp = meta_path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(fix(meta), fh, indent=2)
    os.replace(tmp, meta_path)


def contract_measurement(m, retry_lower_db=None):
    """A measurement as the snapshot shows it: phase score stats with level and ripple only
    (the record keeps the dips for the ranking), and retry_lower_db, the lowering its
    over_ceiling offers a retry now (App._retry_offer), else None."""
    out = copy.deepcopy(m)
    arrivals = quality.finite_values(out["arrivals_ms"])
    repeats = {ch: quality.finite_values(bands) for ch, bands in out["repeats_db"].items()}
    levels = {key: quality.finite_value(out.get(key)) for key in ("mic_peak_dbfs", "output_peak_dbfs")}
    timing = out.get("repeat_timing")
    invalid_timing = bool(timing) and len(quality.finite_values(timing)) != len(timing)
    if (arrivals != out["arrivals_ms"] or repeats != out["repeats_db"] or invalid_timing
            or any(out.get(key) is not None and value is None for key, value in levels.items())):
        out["warnings"].append("Some saved measurement checks could not be verified.")
    if invalid_timing:
        out.pop("repeat_timing")
    out.update(arrivals_ms=arrivals, repeats_db=repeats, **levels)
    if out.get("conditions"):
        out["conditions"].pop("verify_routes", None)
    out["retry_lower_db"] = retry_lower_db
    ps = out.get("phase_score")
    if ps:
        ps["stats"] = {k: {"level_db": v["level_db"], "ripple_db": v["ripple_db"]} for k, v in ps["stats"].items()}
    return out


ROUTES = {
    "/api/sessions": App.cmd_create,
    "/api/sessions/open": App.cmd_open,
    "/api/sessions/rename": App.cmd_rename_session,
    "/api/sessions/delete": App.cmd_delete_session,
    "/api/devices/scan": App.cmd_scan,
    "/api/setup": App.cmd_setup,
    "/api/mic-cal": App.cmd_mic_cal,
    "/api/check/burst": App.cmd_burst,
    "/api/step": App.cmd_step,
    "/api/measure": App.cmd_measure,
    "/api/stop": App.cmd_stop,
    "/api/run/ready": App.cmd_ready,
    "/api/recentre": App.cmd_recentre,
    "/api/motion": App.cmd_motion,
    "/api/target-csv": App.cmd_target_csv,
    "/api/target-capture": App.cmd_target_capture,
    "/api/design": App.cmd_design,
    "/api/load": App.cmd_load,
    "/api/restore": App.cmd_restore,
    "/api/verify/plan": App.cmd_verify_plan,
    "/api/verify/analyse": App.cmd_verify_analyse,
}


def snapshot_json(app):
    return json.dumps(app.snapshot())
