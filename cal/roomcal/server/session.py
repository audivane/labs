"""The session model: `<session>/session.json` as plain data.

A session holds Setup, the measurements (each with a role, an include flag, a planned spot
and an estimated position), the Setup checks, designs and the
verify plan. Everything here is pure data handling except `load`, `save` and
`migrate_folder`, so migration and role queries are tested directly.
"""
import copy
import json
import math
import os
import re
import tempfile
import time

from . import geometry

SCHEMA = 1
STEPS = ("setup", "phase", "seat", "spread", "design", "load", "verify")
ROLES = ("seat", "spread", "phase", "verify")
LEVEL_MIN_DBFS, LEVEL_MAX_DBFS = -60.0, -6.0
# An older session missing a field must never get louder on upgrade.
LEGACY_LEVELS = {"level_dbfs": -30.0, "verify_level_dbfs": -30.0, "burst_dbfs": -40.0}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
RECENTRE_FLOOR_CM = 1.5     # a smaller seat offset is not worth a recentre
LOG_KEEP = 200


def now_ms():
    return int(time.time() * 1000)


def valid_name(name):
    return isinstance(name, str) and bool(NAME_RE.fullmatch(name)) and not name.endswith(".ui.json")


def default_setup():
    return {
        "playback": {"backend": "audivane", "device": None, "channels": None,
                     "targets": {"L": [{"device": "master", "channel": 0}],
                                 "R": [{"device": "master", "channel": 1}]}},
        "capture": {"backend": "alsa", "device": "", "channels": 2, "mic_ch": 0},
        "mic_cal": None,
        "sub": "none",
        "room": geometry.default_room(),
        "level_dbfs": -12.0, "verify_level_dbfs": -12.0, "burst_dbfs": -12.0, "f1_hz": 20.0,
        "sweep_s": 3.0, "gap_s": 2.2, "preroll_s": 1.0, "countdown_s": 10, "auto_next": True,
        "sub_phase": None, "phase_settings": ["0", "90", "180", "270"],
        "pattern": "ring", "reach_cm": 30.0, "step_cm": 15.0,
    }


def new_data(name):
    return {
        "schema": SCHEMA, "name": name, "created": now_ms(), "migrated_from": None,
        "step": "setup", "setup": default_setup(), "measurements": [],
        "checks": {"mic": None, "level": {}, "heard": {}},
        "safety": {"confirmed": None},
        "recentre": {"cm": None, "seat": None},
        "designs": [], "loaded": None, "load_history": [], "verify": None,
        "counters": {"p": 0, "ph": 0, "d": 0},
        "log": [],
    }


def new_measurement(mid, role, planned=None, setting=None, verify=None, conditions=None):
    return {
        "id": mid, "file": mid, "role": role, "include": True, "stale": False,
        "status": "running", "problems": [], "warnings": [], "started": now_ms(), "took_s": None,
        "planned": copy.deepcopy(planned), "pos": None, "arrivals_ms": {}, "mic_peak_dbfs": None,
        "repeats_db": {}, "setting": setting, "phase_score": None, "verify": verify,
        "conditions": conditions or {"sub_phase": None, "active": False, "bundle": None, "volume_db": None},
        "note": "", "output_peak_dbfs": None, "over_ceiling": None,
    }



def _r(v):
    return round(float(v), 1)


def xyz(x, y, z=0.0):
    return {"x": _r(x), "y": _r(y), "z": _r(z)}


SEAT = xyz(0, 0, 0)


def plan_spots(pattern, reach_cm, step_cm):
    """The spread spots of a pattern (the seat itself is not one). ring: circles of radius
    step, 2 step, ... up to reach around the seat, each point about step apart, starting
    on the left and going round through the front; line: the left-right line through the
    seat, out to the left first, then the right; free: none (placed from the timing)."""
    step = max(1.0, float(step_cm))
    reach = max(step, float(reach_cm))
    out = []
    if pattern == "line":
        n = int(reach // step + 1e-9)
        out += [xyz(-k * step, 0) for k in range(1, n + 1)]
        out += [xyz(k * step, 0) for k in range(1, n + 1)]
    elif pattern == "ring":
        k = 1
        while k * step <= reach + 1e-9:
            r = k * step
            n = max(4, int(round(2 * math.pi * r / step)))
            for i in range(n):
                a = math.pi - 2 * math.pi * i / n
                out.append(xyz(r * math.cos(a), r * math.sin(a)))
            k += 1
    return out


def _same_spot(a, b, tol=0.5):
    return a is not None and b is not None and all(abs(a[k] - b[k]) <= tol for k in "xyz")


def move_text(a, b):
    """How to move the mic from spot a to spot b, or None without a start."""
    if a is None or b is None:
        return None
    parts = []
    for k, pos, neg in (("x", "right", "left"), ("y", "forward", "back"), ("z", "up", "down")):
        d = b[k] - a[k]
        if abs(d) >= 0.5:
            parts.append(f"{abs(d):.0f} cm {pos if d > 0 else neg}")
    return ", ".join(parts) or "Stay where you are (same spot again)"


def spot_text(p):
    if p is None:
        return "anywhere new near the seat"
    parts = []
    for k, pos, neg in (("x", "right", "left"), ("y", "forward", "back"), ("z", "up", "down")):
        if abs(p[k]) >= 0.5:
            parts.append(f"{abs(p[k]):.0f} cm {pos if p[k] > 0 else neg}")
    return (", ".join(parts) + " of the seat") if parts else "the seat"


def pos_xyz(m):
    """A measurement's best known position: the estimate where there is one, else planned."""
    p = m.get("pos")
    if p and all(p[k]["value"] is not None for k in "xyz"):
        return {k: p[k]["value"] for k in "xyz"}
    return m.get("planned")



class Session:
    """One session's data (`self.d`, the session.json content) and the queries on it."""

    def __init__(self, data):
        self.d = data

    @property
    def name(self):
        return self.d["name"]

    @property
    def setup(self):
        return self.d["setup"]

    @property
    def measurements(self):
        return self.d["measurements"]

    def log(self, text, t=None):
        self.d["log"] = (self.d["log"] + [{"t": t or now_ms(), "text": text}])[-LOG_KEEP:]

    def get(self, mid):
        return next((m for m in self.measurements if m["id"] == mid), None)

    def new_id(self, role, verify=None, taken=(), commit=True):
        """pNN for seat and spread, phNN for phase, verify/<design>-<variant>/<of> for
        verify. Numbers only grow (a deleted run's name is not reused); `taken` names
        files that exist. commit False: the id the next commit would give."""
        if role == "verify":
            return f"verify/{verify['design']}-{verify['variant']}/{verify['of']}"
        key = "ph" if role == "phase" else "p"
        c = self.d.setdefault("counters", {"p": 0, "ph": 0, "d": 0})
        used = {m["id"] for m in self.measurements} | set(taken)
        n = c.get(key, 0)
        while True:
            n += 1
            mid = f"{key}{n:02d}"
            if mid not in used:
                if commit:
                    c[key] = n
                return mid

    def new_design_id(self):
        c = self.d.setdefault("counters", {"p": 0, "ph": 0, "d": 0})
        used = {x["id"] for x in self.d["designs"]}
        n = c.get("d", 0)
        while True:
            n += 1
            did = f"d{n:02d}"
            if did not in used:
                c["d"] = n
                return did

    def usable(self, m):
        return m["include"] and not m["stale"] and m["status"] == "good"

    def seat(self):
        """The latest included seat run (the design's centre), or None."""
        s = [m for m in self.measurements if m["role"] == "seat" and self.usable(m)]
        return max(s, key=lambda m: m["started"] or 0) if s else None

    def design_positions(self):
        """(position ids, centre id) for `roomcal design`: included seat and spread runs, the
        latest included seat run as the centre. Other seat runs stay positions."""
        c = self.seat()
        ids = [m["id"] for m in self.measurements if m["role"] in ("seat", "spread") and self.usable(m)]
        return ids, (c["id"] if c else None)

    def phase_results(self):
        """{setting: phase_score} of the good phase runs, the latest per setting."""
        out = {}
        for m in sorted(self.measurements, key=lambda m: m["started"] or 0):
            if m["role"] == "phase" and m["status"] == "good" and m["include"] and m.get("phase_score"):
                ps = copy.deepcopy(m["phase_score"])
                for v in ps["stats"].values():      # older records lack the dips the ranking names
                    v.setdefault("dip_db", 0.0)
                    v.setdefault("dip_hz", 0.0)
                out[m["setting"]] = ps
        return out

    def last_spot(self):
        """Where the mic is now: the position of the last run that started."""
        done = [m for m in self.measurements if m["started"] and m["status"] != "running"]
        if not done:
            return None
        return pos_xyz(max(done, key=lambda m: m["started"]))

    def set_sub_phase(self, value):
        """Seat and spread runs made at another sub_phase go stale and are excluded; ones
        made at this one are not stale (their include flag stays as it is)."""
        self.setup["sub_phase"] = value
        changed = []
        for m in self.measurements:
            if m["role"] not in ("seat", "spread"):
                continue
            stale = m["conditions"].get("sub_phase") != value
            if stale and not m["stale"]:
                m["stale"], m["include"] = True, False
                changed.append(m["id"])
            elif not stale:
                m["stale"] = False
        if changed:
            self.log(f"sub phase {value}: {', '.join(changed)} measured at another setting, excluded")
        return changed

    def next(self):
        """What the Measure button does now, or None (nothing to measure in this step)."""
        step = self.d["step"]
        here = self.last_spot()
        if step == "phase":
            done = set(self.phase_results())
            todo = [s for s in self.setup["phase_settings"] if s not in done]
            if not todo:
                return None
            s = todo[0]
            return {"role": "phase", "planned": dict(SEAT), "setting": s, "verify_of": None,
                    "text": f"Mic at the seat. Set the sub's phase knob to {s}",
                    "move": move_text(here, SEAT) if here and not _same_spot(here, SEAT) else None}
        if step == "seat":
            rc = self.d.get("recentre") or {}
            if rc.get("cm") is not None:
                d = rc["cm"]
                return {"role": "seat", "planned": dict(SEAT), "setting": None, "verify_of": None,
                        "text": "The seat again, on the speakers' midline",
                        "move": f"{abs(d):.0f} cm {'left' if d > 0 else 'right'}, onto the midline"}
            return {"role": "seat", "planned": dict(SEAT), "setting": None, "verify_of": None,
                    "text": "Mic at the seat: where your head is, at ear height",
                    "move": move_text(here, SEAT) if here and not _same_spot(here, SEAT) else None}
        if step == "spread":
            return self._next_spread(here)
        if step == "verify":
            return self._next_verify(here)
        return None

    def _next_spread(self, here):
        st = self.setup
        if st["pattern"] == "free":
            return self._next_free(here)
        good = [m["planned"] for m in self.measurements
                if m["role"] == "spread" and m["status"] == "good" and not m["stale"]]
        for p in plan_spots(st["pattern"], st["reach_cm"], st["step_cm"]):
            if not any(_same_spot(p, g) for g in good):
                return {"role": "spread", "planned": p, "setting": None, "verify_of": None,
                        "text": spot_text(p).capitalize(), "move": move_text(here, p)}
        return {"role": "spread", "planned": None, "setting": None, "verify_of": None,
                "text": "Every planned spot is measured: measure more anywhere near the seat, or go on to Design",
                "move": None}

    def free_span(self):
        """The lateral range for Free measurements, centred on the measured seat."""
        seat = self.seat()
        p = pos_xyz(seat) if seat else None
        centre = p["x"] if p else 0.0
        reach = float(self.setup["reach_cm"])
        return centre - reach, centre + reach

    def _next_free(self, here):
        """Free spots: placed from the timing. The suggestion fills the largest gap on the
        left-right line within reach of the seat."""
        st = self.setup
        lo, hi = self.free_span()
        positions = [pos_xyz(m) for m in self.measurements if m["role"] in ("seat", "spread") and self.usable(m)]
        xs = [p["x"] for p in positions if p and p["x"] is not None and lo <= p["x"] <= hi]
        pts = sorted(set([lo, hi] + xs))
        gaps = [(b - a, (a + b) / 2) for a, b in zip(pts, pts[1:])]
        g, mid = max(gaps) if gaps else (0.0, (lo + hi) / 2)
        if g <= float(st["step_cm"]):
            return {"role": "spread", "planned": None, "setting": None, "verify_of": None,
                    "text": f"Covered {(hi - lo) / 2:.0f} cm each side: measure more anywhere, or go on to Design",
                    "move": None}
        p = xyz(mid, 0)
        return {"role": "spread", "planned": None, "setting": None, "verify_of": None,
                "text": f"About {spot_text(p)} (anywhere near is fine; placed from the timing)",
                "move": (f"About {move_text(here, p)}" if here else None)}

    def position_guidance(self, design):
        if "position_guidance" in design:
            return design["position_guidance"]
        # Old designs can only recover guidance from a run that predates the design.
        return {m["id"]: {"role": m["role"], "xyz": pos_xyz(m)}
                for m in self.measurements
                if m["id"] in design.get("positions", []) and m.get("started") is not None
                and m["started"] < design.get("created", 0) and pos_xyz(m) is not None}

    def verify_position(self, v, of):
        design = next((d for d in self.d["designs"] if d["id"] == v["design"]), {})
        return self.position_guidance(design).get(of, {}).get("xyz")

    def matches_verify_position(self, m):
        v = m.get("verify")
        p = self.verify_position(v, v["of"]) if v else None
        return p is not None and m.get("planned") is not None and _same_spot(p, m["planned"])

    def verify_runs(self, v):
        """The good verify runs of plan v (oldest first) that were made with its bundle
        loaded (the bundle each run recorded)."""
        want = f"{v['design']}-{v['variant']}"
        return [m for m in sorted(self.measurements, key=lambda m: m["started"] or 0)
                if m["role"] == "verify" and m["status"] == "good" and not m["stale"] and m.get("verify")
                and m["verify"]["design"] == v["design"] and m["verify"]["variant"] == v["variant"]
                and (m.get("conditions") or {}).get("bundle") == want and self.matches_verify_position(m)]

    def _next_verify(self, here):
        v = self.d.get("verify")
        if not v:
            return None
        done = {m["verify"]["of"] for m in self.verify_runs(v)}
        for of in v["plan"]:
            if of in done:
                continue
            p = self.verify_position(v, of)
            if p is None:
                continue
            return {"role": "verify", "planned": p, "setting": None, "verify_of": of,
                    "text": f"Back to {of}: {spot_text(p)}", "move": move_text(here, p)}
        return None

    def seat_offset(self, m):
        """After a seat run: the recentre offer (cm) when its x is over 2 sd (and over
        RECENTRE_FLOOR_CM) off the planned seat, else None."""
        p = m.get("pos")
        if not p or p["x"]["source"] != "lr_timing" or p["x"]["sd"] is None:
            return None
        x = p["x"]["value"]
        return round(x, 1) if abs(x) > max(2 * p["x"]["sd"], RECENTRE_FLOOR_CM) else None



def path_of(sessions_dir, name):
    return os.path.join(sessions_dir, name, "session.json")


def load(path):
    with open(path) as fh:
        d = json.load(fh)
    base = new_data(d.get("name") or os.path.basename(os.path.dirname(path)))
    base["setup"].update(LEGACY_LEVELS)
    for k, v in base.items():        # fields a later version added
        d.setdefault(k, v)
    for k, v in base["setup"].items():
        d["setup"].setdefault(k, v)
    lo = d.get("loaded")
    if lo and (not isinstance(lo.get("boost_db"), (int, float)) or not isinstance(lo.get("calibration_revision"), str)):
        d["loaded"] = None           # loaded before roomcal recorded the filters' gain and revision: load it again
    for m in d.get("measurements") or []:
        m.setdefault("output_peak_dbfs", None)
        m.setdefault("over_ceiling", None)
    s = Session(d)
    offer = d.get("recentre") or {}
    seat = s.get(offer.get("seat"))
    if (offer.get("cm") is not None and seat
            and not geometry.plausible_x(offer["cm"], seat.get("planned"), s.setup["room"])):
        if seat.get("pos"):
            seat["pos"]["x"] = geometry.planned_x(seat.get("planned"))
        seat.setdefault("warnings", []).append(geometry.PLACEMENT_WARNING)
        d["recentre"] = {"cm": None, "seat": None}
        s.log(f"{seat['id']} skipped an unreliable saved recentre offer")
    legacy_verify = {}
    for m in d["measurements"]:
        v = m.get("verify")
        if m["role"] != "verify" or not v:
            continue
        key = (v["design"], v["variant"])
        old_routes = not (m.get("conditions") or {}).get("verify_routes")
        if old_routes and key not in legacy_verify:
            design = next((rec for rec in d["designs"] if rec["id"] == key[0]), None)
            try:
                manifest = os.path.join(os.path.dirname(path), design["dir"], "bundles", key[1], "bundle.json")
                with open(manifest) as fh:
                    legacy_verify[key] = any(p["role"] == "follower" for p in json.load(fh)["devices"])
            except (OSError, KeyError, TypeError, ValueError):
                legacy_verify[key] = True
        if (old_routes and legacy_verify[key]) or not s.matches_verify_position(m):
            m["stale"] = True
            v = d.get("verify")
            if v and key == (v["design"], v["variant"]):
                v["png"] = v["json"] = None
    return s


def save(path, s):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(s.d, fh, indent=1)
    os.replace(tmp, path)


def empty_draft(data, name):
    """Only native, setup-only sessions without any run or calibration history."""
    return (data.get("schema") == SCHEMA and data.get("name") == name
            and isinstance(data.get("created"), int) and isinstance(data.get("setup"), dict)
            and data.get("measurements") == [] and data.get("designs") == []
            and data.get("load_history") == [] and data.get("loaded") is None
            and data.get("verify") is None and data.get("migrated_from") is None
            and data.get("counters") == {"p": 0, "ph": 0, "d": 0}
            and data["setup"].get("mic_cal") is None
            and not any(data.get(k) for k in ("ears", "runs", "verify_carry", "target_files")))


def _draft_files(folder):
    """Only allow empty working directories left by a check or ear review."""
    names = set(os.listdir(folder))
    if "ears" in names:
        ears = os.path.join(folder, "ears")
        if os.path.islink(ears) or not os.path.isdir(ears) or os.listdir(ears):
            return False
        names.remove("ears")
    if names == {"session.json"}:
        return True
    if names != {"session.json", ".work"}:
        return False
    work = os.path.join(folder, ".work")
    if os.path.islink(work) or not os.path.isdir(work):
        return False
    entries = os.listdir(work)
    burst = os.path.join(work, "burst")
    return not entries or (entries == ["burst"] and not os.path.islink(burst)
                           and os.path.isdir(burst) and not os.listdir(burst))


def draft_version(folder, data, stat):
    # Check the raw record before load() can normalize legacy calibration fields.
    if (empty_draft(data, os.path.basename(folder)) and stat.st_nlink == 1
            and not os.path.lexists(folder + ".ui.json") and _draft_files(folder)):
        return f"{stat.st_ino}-{stat.st_ctime_ns}-{os.stat(folder).st_ctime_ns}"
    return None


def read_session(folder):
    path = os.path.join(folder, "session.json")
    if (os.path.islink(folder) or os.path.islink(path) or not os.path.isfile(path)):
        raise ValueError("Unsafe session")
    with open(path) as fh:
        data = json.load(fh)
        stat = os.fstat(fh.fileno())
    if not isinstance(data, dict) or not isinstance(data.get("measurements", []), list):
        raise ValueError("Invalid session")
    return data, stat, draft_version(folder, data, stat)


def move_draft(root, name, data, new_name):
    folder = os.path.join(root, name)
    if new_name is None:
        # Keep the original folder name inside a unique, private trash entry.
        trash = tempfile.mkdtemp(prefix=".trash-", dir=root)
        try:
            os.rename(folder, os.path.join(trash, name))
        except OSError:
            os.rmdir(trash)
            raise
        return
    target = os.path.join(root, new_name)
    if os.path.lexists(target) or os.path.lexists(target + ".ui.json"):
        raise FileExistsError
    updated = dict(data, name=new_name, safety={"confirmed": None})
    # Stage before moving so a failed write leaves the original intact.
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as tmp:
        try:
            json.dump(updated, tmp, indent=1)
            tmp.flush()
            os.rename(folder, target)
            try:
                os.replace(tmp.name, path_of(root, new_name))
            except OSError:
                os.rename(target, folder)
                raise
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


def list_sessions(sessions_dir):
    """Session summaries with an optional draft version for editable sessions, or an old
    measui session (a sibling <name>.ui.json) to migrate on open."""
    out = []
    try:
        names = sorted(os.listdir(sessions_dir))
    except OSError:
        return out
    for n in names:
        d = os.path.join(sessions_dir, n)
        if not valid_name(n) or os.path.islink(d) or not os.path.isdir(d):
            continue
        sj, ui = os.path.join(d, "session.json"), d + ".ui.json"
        if os.path.isfile(sj):
            try:
                data, stat, version = read_session(d)
            except (OSError, ValueError):
                continue
            row = {"name": n, "modified": stat.st_mtime_ns // 1000000, "runs": len(data.get("measurements", []))}
            if version:
                row["draft"] = version
            out.append(row)
        elif os.path.isfile(ui):
            runs = len([f for f in os.listdir(d) if re.match(r"^p\d+\.json$", f)])
            out.append({"name": n, "modified": int(os.path.getmtime(ui) * 1000), "runs": runs})
    return out



def legacy_grid():
    """The old measui grid layout's spots (tools/measui.py gen_positions)."""
    r1 = [(0, 0), (-15, 0), (-15, -15), (0, -15), (15, -15), (15, 0), (15, 15), (0, 15), (-15, 15)]
    up = [(-15, 15), (0, 15), (15, 15), (15, 0), (0, 0), (-15, 0), (-15, -15), (0, -15), (15, -15)]
    out = [(x, y, 0) for x, y in r1] + [(x, y, 10) for x, y in up] + [(x, y, -10) for x, y in reversed(up)]
    ring2 = [(-30, 30), (-15, 30), (0, 30), (15, 30), (30, 30), (30, 15), (30, 0), (30, -15), (30, -30),
             (15, -30), (0, -30), (-15, -30), (-30, -30), (-30, -15), (-30, 0), (-30, 15)]
    return out + [(x, y, 0) for x, y in ring2]


def legacy_axis(step, reach):
    left = [(-d, 0, 0) for d in range(step, reach + 1, step)]
    right = [(d, 0, 0) for d in range(step, reach + 1, step)]
    return [(0, 0, 0)] + left + right


def _run_facts(meta):
    """(arrivals_ms, repeat shifts [L, R], fs, mic peak) from a run's .json, or Nones."""
    if not meta:
        return {}, [], 48000, None
    t = meta.get("targets", {})
    arr = {k: float(v["peak_ms"]) for k, v in t.items() if "peak_ms" in v}
    sh = [t[k].get("repeat_shift_samples") for k in ("L", "R") if k in t]
    return arr, sh, int(meta.get("cfg", {}).get("fs", 48000)), meta.get("info", {}).get("mic_peak_dbfs")


def migrate_ui(ui, name, runs=None, ui_name=None):
    """An old measui state (the parsed .ui.json) as session data. runs: {run name: its
    .json content} for the files that exist (arrivals and quality come from them when the
    state lacks them). Best effort: a slot that fails is logged and skipped. Returns
    (data, log lines)."""
    runs = runs or {}
    d = new_data(name)
    d["setup"].update(LEGACY_LEVELS)
    d["migrated_from"] = ui_name or f"{name}.ui.json"
    s = Session(d)
    lines = []
    layout = ui.get("layout")
    slots = ui.get("slots", [])
    if layout is None and any(sl.get("xyz_est") for sl in slots):
        layout = "free"
    layout = layout or "grid"
    if layout == "axis":
        table = legacy_axis(int(ui.get("step", 8)), int(ui.get("reach", 40)))
    elif layout == "grid":
        table = legacy_grid()
    else:
        table = []
    room = d["setup"]["room"]
    seat_taken = False
    for sl in slots:
        try:
            nm = sl["name"]
            status = sl.get("status")
            q = sl.get("quality") or {}
            meta = runs.get(nm)
            if status == "todo" and not (q and meta):
                continue                        # never measured (or deleted)
            st = {"good": "good", "bad": "bad", "cancelled": "cancelled", "running": "cancelled"}.get(status, "good")
            if status == "todo":                # measured, then held for a recentre
                st = "good"
            planned = None
            if layout == "phase":
                role = "phase"
                planned = dict(SEAT)
            elif layout == "free":
                role = "spread"
                if st == "good" and not seat_taken:
                    role, seat_taken = "seat", True
            else:
                i = int(sl.get("pos", -1))
                role = "seat" if i == 0 else "spread"
                if 0 <= i < len(table):
                    planned = xyz(*table[i])
            m = new_measurement(nm, role, planned, setting=sl.get("setting") if layout == "phase" else None)
            m["status"] = st
            m["include"] = st == "good" and status != "todo"
            m["started"] = int(sl["started"] * 1000) if sl.get("started") else None
            m["took_s"] = sl.get("took")
            m["problems"] = list(q.get("bad", []))
            arr, shifts, fs, peak = _run_facts(meta)
            m["arrivals_ms"] = {k: float(v) for k, v in (q.get("arr") or arr).items()}
            m["mic_peak_dbfs"] = q.get("mic_peak", peak)
            m["repeats_db"] = {ch: dict(b) for ch, b in (q.get("rep") or {}).items()}
            if layout == "free" and sl.get("xyz_est"):
                m["pos"] = {"x": {"value": float(sl["xyz_est"][0]), "sd": None, "source": "lr_timing"},
                            "y": {"value": 0.0, "sd": None, "source": "assumed"},
                            "z": {"value": 0.0, "sd": None, "source": "assumed"}}
            elif layout != "phase" and m["arrivals_ms"]:
                m["pos"], warning = geometry.estimate(m["arrivals_ms"], shifts, fs, planned, room)
                if warning:
                    m["warnings"].append(warning)
            if layout == "phase" and sl.get("phase"):
                ph = sl["phase"]
                m["phase_score"] = {"score_db": ph["score_db"], "stats": {k: dict(v) for k, v in ph["stats"].items()},
                                    "note": ph.get("note", "")}
            if meta and "S" in meta.get("targets", {}):
                d["setup"]["sub"] = "separate"
            if status == "todo":
                m["note"] = "held for a recentre in the old UI"
            s.measurements.append(m)
        except (KeyError, TypeError, ValueError, IndexError) as e:
            lines.append(f"migration: skipped slot {sl.get('name', '?')}: {e!r}")
    if layout == "phase":
        sets = [sl.get("setting") for sl in slots if sl.get("setting") is not None]
        if sets:
            d["setup"]["phase_settings"] = list(dict.fromkeys(str(x) for x in sets))
        d["setup"]["sub"] = "in_path"
        d["step"] = "phase"
    else:
        d["setup"]["pattern"] = {"axis": "line", "free": "free"}.get(layout, "ring")
        if layout == "axis":
            d["setup"]["step_cm"], d["setup"]["reach_cm"] = float(ui.get("step", 8)), float(ui.get("reach", 40))
        d["step"] = "spread" if s.measurements else "seat"
    d["setup"]["countdown_s"] = int(ui.get("countdown", 10))
    d["setup"]["auto_next"] = False
    nums = [int(m.group(2)) for m in (re.match(r"^(p|ph)(\d+)$", x["id"]) for x in s.measurements)
            if m and m.group(1) == "p"]
    d["counters"]["p"] = max(nums, default=0)
    lines.append(f"migrated {len(s.measurements)} runs from {d['migrated_from']} ({layout} layout); "
                 "room geometry assumed")
    for ln in lines:
        s.log(ln)
    return d, lines


def migrate_folder(sessions_dir, name):
    """Converts <dir>/<name>.ui.json into <dir>/<name>/session.json (the .ui.json is not
    changed). Returns the Session."""
    folder = os.path.join(sessions_dir, name)
    ui_path = folder + ".ui.json"
    with open(ui_path) as fh:
        ui = json.load(fh)
    runs = {}
    for sl in ui.get("slots", []):
        nm = sl.get("name")
        if not isinstance(nm, str) or not re.match(r"^[A-Za-z0-9_-]+$", nm):
            continue
        try:
            with open(os.path.join(folder, nm + ".json")) as fh:
                runs[nm] = json.load(fh)
        except (OSError, ValueError):
            pass
    d, _ = migrate_ui(ui, name, runs, os.path.basename(ui_path))
    s = Session(d)
    save(os.path.join(folder, "session.json"), s)
    return s
