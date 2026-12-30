"""Session-local undo for verified bundle loads.

A chain starts at a confirmed empty slot or at a reason we cannot go back further.
Each subsequent entry identifies one load. Only a new explicit load may start a chain.
Never infer an older load from a path, label or the current contents of a bundle.
"""
import hashlib
import json
import math
import re
from pathlib import Path

from .. import audio_io
from .rig import RigError

UNKNOWN = "The previous calibration was not verified in this session."
CHANGED = "The calibration changed outside this session. Check Audivane DSP."
ROUTES = "The output devices or physical channels changed or are unavailable."
FILES = "The bundle manifest or its WAV files changed or are unavailable."
HISTORY = "The saved calibration history is incomplete or changed."
FOLLOWERS = "Saved follower settings changed or could not be verified. Check Audivane DSP."


def digest(history):
    # Bind the ordered chain to the load, so a truncated or edited history fails closed.
    return hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest()


def checked_history(data):
    loaded, history = data.get("loaded"), data.get("load_history")
    if not loaded or not history:
        raise RigError(UNKNOWN)
    if (not isinstance(history, list) or len(history) < 2 or loaded.get("history_sha256") != digest(history)
            or any(history[-1].get(k) != loaded.get(k) for k in ("design", "variant", "calibration_revision"))):
        raise RigError(HISTORY)
    return history


def offer(data):
    """Snapshot metadata only. Check files and the live daemon on the job thread."""
    loaded = data.get("loaded")
    if not loaded:
        return None
    try:
        previous = checked_history(data)[-2]
    except RigError as e:
        previous = {"reason": loaded.get("recovery_note") or str(e)}
    reason = previous.get("reason")
    if reason:
        label = "Previous calibration"
    elif previous.get("none"):
        label = "No calibration"
    else:
        label = f"{previous['design']} {previous['variant']}"
    return {"available": not reason, "label": label, "reason": reason,
            "revision": loaded["calibration_revision"]}


def calibration_fields(cal):
    """Rate warnings can change between reads without a calibration edit."""
    if cal is None:
        return None
    return {k: cal.get(k) for k in ("calibration_revision", "path", "enabled", "design_rate_hz",
                                    "removed_lead_ms", "devices")}


def read_state(rig):
    """The status supplies routes. Only bundle show can confirm an empty slot."""
    live = rig.live()
    cal = rig.show_bundle()
    if calibration_fields(live.get("calibration")) != calibration_fields(cal):
        raise RigError(CHANGED)
    return live["audivane"], cal


def follower_hashes(rig, cal, names):
    """Fingerprint whole persisted slots, including their unload records and absence.

    Live levels can move with the main volume. A saved volume or patch edit can survive
    a calibration revision and would be lost when unload removes a bundle-added slot.
    """
    if not names:
        return {}
    config = rig.get_config()
    try:
        slots = config["outputs"]["followers"]
        installed = config.get("calibration")
        if (installed is None) != (cal is None) or (cal and installed["path"] != cal["path"]):
            raise RigError(FOLLOWERS)
        parts = installed["followers"] if installed else []
        if not isinstance(slots, list) or not isinstance(parts, list):
            raise RigError(FOLLOWERS)
        by_device = {f["device"]: f for f in slots}
        bindings = {f["device"]: f for f in parts}
        active = {p["device"] for p in (cal or {}).get("devices", []) if p["role"] == "follower"}
        required = {"enabled", "trim_ms", "volume_db", "follow_volume"}
        if (len(by_device) != len(slots) or len(bindings) != len(parts) or set(bindings) != active
                or not active <= by_device.keys()
                or any(not required <= by_device[name].keys() for name in names & by_device.keys())
                or any(p.get("removed") is not None or not isinstance(p.get("restore"), dict) for p in parts)):
            raise RigError(FOLLOWERS)
        return {name: digest([by_device.get(name), bindings.get(name)]) for name in sorted(names)}
    except (KeyError, TypeError, AttributeError):
        raise RigError(FOLLOWERS) from None


def check_followers(entry, hashes, *, extending=False):
    """Only a new load can add the destination's previously unaffected slots."""
    saved = entry.get("followers", {})
    for name, value in hashes.items():
        if extending and name not in saved and name not in entry.get("routes", {}):
            continue
        if saved.get(name) != value:
            raise RigError(FOLLOWERS)
    if extending:
        entry["followers"] = saved | hashes


def routes(aud, followers=()):
    if not aud or not aud.get("running"):
        raise RigError(ROUTES)
    result = {}
    for name in ("master", *followers):
        role = "master" if name == "master" else "follower"
        matches = [o for o in aud["outputs"] if o["role"] == role
                   and (role == "master" or o.get("resolved") == name)]
        if len(matches) != 1:
            raise RigError(ROUTES)
        output = matches[0]
        pair = output.get("output_channels")
        if (not output.get("resolved") or not audio_io.valid_output_pair(pair)
                or output.get("state") in ("lost", "error", "unresolved")):
            raise RigError(ROUTES)
        result[name] = [output["resolved"], *pair]
    if len({row[0] for row in result.values()}) != len(result):
        raise RigError(ROUTES)
    return result


class Bundle:
    """A finished session variant, with hashes computed from the files sent to DSP."""
    def __init__(self, root, design, variant):
        self.design, self.variant = design, variant
        root = Path(root)
        folder = root / design["dir"] / "bundles" / variant
        path = folder / "bundle.json"
        canonical = path.resolve()
        if (design["status"] != "done" or variant not in design["variants"]
                or not re.fullmatch(r"d[0-9]+", design["id"]) or variant not in ("full", "minphase")
                or ".." in path.parts or not path.is_relative_to(root) or root.is_symlink()
                or canonical != root.resolve() / path.relative_to(root)):
            raise RigError("Only a finished bundle inside this session can be loaded.")
        self.path = str(canonical)
        try:
            if not path.is_file():
                raise RigError(FILES)
            raw = path.read_bytes()
            self.devices = json.loads(raw)["devices"]
            wavs = {}
            for part in self.devices:
                for row in part["matrix"]:
                    name = row["ir"]
                    if not isinstance(name, str) or Path(name).name != name or not name.lower().endswith(".wav"):
                        raise RigError(FILES)
                    if name not in wavs:
                        wav = folder / name
                        if wav.is_symlink() or not wav.is_file():
                            raise RigError(FILES)
                        with wav.open("rb") as fh:
                            wavs[name] = hashlib.file_digest(fh, "sha256").hexdigest()
            self.followers = [p["device"] for p in self.devices if p["role"] == "follower"]
        except (OSError, KeyError, TypeError, ValueError):
            raise RigError(FILES) from None
        self.files = {"dir": design["dir"], "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                      "wav_sha256": wavs}

    def check_files(self, expected):
        if self.files != expected:
            raise RigError(FILES)

    def record(self, aud, cal):
        """Only installed, unchanged manifest settings can be replayed by bundle load."""
        if (not cal or cal.get("path") != self.path or not isinstance(cal.get("calibration_revision"), str)
                or not cal["calibration_revision"]):
            raise RigError(CHANGED)
        if cal.get("enabled") is not True:
            raise RigError("A disabled calibration cannot be restored faithfully.")
        parts = cal.get("devices")
        if not isinstance(parts, list) or len(parts) != len(self.devices):
            raise RigError("Audivane DSP did not confirm the installed devices.")
        mapping = routes(aud, self.followers)
        for part, status in zip(self.devices, parts):
            role = part["role"]
            expected = ("master", mapping["master"][0]) if role == "master" else (part["device"],)
            if (not isinstance(status, dict) or status.get("installed") is not True or status.get("role") != role
                    or status.get("device") not in expected):
                raise RigError("A calibration device was set aside or rebound.")
            gain, trim = status.get("manifest_gain_db"), status.get("trim_ms")
            if (type(gain) not in (float, int) or gain != status.get("gain_db")
                    or not math.isclose(gain, part.get("gain_db", 0), abs_tol=1e-5)
                    or (role == "follower" and trim is None)
                    or (trim is not None and not math.isclose(trim, part.get("trim_ms", 0), abs_tol=1e-5))):
                raise RigError("Custom or unknown calibration gains or trims cannot be restored faithfully.")
        return {"design": self.design["id"], "variant": self.variant, "files": self.files,
                "routes": mapping, "calibration_revision": cal["calibration_revision"]}


def saved_bundle(root, designs, entry):
    if entry.get("none"):
        return None
    found = [d for d in designs if d["id"] == entry["design"]]
    if len(found) != 1:
        raise RigError(HISTORY)
    bundle = Bundle(root, found[0], entry["variant"])
    bundle.check_files(entry["files"])
    return bundle


def check_routes(aud, entry, bundle):
    if routes(aud, bundle.followers if bundle else ()) != entry["routes"]:
        raise RigError(ROUTES)


def prior(root, data, aud, cal):
    if cal is None:
        return [{"none": True, "routes": routes(aud)}]
    history = checked_history(data)
    current = history[-1]
    bundle = saved_bundle(root, data["designs"], current)
    check_routes(aud, current, bundle)
    if bundle.record(aud, cal) != {k: v for k, v in current.items() if k != "followers"}:
        raise RigError(CHANGED)
    return history
