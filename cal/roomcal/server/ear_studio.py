"""Session-owned ear takes. Only the explicit capture action can enter the rig."""
from contextlib import contextmanager
from functools import lru_cache
from importlib.util import find_spec
import json
import os
import stat
from pathlib import Path
import shutil
import re
import secrets
import time
from zipfile import BadZipFile

import numpy as np
from scipy.fft import next_fast_len
from scipy.io import wavfile

from .. import cli, ears
from . import app as A, ear_live

ID = re.compile(r"[0-9a-f]{16}")
KINDS = ("brir", "headphone", "direction", "reference")
TAKE_FILES = ("capture.json", "capture.npz", "ir.wav", "stim.wav", "rec.wav", "stimulus.json")
EXPORT_FILES = ("hrtf.npz", "hrtf.sofa", "pair.wav", "transfer.npz", "headphone.wav")
MAX_UPLOAD = 64 << 20


def _require(ok, message):
    if not ok:
        raise A.bad(message)


def _number(x, lo, hi, what, integer=False):
    _require((type(x) is int or (not integer and type(x) is float)) and lo <= x <= hi,
             f"Invalid {what}, expected {lo} to {hi}")
    return str(x)


def _text(x, limit, label):
    _require(isinstance(x, str) and 0 < len(x.strip()) <= limit and "\x00" not in x,
             f"Check {label}")
    return x.strip()


def _directory(app, session=None):
    name = app._need_session().name
    if session is not None and session != name:
        raise A.ApiError(409, "stale", "Open this session again")
    root = Path(app.session_dir()).absolute() / "ears"
    _require(not root.parent.is_symlink() and not root.is_symlink(), "Invalid ear session directory")
    return root


def _files(folder, names):
    return {name: f"ears/{folder.name}/{name}" for name in names
            if (folder / name).is_file() and not (folder / name).is_symlink()}


@lru_cache(maxsize=128)
def _curve(path, mtime, channels):
    """Smoothed pressure magnitude on a common scale for all ear paths."""
    with np.load(path, allow_pickle=False) as z:
        ir = z["ir"].reshape(len(channels), -1)
    hz = np.geomspace(40, 18000, 128)
    n = next_fast_len(ir.shape[1], real=True)
    f = np.fft.rfftfreq(n, 1/ears.FS)
    power = abs(np.fft.rfft(ir, n=n, axis=1))**2
    energy = np.pad(np.cumsum(power, axis=1), ((0, 0), (1, 0)))
    lo, hi = (np.searchsorted(f, hz*2**k) for k in (-1/12, 1/12))
    bands = (energy[:, hi]-energy[:, lo])/(hi-lo)
    db = 10*np.log10(np.maximum(1e-12, bands))
    return dict(hz=hz.round(2).tolist(), db=dict(zip(channels, db.round(2).tolist())))


def _item(folder):
    if not ID.fullmatch(folder.name) or not folder.is_dir() or folder.is_symlink():
        return None
    for file in ("export.json", "capture.json", "stimulus.json"):
        path = folder / file
        if not path.is_file() or path.is_symlink():
            continue
        meta = json.loads(path.read_text())
        if file == "export.json":
            return dict(meta, id=folder.name, files=_files(folder, EXPORT_FILES))
        item = {k: meta[k] for k in ("kind", "placement", "mode", "setup_id", "positions")}
        item.update(id=folder.name, files=_files(folder, TAKE_FILES), passed=meta.get("passed", False),
                    paths=meta.get("paths", {}), errors=meta.get("errors", []),
                    warnings=meta.get("warnings", []), synthetic=meta.get("synthetic", True),
                    level_db=meta.get("level_db"), drift_ppm=meta.get("drift_ppm"))
        if item["passed"] and "capture.npz" in item["files"]:
            npz = folder/"capture.npz"
            item["curve"] = _curve(npz, npz.stat().st_mtime_ns, tuple(meta["channels"]))
        return item
    return None


def state(app):
    with app.lock:
        root = _directory(app)
        data = dict(session=app.sess.name, **ear_live.readiness(app),
                    sofa=find_spec("sofar") is not None, takes=[], exports=[])
    if root.is_dir():
        for entry in sorted(root.iterdir(), key=lambda p: p.lstat().st_mtime_ns, reverse=True):
            try:
                if entry.suffix == ".error" and ID.fullmatch(entry.stem) and not entry.is_symlink():
                    if not (root / entry.stem / "capture.json").exists():
                        data.setdefault("failures", []).append(ear_live.message(entry.read_text()))
                    continue
                item = _item(entry)
                if item:
                    data["takes" if "placement" in item else "exports"].append(item)
            except (KeyError, ValueError, OSError):
                continue  # A concurrent writer has not completed this take.
    return data


def _upload(root, raw):
    reader, length = raw
    _require(44 <= length <= MAX_UPLOAD, "Choose a WAV up to 64 MiB")
    header = reader.read(12)
    _require(header[:4] == b"RIFF" and header[8:12] == b"WAVE",
             "Choose a RIFF WAV up to 64 MiB")
    key = secrets.token_hex(8)
    # One upload per acquisition. Expire abandoned uploads on subsequent writes.
    existing = 0
    for path in root.glob("*.upload"):
        if path.is_file() and not path.is_symlink() and ID.fullmatch(path.stem):
            if time.time()-path.stat().st_mtime > 3600:
                path.unlink()
            else:
                existing += 1
    _require(existing < 8, "Finish pending WAV imports first")
    path = root / (key + ".upload")
    with path.open("xb") as stream:
        try:
            stream.write(header)
            remaining = length - 12
            while remaining:
                block = reader.read(min(262144, remaining))
                _require(block, "Incomplete WAV upload")
                stream.write(block)
                remaining -= len(block)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    return dict(upload=key)


def _plan(body, folder):
    mode = body.get("mode")
    kind = body.get("kind")
    placement = body.get("placement")
    _require(mode in ("demo", "generate", "import", "capture") and kind in KINDS,
             "Choose a capture mode and source")
    _require(placement in ("open_entrance", "blocked_canal"), "Choose a placement")
    directional = kind in ears.DIRECTIONAL
    setup = _text(body.get("setup_id"), 64, "setup identifier")
    level = _number(body.get("level_db", ears.default_level(kind)), -120, ears.MAX_LEVEL, "level")
    argv = ["--out", str(folder), "--kind", kind, "--placement", placement,
            "--setup-id="+setup, "--level", level]
    for key, default in (("mic_left", 0), ("mic_right", 1), ("det_ch", 2 if directional else 0)):
        argv.extend(["--"+key.replace("_", "-"), _number(body.get(key, default), 0, 63, key, True)])
    positions = body.get("positions")
    _require(isinstance(positions, list) and len(positions) == (1 if directional else 2),
             "Supply one position per source")
    for pos in positions:
        _require(isinstance(pos, list) and len(pos) == 3, "Expected azimuth, elevation and distance")
        argv.extend(["--position", _number(pos[0], -180, 180, "azimuth"),
                     _number(pos[1], -90, 90, "elevation"), _number(pos[2], .001, 100, "distance")])
    if directional:
        gate = body.get("gate_ms")
        _require(isinstance(gate, list) and len(gate) == 2, "Choose a common gate")
        argv.extend(["--gate-ms", *(_number(t, -30, 500, "gate") for t in gate)])
        _require(1 <= gate[1]-gate[0] <= 30, "Use a gate 1 to 30 ms wide")
    if mode != "demo":
        note = _text(body.get("gain_note"), 256, "gain note")
        argv.append("--gain-note="+note)
        for side in ("left", "right"):
            text = _text(body.get("cal_"+side), 128*1024, f"{side} calibration")
            file = folder.parent / f"{folder.name}-{side}.txt"
            with file.open("x", encoding="utf-8") as stream:
                stream.write(text+"\n")
            try:
                ears._calibration(file)
            except ValueError:
                raise A.bad(f"Choose a {side} calibration with increasing positive frequencies "
                            "and response values within ±60 dB.") from None
            argv.extend(["--cal-"+side, str(file)])
    return argv


def _validate_ids(ids):
    _require(isinstance(ids, list) and 1 <= len(ids) <= 512 and all(
        isinstance(x, str) and ID.fullmatch(x) for x in ids) and len(ids) == len(set(ids)),
        "Select distinct takes in this session")


def _export(root, folder, body):
    ids, kind = body.get("ids"), body.get("kind")
    _validate_ids(ids)
    manifest = dict(kind=kind, ids=ids)
    paths = []
    for key in ids:
        path = root/key
        _require(not path.is_symlink() and (path/"capture.npz").is_file() and
                 not (path/"capture.npz").is_symlink(), "Missing take")
        paths.append(str(path))
    _require(kind in ("transfer", "headphone", "hrtf"), "Unknown export")
    argv = ["ear-filters", kind]
    if kind == "transfer":
        _require(len(paths) == 2, "Choose open and blocked takes")
        argv += [*paths, "--out", str(folder/"transfer.npz")]
    elif kind == "headphone":
        argv += [*paths, "--max-boost-db", _number(body.get("max_boost_db", 3), 0, 6, "boost"),
                 "--out", str(folder/"headphone.wav")]
    else:
        _require(body.get("free_field") is True and len(paths) % 2 == 0,
                 "Confirm free-field conditions and pair each direction with its reference")
        argv += ["--free-field", "--out", str(folder/"hrtf.npz")]
        for i in range(0, len(paths), 2):
            argv += ["--pair", paths[i], paths[i+1]]
        if body.get("sofa") is True:
            argv += ["--sofa", str(folder/"hrtf.sofa")]
        if body.get("wav") is True:
            _require(len(paths) >= 4, "Select two source directions for a four-path WAV")
            pair = body.get("pair")
            if pair is not None:
                _require(pair == ids[:4:2], "Choose the left and right sources in order.")
                manifest["pair"] = pair
            else:
                _stereo([_read_report(root / key, "capture.json")["positions"][0]
                         for key in ids[:4:2]])
            argv += ["--wav", str(folder/"pair.wav"), "--select", "0", "1"]
    folder.mkdir(mode=0o700)
    try:
        cli.main(argv)
        ears._write_json(folder/"export.json", manifest)
    except BaseException:
        # This directory was created exclusively above. Keep all source takes.
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return dict(id=folder.name, files=_files(folder, EXPORT_FILES))


LIBRARY = {"ir.wav": "brir", "headphone.wav": "headphone", "pair.wav": "hrtf", "hrtf.sofa": "hrtf"}


@contextmanager
def _directory_fd(base, *parts, create=False):
    """Trust the configured storage root. Pin its app-owned children without symlinks."""
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    if create:
        base.mkdir(mode=0o700, exist_ok=True, parents=True)
    fd = os.open(base, os.O_DIRECTORY | os.O_RDONLY)
    try:
        for part in parts:
            _require(part not in ("", ".", "..") and "/" not in part, "Invalid library directory.")
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _source(folder, name):
    # <storage>/<session>/ears/<take or export>
    with _directory_fd(folder.parents[2], folder.parents[1].name, "ears", folder.name) as directory:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            _require(stat.S_ISREG(info.st_mode) and info.st_size > 0, "Missing ear measurement file.")
            yield stream


def _read_report(folder, name):
    with _source(folder, name) as stream:
        report = json.load(stream)
    _require(isinstance(report, dict), "Invalid ear measurement report.")
    return report


def _stereo(positions):
    left, right = positions[:2]
    _require(0 < left[0] < 180 and -180 < right[0] < 0 and abs(left[1]) < 90 and abs(right[1]) < 90,
             "Choose a positive left azimuth and negative right azimuth, or assign both sources explicitly.")


def _capture(folder, kind):
    report = _read_report(folder, "capture.json")
    _require(report.get("mode") in ("capture", "process-recording") and report.get("kind") == kind
             and report.get("passed") is True and report.get("synthetic") is False and not report.get("errors"),
             "Only real recordings that passed quality checks can be saved to the DSP library.")
    with _source(folder, "capture.npz") as stream, np.load(stream, allow_pickle=False) as z:
        _require(z["passed"].tolist() is True and z["synthetic"].tolist() is False
                 and z["fs"].tolist() == ears.FS and z["kind"].tolist() == kind
                 and z["setup_id"].tolist() == report["setup_id"]
                 and z["positions"].tolist() == report["positions"], "The capture and its report disagree.")
        if kind == "brir":
            report["ir"] = z["ir"].reshape(4, -1).T
    return report


def _provenance(root, folder, name, kind):
    if kind == "brir":
        capture = _capture(folder, kind)
        return capture["setup_id"], capture["ir"]
    export = _read_report(folder, "export.json")
    ids = export.get("ids")
    _validate_ids(ids)
    _require(export.get("kind") == kind, "Choose a matching ear export.")
    if kind == "headphone":
        _require(len(ids) >= 5, "Headphone correction needs five distinct reseats.")
        kinds = [kind] * len(ids)
    else:
        _require(len(ids) % 2 == 0 and (name != "pair.wav" or len(ids) >= 4),
                 "Pair each direction with its reference.")
        kinds = ["direction", "reference"] * (len(ids) // 2)
    takes = [_capture(root / key, expected) for key, expected in zip(ids, kinds)]
    setup = takes[0]["setup_id"]
    _require(all(t["setup_id"] == setup for t in takes), "Match the capture setup across all takes.")
    expected = None
    if kind == "hrtf":
        positions = [t["positions"][0] for t in takes[::2]]
        _require(positions == [t["positions"][0] for t in takes[1::2]], "Mismatched reference positions.")
        with _source(folder, "hrtf.npz") as stream, np.load(stream, allow_pickle=False) as z:
            _require(z["synthetic"].tolist() is False and z["fs"].tolist() == ears.FS
                     and z["setup_id"].tolist() == setup and z["positions"].tolist() == positions,
                     "The HRTF and its source recordings disagree.")
            if name == "pair.wav":
                if export.get("pair") != ids[:4:2]:
                    _stereo(positions)
                expected = z["hrir"][:2].reshape(4, -1).T.astype(np.float32)
    return setup, expected


def _publish(stream, kind, filename):
    base = Path(os.environ.get("XDG_DATA_HOME", ""))
    if not base.is_absolute():
        base = Path.home() / ".local" / "share"
    with _directory_fd(base, "audivane", "library", kind, create=True) as dest:
        temp = "." + secrets.token_hex(16) + ".tmp"
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dest)
        try:
            with os.fdopen(fd, "wb") as target:
                shutil.copyfileobj(stream, target)
                target.flush()
                os.fchmod(fd, 0o400)
                os.fsync(fd)
            # A hard link creates the finished name atomically and never replaces an entry.
            os.link(temp, filename, src_dir_fd=dest, dst_dir_fd=dest, follow_symlinks=False)
        finally:
            os.unlink(temp, dir_fd=dest)


def _save_library(root, body):
    key, name = body.get("id"), body.get("file")
    _require(set(body) == {"session", "kind", "id", "file"} and isinstance(key, str) and ID.fullmatch(key)
             and isinstance(name, str) and name in LIBRARY,
             "Choose an available BRIR, HRTF or headphone correction.")
    kind, folder = LIBRARY[name], root / key
    setup, expected = _provenance(root, folder, name, kind)
    label = re.sub(r"[^a-zA-Z0-9_-]+", "-", setup).strip("-_")[:48] or "ear"
    filename = f"{root.parent.name[:40]}-{label}-{kind}-{secrets.token_hex(6)}{Path(name).suffix}"
    with _source(folder, name) as stream:
        if name == "hrtf.sofa":
            _require(stream.read(8) == b"\x89HDF\r\n\x1a\n", "Invalid SOFA file.")
        else:
            rate, samples = wavfile.read(stream)
            _require(rate == ears.FS and samples.ndim == 2 and samples.shape[1] == (2 if kind == "headphone" else 4)
                     and samples.dtype == np.float32 and np.isfinite(samples).all() and samples.any(axis=0).all()
                     and (expected is None or np.array_equal(samples, expected)), "Invalid or mismatched ear filter.")
        stream.seek(0)
        _publish(stream, kind, filename)
    return dict(library=kind, filename=filename)


def command(app, action, body, raw=None):
    """The path set is local. Only generated IDs may reference saved data."""
    _require(isinstance(body, dict), "Expected a JSON object")
    _require(isinstance(body.get("session"), str), "Missing session")
    if not app.ear_work.acquire(blocking=False):
        raise A.ApiError(409, "busy", "Another ear operation is running")
    folder = upload = None
    live_started = False
    try:
        with app.lock:
            root = _directory(app, body["session"])
            app._busy()
            root.mkdir(mode=0o700, exist_ok=True)
        folder = root / secrets.token_hex(8)
        if action == "upload":
            result = _upload(root, raw)
        elif action == "export":
            result = _save_library(root, body) if body.get("kind") == "library" else _export(root, folder, body)
        elif action == "take":
            mode = body.get("mode")
            if mode == "import":
                key = body.get("upload")
                _require(isinstance(key, str) and ID.fullmatch(key), "Upload a WAV first")
                path = root/(key+".upload")
                _require(path.is_file() and not path.is_symlink(), "Upload missing or expired")
                upload = path
            argv = _plan(body, folder)
            if mode == "capture":
                _require(not app.dry, "Live capture is disabled in dry mode")
                with app.lock:
                    _directory(app, body["session"])
                    app._busy()
                    result = ear_live.start(app, argv, folder, body)
                    live_started = True
                app.changed()
            else:
                if upload is not None:
                    argv += ["--process-recording", str(upload)]
                else:
                    argv.append("--"+mode)
                try:
                    cli.main(["ears", *argv])
                finally:
                    # Preserve rejected recordings alongside their QC report.
                    report = folder/"capture.json"
                    if upload is not None and report.is_file():
                        upload.rename(folder/"rec.wav")
                        meta = json.loads(report.read_text())
                        meta["recording"] = "rec.wav"
                        ears._write_json(report, meta)
                result = dict(id=folder.name, files=_files(folder, TAKE_FILES))
        else:
            raise A.ApiError(404, "not_found", action)
        return {"ok": True, **result}
    except (SystemExit, ValueError, OSError, EOFError, ArithmeticError, BadZipFile, KeyError, IndexError, TypeError) as exc:
        raise A.bad(ear_live.message(exc)) from None
    finally:
        try:
            if upload is not None:
                upload.unlink(missing_ok=True)
            if folder and action == "take" and not live_started:
                for side in ("left", "right"):
                    cal = folder.parent / f"{folder.name}-{side}.txt"
                    if folder.is_dir() and cal.exists():
                        cal.rename(folder/f"cal-{side}.txt")
                    else:
                        cal.unlink(missing_ok=True)
        finally:
            with app.lock:
                app._sess_list = (0.0, [])
                app.ear_work.release()
            app.changed()
