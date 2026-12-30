"""Session-owned target files. Only the server constructs filesystem paths."""
import hashlib
from pathlib import Path
import re
import tempfile

from .. import target


MAX_CAPTURE_BYTES = 1 << 20


def capture_text(name, data):
    """Validate the complete profile outside the session, retaining only its target."""
    from ..capture_profile import load_profile_with_target

    if not isinstance(name, str) or not name.lower().endswith(".avcapture"):
        raise ValueError("expected an .avcapture file")
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_CAPTURE_BYTES:
        raise ValueError("expected a nonempty capture profile up to 1 MiB")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "upload.avcapture"
        path.write_bytes(data)
        try:
            _, text = load_profile_with_target(path)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
            raise ValueError("invalid .avcapture v1 archive or target curve") from exc
    if len(text.encode("utf-8")) > target.MAX_BYTES:
        raise ValueError("the profile's target CSV exceeds 128 KiB")
    return text


def _file(directory, key):
    root = Path(directory)
    if root.is_symlink() or not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("invalid session target")
    return root / f"target-{key}.csv"


def store(directory, name, text):
    if not isinstance(name, str):
        raise ValueError("expected a target filename")
    name = re.split(r"[/\\]", name)[-1].strip()
    if not name or len(name) > 128 or not name.isprintable():
        raise ValueError("invalid target filename")
    points = target.parse(text)
    data = text.encode()
    key = hashlib.sha256(data).hexdigest()
    path = _file(directory, key)
    if not path.exists():
        # Publish complete files without replacing a prior upload or following a link.
        with tempfile.NamedTemporaryFile(dir=directory) as tmp:
            tmp.write(data)
            tmp.flush()
            path.hardlink_to(tmp.name)
    checked_file(directory, key)
    return {"id": key, "name": name, "points": len(points), "lo_hz": points[0][0], "hi_hz": points[-1][0]}


def checked_file(directory, key):
    path = _file(directory, key)
    if not path.is_symlink() and path.is_file():
        with path.open("rb") as source:
            data = source.read(target.MAX_BYTES + 1)
        if len(data) <= target.MAX_BYTES and hashlib.sha256(data).hexdigest() == key:
            return path.name
    raise ValueError("target CSV missing or changed, upload it again")
