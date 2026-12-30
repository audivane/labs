"""Read named Speaker Lab curves without accepting client filesystem paths."""
from contextlib import contextmanager
import os
from pathlib import Path
import stat

from .. import target
from . import app as A


@contextmanager
def _directory():
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    if not data.is_absolute():
        data = Path.home() / ".local/share"
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(data, flags)
    try:
        for part in ("audivane", "library", "target"):
            parent, fd = fd, os.open(part, flags, dir_fd=fd)
            os.close(parent)
        yield fd
    finally:
        os.close(fd)


def _valid(name):
    return (isinstance(name, str) and 4 < len(name) <= 128 and name.lower().endswith(".csv")
            and name.isprintable() and name == name.strip() and not name.startswith(".")
            and not any(c in name for c in "/\\:"))


def names():
    try:
        with _directory() as fd, os.scandir(fd) as entries:
            return sorted((e.name for e in entries if _valid(e.name)
                           and e.is_file(follow_symlinks=False)), key=str.casefold)
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise A.bad("The Speaker Lab library is unavailable.") from exc


def select(app, body):
    name = body.get("name") if isinstance(body, dict) else None
    if not _valid(name):
        raise A.bad("Select a CSV from the Speaker Lab library.")
    try:
        with _directory() as directory:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as source:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise A.bad("Select a regular CSV file.")
                data = source.read(target.MAX_BYTES + 1)
        text = data.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise A.bad("Could not read this Speaker Lab curve. Select another CSV.") from exc
    return app.command("/api/target-csv", {"session": body.get("session"), "name": name, "text": text})
