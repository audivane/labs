"""Local Audivane library. Requests select catalog IDs, never filesystem paths."""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import stat
import struct
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import lab


def data_home():
    path = Path(os.environ.get('XDG_DATA_HOME', ''))
    return path if path.is_absolute() else Path.home() / '.local/share'


@contextmanager
def directory(kind, *, create=False):
    root = data_home()
    if create:
        root.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for name in (('roomcal',) if kind == 'roomcal' else ('audivane', 'library', kind)):
            if create:
                try:
                    os.mkdir(name, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def save(kind, config, payload):
    suffix = {'speaker': 'json', 'physical': 'json', 'target': 'csv'}[kind]
    box = 'Vented' if config['vented'] else 'Sealed'
    label = f"{box} {config['volume_l']:g}L"
    if config['vented']:
        label += f" {round(config['tuning_hz'], 1):g}Hz"
    stem = f"{label} - {datetime.now():%Y-%m-%d %H%M%S}"
    with directory(kind, create=True) as folder:
        # Publish only complete files, without replacing any existing name.
        tmp = '.' + secrets.token_hex(16)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=folder)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(payload)
                stream.flush()
                os.fchmod(fd, 0o400)
                os.fsync(fd)
            for i in range(1000):
                name = stem + (f' ({i+1})' if i else '') + '.' + suffix
                try:
                    os.link(tmp, name, src_dir_fd=folder, dst_dir_fd=folder, follow_symlinks=False)
                    return {'name': name}
                except FileExistsError:
                    continue
            raise ValueError('Too many saves at once. Please retry.')
        finally:
            os.unlink(tmp, dir_fd=folder)


def _read(folder, name, limit):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('Invalid or oversized library file.')
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError('File changed. Refresh the library and try again.')
        return data


def _items(kind):
    try:
        with directory(kind) as folder:
            for name in sorted(os.listdir(folder), key=str.casefold):
                if name.startswith('.') or not name.isprintable():
                    continue
                try:
                    info = os.stat(name, dir_fd=folder, follow_symlinks=False)
                    if kind == 'roomcal':
                        if not stat.S_ISDIR(info.st_mode):
                            continue
                        with _session(folder, name) as session:
                            info = os.stat('session.json', dir_fd=session, follow_symlinks=False)
                    elif not name.lower().endswith('.wav'):
                        continue
                    if stat.S_ISREG(info.st_mode):
                        identity = (kind, name, info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
                        key = hashlib.sha256(repr(identity).encode()).hexdigest()
                        yield dict(id=key, kind=kind, name=name)
                except OSError:
                    continue
    except (FileNotFoundError, NotADirectoryError):
        pass


def catalog():
    return [item for kind in ('roomcal', 'brir', 'hrtf', 'headphone') for item in _items(kind)]


@contextmanager
def _session(folder, name):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
    try:
        yield fd
    finally:
        os.close(fd)


def _roomcal(name):
    # Use only the included seat/spread runs. Never follow design or verification
    # bundle paths in a saved manifest, even if it changes during analysis.
    cal = str(lab.ROOT / 'cal')
    if cal not in sys.path:
        sys.path.insert(0, cal)
    try:
        from roomcal.server.session import Session
    except ImportError as exc:
        raise ValueError('Roomcal is required to load a measured speaker destination.') from exc
    with directory('roomcal') as folder, _session(folder, name) as session, TemporaryDirectory() as tmp:
        root = Path(tmp)
        state = Session(json.loads(_read(session, 'session.json', 8 << 20)))
        positions, centre = state.design_positions()
        if not centre:
            raise ValueError('Include a good seat measurement in Roomcal first.')
        if any(not isinstance(p, str) or p == 'session' or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', p)
               for p in positions) or len(set(positions)) != len(positions):
            raise ValueError('Invalid Roomcal measurement name.')
        # Put the active seat first for lab.destination without a session manifest.
        positions = [centre] + [p for p in positions if p != centre]
        for position in positions:
            for ext, limit in (('.json', 4 << 20), ('.npz', 128 << 20)):
                filename = position + ext
                (root / filename).write_bytes(_read(session, filename, limit))
        try:
            mic = _read(session, 'mic-cal.txt', 1 << 20)
        except FileNotFoundError:
            pass
        else:
            (root / 'mic-cal.txt').write_bytes(mic)
        return lab.destination(root, positions)


def _wav(item, channels):
    with directory(item['kind']) as folder:
        data = _read(folder, item['name'], 12 << 20)
    return lab.wav(io.BytesIO(data), channels)


def load(selection):
    """Compute and validate the entire replacement before changing any playback state."""
    if not isinstance(selection, dict) or selection.keys() - {'id', 'headphone'}:
        raise ValueError('Choose a destination from the library.')
    key, hp = selection.get('id'), selection.get('headphone', '')
    if not isinstance(key, str) or not isinstance(hp, str):
        raise ValueError('Invalid destination selection.')
    if not key and not hp:
        return lab.Playback(), ''
    items = {item['id']: item for item in catalog()}
    item = items.get(key)
    if not item or item['kind'] == 'headphone' or hp and items.get(hp, {}).get('kind') != 'headphone':
        raise ValueError('Destination unavailable. Refresh the library and choose again.')
    try:
        if item['kind'] == 'roomcal':
            if hp:
                raise ValueError('Headphone EQ requires a BRIR or HRTF.')
            return lab.Playback(correction=_roomcal(item['name'])), 'Roomcal · ' + item['name']
        name = item['kind'].upper() + ' · ' + item['name']
        if hp:
            name += ' + ' + items[hp]['name']
        return lab.Playback(brir=_wav(item, 4), headphones=_wav(items[hp], 2) if hp else None), name
    except (OSError, TypeError, KeyError, IndexError, AttributeError, EOFError, struct.error,
            json.JSONDecodeError, BadZipFile, ImportError) as exc:
        raise ValueError('Cannot read this destination. Check the saved measurements or filters.') from exc
