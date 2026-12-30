"""Mic calibration files: parsed with cli.read_cal_lines, stored as <session>/mic-cal.txt."""
import math
import os

from ..cli import read_cal_lines

MAX_BYTES = 1 << 20
FILE = "mic-cal.txt"


class CalError(ValueError):
    pass


def parse(text):
    """(frequencies, dB) of a calibration text, checked: at least 3 points, finite values,
    frequencies positive and rising, gains within +-40 dB."""
    f, g = read_cal_lines(text.splitlines())
    if len(f) < 3:
        raise CalError("no calibration data: expected lines of 'frequency dB' (an optional phase column)")
    if not all(math.isfinite(x) for x in list(f) + list(g)):
        raise CalError("calibration values must be finite numbers")
    if f[0] <= 0 or any(b <= a for a, b in zip(f, f[1:])):
        raise CalError("calibration frequencies must be positive and rising")
    if max(abs(x) for x in g) > 40:
        raise CalError("calibration gains over 40 dB: is this a calibration file?")
    return f, g


def summary(name, f):
    return {"name": name, "points": int(len(f)), "lo_hz": round(float(f[0]), 2), "hi_hz": round(float(f[-1]), 1)}


def store(session_dir, text, name):
    """Checks and stores the calibration; returns Setup.mic_cal."""
    if len(text.encode()) > MAX_BYTES:
        raise CalError("calibration file over 1 MB")
    f, _ = parse(text)
    path = os.path.join(session_dir, FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)
    safe = os.path.basename(name or FILE)[:128] or FILE
    return summary(safe, f)


def remove(session_dir):
    try:
        os.remove(os.path.join(session_dir, FILE))
    except FileNotFoundError:
        pass


def path(session_dir):
    p = os.path.join(session_dir, FILE)
    return p if os.path.isfile(p) else None
