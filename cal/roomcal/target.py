"""Bounded two-column target curves shared by the CLI and the web server."""
import math
from pathlib import Path
import re

MAX_BYTES = 128 * 1024
MAX_POINTS = 4096
MAX_GAIN_DB = 24
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def parse(text: str) -> tuple[tuple[float, float], ...]:
    """Read strictly increasing Hz and relative dB pairs without sorting or deduplicating."""
    if not isinstance(text, str):
        raise ValueError("expected target CSV text")
    if len(text) > MAX_BYTES or len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError(f"target CSV exceeds {MAX_BYTES} bytes")
    lines = text.removeprefix("\ufeff").splitlines()
    if not lines or lines[0].strip() != "frequency_hz,gain_db":
        raise ValueError("expected CSV header frequency_hz,gain_db")
    if not 2 <= len(lines) - 1 <= MAX_POINTS:
        raise ValueError(f"expected 2 to {MAX_POINTS} target points")
    knots = []
    for number, line in enumerate(lines[1:], 2):
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != 2 or not all(_NUMBER.fullmatch(cell) for cell in cells):
            raise ValueError(f"line {number} must contain two decimal numbers")
        hz, db = map(float, cells)
        if not (0 < hz <= 24000) or (knots and hz <= knots[-1][0]):
            raise ValueError(f"line {number} must increase in frequency within (0, 24000] Hz")
        if knots and math.log2(hz) <= math.log2(knots[-1][0]):
            raise ValueError(f"line {number} frequencies too close for log interpolation")
        if not abs(db) <= MAX_GAIN_DB:
            raise ValueError(f"line {number} gain must be within +/-{MAX_GAIN_DB} dB")
        knots.append((hz, db))
    return tuple(knots)


def load(path):
    if Path(path).suffix.lower() == ".avcapture":
        from .capture_profile import load_profile
        profile = load_profile(path)
        return tuple(zip(profile.frequencies.tolist(), profile.gains_db.tolist(), strict=True))
    with open(path, "rb") as source:
        data = source.read(MAX_BYTES + 1)
    return parse(data.decode("utf-8"))
