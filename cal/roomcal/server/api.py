"""Request validation and errors shared by server commands."""
import math


class ApiError(Exception):
    def __init__(self, status, error, detail=None, extra=None):
        super().__init__(error)
        self.status, self.error, self.detail, self.extra = status, error, detail, extra or {}


def bad(detail):
    return ApiError(400, "invalid", detail)


def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise bad(f"{what} must be a number from {lo:g} to {hi:g}")
    return float(v)


def _int(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise bad(f"{what} must be a whole number from {lo} to {hi}")
    return v
