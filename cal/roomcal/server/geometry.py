"""Where the mic was, from the left-right arrival difference (L/R timing only).

Coordinates are cm with the seat at ear height as the origin: x right, y forward to the
speakers, z up. Speaker positions come from Setup (entered, or the default equilateral
triangle marked assumed). The sd comes from the model, not from one room.
"""
import math

SPEED_CM_PER_MS = 34.3          # c = 343 m/s
TIMING_FLOOR_SAMPLES = 0.25     # the timing sd never goes below this
Y_PLACEMENT_SD_CM = 3.0         # how far a placement in y may be off the plan
DEFAULT_DISTANCE_CM = 200.0
DEFAULT_ANGLE_DEG = 30.0
MIN_PLACEMENT_RADIUS_CM = 30.0
PLACEMENT_WARNING = ("The placement estimate is unreliable. Check the speaker positions and "
                     "the path from each speaker to the mic.")


def polar(distance_cm, angle_deg, height_cm=0.0):
    """A point at distance and angle from the seat (angle 0 straight ahead, positive to
    the right) and height re ear height."""
    a = math.radians(angle_deg)
    return {"x": round(distance_cm * math.sin(a), 1), "y": round(distance_cm * math.cos(a), 1),
            "z": round(float(height_cm), 1)}


def default_room():
    """An equilateral triangle: each speaker 200 cm from the seat, 30 degrees off axis."""
    return {"L": polar(DEFAULT_DISTANCE_CM, -DEFAULT_ANGLE_DEG), "R": polar(DEFAULT_DISTANCE_CM, DEFAULT_ANGLE_DEG),
            "S": None, "assumed": True}


def _dist(m, s):
    return math.sqrt((m[0] - s["x"]) ** 2 + (m[1] - s["y"]) ** 2 + (m[2] - s["z"]) ** 2)


def lr_dt_ms(x, y, z, L, R):
    """tR - tL (ms) at mic position (x, y, z)."""
    m = (x, y, z)
    return (_dist(m, R) - _dist(m, L)) / SPEED_CM_PER_MS


def solve_x(d_ms, y, z, L, R, span_cm=1000.0):
    """x where tR - tL equals d_ms at the given y and z, or None when no x on the line
    gives it. tR - tL falls strictly as x grows (the mic moves towards R), so bisection."""
    lo, hi = -span_cm, span_cm
    f_lo, f_hi = lr_dt_ms(lo, y, z, L, R) - d_ms, lr_dt_ms(hi, y, z, L, R) - d_ms
    if f_lo * f_hi > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = lr_dt_ms(mid, y, z, L, R) - d_ms
        if (f > 0) == (f_lo > 0):
            lo, f_lo = mid, f
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gradients(x, y, z, L, R, h=0.01):
    """d(tR - tL)/dx and d(tR - tL)/dy (ms per cm)."""
    gx = (lr_dt_ms(x + h, y, z, L, R) - lr_dt_ms(x - h, y, z, L, R)) / (2 * h)
    gy = (lr_dt_ms(x, y + h, z, L, R) - lr_dt_ms(x, y - h, z, L, R)) / (2 * h)
    return gx, gy


def x_sd(x, y, z, L, R, timing_sd_ms):
    """The sd of x: the timing sd through the local x gradient, combined with the x error a
    Y_PLACEMENT_SD_CM error in y causes (through the y gradient)."""
    gx, gy = gradients(x, y, z, L, R)
    if abs(gx) < 1e-9:
        return None
    return math.hypot(timing_sd_ms / abs(gx), Y_PLACEMENT_SD_CM * abs(gy / gx))


def timing_sd_ms(shift_samples, fs):
    """The run's repeat timing uncertainty, with a lower bound."""
    s = max([TIMING_FLOOR_SAMPLES] + [abs(v) for v in shift_samples if v is not None])
    return s / fs * 1e3


def planned_x(planned):
    return {"value": planned["x"] if planned else None, "sd": None, "source": "planned" if planned else "assumed"}


def plausible_x(x, planned, room):
    """Placement guidance assumes the mic is in the vicinity of the planned spot or seat."""
    L, R = room.get("L"), room.get("R")
    if not math.isfinite(x):
        return False
    if not (L and R):
        return True
    # The two arrivals may come from different paths even if a geometric root
    # exists. Allow half the lateral speaker spacing, with room for small rigs.
    radius = max(MIN_PLACEMENT_RADIUS_CM, abs(R["x"] - L["x"]) / 2)
    return abs(x - (planned["x"] if planned else 0.0)) <= radius


def estimate(arrivals_ms, shift_samples, fs, planned, room, *, timing_incomplete=False, free_span=None):
    """Return the mic position and any warning about the L/R estimate.

    Estimate x from the L/R arrivals at the planned y and z (or 0 with no plan).
    shift_samples are repeat changes in L/R timing.
    """
    y = planned["y"] if planned else 0.0
    z = planned["z"] if planned else 0.0
    src = "planned" if planned else "assumed"
    pos = {"x": planned_x(planned), "y": {"value": y, "sd": None, "source": src},
           "z": {"value": z, "sd": None, "source": src}}
    if timing_incomplete:
        return pos, PLACEMENT_WARNING
    L, R = room.get("L"), room.get("R")
    if "L" in arrivals_ms and "R" in arrivals_ms and L and R:
        d = arrivals_ms["R"] - arrivals_ms["L"]
        x = solve_x(d, y, z, L, R) if math.isfinite(d) else None
        if x is None:
            return pos, PLACEMENT_WARNING
        in_bounds = (plausible_x(x, planned, room) if free_span is None
                     else free_span[0] <= round(x, 1) <= free_span[1])
        if in_bounds:
            sd = x_sd(x, y, z, L, R, timing_sd_ms(shift_samples, fs))
            if sd is not None:
                pos["x"] = {"value": round(x, 1), "sd": round(sd, 2), "source": "lr_timing"}
                return pos, None
        return pos, PLACEMENT_WARNING
    return pos, None


def off_plan_cm(pos, planned, n_sd=3.0, floor_cm=Y_PLACEMENT_SD_CM):
    """How far x is from the planned spot when that is more than n_sd sd and more than
    floor_cm (a hand placement is good to a few cm), else None."""
    if not planned or not pos or pos["x"]["source"] != "lr_timing" or pos["x"]["sd"] is None:
        return None
    d = pos["x"]["value"] - planned["x"]
    return round(d, 1) if abs(d) > max(n_sd * pos["x"]["sd"], floor_cm) else None
