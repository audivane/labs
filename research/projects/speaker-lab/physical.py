"""Offline, cold-start 48 kHz driver. See PHYSICAL.md for equations and limits."""

from dataclasses import dataclass
import math

import numpy as np
from scipy import signal

RATE = 48_000
RHO, C = 1.184, 343.0
PORT_AREA = math.pi * (0.055 / 2) ** 2
PORT_Q = 7.0
PRESSURE = RHO / (2 * math.pi)  # 1 m hemisphere, no travel time
X_SCALE = 0.004
U_SCALE = PORT_AREA * 8.0
HEAT_CAPACITY, COOLING_TIME, COPPER = 3.0, 4.0, 0.0039
COOL = math.exp(-1 / (RATE * COOLING_TIME))
HEATING = (1 - COOL) * COOLING_TIME / HEAT_CAPACITY

MECHANISMS = ("motor", "suspension", "inductance", "port_loss", "heat")
DEFAULTS = dict(
    fs_hz=55.0, vas_l=35.0, qes=0.35, qms=2.8, re_ohm=6.4,
    le_mh=0.7, sd_cm2=133.0, volume_l=20.0, vented=True,
    tuning_hz=C / (2 * math.pi) * math.sqrt(PORT_AREA / (0.020 * (0.226 + 0.85 * 0.055))),
    **dict.fromkeys(MECHANISMS, 1.0),
)
LIMITS = dict(
    fs_hz=(10, 150), vas_l=(3, 150), qes=(0.2, 1.5), qms=(1, 12),
    re_ohm=(2, 16), le_mh=(0.05, 3), sd_cm2=(35, 500), volume_l=(4, 150),
    tuning_hz=(10, 120), **dict.fromkeys(MECHANISMS, (0, 2)),
)


@dataclass(frozen=True)
class _Driver:
    re: float
    le: float
    bl: float
    mass: float
    k: float
    damping: float
    sd: float
    cab: float
    mp: float
    rp: float
    vented: bool


def _parameters(config):
    c = DEFAULTS.copy()
    if config is not None:
        # Accept a larger signal-chain config. Only driver controls apply here.
        c.update({k: config[k] for k in c if k in config})
    if type(c["vented"]) is not bool:
        raise ValueError("vented must be boolean")
    for key, (low, high) in LIMITS.items():
        if isinstance(c[key], bool) or not low <= float(c[key]) <= high:
            raise ValueError(f"{key} must lie in [{low}, {high}]")
        c[key] = float(c[key])

    w0, wb = 2 * math.pi * c["fs_hz"], 2 * math.pi * c["tuning_hz"]
    sd = c["sd_cm2"] * 1e-4
    k = RHO * C**2 * sd**2 / (c["vas_l"] * 1e-3)
    mass = k / w0**2
    damping = w0 * mass / c["qms"]
    bl = math.sqrt(w0 * mass * c["re_ohm"] / c["qes"])
    cab = c["volume_l"] * 1e-3 / (RHO * C**2)
    mp = 1 / (wb**2 * cab)
    d = _Driver(c["re_ohm"], c["le_mh"] * 1e-3, bl, mass, k, damping,
                sd, cab, mp, wb * mp / PORT_Q, c["vented"])
    return d, tuple(c[key] for key in MECHANISMS)


def impedance(hz, config=None):
    """Continuous small-signal terminal impedance in ohms, including DC."""
    if np.iscomplexobj(hz):
        raise ValueError("real frequencies required")
    d, _ = _parameters(config)
    f = np.asarray(hz, dtype=float)
    if not np.isfinite(f).all() or np.any(f < 0):
        raise ValueError("expected finite, nonnegative frequencies")
    s = 2j * np.pi * f
    # Work in dynamic stiffness to avoid a singularity at DC.
    box = s / (s * d.cab + 1 / (d.rp + s * d.mp)) if d.vented else 1 / d.cab
    stiffness = d.k + s * (d.damping + s * d.mass) + d.sd**2 * box
    return np.asarray(d.re + s * d.le + s * d.bl**2 / stiffness)


def _curves(x, u, scales):
    """Return relative changes to Bl, K, L, d(L/L0)/dx and Rp."""
    motor, spring, inductance, port, _ = scales
    z = x / X_SCALE
    g = 1 / (1 + z*z)
    a, b = z*z*g, z*g
    w = u / U_SCALE
    return (
        motor * (-0.36*a + 0.06*b),
        spring * (1.2*a + 0.18*b),
        -0.30 * inductance * b,
        -0.30 * inductance * (1 - z*z) * g*g / X_SCALE,
        port * 2.0 * w*w / (1 + w*w),
    )


def _physical(volts, d, scales):
    # Implicit midpoint, h is a half step. Flux linkage is the electrical state.
    h = 0.5 / RATE
    x = v = flux = p = u = temp = 0.0
    heat = scales[-1]
    pressure = np.empty_like(volts)
    peak_x = peak_i = peak_u = peak_t = sum_i2 = work = 0.0
    for n, voltage in enumerate(volts.tolist()):
        r = d.re * (1 + COPPER * temp)
        vm, um = v, u
        # Freeze nonlinear coefficients at a predicted midpoint, then correct.
        for _ in range(2):
            db, dk, dl, dl_dx, dp = _curves(x + h * vm, um, scales)
            bl, k = d.bl * (1 + db), d.k * (1 + dk)
            le, le_dx = d.le * (1 + dl), d.le * dl_dx
            # Eliminate port flow and pressure to get the mechanical load.
            inv_port = 1 / (d.mp + h * d.rp * (1 + dp)) if d.vented else 0.0
            inv_box = 1 / (d.cab + h*h * inv_port)
            p0 = (d.cab * p - h * d.mp * u * inv_port) * inv_box
            inv_mech = 1 / (d.mass + h*d.damping + h*h*(k + d.sd**2 * inv_box))
            v0 = (d.mass * v + h * (d.sd * p0 - k * x)) * inv_mech
            # v_mid = v0 + h*inv_mech*(Bl*i + 0.5*L'*i^2).
            # Select the quadratic root continuous with the linear solution.
            rhs = flux + h * (voltage - bl * v0)
            a = h*h * bl * inv_mech
            b = le + h*r + a*bl
            disc = b*b + 2 * a * le_dx * rhs
            if disc < 0:
                raise ValueError("drive outside midpoint solve range")
            i = 2 * rhs / (b + math.sqrt(disc))
            vm = v0 + h * inv_mech * (bl + 0.5 * le_dx * i) * i
            pm = p0 - h * d.sd * vm * inv_box
            um = (d.mp * u + h * pm) * inv_port
        pressure[n] = PRESSURE * (d.sd * (vm - v) + (um - u)) / h
        peak_x = max(peak_x, abs(x + h * vm))
        peak_i = max(peak_i, abs(i))
        peak_u = max(peak_u, abs(um))
        sum_i2 += i*i
        work += voltage * i
        temp = COOL * temp + HEATING * heat * r * i*i
        peak_t = max(peak_t, temp)
        x += 2 * h * vm
        v, flux, p, u = 2*vm - v, 2*le*i - flux, 2*pm - p, 2*um - u
    return pressure, (peak_x, peak_i, peak_u, peak_t, temp, sum_i2, work)


def _modes(d):
    # Linear transfer from voltage, extra motor force and port pressure
    # to current, cone displacement/velocity, vent flow and far-field Pa.
    # In a sealed box p = -Sd*x/Cab, so remove the redundant pressure state.
    a = np.zeros((5, 5))
    b = np.zeros((5, 3))
    a[0, [0, 2]] = -d.re / d.le, -d.bl / d.le
    a[1, 2] = 1
    a[2, [0, 1, 2]] = d.bl / d.mass, -d.k / d.mass, -d.damping / d.mass
    b[0, 0], b[2, 1] = 1 / d.le, 1 / d.mass
    if d.vented:
        a[2, 3] = d.sd / d.mass
        a[3, [2, 4]] = -d.sd / d.cab, -1 / d.cab
        a[4, [3, 4]] = 1 / d.mp, -d.rp / d.mp
        b[4, 2] = 1 / d.mp
    else:
        a[2, 1] -= d.sd**2 / (d.cab * d.mass)

    out = np.eye(5)[[0, 1, 2, 4, 3]]
    feed = np.zeros((5, 3))
    out[-1] = PRESSURE * (d.sd * a[2] + a[4])
    feed[-1] = PRESSURE * (d.sd * b[2] + b[4])
    n = 5 if d.vented else 3
    # Separate modes avoid direct-form cancellation in a fifth-order filter
    # with several low-frequency poles near z=1. Sum conjugate pairs once.
    poles, modes = np.linalg.eig(a[:n, :n])
    inputs = np.linalg.solve(modes, b[:n])
    outputs = out[:, :n] @ modes
    return poles, inputs, outputs, feed


def _filters(d):
    poles, inputs, outputs, feed = _modes(d)

    def apply(*signals):
        y = np.zeros((5, len(signals[0])))
        for j, pole in enumerate(poles):
            if pole.imag < 0:
                continue
            drive = sum(inputs[j, k] * s for k, s in enumerate(signals))
            gain = 1 / (2*RATE - pole)
            z = signal.lfilter([gain, gain], [1, -(2*RATE + pole)*gain], drive)
            for channel, weight in zip(y, outputs[:, j]):
                channel += ((2 if pole.imag else 1) * weight * z).real
        for k, s in enumerate(signals):
            y[-1] += feed[-1, k] * s
        return y

    return apply


def _reduced(volts, d, scales):
    apply = _filters(d)
    nominal = apply(volts)
    i, x, v, u, pressure = nominal
    temp = np.zeros_like(volts)
    if any(scales):
        # One perturbation around the cold linear trajectories. A change in
        # flux delta_L*i can be represented by an equivalent current source
        # -delta_L*i/L0 plus the corresponding resistive and motor terms.
        db, dk, dl, dl_dx, dp = _curves(x, u, scales)
        temp = signal.lfilter([HEATING * scales[-1] * d.re], [1, -COOL], i*i)
        dr = COPPER * np.r_[0.0, temp[:-1]]
        dv = d.re * (dl - dr) * i - d.bl * db * v
        df = d.bl * (db - dl) * i + 0.5 * d.le * dl_dx * i*i - d.k * dk * x
        if d.vented and scales[3]:
            corrected = nominal + apply(dv, df, -d.rp * dp * u)
        else:
            corrected = nominal + apply(dv, df)
        corrected[0] -= dl * i
        i, x, v, u, pressure = corrected
    return pressure, (np.max(abs(x)), np.max(abs(i)), np.max(abs(u)),
                      np.max(temp), temp[-1], np.sum(i*i), np.sum(volts*i))


def render(volts, config=None, tier="physical"):
    """Return 1 m Pa at 48 kHz and JSON telemetry for one mono voltage trace."""
    if tier not in ("linear", "behavioral", "physical"):
        raise ValueError(f"unknown tier {tier}")
    d, scales = _parameters(config)
    if np.iscomplexobj(volts):
        raise ValueError("real voltage required")
    volts = np.asarray(volts, dtype=np.float64)
    if volts.ndim != 1 or not volts.size or not np.isfinite(volts).all():
        raise ValueError("expected nonempty finite mono volts")
    if tier == "physical":
        pressure, stats = _physical(volts, d, scales)
    else:
        pressure, stats = _reduced(volts, d, scales if tier == "behavioral" else (0,) * 5)
    if not np.isfinite(pressure).all() or not np.isfinite(stats).all():
        raise ValueError("nonfinite driver solution")
    x, i, u, t, end, sum_i2, work = map(float, stats)
    return pressure, dict(
        peak_excursion_mm=1000*x, peak_current_a=i,
        rms_current_a=math.sqrt(sum_i2 / len(volts)),
        mean_power_w=work / len(volts), peak_temp_rise_c=t,
        final_temp_rise_c=end, peak_port_speed_m_s=u / PORT_AREA,
        peak_pressure_pa=float(np.max(abs(pressure))),
    )
