"""Room calibration for three sources: L and R mains on the master DAC, a sub on a follower.

Every measured run has the targets L, R (master ch 0/1) and S (the sub, one or both channels of a follower) on
one time base, so the sub's timing against each main is exact per position. Each channel
then plays through two paths, and its combined response is

    Y_i = H_i * F_ii + H_S * F_Si        (i = L, R)

with F_ii on the master (L->L, R->R) and F_Si on the follower (in i to the wired output). The design:

1. Crossover (`--xo-hz`, picked from the data when not given): Linkwitz-Riley high-pass on
   the mains, low-pass on the sub.
2. Sub delay and polarity (`align`): the delay (sub-sample) and sign of the sub path that
   sum L+S and R+S best over the overlap band, power-averaged over positions, one
   compromise for both channels (the sub is shared). Both go inside the sub's IRs.
3. The combined responses (with 1 and 2) are corrected toward the target as the one-device
   design does (`combined_correction`): below the crossover one correction for both
   channels (there the combined response is the sub's multi-position response: the bass
   is mono, and L/R differences in it are the room's), above it each channel's own. The
   correction multiplies both of the channel's paths, so it applies to Y_i exactly and
   leaves the alignment alone.
4. `full` also removes the common excess group delay of the combined responses (one
   all-pass for all four filters, so the summation stays as aligned); `minphase` doesn't.

Every IR has the same bulk delay (`delay_ms`), the sub's IRs that plus the alignment offset:
the engine compensates processing latency between devices but keeps an IR's own delay.

A session without an S target (no separate sub: full-range mains, or a sub fed the mains'
signal on the same DAC, so the measured L and R already include it) runs the same design
with each main as a full-range speaker: no crossover, no sub alignment, every per-channel
step as with a sub, each channel's own correction at every frequency, and a master-only
bundle (L->L, R->R). A declared in-path sub with a known hardware crossover can hold
automatic boosts around a suspected cancellation.
"""
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, replace

import sys
import numpy as np

from . import design as D
from . import dsp
from .cuda import Cuda

FS = D.FS
MAINS = ("L", "R")
SUB = "S"

VARIANTS = {
    "full": {"phase": True,
             "about": "LR crossover + sub delay/polarity, sub corrected below the crossover, each channel's "
                      "combined response corrected above it, common excess group delay removed (mixed phase)"},
    "minphase": {"phase": False,
                 "about": "LR crossover + sub delay/polarity, sub corrected below the crossover, each channel's "
                          "combined response corrected above it (minimum phase)"},
}
VARIANTS_NOSUB = {
    "full": {"phase": True,
             "about": "each main corrected as a full-range speaker (no separate sub), common excess group "
                      "delay removed (mixed phase)"},
    "minphase": {"phase": False,
                 "about": "each main corrected as a full-range speaker (no separate sub), minimum phase"},
}


def session_has_sub(session_dir, names=None):
    """True when the session's runs (the named ones, else every pNN) have a sub target (S):
    the three-source design."""
    first = D.session_files(session_dir, names)
    if not first:
        return False
    with open(first[0]) as fh:
        return SUB in json.load(fh).get("targets", {})


def session_has_in_path_sub(session_dir):
    """Read the explicit setup declaration when designing from a session."""
    try:
        with open(os.path.join(session_dir, "session.json")) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return False
    setup = data.get("setup") if isinstance(data, dict) else None
    return isinstance(setup, dict) and setup.get("sub") == "in_path"


@dataclass
class DesignRouting:
    main_outputs: tuple[int, int]
    follower: str | None
    sub_outputs: tuple[int, ...]
    sub_trim_ms: float
    missing_trim: tuple[str, ...]
    physical_destinations: dict[str, list]


def design_routing(session_dir, names=None, *, sub_inputs=None):
    """Validate the source routes and return the outputs for the design."""
    first = trim = None
    missing_trim = []
    physical = {}
    for path in D.session_files(session_dir, names):
        with open(path) as fh:
            meta = json.load(fh)
        name = D.position_name(path)
        cfg = meta.get("cfg", {})
        routes = cfg.get("routes")
        if routes is None:
            # Direct playback files record the output channel in cfg.targets.
            routes = {n: [["master", c]] for n, c in cfg.get("targets", [])}
        played = meta.get("measure_play") or {}
        play = played.get("status") or {}
        master = next((d["device"] for d in play.get("devices", []) if d.get("role") == "master"), None)
        if not isinstance(routes, dict) or not routes:
            raise ValueError(f"{name}: speaker routing was not recorded. Re-measure with the speaker routes set")
        expected = set(MAINS) | ({SUB} if SUB in meta.get("targets", {}) or SUB in routes else set())
        if set(routes) != expected:
            raise ValueError(f"{name}: design needs L and R on master and optional S on a follower")
        sources = {}
        for n, rs in routes.items():
            # Older measurements stored a single route as [device, channel].
            if isinstance(rs, list) and len(rs) == 2 and isinstance(rs[0], str):
                rs = [rs]
            if (not isinstance(rs, list) or len(rs) not in ((1, 2) if n == SUB else (1,))
                    or any(not isinstance(r, list) or len(r) != 2 or not isinstance(r[0], str)
                           or not r[0] or type(r[1]) is not int for r in rs)):
                raise ValueError(f"{name}: design needs one device and channel for {n}, or both channels for S")
            sources[n] = rs
        left, right = (sources[n][0] for n in MAINS)
        if any(dev not in ("master", master) for dev, _ in (left, right)) or {left[1], right[1]} != {0, 1}:
            raise ValueError(f"{name}: design needs L and R on different master channels 0 and 1")
        sub = None
        if SUB in sources:
            device = sources[SUB][0][0]
            channels = tuple(sorted(ch for _, ch in sources[SUB]))
            if (device in ("master", master) or channels not in ((0,), (1,), (0, 1))
                    or any(dev != device for dev, _ in sources[SUB])):
                raise ValueError(f"{name}: design needs S on one or both channels of the same follower")
            sub = (device, channels)
            measured_trim = (played.get("follower_trims_ms") or {}).get(device)
            if measured_trim is None:
                measured_trim = next((d.get("trim_ms") for d in play.get("devices", [])
                                      if d.get("role") == "follower" and d.get("device") == device), None)
            if not isinstance(measured_trim, (int, float)) or not math.isfinite(measured_trim):
                missing_trim.append(name)
            elif trim is None:
                trim = float(measured_trim)
            elif measured_trim != trim:
                raise ValueError(f"{name}: S was measured with a different follower trim "
                                 f"({measured_trim:+g} ms vs {trim:+g} ms). Use takes with the same trim")
        mapping = ((left[1], right[1]), master, sub)
        if first is None:
            first = mapping
        elif (mapping[0] != first[0] or mapping[2] != first[2]
              or (mapping[1] is not None and first[1] is not None and mapping[1] != first[1])):
            raise ValueError(f"{name}: routing differs from an earlier source run. Use runs with the same speaker routes")
        elif first[1] is None and master is not None:
            first = mapping
        for n, rs in (cfg.get("physical_destinations") or {}).items():
            for device, ch, jack in rs:
                key = (n, ch)
                if key in physical and physical[key] != (device, jack):
                    old_device, old_jack = physical[key]
                    raise ValueError(f"{name}: physical output for {n} changed from {old_device} output "
                                     f"{old_jack + 1} to {device} output {jack + 1}. Use the same outputs for every take")
                physical[key] = (device, jack)
    if first is None:
        raise ValueError("no source measurements for design")
    follower, sub_outputs = first[2] or (None, ())
    if sub_inputs == "both-from-one":
        if len(sub_outputs) == 2:
            raise ValueError("--sub-inputs both-from-one requires a one-channel S take. "
                             "This take already drove both follower channels")
        if not sub_outputs:
            raise ValueError("--sub-inputs both-from-one requires a separately measured S take")
        sub_outputs = (0, 1)
    destinations = {}
    for (n, ch), (device, jack) in sorted(physical.items()):
        destinations.setdefault(n, []).append([device, ch, jack])
    return DesignRouting(first[0], follower, sub_outputs, trim or 0.0, tuple(missing_trim), destinations)


def variants_of(an):
    return VARIANTS if an.Hs is not None else VARIANTS_NOSUB


@dataclass
class Params3:
    xo_order: int = 4                      # Linkwitz-Riley order (2 or 4)
    xo_candidates: tuple = (60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0)
    xo_fade_oct: float = 0.5               # sub correction -> combined correction, from fc up
    tau_range_ms: tuple = (-20.0, 20.0)
    tau_step_ms: float = 0.02
    sub_lo_ref_band: tuple = (25.0, 80.0)  # the sub's own bass level, for its low limit
    # the sub's level step (dB, in its filters): None finds it from the data (the step, up
    # to sub_level_max, that puts the median of the bass below the crossover on the target,
    # before the correction cuts its peaks and fills its broad dips); a number sets it
    sub_level: float | None = None
    sub_level_max: float = 6.0
    bass_opt: bool = False                 # joint low-band paths for L, R, S (roomcal/bassopt.py)
    bass_opt_cross: bool = False           # ... and each main plays the other channel's bass too
    listener_bass: bool = False            # the listener balance below the crossover too (else above it only)



def lr_response(f, fc, hp, order=4, *, xp=np):
    """Linkwitz-Riley (Butterworth of order/2, squared) at frequencies f, analytic."""
    s = 1j * xp.asarray(f, float) / fc
    if order == 4:
        b = 1 / (s ** 2 + np.sqrt(2) * s + 1)
        if hp:
            b = b * s ** 2
    elif order == 2:
        b = 1 / (s + 1)
        if hp:
            b = b * s
    else:
        raise ValueError(f"LR order {order}: 2 or 4")
    return b * b


def lr_db(f, fc, hp, order=4, floor=-120.0):
    return np.maximum(dsp.db(lr_response(f, fc, hp, order)), floor)


def search_band(f, fc):
    return (f >= fc / 4) & (f <= fc * 4)


class NoOverlapError(ValueError):
    """No frequency in the search band carries power from both paths."""


def align(f, A, B, w, fc, p3, taus=None):
    """Sub delay (s) and polarity for the best summation of each main with the sub.

    A: channel -> main path spectra [pos, f]; B: channel -> sub path spectra [pos, f] (the
    sub's response with its filter, referenced to the same time zero as A's channel). For
    a delay tau (added to the sub) and sign s, per channel the power average over positions
    of |A + s B e^(-j w tau)|^2 against that of |A|^2 + |B|^2 (dB; +3 coherent, -inf
    cancelled), averaged over log f with weight 2|A||B| / (|A|^2 + |B|^2) (the average
    magnitudes: 1 where both are equal, small where one dominates), then over channels.
    Returns {"tau_s", "sign", "J_db", "curves": {sign: (taus, J)}, "runner_up": ...}."""
    if taus is None:
        taus = np.arange(p3.tau_range_ms[0], p3.tau_range_ms[1] + 1e-9, p3.tau_step_ms) * 1e-3
    if not len(taus):
        raise ValueError("No sub delays fit the search range and bulk delay")
    m = search_band(f, fc)
    fm = f[m]
    w = np.asarray(w, float)[:, None]
    parts = []
    for ch in A:
        a, b = A[ch][:, m], B[ch][:, m]
        pa = (w * np.abs(a) ** 2).sum(0)
        pb = (w * np.abs(b) ** 2).sum(0)
        # A shared null carries no timing information. Normalise before
        # flooring the power ratio so changing the mic gain cannot change J.
        power = pa + pb
        wt = np.divide(2 * np.sqrt(pa) * np.sqrt(pb), power,
                       out=np.zeros_like(power), where=power > 0)
        # sum_p w |a + c b|^2 = pa + |c|^2 pb + 2 Re(c * sum_p w b a*), |c| = 1
        cross = (w * b * np.conj(a)).sum(0)
        cross = np.divide(2 * cross, power, out=np.zeros_like(cross), where=power > 0)
        parts.append((cross, wt, a, b, power))
    den = sum(wt.sum() for _, wt, *_ in parts)
    if den == 0:
        raise NoOverlapError("No main/sub overlap in the crossover search band")
    if not den > 0:
        raise ValueError("Invalid main/sub overlap weights")

    def J(tau, s):
        rot = s * np.exp(-2j * np.pi * fm * tau)
        num = 0.0
        for cross, wt, a, b, power in parts:
            ratio = 1 + np.real(rot * cross)
            # Near cancellation the cross term rounds to -1. Sum the complex
            # paths before squaring for those bins, retaining each seat's weight.
            deep = ratio < 1e-6
            if deep.any():
                combined = a[:, deep] + rot[deep] * b[:, deep]
                ratio[deep] = (w * np.abs(combined) ** 2).sum(0) / power[deep]
            num = num + np.sum(wt * D.pdb(ratio))
        return num / den

    curves = {}
    best = []
    for s in (1, -1):
        j = np.array([J(t, s) for t in taus])
        curves[s] = (taus, j)
        k = int(np.argmax(j))
        if np.ptp(j) == 0:                # no timing preference across the search
            t = taus[np.argmin(np.abs(taus))]
        elif 0 < k < len(taus) - 1:       # parabolic refinement between grid points
            d = 0.5 * (j[k - 1] - j[k + 1]) / (j[k - 1] - 2 * j[k] + j[k + 1])
            t = taus[k] + d * (taus[1] - taus[0])
        else:
            t = taus[k]
        best.append((J(t, s), float(t), s))
    best.sort(reverse=True)
    (jb, tb, sb), (jr, tr, sr) = best
    return {"tau_s": tb, "sign": sb, "J_db": float(jb), "curves": curves,
            "runner_up": {"tau_s": tr, "sign": sr, "J_db": float(jr)}}



@dataclass
class Analysis3:
    f: np.ndarray
    positions: list
    weights: np.ndarray
    Hm: dict             # main i -> FDW spectra [pos, f] (time zero: main i's arrival)
    Hs: dict             # main i -> the sub's FDW spectra, same time zero as main i (None: no sub)
    power: dict          # L, R, S -> weighted power average
    r_db: dict           # L, R, S -> design response (dB)
    t_db: np.ndarray
    offset: float
    f_lo: float          # the system's low limit (the sub's; without a sub the lower main's)
    follower: str        # the sub's follower device (from the session's routes; "" without a sub)
    accelerator: Cuda | None = None
    sub_outputs: tuple[int, ...] = (0, 1)
    main_outputs: tuple[int, int] = (0, 1)   # master channel of L and R as measured
    in_path_sub: bool = False
    in_path_xo_hz: float | None = None


def analyse(session_dir, p, p3, centre="p01", centre_weight=2.0, positions=None, cal=None, *,
            accelerator=None, sub_outputs=None, main_outputs=(0, 1), in_path_xo_hz=None):
    """positions: the measurement names to use (default every pNN); cal: a mic calibration
    (frequencies, dB) removed from every IR; accelerator: an optional CUDA device."""
    if not session_has_sub(session_dir, positions):
        an = _analyse_nosub(session_dir, p, centre, centre_weight, positions, cal, accelerator)
        an.in_path_sub = session_has_in_path_sub(session_dir)
        an.in_path_xo_hz = in_path_xo_hz if an.in_path_sub else None
        return an
    pos = D.load_session(session_dir, MAINS + (SUB,), centre, centre_weight, names=positions, cal=cal)
    routes = pos[0].meta.get("cfg", {}).get("routes", {}).get(SUB)
    if routes:
        measured_sub_outputs = tuple(sorted(r[1] for r in routes)) if isinstance(routes[0], list) else (routes[1],)
    else:
        measured_sub_outputs = sub_outputs or (0,)
    if sub_outputs is None:
        sub_outputs = measured_sub_outputs
    if len(measured_sub_outputs) == 2:
        # The dual-input take sent the same signal to both equivalent inputs.
        # Each exported path drives one input, so use the response of one here.
        for q in pos:
            q.ir[SUB] *= 0.5
    f = D.grid()
    w = np.array([q.weight for q in pos])
    jobs = [(q.ir[ch], q.arrival[ch]) for ch in MAINS for q in pos] + \
        [(q.ir[SUB], q.arrival[ch]) for ch in MAINS for q in pos]
    out = D.fdw_many(jobs, f, accelerator=accelerator)
    n = len(pos)
    Hm = {ch: np.array(out[i * n:(i + 1) * n]) for i, ch in enumerate(MAINS)}
    Hs = {ch: np.array(out[(len(MAINS) + i) * n:(len(MAINS) + i + 1) * n]) for i, ch in enumerate(MAINS)}
    power = {ch: D.average(Hm[ch], w) for ch in MAINS}
    power[SUB] = D.average(Hs["L"], w)
    r = {ch: D.response_db(f, power[ch], p) for ch in power}
    off = D.target_offset(f, [r[ch] for ch in MAINS], p)
    t = D.target_db(f, p) + off
    f_lo = D.usable_low(f, power[SUB], t, replace(p, lo_ref_band=p3.sub_lo_ref_band))
    follower = ""
    if routes:
        r0 = routes[0] if isinstance(routes[0], list) else routes
        follower = str(r0[0])
    an = Analysis3(f, pos, w, Hm, Hs, power, r, t, off, f_lo, follower, accelerator, sub_outputs,
                   tuple(main_outputs))
    an.session_dir = session_dir
    an.centre = centre
    an.cal_id = D.cal_id(cal)
    return an


def _analyse_nosub(session_dir, p, centre, centre_weight, positions=None, cal=None, accelerator=None):
    """The mains alone, each a full-range speaker; the low limit is the lower of theirs."""
    pos = D.load_session(session_dir, MAINS, centre, centre_weight, names=positions, cal=cal)
    f = D.grid()
    w = np.array([q.weight for q in pos])
    out = D.fdw_many([(q.ir[ch], q.arrival[ch]) for ch in MAINS for q in pos], f, accelerator=accelerator)
    n = len(pos)
    Hm = {ch: np.array(out[i * n:(i + 1) * n]) for i, ch in enumerate(MAINS)}
    power = {ch: D.average(Hm[ch], w) for ch in MAINS}
    r = {ch: D.response_db(f, power[ch], p) for ch in power}
    off = D.target_offset(f, [r[ch] for ch in MAINS], p)
    t = D.target_db(f, p) + off
    f_lo = min(D.usable_low(f, power[ch], t, p) for ch in MAINS)
    an = Analysis3(f, pos, w, Hm, None, power, r, t, off, f_lo, "", accelerator)
    an.session_dir = session_dir
    an.centre = centre
    an.cal_id = D.cal_id(cal)
    return an


def fade_in(f, fc, p3):
    """0 below fc, 1 from fc * 2^xo_fade_oct: the common correction -> per channel (fc None,
    no sub: per channel everywhere)."""
    if fc is None:
        return np.ones(len(f))
    return D.xfade(f, fc, fc * 2 ** p3.xo_fade_oct)


def combined_ir(q, ch, firs, delay, *, sub_outputs=(0, 1), main_outputs=(0, 1)):
    """Channel ch's combined IR at position q: main through F_ii plus the sub through F_Si
    (both shifted back by the bulk delay, so time zero stays the run's). firs None: the
    system with no calibration (each wired follower output passes its input to the sub).
    Without a sub (no S IR, no F_Si) the main's path alone."""
    if firs is None:
        # Uncalibrated, follower output c plays master channel c's signal, so the sub sums
        # with the main measured on that channel.
        wired = main_outputs[MAINS.index(ch)] in sub_outputs
        return q.ir[ch] + q.ir[SUB] if SUB in q.ir and wired else q.ir[ch]
    y = D.apply(q.ir[ch], firs[ch + ch], delay)
    if SUB + ch in firs:
        y = y + D.apply(q.ir[SUB], firs[SUB + ch], delay)
    o = "R" if ch == "L" else "L"
    if o + ch in firs:      # --bass-opt-cross: the other main plays this channel's bass too
        y = y + D.apply(q.ir[o], firs[o + ch], delay)
    return y


def combined_spectra(an, firs, p):
    """Per channel the combined FDW spectra [pos, f] (time zero: the main's arrival), and
    the L+R sum's (mono content; the earlier arrival)."""
    Dn = int(round(p.delay_ms * FS / 1e3))
    Y, irs = {}, {}
    for ch in MAINS:
        irs[ch] = [combined_ir(q, ch, firs, Dn, sub_outputs=an.sub_outputs,
                               main_outputs=getattr(an, "main_outputs", (0, 1))) for q in an.positions]
    jobs = [(y, q.arrival[ch]) for ch in MAINS for y, q in zip(irs[ch], an.positions)] + \
        [(irs["L"][k] + irs["R"][k], min(q.arrival["L"], q.arrival["R"])) for k, q in enumerate(an.positions)]
    out = D.fdw_many(jobs, an.f, accelerator=an.accelerator)
    n = len(an.positions)
    for i, ch in enumerate(MAINS):
        Y[ch] = np.array(out[i * n:(i + 1) * n])
    M = np.array(out[len(MAINS) * n:])
    return Y, M


def combined_correction(an, Y, M, p, fc, p3):
    """Per channel the correction (dB) of the combined response toward the target.

    Below the crossover one correction for both channels, from the combined responses of
    both (power average over channels and positions): there that is the sub's response, so
    the bass stays mono (F_SL = F_SR) and L/R differences in it, the room's, are left alone.
    From fc * 2^xo_fade_oct up, each channel's own. Each design response's bass is blended
    with the L+R sum's (mono_weight), as one device. The low limit is the sub's. fc None
    (no sub): each channel's own at every frequency. Returns ({channel: dB}, the common
    one, {channel: design response})."""
    f = an.f
    r = {ch: D.response_db(f, D.average(Y[ch], an.weights), p) for ch in MAINS}
    both = D.response_db(f, 0.5 * sum(D.average(Y[ch], an.weights) for ch in MAINS), p)
    mono = D.response_db(f, D.average(M, an.weights), p) - 20 * np.log10(2)
    if p.mono_weight:
        x = p.mono_weight * (1 - D.xfade(f, *p.bass_hi))
        r = {ch: (1 - x) * r[ch] + x * mono for ch in MAINS}
        both = (1 - x) * both + x * mono
    g_common = D.correction_db(f, both, an.t_db, an.f_lo, p)
    x = fade_in(f, fc, p3)
    K = {ch: g_common * (1 - x) + D.correction_db(f, r[ch], an.t_db, an.f_lo, p) * x for ch in MAINS}
    return K, g_common, r


def common_gd(an, Y, p):
    """The excess group delay common to both channels' combined responses over positions
    (both channels' positions pooled: one all-pass for every filter). Returns (gd, coh)."""
    spec = np.concatenate([Y[ch] for ch in MAINS])
    w = np.concatenate([an.weights for _ in MAINS])
    _, mean, coh = D.excess_phase(an.f, spec, w, f_lo=an.f_lo * 0.8)
    return D.excess_gd(an.f, mean, coh, p), coh


def build(f, g_db, p, gd=None, delay_samples=None, sign=1.0, xo=None, fs=FS, modal=None, shape=None):
    """`design.build_fir` with a (fractional) delay of its own, a sign and a crossover
    section: xo = (fc, high-pass?, order), the analytic Linkwitz-Riley response on the FFT
    bins (exact, so the high-pass and low-pass stay complementary; a magnitude-only
    construction would put a floor's phase into them). modal: pole-zero sections
    [(f0, sigma_old, sigma_new)] (`modal.response`, exact on the bins, minimum phase)."""
    nfft = p.nfft
    fl = np.fft.rfftfreq(nfft, 1 / fs)
    H = D.minphase_spectrum(D.interp_logmag(f, g_db, fl, 0.0), nfft)
    if xo is not None:
        H = H * lr_response(fl, *xo)
    if modal:
        from . import modal as MO
        H = H * MO.response(fl, modal, fs)
    if shape is not None:   # a path's own response (bassopt.shapes: fl -> complex)
        H = H * shape(fl)
    if gd is not None:
        g = np.interp(fl, f, gd, left=gd[0], right=0.0)
        # Chords between points on the 1/f cap lie above it.
        g = np.maximum(g, -D.advance_limit(fl, p))
        H = H * np.exp(1j * D.allpass_phase(fl, g))
    Dn = p.delay_ms * fs / 1e3 if delay_samples is None else float(delay_samples)
    D.check_taps(p, Dn / fs * 1e3 - p.delay_ms)
    H = sign * H * np.exp(-2j * np.pi * fl * Dn / fs)
    h = np.fft.irfft(H, nfft)[: p.taps].copy()
    win = np.ones(p.taps)
    k = int(Dn) // 4
    if k > 1:
        win[:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    k = p.taps // 10
    win[-k:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
    h = h * win
    if not np.any(H):       # a silent path (e.g. an unused cross term)
        return h
    D.check_realised(h, H, fl, nfft)
    return h


SUBSONIC_HZ = 20.0         # the bundle check's subsonic band: the level step adds nothing below it
ENGINE_BOOST_DB = D.BUNDLE_BOOST_CAP_DB


SUB_LEVEL_GUARD_BINS = 1    # FIR bins (fs / taps) between SUBSONIC_HZ and where the step starts
SUB_LEVEL_RAMP_BINS = 3     # and the narrowest rise to the full step (FIR bins)
SUB_LEVEL_MIN_OCT = 0.5     # the narrowest fit band (octaves) the automatic step is found on
REALISED_MARGIN_DB = 0.2    # the built sub filters' peak stays this far under ENGINE_BOOST_DB


def sub_level_band(f_lo, taps, fs=FS):
    """Where the sub's level step starts and where it is in full (Hz): it starts
    SUB_LEVEL_GUARD_BINS FIR bins above SUBSONIC_HZ and rises over at least
    SUB_LEVEL_RAMP_BINS more, so the window's smearing of a shorter filter (8192 taps:
    5.9 Hz a bin) carries none of it below 20 Hz (a realised rise there of 0.15 dB with the
    step from 20 to 28 Hz, under 0.01 dB so); in full from the sub's low limit, and no lower
    than half an octave above 20 Hz (28 Hz: 21.5 to 28 Hz with the default 32768 taps)."""
    b = fs / taps
    a = SUBSONIC_HZ + SUB_LEVEL_GUARD_BINS * b
    return a, max(f_lo, SUBSONIC_HZ * 2 ** 0.5, a + SUB_LEVEL_RAMP_BINS * b)


def sub_level_shape(f, f_lo, taps):
    """Where the sub's level step applies (0..1 on f): none up to sub_level_band's start,
    all of it from its full point, so the step lifts the sub's band and adds no gain below
    20 Hz."""
    return D.xfade(f, *sub_level_band(f_lo, taps))


def sub_level_response(f_out, db, f_lo, p, fs=FS):
    """The level step as the sub's filters carry it (complex on f_out, Hz): the shape's dB at
    db, minimum phase, as `build` makes it (the step's phase lead near the crossover
    included: about 10 degrees at 60 Hz for +6 dB)."""
    if not db:
        return np.ones(len(f_out), complex)
    fl = np.fft.rfftfreq(p.nfft, 1 / fs)
    H = D.minphase_spectrum(db * sub_level_shape(fl, f_lo, p.taps), p.nfft)
    return np.interp(f_out, fl, H.real) + 1j * np.interp(f_out, fl, H.imag)


def sub_level(an, p, p3, fc, xm, xs, al, log=None, at_db=None):
    """The sub's level step (dB). With the mains high-passed at the crossover the bass below
    it is the sub's alone, at the level it was wired to play with full-range mains: often
    well under the target, more than the boost cap can fill. The step lifts the sub's paths
    (from sub_level_shape on) before the correction, which then cuts the peaks and fills the
    broad dips as usual. Found from the data: the step (0 to sub_level_max, to 0.05 dB) that
    puts the median, over both channels and from where the boost cap and the step both apply
    in full (f_lo x 2^(2/3), at least sub_level_band's full point) to fc, of the response with the
    crossover and alignment (1/6 octave, power average over the positions) on the target:
    half of that band above it (the correction cuts those parts to it), half under (it fills
    the broad dips). A median of the corrected response cannot serve: the correction cuts
    everything above the target, so that median stays under it at any step. p3.sub_level a
    number: that step. Never more than leaves the sub's filters under the engine's boost cap
    (ENGINE_BOOST_DB - peak_cap). A fit band narrower than SUB_LEVEL_MIN_OCT (a sub with a
    high low limit under a low crossover) gives no level match: no automatic step (a given
    one stands) and no medians. Returns {"db", "auto_db" (the step found before the cap;
    None when given or not reached), "cap_db", "given", "band_hz", "fit" (False: the band
    too narrow), "note" (why, or None), "median_before_db" and "median_after_db" (the
    response re the target, median over the band, without and with the step; None without a
    fit), "corrected_before_db" and "corrected_after_db" (the same after the correction)}.
    at_db: the step the design backed off to (its built filters peaked over the engine's
    cap): that step in "db", the one chosen in "chosen_db", the medians after at it."""
    key = (fc, repr(sorted(asdict(p).items())), p3.sub_level, p3.sub_level_max, p3.xo_order, p3.xo_fade_oct,
           float(al["tau_s"]), int(al["sign"]))
    memo = an.__dict__.setdefault("_sub_level_memo", {})
    if key not in memo:
        memo[key] = _sub_level(an, p, p3, fc, xm, xs, al, log)
    out, median_dev = memo[key]
    if at_db is None:
        return out
    out = {**out, "db": round(float(at_db), 2), "chosen_db": out["db"]}
    if out["fit"]:
        out["median_after_db"] = round(median_dev(at_db), 2)
        out["corrected_after_db"] = round(median_dev(at_db, True), 2)
    return out


def _sub_level(an, p, p3, fc, xm, xs, al, log):
    """sub_level, not memoised: (its result, the median model: (step dB, corrected?) -> dB)."""
    f = an.f
    zero = np.zeros(len(f))
    hard = ENGINE_BOOST_DB - p.peak_cap
    cap = min(float(p3.sub_level_max), hard)
    f_a = max(an.f_lo * 2 ** (2 / 3), sub_level_band(an.f_lo, p.taps)[1])   # the full boost cap and the full step
    band = (f >= f_a) & (f <= fc)
    Ds = p.delay_ms * FS / 1e3 + al["tau_s"] * FS
    silent = np.zeros(p.taps)
    main = {ch + ch: build(f, zero, p, xo=xm) for ch in MAINS}
    sub = {SUB + ch: build(f, zero, p, delay_samples=Ds, sign=al["sign"], xo=xs) for ch in MAINS}
    Ym, Mm = combined_spectra(an, {**main, **{SUB + ch: silent for ch in MAINS}}, p)
    Ys, Ms = combined_spectra(an, {**sub, **{ch + ch: silent for ch in MAINS}}, p)

    def median_dev(db, corrected=False):
        g = sub_level_response(f, db, an.f_lo, p)
        Y = {ch: Ym[ch] + Ys[ch] * g for ch in MAINS}
        K = combined_correction(an, Y, Mm + Ms * g, p, fc, p3)[0] if corrected else {ch: zero for ch in MAINS}
        dev = [D.pdb(D.smooth_log(f, D.average(Y[ch], an.weights) * 10 ** (K[ch] / 10), 1 / 6))[band]
               - an.t_db[band] for ch in MAINS]
        return float(np.median(np.concatenate(dev)))

    width = float(np.log2(fc / f_a)) if fc > f_a else 0.0
    fit = width >= SUB_LEVEL_MIN_OCT and int(band.sum()) >= 3
    out = {"cap_db": round(cap, 2), "band_hz": [round(float(f_a), 1), float(fc)],
           "given": p3.sub_level is not None, "auto_db": None, "fit": fit, "note": None}
    if not fit:
        out["note"] = (f"the fit band {f_a:.0f}-{fc:g} Hz (2/3 octave above the sub's low limit to the crossover) "
                       f"is under {SUB_LEVEL_MIN_OCT:g} octave: no level match")
    if p3.sub_level is not None:
        db = float(np.clip(p3.sub_level, -hard, hard))
        if db != p3.sub_level and log:
            log(f"  sub level: {p3.sub_level:+g} dB given, held at {db:+g} dB (the engine's {ENGINE_BOOST_DB:g} dB "
                f"boost cap less the {p.peak_cap:g} dB filter peak)")
    elif not fit:
        db = 0.0
    else:
        top = max(hard, cap)
        if median_dev(0.0) >= 0.0:
            db = 0.0
        elif median_dev(top) < 0.0:
            db = None
        else:               # the median rises with the step: bisect the crossing
            lo, hi = 0.0, top
            while hi - lo > 0.05:
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if median_dev(mid) >= 0.0 else (mid, hi)
            db = hi
        out["auto_db"] = None if db is None else round(db, 2)
        db = cap if db is None else min(db, cap)
    out["db"] = round(float(db), 2)
    for k, x, c in (("median_before_db", 0.0, False), ("median_after_db", db, False),
                    ("corrected_before_db", 0.0, True), ("corrected_after_db", db, True)):
        out[k] = round(median_dev(x, c), 2) if fit else None
    if log and not fit:
        log(f"  sub level: {out['db']:+.2f} dB ({'given' if out['given'] else 'no automatic step'}); {out['note']}")
    elif log:
        how = ("given" if out["given"] else
               "found" if out["auto_db"] is not None and out["auto_db"] <= cap else
               f"capped at {cap:g} dB, " + (f"{out['auto_db']:+.2f} dB found" if out["auto_db"] is not None
                                           else f"not reached by {max(hard, cap):g} dB"))
        log(f"  sub level: {out['db']:+.2f} dB ({how}); bass {out['band_hz'][0]:.0f}-{fc:g} Hz re the target, median "
            f"{out['median_before_db']:+.2f} -> {out['median_after_db']:+.2f} dB "
            f"(corrected {out['corrected_before_db']:+.2f} -> {out['corrected_after_db']:+.2f} dB)")
    return out, median_dev


def stage1(an, p, p3, fc):
    """The crossover and the alignment: (main gain dB, sub gain dB, alignment). The
    correction that follows multiplies both of a channel's paths, so it leaves the
    alignment as it is. The sub level step (sub_level) comes after it and is not in it:
    its phase lead at the crossover (minimum phase, about 10 degrees at 60 Hz for +6 dB)
    is left to the alignment found without it."""
    f = an.f
    xm, xs = (fc, True, p3.xo_order), (fc, False, p3.xo_order)
    Pm, Ps = lr_response(f, *xm), lr_response(f, *xs)
    # the sub may move earlier than the bulk delay by at most what leaves room for the
    # mixed-phase advance (adv_max_ms) and 3 ms more
    lo = max(p3.tau_range_ms[0], -(p.delay_ms - p.adv_max_ms - 3.0))
    taus = np.arange(lo, p3.tau_range_ms[1] + 1e-9, p3.tau_step_ms) * 1e-3
    p3k = asdict(replace(p3, bass_opt=False, bass_opt_cross=False))
    for k in ("sub_level", "sub_level_max"):   # the level step comes after the alignment
        p3k.pop(k)
    key = cache_key(an, {"kind": "align", "fc": fc, "p3": p3k,
                         "delay_ms": p.delay_ms,
                         "adv_max_ms": p.adv_max_ms})
    al = cache_get(an, key)
    if al is not None and "curves" in al:
        al["curves"] = {int(k): tuple(np.asarray(x) for x in v) for k, v in al["curves"].items()}
    if al is None:
        al = align(f, {ch: an.Hm[ch] * Pm for ch in MAINS}, {ch: an.Hs[ch] * Ps for ch in MAINS},
                   an.weights, fc, p3, taus)
        cache_put(an, key, al)
    return xm, xs, al


# Use the IR and timing actually loaded for each position, including calibration.
def _data_fingerprint(an):
    return [[q.name, q.pre, q.arrival,
             {ch: hashlib.sha256(np.ascontiguousarray(ir)).hexdigest() for ch, ir in q.ir.items()}]
            for q in an.positions]


def cache_key(an, extra):
    # The crossover search also depends on the alignment score.
    blob = json.dumps({"alignment_version": 3, "data": _data_fingerprint(an), "weights": [float(w) for w in an.weights],
                       "centre": an.centre, **extra}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _cache_file(an, key):
    return os.path.join(an.session_dir, ".cache", key + ".json")


def cache_get(an, key):
    try:
        with open(_cache_file(an, key)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def cache_put(an, key, value):
    path = _cache_file(an, key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(value, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))


def direct_db(an, cycles):
    """Each main's direct sound (dB on an.f), power-averaged over the positions: a
    frequency-dependent window of `cycles` periods (at least 1 ms) from its arrival."""
    W = np.clip(cycles / an.f, 1e-3, 0.6) * FS
    NP = np.clip(1.0 / an.f, 1e-3, 30e-3) * FS
    out = {}
    for ch in MAINS:
        H = D.fdw_many([(q.ir[ch], q.arrival[ch]) for q in an.positions], an.f, W=W, NP=NP,
                       accelerator=an.accelerator)
        out[ch] = 10 * np.log10(np.maximum(D.average(np.array(H), an.weights), 1e-30))
    return out


def listener_balance(f, K, path, weight=None):
    """The listener's own L/R offsets (their hearing, not the room), applied on top of the
    room correction. File: {"bands": [{"lo": Hz, "hi": Hz, "db": x}, ...]}; db > 0 moves
    the image left (the right channel is cut by db), db < 0 moves it right (the left is
    cut). Bands crossfade over half an octave at each edge; cuts only. weight (0..1 on f):
    how much of the offset applies there (with a sub: none below the crossover, where the
    bass is mono and an L/R offset only lowers one channel's level). The weight keeps the
    magnitudes equal below the crossover, not the phases: each channel's filters are their
    own minimum-phase builds, so an offset above the crossover leaves a phase difference
    below it (a broad 3 dB offset, crossover 100 Hz: about 10 degrees at 80 Hz and 14 at
    95 Hz, under 0.1 dB off the mono sum). Accepted: common phase below the crossover would
    need the two channels' corrections built as one."""
    with open(path) as fh:
        bands = json.load(fh)["bands"]
    shift = np.zeros(len(f))
    for b in bands:
        lo, hi, db = float(b["lo"]), float(b["hi"]), float(b["db"])
        w = D.xfade(f, lo * 2 ** -0.25, lo * 2 ** 0.25) * (1 - D.xfade(f, hi * 2 ** -0.25, hi * 2 ** 0.25))
        shift = shift + db * w
    if weight is not None:
        shift = shift * weight
    print("  listener balance: " + ", ".join(f"{b['lo']:g}-{b['hi']:g} Hz {b['db']:+g} dB" for b in bands),
          file=sys.stderr)
    return {"L": K["L"] - np.maximum(-shift, 0.0), "R": K["R"] - np.maximum(shift, 0.0)}


def direct_db_at(f, path, cycles, *, accelerator=None):
    """The direct sound (dB on f) of each main at one measured spot (an npz with ir_L, ir_R),
    the listener's seat: the same window as `direct_db`."""
    z = np.load(path)
    W = np.clip(cycles / f, 1e-3, 0.6) * FS
    NP = np.clip(1.0 / f, 1e-3, 30e-3) * FS
    out = {}
    for ch in MAINS:
        ir = np.asarray(z[f"ir_{ch}"], float)
        H = D.fdw_many([(ir, float(np.argmax(np.abs(ir))))], f, W=W, NP=NP,
                       accelerator=accelerator)[0]
        out[ch] = 10 * np.log10(np.maximum(np.abs(H) ** 2, 1e-30))
    return out


def ring_limit(f, rc, room, p, log=None):
    """The ring cuts (channel -> dB >= 0 on f) held at the floor: never more than
    ring_floor_db under the target, given the corrected response re the target (`room`,
    channel -> dB). Without modal eq the floor follows the unsmoothed response (a narrow
    hole keeps its floor). With modal eq the floor follows the response smoothed over
    ring_floor_oct and the held cut is smoothed over ring_smooth_oct: the floor clamp next
    to a mode the correction has already cut otherwise leaves a step narrower than the mode
    (2 dB over 1/30 octave), and the filter rings there longer than the mode it cuts. That
    floor is soft: smoothing the held cut spreads it a little past where the smoothed floor
    allows none (beside a sharp 8 dB change in the response, about half a dB). A pointwise
    clamp after the smoothing would bring the narrow step back."""
    out = dict(rc)
    if p.ring_floor_db is None or p.ring_floor_db < 0:
        return out
    smooth = bool(p.modal_eq)
    for ch in rc:
        r = D.smooth_log(f, room[ch], p.ring_floor_oct) if smooth and p.ring_floor_oct else room[ch]
        lim = np.maximum(r + p.ring_floor_db, 0.0)
        held = np.minimum(rc[ch], lim)
        taken = rc[ch] - held
        if log and taken.max() > 0.5:
            i = int(np.argmax(taken))
            log(f"  ring cut {ch}: held at the floor, up to {taken[i]:.1f} dB less at {f[i]:.0f} Hz")
        if smooth and p.ring_smooth_oct:
            held = np.maximum(D.smooth_log(f, held, p.ring_smooth_oct), 0.0)
        out[ch] = held
    return out


def apply_lr_delay(firs, lr_delay):
    out = {}
    for k, h in firs.items():
        delay = lr_delay[k[1]]
        if delay:
            n = 2 * len(h)
            H = np.fft.rfft(h, n) * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * delay)
            h = np.fft.irfft(H, n)[:len(h)]
        out[k] = h
    return out


def modal_accept(an, p, firs, firs_without, msec, oct_w, fs=FS):
    """Each channel's modal sections judged on the final filters: the channel's predicted
    decay at each section's mode (narrow-band T20, noise-truncated, median over the
    positions) with its sections against the same filters without them. A section is kept
    only where it shortens that channel's decay. Returns ({ch: kept sections}, rows)."""
    from . import modal
    Dn = int(round(p.delay_ms * fs / 1e3))
    pool = modal._pool()
    keep, rows = {}, []
    for ch in MAINS:
        keep[ch] = []
        if not msec[ch]:
            continue
        arr = [q.arrival[ch] for q in an.positions]
        st = {name: list(pool.map(lambda q, fi=fi: combined_ir(q, ch, fi, Dn), an.positions))
              for name, fi in (("with", firs), ("without", firs_without))}
        for sec in msec[ch]:
            f0 = float(sec[0])
            t = {name: modal.t20_median(irs, arr, f0, oct_w, fs, pool) for name, irs in st.items()}
            ok = not (np.isfinite(t["with"]) and np.isfinite(t["without"]) and t["with"] >= t["without"])
            if ok:
                keep[ch].append(sec)
            rows.append({"channel": ch, "f": round(f0, 2), "t20_without": None if not np.isfinite(t["without"]) else round(t["without"], 3),
                         "t20_with": None if not np.isfinite(t["with"]) else round(t["with"], 3), "kept": ok})
            print(f"  modal eq {ch} {f0:.1f} Hz on the final filters: T20 {t['without']:.3f} s without, "
                  f"{t['with']:.3f} s with -> {'kept' if ok else 'dropped (no shorter)'}", file=sys.stderr)
    return keep, rows


def design(an, p, p3, fc, variants, bass_opt=None, _modal=None, _sub_db=None):
    """The filters for each variant at crossover fc: {variant: {"firs": {"LL", "RR", "SL",
    "SR"} -> FIR, "g_db", "gd"}}, plus what the design rests on (no sub: "LL", "RR" only,
    fc ignored). bass_opt: the low-band
    paths (bassopt), given; with p3.bass_opt and none given, bassopt searches and checks them
    (calling this again with each). _modal: (sections, info) given (after the acceptance on
    the final filters dropped some: modal_accept), in place of modal.plan. _sub_db: the sub
    level step backed off to (the built sub filters of some variant peaked within
    REALISED_MARGIN_DB of the engine's boost cap: the FIR's window can overshoot the curve it
    is built from), in place of sub_level's."""
    if p3.bass_opt and bass_opt is None:
        from . import bassopt
        return bassopt.design_checked(an, p, p3, fc, variants, design)
    f = an.f
    has_sub = an.Hs is not None
    zero = np.zeros(len(f))
    Dn = p.delay_ms * FS / 1e3
    lvl, lvc = None, zero   # the sub's level step: its info, dB on f
    if has_sub:
        xm, xs, al = stage1(an, p, p3, fc)
        Ds = Dn + al["tau_s"] * FS
        lvl = sub_level(an, p, p3, fc, xm, xs, al, log=lambda m: print(m, file=sys.stderr), at_db=_sub_db)
        lvc = lvl["db"] * sub_level_shape(f, an.f_lo, p.taps)
    else:                   # each main full range: no crossover, no sub alignment
        fc, xm, xs, al, Ds = None, None, None, None, None

    def sub_g(k, g, sub_curve=lvc):
        return g + sub_curve if k[0] == SUB else g
    shp, bo = None, None
    if p3.bass_opt:         # joint low-band paths in place of the crossover + alignment
        from . import bassopt
        bo = bass_opt
        shp = bo.setdefault("shapes_paths", bo["shapes"])   # as found (bo["shapes"]: + the ear step)
        pre = {k: build(f, sub_g(k, zero), p, shape=shp[k]) for k in shp}
    elif has_sub:
        pre = {ch + ch: build(f, zero, p, xo=xm) for ch in MAINS}
        pre.update({SUB + ch: build(f, lvc, p, delay_samples=Ds, sign=al["sign"], xo=xs) for ch in MAINS})
    else:
        pre = {ch + ch: build(f, zero, p) for ch in MAINS}
    msec, modal_info = {ch: [] for ch in MAINS}, None
    if p.modal_eq:   # modal sections first; the correction below then works on what they leave
        from . import modal
        mp = modal.ModalParams(band=tuple(p.modal_band), t60=p.modal_t60, max_cut_db=p.modal_max_cut)
        irs = {ch: [combined_ir(q, ch, pre, int(round(Dn))) for q in an.positions] for ch in MAINS}
        arr = {ch: [q.arrival[ch] for q in an.positions] for ch in MAINS}
        if _modal is not None:
            msec, modal_info = _modal
        else:
            msec, modal_info = modal.plan(irs, arr, an.weights, mp, fc * 2 ** p3.xo_fade_oct if has_sub else 0.0,
                                          log=lambda m: print(m, file=sys.stderr))
        if shp:
            pre = {k: build(f, sub_g(k, zero), p, shape=shp[k], modal=msec[k[1]]) for k in shp}
        elif not has_sub:
            pre = {ch + ch: build(f, zero, p, modal=msec[ch]) for ch in MAINS}
        else:
            pre = {ch + ch: build(f, zero, p, xo=xm, modal=msec[ch]) for ch in MAINS}
            pre.update({SUB + ch: build(f, lvc, p, delay_samples=Ds, sign=al["sign"], xo=xs, modal=msec[ch])
                        for ch in MAINS})
    Y, M = combined_spectra(an, pre, p)
    K, g_common, r_comb = combined_correction(an, Y, M, p, fc, p3)
    dip = None
    if not has_sub:
        if p.balance:       # bass L/R match (cut the louder channel), as one device
            K = D.balance_bass(f, r_comb, K, an.f_lo, p)
        from . import xocheck
        dip = xocheck.detect_dip(f, an.Hm, an.weights, in_path=an.in_path_sub, crossover_hz=an.in_path_xo_hz)
        if dip["fired"]:
            print("  warning: " + xocheck.warning_text(dip), file=sys.stderr)
    d_all, w_all = np.zeros(len(f)), np.zeros(len(f))
    xh = D.xfade(f, p.hf_balance_from * 2 ** (-1 / 3), p.hf_balance_from) if p.hf_balance_from else np.zeros(len(f))
    if p.hf_balance_from:   # treble L/R match on the steady state
        d = D.smooth_log(f, (r_comb["L"] + K["L"]) - (r_comb["R"] + K["R"]), 1 / 3)
        top = D.xfade(f, *p.hf_top)
        d_all += xh * (d * (1 - top) + float(np.interp(p.hf_top[0], f, d)) * top)
        w_all += xh
    if p.direct_balance:    # L/R match on the direct sound (where the image comes from)
        lo, hi = p.direct_balance
        g = (direct_db_at(an.f, p.balance_at, p.direct_cycles, accelerator=an.accelerator)
             if p.balance_at else direct_db(an, p.direct_cycles))
        d = D.smooth_log(f, (g["L"] + K["L"]) - (g["R"] + K["R"]), 1 / 2)
        xd = D.xfade(f, lo * 2 ** (-1 / 2), lo)
        xd = xd * (1 - xh) if p.hf_balance_from else xd * (1 - D.xfade(f, hi, hi * 2 ** (1 / 3)))
        d_all += xd * d
        w_all += xd
    if w_all.any():         # the louder channel cut (cuts only)
        K = {"L": K["L"] - np.maximum(d_all, 0), "R": K["R"] - np.maximum(-d_all, 0)}
    if p.lr_equal_from:     # the speakers keep their own relative level: no broad L/R cut
        d = D.smooth_log(f, K["L"] - K["R"], p.lr_equal_oct) if p.lr_equal_oct else K["L"] - K["R"]
        x = D.xfade(f, p.lr_equal_from * 2 ** (-1 / 2), p.lr_equal_from) * (1 - p.lr_keep)
        K = {"L": np.minimum(K["L"] - x * d / 2, p.peak_cap), "R": np.minimum(K["R"] + x * d / 2, p.peak_cap)}
    ring_found, rc = [], None
    if p.ring_cut_db:
        from . import ringing
        irs = {ch: [combined_ir(q, ch, pre, int(round(Dn))) for q in an.positions] for ch in MAINS}
        arr = {ch: [q.arrival[ch] for q in an.positions] for ch in MAINS}
        rc, ring_found = ringing.cuts(f, irs, arr, an.weights, cap_db=p.ring_cut_db,
                                      modal="modal" in p.ring_methods and not p.modal_eq, tail="tail" in p.ring_methods, tail_frac=p.ring_tail_frac,
                                      smooth=D.smooth_log, log=lambda m: print(m, file=sys.stderr))
        rc = ring_limit(f, rc, {ch: r_comb[ch] + K[ch] - an.t_db for ch in MAINS}, p,
                        log=lambda m: print(m, file=sys.stderr))
        K = {ch: K[ch] - rc[ch] for ch in MAINS}
    if p.ear_balance:
        from . import ringing
        pi = [(combined_ir(q, "L", pre, int(round(Dn))), combined_ir(q, "R", pre, int(round(Dn)))) for q in an.positions]
        dts = [(q.arrival["R"] - q.arrival["L"]) / FS * 1e3 for q in an.positions]
        ec, einfo = ringing.ear_balance(f, pi, dts, K, band=p.ear_balance, smooth=D.smooth_log)
        print(f"  ear balance: positions per side {einfo['groups']}", file=sys.stderr)
        if "f" in einfo:
            for c in (100, 125, 160, 200, 250, 315, 400):
                i = int(np.argmin(np.abs(einfo["f"] - c)))
                print(f"    {c} Hz: right ear {einfo['before'][i]:+.1f} dB re left -> R path {einfo['gain'][i]:+.1f} dB", file=sys.stderr)
        K = {ch: K[ch] - ec[ch] for ch in MAINS}
    if p.listener:          # with a sub, above the crossover only unless listener_bass (fade_in: 1 everywhere without one)
        K = listener_balance(f, K, p.listener, weight=None if p3.listener_bass else fade_in(f, fc, p3))
    for ch, fn, cut, w in p.notches:   # a bell cut (FWHM w octaves) on one channel
        K = dict(K)
        K[ch] = K[ch] - abs(cut) * np.exp(-0.5 * (np.log2(f / fn) / (w / 2.3548)) ** 2)
    if p.lr_trim_db:
        K = {"L": K["L"] - max(-p.lr_trim_db, 0.0), "R": K["R"] - max(p.lr_trim_db, 0.0)}
    # The offsets after ring-cut generation are additive. Recover the same
    # correction with only the ring cuts removed before any nonlinear clamping.
    ring_free = {ch: K[ch] + rc[ch] for ch in MAINS} if rc is not None else None
    if dip and dip["band_hz"]:   # a suspected cancellation near a declared hardware crossover
        K = xocheck.no_boost(f, K, dip)
        if ring_free is not None:
            ring_free = xocheck.no_boost(f, ring_free, dip)
    lr_delay = {ch: 0.0 for ch in MAINS}
    if p.align_lr:          # the precedence effect: the earlier speaker at the listening spot pulls the image
        names = [x.name for x in an.positions]
        c = names.index(an.centre) if getattr(an, "centre", None) in names else int(np.argmax(an.weights))
        q = an.positions[c]
        dt = q.arrival["R"] - q.arrival["L"]          # samples; < 0: R arrives first
        if p.align_lr_ms:
            dt = p.align_lr_ms * FS / 1e3
        cap = 0.5e-3 * FS   # the delay is applied after the bass design: kept small, so the
        dt = float(np.clip(dt, -cap, cap))   # mono bass sum moves < 0.2 dB below 200 Hz
        lr_delay = {"L": max(dt, 0.0), "R": max(-dt, 0.0)}
        print(f"  L/R alignment at {'the seat (given)' if p.align_lr_ms else q.name}: R arrives {dt / FS * 1e3:+.3f} ms re L -> delay "
              f"{'R' if dt < 0 else 'L'} by {abs(dt) / FS * 1e3:.3f} ms", file=sys.stderr)
    gd, coh = common_gd(an, Y, p)
    gdc, _, _ = D.gd_correction(f, gd, coh, an.f_lo, p)
    if shp:                 # each filter (correction x path) under peak_cap; mono even at the ears
        K = bassopt.clamp(f, K, shp, p)
        if ring_free is not None:
            ring_free = bassopt.clamp(f, ring_free, shp, p)
        shp, bo["ear"] = bassopt.ear_phase(an, p, pre, K, shp, lr_delay=lr_delay)
        K = bassopt.clamp(f, K, shp, p)        # the ear step's bell too
        if ring_free is not None:
            ring_free = bassopt.clamp(f, ring_free, shp, p)
        bo["shapes"] = shp

    def make_firs(a, ms, gains=K, sub_curve=lvc):
        if shp:
            firs = {k: build(f, sub_g(k, gains[k[1]], sub_curve), p, a, shape=shp[k], modal=ms[k[1]]) for k in shp}
            # a cross term (main -> other main) that came out silent is left out
            return {k: h for k, h in firs.items() if k[0] in (k[1], SUB) or np.any(h)}
        if not has_sub:
            return {ch + ch: build(f, gains[ch], p, a, modal=ms[ch]) for ch in MAINS}
        firs = {}
        for ch in MAINS:            # K <= peak_cap (correction_db), |LR| <= 1
            firs[ch + ch] = build(f, gains[ch], p, a, xo=xm, modal=ms[ch])
            firs[SUB + ch] = build(f, gains[ch] + sub_curve, p, a, delay_samples=Ds,
                                   sign=al["sign"], xo=xs, modal=ms[ch])
        return firs

    out = {}
    for v in variants:
        a = gdc if VARIANTS[v]["phase"] else None
        out[v] = {"firs": make_firs(a, msec), "gd": a}
    if p.modal_eq and modal_info is not None and any(msec.values()):
        if _modal is None:  # each channel's sections judged on the final filters
            a = out[variants[0]]["gd"]
            keep, acc = modal_accept(an, p, out[variants[0]]["firs"], make_firs(a, {ch: [] for ch in MAINS}),
                                     msec, mp.rt_oct)
            modal_info = {**modal_info, "acceptance": acc,
                          "sections": {ch: [list(map(float, x)) for x in keep[ch]] for ch in MAINS}}
            if keep != msec:        # the design again with the sections kept (the correction re-made)
                return design(an, p, p3, fc, variants, bass_opt=bass_opt, _modal=(keep, modal_info), _sub_db=_sub_db)
    if any(lr_delay.values()):
        for item in out.values():
            item["firs"] = apply_lr_delay(item["firs"], lr_delay)
    if lvl is not None and lvl["db"] > 0:    # the built sub filters under the engine's cap, every variant
        peak = max(D.fir_peak_db(h) for v in out for k, h in out[v]["firs"].items() if k[0] == SUB)
        lim = ENGINE_BOOST_DB - REALISED_MARGIN_DB
        lvl = {**lvl, "realised_peak_db": round(peak, 2)}
        if peak > lim:
            new = round(max(lvl["db"] - (peak - lim) - 0.05, 0.0), 2)
            print(f"  sub level: the sub's filters peak at {peak:+.2f} dB with {lvl['db']:+.2f} dB (over the engine's "
                  f"{ENGINE_BOOST_DB:g} dB cap less {REALISED_MARGIN_DB:g} dB): backed off to {new:+.2f} dB",
                  file=sys.stderr)
            return design(an, p, p3, fc, variants, bass_opt=bass_opt, _sub_db=new)
    def decay_reference(variant, *, include_modal):
        sections = msec if include_modal else {ch: [] for ch in MAINS}
        firs = make_firs(out[variant]["gd"], sections, K if ring_free is None else ring_free)
        return apply_lr_delay(firs, lr_delay)

    def without_sub_level(variant):
        firs = make_firs(out[variant]["gd"], msec, sub_curve=zero)
        return apply_lr_delay(firs, lr_delay)

    info = {"lr_delay": lr_delay, "ring_found": ring_found, "fc": fc, "align": al, "xm": xm, "xs": xs, "K": K, "g_common": g_common,
            "modal": modal_info, "modal_sections": msec, "Ds": Ds, "r_comb": r_comb, "gd": gd, "coh": coh, "gd_corr": gdc, "bass_opt": bo,
            "xo_dip": dip, "sub_level": lvl, "sub_level_db": lvc,
            "decay_reference": decay_reference, "without_sub_level": without_sub_level}
    return out, info


def paths(an, p, info, K=None, gd=None):
    """The design's filters rebuilt from info: with K (channel -> dB) and gd the correction,
    without them the crossover, sub alignment and sub level only (no sub: flat); no modal
    sections."""
    f = an.f
    zero = np.zeros(len(f))
    g = K if K is not None else {ch: zero for ch in MAINS}
    if info["xm"] is None:
        return {ch + ch: build(f, g[ch], p, gd) for ch in MAINS}
    xm, xs, al, Ds = info["xm"], info["xs"], info["align"], info["Ds"]
    out = {ch + ch: build(f, g[ch], p, gd, xo=xm) for ch in MAINS}
    lvc = info.get("sub_level_db")
    lvc = np.zeros(len(f)) if lvc is None else lvc
    out.update({SUB + ch: build(f, g[ch] + lvc, p, gd, delay_samples=Ds, sign=al["sign"], xo=xs) for ch in MAINS})
    return out


def predict(an, firs, p, smooth_oct=1 / 6):
    """Per channel the combined response at every position (dB, smoothed) [pos, f], the
    L+R sum's, and the common excess group delay per channel (s). firs None: no
    calibration."""
    Y, M = combined_spectra(an, firs, p)
    sm = lambda S: np.array([D.pdb(D.smooth_log(an.f, np.abs(H) ** 2, smooth_oct)) for H in S])  # noqa: E731
    xgd = {}
    for ch in MAINS:
        _, mean, coh = D.excess_phase(an.f, Y[ch], an.weights, f_lo=an.f_lo * 0.8)
        xgd[ch] = D.excess_gd(an.f, mean, coh, p)
    return {ch: sm(Y[ch]) for ch in MAINS}, sm(M), xgd


XO_BANDS = [(40, 80), (80, 160), (160, 300)]


def xo_score(an, curves, mono, ci=0):
    """What the crossover choice is judged by: each position's own deviation from the target
    (RMS over positions and band) in 40-300 Hz, averaged over L, R and the L+R sum."""
    s = [D.band_stats(an.f, curves[ch], an.t_db, an.weights, XO_BANDS, ci) for ch in MAINS]
    s.append(D.band_stats(an.f, mono, an.t_db + 20 * np.log10(2), an.weights, XO_BANDS, ci))
    return float(np.mean([b["dev_pos_db"] for x in s for b in x]))



def write_bundle(out_dir, firs, follower, label, notes, fs=FS, gain_db=0.0, *,
                 main_outputs=(0, 1), sub_outputs=(0, 1), sub_trim_ms=0.0):
    """Write the main paths and optional cross terms to the measured main outputs.
    On the follower each input drives its own output for an equivalent dual-input sub,
    or both inputs drive the one measured output for a single-jack sub."""
    from . import export
    os.makedirs(out_dir, exist_ok=True)
    for key, h in firs.items():
        export.write_wav(os.path.join(out_dir, f"F_{key}.wav"), fs, h)
    man = {"bundle_version": 1, "label": label, "design_rate_hz": int(fs),
           "devices": [
               {"role": "master", "gain_db": float(gain_db),
                "matrix": [{"in": "LR".index(k[1]), "out": main_outputs["LR".index(k[0])], "ir": f"F_{k}.wav"}
                           for k in ("LL", "RR", "LR", "RL") if k in firs]}],
           "notes": notes}
    if follower is not None:
        left, right = sub_outputs[0], sub_outputs[-1]
        man["devices"].append(
            {"role": "follower", "device": follower, "gain_db": float(gain_db), "trim_ms": float(sub_trim_ms),
             "matrix": [{"in": 0, "out": left, "ir": "F_SL.wav"},
                        {"in": 1, "out": right, "ir": "F_SR.wav"}]})
    path = os.path.join(out_dir, "bundle.json")
    with open(path, "w") as fh:
        json.dump(man, fh, indent=2)
        fh.write("\n")
    return path
