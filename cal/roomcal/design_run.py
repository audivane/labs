"""`roomcal verify` (compare re-measurements through a loaded bundle with the design's
prediction) and the plot/report helpers `roomcal design` (design3_run) shares."""
import json
import os
import subprocess

import numpy as np

from . import design as D

PLOT_SMOOTH = 1 / 6
MONO_GAIN_DB = 20 * np.log10(2)      # L+R in phase: +6 dB over one channel


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    return plt, FuncFormatter


def _fmt_axis(ax, lo, hi, FuncFormatter):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 1000, 2000,
                         5000, 10000, 20000) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.grid(which="both", alpha=0.25)
    ax.set_xlabel("Hz")


def git_version():
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sha = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "roomcal"], capture_output=True,
                               text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def wavg_db(curves, w):
    return D.pdb((w[:, None] * 10 ** (np.asarray(curves) / 10)).sum(0) / w.sum())



def run_verify(a):
    """Compare re-measurements (made with the bundle loaded, `measure --active`) with the
    prediction for the same positions. One level offset per position, over 500 Hz-2 kHz
    and both channels (the chain's volume differs from the design session's)."""
    z = np.load(a.predicted)
    f = z["f"]
    names = list(z["positions"])
    t = z["target"]
    m = (f >= 500) & (f <= 2000)
    rows = []
    curves = {}
    offsets = {}
    mono = f"{a.variant}_mono" in z.files and "before_mono" in z.files
    cal = verify_cal(a, z)
    h_cal = D.cal_fir(cal) if cal is not None else None
    for base in a.measurements:
        base = base[:-5] if base.endswith(".json") else base
        name = D.position_name(base)
        if name not in names:
            raise SystemExit(f"{base}: no prediction for position {name} (have {', '.join(names)})")
        k = names.index(name)
        with open(base + ".json") as fh:
            meta = json.load(fh)
        zz = np.load(base + ".npz")
        pre = int(meta["info"]["ir_pre_samples"])
        t0s = {ch: pre + meta["targets"][ch]["peak_ms"] * D.FS / 1e3 for ch in ("L", "R")}
        irs = {ch: np.asarray(zz[f"ir_{ch}"], float) for ch in ("L", "R")}
        if h_cal is not None:
            from scipy.signal import fftconvolve
            irs = {ch: fftconvolve(ir, h_cal)[:len(ir)] for ch, ir in irs.items()}
        # the L+R sum: both channels of one run share its time base (mono content)
        sets = [("L", irs["L"], t0s["L"], "L", t), ("R", irs["R"], t0s["R"], "R", t)]
        if mono:
            sets.append(("L+R", irs["L"] + irs["R"], min(t0s.values()), "mono", t + MONO_GAIN_DB))
        ys = {ch: D.pdb(D.smooth_log(f, np.abs(D.fdw(ir, t0, f)) ** 2, float(z["smooth_oct"])))
              for ch, ir, t0, _, _ in sets}
        # one level offset per position (the chain's volume), from L and R together: a
        # channel that is off by itself stays off
        off = np.mean([np.mean(z[f"{a.variant}_{ch}"][k][m]) - np.mean(ys[ch][m]) for ch in ("L", "R")])
        offsets[name] = round(float(off), 2)
        for ch, ir, t0, key, tt in sets:
            pr = z[f"{a.variant}_{key}"][k]
            b0 = z[f"before_{key}"][k]
            y = ys[ch] + off
            curves[(name, ch)] = (y, pr, b0, tt)
            for lo, hi in (D.BANDS[:5] if ch == "L+R" else D.BANDS):
                mm = (f >= lo) & (f < hi)
                rows.append((name, ch, lo, hi, float(np.sqrt(np.mean((y[mm] - pr[mm]) ** 2))),
                             float(np.sqrt(np.mean((y[mm] - tt[mm]) ** 2))),
                             float(np.sqrt(np.mean((b0[mm] - tt[mm]) ** 2)))))
    if getattr(a, "json", None):
        write_verify_json(a.json, a.variant, f, curves, rows, offsets, cal is not None)
        print("wrote", a.json)
    print(f"variant {a.variant}: RMS dB per band; measured-vs-predicted, then deviation from the target "
          "now and before")
    print("pos  ch   band          meas-pred  now   before")
    for r in rows:
        print(f"{r[0]:4s} {r[1]:3s} {r[2]:>5g}-{r[3]:<6g}   {r[4]:5.1f}   {r[5]:5.1f}  {r[6]:5.1f}")
    if a.png:
        plt, FF = _plt()
        n = len(a.measurements)
        chans = ("L", "R", "L+R") if mono else ("L", "R")
        fig, ax = plt.subplots(n, len(chans), figsize=(7 * len(chans), 4 * n), squeeze=False)
        for i, base in enumerate(a.measurements):
            name = os.path.basename(base[:-5] if base.endswith(".json") else base)
            for j, ch in enumerate(chans):
                y, pr, b0, tt = curves[(name, ch)]
                axx = ax[i, j]
                axx.plot(f, b0, color="grey", lw=0.8, label="before (design session)")
                axx.plot(f, pr, lw=1.5, label="predicted")
                axx.plot(f, y, lw=1.5, label="measured with the bundle")
                axx.plot(f, tt, "k--", lw=1, label="target" + (" + 6 dB" if ch == "L+R" else ""))
                axx.set_title(f"{name} {ch} ({a.variant})")
                axx.legend(fontsize=7)
                _fmt_axis(axx, 15, 20000, FF)
        fig.tight_layout()
        fig.savefig(a.png, dpi=80)
        print("wrote", a.png)


def verify_cal(a, z):
    """The mic calibration verify removes: --cal FILE, else the design's (predicted.npz
    cal_f/cal_db); --cal none: None."""
    from .cli import read_cal
    c = getattr(a, "cal", None)
    if c == "none":
        return None
    if c:
        return read_cal(c)
    if "cal_f" in z.files:
        return np.asarray(z["cal_f"], float), np.asarray(z["cal_db"], float)
    return None


def write_verify_json(path, variant, f, curves, rows, offsets, cal):
    """verify --json: the table and the curves (about 24 points per octave, 15 Hz to
    20 kHz) per position and channel: measured (level-matched), predicted, before, target."""
    keep = np.nonzero((f >= 15) & (f <= 20000))[0][::4]
    r2 = lambda v: [round(float(x), 2) for x in v]  # noqa: E731
    out = {"variant": variant, "mic_cal": cal, "positions": sorted({n for n, _ in curves}),
           "level_offset_db": offsets, "f": r2(f[keep]),
           "rows": [{"pos": r[0], "ch": r[1], "lo_hz": r[2], "hi_hz": r[3], "meas_pred_db": round(r[4], 2),
                     "now_db": round(r[5], 2), "before_db": round(r[6], 2)} for r in rows],
           "curves": {}}
    for (name, ch), (y, pr, b0, tt) in curves.items():
        out["curves"].setdefault(name, {})[ch] = {"measured": r2(y[keep]), "predicted": r2(pr[keep]),
                                                  "before": r2(b0[keep]), "target": r2(tt[keep])}
    with open(path, "w") as fh:
        json.dump(out, fh)
