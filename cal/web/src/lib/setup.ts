import type { BurstResult, Measurement, Setup, Snapshot } from "../contract";

function round1(v: number) {
  return Math.round(v * 10) / 10;
}

/** Targets with at least one route, in L, R, S order. */
export function targetsOf(setup: Setup): string[] {
  const order = ["L", "R", "S"];
  return Object.keys(setup.playback.targets)
    .filter((k) => setup.playback.targets[k].length > 0)
    .sort((a, b) => (order.indexOf(a) + 1 || 9) - (order.indexOf(b) + 1 || 9));
}

/** Targets without `k`. The server replaces the targets whole and refuses an
 * empty route list, so a target without a route is left out. */
export function withoutTarget(targets: Setup["playback"]["targets"], k: string): Setup["playback"]["targets"] {
  const out = { ...targets };
  delete out[k];
  return out;
}

/** The /api/verify/plan body: no positions lets the server pick the default spots. */
export function verifyPlanBody(loaded: { design: string; variant: string }, positions?: string[]) {
  return { design: loaded.design, variant: loaded.variant, ...(positions?.length ? { positions } : {}) };
}

/** Verify runs of spot `of` that count for plan `v`: made with its bundle loaded. */
export function verifyRunsOf(ms: Measurement[], v: { design: string; variant: string } | null, of: string): Measurement[] {
  return ms.filter((m) => m.role === "verify" && !m.stale && m.verify?.of === of
    && (!v || (m.verify.design === v.design && m.verify.variant === v.variant && m.conditions.bundle === `${v.design}-${v.variant}`)));
}

/** The retry offer of a Verify spot: its latest run with this plan's bundle that Audivane
 * stopped at the ceiling under the load in place now (the run's id and the lowering to
 * retry with: the server's retry_lower_db, which Measure takes), else null. */
export function verifyOffer(snap: Snapshot, of: string | null | undefined): { id: string; lower_db: number } | null {
  if (!of) return null;
  const r = verifyRunsOf(snap.measurements, snap.verify, of).at(-1);
  return r && r.retry_lower_db !== null ? { id: r.id, lower_db: r.retry_lower_db } : null;
}

/** The next spot's retry offer when it is a Verify spot (Measure takes it). */
export function nextVerifyOffer(snap: Snapshot): { id: string; lower_db: number } | null {
  return snap.next?.role === "verify" ? verifyOffer(snap, snap.next.verify_of) : null;
}

/** Match the rig's floor even for older saved burst results. */
export function noSignal(peak: number | undefined) {
  return peak === undefined || !Number.isFinite(peak) || peak <= -120;
}

export function playbackIssue(s: Snapshot): string | null {
  const av = s.devices?.audivane;
  if (!s.devices) return "Scanning devices";
  if (!av?.running) return "Audivane DSP is unavailable. Open Audivane and rescan.";
  if (!av.measure_run) return "Update Audivane DSP to use room calibration.";
  if (av.dsp_enabled === false) return "Turn on DSP in Audivane and rescan.";
  if (av.hardware_muted) return "The hardware output was muted when Audivane opened it. Turn the amplifier down, unmute the output in the system mixer, reopen the output in Audivane and rescan.";
  if (av.muted) return "Audivane is muted. Turn the amplifier down, unmute Audivane and rescan.";
  return null;
}

/** The capture channel that rose most over its noise floor. */
export function suggestMicChannel(r: BurstResult): number | null {
  let best = -1;
  let rise = -Infinity;
  const snr = r.snr_db ?? r.peak_dbfs.map((p, i) => p - (r.noise_dbfs[i] ?? -120));
  snr.forEach((d, i) => {
    if (!noSignal(r.peak_dbfs[i]) && d > rise) {
      rise = d;
      best = i;
    }
  });
  return best >= 0 && rise >= 10 ? best : null;
}

export const TARGET_PEAK_DBFS = -18;

/**
 * Sweep level for a mic peak near -18 dBFS, from the level bursts, rounded to
 * 1 dB and kept within the cap. The loudest speaker sets it. Null without a
 * usable burst. The page only suggests; it never applies it by itself.
 */
export function suggestLevel(s: Snapshot): number | null {
  const ch = s.setup.capture.mic_ch;
  const results = targetsOf(s.setup).map((k) => s.checks.level[k]);
  if (s.burst_error || (s.checks.mic && noSignal(s.checks.mic.peak_dbfs[ch]))) return null;
  if (results.some((r) => r && (noSignal(r.peak_dbfs[ch]) || r.advice === "check_wiring" || r.clip))) return null;
  const levels = results
    .filter((r): r is BurstResult => !!r)
    .map((r) => r.level_dbfs + (TARGET_PEAK_DBFS - r.peak_dbfs[ch]));
  if (!levels.length) return null;
  const v = Math.round(Math.min(...levels));
  return Math.max(s.safety.min_dbfs, Math.min(s.safety.max_dbfs, v));
}

/** Speaker position from distance (cm, horizontal), angle (deg, + right) and height (cm re the ear). */
export function polarToXyz(dist: number, angleDeg: number, height: number) {
  const a = (angleDeg * Math.PI) / 180;
  return { x: round1(dist * Math.sin(a)), y: round1(dist * Math.cos(a)), z: round1(height) };
}

export function xyzToPolar(p: { x: number; y: number; z: number }) {
  return { dist: round1(Math.hypot(p.x, p.y)), angle: round1((Math.atan2(p.x, p.y) * 180) / Math.PI), height: round1(p.z) };
}

export const EQUILATERAL = {
  L: polarToXyz(200, -30, 0),
  R: polarToXyz(200, 30, 0),
};
