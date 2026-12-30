import type { Measurement, Snapshot, XYZ } from "../contract";

/** Planned-versus-measured x offset when over 3 sd, else null. */
export function offPlan(m: Measurement): number | null {
  const x = m.pos?.x;
  if (!x || x.value === null || !m.planned || x.source !== "lr_timing") return null;
  const d = x.value - m.planned.x;
  const sd = Math.max(x.sd ?? 0.5, 0.1);
  return Math.abs(d) > 3 * sd ? d : null;
}

/** Best estimate of where a measurement was taken, or the plan. */
export function where(m: Measurement): XYZ | null {
  if (m.pos && m.pos.x.value !== null) {
    return { x: m.pos.x.value, y: m.pos.y.value ?? m.planned?.y ?? 0, z: m.pos.z.value ?? m.planned?.z ?? 0 };
  }
  return m.planned;
}

export function latestRun(s: Snapshot): Measurement | null {
  let best: Measurement | null = null;
  for (const m of s.measurements) if (!best || (m.started ?? 0) >= (best.started ?? 0)) best = m;
  return best;
}

export function sideOf(dx: number): string {
  return dx > 0 ? "right" : "left";
}
