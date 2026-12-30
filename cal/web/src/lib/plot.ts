// Plot scales and ticks for the hand-drawn SVG plots.

export const F_LO = 15;
export const F_HI = 20000;
export const F_TICKS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];

export function logX(f: number, x0: number, x1: number, lo = F_LO, hi = F_HI): number {
  return x0 + ((Math.log(f) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * (x1 - x0);
}

/** dB range for curves: top rounded up to 5 dB, span fixed. */
export function dbRange(curves: number[][], span = 40): [number, number] {
  let max = -Infinity;
  for (const c of curves) for (const v of c) if (Number.isFinite(v) && v > max) max = v;
  if (!Number.isFinite(max)) return [-span, 0];
  const top = Math.ceil((max + 2) / 5) * 5;
  return [top - span, top];
}

export function pathOf(xs: number[], ys: number[]): string {
  let d = "";
  for (let i = 0; i < xs.length; i++) {
    if (!Number.isFinite(ys[i])) continue;
    d += `${d ? "L" : "M"}${xs[i].toFixed(1)},${ys[i].toFixed(1)}`;
  }
  return d;
}

/** Half-size of the plan view in cm, so every spot and the next spot fit. */
export function planExtent(points: { x: number; y: number }[], reach: number): number {
  let m = Math.max(40, reach * 1.35);
  for (const p of points) m = Math.max(m, Math.abs(p.x) + 12, Math.abs(p.y) + 12);
  return Math.ceil(m / 10) * 10;
}

/** Grid step for a plan half-size: about 6 lines each way. */
export function gridStep(half: number): number {
  for (const s of [5, 10, 20, 25, 50, 100]) if (half / s <= 6) return s;
  return 200;
}

/** Where the ray from the seat to a far point leaves a square of half-size h. */
export function edgePoint(p: { x: number; y: number }, h: number): { x: number; y: number; inside: boolean } {
  const m = Math.max(Math.abs(p.x), Math.abs(p.y));
  if (m <= h) return { ...p, inside: true };
  const k = (h * 0.92) / m;
  return { x: p.x * k, y: p.y * k, inside: false };
}
