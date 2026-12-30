// Synthetic data for the mock transport: measurement responses, report
// images and report text. Deterministic per id.

import type { CompareDesign, CompareVariant, Design, Response } from "../contract";

function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

function rng(seed: number) {
  let a = seed || 1;
  return () => {
    a ^= a << 13;
    a ^= a >>> 17;
    a ^= a << 5;
    return ((a >>> 0) % 100000) / 100000;
  };
}

/** About 240 points from 15 Hz to 20 kHz, 1/6-octave smoothed room-like curves. */
export function synthResponse(id: string, chans: string[], calibrated: boolean): Response {
  const n = 240;
  const f = Array.from({ length: n }, (_, i) => 15 * Math.pow(20000 / 15, i / (n - 1)));
  const curves: Record<string, number[]> = {};
  for (const ch of chans) {
    const r = rng(hash(id + ch));
    const modes = Array.from({ length: 5 }, () => ({ f0: 35 + r() * 180, q: 4 + r() * 8, g: (r() - 0.35) * 14 }));
    const tilt = -0.9 - r() * 0.4;
    curves[ch] = f.map((hz) => {
      let db = 75 + tilt * Math.log2(hz / 1000);
      if (hz < 40) db -= ((40 - hz) / 25) * 12;
      if (hz > 14000) db -= ((hz - 14000) / 6000) * 8;
      for (const m of modes) {
        const x = Math.log2(hz / m.f0) * m.q;
        db += m.g / (1 + x * x);
      }
      db += Math.sin(Math.log2(hz) * 9 + r() * 6) * (hz > 500 ? 1.2 : 0.4);
      if (!calibrated && hz > 8000) db += Math.log2(hz / 8000) * 2;
      return Math.round(db * 10) / 10;
    });
  }
  return { f, curves };
}

/** A placeholder report image as an SVG data URL. */
export function mockImage(path: string): string {
  const r = rng(hash(path));
  const w = 640;
  const h = 300;
  const line = (shift: number) =>
    Array.from({ length: 64 }, (_, i) => {
      const x = 40 + (i / 63) * (w - 60);
      const y = h / 2 + shift + Math.sin(i / 4 + r() * 0.6) * 30 * (1 - i / 90) + (r() - 0.5) * 8;
      return `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join("");
  const name = path.split("/").pop() ?? path;
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">` +
    `<rect width="${w}" height="${h}" fill="#ffffff"/>` +
    `<g stroke="#e3e4e8">${[1, 2, 3, 4, 5].map((i) => `<line x1="40" x2="${w - 20}" y1="${i * 50}" y2="${i * 50}"/>`).join("")}</g>` +
    `<path d="${line(-20)}" fill="none" stroke="#2563eb" stroke-width="2"/>` +
    `<path d="${line(20)}" fill="none" stroke="#d9622b" stroke-width="2"/>` +
    `<text x="44" y="22" font-family="sans-serif" font-size="13" fill="#55575d">${name} (mock)</text></svg>`;
  return "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
}

export function mockReport(d: Design | null): string {
  if (!d) return "# Report\n\nNo report yet.\n";
  return [
    `# Design ${d.id}`,
    "",
    `Positions: ${d.positions.length} (centre ${d.centre}). Variants: ${d.variants.join(", ")}.`,
    "",
    "## Summary",
    "",
    "| Variant | Modal cut | Seat ripple 30-200 Hz | Spread ripple |",
    "|---|---|---|---|",
    ...d.variants.map((v, i) => `| ${v} | ${(3 + i).toFixed(1)} dB | ${(4.2 - i * 0.6).toFixed(1)} dB | ${(5.1 - i * 0.4).toFixed(1)} dB |`),
    "",
    "Mock report text. The real report comes from `roomcal design`.",
    "",
  ].join("\n");
}

const BANDS: [number, number][] = [[20, 80], [80, 200], [200, 500], [500, 2000], [2000, 10000]];

/** A synthetic GET /api/compare design: an uncorrected baseline plus each variant, band
 * error at the centre, on average and at the worst position, predicted curves per main,
 * and, when `verified` names a variant, a measured curve set for it. Mock only. */
export function synthCompare(d: Design, verified: string | null): CompareDesign {
  const n = 96;
  const f = Array.from({ length: n }, (_, i) => 20 * Math.pow(1000, i / (n - 1)));
  const tilt = /--tilt (\S+)/.exec(d.args.join(" "))?.[1];
  const variants: CompareVariant[] = ["no calibration", ...d.variants].map((variant) => {
    const r = rng(hash(d.id + variant));
    const base = variant === "no calibration";
    const scale = base ? 1 : 0.35 + r() * 0.2;
    const bands = BANDS.flatMap(([lo, hi]) => ["L", "R"].map((ch) => {
      const rb = rng(hash(`${d.positions.join()}${ch}${lo}`));
      const c = (2 + rb() * 5) * scale;
      const a = c + 0.4 + rb() * 1.2;
      return { label: `${ch} ${lo}-${hi} Hz`, centre_db: round2(c), average_db: round2(a), worst_db: round2(a + 0.8 + rb() * 2.5) };
    }));
    const curve = (ch: string, k: number) => f.map((hz) => {
      const rr = rng(hash(d.positions.join() + ch + Math.round(hz)));
      const room = Math.sin(Math.log2(hz / 30) * 4.1 + k) * 6 * (hz < 300 ? 1 : 0.3) + (rr() - 0.5) * 2;
      return round2(room * scale + (tilt ? Number(tilt) * Math.log2(hz / 1000) : 0));
    });
    const curves = { L: curve("L", 0), R: curve("R", 1.3) };
    const verify = !base && verified === variant
      ? { f, curves: { L: curves.L.map((v) => round2(v + (r() - 0.5) * 1.5)), R: curves.R.map((v) => round2(v + 0.6)) },
        note: "Measured at 3 of 4 planned spots" }
      : null;
    return { variant, bands, f, curves, verify };
  });
  return { ...(d.target_csv && { target_csv: d.target_csv }), id: d.id, centre: d.centre, positions: [...d.positions], warnings: d.warnings.slice(0, 1), variants };
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}
