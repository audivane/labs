// Compare: shaping a GET /api/compare reply for the table and plots. Pure. Nothing here
// ranks designs: rows keep the order the user picked, and the only reference is each
// design's own uncorrected baseline.

import { NO_CALIBRATION, type CompareDesign, type CompareReply, type CompareVariant, type Snapshot } from "../contract";

export const MAX_COMPARE = 4;

export function compareQuery(ids: string[]): string {
  return `/api/compare?designs=${ids.map(encodeURIComponent).join(",")}`;
}

/** What a comparison of `ids` depends on: the open session, each design's record, the
 * session's Verify runs of those designs (added, deleted, included or redone), the Verify
 * plan and its analysis output, and the Verify jobs' states. A change to any of them
 * refetches; level meters, countdowns and other runs do not. Empty when nothing is picked. */
export function compareFetchKey(snap: Pick<Snapshot, "session" | "designs" | "measurements" | "verify" | "jobs">, ids: string[]): string {
  if (!ids.length || !snap.session) return "";
  const picked = new Set(ids);
  const designs = ids.map((id) => {
    const d = snap.designs.find((x) => x.id === id);
    return d ? [d.id, d.status, d.created, d.variants.join("+")] : [id, "missing"];
  });
  const runs = snap.measurements
    .filter((m) => m.role === "verify" && m.verify && picked.has(m.verify.design))
    .map((m) => [m.id, m.file, m.status, m.include, m.stale, m.started, m.took_s]);
  const v = snap.verify;
  const plan = v ? [v.design, v.variant, v.plan.join("+"), v.png, v.json, (v.blocked ?? []).join("+")] : null;
  const jobs = snap.jobs.filter((j) => j.kind === "verify").map((j) => [j.id, j.status]);
  return JSON.stringify([snap.session.name, ids, designs, runs, plan, jobs]);
}

export type Metric = "centre_db" | "average_db" | "worst_db";
export const METRICS: [Metric, string, string][] = [
  ["centre_db", "Centre", "At the centre position"],
  ["average_db", "Average", "Averaged over the design's positions"],
  ["worst_db", "Worst", "At the design's worst position"],
];

export interface Entry {
  key: string;
  design: string;
  variant: string;
  baseline: boolean;
  v: CompareVariant;
  /** The same design's uncorrected baseline, if the reply has one. */
  base: CompareVariant | null;
}

/** Every variant of every design, in the reply's design order, each design's baseline first. */
export function entries(r: CompareReply): Entry[] {
  const out: Entry[] = [];
  for (const d of r.designs) {
    const base = d.variants.find((v) => v.variant === NO_CALIBRATION) ?? null;
    const rest = d.variants.filter((v) => v.variant !== NO_CALIBRATION);
    for (const v of base ? [base, ...rest] : rest) {
      out.push({ key: `${d.id}/${v.variant}`, design: d.id, variant: v.variant, baseline: v === base, v, base });
    }
  }
  return out;
}

/** Band labels across all entries, in first-seen order. */
export function bandLabels(es: Entry[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const e of es) for (const b of e.v.bands) if (!seen.has(b.label)) { seen.add(b.label); out.push(b.label); }
  return out;
}

/** A band's metric for an entry: null when the entry has no such band or no finite value. */
export function metricOf(v: CompareVariant | null, label: string, m: Metric): number | null {
  const b = v?.bands.find((x) => x.label === label);
  const x = b?.[m];
  return typeof x === "number" && Number.isFinite(x) ? x : null;
}

/** Change against the design's uncorrected baseline in the same band (negative: less error). */
export function deltaOf(e: Entry, label: string, m: Metric): number | null {
  if (e.baseline || !e.base) return null;
  const a = metricOf(e.v, label, m);
  const b = metricOf(e.base, label, m);
  return a === null || b === null ? null : a - b;
}

/** A curve that matches its frequency axis, else null (a mismatched length is not drawn). */
export function usable(f: number[], c: number[] | undefined): number[] | null {
  if (!c || c.length !== f.length || !f.length) return null;
  return c.map((v) => (typeof v === "number" && Number.isFinite(v) ? v : NaN));
}

/** Predicted curve names across all entries, in first-seen order. */
export function curveKeys(es: Entry[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const e of es) for (const k of Object.keys(e.v.curves)) if (!seen.has(k)) { seen.add(k); out.push(k); }
  return out;
}

export interface VerifyPair { key: string; measured: number[] | null; predicted: number[] | null }

/** A verification's measured curves, each with the predicted curve of the same name. */
export function verifyPairs(v: CompareVariant): { f: number[]; pf: number[]; pairs: VerifyPair[]; unmatched: string[]; broken: string[] } {
  const vv = v.verify;
  if (!vv) return { f: [], pf: v.f, pairs: [], unmatched: [], broken: [] };
  const pairs: VerifyPair[] = [];
  const unmatched: string[] = [];
  const broken: string[] = [];
  for (const [k, c] of Object.entries(vv.curves)) {
    const measured = usable(vv.f, c);
    const predicted = k in v.curves ? usable(v.f, v.curves[k]) : null;
    if (!measured) broken.push(k);
    if (!(k in v.curves)) unmatched.push(k);
    pairs.push({ key: k, measured, predicted });
  }
  return { f: vv.f, pf: v.f, pairs, unmatched, broken };
}

export interface Coverage {
  id: string;
  centre: string;
  count: number;
  /** Positions this design used that some other compared design did not. */
  only: string[];
  /** Positions some other compared design used that this one did not. */
  missing: string[];
}

export interface CoverageSummary {
  rows: Coverage[];
  samePositions: boolean;
  sameCentre: boolean;
}

/** Which measurement positions each design covers, against the others in the comparison. */
export function coverage(ds: CompareDesign[]): CoverageSummary {
  const all = new Set<string>();
  for (const d of ds) for (const p of d.positions) all.add(p);
  const rows = ds.map((d) => {
    const mine = new Set(d.positions);
    const others = new Set(ds.filter((x) => x !== d).flatMap((x) => x.positions));
    return {
      id: d.id, centre: d.centre, count: mine.size,
      only: d.positions.filter((p) => !others.has(p) && ds.length > 1),
      missing: [...all].filter((p) => !mine.has(p)),
    };
  });
  return {
    rows,
    samePositions: rows.every((r) => r.missing.length === 0),
    sameCentre: new Set(ds.map((d) => d.centre)).size <= 1,
  };
}

/** Entries with no band data at all (an older report, or one the server could not read). */
export function withoutBands(es: Entry[]): Entry[] {
  return es.filter((e) => !e.v.bands.some((b) => [b.centre_db, b.average_db, b.worst_db].some((x) => typeof x === "number" && Number.isFinite(x))));
}

/** Compared ids that the reply does not contain. */
export function missingDesigns(asked: string[], r: CompareReply): string[] {
  const got = new Set(r.designs.map((d) => d.id));
  return asked.filter((id) => !got.has(id));
}
