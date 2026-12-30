import { describe, expect, it } from "vitest";
import fixture from "../fixtures/snapshot.json";
import type { CompareDesign, CompareReply, CompareVariant, Design, Measurement, Snapshot } from "../contract";
import { COMPARE, check } from "./validate";
import { bandLabels, compareFetchKey, compareQuery, coverage, curveKeys, deltaOf, entries, metricOf, missingDesigns, usable, verifyPairs, withoutBands } from "./compare";

const v = (variant: string, c: number | null, extra: Partial<CompareVariant> = {}): CompareVariant => ({
  variant,
  bands: [{ label: "L 20-80 Hz", centre_db: c, average_db: c === null ? null : c + 1, worst_db: c === null ? null : c + 3 }],
  f: [20, 40, 80], curves: { L: [1, 2, 3] }, ...extra,
});
const design = (id: string, positions: string[], centre: string, variants: CompareVariant[]): CompareDesign => ({ id, centre, positions, warnings: [], variants });

describe("compare", () => {
  it("lists each design's baseline first, in the order asked, without ranking", () => {
    const r: CompareReply = { warnings: [], designs: [
      design("d02", ["p01"], "p01", [v("full", 5), v("no calibration", 6)]),
      design("d01", ["p01"], "p01", [v("minphase", 1), v("full", 2), v("no calibration", 6)]),
    ] };
    expect(entries(r).map((e) => e.key)).toEqual(["d02/no calibration", "d02/full", "d01/no calibration", "d01/minphase", "d01/full"]);
    expect(check(r, COMPARE)).toEqual([]);
  });

  it("measures change against the same design's baseline and keeps missing data visible", () => {
    const r: CompareReply = { warnings: [], designs: [design("d01", ["p01"], "p01", [v("no calibration", 6), v("full", 4.5), v("minphase", null)])] };
    const [base, full, minp] = entries(r);
    expect(deltaOf(base, "L 20-80 Hz", "centre_db")).toBeNull();
    expect(deltaOf(full, "L 20-80 Hz", "worst_db")).toBeCloseTo(-1.5);
    expect(metricOf(minp.v, "L 20-80 Hz", "average_db")).toBeNull();
    expect(deltaOf(minp, "L 20-80 Hz", "average_db")).toBeNull();
    expect(metricOf(full.v, "R 20-80 Hz", "centre_db")).toBeNull();
    expect(withoutBands(entries(r)).map((e) => e.key)).toEqual(["d01/minphase"]);
  });

  it("has no baseline delta when the reply lacks a baseline", () => {
    const r: CompareReply = { warnings: [], designs: [design("d01", ["p01"], "p01", [v("full", 2)])] };
    expect(deltaOf(entries(r)[0], "L 20-80 Hz", "centre_db")).toBeNull();
  });

  it("unions band and curve names in first-seen order", () => {
    const a = v("full", 1, { curves: { L: [1, 2, 3], "L+R": [0, 0, 0] } });
    const b = v("full", 1, { bands: [{ label: "R 80-200 Hz", centre_db: 1, average_db: 2, worst_db: 3 }], curves: { R: [1, 1, 1], L: [0, 0, 0] } });
    const es = entries({ warnings: [], designs: [design("d01", [], "p01", [a]), design("d02", [], "p01", [b])] });
    expect(bandLabels(es)).toEqual(["L 20-80 Hz", "R 80-200 Hz"]);
    expect(curveKeys(es)).toEqual(["L", "L+R", "R"]);
  });

  it("does not draw a curve that does not match its frequencies", () => {
    expect(usable([1, 2, 3], [1, 2])).toBeNull();
    expect(usable([], [])).toBeNull();
    expect(usable([1, 2], [1, null as unknown as number])).toEqual([1, NaN]);
  });

  it("pairs Verify curves with the prediction of the same name", () => {
    const x = v("full", 1, { curves: { L: [1, 2, 3], R: [3, 2, 1] },
      verify: { f: [20, 80], curves: { L: [1.5, 2.5], "p03 L": [0, 0], R: [1] }, note: "two spots" } });
    const p = verifyPairs(x);
    expect(p.pairs.map((q) => [q.key, !!q.measured, !!q.predicted])).toEqual([["L", true, true], ["p03 L", true, false], ["R", false, true]]);
    expect(p.unmatched).toEqual(["p03 L"]);
    expect(p.broken).toEqual(["R"]);
    expect(verifyPairs(v("full", 1)).pairs).toEqual([]);
  });

  it("shows which positions each design covers", () => {
    const c = coverage([design("d01", ["p01", "p02", "p03"], "p01", []), design("d02", ["p01", "p03", "p04"], "p04", [])]);
    expect(c.samePositions).toBe(false);
    expect(c.sameCentre).toBe(false);
    expect(c.rows).toEqual([
      { id: "d01", centre: "p01", count: 3, only: ["p02"], missing: ["p04"] },
      { id: "d02", centre: "p04", count: 3, only: ["p04"], missing: ["p02"] },
    ]);
    const same = coverage([design("d01", ["p01"], "p01", []), design("d02", ["p01"], "p01", [])]);
    expect([same.samePositions, same.sameCentre]).toEqual([true, true]);
    expect(coverage([design("d01", ["p01"], "p01", [])]).rows[0].only).toEqual([]);
  });

  it("builds the query and names designs the reply left out", () => {
    expect(compareQuery(["d01", "d 2"])).toBe("/api/compare?designs=d01,d%202");
    expect(missingDesigns(["d01", "d02"], { warnings: [], designs: [design("d02", [], "", [])] })).toEqual(["d01"]);
  });

  it("the shape check catches a malformed reply", () => {
    const bad = { warnings: [], designs: [{ id: "d01", centre: "p01", positions: [], warnings: [], variants: [{ variant: "full", bands: [], f: [1], curves: { L: ["x"] } }] }] };
    expect(check(bad, COMPARE).length).toBeGreaterThan(0);
  });

  it("refetches on a session, design or Verify change, not on meters or other runs", () => {
    const snap = JSON.parse(JSON.stringify(fixture)) as Snapshot;
    const d: Design = { id: "d01", created: 1, args: [], positions: ["p01"], centre: "p01", status: "done", dir: "designs/d01", pngs: [], variants: ["full"], warnings: [] };
    snap.designs = [d];
    const vrun: Measurement = { ...snap.measurements[0], id: "p20", file: "verify/d01-full/p20", role: "verify", status: "good",
      include: true, stale: false, verify: { design: "d01", variant: "full", of: "p01" } };
    snap.measurements = [...snap.measurements, vrun];
    snap.verify = { design: "d01", variant: "full", plan: ["p01"], png: "verify/d01-full/verify.png", json: "verify/d01-full/verify.json" };
    snap.jobs = [{ id: "verify-1", kind: "verify", status: "done", started: 1, error: null }];
    const key = compareFetchKey(snap, ["d01"]);
    const changed = (f: (s: Snapshot) => void) => {
      const s = JSON.parse(JSON.stringify(snap)) as Snapshot;
      f(s);
      return compareFetchKey(s, ["d01"]) !== key;
    };
    expect(compareFetchKey(snap, [])).toBe("");
    // Another session with its own d01 at the same paths.
    expect(changed((s) => { s.session = { name: "other", migrated_from: null }; })).toBe(true);
    // A Verify run deleted, redone, or excluded at the same file path.
    expect(changed((s) => { s.measurements = s.measurements.filter((m) => m.id !== "p20"); })).toBe(true);
    expect(changed((s) => { s.measurements.at(-1)!.started = 99; })).toBe(true);
    expect(changed((s) => { s.measurements.at(-1)!.include = false; })).toBe(true);
    // A reanalysis writing the same verify.json, and a rebuilt design under the same id.
    expect(changed((s) => { s.jobs.unshift({ id: "verify-2", kind: "verify", status: "done", started: 2, error: null }); })).toBe(true);
    expect(changed((s) => { s.designs[0] = { ...s.designs[0], created: 2 }; })).toBe(true);
    // Not: the live clock and revision, a running countdown, other runs, logs, other jobs.
    expect(changed((s) => {
      s.rev += 5; s.server_time += 1000; s.log = [{ t: 1, text: "x" }];
      s.run = { id: "p21", token: "t", kind: "measure", stop_status: null, phase: "countdown", starts_at: 1, cue_until: 1, started_at: null, expected_s: 1, target: null, purpose: null };
      s.measurements.push({ ...s.measurements[0], id: "p30", role: "spread" });
      s.jobs.push({ id: "scan-3", kind: "scan", status: "running", started: 3, error: null });
    })).toBe(false);
  });
});
