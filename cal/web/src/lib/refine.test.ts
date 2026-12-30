import { describe, expect, it } from "vitest";
import type { Design } from "../contract";
import { changedFields, defaultForm, designBody, joinArgs, neutralTarget, positionChange, refineFrom, splitArgs } from "./refine";

// Argument order as App.cmd_design writes it: --out, server flags, form flags, then extra args.
const serverArgs = (extra: string[] = [], form: string[] = ["--tilt", "-1.2", "--bass-shelf", "2", "--align-lr", "--modal-eq", "--ring-cut", "3"]) => [
  "--out", "designs/d01", "--variants", "full,minphase", "--label", "Living room", "--positions", "p01,p02,p03", "--centre", "p01",
  ...form, ...extra,
];

const design = (args: string[], variants = ["full", "minphase"]): Design => ({
  id: "d01", created: 1, args, positions: ["p01", "p02", "p03"], centre: "p01", status: "done", dir: "designs/d01",
  pngs: [], variants, warnings: [],
});

function deepFreeze<T>(o: T): T {
  if (o && typeof o === "object") {
    for (const v of Object.values(o)) deepFreeze(v);
    Object.freeze(o);
  }
  return o;
}

describe("Neutral for Speaker Lab", () => {
  it("replaces a custom target and preserves unrelated settings when refining", () => {
    const target = { id: "a".repeat(64), name: "room.csv", points: 2, lo_hz: 20, hi_hz: 20000 };
    const { form } = refineFrom(design(serverArgs(["--modal-band", "30,250"])));
    const neutral = neutralTarget(deepFreeze({ ...form, target }));
    expect(designBody(neutral, "session")).toEqual({ ...designBody(form), tilt: 0, bass_shelf: 0 });
    expect(defaultForm().tilt).toBe(-0.7);
  });

  it("removes conflicting overrides without changing other arguments", () => {
    const extra = "--tilt -1 --bass-shelf=2 --bass-shelf-band 60,150 --tilt=0.5 --bass-shelf 3";
    expect(designBody(neutralTarget({ ...defaultForm(), extra })).extra_args).toEqual(["--bass-shelf-band", "60,150"]);
  });
});

describe("refine", () => {
  it("reads every form flag, the label, variants and advanced flags back", () => {
    const r = refineFrom(design(serverArgs(["--modal-band", "30,250", "--bass-shelf-band", "60,150"])));
    expect(r.form).toEqual({
      variants: ["full", "minphase"], label: "Living room", tilt: -1.2, shelf: 2, ring: 3, modal: true, alignLr: true,
      extra: "--modal-band 30,250 --bass-shelf-band 60,150",
    });
    expect(r.positions).toEqual(["p01", "p02", "p03"]);
    expect(r.centre).toBe("p01");
    expect(r.dropped).toEqual(["--out"]);
    expect(r.notes).toEqual([]);
  });

  it("does not modify the source design", () => {
    const d = deepFreeze(design(serverArgs(["--align-lr-ms", "0.5"])));
    const before = JSON.stringify(d);
    const r = refineFrom(d);
    r.form.variants.push("x");
    r.positions.push("p99");
    expect(JSON.stringify(d)).toBe(before);
  });

  it("sends back a body that asks for the same design", () => {
    const r = refineFrom(design(serverArgs(["--modal-band", "30,250"])));
    expect(designBody(r.form)).toEqual({
      variants: ["full", "minphase"], label: "Living room", tilt: -1.2, bass_shelf: 2, align_lr: true, modal_eq: true, ring_cut: 3,
      extra_args: ["--modal-band", "30,250"],
    });
  });

  it("takes the last of a repeated flag, as roomcal design does, and the = form", () => {
    const r = refineFrom(design(serverArgs(["--tilt", "-0.4", "--bass-shelf=1.5"])));
    expect(r.form.tilt).toBe(-0.4);
    expect(r.form.shelf).toBe(1.5);
    expect(r.form.extra).toBe("");
  });

  it("uses the roomcal defaults for flags an older design did not pass", () => {
    const r = refineFrom(design(serverArgs([], []), ["full"]));
    const d = defaultForm();
    expect(r.form).toMatchObject({ tilt: d.tilt, shelf: d.shelf, ring: d.ring, modal: false, alignLr: false });
    // It asked for both; only full finished. Refine asks again for both and says so.
    expect(r.form.variants).toEqual(["full", "minphase"]);
    expect(r.notes.join()).toMatch(/minphase/);
  });

  it("keeps quoted extra arguments intact through the form", () => {
    const r = refineFrom(design(serverArgs(["--listener", "my listener.json"])));
    expect(r.form.extra).toBe("--listener 'my listener.json'");
    expect(designBody(r.form).extra_args).toEqual(["--listener", "my listener.json"]);
    expect(splitArgs(joinArgs(["a b", "it's", "c"]))).toEqual(["a b", "it's", "c"]);
  });

  it("tracks CSV changes by content and name without copying server paths", () => {
    const source = { id: "a".repeat(64), name: "room.csv", points: 2, lo_hz: 20, hi_hz: 20000 };
    const d = design(serverArgs([], ["--target-csv=server.csv"]));
    const { form } = refineFrom({ ...d, target_csv: source });
    expect(form.extra).toBe("");
    expect(changedFields(defaultForm(), { ...defaultForm(), target: source })).toEqual(["target"]);
    expect(changedFields(form, { ...form, target: { ...source } })).toEqual([]);
    expect(changedFields(form, { ...form, target: { ...source, id: "b".repeat(64) } })).toEqual(["target"]);
    expect(changedFields(form, { ...form, target: undefined })).toEqual(["target"]);
    expect(refineFrom(d).notes.join()).toMatch(/missing/);
    expect(refineFrom(d).form.extra).toBe("");
  });

  it("marks what changed since the copy", () => {
    const base = refineFrom(design(serverArgs())).form;
    expect(changedFields(base, { ...base, variants: ["minphase", "full"] })).toEqual([]);
    expect(changedFields(base, { ...base, tilt: -1, extra: "--x" })).toEqual(["tilt", "extra"]);
  });

  it("reports runs added, dropped and a new centre", () => {
    expect(positionChange({ positions: ["p01", "p02"], centre: "p01" }, { positions: ["p01", "p02"], centre: "p01" }).same).toBe(true);
    expect(positionChange({ positions: ["p01", "p02", "p03"], centre: "p01" }, { positions: ["p02", "p03", "p07", "p08"], centre: "p07" }))
      .toEqual({ added: ["p07", "p08"], removed: ["p01"], centre: ["p01", "p07"], same: false });
  });
});
