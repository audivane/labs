// Mock walk through Design, Compare, Load and Restore: two designs, A then B then A
// then none, with a stale restore refused. Snapshots and the compare reply stay within
// the contract.
import { describe, expect, it } from "vitest";
import type { CompareReply, Snapshot, TargetCsv } from "../contract";
import { COMPARE, check } from "../lib/validate";
import { compareQuery } from "../lib/compare";
import { refineFrom, designBody } from "../lib/refine";
import { mockTransport } from "./mock";

const tick = (ms = 40) => new Promise((r) => setTimeout(r, ms));

describe("mock design, compare and restore", () => {
  it("can test outputs without a mic, but cannot measure a blank source", async () => {
    const t = mockTransport({ speed: 1000 });
    expect(await t.command("/api/setup", { capture: { backend: "pw", device: " " } })).toMatchObject({ ok: true });
    const before = await t.snapshot();
    expect(before.setup_done.mic).toBe(false);
    expect(await t.command("/api/measure", {})).toMatchObject({ status: 409 });
    expect(await t.command("/api/check/burst", { target: "L", purpose: "level" })).toMatchObject({ status: 409 });
    expect(await t.command("/api/check/burst", { target: "L", purpose: "heard" })).toMatchObject({ ok: true });
    await tick();
    expect((await t.snapshot()).checks).toEqual(before.checks);
  });

  it("imports a v1 capture through the same target selection as its CSV", async () => {
    const { zipSync, strToU8 } = await import("three/examples/jsm/libs/fflate.module.js");
    const t = mockTransport({ speed: 1000 });
    const session = (await t.snapshot()).session!.name;
    const text = "frequency_hz,gain_db\n20,3\n1000,0\n20000,-2\n";
    const capture = (version: number) => new Uint8Array(zipSync({
      "manifest.json": strToU8(JSON.stringify({ format: "avcapture", format_version: version })),
      "target.csv": strToU8(text),
    })).buffer;
    const query = { name: "Living room.avcapture", session };
    const upload = (bytes: ArrayBuffer) => t.command<{ target_csv: TargetCsv }>("/api/target-capture", bytes, { query });
    for (const bytes of [capture(2), new ArrayBuffer(1), new ArrayBuffer((1 << 20) + 1)]) {
      expect(await upload(bytes)).toMatchObject({ ok: false, status: 400 });
    }
    const profile = await upload(capture(1));
    const csv = await t.command<{ target_csv: TargetCsv }>("/api/target-csv", { session, name: "curve.csv", text });
    if (!profile.ok || !csv.ok) throw Error("target upload failed");
    expect(profile.target_csv).toEqual({ ...csv.target_csv, name: query.name });
    await t.command("/api/design", { session, target_csv: profile.target_csv });
    await tick();
    const d = (await t.snapshot()).designs[0];
    expect(d.args).toContain(`target-${csv.target_csv.id}.csv`);
    expect(refineFrom(d).form.target).toEqual(profile.target_csv);
  });

  it("refines the uploaded target and returns to sliders when removed", async () => {
    const t = mockTransport({ speed: 1000 });
    const session = (await t.snapshot()).session!.name;
    const upload = await t.command<{ target_csv: TargetCsv }>("/api/target-csv", {
      session, name: "curve.csv", text: "frequency_hz,gain_db\n20,4\n20000,-2",
    });
    if (!upload.ok) throw Error(upload.detail);
    await t.command("/api/design", { session, target_csv: upload.target_csv });
    await tick();
    const snap = await t.snapshot();
    expect(check(snap)).toEqual([]);
    const { form } = refineFrom(snap.designs[0]);
    expect(form.target).toEqual(upload.target_csv);
    expect(form.extra).toBe("");
    const body = designBody(form, session);
    expect(body).not.toHaveProperty("tilt");
    expect(body).not.toHaveProperty("bass_shelf");
    expect(designBody({ ...form, target: undefined })).toMatchObject({ tilt: -0.7, bass_shelf: 0 });
    const cmp = await t.read<CompareReply>(compareQuery(["d01"]));
    expect(check(cmp, COMPARE)).toEqual([]);
    expect(cmp.designs[0].target_csv).toEqual(upload.target_csv);
  });

  it("walks A, B, back to A, then to no calibration", async () => {
    const t = mockTransport({ speed: 1000 });
    const seen: Snapshot[] = [];
    const off = t.events({ state: (s) => seen.push(s) });
    await tick(5);
    const last = () => seen.at(-1)!;

    const a = await t.command<{ design: string }>("/api/design", { variants: ["full", "minphase"], label: "room", tilt: -0.7, bass_shelf: 0 });
    expect(a).toMatchObject({ ok: true, design: "d01" });
    await tick();
    // Refine d01 with a steeper tilt: d01 itself is untouched.
    const d01 = last().designs.find((d) => d.id === "d01")!;
    const before = JSON.stringify(d01);
    const form = { ...refineFrom(d01).form, tilt: -1.0 };
    const b = await t.command<{ design: string }>("/api/design", designBody(form));
    expect(b).toMatchObject({ ok: true, design: "d02" });
    await tick();
    expect(JSON.stringify(last().designs.find((d) => d.id === "d01"))).toBe(before);
    expect(last().designs.find((d) => d.id === "d02")!.args).toContain("-1");

    const cmp = await t.read<CompareReply>(compareQuery(["d02", "d01"]));
    expect(check(cmp, COMPARE)).toEqual([]);
    expect(cmp.designs.map((d) => d.id)).toEqual(["d02", "d01"]);
    expect(cmp.designs[0].variants[0].variant).toBe("no calibration");
    expect(cmp.warnings.join()).toMatch(/targets/);

    expect(last().restore ?? null).toBeNull();
    await t.command("/api/load", { design: "d01", variant: "full" });
    await tick();
    expect(last().restore).toMatchObject({ available: true, label: "No calibration" });
    await t.command("/api/load", { design: "d02", variant: "full" });
    await tick();
    const offer = last().restore!;
    expect(offer).toMatchObject({ available: true, label: "d01 full", revision: last().loaded!.calibration_revision });

    // A stale revision is refused and nothing changes.
    const stale = await t.command("/api/restore", { revision: "mock:0" });
    expect(stale).toMatchObject({ ok: false, error: "changed" });
    await tick();
    expect(last().loaded!.design).toBe("d02");

    const back = await t.command<{ job: string }>("/api/restore", { revision: offer.revision });
    expect(back).toMatchObject({ ok: true, job: expect.stringMatching(/^load-/) });
    await tick();
    expect(last().jobs.find((j) => j.id === (back as { job: string }).job)?.status).toBe("done");
    expect(last().loaded).toMatchObject({ design: "d01", variant: "full" });
    expect(last().loaded!.calibration_revision).not.toBe(offer.revision);
    expect(last().restore).toMatchObject({ available: true, label: "No calibration" });

    expect(await t.command("/api/restore", { revision: last().restore!.revision })).toMatchObject({ ok: true });
    await tick();
    expect(last().loaded).toBeNull();
    expect(last().restore).toBeNull();
    expect(await t.command("/api/restore", { revision: "x" })).toMatchObject({ ok: false, error: "unavailable" });
    off();
    for (const s of seen) expect(check(s)).toEqual([]);
  });
});
