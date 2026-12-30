// Contract drift check: every snapshot fixture must match contract.ts.
import { describe, expect, it } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import fixture from "./fixtures/snapshot.json";
import type { Snapshot } from "./contract";
import { check } from "./lib/validate";
import { mockTransport } from "./transport/mock";

const backendFixture = resolve(__dirname, "../../tests/fixtures/snapshot.json");

describe("contract", () => {
  it("web fixture matches the Snapshot type", () => {
    expect(check(fixture)).toEqual([]);
  });

  it("logs the failed spread spot in the idle web fixture", () => {
    const bad = fixture.measurements.find(m => m.role === "spread" && m.status === "bad")!;
    expect(bad.include).toBe(false);
    const entries = fixture.log.map(row => row.text).filter(text => text.startsWith(bad.id + ": "));
    expect(entries).toEqual([bad.id + ": BAD: " + bad.problems.join("; ")]);
  });

  it.runIf(existsSync(backendFixture))("backend fixture matches the Snapshot type", () => {
    expect(check(JSON.parse(readFileSync(backendFixture, "utf8")))).toEqual([]);
  });

  it("a snapshot with a loaded calibration and a retry offer matches", () => {
    const s = JSON.parse(JSON.stringify(fixture)) as Snapshot;
    s.loaded = { design: "d01", variant: "full", at: 1, boost_db: -6, calibration_revision: "example:1", verify_atten_db: 3 };
    s.measurements[0] = { ...s.measurements[0], status: "bad",
      over_ceiling: { device: "hw:CARD=USB,DEV=0", ceiling_dbfs: -30, pre_cap_peak_dbfs: -28, at_s: 1, by_db: 2, lower_db: 3,
        calibration_revision: "example:1" },
      retry_lower_db: 3 };
    s.measurements[1] = { ...s.measurements[1],
      over_ceiling: { ...s.measurements[0].over_ceiling!, calibration_revision: null }, retry_lower_db: null };
    expect(check(s)).toEqual([]);
    const bad = JSON.parse(JSON.stringify(s)) as Record<string, Record<string, unknown>>;
    delete bad.loaded.verify_atten_db;
    expect(check(bad)).toContain("$.loaded.verify_atten_db: missing");
  });

  it("the checker catches drift", () => {
    const bad = JSON.parse(JSON.stringify(fixture)) as Record<string, unknown> & Snapshot;
    (bad as unknown as Record<string, unknown>).extra = 1;
    bad.step = "nope" as Snapshot["step"];
    delete (bad.setup as unknown as Record<string, unknown>).f1_hz;
    const errs = check(bad);
    expect(errs).toContain("$.extra: not in the contract");
    expect(errs.some((e) => e.startsWith("$.step:"))).toBe(true);
    expect(errs).toContain("$.setup.f1_hz: missing");
  });

  it("mock snapshots stay within the contract through a run", async () => {
    const t = mockTransport({ speed: 1000 });
    const seen: Snapshot[] = [];
    const off = t.events({ state: (s) => seen.push(s) });
    await new Promise((r) => setTimeout(r, 5));
    const r = await t.command("/api/measure", {});
    expect(r.ok).toBe(true);
    await new Promise((r) => setTimeout(r, 120));
    off();
    expect(seen.some((s) => s.run?.phase === "countdown")).toBe(true);
    expect(seen.some((s) => s.run?.phase === "running")).toBe(true);
    for (const s of seen) expect(check(s)).toEqual([]);
    const last = seen.at(-1)!;
    expect(last.run).toBeNull();
    expect(last.measurements.length).toBe((fixture as unknown as Snapshot).measurements.length + 1);
  });

  it("starts a redo at its original spot even with no next spot", async () => {
    const t = mockTransport({ scenario: "spread" });
    const off = t.events({ state: () => undefined });
    await t.command("/api/step", { step: "setup" });
    const before = (await t.snapshot()).measurements;
    const redo = before[0].id;
    expect(await t.command("/api/measure", { now: true, redo })).toMatchObject({ ok: true, id: redo });
    expect((await t.snapshot()).run).toMatchObject({ id: redo, phase: "running" });
    await t.command("/api/stop");
    expect((await t.snapshot()).measurements).toEqual(before);
    off();
  });

  it("fresh sessions measure immediately without tests and Stop cancels playback", async () => {
    const t = mockTransport({ speed: 1, scenario: "fresh" });
    const states: Snapshot[] = [];
    const off = t.events({ state: (s) => states.push(s) });
    await t.command("/api/setup", { capture: { mic_ch: 1 } });
    await t.command("/api/step", { step: "seat" });
    expect(states.at(-1)?.run).toBeNull();
    expect((await t.command("/api/measure", { now: true })).ok).toBe(true);
    expect(states.at(-1)?.run?.phase).toBe("running");
    await t.command("/api/stop", {});
    const burst = await t.command("/api/check/burst", { target: "L", purpose: "mic" });
    expect(burst.ok).toBe(true);
    await t.command("/api/stop", {});
    off();
    const t2 = mockTransport({ speed: 1 });
    const seen: Snapshot[] = [];
    const off2 = t2.events({ state: (s) => seen.push(s) });
    await t2.command("/api/measure", {});
    await t2.command("/api/stop", {});
    await new Promise((r) => setTimeout(r, 5));
    off2();
    expect(seen.at(-1)!.run).toBeNull();
    expect(seen.at(-1)!.setup.auto_next).toBe(false);
  });
});
