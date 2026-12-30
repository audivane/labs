import { describe, expect, it } from "vitest";
import fixture from "../fixtures/snapshot.json";
import type { Snapshot } from "../contract";
import { mockTransport } from "../transport/mock";
import { roomLevel, ROOM_LEVELS } from "./safety";
import { nextVerifyOffer, verifyOffer, verifyPlanBody, verifyRunsOf, withoutTarget } from "./setup";

const snap = (): Snapshot => JSON.parse(JSON.stringify(fixture)) as Snapshot;

describe("room level controls", () => {
  it("validates level edits against both server caps without rounding up", () => {
    for (const value of ["", "-", "0", "-5.9", "-60.1", "-12.55", "1e-2", "Infinity"]) {
      expect(roomLevel(value, -60, -6)).toBeNull();
    }
    for (const value of ["-60", "-24.5", "-6"]) {
      expect(roomLevel(value, -60, -6)).toBe(Number(value));
    }
    expect(roomLevel("-19", -40, -20)).toBeNull();
  });

  it("uses the new levels only on creation or explicit request without starting playback", async () => {
    const t = mockTransport({ scenario: "fresh" });
    let last: Snapshot | null = null;
    const off = t.events({ state: (x) => { last = x; } });
    await new Promise((r) => setTimeout(r, 5));
    expect(last!.setup).toMatchObject({ level_dbfs: -12, verify_level_dbfs: -12, burst_dbfs: -12 });
    await t.command("/api/setup", { burst_dbfs: -40, level_dbfs: -30 });
    expect((await t.command("/api/setup", ROOM_LEVELS)).ok).toBe(true);
    expect(last!.run).toBeNull();
    expect(last!.safety.confirmed).toBeNull();
    expect(last!.setup).toMatchObject(ROOM_LEVELS);
    expect(last!.safety.needs_confirm).toBe(false);
    expect(last!.setup_done.safety).toBe(true);
    off();
  });

  it("offers a Verify retry only while the server says it holds", () => {
    const s = snap();
    s.step = "verify";
    s.verify = { design: "d01", variant: "full", plan: ["p01", "p02"], png: null, json: null };
    s.loaded = { design: "d01", variant: "full", at: 1, boost_db: -6, calibration_revision: "example:2", verify_atten_db: 0 };
    s.next = { role: "verify", planned: null, text: "", move: null, setting: null, verify_of: "p01" };
    const m = { ...s.measurements[0], id: "v01-p01", role: "verify" as const, status: "bad" as const,
      verify: { design: "d01", variant: "full", of: "p01" },
      conditions: { sub_phase: null, active: true, bundle: "d01-full", volume_db: null },
      over_ceiling: { device: "hw:CARD=USB,DEV=0", ceiling_dbfs: -30, pre_cap_peak_dbfs: -28, at_s: 1, by_db: 2, lower_db: 3,
        calibration_revision: "example:1" },
      retry_lower_db: null };
    s.measurements = [m];
    // made under the earlier load: neither the row nor the Measure panel offers it
    expect(verifyOffer(s, "p01")).toBeNull();
    expect(nextVerifyOffer(s)).toBeNull();
    s.measurements = [{ ...m, over_ceiling: { ...m.over_ceiling, calibration_revision: "example:2" }, retry_lower_db: 3 }];
    expect(verifyOffer(s, "p01")).toEqual({ id: "v01-p01", lower_db: 3 });
    expect(nextVerifyOffer(s)).toEqual({ id: "v01-p01", lower_db: 3 });
  });
});

describe("request bodies the server accepts", () => {
  it("leaves a target without a route out instead of sending S: []", () => {
    const t = { L: [{ device: "master", channel: 0 }], R: [{ device: "master", channel: 1 }], S: [{ device: "x", channel: 0 }] };
    expect(withoutTarget(t, "S")).toEqual({ L: t.L, R: t.R });
    expect(t.S).toBeDefined();
  });

  it("omits positions for the default verify spots", () => {
    expect(verifyPlanBody({ design: "d01", variant: "full" })).toEqual({ design: "d01", variant: "full" });
    expect(verifyPlanBody({ design: "d01", variant: "full" }, [])).toEqual({ design: "d01", variant: "full" });
    expect(verifyPlanBody({ design: "d01", variant: "full" }, ["p01"])).toEqual({ design: "d01", variant: "full", positions: ["p01"] });
  });

  it("counts a verify run only with the plan's bundle recorded", () => {
    const base = snap().measurements[0];
    const mk = (bundle: string) => ({ ...base, id: "verify/d01-full/p01", role: "verify" as const,
      verify: { design: "d01", variant: "full", of: "p01" }, conditions: { ...base.conditions, bundle } });
    const v = { design: "d01", variant: "full" };
    expect(verifyRunsOf([mk("d01-minphase")], v, "p01")).toEqual([]);
    expect(verifyRunsOf([mk("d01-full")], v, "p01")).toHaveLength(1);
  });
});
