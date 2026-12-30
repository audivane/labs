import { describe, expect, it } from "vitest";
import fixture from "../fixtures/snapshot.json";
import type { Snapshot } from "../contract";
import { measureBlock, nextAction, stepOrder } from "./nextAction";

const base = () => JSON.parse(JSON.stringify(fixture)) as Snapshot;

describe("next action", () => {
  it("asks for a session first", () => {
    const s = base();
    s.session = null;
    expect(nextAction(s).kind).toBe("session");
  });

  it("sends the user to Setup for devices and mic before anything else", () => {
    const s = base();
    s.setup_done.mic = false;
    expect(nextAction(s)).toMatchObject({ kind: "setup", part: "mic" });
    expect(measureBlock(s)).toMatch(/mic channel/);
  });

  it("allows measurement without optional tests or legacy confirmation", () => {
    const s = base();
    s.safety.needs_confirm = true;
    Object.assign(s.setup_done, { safety: false, level: false, heard: false, room: false });
    s.checks.mic = null;
    expect(nextAction(s).kind).toBe("measure");
    expect(nextAction(s, "setup").kind).toBe("step");
  });

  it("offers the planned spot on the server's step", () => {
    const s = base();
    expect(nextAction(s)).toMatchObject({ kind: "measure", text: s.next!.text });
    expect(measureBlock(s)).toBeNull();
  });

  it("offers a recentre after an off-centre seat run", () => {
    const s = base();
    s.recentre_cm = 3.2;
    expect(nextAction(s)).toMatchObject({ kind: "recentre", cm: 3.2 });
  });

  it("points to the next step when the viewed step has nothing planned", () => {
    const s = base();
    // Seat is measured in the fixture and spread has a spot left.
    expect(nextAction(s, "setup")).toMatchObject({ kind: "step", step: "spread" });
    s.measurements = s.measurements.filter((m) => m.role !== "seat");
    expect(nextAction(s, "setup")).toMatchObject({ kind: "step", step: "seat" });
    s.setup.sub_phase = null;
    expect(nextAction(s, "setup")).toMatchObject({ kind: "step", step: "phase" });
    expect(nextAction(s, "spread")).toMatchObject({ kind: "measure" });
    s.next = null;
    expect(nextAction(s, "spread")).toMatchObject({ kind: "step", step: "design" });
  });

  it("shows Sub phase only for a sub in the mains' path", () => {
    const s = base();
    expect(stepOrder(s)).toContain("phase");
    s.setup.sub = "none";
    expect(stepOrder(s)).not.toContain("phase");
  });

  it("blocks Measure during a run", () => {
    const s = base();
    s.run = { id: "p09", token: "t1", stop_status: null, kind: "measure", phase: "countdown", starts_at: 1, cue_until: 0, started_at: null, expected_s: 30, target: null, purpose: null };
    expect(measureBlock(s)).toMatch(/in progress/);
    expect(nextAction(s).kind).toBe("running");
  });
});
