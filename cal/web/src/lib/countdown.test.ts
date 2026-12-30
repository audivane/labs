import { describe, expect, it } from "vitest";
import { BEEP_MS, beepTimes, pendingBeeps, runView, serverNow, type Run } from "./countdown";

const run = (p: Partial<Run> = {}): Run => ({
  id: "p09", token: "t1", stop_status: null, kind: "measure", phase: "countdown", starts_at: 10_000, cue_until: 8_000, started_at: null, expected_s: 30,
  target: null, purpose: null, ...p,
});

describe("countdown", () => {
  it("adds the server offset", () => {
    expect(serverNow(250, 1000)).toBe(1250);
    expect(serverNow(-250, 1000)).toBe(750);
  });

  it("puts beeps 3, 2, 1 one second apart, the last ending at cue_until", () => {
    const b = beepTimes(run());
    expect(b).toEqual([8_000 - 2000 - BEEP_MS, 8_000 - 1000 - BEEP_MS, 8_000 - BEEP_MS]);
    expect(b[2] + BEEP_MS).toBe(8_000);
  });

  it("shows the count in step with the beeps", () => {
    const [b3, b2, b1] = beepTimes(run());
    expect(runView(run(), b3)).toMatchObject({ kind: "countdown", count: 3, hold: false });
    expect(runView(run(), b2)).toMatchObject({ count: 2 });
    expect(runView(run(), b1)).toMatchObject({ count: 1 });
    expect(runView(run(), 2_000)).toMatchObject({ count: 6 });
  });

  it("holds between the last beep and the start", () => {
    expect(runView(run(), 8_000)).toMatchObject({ kind: "countdown", count: null, hold: true, toStart: 2000 });
    expect(runView(run(), 9_999)).toMatchObject({ hold: true, toStart: 1 });
  });

  it("reports run progress and clamps it", () => {
    const r = run({ phase: "running", started_at: 10_000, expected_s: 20 });
    expect(runView(r, 20_000)).toEqual({ kind: "running", fraction: 0.5, remaining_s: 10 });
    expect(runView(r, 50_000)).toEqual({ kind: "running", fraction: 1, remaining_s: 0 });
    expect(runView(r, 5_000)).toMatchObject({ fraction: 0 });
    expect(runView(run({ phase: "analysing" }), 0)).toEqual({ kind: "analysing" });
    expect(runView(run({ phase: "stopping" }), 0)).toEqual({ kind: "stopping" });
  });

  it("gives a late joiner only the beeps still ahead", () => {
    const [, b2, b1] = beepTimes(run());
    expect(pendingBeeps(run(), b2 - 1)).toEqual([b2, b1]);
    expect(pendingBeeps(run(), 9_000)).toEqual([]);
    expect(pendingBeeps(run({ phase: "running" }), 0)).toEqual([]);
  });
});
