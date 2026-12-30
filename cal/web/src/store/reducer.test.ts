import { describe, expect, it } from "vitest";
import fixture from "../fixtures/snapshot.json";
import type { Snapshot } from "../contract";
import { initial, reduce, viewStep, JOB_LINES } from "./reducer";

const snap = (patch: Partial<Snapshot> = {}): Snapshot => ({ ...(fixture as unknown as Snapshot), ...patch });

describe("reducer", () => {
  it("keeps the clock offset from each snapshot", () => {
    const s = reduce(initial(), { type: "snapshot", snap: snap({ server_time: 10_000 }), now: 9_000 });
    expect(s.offset).toBe(1000);
    expect(s.synced).toBe(true);
  });

  it("drops older revs on the same connection and takes any rev after a reconnect", () => {
    let s = reduce(initial(), { type: "snapshot", snap: snap({ rev: 10 }), now: 0 });
    const same = reduce(s, { type: "snapshot", snap: snap({ rev: 9 }), now: 0 });
    expect(same).toBe(s);
    s = reduce(s, { type: "conn", conn: "down" });
    s = reduce(s, { type: "conn", conn: "open" });
    s = reduce(s, { type: "snapshot", snap: snap({ rev: 1 }), now: 0 });
    expect(s.snap!.rev).toBe(1);
  });

  it("keeps the event stream's id only while it is open", () => {
    let s = reduce(initial(), { type: "conn", conn: "open" });
    s = reduce(s, { type: "hello", id: "c1" });
    expect(s.stream).toBe("c1");
    s = reduce(s, { type: "conn", conn: "down" });
    expect(s.stream).toBeNull();
  });

  it("clears a selection whose measurement is gone", () => {
    let s = reduce(initial(), { type: "snapshot", snap: snap({ rev: 1 }), now: 0 });
    s = reduce(s, { type: "select", id: "p02" });
    expect(s.selected).toBe("p02");
    const base = snap();
    s = reduce(s, { type: "snapshot", snap: { ...base, rev: 2, measurements: base.measurements.filter((m) => m.id !== "p02") }, now: 0 });
    expect(s.selected).toBeNull();
  });

  it("follows the server step unless the user picked one, and drops the pick when the server moves", () => {
    let s = reduce(initial(), { type: "snapshot", snap: snap({ rev: 1, step: "spread" }), now: 0 });
    expect(viewStep(s)).toBe("spread");
    s = reduce(s, { type: "view", step: "design" });
    expect(viewStep(s)).toBe("design");
    expect(s.tab).toBe("step");
    s = reduce(s, { type: "snapshot", snap: snap({ rev: 2, step: "spread" }), now: 0 });
    expect(viewStep(s)).toBe("design");
    s = reduce(s, { type: "snapshot", snap: snap({ rev: 3, step: "seat" }), now: 0 });
    expect(viewStep(s)).toBe("seat");
  });

  it("keeps ears independent of room progress until a room step is selected", () => {
    let s = reduce(initial(), { type: "snapshot", snap: snap({ rev: 1, step: "seat" }), now: 0 });
    s = reduce(s, { type: "tab", tab: "ears" });
    expect(viewStep(s)).toBe("seat");
    s = reduce(s, { type: "snapshot", snap: snap({ rev: 2, step: "spread" }), now: 0 });
    expect(s.tab).toBe("ears");
    expect(viewStep(s)).toBe("spread");
    s = reduce(s, { type: "view", step: "setup" });
    expect(s.tab).toBe("step");
    expect(viewStep(s)).toBe("setup");
  });

  it("caps job lines and toasts", () => {
    let s = initial();
    for (let i = 0; i < JOB_LINES + 20; i++) s = reduce(s, { type: "job", e: { id: "d1", line: `l${i}` } });
    expect(s.jobLines.d1.length).toBe(JOB_LINES);
    expect(s.jobLines.d1.at(-1)).toBe(`l${JOB_LINES + 19}`);
    for (let i = 0; i < 5; i++) s = reduce(s, { type: "toast", text: `t${i}`, id: i });
    expect(s.toasts.map((t) => t.id)).toEqual([2, 3, 4]);
    s = reduce(s, { type: "dismiss", id: 3 });
    expect(s.toasts.map((t) => t.id)).toEqual([2, 4]);
  });
});
