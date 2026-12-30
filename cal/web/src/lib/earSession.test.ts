import { describe, expect, it } from "vitest";
import { eligible, exportSelection, libraryFiles, playbackBlockers, type EarSession, type EarTake } from "./earSession";

function take(id: string, kind: EarTake["kind"], az = 30): EarTake {
  return {
    id, kind, mode: "demo", placement: "open_entrance", setup_id: "desk", positions: [[az, 0, 1]],
    passed: true, errors: [], warnings: [], paths: {}, files: {},
  };
}

describe("ear exports", () => {
  const open = take("open", "brir");
  const blocked = { ...open, id: "blocked", placement: "blocked_canal" as const };
  it("orders the open path first and excludes mismatched inputs", () => {
    expect(exportSelection("transfer", [blocked, open]).ids).toEqual(["open", "blocked"]);
    for (const patch of [{ setup_id: "other" }, { mode: "capture" as const }, { positions: [[0, 0, 1]] }, { passed: false }]) {
      expect(exportSelection("transfer", [open, { ...blocked, ...patch }]).ids).toBeUndefined();
    }
    expect(eligible({ ...open, mode: "generate" }, "transfer")).toBe(false);
  });
  it("requires five distinct reseats", () => {
    const seats = Array.from({ length: 5 }, (_, i) => take(String(i), "headphone"));
    expect(exportSelection("headphone", seats).ids).toHaveLength(5);
    expect(exportSelection("headphone", [seats[0], ...seats.slice(0, 4)]).ids).toBeUndefined();
  });
  const pair = (az: number) => [take("d" + az, "direction", az), take("r" + az, "reference", az)];
  it("keeps each reference with its source and defaults positive azimuth to left", () => {
    const takes = [...pair(30), ...pair(-30)].reverse();
    expect(exportSelection("hrtf", takes).ids).toEqual(["d30", "r30", "d-30", "r-30"]);
    expect(exportSelection("hrtf", takes, ["d-30", "d30"]).ids).toEqual(["d-30", "r-30", "d30", "r30"]);
  });
  it("rejects duplicate directions, missing pairs and extra references", () => {
    for (const takes of [[...pair(180), ...pair(-180)], [pair(30)[0], pair(0)[1]], [...pair(30), pair(0)[1]]]) {
      expect(exportSelection("hrtf", takes).ids).toBeUndefined();
    }
  });
});


describe("ear playback and DSP library", () => {
  const data: EarSession = {
    session: "desk", sofa: false, takes: [], exports: [],
    route: { main_device: "dac", output_pair: [0, 1], capture: { device: "adc", channels: 2, backend: "alsa" } },
  };
  it("uses one recording clock and a connected Stop button", () => {
    expect(playbackBlockers(data, false, true)).toEqual([]);
    expect(playbackBlockers(data, true, true).join()).toContain("third input");
    expect(playbackBlockers(data, false, false).join()).toContain("Stop");
    expect(playbackBlockers({ ...data, route: null, blockers: { input: "mono", route: "main" } }, false, true))
      .toEqual(["mono", "main"]);
  });
  it("keeps demos, rejected files and unsupported downloads out of the library", () => {
    const brir = { ...take("1", "brir"), files: { "ir.wav": "ir.wav" } };
    const real = { ...brir, mode: "capture" as const, synthetic: false };
    expect(libraryFiles(data, brir)).toEqual([]);
    expect(libraryFiles(data, real)).toEqual(["ir.wav"]);
    expect(libraryFiles(data, { ...real, passed: false })).toEqual([]);
    const item = { id: "2", kind: "hrtf" as const, ids: ["1", "3"], files: { "hrtf.sofa": "sofa", "hrtf.npz": "n" } };
    const direction = { ...real, kind: "direction" as const };
    const reference = { ...real, kind: "reference" as const, id: "3" };
    expect(libraryFiles({ ...data, takes: [direction, reference] }, item)).toEqual(["hrtf.sofa"]);
    expect(libraryFiles({ ...data, takes: [direction, { ...reference, synthetic: true }] }, item)).toEqual([]);
  });
  it("chooses opposite sides even with multiple positive angles", () => {
    const takes = [60, 30, -45].flatMap(az => [take("d" + az, "direction", az), take("r" + az, "reference", az)]);
    expect(exportSelection("hrtf", takes).ids?.slice(0, 4)).toEqual(["d60", "r60", "d-45", "r-45"]);
  });
});
