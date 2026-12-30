import { describe, expect, it } from "vitest";
import {
  buildEarCommands, buildEarScript, earScriptName, shellQuote, summarizeCapture, validateEarPlan,
  type EarPlanInput,
} from "./ears";

const base = (p: Partial<EarPlanInput> = {}): EarPlanInput => ({
  mode: "demo", kind: "brir", placement: "open_entrance",
  outDir: "ears/demo-1", setupId: "desk-1",
  positions: [{ az: "0", el: "0", metres: "1.5" }, { az: "90", el: "-10", metres: "2" }],
  calLeft: "", calRight: "", gainNote: "", gateStart: "", gateEnd: "",
  ...p,
});
const plan = (p: Partial<EarPlanInput> = {}) => {
  const r = validateEarPlan(base(p));
  expect(r.errors).toEqual([]);
  return r.plan!;
};

describe("ear plan validation", () => {
  it("builds a demo BRIR command with repeated --position per source", () => {
    const cmds = buildEarCommands(plan());
    expect(cmds).toHaveLength(1);
    expect(cmds[0].command).toBe(
      "roomcal ears --demo --out ears/demo-1 --kind brir --placement open_entrance --setup-id desk-1 --position 0 0 1.5 --position 90 -10 2",
    );
    expect(cmds[0].command).not.toContain("--cal-left");
    expect(cmds[0].command).not.toContain("--gate-ms");
  });

  it("requires a setup identifier with a CLI-safe shape", () => {
    expect(validateEarPlan(base({ setupId: " " })).errors.join(" ")).toMatch(/Setup identifier is required/);
    expect(validateEarPlan(base({ setupId: "-x" })).errors.join(" ")).toMatch(/Setup identifier/);
    expect(validateEarPlan(base({ setupId: "a b" })).errors.join(" ")).toMatch(/Setup identifier/);
    expect(validateEarPlan(base({ setupId: "a".repeat(65) })).errors.join(" ")).toMatch(/Setup identifier/);
  });

  it("rejects out-of-range and duplicate positions", () => {
    expect(validateEarPlan(base({ positions: [{ az: "181", el: "0", metres: "1" }] })).errors.join(" ")).toMatch(/azimuth/);
    expect(validateEarPlan(base({ positions: [{ az: "0", el: "-91", metres: "1" }] })).errors.join(" ")).toMatch(/elevation/);
    expect(validateEarPlan(base({ positions: [{ az: "0", el: "0", metres: "0" }] })).errors.join(" ")).toMatch(/distance/);
    expect(validateEarPlan(base({ positions: [{ az: "", el: "0", metres: "1" }] })).errors.join(" ")).toMatch(/needs a number/);
    const dup = { az: "0", el: "0", metres: "1" };
    expect(validateEarPlan(base({ positions: [dup, dup] })).errors.join(" ")).toMatch(/repeats/);
    expect(validateEarPlan(base({ positions: [] })).errors.join(" ")).toMatch(/exactly 2/);
    expect(validateEarPlan(base({ positions: [dup] })).errors.join(" ")).toMatch(/exactly 2/);
    expect(validateEarPlan(base({ positions: [dup, dup, dup] })).errors.join(" ")).toMatch(/exactly 2/);
  });

  it("generate mode needs both calibration files and a gain note", () => {
    const gen = { mode: "generate" as const, calLeft: "cal-l.txt", calRight: "cal-r.txt", gainNote: "amp at 9 o'clock" };
    expect(validateEarPlan(base({ mode: "generate" })).errors.join(" ")).toMatch(/Left calibration/);
    expect(validateEarPlan(base({ ...gen, gainNote: "" })).errors.join(" ")).toMatch(/Gain note/);
    const cmd = buildEarCommands(plan(gen))[0].command;
    expect(cmd).toContain("--generate");
    expect(cmd).toContain("--cal-left cal-l.txt --cal-right cal-r.txt");
    expect(cmd).toContain("--gain-note 'amp at 9 o'\\''clock'");
    expect(cmd).not.toContain("--demo");
  });

  const onePos = [{ az: "10", el: "5", metres: "1.5" }];

  it("direction/reference form a pair and require a sane gate", () => {
    expect(validateEarPlan(base({ kind: "direction", positions: onePos })).errors.join(" ")).toMatch(/Gate start/);
    expect(validateEarPlan(base({ kind: "direction", positions: onePos, gateStart: "55", gateEnd: "5" })).errors.join(" ")).toMatch(/at least 1 ms wide/);
    expect(validateEarPlan(base({ kind: "direction", positions: onePos, gateStart: "5", gateEnd: "5.5" })).errors.join(" ")).toMatch(/at least 1 ms wide/);
    expect(validateEarPlan(base({ kind: "direction", positions: onePos, gateStart: "5", gateEnd: "501" })).errors.join(" ")).toMatch(/at most 500 ms/);
    // Exactly one source position per command of the pair.
    expect(validateEarPlan(base({ kind: "direction", gateStart: "0", gateEnd: "10" })).errors.join(" ")).toMatch(/exactly 1 source/);
    expect(validateEarPlan(base({ kind: "reference", positions: [], gateStart: "0", gateEnd: "10" })).errors.join(" ")).toMatch(/exactly 1 source/);
    expect(validateEarPlan(base({ kind: "direction", positions: onePos, gateStart: "0", gateEnd: "31" })).errors.join(" ")).toMatch(/30 ms wide/);
    const cmds = buildEarCommands(plan({ kind: "direction", positions: onePos, gateStart: "0", gateEnd: "10" }));
    expect(cmds.map((c) => c.kind)).toEqual(["direction", "reference"]);
    expect(cmds[0].command).toContain("--out ears/demo-1/direction --kind direction");
    expect(cmds[1].command).toContain("--out ears/demo-1/reference --kind reference");
    for (const c of cmds) {
      expect(c.command).toContain("--gate-ms 0 10");
      expect(c.command).toContain("--setup-id desk-1");
      expect(c.command).toContain("--position 10 5 1.5");
    }
    // Starting from reference yields the same pair, reference first.
    const rev = buildEarCommands(plan({ kind: "reference", positions: onePos, gateStart: "0", gateEnd: "10" }));
    expect(rev.map((c) => c.kind)).toEqual(["reference", "direction"]);
    expect(rev[0].command).toContain("--out ears/demo-1/reference");
    // The parent folder must not already end in /direction or /reference.
    expect(validateEarPlan(base({ kind: "direction", positions: onePos, gateStart: "0", gateEnd: "10", outDir: "ears/demo-1/direction" })).errors.join(" ")).toMatch(/parent output folder/);
  });

  it("brir/headphone never carry a gate even if gate text is present", () => {
    const cmd = buildEarCommands(plan({ kind: "headphone", gateStart: "0", gateEnd: "10" }))[0].command;
    expect(cmd).toContain("--kind headphone");
    expect(cmd).not.toContain("--gate-ms");
  });
});

describe("shell safety", () => {
  it("single-quotes anything outside a safe token set", () => {
    expect(shellQuote("plain-1.txt")).toBe("plain-1.txt");
    expect(shellQuote("a b")).toBe("'a b'");
    expect(shellQuote("$(rm -rf /)")).toBe("'$(rm -rf /)'");
    expect(shellQuote("`id`")).toBe("'`id`'");
    expect(shellQuote("it's")).toBe("'it'\\''s'");
    expect(shellQuote("a;b|c&&d>e")).toBe("'a;b|c&&d>e'");
    expect(shellQuote('say "hi"')).toBe('\'say "hi"\'');
  });

  it("quoted injection stays inside one argument of the command", () => {
    const evil = "x'; rm -rf /; echo '";
    const cmd = buildEarCommands(plan({ mode: "generate", calLeft: "l.txt", calRight: "r.txt", gainNote: evil }))[0].command;
    // The payload is one single-quoted token: no unquoted separator appears.
    expect(cmd).toContain(`--gain-note 'x'\\''; rm -rf /; echo '\\'''`);
    expect(cmd.startsWith("roomcal ears --generate")).toBe(true);
  });

  it("rejects values that could smuggle lines or CLI options", () => {
    const g = { mode: "generate" as const, calLeft: "l.txt", calRight: "r.txt", gainNote: "ok" };
    expect(validateEarPlan(base({ ...g, gainNote: "ok\nrm -rf /" })).errors.join(" ")).toMatch(/line breaks/);
    expect(validateEarPlan(base({ ...g, gainNote: "-rf" })).errors.join(" ")).toMatch(/must not start/);
    expect(validateEarPlan(base({ ...g, calLeft: "--demo" })).errors.join(" ")).toMatch(/must not start/);
    expect(validateEarPlan(base({ outDir: "ears/x\ny" })).errors.join(" ")).toMatch(/line breaks/);
    expect(validateEarPlan(base({ outDir: "-rf" })).errors.join(" ")).toMatch(/must not start/);
  });
});

describe("downloadable script", () => {
  it("heads a demo script as demo and a generate script as real stimulus-only", () => {
    const demo = buildEarScript(plan());
    expect(demo.startsWith("#!/bin/sh\n")).toBe(true);
    expect(demo).toContain("DEMO command");
    expect(demo).toContain("not a measurement");
    expect(demo).toContain("roomcal ears --demo");
    expect(earScriptName(plan())).toBe("roomcal-ears-demo.sh");

    const real = plan({ mode: "generate", calLeft: "l.txt", calRight: "r.txt", gainNote: "note", kind: "direction", positions: [{ az: "0", el: "0", metres: "1.5" }], gateStart: "0", gateEnd: "10" });
    const script = buildEarScript(real);
    expect(script).toContain("REAL stimulus command");
    expect(script).toContain("does not play or record");
    expect(script).toContain("--out must be a new folder");
    expect(script).toContain("roomcal ears --generate --out ears/demo-1/direction --kind direction");
    expect(script).toContain("roomcal ears --generate --out ears/demo-1/reference --kind reference");
    expect(earScriptName(real)).toBe("roomcal-ears-generate.sh");
  });

  it("never adds playback, volume or server commands", () => {
    const script = buildEarScript(plan({ mode: "generate", calLeft: "l.txt", calRight: "r.txt", gainNote: "note" }));
    for (const banned of ["--volume", "pw-play", "aplay", "curl", "http://", "https://"]) {
      expect(script).not.toContain(banned);
    }
  });
});

describe("capture.json summary", () => {
  const capture = JSON.stringify({
    kind: "direction", placement: "blocked_canal", setup_id: "desk-1",
    gain_note: "amp at 9 o'clock", level_db: -20,
    positions: [[0, 0, 1.5], [90, -10, 2]],
    mode: "capture", fs: 48000, pre: 0.5, passed: true, errors: [],
    channels: ["LL", "LR", "RL", "RR"], timing: "acoustic", det_ch: "LL",
    gate_ms: [5, 55], calibration_id: "cal-pair-1", drift_ppm: 1.2,
    paths: {
      LL: { peak_ms: 12.4, snr_db: 42, repeat_shift_samples: 0 },
      LR: { peak_ms: 12.9, snr_db: 40, repeat_shift_samples: 1 },
    },
    synthetic: false,
  });

  it("reads the contract fields, triple positions and per-channel paths", () => {
    const s = summarizeCapture(capture);
    expect(s.error).toBeUndefined();
    const facts = Object.fromEntries(s.facts.map((f) => [f.label, f.value]));
    expect(facts.Kind).toBe("direction");
    expect(facts.Placement).toBe("blocked_canal");
    expect(facts["Setup identifier"]).toBe("desk-1");
    expect(facts.Mode).toBe("capture");
    expect(facts["Sample rate (Hz)"]).toBe("48000");
    expect(facts["Pre (samples)"]).toBe("0.5");
    expect(facts["Gate (ms)"]).toBe("5, 55");
    expect(facts["Calibration identifier"]).toBe("cal-pair-1");
    expect(facts.Channels).toBe("LL, LR, RL, RR");
    expect(facts["Channel LL"]).toContain("SNR 42 dB");
    expect(facts["Channel LR"]).toContain("repeat shift 1");
    expect(s.positions).toEqual(["0° az, 0° el, 1.5 m", "90° az, -10° el, 2 m"]);
    expect(s.warnings.join(" ")).toMatch(/Recorded capture/);
    expect(s.warnings.join(" ")).not.toMatch(/Demo data/);
  });

  it("flags synthetic/demo data and failed captures with their errors", () => {
    const demo = summarizeCapture(JSON.stringify({ kind: "brir", placement: "open_entrance", setup_id: "d1", mode: "demo", synthetic: true, passed: false, errors: ["left channel clipped"], warnings: ["weak LR"], positions: [] }));
    expect(demo.warnings.join(" ")).toMatch(/Demo data/);
    expect(demo.warnings.join(" ")).toMatch(/left channel clipped/);
    expect(demo.warnings).toContain("weak LR");

    const failed = summarizeCapture(JSON.stringify({ kind: "brir", placement: "open_entrance", setup_id: "d1", mode: "capture", passed: false, positions: [] }));
    expect(failed.warnings.join(" ")).toMatch(/not passed/);
  });

  it("warns on missing identity fields and rejects non-JSON", () => {
    const s = summarizeCapture(JSON.stringify({ fs: 48000 }));
    expect(s.warnings.join(" ")).toMatch(/No kind/);
    expect(s.warnings.join(" ")).toMatch(/No placement/);
    expect(s.warnings.join(" ")).toMatch(/No setup identifier/);
    expect(summarizeCapture("not json").error).toMatch(/not valid JSON/);
    expect(summarizeCapture("42").error).toMatch(/JSON object/);
  });

  it("lists unknown scalar fields instead of failing (future ears.py fields)", () => {
    const s = summarizeCapture(JSON.stringify({ kind: "headphone", placement: "open_entrance", setup_id: "h1", positions: [[0, 0, 1]], future_field: "hello", future_n: 7 }));
    const facts = Object.fromEntries(s.facts.map((f) => [f.label, f.value]));
    expect(facts.future_field).toBe("hello");
    expect(facts.future_n).toBe("7");
    expect(s.positions).toEqual(["0° az, 0° el, 1 m"]);
  });
});
