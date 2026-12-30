import { describe, expect, it } from "vitest";
import fixture from "../fixtures/snapshot.json";
import type { BurstResult, Snapshot } from "../contract";
import { EQUILATERAL, playbackIssue, polarToXyz, suggestLevel, suggestMicChannel, targetsOf, xyzToPolar } from "./setup";

const base = () => JSON.parse(JSON.stringify(fixture)) as Snapshot;
const burst = (p: Partial<BurstResult>): BurstResult => ({
  at: 0, target: "L", level_dbfs: -40, peak_dbfs: [-30, -78], noise_dbfs: [-70, -79], mic_snr_db: 40, clip: false, advice: "ok", ...p,
});

describe("setup helpers", () => {
  it("lists routed targets in L, R, S order", () => {
    const s = base();
    s.setup.playback.targets = { S: [{ device: "master", channel: 2 }], R: [{ device: "master", channel: 1 }], L: [{ device: "master", channel: 0 }], X: [] };
    expect(targetsOf(s.setup)).toEqual(["L", "R", "S"]);
  });

  it("suggests the channel that rose most, only when it clearly rose", () => {
    expect(suggestMicChannel(burst({ peak_dbfs: [-70, -30, -60], noise_dbfs: [-72, -75, -70] }))).toBe(1);
    expect(suggestMicChannel(burst({ peak_dbfs: [-70, -71], noise_dbfs: [-72, -75] }))).toBeNull();
  });

  it("suggests a sweep level from the loudest speaker, within the cap", () => {
    const s = base();
    s.setup.capture.mic_ch = 0;
    s.checks.level = { L: burst({ peak_dbfs: [-34, -78] }), R: burst({ target: "R", peak_dbfs: [-30, -78] }) };
    // R is louder: -40 + (-18 - -30) = -28.
    expect(suggestLevel(s)).toBe(-28);
    s.checks.level = { L: burst({ peak_dbfs: [-80, -78] }), R: burst({ target: "R", peak_dbfs: [-80, -78] }) };
    expect(suggestLevel(s)).toBe(s.safety.max_dbfs);
    s.checks.level = { L: burst({ advice: "check_wiring" }) };
    expect(suggestLevel(s)).toBeNull();
  });

  it("never suggests more gain for a silent channel, even alongside a quiet speaker", () => {
    const s = base();
    s.setup.capture.mic_ch = 0;
    const silent = burst({ peak_dbfs: [-200, -36], snr_db: [60, 24], advice: "louder" });
    s.checks.level = { L: silent, R: burst({ peak_dbfs: [-40, -32] }) };
    expect(suggestLevel(s)).toBeNull();
    expect(suggestMicChannel(silent)).toBe(1);
    expect(suggestMicChannel({ ...silent, peak_dbfs: [-200, -200] })).toBeNull();
  });

  it("distinguishes unavailable, disabled and muted playback", () => {
    const s = base();
    const dsp = s.devices!.audivane!;
    dsp.muted = true;
    expect(playbackIssue(s)).toContain("unmute Audivane");
    dsp.hardware_muted = true;
    expect(playbackIssue(s)).toMatch(/amplifier down.*system mixer.*reopen the output in Audivane.*rescan/);
    dsp.muted = false;
    expect(playbackIssue(s)).toContain("system mixer");
    dsp.dsp_enabled = false;
    expect(playbackIssue(s)).toContain("Turn on DSP");
    dsp.running = false;
    expect(playbackIssue(s)).toContain("unavailable");
  });

  it("converts speaker polar entry both ways", () => {
    expect(EQUILATERAL.L).toEqual({ x: -100, y: 173.2, z: 0 });
    const p = polarToXyz(250, 25, 12);
    const q = xyzToPolar(p);
    expect(q.dist).toBeCloseTo(250, 0);
    expect(q.angle).toBeCloseTo(25, 0);
    expect(q.height).toBe(12);
  });
});
