// Countdown and run timing, in server time. The client keeps
// offset = server_time - Date.now() from each snapshot.

import type { Snapshot } from "../contract";

export type Run = NonNullable<Snapshot["run"]>;

/** Length of each cue beep. The last beep ends at cue_until. */
export const BEEP_MS = 140;
export const BEEPS = 3;

export function serverNow(offset: number, clientNow: number): number {
  return clientNow + offset;
}

export type RunView =
  | { kind: "countdown"; count: number | null; toStart: number; hold: boolean }
  | { kind: "running"; fraction: number; remaining_s: number }
  | { kind: "analysing" }
  | { kind: "stopping" };

/**
 * What the remote view shows for a run at server time `t`.
 * - countdown: `count` is 3, 2, 1 in step with the beeps, larger numbers
 *   before them, and null in the hold window between cue_until and starts_at.
 * - running: progress from started_at over expected_s.
 */
export function runView(run: Run, t: number): RunView {
  if (run.phase === "analysing") return { kind: "analysing" };
  if (run.phase === "stopping") return { kind: "stopping" };
  if (run.phase === "running") {
    const start = run.started_at ?? run.starts_at;
    const total = Math.max(run.expected_s * 1000, 1);
    const el = Math.max(0, t - start);
    return { kind: "running", fraction: Math.min(1, el / total), remaining_s: Math.max(0, Math.ceil((total - el) / 1000)) };
  }
  const toStart = Math.max(0, run.starts_at - t);
  if (t >= run.cue_until) return { kind: "countdown", count: null, toStart, hold: true };
  const toCue = run.cue_until - t;
  return { kind: "countdown", count: Math.max(1, Math.ceil(toCue / 1000)), toStart, hold: false };
}

/** Server times at which beeps 3, 2 and 1 start; beep 1 ends at cue_until. */
export function beepTimes(run: Run): number[] {
  return Array.from({ length: BEEPS }, (_, i) => run.cue_until - (BEEPS - 1 - i) * 1000 - BEEP_MS);
}

/** Beeps still ahead of server time `t` (a late joiner hears only those). */
export function pendingBeeps(run: Run, t: number): number[] {
  if (run.phase !== "countdown") return [];
  return beepTimes(run).filter((b) => b >= t - 20);
}
