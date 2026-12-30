// Page state: the latest server snapshot plus local view state. Pure, so
// Vitest drives it directly. Step and selection live here, not in a router.

import type { JobLine, LevelEvent, Snapshot, Step } from "../contract";
import type { ConnState } from "../transport/types";

// Ears is a local workspace, never a room-calibration step sent to the server.
export type Tab = "remote" | "spots" | "step" | "ears";

export interface Toast { id: number; text: string; tone: "bad" | "warn" | "ok" }

export interface State {
  snap: Snapshot | null;
  /** server_time - Date.now() at the last snapshot. */
  offset: number;
  conn: ConnState;
  /** The open event stream's id (from its hello), null while down. */
  stream: string | null;
  /** True once a snapshot arrived on the current connection. */
  synced: boolean;
  /** The step on screen; null follows the server's step. */
  view: Step | null;
  selected: string | null;
  tab: Tab;
  plan3d: boolean;
  level: LevelEvent | null;
  jobLines: Record<string, string[]>;
  toasts: Toast[];
}

export type Action =
  | { type: "snapshot"; snap: Snapshot; now: number }
  | { type: "conn"; conn: ConnState }
  | { type: "hello"; id: string }
  | { type: "level"; e: LevelEvent }
  | { type: "job"; e: JobLine }
  | { type: "view"; step: Step | null }
  | { type: "select"; id: string | null }
  | { type: "tab"; tab: Tab }
  | { type: "plan3d"; on: boolean }
  | { type: "toast"; text: string; tone?: Toast["tone"]; id: number }
  | { type: "dismiss"; id: number };

export const JOB_LINES = 200;
export const TOASTS = 3;

export function initial(partial: Partial<State> = {}): State {
  return {
    snap: null, offset: 0, conn: "connecting", stream: null, synced: false, view: null, selected: null,
    tab: "remote", plan3d: false, level: null, jobLines: {}, toasts: [], ...partial,
  };
}

export function reduce(s: State, a: Action): State {
  switch (a.type) {
    case "snapshot": {
      // Out-of-order snapshots are dropped. A reconnect (synced false) takes
      // any rev, since a restarted server counts from zero again.
      if (s.snap && s.synced && a.snap.rev <= s.snap.rev) return s;
      const selected = s.selected && a.snap.measurements.some((m) => m.id === s.selected) ? s.selected : null;
      const view = s.view && s.snap && a.snap.step !== s.snap.step ? null : s.view;
      return { ...s, snap: a.snap, offset: a.snap.server_time - a.now, synced: true, selected, view };
    }
    case "conn":
      return { ...s, conn: a.conn, synced: a.conn === "open" ? s.synced : false, stream: a.conn === "open" ? s.stream : null };
    case "hello":
      return { ...s, stream: a.id };
    case "level":
      return { ...s, level: a.e };
    case "job": {
      const prev = s.jobLines[a.e.id] ?? [];
      const lines = [...prev, a.e.line];
      return { ...s, jobLines: { ...s.jobLines, [a.e.id]: lines.length > JOB_LINES ? lines.slice(-JOB_LINES) : lines } };
    }
    case "view":
      return { ...s, view: a.step, tab: a.step ? "step" : s.tab };
    case "select":
      return { ...s, selected: a.id };
    case "tab":
      return { ...s, tab: a.tab };
    case "plan3d":
      return { ...s, plan3d: a.on };
    case "toast":
      return { ...s, toasts: [...s.toasts, { id: a.id, text: a.text, tone: a.tone ?? "bad" }].slice(-TOASTS) };
    case "dismiss":
      return { ...s, toasts: s.toasts.filter((t) => t.id !== a.id) };
  }
}

/** The step on screen. */
export function viewStep(s: State): Step {
  return s.view ?? s.snap?.step ?? "setup";
}
