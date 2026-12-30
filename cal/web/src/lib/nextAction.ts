// The one clear next action for the page, derived from a snapshot.

import type { Snapshot, Step } from "../contract";

export type SetupPart = "devices" | "mic";

export type NextAction =
  | { kind: "session"; text: string }
  | { kind: "running"; text: string }
  | { kind: "setup"; part: SetupPart; text: string }
  | { kind: "recentre"; text: string; cm: number }
  | { kind: "measure"; text: string; move: string | null }
  | { kind: "step"; step: Step; text: string }
  | { kind: "done"; text: string };

const SETUP_TEXT: Record<SetupPart, string> = {
  devices: "Select speaker outputs",
  mic: "Select a mic channel",
};

const NEXT_TEXT: Record<Step, string> = {
  setup: "finish Setup",
  phase: "find the sub phase",
  seat: "measure the seat",
  spread: "spread spots around the seat",
  design: "design the filters",
  load: "load a design",
  verify: "verify at a few spots",
};

/** Setup parts that must be done before any Measure. */
export const REQUIRED: SetupPart[] = ["devices", "mic"];

export function stepOrder(s: Snapshot): Step[] {
  const steps: Step[] = ["setup"];
  if (s.setup.sub === "in_path") steps.push("phase");
  steps.push("seat", "spread", "design");
  if (s.devices?.audivane) steps.push("load");
  steps.push("verify");
  return steps;
}

export function measureBlock(s: Snapshot): string | null {
  if (!s.session) return "Open a session first";
  if (s.run) return "A run is in progress";
  if (!s.setup_done.devices) return SETUP_TEXT.devices;
  if (!s.setup_done.mic) return SETUP_TEXT.mic;
  if (!s.next) return "Nothing planned for this step";
  return null;
}

export function nextAction(s: Snapshot, viewing: Step = s.step): NextAction {
  if (!s.session) return { kind: "session", text: "Create or open a session" };
  if (s.run) return { kind: "running", text: s.run.kind === "burst" ? "Noise burst playing" : "Measuring" };
  for (const p of REQUIRED) {
    if (!s.setup_done[p]) return { kind: "setup", part: p, text: SETUP_TEXT[p] };
  }
  if (s.recentre_cm !== null) {
    return { kind: "recentre", cm: s.recentre_cm, text: `The seat run is ${Math.abs(s.recentre_cm).toFixed(1)} cm off the midline` };
  }
  if (s.next && s.step === viewing) return { kind: "measure", text: s.next.text, move: s.next.move };
  const order = stepOrder(s);
  const good = (role: string) => s.measurements.filter((m) => m.role === role && m.status === "good" && m.include).length;
  const after = (st: Step): Step | null => order[order.indexOf(st) + 1] ?? null;
  const go = (st: Step | null, text: string): NextAction =>
    st ? { kind: "step", step: st, text } : { kind: "done", text: "All steps done" };
  // The first step after `from` that is not done yet.
  const resume = (from: Step, lead: string): NextAction => {
    const rest = order.slice(order.indexOf(from) + 1).filter((st) => st !== "load" || s.designs.some((d) => d.status === "done"));
    const st = rest.find((x) => stepStatus(s, x).status !== "done") ?? null;
    return go(st, st ? `${lead} Next: ${NEXT_TEXT[st]}` : lead);
  };
  switch (viewing) {
    case "setup":
      return resume("setup", "Setup done.");
    case "phase":
      return s.setup.sub_phase ? resume("phase", `Sub phase ${s.setup.sub_phase} picked.`) : { kind: "done", text: "Pick the sub phase to continue" };
    case "seat":
      return good("seat") ? go("spread", "Seat measured. Next: spread spots around it") : { kind: "done", text: "Measure the seat" };
    case "spread":
      return go("design", `${good("spread")} spread spots measured. Next: design the filters`);
    case "design":
      if (!s.designs.some((d) => d.status === "done")) return { kind: "done", text: "Run a design" };
      return go(after("design"), after("design") === "load" ? "Design ready. Next: load it" : "Design ready. Next: verify");
    case "load":
      return s.loaded ? go("verify", "Loaded. Next: verify at a few spots") : { kind: "done", text: "Load a design" };
    case "verify":
      return { kind: "done", text: s.verify?.png ? "Verified" : "Measure the verify spots, then analyse" };
  }
}

export type StepState = "done" | "warn" | "todo";

export function stepStatus(s: Snapshot, step: Step): { status: StepState; meta: string } {
  const good = (role: string) => s.measurements.filter((m) => m.role === role && m.status === "good" && m.include).length;
  switch (step) {
    case "setup": {
      const d = s.setup_done;
      const ready = d.devices && d.mic;
      return { status: ready ? "done" : "todo", meta: ready ? "Ready" : !d.devices ? "Outputs" : "Mic" };
    }
    case "phase":
      return s.setup.sub_phase ? { status: "done", meta: `Picked ${s.setup.sub_phase}` } : { status: "todo", meta: `${good("phase")} of ${s.setup.phase_settings.length} settings` };
    case "seat":
      return good("seat") ? { status: s.recentre_cm !== null ? "warn" : "done", meta: s.recentre_cm !== null ? "Off centre" : "Measured" } : { status: "todo", meta: "Not yet" };
    case "spread": {
      const n = good("spread");
      const more = s.step === "spread" && s.next !== null;
      return { status: n >= 6 && !more ? "done" : "todo", meta: `${n} spots` };
    }
    case "design": {
      const d = s.designs.filter((x) => x.status === "done").length;
      const run = s.designs.some((x) => x.status === "running");
      return { status: d ? "done" : "todo", meta: run ? "Running" : d ? `${d} design${d > 1 ? "s" : ""}` : "Not yet" };
    }
    case "load":
      return s.loaded ? { status: "done", meta: `${s.loaded.design}-${s.loaded.variant}` } : { status: "todo", meta: "Not loaded" };
    case "verify":
      return s.verify?.png ? { status: "done", meta: "Analysed" } : { status: "todo", meta: `${good("verify")} runs` };
  }
}

