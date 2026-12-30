// Restore (undo the last verified load): what the confirm shows and how a refusal
// reads. Pure. The server decides whether a restore is possible (snapshot `restore`)
// and checks again when asked; the page only asks with the user's explicit confirm.

import type { Job, RestoreOffer, Snapshot } from "../contract";

export const NO_CALIBRATION_LABEL = "No calibration";

export function isUnload(o: Pick<RestoreOffer, "label">): boolean {
  return o.label.trim().toLowerCase() === NO_CALIBRATION_LABEL.toLowerCase();
}

/** What is loaded now, as far as this session knows. */
export function currentText(snap: Pick<Snapshot, "loaded">, o: Pick<RestoreOffer, "revision">): string {
  const lo = snap.loaded;
  if (lo && lo.calibration_revision === o.revision) return `${lo.design}-${lo.variant}`;
  return `the calibration at revision ${o.revision}`;
}

/** The changes a confirm lists, in order. */
export function restoreChanges(snap: Pick<Snapshot, "loaded">, o: RestoreOffer): string[] {
  const now = currentText(snap, o);
  const out = isUnload(o)
    ? [`Audivane DSP unloads ${now}. No room calibration stays loaded.`]
    : [`Audivane DSP loads ${o.label} as room calibration in place of ${now}. It starts enabled.`];
  out.push("Verify runs made under the current calibration do not count for the restored one.");
  out.push("roomcal checks first that Audivane still has the current calibration and refuses if it changed. It cannot stop another app changing it at the same moment.");
  return out;
}

/** A refusal or failure of POST /api/restore, in words. */
export function refusalText(error: string, detail?: string | null): string {
  // A lost connection does not tell whether the request reached roomcal.
  if (error === "network") return "Could not reach roomcal, so the outcome is unknown: the restore may have started. Check what is loaded now.";
  if (detail) return `Restore refused: ${detail}`;
  switch (error) {
    case "changed":
    case "stale":
      return "Restore refused: Audivane's calibration changed since roomcal last checked. Review again.";
    case "busy":
      return "Restore refused: a run or load is in progress.";
    case "unavailable":
    case "not_found":
      return "Restore refused: there is nothing roomcal can restore faithfully now.";
    default:
      return `Restore refused (${error}).`;
  }
}

export type Outcome = { tone: "ok" | "bad" | "warn"; text: string };

/** How the restore job `id` (from the POST reply) stands in the snapshot's jobs: finished
 * (done or failed), else still running or not in the snapshot yet. Only that job counts,
 * not another client's load. */
export function restoreOutcome(jobs: Job[], id: string): Outcome {
  const j = jobs.find((x) => x.id === id);
  if (j?.status === "done") return { tone: "ok", text: "Restored." };
  if (j?.status === "failed") return { tone: "bad", text: `Restore failed${j.error ? `: ${j.error.replace(/\.+$/, "")}` : ""}. Check the active calibration in Audivane DSP.` };
  return { tone: "warn", text: "Restore started. The calibration status shows its progress." };
}
