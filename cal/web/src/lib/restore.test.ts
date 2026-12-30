import { describe, expect, it } from "vitest";
import type { Job, Snapshot } from "../contract";
import { currentText, isUnload, refusalText, restoreChanges, restoreOutcome } from "./restore";

const loaded = (rev: string): Snapshot["loaded"] => ({ design: "d02", variant: "full", at: 1, boost_db: -3, calibration_revision: rev, verify_atten_db: 0 });

describe("restore", () => {
  it("names what is loaded now only when the revision matches", () => {
    expect(currentText({ loaded: loaded("r2") }, { revision: "r2" })).toBe("d02-full");
    expect(currentText({ loaded: loaded("r2") }, { revision: "r3" })).toBe("the calibration at revision r3");
    expect(currentText({ loaded: null }, { revision: "r3" })).toMatch(/r3/);
  });

  it("says what changes for a reload and for an unload", () => {
    const load = restoreChanges({ loaded: loaded("r2") }, { available: true, label: "d01-full", revision: "r2" });
    expect(load[0]).toBe("Audivane DSP loads d01-full as room calibration in place of d02-full. It starts enabled.");
    const none = { available: true, label: "No calibration", revision: "r2" };
    expect(isUnload(none)).toBe(true);
    expect(restoreChanges({ loaded: loaded("r2") }, none)[0]).toMatch(/^Audivane DSP unloads d02-full/);
    for (const t of [...load, ...restoreChanges({ loaded: null }, none)]) expect(t).not.toContain(String.fromCharCode(0x2014));
  });

  it("reports refusals with the server's reason first", () => {
    expect(refusalText("changed", "the bundle file changed")).toBe("Restore refused: the bundle file changed");
    expect(refusalText("changed")).toMatch(/changed since/);
    // A network failure says the outcome is unknown, even with a detail.
    expect(refusalText("network", "TypeError: Failed to fetch")).toMatch(/outcome is unknown.*Check what is loaded now/);
    expect(refusalText("weird")).toBe("Restore refused (weird).");
  });

  it("follows only the job the restore reply named", () => {
    const j = (id: string, status: Job["status"], error: string | null = null): Job => ({ id, kind: "load", status, started: 1, error });
    // Not in the snapshot yet, or running: started.
    expect(restoreOutcome([], "load-7").tone).toBe("warn");
    expect(restoreOutcome([j("load-7", "running")], "load-7").tone).toBe("warn");
    // Finished before the reply arrived: the real outcome.
    expect(restoreOutcome([j("load-7", "failed", "bundle file changed")], "load-7"))
      .toEqual({ tone: "bad", text: "Restore failed: bundle file changed. Check the active calibration in Audivane DSP." });
    expect(restoreOutcome([j("load-7", "done")], "load-7")).toEqual({ tone: "ok", text: "Restored." });
    // Another client's newer load does not count.
    expect(restoreOutcome([j("load-8", "done"), j("load-7", "failed")], "load-7").tone).toBe("bad");
    expect(restoreOutcome([j("load-8", "failed")], "load-7").tone).toBe("warn");
  });
});
