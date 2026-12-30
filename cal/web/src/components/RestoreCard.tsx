import { message } from "../lib/presentation";
// Undo the last verified load. roomcal offers it (snapshot `restore`) only when it can
// restore faithfully; the user confirms with the changes in view, and a refusal or a
// failed job shows here, not just in a toast.

import { useEffect, useState } from "react";
import { useRC } from "../store/context";
import { latestJob } from "./JobLog";
import { currentText, isUnload, refusalText, restoreChanges, restoreOutcome, type Outcome } from "../lib/restore";
import { IWarn } from "./icons";

type Result = Outcome | null;

export function RestoreCard() {
  const { state, send } = useRC();
  const snap = state.snap!;
  const offer = snap.restore ?? null;
  // The offer the confirm was opened for: a different one closes it.
  const [open, setOpen] = useState<{ revision: string; label: string } | null>(null);
  const [result, setResult] = useState<Result>(null);
  const [sending, setSending] = useState(false);
  // The job the restore reply named; its state in each snapshot decides the result, so a
  // job that finished before the reply arrived still reports its real outcome.
  const [jobId, setJobId] = useState<string | null>(null);
  const loadJob = latestJob(snap.jobs, "load");
  const busy = !!snap.run || loadJob?.status === "running" || sending;

  useEffect(() => {
    // While the request is out, the offer changes because of it: the reply decides then.
    if (open && !sending && (!offer || !offer.available || offer.revision !== open.revision || offer.label !== open.label)) {
      setOpen(null);
      setResult({ tone: "warn", text: "What can be restored changed while this was open. Review again." });
    }
  }, [open, offer, sending]);

  const outcome = jobId ? restoreOutcome(snap.jobs, jobId) : null;
  const shown = outcome ?? result;
  // Keep a finished outcome after the job ages out of the snapshot's job list.
  const final = outcome && outcome.tone !== "warn" ? outcome : null;
  useEffect(() => {
    if (!final) return;
    setResult(final);
    setJobId(null);
  }, [final?.tone, final?.text]);

  if (!offer && !shown) return null;
  const confirm = async () => {
    if (!offer || !open) return;
    setSending(true);
    setJobId(null);
    const r = await send<{ job?: string }>("/api/restore", { revision: open.revision });
    setSending(false);
    setOpen(null);
    if (!r.ok) setResult({ tone: r.error === "network" ? "warn" : "bad", text: refusalText(r.error, r.detail) });
    else if (typeof r.job === "string") setJobId(r.job);
    else setResult({ tone: "warn", text: "Restore started, but roomcal did not name its job. Check the calibration status and what is loaded now." });
  };
  const target = offer ? (isUnload(offer) ? "No calibration" : offer.label) : "";
  return (
    <div className="rc-card rc-stack rc-restore" aria-label="Undo last load">
      <div className="rc-row rc-wrap">
        <h3>Undo last load</h3>
        {offer && <span className="rc-muted rc-small">Back to <strong>{target}</strong></span>}
      </div>
      {offer && !offer.available && (
        <p className="rc-small rc-muted">Not available{offer.reason ? `: ${message(offer.reason)}` : "."}</p>
      )}
      {offer?.available && !open && (
        <div className="rc-row rc-wrap">
          <button type="button" className="rc-btn" disabled={busy}
            onClick={() => { setResult(null); setJobId(null); setOpen({ revision: offer.revision, label: offer.label }); }}>
            Restore {target}
          </button>
          <span className="rc-muted rc-small">Now loaded: <span className="rc-num">{currentText(snap, offer)}</span></span>
        </div>
      )}
      {offer?.available && open && (
        <div className="rc-notice rc-notice-warn" role="alertdialog" aria-label={`Restore ${target}?`}>
          <IWarn />
          <div className="rc-stack">
            <p className="rc-strong">Restore {target}?</p>
            <ul className="rc-problems">
              {restoreChanges(snap, offer).map((c) => <li key={c}>{c}</li>)}
            </ul>
            <div className="rc-row rc-wrap">
              <button type="button" className="rc-btn rc-primary" disabled={busy} onClick={() => void confirm()}>
                {sending ? "Sending" : isUnload(offer) ? "Unload calibration" : `Load ${target}`}
              </button>
              <button type="button" className="rc-btn" onClick={() => setOpen(null)}>Cancel</button>
            </div>
          </div>
        </div>
      )}
      {shown && <p className={`rc-small ${shown.tone === "ok" ? "rc-ok-text" : shown.tone === "bad" ? "rc-bad-text" : "rc-warn-text"}`} role="status">{message(shown.text, "Check the current calibration in Audivane DSP.")}</p>}
    </div>
  );
}
