import { message } from "../lib/presentation";
// Verify: pick spots to revisit with the design loaded, measure them, then
// compare predicted and measured.

import { useState } from "react";
import { useRC } from "../store/context";
import { db } from "../lib/format";
import { JobLog, latestJob } from "./JobLog";
import { StatusMark } from "./MeasCard";
import { verifyOffer, verifyPlanBody, verifyRunsOf } from "../lib/setup";
import { IRedo } from "./icons";

export function VerifyView() {
  const { state, send, transport, dispatch } = useRC();
  const snap = state.snap!;
  const v = snap.verify;
  const loaded = snap.loaded;
  const d = snap.designs.find((x) => x.id === loaded?.design);
  const candidates = d?.position_guidance
    ? Object.entries(d.position_guidance).flatMap(([id, g]) => g.xyz ? [{ id, role: g.role }] : [])
    : snap.measurements.filter((m) => m.include && m.status === "good" && d?.positions.includes(m.id));
  const [picked, setPicked] = useState<string[] | null>(null);
  const job = latestJob(snap.jobs, "verify");
  // A run counts for the plan only when it was made with the plan's bundle loaded.
  const doneOf = (id: string) => verifyRunsOf(snap.measurements, v, id);
  const measured = v ? v.plan.filter((p) => doneOf(p).some((m) => m.status === "good")).length : 0;
  const measure = (offer?: { id: string; lower_db: number } | null) => {
    dispatch({ type: "tab", tab: "remote" });
    void send("/api/measure", offer ? { now: true, redo: offer.id, lower_db: offer.lower_db } : { now: true });
  };
  const plan = (positions?: string[]) => {
    if (!loaded) return;
    void send("/api/verify/plan", verifyPlanBody(loaded, positions));
  };
  return (
    <section className="rc-pane rc-verify">
      <div className="rc-pane-head">
        <h2>Verify</h2>
        <p className="rc-muted rc-small">
          Verify level · <span className="rc-num">{db(snap.setup.verify_level_dbfs, 0)}</span> dBFS
        </p>
      </div>
      {loaded?.verify_note && <p className="rc-warn-text">{message(loaded.verify_note, "Check the playback routes before verifying.")}</p>}
      {loaded?.pair_warning && <p className="rc-warn-text">{message(loaded.pair_warning, "Review the speaker pairing before verifying.")}</p>}
      {!loaded && !v && <p className="rc-muted">Load a design first.</p>}
      {loaded && (!v || v.design !== loaded.design || v.variant !== loaded.variant || !!v.blocked?.length) && (
        <div className="rc-card rc-stack">
          <p>Spots to verify with <span className="rc-num">{loaded.design}-{loaded.variant}</span></p>
          <p className="rc-small rc-muted">By default: the centre plus the three included spread spots farthest apart.</p>
          <ul className="rc-checklist">
            {candidates.map((m) => (
              <li key={m.id}>
                <label className="rc-switch">
                  <input type="checkbox" checked={picked?.includes(m.id) ?? false}
                    onChange={(e) => setPicked(e.target.checked ? [...(picked ?? []), m.id] : (picked ?? []).filter((x) => x !== m.id))} />
                  <span className="rc-num">{m.id}</span>
                  <span className="rc-muted rc-small">{m.role}</span>
                </label>
              </li>
            ))}
          </ul>
          <div className="rc-row rc-wrap">
            <button type="button" className="rc-btn rc-primary" disabled={!!snap.run} onClick={() => plan()}>Use the default spots</button>
            <button type="button" className="rc-btn" disabled={!picked?.length || !!snap.run} onClick={() => plan(picked ?? [])}>Use {picked?.length ?? 0} picked</button>
          </div>
        </div>
      )}
      {v && (
        <div className="rc-card rc-stack">
          <div className="rc-row rc-wrap">
            <h3>Plan for <span className="rc-num">{v.design}-{v.variant}</span></h3>
            <span className="rc-muted rc-small">{measured} of {v.plan.length} measured</span>
          </div>
          <ul className="rc-list">
            {v.plan.map((id) => {
              const r = doneOf(id).at(-1);
              const isNext = snap.next?.verify_of === id;
              const offer = verifyOffer(snap, id);
              return (
                <li key={id} className="rc-meas-row">
                  {r ? <StatusMark m={r} /> : <span className="rc-mark" />}
                  <span className="rc-num">{id}</span>
                  <span className="rc-muted rc-small">{v.blocked?.includes(id) ? "Original position unavailable" : r ? `measured as ${r.id}` : isNext ? "next" : "to do"}</span>
                  {offer && (
                    <button type="button" className="rc-btn rc-small-btn" disabled={!!snap.run}
                      onClick={() => measure(offer)}>
                      <IRedo /> Retry {offer.lower_db.toFixed(1)} dB lower
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
          {snap.next?.role === "verify" && (
            <div className="rc-only-narrow">
              <button type="button" className="rc-btn rc-big" disabled={!!snap.run} onClick={() => measure(verifyOffer(snap, snap.next?.verify_of))}>Measure {snap.next.verify_of}</button>
            </div>
          )}
          <div>
            <button type="button" className="rc-btn rc-primary" disabled={!measured || job?.status === "running" || !!snap.run} onClick={() => void send("/api/verify/analyse", {})}>
              {job?.status === "running" ? "Analysing" : "Analyse"}
            </button>
          </div>
        </div>
      )}
      <JobLog job={job} />
      {v?.png && (
        <div className="rc-card rc-stack">
          <h3>Predicted and measured</h3>
          <img className="rc-report-img" src={transport.fileUrl(v.png)} alt="Predicted and measured responses" />
          {v.json && <a className="rc-link rc-small" href={transport.fileUrl(v.json)} download="roomcal-verification.json">Save verification data</a>}
        </div>
      )}
    </section>
  );
}
