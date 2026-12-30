import { message } from "../lib/presentation";
// Load: put a design variant into Audivane DSP, then check that only Room
// calibration is on. Undo the last load from here too (RestoreCard).

import { useEffect, useState } from "react";
import type { Step } from "../contract";
import { useRC } from "../store/context";
import { ago } from "../lib/format";
import { JobLog, latestJob } from "./JobLog";
import { RestoreCard } from "./RestoreCard";

export function LoadView() {
  const { state, send, dispatch } = useRC();
  const snap = state.snap!;
  const done = snap.designs.filter((d) => d.status === "done");
  const [design, setDesign] = useState(snap.loaded?.design ?? done[0]?.id ?? "");
  const d = done.find((x) => x.id === design) ?? done[0];
  const [variant, setVariant] = useState(snap.loaded?.variant ?? d?.variants[0] ?? "");
  useEffect(() => {
    if (d && !d.variants.includes(variant)) setVariant(d.variants[0] ?? "");
  }, [d, variant]);
  const job = latestJob(snap.jobs, "load");
  const loading = job?.status === "running";
  const av = snap.devices?.audivane;
  const go = (step: Step) => {
    dispatch({ type: "view", step });
    if (step !== snap.step) void send("/api/step", { step });
  };
  return (
    <section className="rc-pane rc-load">
      <div className="rc-pane-head">
        <h2>Load</h2>
      </div>
      {!av?.running && <p className="rc-bad-text">Audivane DSP is not running. Start it, then rescan in Setup.</p>}
      {!done.length ? (
        <p className="rc-muted">No finished design yet.</p>
      ) : (
        <div className="rc-card rc-stack">
          <div className="rc-row rc-wrap">
            <label className="rc-field">
              <span>Design</span>
              <select className="rc-select" value={d?.id ?? ""} onChange={(e) => setDesign(e.target.value)}>
                {done.map((x) => <option key={x.id} value={x.id}>{x.id}</option>)}
              </select>
            </label>
            <div className="rc-field">
              <span>Variant</span>
              <div className="rc-seg" role="group" aria-label="Variant">
                {(d?.variants ?? []).map((v) => <button key={v} type="button" aria-pressed={variant === v} onClick={() => setVariant(v)}>{v}</button>)}
              </div>
            </div>
          </div>
          <div className="rc-row rc-wrap">
            <button type="button" className="rc-btn rc-primary rc-big" disabled={!d || !variant || loading || !!snap.run || !av?.running}
              onClick={() => { void send("/api/load", { design: d!.id, variant }); }}>
              {loading ? "Loading" : `Load ${d?.id}-${variant}`}
            </button>
            {snap.loaded && <span className="rc-small">Loaded <span className="rc-num">{snap.loaded.design}-{snap.loaded.variant}</span>, {ago(snap.loaded.at, snap.server_time)}</span>}
          </div>
        </div>
      )}
      {snap.loaded?.pair_warning && <p className="rc-warn-text">{message(snap.loaded.pair_warning, "Review the speaker pairing before verifying.")}</p>}
      <RestoreCard />
      <JobLog job={job} />
      {snap.loaded && job?.status === "done" && (
        <div className="rc-card rc-stack">
          <div>
            <button type="button" className="rc-btn rc-primary" onClick={() => go("verify")}>Go to Verify</button>
          </div>
        </div>
      )}
    </section>
  );
}
