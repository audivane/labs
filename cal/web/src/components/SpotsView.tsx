// Seat and Spread: plan and side views, the measurement list with role
// edits, and the selected spot's detail.

import { lazy, Suspense, useEffect, useRef } from "react";
import type { Setup } from "../contract";
import { useRC } from "../store/context";
import { viewStep } from "../store/reducer";
import type { Layout } from "./RoomCal";
import { PlanView } from "./PlanView";
import { SideView } from "./SideView";
import { MeasList } from "./MeasList";
import { SpotDetail } from "./SpotDetail";
import { ICube, IPlan, IWarn } from "./icons";

// three.js loads only when the 3D view is first opened.
const View3D = lazy(() => import("./View3D"));

export function SpotsView({ layout }: { layout: Layout }) {
  const { state, dispatch, send } = useRC();
  const snap = state.snap!;
  const step = viewStep(state);
  const sel = snap.measurements.find((m) => m.id === state.selected) ?? null;
  const detailRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (sel && layout === "narrow") detailRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [sel?.id, layout]);
  const seat = snap.measurements.filter((m) => m.role === "seat" && m.status === "good" && m.include).length;
  const spread = snap.measurements.filter((m) => m.role === "spread" && m.status === "good" && m.include).length;
  const title = step === "seat" ? "Seat" : step === "spread" ? "Spread" : "Spots";
  return (
    <section className="rc-pane rc-spots">
      <div className="rc-pane-head">
        <h2>{title}</h2>
        <span className="rc-muted rc-small">{seat} seat, {spread} spread in use</span>
        {step === "seat" && <p className="rc-muted rc-small">Place the mic at ear height.</p>}
      </div>
      {snap.recentre_cm !== null && (
        <div className="rc-notice rc-notice-warn">
          <IWarn />
          <div className="rc-stack">
            <p className="rc-small">The seat run looks {Math.abs(snap.recentre_cm).toFixed(1)} cm {snap.recentre_cm > 0 ? "right" : "left"} of the midline. Keep it, or redo it centred.</p>
            <div className="rc-row rc-wrap">
              <button type="button" className="rc-btn rc-small-btn" onClick={() => void send("/api/recentre", { keep: true })}>Keep this seat</button>
              <button type="button" className="rc-btn rc-small-btn rc-primary" onClick={() => void send("/api/recentre", { keep: false })}>Redo on the midline</button>
            </div>
          </div>
        </div>
      )}
      {step === "spread" && <PatternControls />}
      <div className={`rc-spots-grid rc-spots-${layout}`}>
        <div className="rc-spots-views">
          {layout !== "narrow" && (
            <div className="rc-seg rc-viewtoggle" role="group" aria-label="View">
              <button type="button" aria-pressed={!state.plan3d} onClick={() => dispatch({ type: "plan3d", on: false })}><IPlan /> Plan</button>
              <button type="button" aria-pressed={state.plan3d} onClick={() => dispatch({ type: "plan3d", on: true })}><ICube /> 3D</button>
            </div>
          )}
          {layout !== "narrow" && state.plan3d ? (
            <Suspense fallback={<p className="rc-muted rc-small">Loading 3D view</p>}>
              <View3D />
            </Suspense>
          ) : (
            <PlanView height={layout === "narrow" ? undefined : 460} />
          )}
          <details className="rc-details" open={layout !== "narrow"}>
            <summary>Side view</summary>
            <SideView />
          </details>
        </div>
        <div className="rc-spots-side" ref={detailRef}>
          {sel && <SpotDetail m={sel} onClose={() => dispatch({ type: "select", id: null })} />}
          <MeasList roles={step === "seat" || step === "spread" ? ["seat", "spread"] : undefined} />
        </div>
      </div>
    </section>
  );
}

function PatternControls() {
  const { state, send } = useRC();
  const s = state.snap!.setup;
  const busy = !!state.snap!.run;
  const set = (patch: Partial<Setup>) => void send("/api/setup", patch);
  return (
    <div className="rc-row rc-wrap rc-pattern">
      <div className="rc-seg" role="group" aria-label="Pattern">
        {([["ring", "Ring"], ["line", "Line"], ["free", "Free"]] as [Setup["pattern"], string][]).map(([v, l]) => (
          <button key={v} type="button" aria-pressed={s.pattern === v} disabled={busy} onClick={() => s.pattern !== v && set({ pattern: v })}>{l}</button>
        ))}
      </div>
      {s.pattern !== "free" && (
        <>
          <label className="rc-inline">
            <span className="rc-muted rc-small">Reach</span>
            <select aria-label="Reach" className="rc-select rc-num" value={s.reach_cm} disabled={busy} onChange={(e) => set({ reach_cm: Number(e.target.value) })}>
              {[20, 30, 45, 60].map((v) => <option key={v} value={v}>{v} cm</option>)}
            </select>
          </label>
          <label className="rc-inline">
            <span className="rc-muted rc-small">Step</span>
            <select className="rc-select rc-num" value={s.step_cm} disabled={busy} onChange={(e) => set({ step_cm: Number(e.target.value) })}>
              {[10, 15, 20, 30].map((v) => <option key={v} value={v}>{v} cm</option>)}
            </select>
          </label>
        </>
      )}
      <span className="rc-small rc-muted">
        {s.pattern === "ring" ? "Rings around the seat, at ear height." : s.pattern === "line" ? "Left and right of the seat, along the listening line." : "Anywhere you sit or lean; x comes from the timing, y and z are assumed."}
      </span>
    </div>
  );
}
