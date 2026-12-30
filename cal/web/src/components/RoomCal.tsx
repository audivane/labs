// Root component: <RoomCal transport={t} />. Layout follows the container
// width (ResizeObserver plus container queries), never the viewport, so a
// host app can show it as a pane.

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { RoomcalTransport } from "../transport/types";
import { StoreProvider, useRC, type ShellHooks } from "../store/context";
import { viewStep, type State } from "../store/reducer";
import { Header } from "./Header";
import { StepsRail } from "./StepsRail";
import { RemotePanel } from "./RemotePanel";
import { SessionPicker } from "./SessionPicker";
import { EarMeasurements } from "./EarMeasurements";
import { StepPane } from "./StepPane";
import { SpotsView } from "./SpotsView";
import { Toasts } from "./Toasts";
import { IHeadphone, IList, IMic, IPlan } from "./icons";
import { STEP_LABEL } from "../lib/format";

export type Layout = "narrow" | "medium" | "wide";

export function layoutFor(width: number): Layout {
  return width < 720 ? "narrow" : width < 1100 ? "medium" : "wide";
}

export function RoomCal({ transport, shell = {}, init }: { transport: RoomcalTransport; shell?: ShellHooks; init?: Partial<State> }) {
  return (
    <StoreProvider transport={transport} shell={shell} init={init}>
      <Root />
    </StoreProvider>
  );
}

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(1280);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setW(el.getBoundingClientRect().width);
    const ro = new ResizeObserver((es) => setW(es[0].contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

function Root() {
  const { state, send, shell } = useRC();
  const [ref, width] = useWidth();
  const layout = layoutFor(width);
  const snap = state.snap;
  const running = !!snap?.run;
  const ears = state.tab === "ears";

  // Esc stops the countdown or run (desktop).
  useEffect(() => {
    if (!running) return;
    const on = (e: KeyboardEvent) => {
      if (e.key === "Escape") void send("/api/stop", {});
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [running, send]);

  useEffect(() => {
    if (!shell.title) return;
    const parts = ["Room calibration"];
    if (snap?.session) parts.unshift(snap.session.name);
    if (snap?.run) parts.unshift(snap.run.phase === "countdown" ? "Get ready" : snap.run.phase === "stopping" ? "Stopping" : "Measuring");
    shell.title(parts.join(", "));
  }, [shell, snap?.session, snap?.run]);

  let body;
  if (!snap) {
    body = <div className="rc-loading">{state.conn === "down" ? "Cannot reach roomcal. Retrying." : "Connecting"}</div>;
  } else if (!snap.session) {
    body = <SessionPicker />;
  } else if (layout === "narrow") {
    const tab = state.tab;
    body = (
      <>
        <main className="rc-narrow-main" key={tab}>
          {ears && <EarMeasurements />}
          {tab === "remote" && <RemotePanel layout={layout} />}
          {tab === "spots" && <SpotsView layout={layout} />}
          {tab === "step" && (
            <>
              <StepsRail horizontal roomOnly />
              <StepPane layout={layout} />
            </>
          )}
        </main>
        <nav className="rc-tabbar" aria-label="Views">
          <TabButton id="remote" label="Measure" icon={<IMic size={20} />} />
          <TabButton id="spots" label="Spots" icon={<IPlan size={20} />} />
          <TabButton id="step" label={STEP_LABEL[viewStep(state)]} icon={<IList size={20} />} />
          <TabButton id="ears" label="Ears" icon={<IHeadphone size={20} />} />
        </nav>
      </>
    );
  } else {
    body = (
      <div className={`rc-grid rc-grid-${layout}`}>
        {layout === "wide" ? <StepsRail /> : <StepsRail horizontal />}
        <main className={ears ? "rc-main rc-ear-main" : "rc-main"} key={ears ? "ears" : "room"}>
          {ears ? <EarMeasurements /> : <StepPane layout={layout} />}
        </main>
        {!ears && <aside className="rc-side" aria-label="Measure">
          <RemotePanel layout={layout} />
        </aside>}
      </div>
    );
  }

  return (
    <div ref={ref} className={`rc-root rc-${layout}`} data-layout={layout}>
      {snap?.session && <Header layout={layout} />}
      {body}
      <Toasts />
      <span className="rc-sr" aria-live="polite">{snap?.run ? (snap.run.phase === "countdown" ? "Countdown started" : snap.run.phase === "running" ? "Measuring" : snap.run.phase === "stopping" ? "Stopping" : "Analysing") : ""}</span>
    </div>
  );
}

function TabButton({ id, label, icon }: { id: State["tab"]; label: string; icon: React.ReactNode }) {
  const { state, dispatch } = useRC();
  return (
    <button type="button" className="rc-tab" aria-label={id === "ears" ? "Ear measurements" : undefined} aria-pressed={state.tab === id} onClick={() => dispatch({ type: "tab", tab: id })}>
      {icon}
      <span>{label}</span>
    </button>
  );
}
