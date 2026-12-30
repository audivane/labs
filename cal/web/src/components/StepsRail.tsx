import { useEffect, useRef } from "react";
import type { Step } from "../contract";
import { useRC } from "../store/context";
import { viewStep } from "../store/reducer";
import { STEP_LABEL } from "../lib/format";
import { stepOrder, stepStatus } from "../lib/nextAction";
import { ICheck, ICircle, IHeadphone, IWarn } from "./icons";

export function StepsRail({ horizontal = false, roomOnly = false }: { horizontal?: boolean; roomOnly?: boolean }) {
  const { state, dispatch, send } = useRC();
  const snap = state.snap!;
  const current = state.tab === "ears" ? "ears" : viewStep(state);
  const nav = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!horizontal) return;
    const el = nav.current?.querySelector<HTMLElement>('[aria-current="step"]');
    if (el && nav.current) nav.current.scrollTo({ left: current === "setup" ? 0 : el.offsetLeft - 12, behavior: "smooth" });
  }, [current, horizontal]);
  const go = (step: Step) => {
    dispatch({ type: "view", step });
    if (step !== snap.step) void send("/api/step", { step });
  };
  const ears = !roomOnly && <button aria-label="Ear measurements" type="button" className="rc-rail-item rc-ear-link"
    aria-current={current === "ears" ? "step" : undefined} onClick={() => dispatch({ type: "tab", tab: "ears" })}>
    <span className="rc-rail-mark"><IHeadphone /></span>
    <span className="rc-rail-text">
      <span className="rc-rail-name">Ear measurements</span>
      {!horizontal && <span className="rc-rail-meta">BRIR · HRTF</span>}
    </span>
  </button>;
  return (
    <nav ref={nav} className={horizontal ? "rc-rail rc-rail-h" : "rc-rail"} aria-label="Steps">
      {horizontal && ears}
      {stepOrder(snap).map((st) => {
        const { status, meta } = stepStatus(snap, st);
        return (
          <button key={st} type="button" className={`rc-rail-item rc-${status}`} aria-current={st === current ? "step" : undefined} onClick={() => go(st)}>
            <span className="rc-rail-mark">{status === "done" ? <ICheck /> : status === "warn" ? <IWarn /> : <ICircle />}</span>
            <span className="rc-rail-text">
              <span className="rc-rail-name">{STEP_LABEL[st]}</span>
              {!horizontal && <span className="rc-rail-meta">{meta}</span>}
            </span>
          </button>
        );
      })}
      {!horizontal && ears}
    </nav>
  );
}
