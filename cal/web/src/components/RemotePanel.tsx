// The remote: next spot, a big Measure button, countdown and cue, Stop,
// live level and the last result. The whole page on a phone, a side panel
// on wider containers.

import { useEffect, useState } from "react";
import type { Snapshot } from "../contract";
import { useRC, useServerNow } from "../store/context";
import { viewStep } from "../store/reducer";
import { pendingBeeps, runView, type Run } from "../lib/countdown";
import { scheduleBeeps, unlockCue } from "../lib/cue";
import { db, ROLE_LABEL, STEP_LABEL, targetLabel } from "../lib/format";
import { latestRun } from "../lib/geometry";
import { measureBlock, nextAction } from "../lib/nextAction";
import { nextVerifyOffer } from "../lib/setup";
import type { Layout } from "./RoomCal";
import { MeasFacts, Problems, RoleEdit, StatusMark } from "./MeasCard";
import { IMic, IRedo, IStop } from "./icons";

type Wake = "idle" | "lock" | "video" | "none";

export function RemotePanel({ layout }: { layout: Layout }) {
  const { state, shell } = useRC();
  const snap = state.snap!;
  const [wake, setWake] = useState<Wake>("idle");
  const awake = async () => {
    if (snap.setup.auto_next) unlockCue();
    if (shell.keepAwake && wake !== "lock" && wake !== "video") setWake(await shell.keepAwake());
  };
  return (
    <div className="rc-remote">
      {snap.run ? <RunCard run={snap.run} /> : <NextCard onTap={awake} layout={layout} />}
      {!snap.run && <LevelMeter />}
      <LastResult onTap={awake} />
      <RunOptions wake={wake} />
      {layout !== "narrow" && shell.Connect && <shell.Connect urls={snap.server.urls.lan} secure={snap.server.secure} />}
    </div>
  );
}

function NextCard({ onTap, layout }: { onTap: () => Promise<void>; layout: Layout }) {
  const { state, dispatch, send } = useRC();
  const snap = state.snap!;
  const viewing = viewStep(state);
  const a = nextAction(snap, viewing);
  const go = (step: typeof viewing) => {
    dispatch({ type: "view", step });
    if (step !== snap.step) void send("/api/step", { step });
  };
  // A Verify spot Audivane stopped at the ceiling: Measure retries it that much lower.
  const offer = nextVerifyOffer(snap);
  const body = offer ? { redo: offer.id, lower_db: offer.lower_db } : {};
  const measure = async () => {
    void onTap();
    await send("/api/measure", { ...body, now: true });
  };
  const block = measureBlock(snap);
  const nx = snap.next;
  return (
    <section className="rc-card rc-next" aria-label="Next">
      {a.kind === "measure" && nx ? (
        <>
          <div className="rc-next-head">
            <span className="rc-tag">{ROLE_LABEL[nx.role]}</span>
            {nx.setting && <span className="rc-tag rc-num">Knob {nx.setting}</span>}
          </div>
          <p className="rc-next-text">{nx.text}</p>
          {nx.move && <p className="rc-muted">{nx.move}</p>}
          <button type="button" className="rc-measure" disabled={!!block} onClick={() => void measure()}>
            {offer ? <><IRedo size={22} /> Retry {offer.lower_db.toFixed(1)} dB lower</> : <><IMic size={22} /> Measure</>}
          </button>
          {block && <p className="rc-muted rc-small">{block}</p>}
          <p className="rc-muted rc-small">
            ≈{expected(snap).toFixed(0)} s · <span className="rc-num">{db(snap.safety.level_dbfs)}</span> dBFS
          </p>
        </>
      ) : (
        <>
          <p className="rc-next-text">{a.text}</p>
          {a.kind === "setup" && (layout === "narrow" || viewing !== "setup") && (
            <button type="button" className="rc-btn rc-primary rc-big" onClick={() => go("setup")}>
              Open Setup
            </button>
          )}
          {a.kind === "recentre" && (
            <div className="rc-row">
              <button type="button" className="rc-btn rc-big" onClick={() => void send("/api/recentre", { keep: true })}>Keep this seat</button>
              <button type="button" className="rc-btn rc-primary rc-big" onClick={() => void send("/api/recentre", { keep: false })}>Redo on the midline</button>
            </div>
          )}
          {a.kind === "step" && (
            <button type="button" className="rc-btn rc-primary rc-big" onClick={() => go(a.step)}>
              Go to {STEP_LABEL[a.step]}
            </button>
          )}
        </>
      )}
    </section>
  );
}

function expected(s: Snapshot): number {
  const n = Object.values(s.setup.playback.targets).filter((r) => r.length).length || 2;
  return s.setup.preroll_s + 2 * (s.setup.sweep_s + s.setup.gap_s) * n;
}

function RunCard({ run }: { run: Run }) {
  const { send } = useRC();
  const t = useServerNow(true, 100);
  const v = runView(run, t);
  useCue(run);
  const burst = run.kind === "burst";
  return (
    <section className="rc-card rc-run" aria-live="assertive">
      {v.kind === "stopping" ? (
        <>
          <p className="rc-run-label">Stopping</p>
          <p className="rc-run-big">{run.stop_status === "unknown" ? "Playback status unknown" : run.stop_status === "playing" ? "Audivane DSP still plays the sound" : "Checking that the sound stopped"}</p>
          <p className="rc-warn-text rc-small">
            {run.stop_status === "unknown"
              ? "Audivane DSP does not answer. Turn the amplifier down. New sounds stay blocked until Audivane DSP confirms none of roomcal's plays; check that it runs, then check again."
              : "Turn the amplifier down. roomcal keeps asking Audivane DSP to stop and blocks new sounds until it does."}
          </p>
        </>
      ) : burst ? (
        <p className="rc-run-label">Burst{run.target ? ` · ${targetLabel(run.target)}` : ""}</p>
      ) : v.kind === "countdown" ? (
        v.hold ? (
          <>
            <p className="rc-run-label">Starting</p>
            <p className="rc-run-big">Hold still</p>
          </>
        ) : (
          <>
            <p className="rc-run-label">Get ready</p>
            <p className="rc-count rc-num" key={v.count}>{v.count}</p>
          </>
        )
      ) : v.kind === "running" ? (
        <>
          <p className="rc-run-label">Measuring</p>
          <div className="rc-progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(v.fraction * 100)}>
            <span style={{ width: `${v.fraction * 100}%` }} />
          </div>
          <p className="rc-muted rc-num">{v.remaining_s} s left</p>
        </>
      ) : (
        <p className="rc-run-big">Analysing</p>
      )}
      <button type="button" className="rc-stop" onClick={() => void send("/api/stop", {})}>
        <IStop size={22} /> {v.kind === "stopping" ? "Stop and check again" : "Stop"}
      </button>
    </section>
  );
}

/** Schedules the beeps of a countdown once per run. */
function useCue(run: Run) {
  const { state } = useRC();
  const off = state.offset;
  useEffect(() => {
    if (run.phase !== "countdown") return;
    const t = Date.now() + off;
    return scheduleBeeps(pendingBeeps(run, t), t);
    // Reschedule only for a new run or a new countdown.
  }, [run.id, run.phase, run.cue_until]);
}

export function LevelMeter() {
  const { state } = useRC();
  const e = state.level;
  const pct = (v: number) => `${Math.max(0, Math.min(100, ((v + 80) / 80) * 100))}%`;
  return (
    <div className="rc-meter" aria-label="Mic level">
      <span className="rc-meter-label">Mic</span>
      <div className="rc-meter-bar">
        {e && <span className="rc-meter-rms" style={{ width: pct(e.rms_dbfs) }} />}
        {e && <span className={e.clip ? "rc-meter-peak rc-clip" : "rc-meter-peak"} style={{ left: pct(e.peak_dbfs) }} />}
      </div>
      <span className="rc-num rc-meter-val">{e ? `${db(e.peak_dbfs, 0)} dBFS` : "-"}</span>
    </div>
  );
}

function LastResult({ onTap }: { onTap: () => Promise<void> }) {
  const { state, send, dispatch } = useRC();
  const snap = state.snap!;
  const m = latestRun(snap);
  if (!m) return null;
  const redo = async () => {
    void onTap();
    await send("/api/measure", { redo: m.id, now: true });
  };
  return (
    <section className="rc-card rc-last" aria-label="Last result">
      <div className="rc-last-head">
        <StatusMark m={m} />
        <span className="rc-num rc-strong">{m.id}</span>
        <span className="rc-muted">{m.status === "good" ? "Good" : m.status === "bad" ? "Bad, redo it" : m.status === "cancelled" ? "Stopped" : "Running"}</span>
        <span className="rc-spacer" />
        <button type="button" className="rc-btn rc-small-btn" onClick={() => { dispatch({ type: "select", id: m.id }); dispatch({ type: "tab", tab: "spots" }); }}>Details</button>
      </div>
      <Problems m={m} />
      <MeasFacts m={m} />
      <div className="rc-row rc-wrap">
        <RoleEdit m={m} compact />
        {(m.role === "seat" || m.role === "spread") && (
          <button type="button" className="rc-btn" disabled={!!snap.run} onClick={() => void redo()}>
            <IRedo /> Redo
          </button>
        )}
      </div>
    </section>
  );
}

function RunOptions({ wake }: { wake: Wake }) {
  const { state, send } = useRC();
  const snap = state.snap!;
  return (
    <div className="rc-options">
      <label className="rc-switch">
        <input type="checkbox" checked={snap.setup.auto_next} disabled={!!snap.run} onChange={(e) => void send("/api/setup", { auto_next: e.target.checked })} />
        <span>Auto-start next spot after success</span>
      </label>
      {wake === "none" && <p className="rc-muted rc-small">Screen may sleep during measurement.</p>}
      {(wake === "lock" || wake === "video") && <p className="rc-muted rc-small">Screen stays on while you measure.</p>}
    </div>
  );
}
