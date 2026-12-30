// Sub phase: one seat run per knob setting, scored by the server (xocheck);
// the pick is saved as setup.sub_phase.

import { useRC } from "../store/context";
import { db } from "../lib/format";
import { SpotDetail } from "./SpotDetail";
import { StatusMark } from "./MeasCard";

export function PhaseView() {
  const { state, send, dispatch } = useRC();
  const snap = state.snap!;
  const setup = snap.setup;
  const rank = snap.phase_rank;
  const runs = snap.measurements.filter((m) => m.role === "phase");
  const sel = runs.find((m) => m.id === state.selected) ?? null;
  const busy = !!snap.run;
  const hasSeatRuns = snap.measurements.some((m) => (m.role === "seat" || m.role === "spread") && m.status === "good");
  return (
    <section className="rc-pane rc-phase">
      <div className="rc-pane-head">
        <h2>Sub phase</h2>
        <p className="rc-muted rc-small">
          Measure each phase setting at the seat.
        </p>
      </div>
      <table className="rc-table">
        <thead>
          <tr><th>Setting</th><th>Run</th><th className="rc-r">Score</th><th>Verdict</th><th /></tr>
        </thead>
        <tbody>
          {setup.phase_settings.map((p) => {
            const run = [...runs].reverse().find((m) => m.setting === p && m.status === "good") ?? runs.find((m) => m.setting === p);
            const picked = setup.sub_phase === p;
            const best = rank?.best === p;
            return (
              <tr key={p} className={picked ? "rc-picked" : undefined}>
                <td className="rc-num rc-strong">{p}</td>
                <td>
                  {run ? (
                    <button type="button" className="rc-link rc-num" onClick={() => dispatch({ type: "select", id: run.id })}>
                      <StatusMark m={run} /> {run.id}
                    </button>
                  ) : (
                    <span className="rc-muted">Not yet</span>
                  )}
                </td>
                <td className="rc-num rc-r">{run?.phase_score ? `${db(run.phase_score.score_db)} dB` : "-"}</td>
                <td className={best ? "rc-ok-text" : "rc-muted"}>{rank?.verdicts[p] ?? ""}</td>
                <td className="rc-r">
                  {picked ? (
                    <span className="rc-tag rc-ok">Picked</span>
                  ) : (
                    <button type="button" className={best ? "rc-btn rc-small-btn rc-primary" : "rc-btn rc-small-btn"} disabled={busy || !run}
                      onClick={() => void send("/api/setup", { sub_phase: p })}>Pick</button>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {hasSeatRuns && <p className="rc-small rc-muted">Changing the pick marks earlier seat and spread runs stale and leaves them out of the design.</p>}
      {sel && <SpotDetail m={sel} onClose={() => dispatch({ type: "select", id: null })} />}
    </section>
  );
}
