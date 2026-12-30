// One measurement: response, position, quality, role and include, note,
// redo and delete.

import { useEffect, useState } from "react";
import type { Measurement } from "../contract";
import { useRC } from "../store/context";
import { clockTime, db, ROLE_LABEL } from "../lib/format";
import { MeasFacts, Problems, RoleEdit, StatusMark } from "./MeasCard";
import { ResponsePlot } from "./ResponsePlot";
import { IRedo, ITrash, IX } from "./icons";

export function SpotDetail({ m, onClose }: { m: Measurement; onClose?: () => void }) {
  const { state, send } = useRC();
  const snap = state.snap!;
  const busy = !!snap.run;
  const session = snap.session?.name;
  const [note, setNote] = useState(m.note);
  const [sure, setSure] = useState<string | null>(null);
  useEffect(() => {
    setNote(m.note);
    setSure(null);
  }, [m.id, m.note, session]);
  const redo = (body: Record<string, unknown> = {}) => {
    void send("/api/measure", { redo: m.id, ...body, now: true });
  };
  const over = m.over_ceiling;
  const lower = m.retry_lower_db;
  const repeats = Object.entries(m.repeats_db);
  return (
    <section className="rc-card rc-detail" aria-label={`Measurement ${m.id}`}>
      <div className="rc-last-head">
        <StatusMark m={m} />
        <h3 className="rc-num">{m.id}</h3>
        <span className="rc-muted">{ROLE_LABEL[m.role]}{m.started ? `, ${clockTime(m.started)}` : ""}</span>
        <span className="rc-spacer" />
        {onClose && <button type="button" className="rc-icon-btn" aria-label="Close" onClick={onClose}><IX /></button>}
      </div>
      <Problems m={m} />
      {over && (
        <div className="rc-row rc-wrap">
          <p className="rc-small">
            Audivane DSP stopped {m.status === "good" ? "the last retry" : "this run"} before its output went over{" "}
            <span className="rc-num">{db(over.ceiling_dbfs, 1)} dBFS</span>.{" "}
            {lower !== null
              ? <>A retry plays <span className="rc-num">{lower.toFixed(1)} dB</span> lower, under the same level.</>
              : "A calibration was loaded since, so a retry starts from its own level."}
          </p>
          {lower !== null && (
            <button type="button" className="rc-btn" disabled={busy} onClick={() => redo({ lower_db: lower })}>
              <IRedo /> Retry {lower.toFixed(1)} dB lower
            </button>
          )}
        </div>
      )}
      {(m.status === "good" || m.status === "bad") && <ResponsePlot id={m.id} calibrated={!!snap.setup.mic_cal} />}
      <RoleEdit m={m} />
      <MeasFacts m={m} />
      {repeats.length > 0 && (
        <p className="rc-small rc-muted">
          Repeat spread {repeats.map(([k, r]) => `${k} ${(r.spread_db ?? 0).toFixed(2)} dB`).join(", ")}
        </p>
      )}
      <label className="rc-field">
        <span>Note</span>
        <input className="rc-input" value={note} placeholder="For example: chair moved" onChange={(e) => setNote(e.target.value)}
          onBlur={() => note !== m.note && void send(`/api/measurements/${m.id}`, { note })} />
      </label>
      <div className="rc-row rc-wrap">
        {(m.role === "seat" || m.role === "spread") && (
          <button type="button" className="rc-btn" disabled={busy} onClick={() => redo()}><IRedo /> Redo</button>
        )}
        <span className="rc-spacer" />
        {sure ? (
          <>
            <span className="rc-small">Move {m.id} to trash?</span>
            <button type="button" className="rc-btn" onClick={() => setSure(null)}>Keep</button>
            <button type="button" className="rc-btn rc-danger" disabled={busy} onClick={() => void send(`/api/measurements/${m.id}/delete`, { session: sure })}>Move to trash</button>
          </>
        ) : (
          <button type="button" className="rc-btn rc-danger" disabled={busy} onClick={() => setSure(session ?? null)}><ITrash /> Delete</button>
        )}
      </div>
    </section>
  );
}
