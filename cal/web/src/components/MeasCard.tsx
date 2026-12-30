import { message } from "../lib/presentation";
import type { Measurement, Role } from "../contract";
import { useRC } from "../store/context";
import { axisText, db, ROLE_LABEL } from "../lib/format";
import { offPlan, sideOf } from "../lib/geometry";
import { ICheck, IWarn, IX } from "./icons";

export function StatusMark({ m }: { m: Measurement }) {
  if (m.status === "good" && !m.warnings.length) return <span className="rc-mark rc-ok" title="Good"><ICheck /></span>;
  if (m.status === "good") return <span className="rc-mark rc-warn" title="Good, with warnings"><IWarn /></span>;
  if (m.status === "running") return <span className="rc-mark" title="Running">...</span>;
  return <span className="rc-mark rc-bad" title={m.status === "bad" ? "Bad" : "Cancelled"}><IX /></span>;
}

/** Include toggle and Seat/Spread switch: the per-measurement role edit. */
export function RoleEdit({ m, compact = false }: { m: Measurement; compact?: boolean }) {
  const { send, state } = useRC();
  const busy = !!state.snap?.run;
  const editable = m.role === "seat" || m.role === "spread";
  const setRole = (role: Role) => void send(`/api/measurements/${m.id}`, { role });
  return (
    <div className={compact ? "rc-roleedit rc-compact" : "rc-roleedit"}>
      {editable ? (
        <div className="rc-seg" role="group" aria-label={`Role of ${m.id}`}>
          {(["seat", "spread"] as Role[]).map((r) => (
            <button key={r} type="button" aria-pressed={m.role === r} disabled={busy} onClick={() => m.role !== r && setRole(r)}>{ROLE_LABEL[r]}</button>
          ))}
        </div>
      ) : (
        <span className="rc-tag">{ROLE_LABEL[m.role]}</span>
      )}
      <label className="rc-switch">
        <input type="checkbox" checked={m.include} disabled={busy || m.status === "cancelled"} onChange={(e) => void send(`/api/measurements/${m.id}`, { include: e.target.checked })} />
        <span>Use in design</span>
      </label>
    </div>
  );
}

export function MeasFacts({ m }: { m: Measurement }) {
  const off = offPlan(m);
  return (
    <dl className="rc-facts">
      {m.pos && (
        <>
          <dt>Position x</dt>
          <dd className="rc-num">
            {axisText(m.pos.x)} cm
            {m.pos.x.source === "assumed" && <span className="rc-note"> geometry assumed</span>}
          </dd>
          <dt>y, z</dt>
          <dd className="rc-num">{axisText(m.pos.y)}, {axisText(m.pos.z)} cm <span className="rc-note">assumed</span></dd>
        </>
      )}
      {off !== null && (
        <>
          <dt>Off plan</dt>
          <dd className="rc-warn-text">Mic looks {Math.abs(off).toFixed(1)} cm {sideOf(off)} of the planned spot</dd>
        </>
      )}
      {m.mic_peak_dbfs !== null && (
        <>
          <dt>Mic peak</dt>
          <dd className="rc-num">{db(m.mic_peak_dbfs)} dBFS</dd>
        </>
      )}
      {m.output_peak_dbfs !== null && (
        <>
          <dt>Digital peak</dt>
          <dd className="rc-num">{db(m.output_peak_dbfs)} dBFS <span className="rc-note">measured by Audivane DSP</span></dd>
        </>
      )}
      {m.setting && (
        <>
          <dt>Setting</dt>
          <dd className="rc-num">{m.setting}</dd>
        </>
      )}
      {m.stale && (
        <>
          <dt>Stale</dt>
          <dd>Taken with sub phase {m.conditions.sub_phase ?? "unset"}</dd>
        </>
      )}
    </dl>
  );
}

export function Problems({ m }: { m: Measurement }) {
  if (!m.problems.length && !m.warnings.length) return null;
  return (
    <ul className="rc-problems">
      {m.problems.map((p) => <li key={p} className="rc-bad-text"><IX /> {message(p, "Check the measurement and device settings.")}</li>)}
      {m.warnings.map((p) => <li key={p} className="rc-warn-text"><IWarn /> {message(p, "Check the measurement and device settings.")}</li>)}
    </ul>
  );
}
