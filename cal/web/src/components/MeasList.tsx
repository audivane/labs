import { message } from "../lib/presentation";
// Measurements grouped by role, with the role switch and include toggle on
// every row.

import type { Measurement, Role } from "../contract";
import { useRC } from "../store/context";
import { cm } from "../lib/format";
import { RoleEdit, StatusMark } from "./MeasCard";

const GROUPS: { roles: Role[]; title: string }[] = [
  { roles: ["seat", "spread"], title: "Seat and spread" },
  { roles: ["verify"], title: "Verify" },
  { roles: ["phase"], title: "Sub phase" },
];

export function MeasList({ roles }: { roles?: Role[] }) {
  const { state, dispatch } = useRC();
  const snap = state.snap!;
  const groups = GROUPS.map((g) => ({ ...g, items: snap.measurements.filter((m) => g.roles.includes(m.role) && (!roles || roles.includes(m.role))) })).filter((g) => g.items.length);
  if (!groups.length) return <p className="rc-muted rc-small">No measurements yet.</p>;
  return (
    <div className="rc-measlist">
      {groups.map((g) => (
        <div key={g.title}>
          {groups.length > 1 && <h3 className="rc-group-title">{g.title}</h3>}
          <ul className="rc-list">
            {g.items.map((m) => <Row key={m.id} m={m} selected={state.selected === m.id} onSelect={() => dispatch({ type: "select", id: state.selected === m.id ? null : m.id })} />)}
          </ul>
        </div>
      ))}
    </div>
  );
}

function Row({ m, selected, onSelect }: { m: Measurement; selected: boolean; onSelect: () => void }) {
  const x = m.pos?.x;
  return (
    <li className={`rc-mrow${selected ? " rc-sel" : ""}${!m.include ? " rc-dim" : ""}`}>
      <button type="button" className="rc-mrow-main" aria-pressed={selected} onClick={onSelect}>
        <StatusMark m={m} />
        <span className="rc-num rc-strong">{m.id}</span>
        <span className="rc-num rc-muted rc-small rc-ellipsis">
          {x && x.value !== null ? `x ${cm(x.value)}` : m.setting ? `knob ${m.setting}` : ""}
          {m.stale ? " stale" : ""}
        </span>
        {(m.problems[0] || m.warnings[0]) && <span className={`rc-small rc-ellipsis ${m.problems.length ? "rc-bad-text" : "rc-warn-text"}`}>{message(m.problems[0] ?? m.warnings[0], "Check this measurement.")}</span>}
      </button>
      <RoleEdit m={m} compact />
    </li>
  );
}
