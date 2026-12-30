import { useState } from "react";
import { useRC } from "../store/context";
import type { Snapshot } from "../contract";
import { ITrash } from "./icons";
import { ago } from "../lib/format";

export function SessionPicker() {
  const { state, send } = useRC();
  const snap = state.snap!;
  const [name, setName] = useState(() => defaultName());
  return (
    <div className="rc-picker">
      <h1>Room calibration</h1>
      <p className="rc-muted">A session holds one room's measurements and designs.</p>
      <form className="rc-card rc-stack" onSubmit={(e) => { e.preventDefault(); if (name.trim()) void send("/api/sessions", { name: name.trim() }); }}>
        <label className="rc-field">
          <span>New session</span>
          <input className="rc-input" value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <button type="submit" className="rc-btn rc-primary rc-big" disabled={!name.trim()}>Start a new session</button>
      </form>
      {snap.sessions.length > 0 && (
        <div className="rc-card">
          <h2>Open a session</h2>
          <SessionList />
        </div>
      )}
    </div>
  );
}

function defaultName() {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, "0");
  return `room-${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

export function SessionList({ onClose }: { onClose?: () => void }) {
  const { state } = useRC();
  const snap = state.snap!;
  return (
    <ul className="rc-list">
      {snap.sessions.map((row) => (
        <SessionRow key={JSON.stringify([snap.session?.name, row.name, row.draft])} row={row} onClose={onClose} />
      ))}
    </ul>
  );
}

function SessionRow({ row, onClose }: { row: Snapshot["sessions"][number]; onClose?: () => void }) {
  const { state, send, toast } = useRC();
  const snap = state.snap!;
  const [edit, setEdit] = useState<"rename" | "delete" | null>(null);
  const [name, setName] = useState(row.name);
  const [pending, setPending] = useState(false);
  const session = snap.session?.name ?? null;
  const current = session === row.name;
  const openingBlocked = pending || !!snap.run || snap.jobs.some(j => j.status === "running" && j.kind === "load");
  const busy = openingBlocked || snap.jobs.some(j => j.status === "running" && j.kind !== "scan");
  const submit = async () => {
    if (edit ? busy : openingBlocked) return;
    setPending(true);
    const r = await send("/api/sessions/" + (edit ?? "open"), edit
      ? { name: row.name, session, draft: row.draft, ...(edit === "rename" ? { new_name: name.trim() } : { confirm: true }) }
      : { name: row.name });
    setPending(false);
    if (r.ok) {
      if (edit === "delete") toast(`${row.name} moved to Trash.`, "ok");
      setEdit(null);
      onClose?.();
    }
  };
  const cancel = () => { setName(row.name); setEdit(null); };
  const count = row.draft ? "Draft" : `${row.runs} ${row.runs === 1 ? "run" : "runs"}`;
  return (
    <li>
      {edit ? (
        <form className="rc-stack" style={{ padding: 8, overflowWrap: "anywhere" }}
          onKeyDown={e => { if (e.key === "Escape" && !pending) { e.stopPropagation(); cancel(); } }}
          onSubmit={e => { e.preventDefault(); void submit(); }}>
          {edit === "rename" ? (
            <label className="rc-field">
              <span>Rename {row.name}</span>
              <input autoFocus required maxLength={64} className="rc-input" value={name} onChange={e => setName(e.target.value)} />
            </label>
          ) : <span>Move the empty draft <strong>{row.name}</strong> to Trash?</span>}
          <div className="rc-row rc-wrap">
            <button type="button" className="rc-btn" disabled={pending} onClick={cancel}>Cancel</button>
            <button type="submit" className={edit === "delete" ? "rc-btn rc-danger" : "rc-btn rc-primary"}
              disabled={busy || (edit === "rename" && (!name.trim() || name.trim() === row.name))}>
              {edit === "delete" ? "Move to Trash" : "Save name"}
            </button>
          </div>
        </form>
      ) : (
        <div className="rc-row">
          <button type="button" className={onClose ? "rc-menu-item" : "rc-row-btn"} style={{ minWidth: 0 }}
            aria-current={current} disabled={openingBlocked} onClick={() => void submit()}>
            <span className="rc-ellipsis">{row.name}</span>
            <span className="rc-menu-sub rc-num">{count}{!onClose && !row.draft && ", " + ago(row.modified, snap.server_time)}</span>
          </button>
          {row.draft && <>
            <button type="button" className="rc-btn rc-small-btn" aria-label={`Rename ${row.name}`} disabled={busy} onClick={() => setEdit("rename")}>Rename</button>
            <button type="button" className="rc-icon-btn" aria-label={`Delete ${row.name}`} title="Delete draft" disabled={busy} onClick={() => setEdit("delete")}><ITrash /></button>
          </>}
        </div>
      )}
    </li>
  );
}
