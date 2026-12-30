import { SessionList } from "./SessionPicker";
import { Brand } from "./Brand";
import { useState } from "react";
import { useRC } from "../store/context";
import type { Layout } from "./RoomCal";
import { IFolder, IStop } from "./icons";

export function Header({ layout }: { layout: Layout }) {
  const { state, send, shell } = useRC();
  const snap = state.snap!;
  const [menu, setMenu] = useState(false);
  const conn = state.conn;
  return (
    <header className="rc-header">
      <div className="rc-brand">
        {layout === "narrow" ? <span className="rc-title">Room calibration</span> : <Brand />}
      </div>
      <div className="rc-session">
        <button type="button" className="rc-btn rc-session-btn" aria-expanded={menu} onClick={() => setMenu(!menu)}>
          <IFolder />
          <span className="rc-ellipsis">{snap.session?.name}</span>
        </button>
        {menu && <SessionMenu onClose={() => setMenu(false)} />}
      </div>
      {snap.server.dry && <span className="rc-tag" title="Replays recorded runs, no sound">Dry run</span>}
      <span className="rc-spacer" />
      {conn !== "open" && <span className="rc-conn" role="status">{conn === "down" ? "Reconnecting" : "Connecting"}</span>}
      {snap.run && (
        <button type="button" className="rc-btn rc-stop-sm" onClick={() => void send("/api/stop", {})}>
          <IStop /> Stop{layout !== "narrow" && <kbd>Esc</kbd>}
        </button>
      )}
      {shell.SkinPicker && layout !== "narrow" && <shell.SkinPicker />}
    </header>
  );
}

function SessionMenu({ onClose }: { onClose: () => void }) {
  const { state, send, shell } = useRC();
  const snap = state.snap!;
  const [name, setName] = useState("");
  const create = async () => {
    if (!name.trim()) return;
    const r = await send("/api/sessions", { name: name.trim() });
    if (r.ok) onClose();
  };
  return (
    <div className="rc-menu" role="dialog" aria-label="Sessions">
      <div className="rc-menu-label">Sessions</div>
      <SessionList onClose={onClose} />
      <form className="rc-inline-form" onSubmit={(e) => { e.preventDefault(); void create(); }}>
        <input className="rc-input" placeholder="New session name" value={name} onChange={(e) => setName(e.target.value)} />
        <button type="submit" className="rc-btn" disabled={!name.trim() || !!snap.run}>Create</button>
      </form>
      {shell.SkinPicker && <div className="rc-menu-skin"><shell.SkinPicker /></div>}
    </div>
  );
}
