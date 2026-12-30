// Speaker positions relative to the seat: distance, angle and height, or drag
// on the plan. The left-right position solve uses these.

import { useEffect, useRef, useState } from "react";
import type { XYZ } from "../contract";
import { useRC } from "../store/context";
import { EQUILATERAL, polarToXyz, xyzToPolar } from "../lib/setup";
import { targetLabel } from "../lib/format";

type Room = { L: XYZ | null; R: XYZ | null; S: XYZ | null };
type Key = keyof Room;

const VIEW = { x0: -320, x1: 320, y0: -90, y1: 360 };

export function RoomEditor() {
  const { state, send } = useRC();
  const snap = state.snap!;
  const room = snap.setup.room;
  const withSub = snap.setup.sub === "separate";
  const [draft, setDraft] = useState<Room>({ L: room.L, R: room.R, S: room.S });
  const dragging = useRef<Key | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const busy = !!snap.run;

  useEffect(() => {
    if (!dragging.current) setDraft({ L: room.L, R: room.R, S: room.S });
  }, [room.L, room.R, room.S]);

  const keys: Key[] = withSub ? ["L", "R", "S"] : ["L", "R"];
  const save = (next: Room) => void send("/api/setup", { room: { ...next, assumed: false } });
  const setPolar = (k: Key, field: "dist" | "angle" | "height", v: number) => {
    const cur = draft[k] ?? (k === "S" ? { x: 0, y: 200, z: -40 } : EQUILATERAL[k as "L" | "R"]);
    const p = xyzToPolar(cur);
    p[field] = v;
    const next = { ...draft, [k]: polarToXyz(p.dist, p.angle, p.height) };
    setDraft(next);
    save(next);
  };

  const toCm = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const fx = (e.clientX - r.left) / r.width;
    const fy = (e.clientY - r.top) / r.height;
    const snap5 = (v: number) => Math.round(v / 5) * 5;
    return { x: snap5(VIEW.x0 + fx * (VIEW.x1 - VIEW.x0)), y: snap5(VIEW.y1 - fy * (VIEW.y1 - VIEW.y0)) };
  };
  const onMove = (e: React.PointerEvent) => {
    const k = dragging.current;
    if (!k) return;
    const c = toCm(e);
    setDraft((d) => ({ ...d, [k]: { x: c.x, y: Math.max(20, c.y), z: d[k]?.z ?? 0 } }));
  };
  const onUp = () => {
    if (!dragging.current) return;
    dragging.current = null;
    save(draft);
  };
  const sx = (x: number) => x;
  const sy = (y: number) => -y;

  return (
    <div className="rc-stack">
      {room.assumed && (
        <div className="rc-row rc-wrap">
          <span className="rc-tag rc-warn">Assumed</span>
          <span className="rc-small rc-muted">Default triangle · 200 cm per side</span>
          <button type="button" className="rc-btn rc-small-btn" disabled={busy} onClick={() => save(draft)}>Use positions</button>
        </div>
      )}
      <div className="rc-room">
        <svg ref={svg} className="rc-room-plan" viewBox={`${VIEW.x0} ${-VIEW.y1} ${VIEW.x1 - VIEW.x0} ${VIEW.y1 - VIEW.y0}`}
          onPointerMove={onMove} onPointerUp={onUp} onPointerLeave={onUp} role="img" aria-label="Room plan, drag the speakers">
          <g className="rc-plan-grid">
            {[100, 200, 300].map((r) => <circle key={r} cx={0} cy={0} r={r} />)}
            <line x1={0} y1={60} x2={0} y2={-VIEW.y1} />
          </g>
          {keys.map((k) => {
            const p = draft[k];
            if (!p) return null;
            return <line key={"l" + k} className="rc-room-ray" x1={0} y1={0} x2={sx(p.x)} y2={sy(p.y)} />;
          })}
          <g className="rc-seat"><circle cx={0} cy={0} r={11} /><text x={0} y={34} textAnchor="middle">Seat</text></g>
          {keys.map((k) => {
            const p = draft[k];
            if (!p) return null;
            return (
              <g key={k} className={`rc-spk rc-spk-${k}`} transform={`translate(${sx(p.x)} ${sy(p.y)})`}
                onPointerDown={(e) => { if (busy) return; dragging.current = k; (e.target as Element).setPointerCapture?.(e.pointerId); }}>
                <rect x={-17} y={-17} width={34} height={34} rx={6} />
                <text y={5} textAnchor="middle">{k}</text>
              </g>
            );
          })}
        </svg>
        <div className="rc-room-fields">
          {keys.map((k) => {
            const p = draft[k] ? xyzToPolar(draft[k]!) : null;
            return (
              <fieldset key={k} className="rc-room-row" disabled={busy}>
                <legend>{targetLabel(k)}</legend>
                <NumField label="Distance" unit="cm" value={p?.dist ?? null} onCommit={(v) => setPolar(k, "dist", v)} min={30} max={1000} />
                <NumField label="Angle" unit="deg" value={p?.angle ?? null} onCommit={(v) => setPolar(k, "angle", v)} min={-180} max={180} />
                <NumField label="Height" unit="cm" value={p?.height ?? null} onCommit={(v) => setPolar(k, "height", v)} min={-200} max={300} />
              </fieldset>
            );
          })}
          <p className="rc-small rc-muted">Use floor distance from the seat and tweeter height relative to ear level. Left angles are negative.</p>
          <div>
            <button type="button" className="rc-btn rc-small-btn" disabled={busy} onClick={() => { const n = { ...draft, L: EQUILATERAL.L, R: EQUILATERAL.R }; setDraft(n); save(n); }}>
              Reset to 200 cm triangle
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

function NumField({ label, unit, value, onCommit, min, max }: { label: string; unit: string; value: number | null; onCommit: (v: number) => void; min: number; max: number }) {
  const [text, setText] = useState(value === null ? "" : String(value));
  useEffect(() => setText(value === null ? "" : String(value)), [value]);
  const commit = () => {
    const v = Number(text);
    if (!Number.isFinite(v) || text.trim() === "") return setText(value === null ? "" : String(value));
    const c = Math.max(min, Math.min(max, v));
    if (c !== value) onCommit(c);
    else setText(String(c));
  };
  return (
    <label className="rc-numfield">
      <span>{label}</span>
      <span className="rc-row">
        <input className="rc-input rc-num" inputMode="decimal" value={text} onChange={(e) => setText(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
        <span className="rc-small rc-muted">{unit}</span>
      </span>
    </label>
  );
}
