// Top-down plan around the seat: spots as dots with a horizontal sd bar
// coloured by status, excluded spots dimmed, hollow where x is assumed, a
// ghost ring for the next spot, and the speakers on the edge when far away.

import type { Measurement, Snapshot, XYZ } from "../contract";
import { useRC } from "../store/context";
import { edgePoint, gridStep, planExtent } from "../lib/plot";
import { useWidth } from "../lib/useSize";
import { cm, targetLabel } from "../lib/format";

export function spotTone(m: Measurement): "ok" | "warn" | "bad" | "off" {
  if (m.status === "bad" || m.status === "cancelled") return "bad";
  if (!m.include || m.stale) return "off";
  if (m.warnings.length) return "warn";
  return "ok";
}

export function planSpots(s: Snapshot): Measurement[] {
  return s.measurements.filter((m) => (m.role === "seat" || m.role === "spread" || m.role === "verify") && (m.pos || m.planned));
}

function at(m: Measurement): XYZ | null {
  const x = m.pos?.x.value ?? m.planned?.x;
  const y = m.pos?.y.value ?? m.planned?.y;
  if (x === undefined || x === null || y === undefined || y === null) return null;
  return { x, y, z: m.pos?.z.value ?? m.planned?.z ?? 0 };
}

export function PlanView({ height }: { height?: number }) {
  const { state, dispatch } = useRC();
  const snap = state.snap!;
  const [ref, width] = useWidth<HTMLDivElement>(360);
  const spots = planSpots(snap);
  const next = snap.next?.planned && snap.next.role !== "phase" ? snap.next.planned : null;
  const pts = spots.map(at).filter(Boolean) as XYZ[];
  if (next) pts.push(next);
  const h = planExtent(pts, snap.setup.reach_cm);
  const size = Math.min(width, height ?? width);
  const k = size / (2 * h);
  const X = (x: number) => size / 2 + x * k;
  const Y = (y: number) => size / 2 - y * k;
  const step = gridStep(h);
  const lines: number[] = [];
  for (let v = -Math.floor(h / step) * step; v <= h; v += step) lines.push(v);
  const room = snap.setup.room;
  const assumedGeo = room.assumed;

  return (
    <div ref={ref} className="rc-plan">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label="Plan of the measured spots, seen from above">
        <g className="rc-plan-grid2">
          {lines.map((v) => (
            <g key={v}>
              <line x1={X(v)} x2={X(v)} y1={0} y2={size} className={v === 0 ? "rc-axis" : undefined} />
              <line y1={Y(v)} y2={Y(v)} x1={0} x2={size} className={v === 0 ? "rc-axis" : undefined} />
            </g>
          ))}
        </g>
        <g className="rc-plan-labels">
          {lines.filter((v) => v !== 0 && Math.abs(v) < h * 0.9).map((v) => (
            <g key={v}>
              <text x={X(v)} y={size - 6} textAnchor="middle">{v}</text>
              <text x={6} y={Y(v) + 3}>{v}</text>
            </g>
          ))}
          <text x={6} y={14}>cm</text>
        </g>
        {(["L", "R", "S"] as const).map((key) => {
          const p = room[key];
          if (!p) return null;
          const e = edgePoint(p, h);
          return (
            <g key={key} className={`rc-plan-spk rc-spk-${key}`} transform={`translate(${X(e.x)} ${Y(e.y)})`}>
              <rect x={-10} y={-10} width={20} height={20} rx={4} />
              <text y={4} textAnchor="middle">{key}</text>
              {!e.inside && <title>{targetLabel(key)} speaker, {Math.round(Math.hypot(p.x, p.y))} cm away</title>}
            </g>
          );
        })}
        <g className="rc-plan-seat" transform={`translate(${X(0)} ${Y(0)})`}>
          <path d="M-7 -7L7 7M-7 7L7 -7" />
        </g>
        {next && (
          <g className="rc-plan-next" transform={`translate(${X(next.x)} ${Y(next.y)})`}>
            <circle r={13} />
            <text y={-18} textAnchor="middle">Next</text>
          </g>
        )}
        {spots.map((m) => {
          const p = at(m);
          if (!p) return null;
          const tone = spotTone(m);
          const sd = m.pos?.x.sd ?? 0;
          const hollow = !m.pos || m.pos.x.source !== "lr_timing" || assumedGeo;
          const sel = state.selected === m.id;
          const r = m.role === "seat" ? 7 : 6;
          return (
            <g key={m.id} className={`rc-spot rc-spot-${tone}${hollow ? " rc-hollow" : ""}${sel ? " rc-sel" : ""}${m.role === "verify" ? " rc-spot-verify" : ""}`}
              transform={`translate(${X(p.x)} ${Y(p.y)})`} tabIndex={0} role="button" aria-label={`${m.id}, x ${cm(p.x)} cm`}
              onClick={() => dispatch({ type: "select", id: m.id })}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && dispatch({ type: "select", id: m.id })}>
              <circle className="rc-hit" r={14} />
              {m.planned && m.pos?.x.value !== null && m.pos && Math.abs(m.pos.x.value - m.planned.x) * k > 3 && (
                <line className="rc-spot-plan" x1={0} y1={0} x2={(m.planned.x - p.x) * k} y2={-(m.planned.y - p.y) * k} />
              )}
              {sd > 0 && <line className="rc-sd" x1={-sd * k} x2={sd * k} y1={0} y2={0} />}
              {m.role === "seat" ? <rect x={-r} y={-r} width={2 * r} height={2 * r} rx={2} /> : m.role === "verify" ? <path d={`M0 ${-r - 1}L${r} ${r - 1}L${-r} ${r - 1}Z`} /> : <circle r={r} />}
              {sel && <circle className="rc-sel-ring" r={r + 5} />}
            </g>
          );
        })}
      </svg>
      <div className="rc-legend rc-small">
        <span><i className="rc-lg rc-lg-ok" /> good</span>
        <span><i className="rc-lg rc-lg-warn" /> warning</span>
        <span><i className="rc-lg rc-lg-bad" /> bad</span>
        <span><i className="rc-lg rc-lg-off" /> not used</span>
        <span><i className="rc-lg rc-lg-hollow" /> x assumed</span>
        {assumedGeo && <span className="rc-warn-text">Geometry assumed</span>}
      </div>
    </div>
  );
}
