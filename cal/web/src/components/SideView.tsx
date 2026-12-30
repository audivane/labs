// Side view: forward distance across, height up. Heights are planned or
// assumed, so spots are drawn hollow.

import { useRC } from "../store/context";
import { useWidth } from "../lib/useSize";
import { planSpots, spotTone } from "./PlanView";

export function SideView() {
  const { state, dispatch } = useRC();
  const snap = state.snap!;
  const [ref, width] = useWidth<HTMLDivElement>(360);
  const room = snap.setup.room;
  const spk = (["L", "R", "S"] as const).map((k) => ({ k, p: room[k] })).filter((x) => x.p);
  const spots = planSpots(snap);
  const ys = [...spk.map((x) => x.p!.y), ...spots.map((m) => m.pos?.y.value ?? m.planned?.y ?? 0), -snap.setup.reach_cm];
  const zs = [...spk.map((x) => x.p!.z), ...spots.map((m) => m.pos?.z.value ?? m.planned?.z ?? 0)];
  const y0 = Math.min(...ys) - 15;
  const y1 = Math.max(...ys, 50) + 25;
  const zMax = Math.max(40, ...zs.map((z) => Math.abs(z) + 15));
  const H = 148;
  const pad = 30;
  const X = (y: number) => pad + ((y - y0) / (y1 - y0)) * (width - 2 * pad);
  const Z = (z: number) => H / 2 - (z / zMax) * (H / 2 - 14);
  // Speakers at the same depth often coincide in projection. Lay their badges
  // side by side while retaining a line to the true position.
  const badges: { x: number; z: number }[] = [];
  const speakers = spk.map(({ k, p }) => {
    const x = X(p!.y), z = Z(p!.z);
    const dx = [0, -18, 18, -36, 36].find((d) => x + d >= 8 && x + d <= width - 8 &&
      badges.every((b) => Math.abs(b.x - x - d) >= 18 || Math.abs(b.z - z) >= 26)) ?? 0;
    badges.push({ x: x + dx, z });
    return { k, x, z, dx };
  });
  return (
    <div ref={ref} className="rc-side-view">
      <svg viewBox={`0 0 ${width} ${H}`} height={H} role="img" aria-label="Side view with assumed heights">
        <line className="rc-ear" x1={0} x2={width} y1={Z(0)} y2={Z(0)} />
        <text className="rc-plot-label" x={8} y={14}>ear height</text>
        {speakers.map(({ k, x, z, dx }) => (
          <g key={k} className={`rc-plan-spk rc-spk-${k}`} transform={`translate(${x + dx} ${z})`}>
            {dx !== 0 && <line className="rc-ear" x2={-dx} />}
            <rect x={-7} y={-12} width={14} height={24} rx={3} />
            <text y={4} textAnchor="middle">{k}</text>
          </g>
        ))}
        <g className="rc-plan-seat" transform={`translate(${X(0)} ${Z(0)})`}><path d="M-5 -5L5 5M-5 5L5 -5" /></g>
        {spots.map((m) => {
          const y = m.pos?.y.value ?? m.planned?.y ?? 0;
          const z = m.pos?.z.value ?? m.planned?.z ?? 0;
          return (
            <circle key={m.id} className={`rc-spot-dot rc-spot-${spotTone(m)}${state.selected === m.id ? " rc-sel" : ""}`} cx={X(y)} cy={Z(z)} r={4}
              onClick={() => dispatch({ type: "select", id: m.id })} />
          );
        })}
      </svg>
      <p className="rc-small rc-muted">The right side faces the front of the room. Heights follow the plan.</p>
    </div>
  );
}
