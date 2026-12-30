// Overlaid dB curves on a log frequency axis, each on its own frequency grid.
// Same look as ResponsePlot. Non-finite values leave gaps.

import { F_HI, F_LO, F_TICKS, dbRange, logX, pathOf } from "../lib/plot";
import { hz } from "../lib/format";
import { useWidth } from "../lib/useSize";

export interface Series { key: string; label: string; f: number[]; c: number[]; color: string; dash?: string; width?: number }

export function CurvePlot({ series, label, unit = "dB" }: { series: Series[]; label: string; unit?: string }) {
  const [ref, width] = useWidth<HTMLDivElement>(480);
  const H = Math.round(Math.min(280, Math.max(190, width * 0.5)));
  const m = { l: 34, r: 10, t: 10, b: 22 };
  const [lo, hi] = dbRange(series.map((s) => s.c));
  const X = (f: number) => logX(Math.min(F_HI, Math.max(F_LO, f)), m.l, width - m.r);
  const Y = (d: number) => m.t + ((hi - d) / (hi - lo)) * (H - m.t - m.b);
  const ticks: number[] = [];
  for (let v = lo; v <= hi; v += 10) ticks.push(v);
  return (
    <div ref={ref} className="rc-resp">
      <svg width={width} height={H} role="img" aria-label={label}>
        <rect className="rc-plot-bg" x={m.l} y={m.t} width={width - m.l - m.r} height={H - m.t - m.b} />
        {F_TICKS.map((f) => (
          <g key={f}>
            <line className="rc-grid-line" x1={X(f)} x2={X(f)} y1={m.t} y2={H - m.b} />
            <text className="rc-plot-label" x={X(f)} y={H - 6} textAnchor="middle">{hz(f)}</text>
          </g>
        ))}
        {ticks.map((v) => (
          <g key={v}>
            <line className="rc-grid-line" x1={m.l} x2={width - m.r} y1={Y(v)} y2={Y(v)} />
            <text className="rc-plot-label" x={m.l - 4} y={Y(v) + 3} textAnchor="end">{v}</text>
          </g>
        ))}
        {series.map((s) => (
          <path key={s.key} className="rc-curve" d={pathOf(s.f.map(X), s.c.map((v) => (Number.isFinite(v) ? Y(Math.max(lo - 5, Math.min(hi + 5, v))) : NaN)))}
            style={{ stroke: s.color, strokeDasharray: s.dash, strokeWidth: s.width }} />
        ))}
        {!series.length && <text className="rc-plot-label" x={width / 2} y={H / 2} textAnchor="middle">No curves</text>}
      </svg>
      <div className="rc-legend rc-small">
        {series.map((s) => (
          <span key={s.key}>
            <svg className="rc-lg-svg" width="18" height="6" aria-hidden="true"><line x1="0" y1="3" x2="18" y2="3" style={{ stroke: s.color, strokeDasharray: s.dash, strokeWidth: 2.5 }} /></svg> {s.label}
          </span>
        ))}
        <span className="rc-muted">{unit}</span>
      </div>
    </div>
  );
}
