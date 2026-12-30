// 1/6-octave response of one measurement, per target, mic calibration applied
// by the server. Hand-drawn SVG.

import { useEffect, useState } from "react";
import type { Response } from "../contract";
import { useRC } from "../store/context";
import { F_HI, F_LO, F_TICKS, dbRange, logX, pathOf } from "../lib/plot";
import { hz, targetLabel } from "../lib/format";
import { useWidth } from "../lib/useSize";

const cache = new Map<string, Response>();

export function useResponse(id: string | null): { data: Response | null; error: string | null } {
  const { transport } = useRC();
  const [data, setData] = useState<Response | null>(id ? cache.get(id) ?? null : null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!id) return;
    let live = true;
    const hit = cache.get(id);
    setData(hit ?? null);
    setError(null);
    if (hit) return;
    transport
      .read<Response>(`/api/measurements/${encodeURIComponent(id)}/response`)
      .then((r) => {
        cache.set(id, r);
        if (live) setData(r);
      })
      .catch((e) => live && setError(String(e)));
    return () => {
      live = false;
    };
  }, [id, transport]);
  return { data, error };
}

const COLOR: Record<string, string> = { L: "var(--ch-l)", R: "var(--ch-r)", S: "var(--muted)" };

export function ResponsePlot({ id, calibrated }: { id: string; calibrated: boolean }) {
  const { data, error } = useResponse(id);
  if (error) return <p className="rc-small rc-bad-text">Could not load the response.</p>;
  return <ResponseChart data={data} calibrated={calibrated} />;
}

export function ResponseChart({ data, calibrated, earPaths = false }: {
  data: Response | null; calibrated: boolean; earPaths?: boolean;
}) {
  const [ref, width] = useWidth<HTMLDivElement>(480);
  const H = Math.round(Math.min(260, Math.max(180, width * 0.5)));
  const m = { l: 34, r: 10, t: 10, b: 22 };
  const color = (k: string, i: number) => earPaths
    ? ["var(--ch-l)", "var(--ch-r)", "var(--ok)", "var(--warn)"][i % 4]
    : COLOR[k] ?? "var(--fg)";
  const curves = data ? Object.entries(data.curves) : [];
  const [lo, hi] = dbRange(curves.map(([, c]) => c));
  const X = (f: number) => logX(f, m.l, width - m.r);
  const Y = (d: number) => m.t + ((hi - d) / (hi - lo)) * (H - m.t - m.b);
  const dbTicks: number[] = [];
  for (let v = lo; v <= hi; v += 10) dbTicks.push(v);
  return (
    <div ref={ref} className="rc-resp">
      <svg width={width} height={H} role="img" aria-label="Frequency response">
        <rect className="rc-plot-bg" x={m.l} y={m.t} width={width - m.l - m.r} height={H - m.t - m.b} />
        {!calibrated && <rect className="rc-uncal" x={X(8000)} y={m.t} width={X(F_HI) - X(8000)} height={H - m.t - m.b}><title>Uncalibrated above about 8 kHz</title></rect>}
        {F_TICKS.map((f) => (
          <g key={f}>
            <line className="rc-grid-line" x1={X(f)} x2={X(f)} y1={m.t} y2={H - m.b} />
            <text className="rc-plot-label" x={X(f)} y={H - 6} textAnchor="middle">{hz(f)}</text>
          </g>
        ))}
        {dbTicks.map((v) => (
          <g key={v}>
            <line className="rc-grid-line" x1={m.l} x2={width - m.r} y1={Y(v)} y2={Y(v)} />
            <text className="rc-plot-label" x={m.l - 4} y={Y(v) + 3} textAnchor="end">{v}</text>
          </g>
        ))}
        {data && curves.map(([k, c], i) => (
          <path key={k} className="rc-curve" d={pathOf(data.f.map((f) => X(Math.min(F_HI, Math.max(F_LO, f)))), c.map((v) => Y(Math.max(lo - 5, Math.min(hi + 5, v)))))} style={{ stroke: color(k, i) }} />
        ))}
        {!data && <text className="rc-plot-label" x={width / 2} y={H / 2} textAnchor="middle">Loading</text>}
      </svg>
      <div className="rc-legend rc-small">
        {curves.map(([k], i) => <span key={k}><i className="rc-lg-line" style={{ background: color(k, i) }} /> {earPaths ? k : targetLabel(k)}</span>)}
        <span className="rc-muted">{earPaths ? "dB" : calibrated ? "dB, 1/6 octave, mic calibration applied" : "dB, 1/6 octave"}</span>
      </div>
    </div>
  );
}
