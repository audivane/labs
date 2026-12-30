import { groups, optionValue } from "../lib/designOptions";
import { message } from "../lib/presentation";
// Compare finished designs side by side: coverage, settings, band error at the centre,
// on average and at the worst position against each design's uncorrected baseline,
// predicted curves, and Verify measurements beside their matching predictions.
// Read only, and never ranked: the order is the order picked.

import { useEffect, useMemo, useState } from "react";
import type { CompareReply, Design } from "../contract";
import { useRC } from "../store/context";
import { db } from "../lib/format";
import {
  MAX_COMPARE, METRICS, bandLabels, compareFetchKey, compareQuery, coverage, curveKeys, deltaOf, entries, metricOf, missingDesigns,
  usable, verifyPairs, withoutBands, type Entry, type Metric,
} from "../lib/compare";
import { refineFrom, targetLabel } from "../lib/refine";
import { CurvePlot, type Series } from "./CurvePlot";
import { IWarn } from "./icons";

const DESIGN_COLORS = ["var(--ch-l)", "var(--ch-r)", "var(--ok)", "var(--fg)"];
const KEY_COLORS = ["var(--ch-l)", "var(--ch-r)", "var(--ok)", "var(--fg)", "var(--muted)"];
/** A variant's change against its baseline counts as worse from this much (the report's own
 * regression threshold). */
const WORSE_DB = 1.0;

function dashOf(e: Entry): string | undefined {
  if (e.baseline) return "2 3";
  return e.variant === "full" ? undefined : e.variant === "minphase" ? "7 4" : "10 3 2 3";
}

export function CompareView({ designs, onRefine }: { designs: Design[]; onRefine: (id: string) => void }) {
  const { state, transport } = useRC();
  const snap = state.snap!;
  const done = useMemo(() => designs.filter((d) => d.status === "done").sort((a, b) => b.created - a.created), [designs]);
  const [picked, setPicked] = useState<string[] | null>(null);
  // Default: the two latest finished designs. A pick that no longer exists drops out.
  const ids = (picked ?? done.slice(0, 2).map((d) => d.id)).filter((id) => done.some((d) => d.id === id));
  const [data, setData] = useState<{ key: string; reply: CompareReply | null; error: string | null } | null>(null);
  const [metric, setMetric] = useState<Metric | "all">("all");
  const [curve, setCurve] = useState<string | null>(null);
  // Refetch when the session, the pick, or the Verify data behind it changes.
  const fetchKey = compareFetchKey(snap, ids);
  useEffect(() => {
    if (!fetchKey) return;
    let live = true;
    const q = compareQuery(ids);
    transport.read<CompareReply>(q)
      .then((reply) => live && setData({ key: fetchKey, reply, error: null }))
      .catch((e) => live && setData({ key: fetchKey, reply: null, error: String(e instanceof Error ? e.message : e) }));
    return () => { live = false; };
  }, [fetchKey, transport]);  // ids are part of fetchKey

  if (!done.length) return null;
  const toggle = (id: string, on: boolean) => {
    const next = on ? [...ids, id] : ids.filter((x) => x !== id);
    setPicked(next.slice(0, MAX_COMPARE));
  };
  const current = data && data.key === fetchKey ? data : null;
  return (
    <section className="rc-card rc-stack rc-compare" aria-label="Compare designs">
      <div className="rc-row rc-wrap">
        <h3>Compare</h3>
        <span className="rc-muted rc-small">Predicted error against each design's own target, in dB (lower is closer). Not ranked.</span>
      </div>
      <div className="rc-row rc-wrap" role="group" aria-label="Designs to compare">
        {done.map((d) => (
          <label key={d.id} className="rc-switch">
            <input type="checkbox" checked={ids.includes(d.id)} disabled={!ids.includes(d.id) && ids.length >= MAX_COMPARE}
              onChange={(e) => toggle(d.id, e.target.checked)} />
            <span className="rc-num">{d.id}</span>
          </label>
        ))}
        {ids.length >= MAX_COMPARE && <span className="rc-note">Up to {MAX_COMPARE} at once</span>}
      </div>
      {!ids.length && <p className="rc-muted rc-small">Pick a design to see its predictions.</p>}
      {ids.length > 0 && !current && <p className="rc-muted rc-small">Loading</p>}
      {current?.error && <p className="rc-bad-text rc-small">Could not load the comparison ({message(current.error)}).</p>}
      {current?.reply && (
        <CompareBody reply={current.reply} asked={ids} designs={done} metric={metric} setMetric={setMetric}
          curve={curve} setCurve={setCurve} onRefine={onRefine} />
      )}
    </section>
  );
}

function CompareBody({ reply, asked, designs, metric, setMetric, curve, setCurve, onRefine }: {
  reply: CompareReply; asked: string[]; designs: Design[]; metric: Metric | "all"; setMetric: (m: Metric | "all") => void;
  curve: string | null; setCurve: (k: string) => void; onRefine: (id: string) => void;
}) {
  const es = entries(reply);
  const labels = bandLabels(es);
  const cov = coverage(reply.designs);
  const missing = missingDesigns(asked, reply);
  const noBands = withoutBands(es);
  const keys = curveKeys(es);
  const key = curve && keys.includes(curve) ? curve : keys[0] ?? null;
  const shown = metric === "all" ? METRICS : METRICS.filter(([m]) => m === metric);
  const colorOf = (id: string) => DESIGN_COLORS[reply.designs.findIndex((d) => d.id === id) % DESIGN_COLORS.length];
  const series: Series[] = [];
  const unplotted: string[] = [];
  if (key) {
    for (const e of es) {
      if (!(key in e.v.curves)) { unplotted.push(`${e.key}: no ${key} curve`); continue; }
      const c = usable(e.v.f, e.v.curves[key]);
      if (!c) { unplotted.push(`${e.key}: its ${key} curve does not match its frequencies`); continue; }
      series.push({ key: e.key, label: `${e.design} ${e.variant}`, f: e.v.f, c, color: e.baseline ? "var(--muted)" : colorOf(e.design), dash: dashOf(e), width: e.baseline ? 1.4 : undefined });
    }
  }
  const verified = es.filter((e) => !e.baseline && e.v.verify);
  return (
    <>
      {(reply.warnings.length > 0 || missing.length > 0 || reply.designs.some((d) => d.warnings.length > 0)) && (
        <div className="rc-notice rc-notice-warn">
          <IWarn />
          <ul className="rc-problems">
            {reply.warnings.map((w) => <li key={`g:${w}`}>{message(w)}</li>)}
            {reply.designs.flatMap((d) => d.warnings.map((w) => <li key={`${d.id}:${w}`}><span className="rc-num">{d.id}</span>: {message(w)}</li>))}
            {missing.map((id) => <li key={`m:${id}`}><span className="rc-num">{id}</span>: no comparison data from roomcal</li>)}
          </ul>
        </div>
      )}

      <div className="rc-table-wrap">
        <table className="rc-table rc-compare-table">
          <caption className="rc-sr">Coverage and settings</caption>
          <thead>
            <tr>
              <th scope="col">Design</th>
              {reply.designs.map((d) => (
                <th key={d.id} scope="col">
                  <span className="rc-inline"><i className="rc-lg-line" style={{ background: colorOf(d.id) }} /><span className="rc-num">{d.id}</span></span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr className={cov.sameCentre ? "" : "rc-differs"}>
              <th scope="row">Centre{!cov.sameCentre && <span className="rc-tag rc-warn rc-tag-sm">differs</span>}</th>
              {reply.designs.map((d) => <td key={d.id} className="rc-num">{d.centre || "-"}</td>)}
            </tr>
            <tr className={cov.samePositions ? "" : "rc-differs"}>
              <th scope="row">Positions{!cov.samePositions && <span className="rc-tag rc-warn rc-tag-sm">differ</span>}</th>
              {cov.rows.map((r) => (
                <td key={r.id}>
                  <span className="rc-num">{r.count}</span>
                  {r.missing.length > 0 && <span className="rc-block rc-small rc-warn-text">without <span className="rc-num">{r.missing.join(", ")}</span></span>}
                </td>
              ))}
            </tr>
            <SettingRows ids={reply.designs.map((d) => d.id)} designs={designs} />
            <tr>
              <th scope="row"><span className="rc-sr">Refine</span></th>
              {reply.designs.map((d) => (
                <td key={d.id}>
                  {designs.some((x) => x.id === d.id) && (
                    <button type="button" className="rc-btn rc-small-btn" onClick={() => onRefine(d.id)}>Refine {d.id}</button>
                  )}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>

      <div className="rc-row rc-wrap">
        <h4 className="rc-group-title">Band error</h4>
        <span className="rc-spacer" />
        <div className="rc-seg" role="group" aria-label="Metric">
          <button type="button" aria-pressed={metric === "all"} onClick={() => setMetric("all")}>All</button>
          {METRICS.map(([m, l]) => <button key={m} type="button" aria-pressed={metric === m} onClick={() => setMetric(m)}>{l}</button>)}
        </div>
      </div>
      {labels.length === 0 ? (
        <p className="rc-muted rc-small">No band figures in these reports.</p>
      ) : (
        <div className="rc-table-wrap">
          <table className="rc-table rc-compare-table rc-compare-bands">
            <caption className="rc-sr">Band error per design and variant</caption>
            <thead>
              <tr>
                <th scope="col" rowSpan={shown.length > 1 ? 2 : 1}>Band</th>
                {es.map((e) => (
                  <th key={e.key} scope="colgroup" colSpan={shown.length} className={`rc-entry-head${e.baseline ? " rc-baseline" : ""}`}>
                    <span className="rc-num">{e.design}</span> {e.baseline ? "uncorrected" : e.variant}
                  </th>
                ))}
              </tr>
              {shown.length > 1 && (
                <tr>
                  {es.map((e) => shown.map(([m, l, title]) => (
                    <th key={`${e.key}:${m}`} scope="col" className={`rc-r${m === "centre_db" ? " rc-entry-start" : ""}`} title={title}>{l}</th>
                  )))}
                </tr>
              )}
            </thead>
            <tbody>
              {labels.map((label) => (
                <tr key={label}>
                  <th scope="row" className="rc-nowrap">{label}</th>
                  {es.map((e) => shown.map(([m], i) => {
                    const v = metricOf(e.v, label, m);
                    const dlt = deltaOf(e, label, m);
                    const has = e.v.bands.some((b) => b.label === label);
                    return (
                      <td key={`${e.key}:${m}`} className={`rc-r rc-num${i === 0 ? " rc-entry-start" : ""}${e.baseline ? " rc-baseline" : ""}`}
                        title={v === null ? (has ? "No value for this band" : "This report has no such band") : undefined}>
                        {v === null ? <span className="rc-faint">{has ? "n/a" : "none"}</span> : v.toFixed(1)}
                        {dlt !== null && (
                          <span className={`rc-block rc-small ${dlt >= WORSE_DB ? "rc-warn-text" : "rc-muted"}`}>{db(dlt)}</span>
                        )}
                      </td>
                    );
                  }))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="rc-note">
        Under each corrected figure: its change against the same design's uncorrected baseline.
        {" "}Designs with different targets or positions are not on the same scale.
      </p>
      {noBands.length > 0 && (
        <p className="rc-small rc-warn-text"><IWarn size={14} /> No band figures for {noBands.map((e) => `${e.design} ${e.baseline ? "uncorrected" : e.variant}`).join(", ")}.</p>
      )}
      {es.some((e) => !e.base) && (
        <p className="rc-small rc-warn-text"><IWarn size={14} /> No uncorrected baseline for {[...new Set(es.filter((e) => !e.base).map((e) => e.design))].join(", ")}.</p>
      )}

      {keys.length > 0 && (
        <div className="rc-stack">
          <div className="rc-row rc-wrap">
            <h4 className="rc-group-title">Predicted response</h4>
            <span className="rc-spacer" />
            <label className="rc-inline rc-small">
              <span className="rc-muted">Curve</span>
              <select className="rc-select" value={key ?? ""} onChange={(e) => setCurve(e.target.value)}>
                {keys.map((k) => <option key={k} value={k}>{k}</option>)}
              </select>
            </label>
          </div>
          <CurvePlot series={series} label={`Predicted ${key}`} unit="dB, dotted: uncorrected, dashed: minimum phase" />
          {unplotted.length > 0 && <p className="rc-small rc-muted">Not drawn: {unplotted.join("; ")}.</p>}
        </div>
      )}

      {verified.map((e) => <VerifyCompare key={e.key} e={e} />)}
      {!verified.length && <p className="rc-small rc-muted">No Verify measurements for these variants yet.</p>}
    </>
  );
}

function SettingRows({ ids, designs }: { ids: string[]; designs: Design[] }) {
  const forms = ids.map((id) => {
    const d = designs.find((x) => x.id === id);
    return d ? refineFrom(d).form : null;
  });
  const rows: [string, (f: NonNullable<(typeof forms)[number]>) => string][] = [
    ["Target source", (f) => targetLabel(f.target)],
    ["Target tilt", (f) => f.target ? "Off" : `${db(f.tilt)} dB/oct`],
    ["Bass shelf", (f) => f.target ? "Off" : `${db(f.shelf)} dB`],
    ["Ringing cut", (f) => (f.ring ? `${db(f.ring)} dB` : "off")],
    ["Modal EQ", (f) => (f.modal ? "on" : "off")],
    ["Align L/R", (f) => (f.alignLr ? "on" : "off")],
  ];
  for (const option of groups.flatMap((g) => g.options)) {
    if (!forms.some((f) => f && optionValue(f.extra, option) !== option.initial)) continue;
    rows.push([option.label, (f) => {
      const value = optionValue(f.extra, option);
      if (option.toggle) return value ? "On" : "Off";
      if (option.choices) return option.choices[value] ?? "Custom";
      if (!value) return "Automatic";
      return value.split(",").map(Number).every(Number.isFinite) ? value.replace(",", " to ") : "Custom";
    }]);
  }
  return (
    <>
      {rows.map(([name, fmt]) => {
        const vals = forms.map((f) => (f ? fmt(f) : null));
        const differs = new Set(vals.filter((v) => v !== null)).size > 1;
        return (
          <tr key={name} className={differs ? "rc-differs" : ""}>
            <th scope="row">{name}{differs && <span className="rc-tag rc-warn rc-tag-sm">differs</span>}</th>
            {vals.map((v, i) => <td key={ids[i]} className="rc-num">{v ?? "-"}</td>)}
          </tr>
        );
      })}
    </>
  );
}

/** One variant's Verify measurement over its matching prediction, curve by curve. */
function VerifyCompare({ e }: { e: Entry }) {
  const { f, pf, pairs, unmatched, broken } = verifyPairs(e.v);
  const series: Series[] = [];
  pairs.forEach((p, i) => {
    const color = KEY_COLORS[i % KEY_COLORS.length];
    if (p.predicted) series.push({ key: `p:${p.key}`, label: `${p.key} predicted`, f: pf, c: p.predicted, color });
    if (p.measured) series.push({ key: `m:${p.key}`, label: `${p.key} measured`, f, c: p.measured, color, dash: "5 3" });
  });
  return (
    <div className="rc-stack rc-compare-verify">
      <div className="rc-row rc-wrap">
        <h4 className="rc-group-title">Verify of <span className="rc-num">{e.design}-{e.variant}</span></h4>
        <span className="rc-muted rc-small">solid: predicted, dashed: measured</span>
      </div>
      {e.v.verify?.note && <p className="rc-small rc-warn-text"><IWarn size={14} /> {message(e.v.verify.note)}</p>}
      <CurvePlot series={series} label={`Verify of ${e.design}-${e.variant}`} />
      {unmatched.length > 0 && <p className="rc-small rc-warn-text"><IWarn size={14} /> No matching prediction for {unmatched.join(", ")}.</p>}
      {broken.length > 0 && <p className="rc-small rc-warn-text"><IWarn size={14} /> Not drawn (length does not match its frequencies): {broken.join(", ")}.</p>}
    </div>
  );
}
