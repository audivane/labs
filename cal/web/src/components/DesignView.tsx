import { hasOtherSettings } from "../lib/designOptions";
import { message } from "../lib/presentation";
// Design: filter controls, the positions it will use, and each
// design's report (PNGs and report.md inline).

import { useCallback, useRef, useState } from "react";
import type { Design, Step, TargetCsv, TargetUpload } from "../contract";
import { useRC } from "../store/context";
import { ago, db } from "../lib/format";
import {
  LABEL_RE, changedFields, cleanLabel, defaultForm, designBody, neutralTarget, positionChange, refineFrom, targetLabel, type DesignForm,
} from "../lib/refine";
import { DesignOptions } from "./DesignOptions";
import { TargetLibrary } from "./TargetLibrary";
import { JobLog, latestJob } from "./JobLog";
import { MarkdownFile } from "./Markdown";
import { CompareView } from "./CompareView";
import { IUpload, IWarn } from "./icons";

const VARIANTS: [string, string][] = [["full", "Full"], ["minphase", "Minimum phase"]];

const FIELD_LABEL: Record<keyof DesignForm, string> = {
  target: "target curve", variants: "variants", label: "label", tilt: "target tilt", shelf: "bass shelf", ring: "ringing cut",
  modal: "modal EQ", alignLr: "L/R align", extra: "advanced settings",
};

/** The design the form was copied from (Refine), with what was read from it. */
interface RefineState { id: string; base: DesignForm; positions: string[]; centre: string | null; notes: string[] }

/** The form, Refine and Compare belong to one session: opening another starts them afresh. */
export function DesignView() {
  const { state } = useRC();
  return <DesignPane key={state.snap?.session?.name ?? ""} />;
}

function DesignPane() {
  const { state, send, toast } = useRC();
  const snap = state.snap!;
  const used = snap.measurements.filter((m) => m.include && m.status === "good" && !m.stale && (m.role === "seat" || m.role === "spread"));
  const seat = [...used].reverse().find((m) => m.role === "seat");
  const spread = used.filter((m) => m.role === "spread").length;
  const running = snap.designs.some((d) => d.status === "running");
  const [form, setForm] = useState<DesignForm>(defaultForm);
  const [refine, setRefine] = useState<RefineState | null>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const set = <K extends keyof DesignForm>(k: K, v: DesignForm[K]) => setForm((f) => ({ ...f, [k]: v }));
  // Switching the source form while a file is in flight supersedes that upload.
  const uploadVersion = useRef(0);
  const [uploading, setUploading] = useState(false);
  const cancelUpload = useCallback(() => {
    uploadVersion.current++;
    setUploading(false);
  }, []);
  const selectLibrary = async (name: string) => {
    if (!name || !snap.session) return;
    const version = ++uploadVersion.current;
    setUploading(true);
    try {
      const r = await send<{ target_csv: TargetCsv }>("/api/target-library", { session: snap.session.name, name });
      if (r.ok && version === uploadVersion.current) set("target", r.target_csv);
    } finally {
      if (version === uploadVersion.current) setUploading(false);
    }
  };
  const upload = async (file?: File) => {
    if (!file || !snap.session) return;
    const capture = file.name.toLowerCase().endsWith(".avcapture");
    if (file.size > (capture ? 1024 : 128) * 1024) {
      return toast(capture ? "Capture profile exceeds 1 MiB" : "Target CSV exceeds 128 KiB");
    }
    const version = ++uploadVersion.current;
    setUploading(true);
    try {
      const bytes = await file.arrayBuffer();
      if (version !== uploadVersion.current) return;
      const query: TargetUpload = { session: snap.session.name, name: file.name };
      const r = capture
        ? await send<{ target_csv: TargetCsv }>("/api/target-capture", bytes, { query })
        : await send<{ target_csv: TargetCsv }>("/api/target-csv", {
            ...query, text: new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes),
          });
      if (r.ok && version === uploadVersion.current) set("target", r.target_csv);
    } catch {
      if (version === uploadVersion.current) toast(capture ? "Could not read the capture profile" : "Could not read the target CSV as UTF-8");
    } finally {
      if (version === uploadVersion.current) setUploading(false);
    }
  };
  const startRefine = useCallback((id: string) => {
    const d = snap.designs.find((x) => x.id === id);
    if (!d) return;
    cancelUpload();
    const r = refineFrom(d);
    setForm(r.form);
    setRefine({ id, base: r.form, positions: r.positions, centre: r.centre, notes: r.notes });
    formRef.current?.scrollIntoView?.({ block: "start", behavior: "smooth" });
  }, [cancelUpload, snap.designs]);
  const fresh = () => {
    cancelUpload();
    setForm(defaultForm());
    setRefine(null);
  };
  const run = async () => {
    const r = await send<{ design?: string }>("/api/design", designBody(form, snap.session?.name));
    if (r.ok) {
      toast(`Design ${r.design ? r.design + " " : ""}started${refine ? ` from ${refine.id}'s settings` : ""}`, "ok");
      setRefine(null);
    }
  };
  const labelOk = LABEL_RE.test(form.label.trim() || "room");
  const canRun = !uploading && !!seat && form.variants.length > 0 && labelOk && !running && !snap.run;
  const pos = refine ? positionChange({ positions: refine.positions, centre: refine.centre }, { positions: used.map((m) => m.id), centre: seat?.id ?? null }) : null;
  const changed = refine ? changedFields(refine.base, form) : [];
  return (
    <section className="rc-pane rc-design">
      <div className="rc-pane-head">
        <h2>Design</h2>
      </div>
      <form ref={formRef} className="rc-card rc-stack" onSubmit={(e) => { e.preventDefault(); if (canRun) void run(); }}
        onInvalid={(e) => { const section = (e.target as HTMLElement).closest("details"); if (section) section.open = true; }}>
        {refine && (
          <div className="rc-notice rc-refine" role="status">
            <div className="rc-stack">
              <p>
                Refining <span className="rc-num">{refine.id}</span> as a new design.
              </p>
              {pos && (pos.same ? (
                <p className="rc-small rc-muted">Same {used.length} runs and centre as <span className="rc-num">{refine.id}</span>.</p>
              ) : (
                <p className="rc-small rc-warn-text">
                  <IWarn size={14} /> Runs changed since <span className="rc-num">{refine.id}</span>; the new design uses the current ones:
                  {pos.added.length > 0 && <> added <span className="rc-num">{pos.added.join(", ")}</span>;</>}
                  {pos.removed.length > 0 && <> no longer included <span className="rc-num">{pos.removed.join(", ")}</span>;</>}
                  {pos.centre && <> centre <span className="rc-num">{pos.centre[0] ?? "none"}</span> to <span className="rc-num">{pos.centre[1] ?? "none"}</span>.</>}
                </p>
              ))}
              {changed.length > 0 && <p className="rc-small">Changed from <span className="rc-num">{refine.id}</span>: {changed.map((k) => FIELD_LABEL[k]).join(", ")}.</p>}
              {hasOtherSettings(form.extra) && <p className="rc-small rc-warn-text">This design includes additional saved settings. Reset advanced settings to clear them.</p>}
              {refine.notes.map((n) => <p key={n} className="rc-small rc-warn-text"><IWarn size={14} /> {message(n)}</p>)}
              <div className="rc-row rc-wrap">
                <button type="button" className="rc-btn rc-small-btn" onClick={() => startRefine(refine.id)} disabled={!changed.length}>Undo my changes</button>
                <button type="button" className="rc-btn rc-small-btn" onClick={fresh}>Start from defaults</button>
              </div>
            </div>
          </div>
        )}
        <p>
          Uses <strong>{used.length}</strong> runs: {seat ? <>seat <span className="rc-num">{seat.id}</span> as the centre</> : "no seat run"}, {spread} spread.
        </p>
        {!seat && <p className="rc-small rc-bad-text">Measure the seat first.</p>}
        {seat && spread < 4 && <p className="rc-small rc-warn-text"><IWarn size={14} /> Aim for at least six spread spots.</p>}
        <div className="rc-form-grid">
          <div className="rc-field">
            <span>Variants</span>
            <div className="rc-row rc-wrap">
              {VARIANTS.map(([v, l]) => (
                <label key={v} className="rc-switch">
                  <input type="checkbox" checked={form.variants.includes(v)}
                    onChange={(e) => set("variants", e.target.checked ? VARIANTS.map(([x]) => x).filter((x) => x === v || form.variants.includes(x)) : form.variants.filter((x) => x !== v))} />
                  <span>{l}</span>
                </label>
              ))}
            </div>
          </div>
          <label className="rc-field">
            <span>Label</span>
            <input className="rc-input" value={form.label} maxLength={40} onChange={(e) => set("label", cleanLabel(e.target.value))} />
            {!labelOk && <span className="rc-small rc-bad-text">Start with a letter or digit.</span>}
          </label>
          <div className="rc-field rc-span">
            <span>Target curve</span>
            <TargetLibrary disabled={uploading} select={selectLibrary} />
            <div className="rc-row rc-wrap">
              <button type="button" className="rc-btn" onClick={() => { cancelUpload(); setForm(neutralTarget); }}>
                Neutral for Speaker Lab
              </button>
              <span className="rc-small rc-muted">Set tilt and bass shelf to zero. Speaker Lab supplies the curve.</span>
            </div>
            <div className="rc-row rc-wrap">
              <label className="rc-btn rc-file">
                <IUpload /> {uploading ? "Reading target" : form.target ? "Replace target" : "Upload CSV or capture"}
                <input type="file" accept=".csv,.avcapture,text/csv" disabled={uploading}
                  onChange={(e) => { void upload(e.target.files?.[0]); e.target.value = ""; }} />
              </label>
              {form.target && <>
                <span className="rc-small" style={{ overflowWrap: "anywhere" }}>{targetLabel(form.target)} · {form.target.points} points · {form.target.lo_hz} to {form.target.hi_hz} Hz</span>
                <button type="button" className="rc-btn rc-small-btn" disabled={uploading} onClick={() => set("target", undefined)}>Remove target</button>
              </>}
              <details className="rc-details">
                <summary>Supported files</summary>
                <p className="rc-small rc-muted">Use an .avcapture profile up to 1 MiB or a CSV up to 128 KiB with frequency_hz and gain_db columns in increasing frequency order. Only the curve is saved. It replaces tilt and bass shelf.</p>
              </details>
            </div>
          </div>
          {!form.target && <>
            <Slider label="Target tilt" unit="dB/oct" min={-1.5} max={0} step={0.1} value={form.tilt} onChange={(v) => set("tilt", v)} />
            <Slider label="Bass shelf" unit="dB" min={-3} max={6} step={0.5} value={form.shelf} onChange={(v) => set("shelf", v)} />
          </>}
          <Slider label="Ringing cut" unit="dB" min={0} max={6} step={0.5} value={form.ring} onChange={(v) => set("ring", v)} hint="0 is off" />
          <div className="rc-field">
            <span>Options</span>
            <label className="rc-switch"><input type="checkbox" checked={form.modal} onChange={(e) => set("modal", e.target.checked)} /><span>Modal EQ for room resonances</span></label>
            <label className="rc-switch"><input type="checkbox" checked={form.alignLr} onChange={(e) => set("alignLr", e.target.checked)} /><span>Align left and right arrival</span></label>
          </div>
          <DesignOptions sub={snap.setup.sub} extra={form.extra} custom={!!form.target} onChange={(v) => set("extra", v)} />
        </div>
        <div>
          <button type="submit" className="rc-btn rc-primary rc-big" disabled={!canRun}>
            {running ? "Design running" : refine ? `Run new design from ${refine.id}` : "Run design"}
          </button>
        </div>
      </form>
      <JobLog job={latestJob(snap.jobs, "design")} />
      <CompareView designs={snap.designs} onRefine={startRefine} />
      {snap.designs.map((d) => <DesignCard key={d.id} d={d} onRefine={startRefine} />)}
    </section>
  );
}

function Slider({ label, unit, min, max, step, value, onChange, hint }: { label: string; unit: string; min: number; max: number; step: number; value: number; onChange: (v: number) => void; hint?: string }) {
  // A refined design may hold a value outside the usual range: widen the range to show it.
  min = Math.min(min, value);
  max = Math.max(max, value);
  return (
    <label className="rc-field">
      <span>{label}{hint ? <span className="rc-note"> ({hint})</span> : null}</span>
      <span className="rc-row">
        <input type="range" className="rc-range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
        <output className="rc-num rc-small">{db(value, Number.isInteger(value * 10) ? 1 : 2)} {unit}</output>
      </span>
    </label>
  );
}

function DesignCard({ d, onRefine }: { d: Design; onRefine: (id: string) => void }) {
  const { state, dispatch, send, transport } = useRC();
  const snap = state.snap!;
  const [inReport, setInReport] = useState<string[]>([]);
  const onImages = useCallback((p: string[]) => setInReport(p), []);
  const go = (step: Step) => {
    dispatch({ type: "view", step });
    if (step !== snap.step) void send("/api/step", { step });
  };
  const loaded = snap.loaded?.design === d.id ? snap.loaded.variant : null;
  const gallery = d.pngs.filter((p) => !inReport.includes(p));
  return (
    <article className="rc-card rc-stack rc-design-card">
      <div className="rc-row rc-wrap">
        <h3 className="rc-num">{d.id}</h3>
        <span className={`rc-tag ${d.status === "done" ? "rc-ok" : d.status === "failed" ? "rc-bad" : ""}`}>{d.status === "done" ? "Done" : d.status === "failed" ? "Failed" : "Running"}</span>
        <span className="rc-muted rc-small">{ago(d.created, snap.server_time)}, {d.positions.length} runs, centre <span className="rc-num">{d.centre}</span></span>
        {loaded && <span className="rc-tag rc-ok">Loaded: {loaded}</span>}
      </div>
      {d.target_csv && <p className="rc-small" style={{ overflowWrap: "anywhere" }}>Target curve · {targetLabel(d.target_csv)}</p>}
      {d.warnings.map((w) => <p key={w} className="rc-small rc-warn-text"><IWarn size={14} /> {message(w, "Check the design settings before loading.")}</p>)}
      {d.status === "failed" && (
        <div className="rc-row rc-wrap">
          <button type="button" className="rc-btn" onClick={() => onRefine(d.id)}>Refine</button>
        </div>
      )}
      {d.status === "done" && (
        <>
          <div className="rc-row rc-wrap">
            {snap.devices?.audivane && <button type="button" className="rc-btn rc-primary" onClick={() => go("load")}>Load a variant</button>}
            <button type="button" className="rc-btn" onClick={() => onRefine(d.id)}>Refine</button>
          </div>
          {gallery.length > 0 && (
            <div className="rc-gallery">
              {gallery.map((p) => <img key={p} className="rc-report-img" src={transport.fileUrl(p)} alt={p.split("/").pop()} loading="lazy" />)}
            </div>
          )}
          <details className="rc-details">
            <summary>Report</summary>
            <MarkdownFile path={`${d.dir}/report/report.md`} onImages={onImages} />
          </details>
        </>
      )}
    </article>
  );
}
