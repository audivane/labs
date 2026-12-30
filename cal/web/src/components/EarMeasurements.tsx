import { useEffect, useState } from "react";
import { useRC } from "../store/context";
import {
  validateEarPlan, EAR_KIND_LABEL, EAR_PLACEMENT_LABEL,
  type EarKind, type EarPlacement, type EarPositionInput,
} from "../lib/ears";
import { EAR_MAX_LEVEL, defaultEarLevel, eligible, exportSelection, libraryFiles, playbackBlockers, stereoPositions, type EarSession, type EarTake, type ExportKind, type Files, type TakeMode } from "../lib/earSession";
import { IDownload, IRefresh, IUpload } from "./icons";
import { LevelControl } from "./LevelControl";
import { ResponseChart } from "./ResponsePlot";

// The sequence survives workspace remounts on the same event stream.
let captureSequence = 0;

const modes = { demo: "Demo", generate: "Stimulus", import: "Import", capture: "Live" };
const actions = { demo: "Create demo take", generate: "Generate stimulus", import: "Import recording", capture: "Capture" };
const outputs = { transfer: "Transfer", headphone: "Headphone EQ", hrtf: "HRTF" };
const instructions = {
  brir: "Measure both ears together. Keep the speakers fixed between open and blocked takes.",
  headphone: "Reseat the headphones between takes. Correction needs at least five good fits.",
  direction: "Measure one direction, then take its reference without moving the speaker.",
  reference: "Remove the head and place both probes at the head centre. Keep the source and gain fixed.",
};

function Choices<T extends string>({ label, options, value, select, disabled }: {
  label: string; options: Record<T, string>; value: T; select: (v: T) => void; disabled?: T;
}) {
  return <div className="rc-seg" role="group" aria-label={label}>
    {(Object.keys(options) as T[]).map(k => <button key={k} type="button" disabled={k === disabled}
      aria-pressed={k === value} onClick={() => select(k)}>{options[k]}</button>)}
  </div>;
}

export function EarMeasurements() {
  const { state, dispatch, send } = useRC();
  const setup = () => {
    dispatch({ type: "view", step: "setup" });
    if (state.snap?.step !== "setup") void send("/api/step", { step: "setup" });
  };
  return <section className="rc-pane rc-ears">
    <div className="rc-pane-head">
      <h2>Ear measurements</h2>
      <span className="rc-spacer" />
      <button type="button" className="rc-btn" onClick={setup}>Open Setup</button>
    </div>
    <EarWorkspace key={state.snap?.session?.name} />
  </section>;
}

function EarWorkspace() {
  const { state, transport } = useRC();
  const snap = state.snap!;
  const running = !!snap.run;
  const [data, setData] = useState<EarSession>();
  const [error, setError] = useState(false);
  const [revision, refresh] = useState(0);
  const [tab, setTab] = useState<"new" | "history" | "export">("new");
  const [busy, setBusy] = useState(false);
  const [selected, select] = useState("");
  const routeKey = JSON.stringify([snap.setup.playback, snap.setup.capture, snap.devices, snap.server.dry, state.stream]);
  const [loadedRoute, setLoadedRoute] = useState("");
  useEffect(() => {
    if (running) return;
    let live = true;
    setError(false);
    transport.read<EarSession>("/api/ears").then(result => {
      if (!live) return;
      if (result.session !== snap.session?.name) setError(true);
      else {
        setData(result);
        setLoadedRoute(routeKey);
      }
    }).catch(() => live && setError(true));
    return () => { live = false; };
  }, [transport, revision, running, routeKey, snap.session?.name]);

  const reload = () => refresh(n => n + 1);
  const finish = () => {
    select("");
    setTab("history");
    reload();
  };
  return <div className="rc-card rc-stack">
    <div className="rc-row">
      <Choices label="Ear workflow" options={{ new: "New take", history: "History", export: "Export" }} value={tab} select={setTab} />
      <button type="button" className="rc-icon-btn" aria-label="Refresh ear measurements" disabled={running || busy} onClick={reload}><IRefresh /></button>
    </div>
    {running && <p role="status" className="rc-small">Run in progress. Use Stop in the header to cancel.</p>}
    {error ? <p role="alert" className="rc-bad-text">Could not load ear measurements. Refresh to retry.</p> :
      !data ? <p role="status">{running ? "Waiting for the run to finish." : "Loading takes…"}</p> : <>
        <div hidden={tab !== "new"}>
          <TakeForm data={data} locked={busy || running || loadedRoute !== routeKey} active={tab === "new"} setBusy={setBusy} finish={finish} />
        </div>
        {tab === "history" && data.failures?.[0] && <p role="alert" className="rc-small rc-bad-text">Last capture failure · {data.failures[0]}</p>}
        {tab === "history" && <History data={data} locked={busy || running} setBusy={setBusy} selected={selected} select={select} />}
        {tab === "export" && <Exports data={data} locked={busy || running} setBusy={setBusy} reload={reload} />}
      </>}
  </div>;
}

type ActionProps = { data: EarSession; locked: boolean; setBusy: (v: boolean) => void };

function FileField({ label, file, set, wav }: { label: string; file?: File; set: (f?: File) => void; wav?: boolean }) {
  return <label className="rc-btn rc-file">
    <IUpload /><span className="rc-ellipsis">{file ? `${label} · ${file.name}` : label}</span>
    <input type="file" aria-label={label} accept={wav ? ".wav,audio/wav" : ".txt,.cal,.csv,text/plain"}
      onChange={e => set(e.target.files?.[0])} />
  </label>;
}

// Finish I/O before enabling Capture. A slow file read must never
// trigger playback after a tab change, session change or unmount.
function useCalibration(file?: File) {
  const [result, setResult] = useState<{ file: File; text: string }>();
  useEffect(() => {
    if (!file) return;
    let active = true;
    const read = file.size > 128 * 1024 ? Promise.resolve("") : file.text();
    read.catch(() => "").then(text => {
      if (active) setResult({ file, text });
    });
    return () => { active = false; };
  }, [file]);
  return result && result.file === file ? result.text : undefined;
}

function LiveSetup({ data, directional }: { data: EarSession; directional: boolean }) {
  const { state, send } = useRC();
  const { setup, devices, jobs } = state.snap!;
  const { capture, playback } = setup;
  const { blockers, route } = data;
  const scanning = jobs.some(j => j.kind === "scan" && j.status === "running");
  const sources = devices?.capture ?? [];
  const selected = sources.findIndex(d => d.id === capture.device && d.backend === capture.backend);
  const counts = sources[selected]?.channel_counts ?? [];
  const minimum = directional ? 3 : 2;
  const directPair = { ...playback.targets, L: [{ device: "master", channel: 0 }], R: [{ device: "master", channel: 1 }] };
  return <div className="rc-stack">
    <p className="rc-small">Record both ear mics{directional && " and electrical timing"} simultaneously on one 48 kHz clock.
      A mono room mic cannot provide two independent ear signals.</p>
    {route && <p className="rc-small" style={{ overflowWrap: "anywhere" }}>{route.main_device} · outputs {route.output_pair.map(n => n + 1).join(" / ")}
      {" · "}{route.capture.device} · {route.capture.channels} inputs</p>}
    {(!route || route.capture.channels < minimum) && <div className="rc-row rc-wrap">
      <button type="button" className="rc-btn" disabled={scanning} onClick={() => void send("/api/devices/scan", {})}>
        <IRefresh />{scanning ? "Scanning" : "Rescan devices"}
      </button>
      {blockers?.route && <button type="button" className="rc-btn"
        onClick={() => void send("/api/setup", { playback: { backend: "audivane", targets: directPair } })}>
        Use main L/R in Setup
      </button>}
      {(blockers?.input || (route && route.capture.channels < minimum)) && sources.length > 0 && <>
        <label className="rc-field"><span>Setup capture device</span>
          <select className="rc-select" value={selected} onChange={e => {
            const d = sources[Number(e.target.value)];
            const channels = d.backend === "pw" ? d.channels ?? 2
              : d.channel_counts?.find(n => n >= minimum) ?? d.channel_counts?.[0] ?? minimum;
            void send("/api/setup", { capture: { device: d.id, backend: d.backend, channels, mic_ch: 0 } });
          }}>
            {selected < 0 && <option value={-1} disabled>Choose a device</option>}
            {sources.map((d, i) => <option value={i} key={i}>{d.label} ({d.backend === "pw" ? "PipeWire" : "ALSA"})</option>)}
          </select>
        </label>
        {counts.some(n => n >= minimum) && <label className="rc-field"><span>Setup input count</span>
          <select className="rc-select" value={capture.channels} onChange={e => {
            const channels = Number(e.target.value);
            void send("/api/setup", { capture: { channels, mic_ch: Math.min(capture.mic_ch, channels - 1) } });
          }}>
            {counts.map(n => <option key={n} value={n} disabled={n < minimum}>{n}</option>)}
          </select>
        </label>}
      </>}
    </div>}
    {directional && <span className="rc-small">L sweep · R electrical sync only</span>}
  </div>;
}

function TakeForm({ data, active, locked, setBusy, finish }: ActionProps & { active: boolean; finish: () => void }) {
  const { state, send, toast, transport } = useRC();
  const { route, session } = data;
  const [mode, setMode] = useState<TakeMode>("demo");
  const [kind, setKind] = useState<EarKind>("brir");
  const [placement, setPlacement] = useState<EarPlacement>("open_entrance");
  const [setupId, setSetupId] = useState("desk-1");
  const [positions, setPositions] = useState<EarPositionInput[]>([
    { az: "30", el: "0", metres: "1.5" }, { az: "-30", el: "0", metres: "1.5" },
  ]);
  const [channels, setChannels] = useState(["1", "2", "3"]);
  const [gateStart, setGateStart] = useState("0");
  const [gateEnd, setGateEnd] = useState("10");
  const [gain, setGain] = useState("");
  const [left, setLeft] = useState<File>();
  const [right, setRight] = useState<File>();
  const [wav, setWav] = useState<File>();
  const [editingLevel, setEditingLevel] = useState(false);
  const [liveLevel, setLiveLevel] = useState(defaultEarLevel(kind));
  const [offlineLevel, setOfflineLevel] = useState(defaultEarLevel(kind));
  const directional = kind === "direction" || kind === "reference";
  const demo = mode === "demo";
  const live = mode === "capture";
  const dry = state.snap!.server.dry;
  const leftText = useCalibration(left);
  const rightText = useCalibration(right);
  const blockers = live ? playbackBlockers(data, directional, !!state.stream && state.synced) : [];
  if (!demo) {
    for (const [side, file, text] of [["left", left, leftText], ["right", right, rightText]] as const) {
      if (!file) blockers.push(`Choose the ${side} microphone calibration file.`);
      else if (text === undefined) blockers.push(`Reading the ${side} calibration…`);
      else if (!text.trim()) blockers.push(`Choose a readable ${side} calibration file up to 128 KiB.`);
    }
    if (!gain.trim()) blockers.push("Record the amplifier and microphone gain settings in Gain note.");
    if (mode === "import" && !wav) blockers.push("Choose the simultaneous 48 kHz recording.");
  }
  const geometry = {
    kind, placement, setupId, outDir: "ears/take", positions: positions.slice(0, directional ? 1 : 2),
    gateStart, gateEnd,
  };
  const { plan, errors } = validateEarPlan({ ...geometry, mode: "demo", calLeft: "", calRight: "", gainNote: "" });
  const [micLeft, micRight, timing] = channels.map(v => Number(v) - 1);
  const inputs = directional ? [micLeft, micRight, timing] : [micLeft, micRight];
  const limit = live && route ? route.capture.channels : 64;
  const validInputs = new Set(inputs).size === inputs.length && inputs.every(v => Number.isInteger(v) && v >= 0 && v < limit);
  const ready = !editingLevel && plan && validInputs && !blockers.length;

  async function take() {
    if (!ready || !plan || locked || !active) return;
    if (live && (document.visibilityState !== "visible" || dry || !route)) return;
    setBusy(true);
    try {
      let upload: string | undefined;
      if (mode === "import") {
        if (wav!.size > 64 * 1024 * 1024) { toast("Choose a WAV up to 64 MiB."); return; }
        const result = await send<{ upload: string }>("/api/ears/upload", wav!, { query: { session } });
        if (!result.ok) return;
        upload = result.upload;
      }
      const body = {
        session, mode, kind, placement, setup_id: plan.setupId, positions: plan.positions.map(p => [p.az, p.el, p.metres]),
        level_db: live ? liveLevel : offlineLevel, mic_left: micLeft, mic_right: micRight, det_ch: directional ? timing : micLeft,
        ...(directional && { gate_ms: plan.gateMs }), gain_note: demo ? "" : gain.trim(),
        cal_left: demo ? "" : leftText, cal_right: demo ? "" : rightText,
        ...(upload && { upload }), ...(live && { ...route, conn: state.stream, sequence: ++captureSequence }),
      };
      const result = live ? await transport.command("/api/ears/take", body) : await send("/api/ears/take", body);
      if (!result.ok && live) toast(result.detail ?? "Check the route and try again.");
      if (result.ok || (!result.ok && result.detail?.includes("capture rejected"))) {
        if (mode === "import") setWav(undefined);
        finish();
      }
    } catch {
      toast("Could not read the selected files. Choose them again.");
    } finally {
      setBusy(false);
    }
  }

  return <fieldset className="rc-stack" disabled={locked}>
    <h3>1. Choose a measurement</h3>
    <Choices label="Measurement kind" options={EAR_KIND_LABEL} value={kind} select={k => {
      if (k === kind) return;
      setKind(k);
      setEditingLevel(false);
      setLiveLevel(defaultEarLevel(k));
      setOfflineLevel(defaultEarLevel(k));
    }} />
    <p className="rc-small rc-muted">{instructions[kind]}</p>
    <div className="rc-ears-grid">
      <label className="rc-field"><span>Setup ID</span>
        <input className="rc-input" value={setupId} onChange={e => setSetupId(e.target.value)} />
      </label>
      <div className="rc-field"><span>Placement</span>
        <Choices label="Placement" options={EAR_PLACEMENT_LABEL} value={placement} select={setPlacement} />
      </div>
    </div>
    <h3>2. Position {directional ? "the source" : "the sources"}</h3>
    <p className="rc-small rc-muted">Positive azimuth is left. Negative azimuth is right.</p>
    <div className="rc-ears-pos">
      <span /><span>Azimuth °</span><span>Elevation °</span><span>Distance m</span>
    </div>
    {positions.slice(0, directional ? 1 : 2).map((p, i) => <div className="rc-ears-pos" key={i}>
      <strong>{i ? "R" : "L"}</strong>
      {(["az", "el", "metres"] as const).map((key, j) => <input key={key} className="rc-input rc-num" inputMode="decimal"
        aria-label={`Position ${i + 1} ${["azimuth", "elevation", "distance"][j]}`} value={p[key]}
        onChange={e => setPositions(positions.map((v, n) => i === n ? { ...v, [key]: e.target.value } : v))} />)}
    </div>)}
    <details>
      <summary>Inputs{directional ? " & gate" : ""} · {inputs.map(v => Number.isInteger(v) && v >= 0 ? v + 1 : "?").join(" / ")}
        {directional && ` · ${gateStart} to ${gateEnd} ms`}</summary>
      <div className="rc-row rc-wrap">
        {["Left mic", "Right mic", "Timing"].slice(0, inputs.length).map((name, i) => <label key={name} className="rc-field">
          <span>{name}</span>
          <input className="rc-input rc-num" type="number" min="1" max={limit} value={channels[i]}
            onChange={e => setChannels(channels.map((v, n) => i === n ? e.target.value : v))} />
        </label>)}
      </div>
      {directional && <>
        <div className="rc-row">
          <label className="rc-field"><span>Gate start (ms)</span>
            <input className="rc-input rc-num" inputMode="decimal" value={gateStart} onChange={e => setGateStart(e.target.value)} />
          </label>
          <label className="rc-field"><span>Gate end (ms)</span>
            <input className="rc-input rc-num" inputMode="decimal" value={gateEnd} onChange={e => setGateEnd(e.target.value)} />
          </label>
        </div>
        <p className="rc-small rc-muted">Route output R to the timing input. Gate both arrivals before the first reflection (1–30 ms).</p>
      </>}
    </details>
    {!validInputs && limit >= inputs.length && <p role="alert" className="rc-small rc-bad-text">
      Open Inputs and choose distinct channels from 1 to {limit}.
    </p>}
    {errors.map(e => <p role="alert" key={e} className="rc-small rc-bad-text">{e}</p>)}
    <h3>3. Make a take</h3>
    <Choices label="Mode" options={modes} value={mode} select={m => { if (m !== mode) setEditingLevel(false); setMode(m); }} disabled={dry ? "capture" : undefined} />
    {dry && <p className="rc-small rc-muted">Capture is unavailable in dry mode. Use a live local session for playback.</p>}
    {demo ? <p className="rc-small rc-muted">Synthetic recording. No sound plays.</p> : <>
      <div className="rc-row rc-wrap">
        <FileField label="Left calibration" file={left} set={setLeft} />
        <FileField label="Right calibration" file={right} set={setRight} />
      </div>
      <label className="rc-field"><span>Gain note</span>
        <input className="rc-input" value={gain} maxLength={256} placeholder="Amplifier and mic gain settings" onChange={e => setGain(e.target.value)} />
      </label>
      {mode === "import" && <FileField key={wav ? "loaded" : "empty"} label="48 kHz recording" file={wav} set={setWav} wav />}
      {live && <LiveSetup data={data} directional={directional} />}
    </>}
    {blockers.length > 0 && <ul className="rc-small rc-warn-text" role="status">
      {blockers.map(reason => <li key={reason}>{reason}</li>)}
    </ul>}
    <div className="rc-row rc-wrap">
      <LevelControl key={kind + mode} label={mode === "import" ? "Recorded stimulus" : "Sweep level"}
        min={-120} max={EAR_MAX_LEVEL} disabled={locked} value={live ? liveLevel : offlineLevel}
        onEditing={setEditingLevel} onCommit={live ? setLiveLevel : setOfflineLevel} />
      <button type="button" className="rc-btn rc-primary" disabled={!ready} onClick={take}>{actions[mode]}</button>
    </div>
  </fieldset>;
}

function LibrarySave({ data, locked, setBusy, item }: ActionProps & { item: EarTake | EarSession["exports"][number] }) {
  const { send } = useRC();
  const [saved, setSaved] = useState<Record<string, string>>({});
  const files = libraryFiles(data, item);
  async function save(file: string) {
    if (locked) return;
    setBusy(true);
    try {
      const result = await send<{ filename: string }>("/api/ears/export", {
        session: data.session, kind: "library", id: item.id, file,
      });
      if (result.ok) setSaved(current => ({ ...current, [file]: result.filename }));
    } finally {
      setBusy(false);
    }
  }
  return <>{files.map(file => saved[file]
    ? <p key={file} role="status" className="rc-small" style={{ overflowWrap: "anywhere" }}>Saved to DSP library · {saved[file]}</p>
    : <button key={file} type="button" className="rc-btn" disabled={locked} onClick={() => void save(file)}>
      Save to DSP library{files.length > 1 && ` · ${file}`}
    </button>)}</>;
}

function Downloads({ files }: { files: Files }) {
  const { transport } = useRC();
  return <div className="rc-row rc-wrap">
    {Object.entries(files).map(([name, path]) => <a key={name} className="rc-btn rc-small-btn" download={name} href={transport.fileUrl(path)}>
      <IDownload size={14} /><span className="rc-ellipsis">{name}</span>
    </a>)}
  </div>;
}

function title(t: EarTake) {
  return [t.mode === "process-recording" ? "Import" : modes[t.mode], EAR_KIND_LABEL[t.kind], EAR_PLACEMENT_LABEL[t.placement], t.setup_id, t.id.slice(-6)].join(" · ");
}

function positions(t: EarTake) {
  return t.positions.map(([az, el, m]) => `${az}° / ${el}° / ${m} m`).join("  ·  ");
}

function History({ selected, select, ...props }: ActionProps & { selected: string; select: (id: string) => void }) {
  const { takes } = props.data;
  const take = takes.find(t => t.id === selected) ?? takes[0];
  if (!take) return <p className="rc-muted">No takes yet. Start with a demo in New take.</p>;
  return <div className="rc-stack">
    <label className="rc-field"><span>Session takes ({takes.length})</span>
      <select className="rc-select" value={take.id} onChange={e => select(e.target.value)}>
        {takes.map(t => <option key={t.id} value={t.id}>{title(t)}</option>)}
      </select>
    </label>
    <div className="rc-row rc-wrap">
      {take.mode === "generate" ? <span className="rc-tag">Stimulus</span> :
        <span className={`rc-tag ${take.passed ? "rc-ok" : "rc-bad"}`}>{take.passed ? "QC passed" : "QC failed"}</span>}
      {typeof take.level_db === "number" && <span className="rc-small">{take.level_db} dBFS</span>}
      <span className="rc-small rc-muted">{positions(take)}</span>
    </div>
    {take.errors.map((e, i) => <p className="rc-bad-text" key={i}>{e}</p>)}
    {take.warnings.map((w, i) => <p className="rc-warn-text" key={i}>{w}</p>)}
    {take.curve && <ResponseChart data={{ f: take.curve.hz, curves: take.curve.db }} calibrated earPaths />}
    {Object.keys(take.paths).length > 0 && <table className="rc-small rc-num">
      <thead><tr><th>Path</th><th>Peak (ms)</th><th>SNR (dB)</th></tr></thead>
      <tbody>{Object.entries(take.paths).map(([path, p]) => <tr key={path}>
        <td>{path}</td><td>{Math.abs(p.peak_ms) < .005 ? "0.00" : p.peak_ms.toFixed(2)}</td><td>{p.snr_db > 120 ? ">120" : p.snr_db.toFixed(1)}</td>
      </tr>)}</tbody>
    </table>}
    <Downloads files={take.files} />
    <LibrarySave key={take.id} item={take} {...props} />
  </div>;
}

function Exports({ data, locked, setBusy, reload }: ActionProps & { reload: () => void }) {
  const { send } = useRC();
  const [kind, setKind] = useState<ExportKind>("transfer");
  const [selected, select] = useState<string[]>([]);
  const [free, setFree] = useState(false);
  const [sofa, setSofa] = useState(false);
  const [wav, setWav] = useState(false);
  const [pair, setPair] = useState<string[]>([]);
  const candidates = data.takes.filter(t => eligible(t, kind));
  const { ids, hint } = exportSelection(kind, candidates.filter(t => selected.includes(t.id)), pair);
  const directions = candidates.filter(t => t.kind === "direction" && selected.includes(t.id));
  const hrtf = kind === "hrtf";
  const stereo = hrtf && !!ids && ids.length >= 4;
  const assigned = pair.length === 2 && pair[0] === ids?.[0] && pair[1] === ids?.[2];
  const mapped = !stereo || !wav || assigned || stereoPositions(
    directions.find(d => d.id === ids[0])!, directions.find(d => d.id === ids[2])!);
  const ready = ids && (!hrtf || free) && mapped;
  async function create() {
    if (!ready || locked) return;
    setBusy(true);
    try {
      const result = await send("/api/ears/export", {
        session: data.session, kind, ids, free_field: hrtf && free, sofa: hrtf && data.sofa && sofa,
        wav: stereo && wav, ...(stereo && wav && assigned && { pair }), max_boost_db: 3,
      });
      if (result.ok) reload();
    } finally {
      setBusy(false);
    }
  }
  return <>
    <fieldset className="rc-stack" disabled={locked}>
      <Choices label="Export format" options={outputs} value={kind} select={k => { setKind(k); select([]); setPair([]); setFree(false); }} />
      {candidates.length > 0 && <div className="rc-ears-list">
        {candidates.map(t => <label key={t.id} className="rc-row">
          <input type="checkbox" checked={selected.includes(t.id)} onChange={e => {
            setFree(false);
            setPair([]);
            select(e.target.checked ? [...selected, t.id] : selected.filter(id => id !== t.id));
          }} />
          <span>{title(t)}<br /><span className="rc-small rc-muted">{positions(t)}</span></span>
        </label>)}
      </div>}
      {hint && <p role="status" className="rc-small rc-muted">{hint}</p>}
      {kind === "headphone" && <p className="rc-small">WAV correction · 3 dB maximum boost</p>}
      {hrtf && <>
        <label className="rc-row"><input type="checkbox" checked={free} onChange={e => setFree(e.target.checked)} />
          I confirmed free-field geometry and a gate ending before the first reflection.</label>
        <div className="rc-row rc-wrap">
          <label className="rc-row"><input type="checkbox" disabled={!data.sofa} checked={data.sofa && sofa} onChange={e => setSofa(e.target.checked)} />
            SOFA{!data.sofa && " unavailable"}</label>
          <label className="rc-row"><input type="checkbox" disabled={!stereo} checked={stereo && wav} onChange={e => setWav(e.target.checked)} />
            WAV (2+ directions)</label>
        </div>
        {wav && stereo && ids && <div className="rc-ears-grid">
          {["Left", "Right"].map((side, i) => <label key={side} className="rc-field"><span>{side} source</span>
            <select className="rc-select" value={ids[2 * i]} onChange={e => {
              const next = [ids[0], ids[2]];
              if (next[1 - i] === e.target.value) next[1 - i] = next[i];
              next[i] = e.target.value;
              setPair(next);
            }}>
              {directions.map(t => <option key={t.id} value={t.id}>{positions(t)}</option>)}
            </select>
          </label>)}
        </div>}
        {!mapped && ids && <button type="button" className="rc-btn"
          onClick={() => setPair([ids[0], ids[2]])}>Use these left and right assignments despite the azimuths</button>}
      </>}
      <button type="button" className="rc-btn rc-primary" disabled={!ready} onClick={create}>Create export</button>
    </fieldset>
    {data.exports.map(item => <div key={item.id} className="rc-stack">
      <h3>{outputs[item.kind]} · {item.id}</h3>
      <Downloads files={item.files} />
      <LibrarySave item={item} data={data} locked={locked} setBusy={setBusy} />
    </div>)}
  </>;
}
