import { useEffect, useState, type ReactNode } from "react";
import type { BurstResult, Route, Setup, Snapshot } from "../contract";
import { useRC } from "../store/context";
import { db, hz, targetLabel } from "../lib/format";
import { noSignal, playbackIssue, suggestLevel, suggestMicChannel, targetsOf, withoutTarget } from "../lib/setup";
import { ICheck, ICircle, IRefresh, IUpload, IWarn, ISpeaker } from "./icons";
import { RoomEditor } from "./RoomEditor";
import { LevelMeter } from "./RemotePanel";
import { LevelControl } from "./LevelControl";
import { SineCheck } from "./SineCheck";
import { ROOM_LEVELS } from "../lib/safety";

type Part = "devices" | "mic" | "room" | "level";
type Mark = "done" | "warn" | "missing" | "optional";

const TITLES: Record<Part, string> = {
  devices: "Outputs",
  mic: "Mic",
  room: "Room",
  level: "Levels",
};

function marks(s: Snapshot): Record<Part, { mark: Mark; summary: string }> {
  const d = s.setup_done;
  const t = targetsOf(s.setup);
  const input = s.devices?.capture.find((c) => c.id === s.setup.capture.device);
  const levelRes = t.map((k) => s.checks.level[k]).filter(Boolean) as BurstResult[];
  return {
    devices: {
      mark: d.devices ? "done" : "missing",
      summary: playbackIssue(s) ?? (d.devices ? t.map(targetLabel).join(", ") + " on Audivane" : "Pick outputs for each speaker"),
    },
    mic: {
      mark: d.mic ? "done" : "missing",
      summary: d.mic
        ? `${input?.label ?? "Mono mic"}, channel ${s.setup.capture.mic_ch + 1}`
        : s.checks.mic && noSignal(s.checks.mic.peak_dbfs[s.setup.capture.mic_ch]) ? "No signal on the selected mic channel" : "Choose one input for a mono mic",
    },
    room: {
      mark: d.room ? "done" : "optional",
      summary: s.setup.room.assumed ? "Assumed: 200 cm equilateral triangle" : "Speaker positions entered",
    },
    level: {
      mark: levelRes.some((r) => r.advice !== "ok") ? "warn" : d.level ? "done" : "optional",
      summary: `Sweep ${db(s.setup.level_dbfs)} dBFS`,
    },
  };
}

export function SetupView() {
  const { state, send } = useRC();
  const snap = state.snap!;
  const m = marks(snap);
  const order: Part[] = ["devices", "mic", "room", "level"];
  const firstOpen = order.find((p) => m[p].mark === "missing") ?? null;
  const [open, setOpen] = useState<Part | null>(firstOpen);
  return (
    <section className="rc-pane rc-setup">
      <div className="rc-pane-head">
        <h2>Setup</h2>
        {open !== "level" && customLevels(snap.setup) && (
          <button type="button" className="rc-btn" disabled={!!snap.run} onClick={() => void send("/api/setup", ROOM_LEVELS)}>
            Reset levels to −12 dBFS
          </button>
        )}
      </div>
      {snap.burst_error && snap.burst_error.purpose !== open && (
        <Notice tone="bad" title={`${snap.burst_error.purpose === "heard" ? "Burst" : TITLES[snap.burst_error.purpose]} · ${targetLabel(snap.burst_error.target)}`}>
          {snap.burst_error.message}
        </Notice>
      )}
      {order.map((p) => (
        <SetupPart key={p} part={p} mark={m[p].mark} summary={m[p].summary} open={open === p} onToggle={() => setOpen(open === p ? null : p)}>
          {snap.burst_error?.purpose === p && (
            <Notice tone="bad" title={`${targetLabel(snap.burst_error.target)} check`}>{snap.burst_error.message}</Notice>
          )}
          {p === "devices" && <Devices />}
          {p === "mic" && <Mic />}
          {p === "room" && <RoomEditor />}
          {p === "level" && <Level key={snap.session?.name} />}
        </SetupPart>
      ))}
    </section>
  );
}

function SetupPart({ part, mark, summary, open, onToggle, children }: { part: Part; mark: Mark; summary: string; open: boolean; onToggle: () => void; children: ReactNode }) {
  return (
    <div className={`rc-card rc-part rc-part-${mark}`}>
      <button type="button" className="rc-part-head" aria-expanded={open} onClick={onToggle}>
        <span className={`rc-mark rc-${mark === "done" ? "ok" : mark === "warn" ? "warn" : "none"}`}>
          {mark === "done" ? <ICheck /> : mark === "warn" ? <IWarn /> : <ICircle />}
        </span>
        <span className="rc-part-text">
          <span className="rc-strong">{TITLES[part]}</span>
          {!open && <span className="rc-muted rc-small rc-ellipsis">{summary}</span>}
        </span>
        <span className="rc-part-chev" aria-hidden="true">{open ? "Hide" : "Edit"}</span>
      </button>
      {open && <div className="rc-part-body">{children}</div>}
    </div>
  );
}

/* ---------- Devices ---------- */

function Devices() {
  const { state, send } = useRC();
  const snap = state.snap!;
  const dev = snap.devices;
  const av = dev?.audivane ?? null;
  const setup = snap.setup;
  const busy = !!snap.run;
  const scanning = snap.jobs.some((j) => j.kind === "scan" && j.status === "running");
  const outputs = av?.outputs ?? [];
  // The server replaces the targets whole: a target without a route is left out
  // (an empty route list is refused).
  const setTarget = (k: string, routes: Route[]) => {
    const targets = withoutTarget(setup.playback.targets, k);
    if (routes.length) targets[k] = routes;
    void send("/api/setup", { playback: { backend: "audivane", device: null, channels: null, targets } });
  };
  const setSub = (sub: Setup["sub"]) => {
    const patch: Record<string, unknown> = { sub };
    if (sub !== "separate" && "S" in setup.playback.targets) patch.playback = { targets: withoutTarget(setup.playback.targets, "S") };
    if (sub === "none" && setup.f1_hz < 20) patch.f1_hz = 20;
    void send("/api/setup", patch);
  };
  const issue = playbackIssue(snap);
  return (
    <div className="rc-stack">
      {issue ? (
        <Notice tone="warn" title="Playback unavailable">{issue}</Notice>
      ) : (
        <p className="rc-muted rc-small">
          Audivane DSP{av?.volume_db != null && <> · <span className="rc-num">{db(av.volume_db)}</span> dB</>}.
        </p>
      )}
      <div className="rc-row">
        <button type="button" className="rc-btn" disabled={scanning || busy} onClick={() => void send("/api/devices/scan", {})}>
          <IRefresh /> {scanning ? "Scanning" : "Rescan"}
        </button>
      </div>

      <div className="rc-field">
        <span>Subwoofer</span>
        <div className="rc-seg" role="group" aria-label="Subwoofer">
          {([["none", "None"], ["in_path", "In the mains' path"], ["separate", "Own output"]] as [Setup["sub"], string][]).map(([v, l]) => (
            <button key={v} type="button" aria-pressed={setup.sub === v} disabled={busy} onClick={() => setup.sub !== v && setSub(v)}>{l}</button>
          ))}
        </div>
      </div>

      <div className="rc-targets">
        {(["L", "R", ...(setup.sub === "separate" ? ["S"] : [])] as string[]).map((k) => (
          <TargetRow key={k} target={k} routes={setup.playback.targets[k] ?? []} outputs={outputs} disabled={busy || !av?.running} onChange={(r) => setTarget(k, r)} />
        ))}
      </div>

    </div>
  );
}

function TargetRow({ target, routes, outputs, disabled, onChange }: {
  target: string; routes: Route[]; disabled: boolean;
  outputs: NonNullable<NonNullable<Snapshot["devices"]>["audivane"]>["outputs"];
  onChange: (routes: Route[]) => void;
}) {
  const optional = target === "S";
  const route = routes[0];
  const device = route?.device ?? "";
  const canUseBoth = optional && outputs.some((o) => o.device === device && o.role === "follower");
  return (
    <div className="rc-target">
      <span className="rc-target-name"><ISpeaker /> {targetLabel(target)}</span>
      <select className="rc-select" aria-label={`${targetLabel(target)} output`} value={device} disabled={disabled}
        onChange={(e) => {
          const next = e.target.value;
          const channels = routes.length === 2 && outputs.some((o) => o.device === next && o.role === "follower")
            ? [0, 1] : [route?.channel ?? (target === "R" ? 1 : 0)];
          onChange(next ? channels.map((channel) => ({ device: next, channel })) : []);
        }}>
        {(optional || !device) && <option value="">{optional ? "Not used" : "Pick an output"}</option>}
        {outputs.map((o) => <option key={o.device} value={o.device}>{o.label}{o.role === "follower" ? " (follower)" : ""}</option>)}
      </select>
      <select className="rc-select rc-num" aria-label={`${targetLabel(target)} channel`} value={routes.length === 2 ? "both" : route?.channel ?? 0} disabled={disabled || !route}
        onChange={(e) => {
          const channels = e.target.value === "both" ? [0, 1] : [Number(e.target.value)];
          onChange(channels.map((channel) => ({ device, channel })));
        }}>
        {Array.from({ length: 2 }, (_, i) => <option key={i} value={i}>ch {i + 1}</option>)}
        {canUseBoth && <option value="both">Both channels</option>}
      </select>
    </div>
  );
}

/* ---------- Mic ---------- */

function Mic() {
  const { state, send, toast } = useRC();
  const snap = state.snap!;
  const setup = snap.setup;
  const caps = snap.devices?.capture ?? [];
  const cur = caps.find((c) => c.id === setup.capture.device);
  const busy = !!snap.run;
  const mic = snap.checks.mic;
  const suggestion = mic?.snr_db ? suggestMicChannel(mic) : null;
  const pickDevice = (id: string) => {
    const c = caps.find((x) => x.id === id);
    if (!c) return;
    void send("/api/setup", { capture: { backend: c.backend, device: c.id, mic_ch: 0,
      ...(c.backend === "pw" ? { channels: c.channels ?? 2 } : {}) } });
  };
  const upload = async (f: File | undefined) => {
    if (!f) return;
    if (f.size > 1_000_000) {
      toast("Calibration file is over 1 MB");
      return;
    }
    const text = await f.text();
    const r = await send("/api/mic-cal", undefined, { text, query: { name: f.name } });
    if (r.ok) toast("Calibration loaded", "ok");
  };
  return (
    <div className="rc-stack">
      <label className="rc-field">
        <span>Capture device</span>
        <select className="rc-select" value={setup.capture.device} disabled={busy} onChange={(e) => pickDevice(e.target.value)}>
          {!cur && <option value={setup.capture.device}>{setup.capture.device ? "Selected device unavailable" : "Pick a device"}</option>}
          {caps.map((c) => <option key={c.backend + c.id} value={c.id}>{c.label} ({c.backend === "pw" ? "PipeWire" : "ALSA"})</option>)}
        </select>
        {cur?.rate_ok === false && <span className="rc-small rc-bad-text">This device does not open at 48 kHz, which designs need.</span>}
      </label>

      {cur?.channel_counts && cur.channel_counts.length > 1 && (
        <label className="rc-field">
          <span>Device channel count</span>
          <select className="rc-select" value={setup.capture.channels} disabled={busy} onChange={(e) => {
            const channels = Number(e.target.value);
            void send("/api/setup", { capture: { channels, mic_ch: Math.min(setup.capture.mic_ch, channels - 1) } });
          }}>
            {cur.channel_counts.map((count) => <option key={count} value={count}>{count}</option>)}
          </select>
        </label>
      )}

      <div className="rc-field">
        <span>Mic channel</span>
        <div className="rc-row rc-wrap">
          <div className="rc-seg" role="group" aria-label="Mic channel">
            {Array.from({ length: Math.max(1, setup.capture.channels) }, (_, i) => (
              <button key={i} type="button" className="rc-num" aria-pressed={setup.capture.mic_ch === i} disabled={busy} onClick={() => void send("/api/setup", { capture: { mic_ch: i } })}>{i + 1}</button>
            ))}
          </div>
          <button type="button" className="rc-btn" disabled={busy || !snap.setup_done.devices || !snap.setup_done.mic} onClick={() => void send("/api/check/burst", { target: "L", purpose: "mic" })}>
            Test mic
          </button>
        </div>
        <span className="rc-small rc-muted">
          {snap.setup_done.mic && `Left burst · ${db(setup.burst_dbfs)} dBFS`}
        </span>
      </div>
      {mic && (
        <div className="rc-burst">
          <ChannelBars r={mic} mic={setup.capture.mic_ch} />
          <InputAdvice r={mic} mic={setup.capture.mic_ch} />
          {!Number.isFinite(mic.snr_db?.[setup.capture.mic_ch]) && (
            <span className="rc-small rc-warn-text">No test data for this input.</span>
          )}
          {suggestion !== null && suggestion !== setup.capture.mic_ch && (
            <div className="rc-row rc-wrap">
              <span className="rc-warn-text">Channel {suggestion + 1} rose most.</span>
              <button type="button" className="rc-btn rc-small-btn" disabled={busy} onClick={() => void send("/api/setup", { capture: { mic_ch: suggestion } })}>Use channel {suggestion + 1}</button>
            </div>
          )}
        </div>
      )}

      <div className="rc-field">
        <span>Calibration file</span>
        {setup.mic_cal ? (
          <div className="rc-row rc-wrap">
            <span className="rc-mono rc-ellipsis">{setup.mic_cal.name}</span>
            <span className="rc-muted rc-small rc-num">{setup.mic_cal.points} points, {hz(setup.mic_cal.lo_hz)} to {hz(setup.mic_cal.hi_hz)} Hz</span>
            <button type="button" className="rc-btn rc-small-btn" disabled={busy} onClick={() => void send("/api/mic-cal", undefined, { method: "DELETE" })}>Remove</button>
          </div>
        ) : (
          <span className="rc-small rc-warn-text">No calibration file: responses above about 8 kHz are uncalibrated.</span>
        )}
        <label className="rc-btn rc-file">
          <IUpload /> {setup.mic_cal ? "Replace file" : "Upload file"}
          <input type="file" accept=".txt,.cal,.frd,.csv,text/plain" onChange={(e) => { void upload(e.target.files?.[0]); e.target.value = ""; }} />
        </label>
        <span className="rc-small rc-muted">Text file with frequency and dB per line.</span>
      </div>
    </div>
  );
}

function InputAdvice({ r, mic }: { r: BurstResult; mic: number }) {
  if (noSignal(r.peak_dbfs[mic])) {
    const other = suggestMicChannel(r);
    return (
      <Notice tone="warn" title={r.peak_dbfs.every(noSignal) ? "No signal on any input" : `No signal on channel ${mic + 1}`}>
        Keep the volume unchanged. {other !== null ? `Try mic channel ${other + 1}. ` : ""}
        Check the mic connection, input mute and source in sound settings. Try the PipeWire input for this mic.
      </Notice>
    );
  }
  if ((r.snr_db?.[mic] ?? r.mic_snr_db) < 10) {
    return <Notice tone="warn" title="The input did not pick up a clear burst">Check the output and mic channel.</Notice>;
  }
  return null;
}

function ChannelBars({ r, mic }: { r: BurstResult; mic: number }) {
  const pct = (v: number) => `${Math.max(0, Math.min(100, ((v + 90) / 90) * 100))}%`;
  return (
    <div className="rc-chbars" role="table" aria-label="Burst level per channel">
      <span className="rc-small rc-muted">Input peaks in dBFS</span>
      {r.peak_dbfs.map((p, i) => (
        <div key={i} className={i === mic ? "rc-chbar rc-on" : "rc-chbar"} role="row">
          <span className="rc-num" role="cell">{i + 1}</span>
          <div className="rc-chbar-track" role="cell">
            <span className="rc-chbar-noise" style={{ width: pct(r.noise_dbfs[i] ?? -90) }} />
            <span className="rc-chbar-peak" style={{ width: pct(p) }} />
          </div>
          <span className="rc-num rc-small" role="cell">{db(p, 1)}</span>
        </div>
      ))}
    </div>
  );
}

/* ---------- Level ---------- */

const ADVICE: Record<BurstResult["advice"], string> = {
  louder: "Quiet at the mic. Verify the mic position and channel before repeating.",
  ok: "Good level.",
  quieter: "Loud at the mic. Turn the amplifier down and play again.",
  check_wiring: "The mic barely hears it (SNR under 10 dB). Check the routes and the mic channel.",
};

function customLevels(setup: Setup) {
  return Object.entries(ROOM_LEVELS).some(([k, v]) => setup[k as keyof typeof ROOM_LEVELS] !== v);
}

function useRoomLevels() {
  const { state, send } = useRC();
  const { setup, safety, run } = state.snap!;
  type Levels = Partial<Pick<Setup, keyof typeof ROOM_LEVELS>>;
  const [pending, setPending] = useState<Levels | null>(null);
  const [editingBurst, setEditingBurst] = useState(false);
  const [editingSweep, setEditingSweep] = useState(false);
  // A successful POST can precede its state event. Don't enable playback
  // until the displayed values and the server agree.
  useEffect(() => {
    if (pending && Object.entries(pending).every(([k, v]) => setup[k as keyof Levels] === v)) {
      setPending(null);
    }
  }, [pending, setup]);
  const disabled = !!run || !!pending;
  const save = async (patch: Levels) => {
    if (disabled) return;
    setPending(patch);
    const reply = await send("/api/setup", patch);
    if (!reply.ok) setPending(null);
  };
  const control = { min: safety.min_dbfs, max: safety.max_dbfs, disabled };
  const busy = disabled || editingBurst || editingSweep;
  const burst = <LevelControl {...control} onEditing={setEditingBurst} label="Burst ceiling" value={setup.burst_dbfs}
    onCommit={(burst_dbfs) => void save({ burst_dbfs })} />;
  const sweep = (v: number) => void save({ level_dbfs: v, verify_level_dbfs: v });
  const options = customLevels(setup) && <div className="rc-row rc-wrap">
    <button type="button" className="rc-btn" disabled={busy} onClick={() => void save(ROOM_LEVELS)}>
      Reset levels to −12 dBFS
    </button>
  </div>;
  return { busy, burst, options, sweep, sweepControl: { ...control, onEditing: setEditingSweep } };
}

function Level() {
  const { state, send, shell } = useRC();
  const snap = state.snap!;
  const setup = snap.setup;
  const { busy, burst, options, sweep, sweepControl } = useRoomLevels();
  const targets = targetsOf(setup);
  const withMic = snap.setup_done.mic;
  const suggest = withMic ? suggestLevel(snap) : null;
  return (
    <div className="rc-stack">
      {burst}
      <LevelControl {...sweepControl} label="Sweep level" value={setup.level_dbfs} onCommit={sweep} />
      {options}
      {withMic ? <LevelMeter /> : <span className="rc-small rc-muted">Output only</span>}
      <div className="rc-bursts">
        {targets.map((k) => {
          const r = withMic ? snap.checks.level[k] : null;
          return (
            <div key={k} className="rc-burst-row">
              <span className="rc-target-name"><ISpeaker /> {targetLabel(k)}</span>
              <button type="button" className="rc-btn" disabled={busy || !snap.setup_done.devices} onClick={() => void send("/api/check/burst", { target: k, purpose: withMic ? "level" : "heard" })}>
                {snap.run?.target === k && snap.run.kind === "burst" ? "Playing" : r ? "Play again" : "Play burst"}
              </button>
              {r && (
                <div className="rc-burst-res">
                  <ChannelBars r={r} mic={setup.capture.mic_ch} />
                  <InputAdvice r={r} mic={setup.capture.mic_ch} />
                  {!noSignal(r.peak_dbfs[setup.capture.mic_ch]) && r.mic_snr_db >= 10 && (
                    <span className={`rc-small ${r.advice === "ok" ? "rc-ok-text" : "rc-warn-text"}`}>
                      SNR {r.mic_snr_db.toFixed(0)} dB{r.clip ? ", clipped" : ""}. {ADVICE[r.advice]}
                    </span>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
      {shell.localOutput && <SineCheck disabled={busy} />}
      {suggest !== null && Math.abs(suggest - setup.level_dbfs) >= 1 && (
        <div className="rc-row rc-wrap">
          <span className="rc-small">Suggested from the bursts: <span className="rc-num">{db(suggest, 0)}</span> dBFS (mic peak near {db(-18, 0)} dBFS).</span>
          <button type="button" className="rc-btn rc-small-btn" disabled={busy} onClick={() => sweep(suggest)}>Use it</button>
        </div>
      )}
      <details className="rc-details">
        <summary>Sweep timing</summary>
        <div className="rc-stack rc-pad">
          <Choice label="Sweep length" value={setup.sweep_s} options={[3, 6, 10]} unit="s" onPick={(v) => void send("/api/setup", { sweep_s: v })} disabled={busy} />
          <Choice label="Auto-next delay" value={setup.countdown_s} options={[3, 6, 10, 15]} unit="s" onPick={(v) => void send("/api/setup", { countdown_s: v })} disabled={busy} />
          <Choice label="Lowest frequency" value={setup.f1_hz} options={setup.sub !== "none" ? [10, 20] : [20]} unit="Hz" onPick={(v) => void send("/api/setup", { f1_hz: v })} disabled={busy} />
        </div>
      </details>
    </div>
  );
}

function Choice({ label, value, options, unit, onPick, disabled }: { label: string; value: number; options: number[]; unit: string; onPick: (v: number) => void; disabled: boolean }) {
  return (
    <div className="rc-row rc-wrap">
      <span className="rc-choice-label rc-muted rc-small">{label}</span>
      <div className="rc-seg" role="group" aria-label={label}>
        {options.map((o) => (
          <button key={o} type="button" className="rc-num" aria-pressed={value === o} disabled={disabled} onClick={() => value !== o && onPick(o)}>{o} {unit}</button>
        ))}
      </div>
    </div>
  );
}

function Notice({ tone, title, children }: { tone: "bad" | "warn"; title: string; children: ReactNode }) {
  return (
    <div className={`rc-notice rc-notice-${tone}`} role="status">
      <IWarn />
      <div>
        <p className="rc-strong">{title}</p>
        <p className="rc-small">{children}</p>
      </div>
    </div>
  );
}
