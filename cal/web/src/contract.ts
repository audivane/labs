// Contract types, copied from docs/measui-v2-design.md "Contract (server and
// page)". The note is the source; change both together.

export type Step = "setup" | "phase" | "seat" | "spread" | "design" | "load" | "verify";
export type Role = "seat" | "spread" | "phase" | "verify";
export type RunStatus = "running" | "good" | "bad" | "cancelled";
export type Source = "lr_timing" | "planned" | "assumed" | "tof" | "reflection";
export interface XYZ { x: number; y: number; z: number }
export interface Axis { value: number | null; sd: number | null; source: Source }
export interface Pos { x: Axis; y: Axis; z: Axis }
export interface Route { device: string; channel: number }   // Audivane: "master" or a follower device

export interface Setup {
  playback: { backend: "audivane" | "pw" | "alsa" | "dry"; device: string | null;
    channels: number | null; targets: Record<string, Route[]> };  // pw/alsa: every route on `device`
  capture: { backend: "alsa" | "pw" | "dry"; device: string; channels: number; mic_ch: number };
  mic_cal: { name: string; points: number; lo_hz: number; hi_hz: number } | null;
  sub: "separate" | "in_path" | "none";
  room: { L: XYZ | null; R: XYZ | null; S: XYZ | null; assumed: boolean };  // re the seat
  level_dbfs: number; verify_level_dbfs: number; burst_dbfs: number; f1_hz: number;
  sweep_s: number; gap_s: number; preroll_s: number; countdown_s: number; auto_next: boolean;
  sub_phase: string | null; phase_settings: string[];
  pattern: "ring" | "line" | "free"; reach_cm: number; step_cm: number;
}
export interface Devices {
  scanned_at: number;
  tools: Record<"arecord" | "pw_record" | "pw_dump", boolean> & { avdsp: string | null };
  audivane: null | { running: boolean; error: string | null; volume_db: number | null;
    muted?: boolean; hardware_muted?: boolean; dsp_enabled?: boolean;
    measure_run: boolean;   // scoped measurement runs: required for playback
    outputs: { device: string; label: string; role: "master" | "follower"; state: string;
      resolved: string | null; output_channels?: [number, number] | null; trim_ms?: number }[] };   // the device it plays on now ("master": the main device's name); trim_ms: a follower's trim, when the server reports it
  playback: { backend: "pw" | "alsa"; id: string; label: string; channels: number | null }[];
  capture: { backend: "pw" | "alsa"; id: string; label: string; channels: number | null; rate_ok: boolean | null; channel_counts?: number[] | null }[];
}
export interface BurstResult { at: number; target: string; level_dbfs: number;
  peak_dbfs: number[]; noise_dbfs: number[];             // per capture channel
  snr_db?: number[]; mic_snr_db: number; clip: boolean; advice: "louder" | "ok" | "quieter" | "check_wiring" }
export interface Measurement {
  id: string; file: string; role: Role; include: boolean; stale: boolean;
  status: RunStatus; problems: string[]; warnings: string[];
  started: number | null; took_s: number | null;
  planned: XYZ | null; pos: Pos | null; arrivals_ms: Record<string, number>;
  mic_peak_dbfs: number | null; repeats_db: Record<string, Record<string, number>>;
  repeat_timing?: { lr_shift_samples: number; common_shift_samples: number };
  setting: string | null;
  phase_score: { score_db: number; stats: Record<string, { level_db: number; ripple_db: number }>; note: string } | null;
  verify: { design: string; variant: string; of: string } | null;
  conditions: { sub_phase: string | null; active: boolean; bundle: string | null; volume_db: number | null };
  note: string;
  output_peak_dbfs: number | null;      // Audivane's measured digital peak (largest over the run's devices)
  // Audivane ended the last run or retry at this spot at its ceiling: lower_db, the stimulus
  // lowering for a retry (/api/measure {redo, lower_db}); calibration_revision, the load a
  // Verify run ran under (null for other runs)
  over_ceiling: null | { device: string; ceiling_dbfs: number; pre_cap_peak_dbfs: number; at_s: number;
    by_db: number; lower_db: number; calibration_revision: string | null };
  // the lowering that offer holds now (Measure on the spot takes it), else null: a Verify
  // run's offer holds only under the load it was made under
  retry_lower_db: number | null;
}
/** POST /api/target-capture sends an ArrayBuffer and these query fields.
 * POST /api/target-csv sends the same fields plus text as JSON. */
export type TargetUpload = { session: string; name: string };
export interface TargetCsv { id: string; name: string; points: number; lo_hz: number; hi_hz: number }
export interface Design { target_csv?: TargetCsv; id: string; created: number; args: string[]; positions: string[]; centre: string;
  status: "running" | "done" | "failed"; dir: string; pngs: string[]; variants: string[]; warnings: string[];
  position_guidance?: Record<string, { role: "seat" | "spread"; xyz: XYZ | null }> }
export interface Job { id: string; kind: "design" | "load" | "verify" | "scan";
  status: "running" | "done" | "failed"; started: number; error: string | null }

export type ConfirmRoutes = Record<string, [device: string, engineChannel: number, physicalChannel: number][]>;

export interface Snapshot {
  rev: number; server_time: number;
  server: { version: string; urls: { local: string; lan: string[] }; secure: boolean; dry: boolean; dir: string };
  session: { name: string; migrated_from: string | null } | null;  // null: none open
  sessions: { name: string; modified: number; runs: number; draft?: string }[];
  step: Step; setup: Setup; devices: Devices | null;
  checks: { mic: BurstResult | null; level: Record<string, BurstResult>;
    heard: Record<string, { user: boolean | null }> };
  burst_error?: { purpose: "heard" | "mic" | "level"; target: string; message: string } | null;
  setup_done: { devices: boolean; mic: boolean; room: boolean; level: boolean; heard: boolean; safety: boolean };
  safety: { min_dbfs: number; max_dbfs: number; confirmed: null | { level_dbfs: number; targets: string[]; at: number };
    needs_confirm: boolean; reason: string | null;
    level_dbfs: number;                                   // this step's sweep level
    routes: ConfirmRoutes | null; keepalive_routes?: ConfirmRoutes };
  // stopping: the run is over but Audivane DSP may still play its sound; roomcal keeps asking it to
  // stop and starts nothing else. stop_status: "playing" (it still plays) or "unknown" (no reply,
  // or it could not confirm the output stopped).
  run: null | { id: string; token: string; kind: "measure" | "burst" | "ears"; stop_status: null | "playing" | "unknown";
    phase: "countdown" | "running" | "analysing" | "stopping";
    starts_at: number; cue_until: number; started_at: number | null; expected_s: number;
    target: string | null; purpose: "mic" | "level" | "heard" | null };  // burst only, else null
  next: null | { role: Role; planned: XYZ | null; text: string; move: string | null;
    setting: string | null; verify_of: string | null };
  recentre_cm: number | null;
  measurements: Measurement[];
  phase_rank: null | { best: string | null; verdicts: Record<string, string>; how: string };
  designs: Design[];
  loaded: null | { design: string; variant: string; at: number;
    boost_db: number;                       // the bundle's largest filter gain (an estimate; cuts only: <= 0)
    calibration_revision: string;           // Audivane's revision at load: a Verify run expects it
    pair_warning?: string | null;
    verify_note?: string | null;
    verify_atten_db: number };              // how far under the level a Verify sweep file starts: max(0, boost_db)
                                            // plus what an earlier spot of this load needed (a good retry's lowering)
  verify: null | { design: string; variant: string; plan: string[]; png: string | null; json: string | null; blocked?: string[] };
  jobs: Job[];
  log: { t: number; text: string }[];     // newest 40
  // Undo of the last verified load, or null when there is nothing to restore (absent from
  // older servers). label: the destination ("No calibration" when the undo unloads);
  // revision: the calibration revision Audivane must still have now (POST /api/restore
  // sends it back); reason: why it is unavailable.
  restore?: RestoreOffer | null;
}

export interface RestoreOffer { available: boolean; label: string; reason?: string | null; revision: string }

/** GET /api/compare?designs=d01,d02: finished designs side by side (read only). */
export interface CompareReply { warnings: string[]; designs: CompareDesign[] }
export interface CompareDesign { target_csv?: TargetCsv; id: string; centre: string; positions: string[]; warnings: string[]; variants: CompareVariant[] }
/** One variant of a design, or its uncorrected baseline (variant "no calibration").
 * Band metrics in dB (null: no data for that band). f in Hz; every curve, like f, has one
 * value per frequency, in dB. verify: the measured response of a Verify of this variant. */
export interface CompareVariant {
  variant: string;
  bands: { label: string; centre_db: number | null; average_db: number | null; worst_db: number | null }[];
  f: number[];
  curves: Record<string, number[]>;
  verify?: { f: number[]; curves: Record<string, number[]>; note?: string } | null;
}
export const NO_CALIBRATION = "no calibration";

/** SSE `level` event, 5 Hz while idle and some client asked with level=1. */
export interface LevelEvent { t: number; peak_dbfs: number; rms_dbfs: number; clip: boolean }
/** SSE `job` event, one per output line of a job. */
export interface JobLine { id: string; line: string }
/** GET /api/measurements/<id>/response: 1/6-octave dB, mic calibration applied. */
export interface Response { f: number[]; curves: Record<string, number[]> }
export type Reply<T = Record<string, unknown>> =
  | ({ ok: true } & T)
  | { ok: false; error: string; detail?: string };
