// Ear measurements plan: validation and offline `roomcal ears` command
// building. Pure string logic only - no transport, no playback, no volume.
// Every user-typed value is either a validated number/enum or single-quoted
// for the shell, and values that could be read as CLI options (leading "-")
// or smuggle extra lines (control characters) are rejected outright.

export type EarMode = "demo" | "generate";
export type EarKind = "brir" | "headphone" | "direction" | "reference";
export type EarPlacement = "open_entrance" | "blocked_canal";

export interface EarPositionInput {
  az: string;
  el: string;
  metres: string;
}

export interface EarPosition {
  az: number;
  el: number;
  metres: number;
}

export interface EarPlanInput {
  mode: EarMode;
  kind: EarKind;
  placement: EarPlacement;
  outDir: string;
  setupId: string;
  positions: EarPositionInput[];
  calLeft: string;
  calRight: string;
  gainNote: string;
  gateStart: string;
  gateEnd: string;
}

export interface EarPlan {
  mode: EarMode;
  kind: EarKind;
  placement: EarPlacement;
  outDir: string;
  setupId: string;
  positions: EarPosition[];
  calLeft?: string;
  calRight?: string;
  gainNote?: string;
  gateMs?: [number, number];
}

export const EAR_KIND_LABEL: Record<EarKind, string> = {
  brir: "BRIR",
  headphone: "Headphone",
  direction: "HRTF direction",
  reference: "HRTF reference",
};

export const EAR_KIND_HELP: Record<EarKind, string> = {
  brir: "Binaural room impulse responses: one capture per loudspeaker position, left and right together.",
  headphone: "Headphone response at the ears: one capture for the headphone in place.",
  direction: "HRTF direction: the directional capture. Always paired with a reference capture using the same setup identifier, output folder and placement.",
  reference: "HRTF reference: the reference capture paired with a direction capture (same setup identifier, output folder and placement).",
};

export const EAR_PLACEMENT_LABEL: Record<EarPlacement, string> = {
  open_entrance: "Open entrance",
  blocked_canal: "Blocked canal",
};

const SETUP_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const CONTROL_RE = /[\u0000-\u001f\u007f]/;

/** POSIX single-quote quoting: safe for every string without newlines. */
export function shellQuote(value: string): string {
  if (/^[A-Za-z0-9_@%+=:,./-]+$/.test(value)) return value;
  return "'" + value.replace(/'/g, "'\\''") + "'";
}

function fmtNum(n: number): string {
  const r = Math.round(n * 1000) / 1000;
  return String(r === 0 ? 0 : r);
}

function unsafeText(label: string, v: string, errors: string[]) {
  if (CONTROL_RE.test(v)) errors.push(`${label} must not contain line breaks or control characters.`);
  else if (v.trimStart().startsWith("-")) errors.push(`${label} must not start with "-".`);
}

function parseNum(label: string, raw: string, errors: string[]): number | null {
  const t = raw.trim();
  const n = t === "" ? NaN : Number(t);
  if (!Number.isFinite(n)) {
    errors.push(`${label} needs a number.`);
    return null;
  }
  return n === 0 ? 0 : n;
}

/** Validate raw form text into a plan. Errors are plain sentences for the page. */
export function validateEarPlan(input: EarPlanInput): { plan: EarPlan | null; errors: string[] } {
  const errors: string[] = [];

  const outDir = input.outDir.trim();
  if (!outDir) errors.push("Output folder is required.");
  else unsafeText("Output folder", outDir, errors);

  const setupId = input.setupId.trim();
  if (!setupId) errors.push("Setup identifier is required, so captures can be matched up later.");
  else if (!SETUP_ID_RE.test(setupId)) errors.push("Setup identifier may use letters, digits, dot, underscore and hyphen (max 64 characters), starting with a letter or digit.");

  // Position count is part of the contract: a direction/reference pair is one
  // source each; BRIR/headphone takes exactly two sources.
  const pairedKind = input.kind === "direction" || input.kind === "reference";
  if (pairedKind && /\/(direction|reference)\/?$/.test(outDir)) {
    errors.push("For a direction/reference pair, give the parent output folder: the commands add /direction and /reference themselves, each a new folder.");
  }
  if (pairedKind && input.positions.length !== 1) {
    errors.push("Direction/reference takes exactly 1 source position (one per command of the pair).");
  } else if (!pairedKind && input.positions.length !== 2) {
    errors.push("BRIR/headphone takes exactly 2 source positions.");
  }
  const positions: EarPosition[] = [];
  const seen = new Set<string>();
  input.positions.forEach((p, i) => {
    const at = `Position ${i + 1}`;
    const az = parseNum(`${at} azimuth`, p.az, errors);
    const el = parseNum(`${at} elevation`, p.el, errors);
    const metres = parseNum(`${at} distance`, p.metres, errors);
    if (az !== null && (az < -180 || az > 180)) errors.push(`${at} azimuth must be between -180 and 180 degrees.`);
    if (el !== null && (el < -90 || el > 90)) errors.push(`${at} elevation must be between -90 and 90 degrees.`);
    if (metres !== null && !(metres > 0 && metres <= 20)) errors.push(`${at} distance must be over 0 and at most 20 metres.`);
    if (az !== null && el !== null && metres !== null) {
      const key = `${az}|${el}|${metres}`;
      if (seen.has(key)) errors.push(`${at} repeats an earlier position.`);
      seen.add(key);
      positions.push({ az, el, metres });
    }
  });

  const paired = input.kind === "direction" || input.kind === "reference";
  let gateMs: [number, number] | undefined;
  if (paired) {
    const start = parseNum("Gate start", input.gateStart, errors);
    const end = parseNum("Gate end", input.gateEnd, errors);
    if (start !== null && end !== null) {
      if (start < -30) errors.push("Gate start must be -30 ms or later.");
      else if (end - start < 1) errors.push("Gate must be at least 1 ms wide and cover both arrivals.");
      else if (end > 500) errors.push("Gate end must be at most 500 ms, covering both arrivals.");
      else if (end - start > 30) errors.push("HRTF export requires a gate no more than 30 ms wide.");
      else gateMs = [start, end];
    }
  }

  let calLeft: string | undefined;
  let calRight: string | undefined;
  let gainNote: string | undefined;
  if (input.mode === "generate") {
    calLeft = input.calLeft.trim();
    calRight = input.calRight.trim();
    gainNote = input.gainNote.trim();
    if (!calLeft) errors.push("Left calibration file is required to generate a stimulus.");
    else unsafeText("Left calibration file", calLeft, errors);
    if (!calRight) errors.push("Right calibration file is required to generate a stimulus.");
    else unsafeText("Right calibration file", calRight, errors);
    if (!gainNote) errors.push("Gain note is required to generate a stimulus.");
    else unsafeText("Gain note", gainNote, errors);
  }

  if (errors.length) return { plan: null, errors };
  return {
    plan: {
      mode: input.mode, kind: input.kind, placement: input.placement,
      outDir, setupId, positions,
      ...(calLeft !== undefined ? { calLeft, calRight, gainNote } : {}),
      ...(gateMs ? { gateMs } : {}),
    },
    errors,
  };
}

function earCommand(plan: EarPlan, kind: EarKind, outDir: string = plan.outDir): string {
  const parts = ["roomcal", "ears", plan.mode === "demo" ? "--demo" : "--generate"];
  parts.push("--out", shellQuote(outDir), "--kind", kind, "--placement", plan.placement);
  if (plan.mode === "generate") {
    parts.push("--cal-left", shellQuote(plan.calLeft ?? ""), "--cal-right", shellQuote(plan.calRight ?? ""), "--gain-note", shellQuote(plan.gainNote ?? ""));
  }
  if (plan.gateMs) parts.push("--gate-ms", fmtNum(plan.gateMs[0]), fmtNum(plan.gateMs[1]));
  parts.push("--setup-id", shellQuote(plan.setupId));
  for (const p of plan.positions) parts.push("--position", fmtNum(p.az), fmtNum(p.el), fmtNum(p.metres));
  return parts.join(" ");
}

/** Commands for a plan. Direction/reference are a pair: the companion command
 * (same setup and placement) follows, so nothing is half-specified. Each of
 * the pair writes to its own new folder, OUT/direction and OUT/reference, so
 * the two captures never land in one folder. The folder given is a parent for
 * a pair and must itself be new/unique per set. */
export function buildEarCommands(plan: EarPlan): { kind: EarKind; command: string }[] {
  if (plan.kind === "direction" || plan.kind === "reference") {
    const other: EarKind = plan.kind === "direction" ? "reference" : "direction";
    const base = plan.outDir.replace(/\/+$/, "");
    return [
      { kind: plan.kind, command: earCommand(plan, plan.kind, `${base}/${plan.kind}`) },
      { kind: other, command: earCommand(plan, other, `${base}/${other}`) },
    ];
  }
  return [{ kind: plan.kind, command: earCommand(plan, plan.kind) }];
}

/** A downloadable shell script wrapping the command(s), headed with what the
 * mode does and does not do. Comments only name the mode; commands stay exact. */
export function buildEarScript(plan: EarPlan): string {
  const lines = plan.mode === "demo"
    ? [
        "#!/bin/sh",
        "# Ear measurements - DEMO command generated by the Roomcal page.",
        "# Demo only: writes synthetic example files. This is not a measurement",
        "# of anyone and says nothing about any real ear, headphone or room.",
        "# --out must be a new folder (unique per set); a pair uses OUT/direction",
        "# and OUT/reference.",
        "set -eu",
      ]
    : [
        "#!/bin/sh",
        "# Ear measurements - REAL stimulus command generated by the Roomcal page.",
        "# This only generates the stimulus files. It does not play or record",
        "# anything; playback and recording stay your offline step, at the level",
        "# you set there. Nothing on this page plays sound or changes a volume.",
        "# --out must be a new folder (unique per set); a pair uses OUT/direction",
        "# and OUT/reference.",
        "set -eu",
      ];
  for (const { kind, command } of buildEarCommands(plan)) {
    lines.push(`# ${EAR_KIND_LABEL[kind]} (${plan.mode === "demo" ? "demo" : "stimulus generation"})`);
    lines.push(command);
  }
  return lines.join("\n") + "\n";
}

export function earScriptName(plan: EarPlan): string {
  return `roomcal-ears-${plan.mode}.sh`;
}

/* ---------- capture.json summary (local import, schema-tolerant) ---------- */

export interface CaptureFact {
  label: string;
  value: string;
}

export interface CaptureSummary {
  facts: CaptureFact[];
  positions: string[];
  warnings: string[];
  error?: string;
}

// Capture contract (roomcal/ears.py capture.json): kind, placement,
// setup_id, gain_note, level_db, positions (az/el/metres triples), mode
// ('demo'|'capture'|'process-recording'), fs, pre, passed, errors, channels,
// timing, det_ch, gate_ms ([] or [start,end]), calibration_id, drift_ppm,
// paths (per channel: peak_ms, snr_db, repeat_shift_samples), synthetic.
const FACT_KEYS: [string, string[]][] = [
  ["Kind", ["kind"]],
  ["Placement", ["placement"]],
  ["Setup identifier", ["setup_id"]],
  ["Mode", ["mode"]],
  ["Synthetic", ["synthetic"]],
  ["Passed", ["passed"]],
  ["Sample rate (Hz)", ["fs"]],
  ["Pre (samples)", ["pre"]],
  ["Level (dB)", ["level_db"]],
  ["Gain note", ["gain_note"]],
  ["Calibration identifier", ["calibration_id"]],
  ["Drift (ppm)", ["drift_ppm"]],
  ["Timing", ["timing"]],
  ["Detection channel", ["det_ch"]],
  ["Gate (ms)", ["gate_ms"]],
  ["Channels", ["channels"]],
];

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function lookup(rec: Record<string, unknown>, keys: string[]): unknown {
  for (const k of keys) if (Object.hasOwn(rec, k)) return rec[k];
  const lower = new Map(Object.keys(rec).map((k) => [k.toLowerCase(), k]));
  for (const k of keys) {
    const hit = lower.get(k.toLowerCase());
    if (hit !== undefined) return rec[hit];
  }
  return undefined;
}

function scalar(v: unknown): string | null {
  if (typeof v === "string") return v.trim() === "" ? null : v.trim();
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") return Number.isFinite(v) ? String(v) : null;
  return null;
}

function factValue(v: unknown): string | null {
  const s = scalar(v);
  if (s !== null) return s.length > 80 ? s.slice(0, 77) + "..." : s;
  if (Array.isArray(v)) {
    if (!v.length) return "none";
    if (v.every((x) => typeof x === "string" || typeof x === "number")) {
      const joined = v.map(String).join(", ");
      return joined.length > 80 ? joined.slice(0, 77) + "..." : joined;
    }
    return `${v.length} item${v.length === 1 ? "" : "s"}`;
  }
  return null;
}

function positionStrings(rec: Record<string, unknown>): string[] {
  const list = lookup(rec, ["positions"]);
  if (!Array.isArray(list)) return [];
  const out: string[] = [];
  for (const item of list) {
    // Contract shape: [azimuth deg, elevation deg, metres] triples.
    if (Array.isArray(item) && item.length >= 3 && item.every((x) => typeof x === "number")) {
      out.push(`${item[0]}° az, ${item[1]}° el, ${item[2]} m`);
      continue;
    }
    if (!isRecord(item)) continue;
    const az = scalar(lookup(item, ["az", "azimuth", "azimuth_deg"]));
    const el = scalar(lookup(item, ["el", "elevation", "elevation_deg"]));
    const m = scalar(lookup(item, ["metres", "distance_m"]));
    const bits = [
      az !== null ? `${az}° az` : null,
      el !== null ? `${el}° el` : null,
      m !== null ? `${m} m` : null,
    ].filter(Boolean);
    if (bits.length) out.push(bits.join(", "));
  }
  return out;
}

/** Per-channel path facts from capture.json `paths`: peak_ms, snr_db,
 * repeat_shift_samples keyed by channel name (LL/LR/RL/RR or L/R). */
function pathFacts(data: Record<string, unknown>): CaptureFact[] {
  const paths = lookup(data, ["paths"]);
  if (!isRecord(paths)) return [];
  const facts: CaptureFact[] = [];
  for (const [ch, v] of Object.entries(paths)) {
    if (!isRecord(v)) continue;
    const bits: string[] = [];
    const peak = scalar(v.peak_ms);
    if (peak !== null) bits.push(`peak ${peak} ms`);
    const snr = scalar(v.snr_db);
    if (snr !== null) bits.push(`SNR ${snr} dB`);
    if (typeof v.peak_to_tail_db === "number") bits.push(`peak to tail ${v.peak_to_tail_db.toFixed(1)} dB`);
    if (typeof v.gain_change_db === "number") bits.push(`gain change ${v.gain_change_db.toFixed(2)} dB`);
    const shift = scalar(v.repeat_shift_samples);
    if (shift !== null) bits.push(`repeat shift ${shift}`);
    if (bits.length) facts.push({ label: `Channel ${ch}`, value: bits.join(", ") });
  }
  return facts;
}

/** Summarize a capture.json locally. ears.py decides the exact fields; this
 * reads the known names when present and lists other scalar facts, so unknown
 * future fields still show instead of failing. */
export function summarizeCapture(text: string): CaptureSummary {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return { facts: [], positions: [], warnings: [], error: "That file is not valid JSON." };
  }
  if (Array.isArray(data)) {
    // A bare list of positions/captures: summarize the items we can read.
    const recs = data.filter(isRecord);
    const positions = recs.flatMap((r) => positionStrings(r));
    return {
      facts: [{ label: "Entries", value: String(data.length) }],
      positions,
      warnings: ["This file is a bare list, with no kind, placement or setup identifier recorded."],
    };
  }
  if (!isRecord(data)) return { facts: [], positions: [], warnings: [], error: "Expected a JSON object at the top level." };

  const facts: CaptureFact[] = [];
  const used = new Set<string>();
  for (const [label, keys] of FACT_KEYS) {
    const v = lookup(data, keys);
    if (v === undefined) continue;
    // Remember the matched key so the generic pass below does not repeat it.
    const lower = new Map(Object.keys(data).map((k) => [k.toLowerCase(), k]));
    for (const k of keys) { const hit = lower.get(k.toLowerCase()); if (hit) used.add(hit); }
    const s = factValue(v);
    if (s !== null) facts.push({ label, value: s });
  }
  // Generic scalar facts from the top level, then one level of nesting.
  // `paths` and `errors` are handled separately below, not flattened here.
  const generic = (rec: Record<string, unknown>, prefix: string) => {
    for (const [k, v] of Object.entries(rec)) {
      if (facts.length >= 20) return;
      if (!prefix && used.has(k)) continue;
      const lk = k.toLowerCase();
      if (["positions", "paths", "errors", "warnings"].includes(lk)) continue;
      const s = scalar(v);
      if (s !== null) facts.push({ label: prefix ? `${prefix} ${k}` : k, value: s.length > 80 ? s.slice(0, 77) + "..." : s });
      else if (!prefix && isRecord(v)) generic(v, k);
    }
  };
  generic(data, "");
  facts.push(...pathFacts(data));

  const positions = positionStrings(data);
  const warnings: string[] = [];
  // Demo vs real, from the contract fields: mode 'demo' or synthetic data.
  if (lookup(data, ["synthetic"]) === true || lookup(data, ["mode"]) === "demo") {
    warnings.push("Demo data generated from a simulation.");
  } else if (lookup(data, ["mode"]) === "capture") {
    warnings.push("Recorded capture. Check passed and errors below before trusting it.");
  }
  const advisory = lookup(data, ["warnings"]);
  if (Array.isArray(advisory)) {
    for (const message of advisory) if (typeof message === "string") warnings.push(message);
  }
  const errs = lookup(data, ["errors"]);
  if (Array.isArray(errs)) {
    for (const e of errs) {
      const s = scalar(e);
      if (s !== null) warnings.push(s);
    }
  }
  if (lookup(data, ["passed"]) === false && !Array.isArray(errs)) {
    warnings.push("Marked as not passed, with no errors listed.");
  }
  if (lookup(data, ["kind"]) === undefined) warnings.push("No kind (brir, headphone, direction or reference) recorded in this file.");
  if (lookup(data, ["placement"]) === undefined) warnings.push("No placement recorded in this file.");
  if (lookup(data, ["setup_id"]) === undefined) warnings.push("No setup identifier recorded in this file.");
  if (!positions.length && lookup(data, ["positions"]) !== undefined) warnings.push("Positions are recorded in a shape this page cannot list.");
  return { facts, positions, warnings };
}
