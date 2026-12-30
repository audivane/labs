// Runtime check of a snapshot against the contract types (contract.ts).
// Vitest runs it on the fixtures, so contract drift fails a test. Objects are
// strict: an unknown key is drift too.

type Shape =
  | "string" | "number" | "boolean" | "null" | "any"
  | { enum: readonly string[] }
  | { obj: Record<string, Shape> }
  | { arr: Shape }
  | { rec: Shape }
  | { or: Shape[] }
  | { tuple: Shape[] }
  | { optional: Shape };

const nul = (s: Shape): Shape => ({ or: [s, "null"] });
const xyz: Shape = { obj: { x: "number", y: "number", z: "number" } };
const source: Shape = { enum: ["lr_timing", "planned", "assumed", "tof", "reflection"] };
const axis: Shape = { obj: { value: nul("number"), sd: nul("number"), source } };
const role: Shape = { enum: ["seat", "spread", "phase", "verify"] };
const step: Shape = { enum: ["setup", "phase", "seat", "spread", "design", "load", "verify"] };
const route: Shape = { obj: { device: "string", channel: "number" } };
const burst: Shape = {
  obj: {
    at: "number", target: "string", level_dbfs: "number", peak_dbfs: { arr: "number" }, noise_dbfs: { arr: "number" },
    snr_db: { optional: { arr: "number" } }, mic_snr_db: "number", clip: "boolean", advice: { enum: ["louder", "ok", "quieter", "check_wiring"] },
  },
};
const targetCsv: Shape = { optional: { obj: { id: "string", name: "string", points: "number", lo_hz: "number", hi_hz: "number" } } };
const status3: Shape = { enum: ["running", "done", "failed"] };

const setup: Shape = {
  obj: {
    playback: { obj: { backend: { enum: ["audivane", "pw", "alsa", "dry"] }, device: nul("string"), channels: nul("number"), targets: { rec: { arr: route } } } },
    capture: { obj: { backend: { enum: ["alsa", "pw", "dry"] }, device: "string", channels: "number", mic_ch: "number" } },
    mic_cal: nul({ obj: { name: "string", points: "number", lo_hz: "number", hi_hz: "number" } }),
    sub: { enum: ["separate", "in_path", "none"] },
    room: { obj: { L: nul(xyz), R: nul(xyz), S: nul(xyz), assumed: "boolean" } },
    level_dbfs: "number", verify_level_dbfs: "number", burst_dbfs: "number", f1_hz: "number",
    sweep_s: "number", gap_s: "number", preroll_s: "number", countdown_s: "number", auto_next: "boolean",
    sub_phase: nul("string"), phase_settings: { arr: "string" },
    pattern: { enum: ["ring", "line", "free"] }, reach_cm: "number", step_cm: "number",
  },
};

const measurement: Shape = {
  obj: {
    id: "string", file: "string", role, include: "boolean", stale: "boolean",
    status: { enum: ["running", "good", "bad", "cancelled"] }, problems: { arr: "string" }, warnings: { arr: "string" },
    started: nul("number"), took_s: nul("number"), planned: nul(xyz), pos: nul({ obj: { x: axis, y: axis, z: axis } }),
    arrivals_ms: { rec: "number" }, mic_peak_dbfs: nul("number"), repeats_db: { rec: { rec: "number" } },
    repeat_timing: { optional: { obj: { lr_shift_samples: "number", common_shift_samples: "number" } } },
    setting: nul("string"),
    phase_score: nul({ obj: { score_db: "number", stats: { rec: { obj: { level_db: "number", ripple_db: "number" } } }, note: "string" } }),
    verify: nul({ obj: { design: "string", variant: "string", of: "string" } }),
    conditions: { obj: { sub_phase: nul("string"), active: "boolean", bundle: nul("string"), volume_db: nul("number") } },
    note: "string", output_peak_dbfs: nul("number"),
    over_ceiling: nul({ obj: { device: "string", ceiling_dbfs: "number", pre_cap_peak_dbfs: "number", at_s: "number", by_db: "number", lower_db: "number", calibration_revision: nul("string") } }),
    retry_lower_db: nul("number"),
  },
};

export const SNAPSHOT: Shape = {
  obj: {
    rev: "number", server_time: "number",
    server: { obj: { version: "string", urls: { obj: { local: "string", lan: { arr: "string" } } }, secure: "boolean", dry: "boolean", dir: "string" } },
    session: nul({ obj: { name: "string", migrated_from: nul("string") } }),
    sessions: { arr: { obj: { name: "string", modified: "number", runs: "number", draft: { optional: "string" } } } },
    step, setup,
    devices: nul({
      obj: {
        scanned_at: "number",
        tools: { obj: { arecord: "boolean", pw_record: "boolean", pw_dump: "boolean", avdsp: nul("string") } },
        audivane: nul({
          obj: {
            running: "boolean", error: nul("string"), volume_db: nul("number"), measure_run: "boolean",
            muted: { optional: "boolean" }, hardware_muted: { optional: "boolean" }, dsp_enabled: { optional: "boolean" },
            outputs: { arr: { obj: { device: "string", label: "string", role: { enum: ["master", "follower"] }, state: "string", resolved: nul("string"), output_channels: { optional: nul({ tuple: ["number", "number"] }) }, trim_ms: { optional: "number" } } } },
          },
        }),
        playback: { arr: { obj: { backend: { enum: ["pw", "alsa"] }, id: "string", label: "string", channels: nul("number") } } },
        capture: { arr: { obj: { backend: { enum: ["pw", "alsa"] }, id: "string", label: "string", channels: nul("number"), rate_ok: nul("boolean"), channel_counts: { optional: nul({ arr: "number" }) } } } },
      },
    }),
    checks: { obj: { mic: nul(burst), level: { rec: burst }, heard: { rec: { obj: { user: nul("boolean") } } } } },
    burst_error: { optional: nul({ obj: { purpose: { enum: ["mic", "level", "heard"] }, target: "string", message: "string" } }) },
    setup_done: { obj: { devices: "boolean", mic: "boolean", room: "boolean", level: "boolean", heard: "boolean", safety: "boolean" } },
    safety: {
      obj: {
        min_dbfs: "number", max_dbfs: "number",
        confirmed: nul({ obj: { level_dbfs: "number", targets: { arr: "string" }, at: "number" } }),
        needs_confirm: "boolean", reason: nul("string"), level_dbfs: "number",
        routes: nul({ rec: { arr: { tuple: ["string", "number", "number"] } } }),
      },
    },
    run: nul({
      obj: {
        id: "string", token: "string", kind: { enum: ["measure", "burst", "ears"] }, stop_status: nul({ enum: ["playing", "unknown"] }),
        phase: { enum: ["countdown", "running", "analysing", "stopping"] },
        starts_at: "number", cue_until: "number", started_at: nul("number"), expected_s: "number",
        target: nul("string"), purpose: nul({ enum: ["mic", "level", "heard"] }),
      },
    }),
    next: nul({ obj: { role, planned: nul(xyz), text: "string", move: nul("string"), setting: nul("string"), verify_of: nul("string") } }),
    recentre_cm: nul("number"),
    measurements: { arr: measurement },
    phase_rank: nul({ obj: { best: nul("string"), verdicts: { rec: "string" }, how: "string" } }),
    designs: {
      arr: {
        obj: {
          id: "string", created: "number", args: { arr: "string" }, positions: { arr: "string" }, centre: "string",
          status: status3, dir: "string", pngs: { arr: "string" }, variants: { arr: "string" }, warnings: { arr: "string" },
          target_csv: targetCsv,
          position_guidance: { optional: { rec: { obj: { role: { enum: ["seat", "spread"] }, xyz: nul(xyz) } } } },
        },
      },
    },
    loaded: nul({ obj: { design: "string", variant: "string", at: "number", boost_db: "number", calibration_revision: "string", verify_atten_db: "number" } }),
    verify: nul({ obj: { design: "string", variant: "string", plan: { arr: "string" }, png: nul("string"), json: nul("string"), blocked: { optional: { arr: "string" } } } }),
    jobs: { arr: { obj: { id: "string", kind: { enum: ["design", "load", "verify", "scan"] }, status: status3, started: "number", error: nul("string") } } },
    log: { arr: { obj: { t: "number", text: "string" } } },
    restore: { optional: nul({ obj: { available: "boolean", label: "string", reason: { optional: nul("string") }, revision: "string" } }) },
  },
};

const numOrNull = nul("number");
const curves: Shape = { rec: { arr: numOrNull } };
/** GET /api/compare (CompareReply). Curve values may be null where the server has no finite value. */
export const COMPARE: Shape = {
  obj: {
    warnings: { arr: "string" },
    designs: {
      arr: {
        obj: {
          target_csv: targetCsv, id: "string", centre: "string", positions: { arr: "string" }, warnings: { arr: "string" },
          variants: {
            arr: {
              obj: {
                variant: "string",
                bands: { arr: { obj: { label: "string", centre_db: numOrNull, average_db: numOrNull, worst_db: numOrNull } } },
                f: { arr: "number" }, curves,
                verify: { optional: nul({ obj: { f: { arr: "number" }, curves, note: { optional: "string" } } }) },
              },
            },
          },
        },
      },
    },
  },
};

export function check(v: unknown, shape: Shape = SNAPSHOT, path = "$", out: string[] = []): string[] {
  if (shape === "any") return out;
  if (typeof shape === "string") {
    const ok = shape === "null" ? v === null : shape === "number" ? typeof v === "number" && Number.isFinite(v) : typeof v === shape;
    if (!ok) out.push(`${path}: expected ${shape}, got ${JSON.stringify(v)?.slice(0, 40)}`);
    return out;
  }
  if ("optional" in shape) return v === undefined ? out : check(v, shape.optional, path, out);
  if ("or" in shape) {
    for (const s of shape.or) if (check(v, s, path, []).length === 0) return out;
    const first = check(v, shape.or[0], path, []);
    out.push(...(first.length ? first : [`${path}: no alternative matched`]));
    return out;
  }
  if ("enum" in shape) {
    if (typeof v !== "string" || !shape.enum.includes(v)) out.push(`${path}: ${JSON.stringify(v)} not in ${shape.enum.join("|")}`);
    return out;
  }
  if ("tuple" in shape) {
    if (!Array.isArray(v) || v.length !== shape.tuple.length) out.push(`${path}: expected tuple of length ${shape.tuple.length}`);
    else shape.tuple.forEach((s, i) => check(v[i], s, `${path}[${i}]`, out));
    return out;
  }
  if ("arr" in shape) {
    if (!Array.isArray(v)) out.push(`${path}: expected array`);
    else v.forEach((x, i) => check(x, shape.arr, `${path}[${i}]`, out));
    return out;
  }
  if (typeof v !== "object" || v === null || Array.isArray(v)) {
    out.push(`${path}: expected object`);
    return out;
  }
  const o = v as Record<string, unknown>;
  if ("rec" in shape) {
    for (const [k, x] of Object.entries(o)) check(x, shape.rec, `${path}.${k}`, out);
    return out;
  }
  for (const [k, s] of Object.entries(shape.obj)) {
    if (!(k in o) && !(typeof s === "object" && "optional" in s)) out.push(`${path}.${k}: missing`);
    else check(o[k], s, `${path}.${k}`, out);
  }
  for (const k of Object.keys(o)) if (!(k in shape.obj)) out.push(`${path}.${k}: not in the contract`);
  return out;
}
