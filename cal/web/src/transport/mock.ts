// Mock transport: replays the generated web fixture (scripts/make_snapshot_fixture.py
// writes it and the backend fixture from one dry run) and simulates the server
// (SSE state and level events, countdown, runs, bursts, stop, jobs) so the
// whole page works with `npm run dev` alone. No sound, no network.

import type {
  BurstResult, CompareReply, Design, Job, Measurement, Reply, Response, Role, Setup, Snapshot, Step, TargetCsv, XYZ,
} from "../contract";
import type { EarSession, EarTake, ExportKind } from "../lib/earSession";
import fixture from "../fixtures/snapshot.json";
import { ROOM_LEVELS } from "../lib/safety";
import type { CommandOptions, EventHandlers, RoomcalTransport } from "./types";
import { mockImage, mockReport, synthCompare, synthResponse } from "./mockData";

type Ok = Reply & { status?: number };
const ok = (extra: Record<string, unknown> = {}): Ok => ({ ok: true, ...extra, status: 200 });
const fail = (status: number, error: string, detail?: string): Ok => ({ ok: false, error, detail, status });
const C_CM_PER_MS = 34.3;

export interface MockOptions {
  /** Speed factor for every simulated delay (tests use a large value). */
  speed?: number;
  /** Start without an open session, or with Setup not done. */
  scenario?: "spread" | "fresh" | "nosession";
}

function clone<T>(v: T): T {
  return JSON.parse(JSON.stringify(v)) as T;
}

function deepMerge(target: Record<string, unknown>, patch: Record<string, unknown>) {
  for (const [k, v] of Object.entries(patch)) {
    const cur = target[k];
    if (v && typeof v === "object" && !Array.isArray(v) && cur && typeof cur === "object" && !Array.isArray(cur)) {
      deepMerge(cur as Record<string, unknown>, v as Record<string, unknown>);
    } else {
      target[k] = v;
    }
  }
}

/** Planned spread spots for a pattern, seat excluded. */
export function planSpots(pattern: Setup["pattern"], reach: number, step: number): XYZ[] {
  const out: XYZ[] = [];
  if (pattern === "ring") {
    for (let r = step; r <= reach + 0.01; r += step) {
      const n = Math.max(4, Math.round((2 * Math.PI * r) / Math.max(step, 1) / 1.05));
      for (let i = 0; i < n; i++) {
        const a = (2 * Math.PI * i) / n;
        out.push({ x: round1(r * Math.cos(a)), y: round1(r * Math.sin(a)), z: 0 });
      }
    }
  } else if (pattern === "line") {
    for (let x = step; x <= reach + 0.01; x += step) {
      out.push({ x: round1(-x), y: 0, z: 0 }, { x: round1(x), y: 0, z: 0 });
    }
  }
  return out;
}

const round1 = (v: number) => Math.round(v * 10) / 10;

function dist(a: XYZ, b: XYZ) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function describeSpot(p: XYZ): string {
  const parts: string[] = [];
  if (Math.abs(p.x) >= 0.5) parts.push(`${Math.abs(p.x).toFixed(0)} cm ${p.x > 0 ? "right" : "left"}`);
  if (Math.abs(p.y) >= 0.5) parts.push(`${Math.abs(p.y).toFixed(0)} cm ${p.y > 0 ? "forward" : "back"}`);
  if (Math.abs(p.z) >= 0.5) parts.push(`${Math.abs(p.z).toFixed(0)} cm ${p.z > 0 ? "up" : "down"}`);
  return parts.length ? parts.join(", ") + " from the seat" : "at the seat";
}

export function mockTransport(opts: MockOptions = {}): RoomcalTransport {
  const speed = opts.speed ?? 1;
  const s: Snapshot = clone(fixture as unknown as Snapshot);
  const t0 = s.server_time;
  const realStart = Date.now();
  const now = () => t0 + (Date.now() - realStart) * speed;
  const later = (ms: number, fn: () => void) => setTimeout(fn, ms / speed);

  if (opts.scenario === "fresh" || opts.scenario === "nosession") {
    s.measurements = [];
    s.designs = [];
    s.phase_rank = null;
    s.checks = { mic: null, level: {}, heard: {} };
    s.setup_done = { devices: true, mic: true, room: false, level: false, heard: true, safety: true };
    s.setup.mic_cal = null;
    s.setup.sub = "none";
    s.setup.sub_phase = null;
    s.setup.room = { L: { x: -100, y: 173.2, z: 0 }, R: { x: 100, y: 173.2, z: 0 }, S: null, assumed: true };
    Object.assign(s.setup, ROOM_LEVELS);
    s.safety.level_dbfs = s.setup.level_dbfs;
    s.next = null;
    s.step = "setup";
    s.log = [];
    s.sessions = [{ name: s.session!.name, modified: now(), runs: 0, draft: "fresh" }];
    if (opts.scenario === "nosession") s.session = null;
  }

  const subs = new Set<EventHandlers>();
  const levelSubs = new Set<EventHandlers>();
  let timers: ReturnType<typeof setTimeout>[] = [];
  let runToken = 0;
  let connSeq = 0;
  let jobSeq = 1;
  const targetFiles = new Map<string, TargetCsv>();
  let designSeq = s.designs.length;
  // Loads before the current one, newest last (null: no calibration). Restore pops one.
  const history: Snapshot["loaded"][] = [];
  let revSeq = 1;

  function offerRestore() {
    if (!history.length || !s.loaded) {
      s.restore = null;
      return;
    }
    const prev = history[history.length - 1];
    s.restore = { available: true, label: prev ? `${prev.design} ${prev.variant}` : "No calibration", reason: null, revision: s.loaded.calibration_revision };
  }

  function emit() {
    s.rev += 1;
    s.server_time = now();
    refreshSafety();
    const active = s.sessions.find(row => row.name === s.session?.name);
    if (active && (s.measurements.length || s.designs.length || s.loaded || s.verify || s.setup.mic_cal)) delete active.draft;
    const snap = clone(s);
    for (const h of subs) queueMicrotask(() => h.state(snap));
  }

  function log(text: string) {
    s.log.unshift({ t: now(), text });
    s.log.length = Math.min(s.log.length, 40);
  }

  function jobLine(id: string, line: string) {
    for (const h of subs) h.job?.({ id, line });
  }

  function targets(): string[] {
    return Object.keys(s.setup.playback.targets).filter((k) => s.setup.playback.targets[k].length > 0);
  }

  function sweepLevel(): number {
    return s.step === "verify" ? s.setup.verify_level_dbfs : s.setup.level_dbfs;
  }

  function resolvedRoutes(): Snapshot["safety"]["routes"] {
    const out: NonNullable<Snapshot["safety"]["routes"]> = {};
    for (const k of targets()) {
      out[k] = s.setup.playback.targets[k].map((r) => {
        const o = s.devices?.audivane?.outputs.find((x) => x.device === r.device);
        return [o?.resolved ?? r.device, r.channel, o?.output_channels?.[r.channel] ?? r.channel];
      });
    }
    return out;
  }

  function refreshSafety() {
    s.setup_done.safety = true;
    s.safety = { ...s.safety, needs_confirm: false, confirmed: null, reason: null, level_dbfs: sweepLevel(), routes: resolvedRoutes() };
  }

  refreshSafety();

  function planFor(role: Role): XYZ[] {
    if (role === "seat" || role === "phase") return [{ x: 0, y: 0, z: 0 }];
    if (role === "spread") return planSpots(s.setup.pattern, s.setup.reach_cm, s.setup.step_cm);
    return [];
  }

  function nextFor(step: Step): Snapshot["next"] {
    const of = (role: Role) => s.measurements.filter((m) => m.role === role && m.status === "good" && m.include);
    if (step === "phase") {
      const done = new Set(s.measurements.filter((m) => m.role === "phase" && m.status === "good").map((m) => m.setting));
      const setting = s.setup.phase_settings.find((p) => !done.has(p)) ?? null;
      if (!setting) return null;
      return {
        role: "phase", planned: { x: 0, y: 0, z: 0 }, setting, verify_of: null,
        text: `Sub phase ${setting} at the seat`,
        move: `Set the sub phase knob to ${setting}, mic at the seat`,
      };
    }
    if (step === "seat") {
      return { role: "seat", planned: { x: 0, y: 0, z: 0 }, setting: null, verify_of: null, text: "Seat: mic at ear height, centred", move: "Put the mic at the seat, ear height" };
    }
    if (step === "spread") {
      const plan = planFor("spread");
      const done = of("spread").map((m) => m.planned).filter(Boolean) as XYZ[];
      const i = plan.findIndex((p) => !done.some((d) => dist(d, p) < 1));
      if (s.setup.pattern === "free") {
        return { role: "spread", planned: null, setting: null, verify_of: null, text: `Spread spot ${done.length + 1}: anywhere near the seat`, move: "Move the mic to a new spot within the listening area" };
      }
      if (i < 0) return null;
      const p = plan[i];
      return {
        role: "spread", planned: p, setting: null, verify_of: null,
        text: `Spread spot ${done.length + 1} of ${plan.length}: ${describeSpot(p)}`,
        move: `Move the mic ${describeSpot(p)}, same height`,
      };
    }
    if (step === "verify" && s.verify) {
      const done = new Set(s.measurements.filter((m) => m.role === "verify").map((m) => m.verify?.of));
      const of_ = s.verify.plan.find((p) => !done.has(p));
      if (!of_) return null;
      const src = s.measurements.find((m) => m.id === of_);
      return {
        role: "verify", planned: src?.planned ?? null, setting: null, verify_of: of_,
        text: `Verify at ${of_} with ${s.verify.design}-${s.verify.variant} loaded`,
        move: src?.planned ? `Move the mic ${describeSpot(src.planned)}` : "Move the mic to that spot",
      };
    }
    return null;
  }

  function solveX(p: XYZ, dx: number) {
    const L = s.setup.room.L ?? { x: -100, y: 173.2, z: 0 };
    const R = s.setup.room.R ?? { x: 100, y: 173.2, z: 0 };
    const q = { ...p, x: p.x + dx };
    return { L: dist(L, q) / C_CM_PER_MS + 1.25, R: dist(R, q) / C_CM_PER_MS + 1.25 };
  }

  function newId(role: Role): string {
    if (role === "phase") {
      const n = s.measurements.filter((m) => m.id.startsWith("ph")).length + 1;
      return `ph${String(n).padStart(2, "0")}`;
    }
    const n = s.measurements.filter((m) => /^p\d+$/.test(m.id) || (m.role === "verify")).length + 1;
    return `p${String(n).padStart(2, "0")}`;
  }

  function finishMeasure(token: number, id: string, startedAt: number, nx: NonNullable<Snapshot["next"]>, lower: number) {
    if (token !== runToken) return;
    const role = nx.role;
    const planned = nx?.planned ?? (role === "spread" ? null : { x: 0, y: 0, z: 0 });
    const roll = Math.random();
    const bad = roll < 0.12;
    const dx = (Math.random() - 0.5) * 2.4 + (roll > 0.9 ? 4 : 0);
    const base = planned ?? { x: (Math.random() - 0.5) * 50, y: (Math.random() - 0.5) * 30, z: 0 };
    const arr = solveX(base, dx);
    const sdx = 0.3 + Math.random() * 0.5;
    const warnings: string[] = [];
    if (Math.abs(dx) > 3 * sdx && planned) warnings.push(`mic looks ${Math.abs(dx).toFixed(0)} cm ${dx > 0 ? "right" : "left"} of the planned spot`);
    const m: Measurement = {
      id, file: role === "verify" && s.verify ? `verify/${s.verify.design}-${s.verify.variant}/${id}` : id,
      role, include: !bad, stale: false, status: bad ? "bad" : "good",
      problems: bad ? ["mic or room moved during the run"] : [], warnings,
      started: startedAt, took_s: Math.round((now() - startedAt) / 100) / 10,
      planned, pos: {
        x: { value: round1(base.x + dx), sd: round1(sdx * 100) / 100, source: s.setup.room.assumed ? "assumed" : "lr_timing" },
        y: { value: base.y, sd: 3, source: "planned" },
        z: { value: base.z, sd: 2, source: "planned" },
      },
      arrivals_ms: { L: Math.round(arr.L * 1e4) / 1e4, R: Math.round(arr.R * 1e4) / 1e4 },
      mic_peak_dbfs: round1(s.setup.level_dbfs + 5 + Math.random() * 2),
      repeats_db: { L: { spread_db: bad ? 0.9 : 0.08, shift_samples: 0.2 }, R: { spread_db: bad ? 1.1 : 0.09, shift_samples: 0.2 } },
      setting: nx?.setting ?? null,
      phase_score: role === "phase" ? { score_db: round1(1 + Math.random() * 3), stats: {}, note: "" } : null,
      verify: role === "verify" && s.verify ? { design: s.verify.design, variant: s.verify.variant, of: nx?.verify_of ?? "" } : null,
      conditions: { sub_phase: s.setup.sub_phase, active: !!s.loaded, bundle: s.loaded ? `${s.loaded.design}-${s.loaded.variant}` : null, volume_db: -12 },
      note: "", output_peak_dbfs: round1(sweepLevel() - lower - 0.2), over_ceiling: null, retry_lower_db: null,
    };
    const previous = s.measurements.findIndex(row => row.id === id);
    if (previous < 0) s.measurements.push(m);
    else s.measurements[previous] = { ...m, note: s.measurements[previous].note };
    s.run = null;
    if (bad) s.setup.auto_next = false;
    if (role === "seat" && Math.abs(dx) > 2 * sdx && Math.abs(dx) > 2) s.recentre_cm = round1(dx);
    s.next = nextFor(s.step);
    s.sessions = s.sessions.map((x) => (x.name === s.session?.name ? { ...x, runs: s.measurements.length, modified: now() } : x));
    log(`${id} ${role} ${m.status}`);
    emit();
    if (s.setup.auto_next && !bad && s.next) startMeasure(false, s.next);
  }

  function startMeasure(nowFlag: boolean, nx: NonNullable<Snapshot["next"]>, redo?: string, lower = 0): string {
    const token = ++runToken;
    const id = redo ?? newId(nx.role);
    const t = now();
    const startsAt = nowFlag ? t : t + s.setup.countdown_s * 1000;
    const expected = s.setup.preroll_s + 2 * (s.setup.sweep_s + s.setup.gap_s) * targets().length;
    s.run = { id, token: `t${token}`, stop_status: null, kind: "measure", phase: "countdown", starts_at: startsAt, cue_until: startsAt - 2000, started_at: null, expected_s: round1(expected), target: null, purpose: null };
    const begin = () => {
      if (token !== runToken || !s.run) return;
      if (subs.size === 0) {
        s.run = null;
        log(`${id} not started: no client connected`);
        emit();
        return;
      }
      s.run.phase = "running";
      s.run.started_at = now();
      emit();
      later(expected * 1000, () => {
        if (token !== runToken || !s.run) return;
        s.run.phase = "analysing";
        emit();
        later(900, () => finishMeasure(token, id, startsAt, nx, lower));
      });
    };
    if (nowFlag) begin();
    else {
      emit();
      later(startsAt - t, begin);
    }
    return id;
  }

  function startBurst(target: string, purpose: "mic" | "level" | "heard") {
    const token = ++runToken;
    const t = now();
    s.run = { id: `burst-${target}`, token: `t${token}`, stop_status: null, kind: "burst", phase: "running", starts_at: t, cue_until: t, started_at: t, expected_s: 1, target, purpose };
    emit();
    later(1300, () => {
      if (token !== runToken) return;
      if (purpose === "heard") {
        s.run = null;
        emit();
        return;
      }
      const ch = s.setup.capture.channels;
      const lvl = s.setup.burst_dbfs;
      const gain = target === "S" ? 6 : 8 + (target === "R" ? -0.8 : 0);
      const micCh = purpose === "mic" ? 0 : s.setup.capture.mic_ch;
      const peak = Array.from({ length: ch }, (_, i) => round1(i === micCh ? lvl + gain + Math.random() : -78 + Math.random()));
      const noise = Array.from({ length: ch }, () => round1(-71 - Math.random() * 6));
      const snrDb = peak.map((p, i) => round1(p - noise[i]));
      const snr = snrDb[micCh];
      const r: BurstResult = {
        at: now(), target, level_dbfs: lvl, peak_dbfs: peak, noise_dbfs: noise, snr_db: snrDb, mic_snr_db: snr, clip: false,
        advice: snr < 10 ? "check_wiring" : peak[micCh] < -40 ? "louder" : peak[micCh] > -10 ? "quieter" : "ok",
      };
      if (purpose === "mic") {
        s.checks.mic = r;
        s.setup.capture.mic_ch = micCh;
        s.setup_done.mic = true;
      } else if (purpose === "level") {
        s.checks.level[target] = r;
        s.setup_done.level = targets().every((k) => s.checks.level[k]);
      }
      s.run = null;
      log(`burst ${target} (${purpose}): SNR ${snr} dB`);
      emit();
    });
  }

  function runJob(kind: Job["kind"], lines: string[], each: number, done: () => void): string {
    const id = `${kind}-${jobSeq++}`;
    const job: Job = { id, kind, status: "running", started: now(), error: null };
    s.jobs.unshift(job);
    s.jobs.length = Math.min(s.jobs.length, 12);
    emit();
    lines.forEach((line, i) => later(each * (i + 1), () => jobLine(id, line)));
    later(each * (lines.length + 1), () => {
      const j = s.jobs.find((x) => x.id === id);
      if (j) j.status = "done";
      done();
      emit();
    });
    return id;
  }

  function stop() {
    if (!s.run) return;
    runToken++;
    const id = s.run.id;
    const wasMeasure = s.run.kind === "measure";
    const started = s.run.started_at;
    s.run = null;
    if (wasMeasure && started !== null && !s.measurements.some(row => row.id === id)) {
      s.measurements.push({
        id, file: id, role: s.next?.role ?? "spread", include: false, stale: false, status: "cancelled",
        problems: ["stopped"], warnings: [], started, took_s: null, planned: s.next?.planned ?? null, pos: null,
        arrivals_ms: {}, mic_peak_dbfs: null, repeats_db: {}, setting: s.next?.setting ?? null, phase_score: null, verify: null,
        conditions: { sub_phase: s.setup.sub_phase, active: false, bundle: null, volume_db: -12 }, note: "",
        output_peak_dbfs: null, over_ceiling: null, retry_lower_db: null,
      });
    }
    s.setup.auto_next = false;
    log(`${id} stopped`);
    emit();
  }

  function setupDoneRoom() {
    s.setup_done.room = !!s.setup.room.L && !!s.setup.room.R;
  }

  const earSessions = new Map<string, EarSession>();
  function ears() {
    const session = s.session!.name;
    if (!earSessions.has(session)) earSessions.set(session, { session, route: null, sofa: true, takes: [], exports: [] });
    return earSessions.get(session)!;
  }

  async function command(path: string, body: unknown = {}, o: CommandOptions = {}): Promise<Ok> {
    const b = (body ?? {}) as Record<string, unknown>;
    await new Promise((r) => setTimeout(r, 60 / speed));
    if (path.startsWith("/api/ears/")) {
      const data = ears();
      const row = s.sessions.find(x => x.name === data.session);
      if (row?.draft) { delete row.draft; emit(); }
      if (path === "/api/ears/upload") return ok({ upload: "mock-wav" });
      if (b.session !== data.session || b.mode === "capture") return fail(400, "invalid");
      if (path === "/api/ears/export") {
        const id = "export-" + (data.exports.length + 1);
        data.exports.unshift({ id, kind: b.kind as ExportKind, files: { "export.json": "ears/" + id } });
        return ok({ id });
      }
      const id = "take-" + (data.takes.length + 1);
      const stimulus = b.mode === "generate";
      const channels = b.kind === "brir" ? ["LL", "LR", "RL", "RR"] : ["L", "R"];
      const { f, curves } = synthResponse(id, channels, true);
      const paths = Object.fromEntries(channels.map((ch, i) => [ch, { peak_ms: 4.3 + i / 10, snr_db: 52 - i }]));
      const take = b as unknown as EarTake;
      data.takes.unshift({
        id, kind: take.kind, setup_id: take.setup_id, mode: take.mode, placement: take.placement, positions: take.positions,
        errors: [], warnings: [], passed: !stimulus, paths: stimulus ? {} : paths,
        files: { [stimulus ? "stimulus.json" : "capture.json"]: "ears/" + id },
        curve: stimulus ? undefined : { hz: f, db: curves },
      });
      return ok({ id });
    }
    if (path === "/api/sessions/rename" || path === "/api/sessions/delete") {
      const row = s.sessions.find(x => x.name === b.name);
      const current = s.session?.name ?? null;
      if (!row?.draft || row.draft !== b.draft || row.runs || current !== b.session) return fail(409, "changed");
      if (s.run || s.jobs.some(j => j.status === "running" && j.kind !== "scan")) return fail(409, "busy");
      if (path === "/api/sessions/delete") {
        if (b.confirm !== true) return fail(400, "invalid");
        s.sessions = s.sessions.filter(x => x !== row);
        if (current === row.name) s.session = null;
      } else {
        const name = b.new_name;
        if (typeof name !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(name) || name.endsWith(".ui.json")) return fail(400, "invalid");
        if (s.sessions.some(x => x.name === name)) return fail(409, "exists");
        if (current === row.name) {
          s.session = { name, migrated_from: null };
        }
        Object.assign(row, { name, modified: now(), draft: String(s.rev) });
      }
      emit();
      return ok();
    }
    if (path === "/api/sessions" || path === "/api/sessions/open") {
      const name = String(b.name ?? "").trim();
      if (!name) return fail(400, "invalid", "Name required");
      s.session = { name, migrated_from: null };
      if (path === "/api/sessions" && !s.sessions.some((x) => x.name === name)) {
        s.sessions.unshift({ name, modified: now(), runs: 0, draft: String(s.rev) });
        s.measurements = [];
        s.designs = [];
        s.step = "setup";
        Object.assign(s.setup, ROOM_LEVELS);
        s.next = null;
        s.checks = { mic: null, level: {}, heard: {} };
        Object.assign(s.setup_done, { mic: true, level: false, heard: true, safety: true });
      }
      emit();
      return ok();
    }
    if (!s.session) return fail(409, "no_session");
    const busy = () => fail(409, "busy", "A run is in progress");
    switch (path) {
      case "/api/devices/scan":
        runJob("scan", ["avdsp ctl status --json", "pw-dump", "arecord --dump-hw-params"], 250, () => {
          if (s.devices) s.devices.scanned_at = now();
        });
        return ok();
      case "/api/setup": {
        if (s.run) return busy();
        const lvl = (b.level_dbfs ?? b.verify_level_dbfs ?? b.burst_dbfs) as number | undefined;
        if (typeof lvl === "number" && (lvl < s.safety.min_dbfs || lvl > s.safety.max_dbfs)) {
          return fail(400, "invalid", `Level must be between ${s.safety.min_dbfs} and ${s.safety.max_dbfs} dBFS`);
        }
        if (b.burst_dbfs !== undefined && b.burst_dbfs !== s.setup.burst_dbfs) {
          s.checks.heard = {};
          s.checks.level = {};
          s.setup_done.level = false;
          s.burst_error = null;
        }
        deepMerge(s as unknown as Record<string, unknown>, { setup: b });
        if (b.capture) {
          const c = s.setup.capture;
          s.setup_done.mic = !!c.device.trim() && Number.isInteger(c.mic_ch) && c.mic_ch >= 0 && c.mic_ch < c.channels;
        }
        if (b.room) {
          const room = b.room as Record<string, unknown>;
          if (!("assumed" in room)) s.setup.room.assumed = false;
          setupDoneRoom();
        }
        if (b.playback) s.setup_done.devices = targets().includes("L") && targets().includes("R");
        if (b.sub_phase !== undefined) {
          for (const m of s.measurements) {
            if ((m.role === "seat" || m.role === "spread") && m.conditions.sub_phase !== s.setup.sub_phase) {
              m.stale = true;
              m.include = false;
            }
          }
        }
        if (b.pattern || b.reach_cm || b.step_cm) s.next = nextFor(s.step);
        emit();
        return ok();
      }
      case "/api/mic-cal": {
        if (o.method === "DELETE") {
          s.setup.mic_cal = null;
          emit();
          return ok();
        }
        const rows = (o.text ?? "").split(/\r?\n/).map((l) => l.trim()).filter((l) => /^[\d.]/.test(l)).map((l) => l.split(/[\s,;]+/).map(Number));
        const good = rows.filter((r) => r.length >= 2 && r.every((v) => Number.isFinite(v)));
        if (good.length < 3) return fail(400, "invalid", "No frequency and dB rows found");
        const fs = good.map((r) => r[0]);
        s.setup.mic_cal = { name: o.query?.name ?? "mic-cal.txt", points: good.length, lo_hz: Math.min(...fs), hi_hz: Math.max(...fs) };
        emit();
        return ok();
      }
      case "/api/check/burst": {
        if (s.run) return busy();
        if (b.purpose !== "mic" && b.purpose !== "level" && b.purpose !== "heard") return fail(400, "invalid");
        if (!s.setup_done.devices || (b.purpose !== "heard" && !s.setup_done.mic)) return fail(409, "setup");
        startBurst(String(b.target), b.purpose);
        return ok();
      }
      case "/api/step": {
        s.step = b.step as Step;
        s.next = nextFor(s.step);
        emit();
        return ok();
      }
      case "/api/measure": {
        if (s.run) return busy();
        const sd = s.setup_done;
        if (!sd.devices || !sd.mic) return fail(409, "setup", "Finish Devices and Mic in Setup first");
        const redo = s.measurements.find(row => row.id === b.redo);
        if (b.redo && !redo) return fail(404, "not_found");
        const nx = redo ? {
          role: redo.role, planned: redo.planned, setting: redo.setting, verify_of: redo.verify?.of ?? null,
          text: redo.id, move: null,
        } : s.next;
        if (!nx) return fail(409, "nothing_next", "Nothing planned for this step");
        return ok({ id: startMeasure(!!b.now, nx, redo?.id, Number(b.lower_db ?? 0)) });
      }
      case "/api/stop":
        stop();
        return ok();
      case "/api/recentre": {
        s.recentre_cm = null;
        if (!b.keep) {
          s.next = { role: "seat", planned: { x: 0, y: 0, z: 0 }, setting: null, verify_of: null, text: "Seat again, on the midline", move: "Move the mic onto the midline between the speakers" };
        }
        emit();
        return ok();
      }
      case "/api/target-capture": {
        const { name, session } = o.query ?? {};
        if (!name?.toLowerCase().endsWith(".avcapture") || !(body instanceof ArrayBuffer) || body.byteLength > 1 << 20) {
          return fail(400, "invalid", "Expected an .avcapture profile up to 1 MiB");
        }
        try {
          // Fixture transport only. The server validates the entire v1 schema.
          const { unzipSync } = await import("three/examples/jsm/libs/fflate.module.js");
          const sizes = new Map([["target.csv", 128 * 1024], ["manifest.json", 1 << 20]]);
          const files = unzipSync(new Uint8Array(body), { filter: ({ name, originalSize }) => {
            if (originalSize > (sizes.get(name) ?? -1)) throw Error();
            return sizes.delete(name);
          } });
          const decode = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
          if (sizes.size) throw Error();
          const manifest = JSON.parse(decode.decode(files["manifest.json"]));
          if (manifest.format !== "avcapture" || manifest.format_version !== 1) throw Error();
          return command("/api/target-csv", { name, session, text: decode.decode(files["target.csv"]) });
        } catch {
          return fail(400, "invalid", "Invalid .avcapture v1 archive or target curve");
        }
      }
      case "/api/target-library":
        if (b.name !== "Listening room.csv") return fail(400, "invalid", "Select a library curve.");
        return command("/api/target-csv", { ...b, text: "frequency_hz,gain_db\n20,4\n1000,0\n20000,-2" });
      case "/api/target-csv": {
        const text = String(b.text ?? "");
        const [header, ...rows] = text.trim().split(/\r?\n/);
        const points = rows.map((line) => line.split(",").map((v) => v.trim() ? Number(v) : NaN));
        if (b.session !== s.session.name || header !== "frequency_hz,gain_db" || points.length < 2 || points.length > 4096 ||
            points.some(([hz, db], i) => points[i].length !== 2 || !(hz > (points[i - 1]?.[0] ?? 0) && hz <= 24000 && Math.abs(db) <= 24))) {
          return fail(400, "invalid", "Expected frequency_hz,gain_db and increasing frequencies");
        }
        const id = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text))),
          (n) => n.toString(16).padStart(2, "0")).join("");
        const source = { id, name: String(b.name), points: points.length, lo_hz: points[0][0], hi_hz: points.at(-1)![0] };
        targetFiles.set(JSON.stringify([b.session, id, b.name]), source);
        return ok({ target_csv: source });
      }
      case "/api/design": {
        // Same id scheme and argument order as the server (App.cmd_design).
        if (s.designs.some((x) => x.status === "running")) return fail(409, "busy", "a design is running");
        const label = String(b.label || s.session.name);
        if (!/^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$/.test(label)) return fail(400, "invalid", "label: up to 40 letters, digits, spaces, '.', '_' or '-'");
        const variants = (b.variants as string[]) ?? ["full", "minphase"];
        const included = s.measurements.filter((m) => m.include && m.status === "good" && !m.stale && (m.role === "seat" || m.role === "spread"));
        const seat = [...included].reverse().find((m) => m.role === "seat");
        if (!seat) return fail(400, "invalid", "measure the seat first: the design needs an included seat run as its centre");
        const id = `d${String(++designSeq).padStart(2, "0")}`;
        const extra = Array.isArray(b.extra_args) ? (b.extra_args as string[]) : [];
        const ref = b.target_csv as TargetCsv | undefined;
        const source = ref && targetFiles.get(JSON.stringify([s.session.name, ref.id, ref.name]));
        if (ref && (!source || b.session !== s.session.name || b.tilt != null || b.bass_shelf != null ||
            extra.some((x) => /^--(tilt|bass-shelf(-band)?)(=|$)/.test(x)))) return fail(400, "invalid", "Invalid target selection");
        const reserved = extra.find((x) => ["--out", "--positions", "--centre", "--cal", "--variants", "--label", "--follower", "--target-csv"].includes(x.split("=")[0]));
        if (reserved) return fail(400, "invalid", `extra_args: ${reserved.split("=")[0]} is not a design flag the UI passes through`);
        const args = ["--out", `designs/${id}`, "--variants", variants.join(","), "--label", label,
          "--positions", included.map((m) => m.id).join(","), "--centre", seat.id];
        if (source) args.push("--target-csv", `target-${source.id}.csv`);
        if (typeof b.tilt === "number") args.push("--tilt", String(b.tilt));
        if (typeof b.bass_shelf === "number") args.push("--bass-shelf", String(b.bass_shelf));
        if (b.align_lr) args.push("--align-lr");
        if (b.modal_eq) args.push("--modal-eq");
        if (b.ring_cut) args.push("--ring-cut", String(b.ring_cut));
        args.push(...extra);
        const d: Design = {
          id, created: now(), args, ...(source && { target_csv: source }),
          positions: included.map((m) => m.id), centre: seat.id, status: "running", dir: `designs/${id}`,
          pngs: [], variants, warnings: [],
        };
        s.designs.unshift(d);
        runJob("design", [
          `roomcal design --positions ${d.positions.join(",")} --centre ${d.centre}`,
          `reading ${d.positions.length} positions`, "modal fit", "solving variants " + variants.join(", "), "writing report.md",
        ], 500, () => {
          d.status = "done";
          d.pngs = [`${d.dir}/response.png`, `${d.dir}/filters.png`, `${d.dir}/positions.png`];
          if (d.positions.length < 6) d.warnings.push("Fewer than six spread spots: the design leans on the seat");
          log(`design ${id} done`);
        });
        return ok({ design: id });
      }
      case "/api/load": {
        if (s.run) return busy();
        runJob("load", ["avdsp ctl bundle load", "avdsp ctl conv list", "[0] on   Room calibration (room.wav)  gain +0.00 dB", "[1] off  Headphone EQ (eq.wav)  gain +0.00 dB"], 300, () => {
          history.push(s.loaded ? { ...s.loaded } : null);
          s.loaded = { design: String(b.design), variant: String(b.variant), at: now(), boost_db: 6.2, calibration_revision: `mock:${revSeq++}`, verify_atten_db: 6.2 };
          offerRestore();
          log(`loaded ${b.design}-${b.variant}`);
        });
        return ok();
      }
      case "/api/restore": {
        if (s.run) return busy();
        if (s.jobs.some((j) => j.kind === "load" && j.status === "running")) return fail(409, "busy", "a load is running");
        if (!s.restore?.available) return fail(409, "unavailable", s.restore?.reason ?? "Nothing to restore");
        if (b.revision !== s.restore.revision || s.loaded?.calibration_revision !== b.revision) {
          return fail(409, "changed", "Audivane's calibration changed since this was offered: review again");
        }
        const prev = history.pop() ?? null;
        const job = runJob("load", prev ? ["avdsp ctl bundle show", "avdsp ctl bundle load", "  room-calibration  on"] : ["avdsp ctl bundle show", "avdsp ctl bundle unload"], 300, () => {
          s.loaded = prev ? { ...prev, at: now(), calibration_revision: `mock:${revSeq++}` } : null;
          offerRestore();
          log(prev ? `restored ${prev.design}-${prev.variant}` : "restored no calibration");
        });
        return ok({ job });
      }
      case "/api/verify/plan": {
        const design = String(b.design);
        const variant = String(b.variant);
        let plan = (b.positions as string[] | undefined) ?? [];
        if (!plan.length) {
          const d = s.designs.find((x) => x.id === design);
          plan = d ? [d.centre, ...d.positions.filter((p) => p !== d.centre).slice(0, 3)] : [];
        }
        s.verify = { design, variant, plan, png: null, json: null };
        s.step = "verify";
        s.next = nextFor("verify");
        emit();
        return ok();
      }
      case "/api/verify/analyse": {
        if (!s.verify) return fail(409, "no_plan");
        const v = s.verify;
        runJob("verify", ["roomcal verify --png --json", "comparing predicted and measured", "done"], 400, () => {
          v.png = `verify/${v.design}-${v.variant}/verify.png`;
          v.json = `verify/${v.design}-${v.variant}/verify.json`;
        });
        return ok();
      }
      case "/api/motion":
        return ok();
      case "/api/run/ready":
        return ok({ ready: !!s.run && s.run.id === b.id && s.run.token === b.token && s.run.phase === "countdown" && typeof b.conn === "string" });
    }
    const m = /^\/api\/measurements\/([^/]+)(\/delete)?$/.exec(path);
    if (m) {
      if (m[2] && b.session !== s.session.name) return fail(409, "changed", "Another session is open now");
      const meas = s.measurements.find((x) => x.id === m[1]);
      if (!meas) return fail(404, "not_found");
      if (m[2]) {
        if (s.run) return busy();
        s.measurements = s.measurements.filter((x) => x.id !== meas.id);
        log(`${meas.id} moved to trash`);
      } else {
        if (b.role !== undefined) {
          if (!["seat", "spread"].includes(String(b.role)) || !["seat", "spread"].includes(meas.role)) {
            return fail(400, "invalid", "Only seat and spread roles can be changed");
          }
          meas.role = b.role as Role;
        }
        if (b.include !== undefined) meas.include = !!b.include;
        if (b.note !== undefined) meas.note = String(b.note);
      }
      s.next = nextFor(s.step);
      emit();
      return ok();
    }
    return fail(404, "not_found", path);
  }

  function startLevel() {
    const tick = () => {
      if (levelSubs.size && !s.run) {
        const base = -58 + Math.sin(Date.now() / 1400) * 3;
        const e = { t: now(), peak_dbfs: round1(base + 6 + Math.random() * 4), rms_dbfs: round1(base + Math.random() * 2), clip: false };
        for (const h of levelSubs) h.level?.(e);
      }
      timers.push(setTimeout(tick, 200));
      if (timers.length > 50) timers = timers.slice(-5);
    };
    tick();
  }
  let levelStarted = false;

  return {
    snapshot: async () => clone(s),
    events(h, o) {
      subs.add(h);
      if (o?.level) levelSubs.add(h);
      if (o?.level && !levelStarted) {
        levelStarted = true;
        startLevel();
      }
      queueMicrotask(() => {
        h.conn?.("open");
        h.hello?.(`mock-${++connSeq}`);
        h.state(clone({ ...s, server_time: now() }));
      });
      return () => {
        subs.delete(h);
        levelSubs.delete(h);
      };
    },
    command: command as RoomcalTransport["command"],
    async read<T>(path: string): Promise<T> {
      await new Promise((r) => setTimeout(r, 120 / speed));
      const m = /^\/api\/measurements\/([^/]+)\/response$/.exec(path);
      if (m) {
        const meas = s.measurements.find((x) => x.id === m[1]);
        const resp: Response = synthResponse(m[1], Object.keys(meas?.arrivals_ms ?? { L: 0, R: 0 }), !!s.setup.mic_cal);
        return resp as T;
      }
      if (path === "/api/target-library") return { names: ["Listening room.csv"] } as T;
      if (path === "/api/ears") return clone(ears()) as T;
      if (path === "/api/state") return clone(s) as T;
      const c = /^\/api\/compare\?designs=([^&]*)$/.exec(path);
      if (c) {
        const ids = c[1].split(",").map(decodeURIComponent).filter(Boolean);
        const ds = ids.map((id) => s.designs.find((d) => d.id === id && d.status === "done")).filter((d): d is Design => !!d);
        const reply: CompareReply = { warnings: [], designs: ds.map((d) => synthCompare(d, s.verify?.json && s.verify.design === d.id ? s.verify.variant : null)) };
        if (new Set(ds.map((d) => d.positions.join())).size > 1) reply.warnings.push("The designs use different positions: figures are not on the same scale");
        if (new Set(ds.map((d) => d.centre)).size > 1) reply.warnings.push("The designs use different centre positions");
        if (new Set(ds.map((d) => d.target_csv?.id ?? /--tilt (\S+)/.exec(d.args.join(" "))?.[1] ?? "-0.7")).size > 1) reply.warnings.push("The designs have different targets");
        return reply as T;
      }
      throw new Error(`404 ${path}`);
    },
    async readText(path: string) {
      const d = s.designs.find((x) => path.startsWith(x.dir));
      return mockReport(d ?? null);
    },
    fileUrl: (path: string) => path.startsWith("ears/")
      ? "data:application/json," + encodeURIComponent(JSON.stringify([...ears().takes, ...ears().exports].find(t => "ears/" + t.id === path)))
      : mockImage(path),
  };
}
