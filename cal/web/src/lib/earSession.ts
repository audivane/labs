import type { EarKind, EarMode, EarPlacement } from "./ears";

export type TakeMode = EarMode | "import" | "capture";
export type ExportKind = "transfer" | "headphone" | "hrtf";
export type Files = Record<string, string>;

export interface EarTake {
  id: string;
  kind: EarKind;
  placement: EarPlacement;
  setup_id: string;
  level_db?: number;
  positions: number[][];
  mode: TakeMode | "process-recording";
  passed: boolean;
  synthetic?: boolean;
  errors: string[];
  warnings: string[];
  paths: Record<string, { peak_ms: number; snr_db: number }>;
  files: Files;
  curve?: { hz: number[]; db: Record<string, number[]> };
}

export interface EarSession {
  session: string;
  sofa: boolean;
  failures?: string[];
  blockers?: { devices?: string; route?: string; input?: string };
  route: null | {
    main_device: string;
    output_pair: [number, number];
    capture: { backend: string; device: string; channels: number };
  };
  takes: EarTake[];
  exports: { id: string; kind: ExportKind; files: Files; ids?: string[]; pair?: string[] }[];
}

export const EAR_MAX_LEVEL = -12;

export function defaultEarLevel(kind: EarKind) {
  return kind === "headphone" ? -40 : EAR_MAX_LEVEL;
}

export function playbackBlockers(data: EarSession, directional: boolean, connected: boolean) {
  const reasons = Object.values(data.blockers ?? {});
  const { route } = data;
  if (!connected) reasons.push("Reconnect to Roomcal so the Stop button is available.");
  if (!route || route.capture.backend === "dry") {
    if (!data.blockers || !Object.keys(data.blockers).length) reasons.push("Select a live input and main output, then rescan.");
  } else if (route.capture.channels < 2) {
    reasons.push("A mono mic works for room sweeps. Select two independent ear inputs.");
  } else if (directional && route.capture.channels < 3) {
    reasons.push("Select a device with a third input for the electrical timing signal.");
  }
  return reasons;
}

function realTake(t?: EarTake) {
  return t?.passed && t.synthetic === false && (t.mode === "capture" || t.mode === "process-recording");
}

export function libraryFiles(data: EarSession, item: EarTake | EarSession["exports"][number]) {
  if ("mode" in item) return item.kind === "brir" && realTake(item) && item.files["ir.wav"] ? ["ir.wav"] : [];
  const ids = item.ids;
  if (!ids?.length || !ids.every(id => realTake(data.takes.find(t => t.id === id)))) return [];
  const names = item.kind === "headphone" ? ["headphone.wav"] : item.kind === "hrtf" ? ["pair.wav", "hrtf.sofa"] : [];
  return names.filter(name => item.files[name]);
}

export function stereoPositions(left: EarTake, right: EarTake) {
  const [[azL, elL]] = left.positions;
  const [[azR, elR]] = right.positions;
  return azL > 0 && azL < 180 && azR < 0 && azR > -180 && Math.abs(elL) < 90 && Math.abs(elR) < 90;
}

export function eligible(t: EarTake, kind: ExportKind) {
  if (!t.passed || t.mode === "generate") return false;
  if (kind === "transfer") return t.kind !== "reference";
  if (kind === "headphone") return t.kind === "headphone";
  return t.kind === "direction" || t.kind === "reference";
}

const positionKey = (t: EarTake) => JSON.stringify(t.positions);

// Order the selected takes independently of their capture order. The server
// also checks calibration, gain, timing and the recorded impulse shapes.
export function exportSelection(kind: ExportKind, takes: EarTake[], pair: string[] = []): { ids?: string[]; hint?: string } {
  const first = takes[0];
  if (takes.some(t => !eligible(t, kind) || t.setup_id !== first.setup_id ||
    (t.mode === "demo") !== (first.mode === "demo") ||
    (kind !== "transfer" && t.placement !== first.placement) ||
    (kind !== "hrtf" && (t.kind !== first.kind || positionKey(t) !== positionKey(first))))) {
    return { hint: "Match the setup, source positions and recording type." };
  }
  if (kind === "transfer") {
    const open = takes.find(t => t.placement === "open_entrance");
    const blocked = takes.find(t => t.placement === "blocked_canal");
    if (takes.length !== 2 || !open || !blocked) return { hint: "Select one open and one blocked take." };
    return { ids: [open.id, blocked.id] };
  }
  if (kind === "headphone") {
    const ids = [...new Set(takes.map(t => t.id))];
    if (ids.length < 5) return { hint: `Select at least five headphone reseats (${ids.length}/5).` };
    return { ids };
  }
  const ids: string[] = [];
  const seen = new Set<string>();
  // The WAV writer takes the first two pairs in left/right order. Positive
  // azimuth is left. Explicit assignments override the geometric default.
  const directions = takes.filter(t => t.kind === "direction");
  directions.sort((a, b) => b.positions[0][0] - a.positions[0][0]);
  const left = directions.find(t => directions.some(r => stereoPositions(t, r)));
  const right = left && directions.find(t => stereoPositions(left, t));
  const order = pair.length ? pair : left && right ? [left.id, right.id] : [];
  const rank = (t: EarTake) => order.includes(t.id) ? order.indexOf(t.id) : 2;
  directions.sort((a, b) => rank(a) - rank(b));
  for (const t of directions) {
    const [az, el] = t.positions[0];
    const key = [Math.abs(el) === 90 ? 0 : (az + 360) % 360, el].join(",");
    if (seen.has(key)) return { hint: "Select each direction only once." };
    seen.add(key);
    const ref = takes.find(r => r.kind === "reference" && positionKey(r) === positionKey(t));
    if (ref) ids.push(t.id, ref.id);
  }
  if (!ids.length || ids.length !== takes.length || ids.length !== seen.size * 2) {
    return { hint: "Pair each direction with one empty-head reference at the same position." };
  }
  return { ids };
}
