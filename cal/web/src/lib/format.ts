import type { Axis, Role, Step } from "../contract";

export const STEP_LABEL: Record<Step, string> = {
  setup: "Setup",
  phase: "Sub phase",
  seat: "Seat",
  spread: "Spread",
  design: "Design",
  load: "Load",
  verify: "Verify",
};

export const ROLE_LABEL: Record<Role, string> = { seat: "Seat", spread: "Spread", phase: "Phase", verify: "Verify" };

export const TARGET_LABEL: Record<string, string> = { L: "Left", R: "Right", S: "Sub" };
export const targetLabel = (t: string) => TARGET_LABEL[t] ?? t;

export function db(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "-";
  return (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(digits);
}

export function cm(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "-";
  return (v < 0 ? "−" : "") + Math.abs(v).toFixed(digits);
}

export function hz(v: number): string {
  return v >= 1000 ? `${+(v / 1000).toFixed(v >= 10000 ? 0 : 1)}k` : `${Math.round(v)}`;
}

export function axisText(a: Axis): string {
  if (a.value === null) return "-";
  return a.sd !== null ? `${cm(a.value)} ± ${a.sd.toFixed(1)}` : cm(a.value);
}

export function ago(t: number, now: number): string {
  const s = Math.max(0, Math.round((now - t) / 1000));
  if (s < 60) return `${s} s ago`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  if (h < 48) return `${h} h ago`;
  return `${Math.round(h / 24)} days ago`;
}

export function clockTime(t: number): string {
  const d = new Date(t);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}
