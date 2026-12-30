// Design form state, the /api/design body it sends, and Refine: reading a finished
// design's stored arguments back into the form. Pure, so Vitest drives it directly.

import type { Design, TargetCsv } from "../contract";

export const VARIANTS = ["full", "minphase"] as const;

export interface DesignForm {
  variants: string[];
  label: string;
  target?: TargetCsv;
  tilt: number;
  shelf: number;
  ring: number;
  modal: boolean;
  alignLr: boolean;
  /** Serialised advanced settings retained when refining a design. */
  extra: string;
}

/** `roomcal design` defaults for the flags the form shows (roomcal/cli.py). An older design
 * without a flag ran with these. */
export const CLI_DEFAULTS = { tilt: -0.7, shelf: 0, ring: 0 } as const;

export function defaultForm(): DesignForm {
  return { variants: [...VARIANTS], label: "room", tilt: CLI_DEFAULTS.tilt, shelf: CLI_DEFAULTS.shelf,
    ring: CLI_DEFAULTS.ring, modal: false, alignLr: false, extra: "" };
}

/** Labels the server takes: up to 40 letters, digits, spaces, '.', '_' or '-', starting with
 * a letter or digit. */
export const LABEL_RE = /^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$/;

/** Keeps only characters a label may hold, at most 40. */
export function cleanLabel(v: string): string {
  return v.replace(/[^A-Za-z0-9 ._-]/g, "").slice(0, 40);
}

/** Splits extra arguments on whitespace, honouring simple single or double quotes (the
 * server splits a string the same way; a list goes through unchanged). */
export function splitArgs(s: string): string[] {
  const out: string[] = [];
  let cur = "";
  let quote: string | null = null;
  let any = false;
  for (const ch of s) {
    if (quote) {
      if (ch === quote) quote = null;
      else cur += ch;
    } else if (ch === "'" || ch === '"') {
      quote = ch;
      any = true;
    } else if (/\s/.test(ch)) {
      if (any || cur) out.push(cur);
      cur = "";
      any = false;
    } else {
      cur += ch;
      any = true;
    }
  }
  if (any || cur) out.push(cur);
  return out;
}

/** Joins tokens back into one string, quoting the ones splitArgs would break. */
export function joinArgs(toks: string[]): string {
  return toks.map((t) => (t === "" || /[\s'"]/.test(t) ? (t.includes("'") ? `"${t}"` : `'${t}'`) : t)).join(" ");
}

export function targetLabel(t?: TargetCsv) {
  return t ? `${t.name} · ${t.id.slice(0, 8)}` : "Tilt and bass shelf";
}

/** Extra arguments follow the form flags, so remove any later tilt or shelf overrides. */
export function neutralTarget(form: DesignForm): DesignForm {
  const args = splitArgs(form.extra);
  const keep = args.filter((arg, i) => {
    if (/^--(tilt|bass-shelf)(=|$)/.test(arg)) return false;
    return arg.startsWith("--") || !["--tilt", "--bass-shelf"].includes(args[i - 1]);
  });
  return { ...form, target: undefined, tilt: 0, shelf: 0,
    extra: keep.length === args.length ? form.extra : joinArgs(keep) };
}

/** The POST /api/design body for a form. */
export function designBody(f: DesignForm, session?: string) {
  return {
    variants: [...f.variants], label: f.label.trim() || "room",
    ...(f.target ? { target_csv: { id: f.target.id, name: f.target.name }, session } : { tilt: f.tilt, bass_shelf: f.shelf }),
    align_lr: f.alignLr,
    modal_eq: f.modal, ring_cut: f.ring, extra_args: splitArgs(f.extra.trim()).filter((arg, i, args) =>
      !f.target || (!/^--bass-shelf-band(=|$)/.test(arg) && args[i - 1] !== "--bass-shelf-band")),
  };
}

export interface Refined {
  form: DesignForm;
  /** The source's positions and centre (the new design uses the current included runs). */
  positions: string[];
  centre: string | null;
  /** Arguments roomcal sets itself that were dropped (the output folder, mic calibration and the like). */
  dropped: string[];
  /** Notes on anything that could not be read back faithfully. */
  notes: string[];
}

// Flags the form has a field for.
const NUM_FLAGS: Record<string, "tilt" | "shelf" | "ring"> = { "--tilt": "tilt", "--bass-shelf": "shelf", "--ring-cut": "ring" };
const BOOL_FLAGS: Record<string, "modal" | "alignLr"> = { "--modal-eq": "modal", "--align-lr": "alignLr" };
// Flags the server sets for every design (DESIGN_RESERVED in roomcal/server/app.py), each with a value.
const SERVER_FLAGS = new Set(["--out", "--positions", "--centre", "--cal", "--variants", "--label", "--follower"]);

/** Reads a design's stored arguments back into a form. The source is not modified. The last
 * of a repeated flag wins, as in `roomcal design`. Flags the form has no field for stay in
 * the extra arguments, in order, with their values. */
export function refineFrom(d: Pick<Design, "args" | "variants" | "positions" | "centre" | "target_csv">): Refined {
  const args = [...d.args];
  const form = defaultForm();
  if (d.target_csv) form.target = d.target_csv;
  form.variants = d.variants.filter((v) => (VARIANTS as readonly string[]).includes(v));
  const extra: string[] = [];
  const dropped: string[] = [];
  const notes: string[] = [];
  let positions = [...d.positions];
  let centre: string | null = d.centre || null;
  let label: string | null = null;
  let variantsArg: string | null = null;
  for (let i = 0; i < args.length; i++) {
    const tk = args[i];
    const eq = tk.startsWith("--") ? tk.indexOf("=") : -1;
    const name = eq > 0 ? tk.slice(0, eq) : tk;
    const takeValue = (): string | null => {
      if (eq > 0) return tk.slice(eq + 1);
      if (i + 1 < args.length) return args[++i];
      return null;
    };
    if (name in NUM_FLAGS) {
      const raw = takeValue();
      const v = raw === null ? NaN : Number(raw);
      if (raw !== null && raw.trim() !== "" && Number.isFinite(v)) form[NUM_FLAGS[name]] = v;
      else {
        notes.push("A saved number was invalid. Its default value is shown instead.");
      }
    } else if (name in BOOL_FLAGS && eq < 0) {
      form[BOOL_FLAGS[name]] = true;
    } else if (name === "--target-csv") {
      takeValue();
      if (!form.target) notes.push("Target CSV details missing. Upload the file again to reuse this curve.");
    } else if (SERVER_FLAGS.has(name)) {
      const raw = takeValue();
      if (name === "--label" && raw !== null) label = raw;
      else if (name === "--variants" && raw !== null) variantsArg = raw;
      else if (name === "--positions" && raw !== null) positions = raw.split(",").filter(Boolean);
      else if (name === "--centre" && raw !== null) centre = raw || null;
      else dropped.push(name);
    } else {
      extra.push(tk);
    }
  }
  if (variantsArg !== null) {
    const asked = variantsArg.split(",").map((x) => x.trim()).filter(Boolean);
    const known = asked.filter((v) => (VARIANTS as readonly string[]).includes(v));
    if (known.length) form.variants = known;
    const missing = known.filter((v) => !d.variants.includes(v));
    if (missing.length && d.variants.length) notes.push(`It asked for ${missing.join(", ")}, which did not finish`);
  }
  if (!form.variants.length) form.variants = [...VARIANTS];
  if (label !== null) {
    const clean = cleanLabel(label);
    form.label = LABEL_RE.test(clean) ? clean : "room";
    if (clean !== label) notes.push(`Label "${label}" adjusted to fit the label rules`);
  }
  form.extra = joinArgs(extra);
  return { form, positions, centre, dropped, notes };
}

export interface PositionChange {
  added: string[];
  removed: string[];
  /** The centre changed: [before, now]. */
  centre: [string | null, string | null] | null;
  same: boolean;
}

/** How the runs a new design would use differ from the ones a design used. */
export function positionChange(before: { positions: string[]; centre: string | null },
  now: { positions: string[]; centre: string | null }): PositionChange {
  const b = new Set(before.positions);
  const n = new Set(now.positions);
  const added = now.positions.filter((p) => !b.has(p));
  const removed = before.positions.filter((p) => !n.has(p));
  const centre: PositionChange["centre"] = (before.centre ?? null) !== (now.centre ?? null) ? [before.centre ?? null, now.centre ?? null] : null;
  return { added, removed, centre, same: !added.length && !removed.length && !centre };
}

/** Form fields that differ from another form (for "changed since" marks). */
export function changedFields(a: DesignForm, b: DesignForm): (keyof DesignForm)[] {
  return (Object.keys({ ...a, ...b }) as (keyof DesignForm)[]).filter((k) => {
    if (k === "target") return a.target?.id !== b.target?.id || a.target?.name !== b.target?.name;
    const x = a[k];
    const y = b[k];
    return Array.isArray(x) && Array.isArray(y) ? [...x].sort().join() !== [...y].sort().join() : x !== y;
  });
}
