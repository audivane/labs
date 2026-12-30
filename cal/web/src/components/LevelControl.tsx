import { useState } from "react";
import { roomLevel } from "../lib/safety";
import { db } from "../lib/format";

interface Props {
  label: string;
  value: number;
  min: number;
  max: number;
  disabled: boolean;
  onEditing: (editing: boolean) => void;
  onCommit: (value: number) => void;
}

/** A draft may be incomplete while typing. Never coerce it to zero or
 * silently clamp a mistaken entry to the loudest allowed level. */
export function LevelControl({ label, value, min, max, disabled, onEditing, onCommit }: Props) {
  const [draft, setDraft] = useState<string | null>(null);
  const parsed = draft === null ? value : roomLevel(draft, min, max);
  const edit = (text: string | null) => {
    setDraft(text);
    onEditing(text !== null);
  };
  const commit = () => {
    if (disabled || draft === null || parsed === null) return;
    edit(null);
    if (parsed !== value) onCommit(parsed);
  };
  return (
    <div className="rc-field">
      <div className="rc-level-control">
        <span>{label}</span>
        <input type="range" aria-label={label} min={min} max={max} step={0.1}
          value={parsed ?? value} disabled={disabled}
          onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
          onChange={(e) => edit(e.target.value)}
          onPointerUp={commit} onKeyUp={commit} onBlur={commit} onPointerCancel={() => edit(null)}
          onKeyDown={(e) => { if (e.key === "Escape") edit(null); }} />
        <input type="number" className="rc-input rc-num" aria-label={label + " in dBFS"}
          min={min} max={max} step={0.1} disabled={disabled}
          value={draft ?? value} aria-invalid={parsed === null}
          onChange={(e) => edit(e.target.value)} onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") edit(null);
          }} />
        <span className="rc-muted rc-small">dBFS</span>
      </div>
      {parsed === null && <div role="alert" className="rc-small rc-warn-text">
        Enter {db(min)} to {db(max)} dBFS in 0.1 dB steps.{" "}
        <button type="button" className="rc-link" onClick={() => edit(null)}>Revert</button>
      </div>}
    </div>
  );
}
