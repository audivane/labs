import type { Setup } from "../contract";
import { groups, optionValue, updateOption, type Option } from "../lib/designOptions";

export function DesignOptions({ extra, custom, sub, onChange }: {
  extra: string; custom: boolean; sub: Setup["sub"]; onChange: (value: string) => void;
}) {
  const control = (option: Option) => {
    if (custom && option.key === "bass-shelf-band") return null;
    const value = optionValue(extra, option);
    const set = (v: string) => onChange(updateOption(extra, option, v));
    const { key, label, choices } = option;
    if (option.toggle) return <label className="rc-switch" key={key}>
      <input type="checkbox" checked={!!value} onChange={(e) => set(e.target.checked ? "on" : "")} />
      {label}
    </label>;
    const pair = value.split(",");
    if (option.band) return <div key={key} className="rc-field" role="group" aria-label={label}>
      <span>{label}</span>
      <div className="rc-row">
        <input aria-label={label + " lower bound"} type="number" className="rc-input" min={option.min} step="any" required
          value={pair[0]} onChange={(e) => set([e.target.value, pair[1]].join(","))} />
        <span>to</span>
        <input aria-label={label + " upper bound"} type="number" className="rc-input" min={option.min} step="any" required
          ref={(el) => el?.setCustomValidity(Number(pair[1]) <= Number(pair[0]) ? "Enter a higher upper bound." : "")}
          value={pair[1] ?? ""} onChange={(e) => set([pair[0], e.target.value].join(","))} />
      </div>
    </div>;
    return <label className="rc-field" key={key}>
      <span>{label}</span>
      {choices ? <select className="rc-select" value={value} onChange={(e) => set(e.target.value)}>
        {Object.entries(choices).map(([v, text]) => <option key={v} value={v}>{text}</option>)}
      </select> : <input className="rc-input" type="number" min={option.min} max={option.max} step={option.step ?? "any"}
        placeholder="Automatic" required={!!option.initial} value={value} onChange={(e) => set(e.target.value)} />}
    </label>;
  };
  return <details className="rc-details rc-options rc-span">
    <summary>Advanced settings</summary>
    {groups.map((group) => {
      const options = group.options.filter((o) => group.title !== "Subwoofer" || sub === "separate" ||
        (sub === "in_path" && o.key === "xo-hz") || optionValue(extra, o) !== o.initial);
      return options.length > 0 && <section key={group.title}>
        <h3>{group.title}</h3>
        <div className="rc-form-grid">{options.map(control)}</div>
      </section>;
    })}
    <button type="button" className="rc-btn" disabled={!extra} onClick={() => onChange("")}>Reset advanced settings</button>
  </details>;
}
