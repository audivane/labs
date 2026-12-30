import { joinArgs, splitArgs } from "./refine";

export interface Option {
  key: string;
  label: string;
  initial: string;
  min?: number;
  max?: number;
  step?: number;
  choices?: Record<string, string>;
  toggle?: boolean;
  band?: boolean;
}

export const groups: { title: string; options: Option[] }[] = [
  { title: "Filter limits", options: [
    { key: "boost-max", label: "Maximum bass boost (dB)", initial: "4", min: 0 },
    { key: "peak-cap", label: "Maximum filter gain (dB)", initial: "4", min: 0 },
    { key: "delay-ms", label: "Filter delay (ms)", initial: "30", min: 0 },
    { key: "taps", label: "Filter length (taps)", initial: "32768", min: 1, step: 1 },
    { key: "output-headroom", label: "Output headroom (dB)", initial: "", min: 0 },
    { key: "mono-weight", label: "Mono bass weight (0 to 1)", initial: "0.5", min: 0, max: 1 },
    { key: "bass-shelf-band", label: "Bass shelf transition (Hz)", initial: "80,200", min: 1, band: true },
  ] },
  { title: "Ringing and room modes", options: [
    { key: "modal-band", label: "Modal EQ range (Hz)", initial: "30,300", min: 1, band: true },
    { key: "modal-t60", label: "Target decay (s, 0 for automatic)", initial: "0", min: 0 },
    { key: "modal-max-cut", label: "Maximum cut per mode (dB)", initial: "10", min: 0 },
    { key: "ring-methods", label: "Ringing detection", initial: "modal,tail", choices: { "modal,tail": "Modes and tails", modal: "Modes", tail: "Tails" } },
    { key: "ring-tail-frac", label: "Tail reduction (0 to 1)", initial: "0.5", min: 0, max: 1 },
    { key: "ring-floor", label: "Cut below target (dB, −1 for unlimited)", initial: "2", min: -1 },
  ] },
  { title: "Stereo and treble", options: [
    { key: "align-lr-ms", label: "Right minus left arrival (ms, 0 for automatic)", initial: "0" },
    { key: "lr-trim", label: "Right channel cut (dB, negative for left)", initial: "0" },
    { key: "hf-no-boost-above", label: "Stop boosting above (Hz, 0 for off)", initial: "0", min: 0 },
    { key: "hf-balance-from", label: "Match treble from (Hz, 0 for off)", initial: "0", min: 0 },
    { key: "lr-equal-from", label: "Equalise broad levels from (Hz, 0 for off)", initial: "0", min: 0 },
    { key: "lr-equal-oct", label: "Balance smoothing (octaves)", initial: "1", min: 0 },
    { key: "lr-keep", label: "Retain level difference (0 to 1)", initial: "0", min: 0, max: 1 },
    { key: "hf-trend", label: "Correct slope above 6 kHz", initial: "", toggle: true },
    { key: "balance", label: "Balance bass without a subwoofer", initial: "", toggle: true },
  ] },
  { title: "Subwoofer", options: [
    { key: "xo-hz", label: "Crossover (Hz)", initial: "", min: 1 },
    { key: "xo-order", label: "Crossover slope", initial: "4", choices: { 2: "12 dB/oct", 4: "24 dB/oct" } },
    { key: "sub-delay-range", label: "Delay search (ms)", initial: "-20,20", band: true },
    { key: "sub-level", label: "Level adjustment (dB)", initial: "" },
    { key: "sub-level-max", label: "Maximum automatic gain (dB)", initial: "6" },
    { key: "xo-search", label: "Search for a new crossover", initial: "", toggle: true },
    { key: "bass-opt", label: "Optimise bass across all speakers", initial: "", toggle: true },
    { key: "bass-opt-cross", label: "Include opposite-channel bass in optimisation", initial: "", toggle: true },
  ] },
];

const supported = new Set(groups.flatMap((group) => group.options.map((o) => "--" + o.key)));

export function hasOtherSettings(extra: string) {
  return splitArgs(extra).some((arg) => arg.startsWith("--") && !supported.has(arg.split("=")[0]));
}

export function optionValue(extra: string, option: Option) {
  const args = splitArgs(extra);
  const key = "--" + option.key;
  const i = args.findLastIndex((x) => x === key || x.startsWith(key + "="));
  if (i < 0) return option.initial;
  if (option.toggle) return "on";
  return args[i] === key ? args[i + 1] ?? "" : args[i].slice(key.length + 1);
}

export function updateOption(extra: string, option: Option, value: string) {
  const args = splitArgs(extra);
  const key = "--" + option.key;
  const keep = args.filter((x, i) => x !== key && !x.startsWith(key + "=") && (option.toggle || args[i - 1] !== key));
  if (value !== option.initial) {
    // A negative range would otherwise be parsed as another option.
    if (option.band && value.startsWith("-")) keep.push(key + "=" + value);
    else if (option.toggle) keep.push(key);
    else keep.push(key, value);
  }
  return joinArgs(keep);
}
