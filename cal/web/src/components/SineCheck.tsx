import { useEffect, useRef, useState } from "react";
import { LevelControl } from "./LevelControl";

// Local system output only.
export function sineSamples(rate: number, level: number) {
  if (!Number.isFinite(level) || level < -60 || level > 0) throw Error("Invalid sine level");
  const samples = new Float32Array(Math.round(rate / 2));
  const fade = Math.round(rate * 0.02);
  const gain = 10 ** (level / 20);
  for (let i = 0; i < samples.length; i++) {
    const edge = Math.min(i, samples.length - 1 - i, fade) / fade;
    samples[i] = gain * Math.sin(2 * Math.PI * 1000 * i / rate) * (0.5 - 0.5 * Math.cos(Math.PI * edge));
  }
  return samples;
}

export function SineCheck({ disabled }: { disabled: boolean }) {
  const [level, setLevel] = useState(-12);
  const [editing, setEditing] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState(false);
  const active = useRef<AudioContext | null>(null);
  const stop = () => {
    const ctx = active.current;
    active.current = null;
    if (ctx) void ctx.close().catch(() => {});
    setPlaying(false);
  };
  useEffect(() => {
    if (disabled) stop();
    const hide = () => { if (document.hidden) stop(); };
    document.addEventListener("visibilitychange", hide);
    return () => {
      document.removeEventListener("visibilitychange", hide);
      stop();
    };
  }, [disabled]);

  const play = async (channel: number) => {
    if (disabled || editing || active.current || document.hidden) return;
    let ctx: AudioContext | undefined;
    try {
      setError(false);
      setPlaying(true);
      ctx = new AudioContext();
      active.current = ctx;
      // A suspended device must never play this later on resume.
      const timer = window.setTimeout(() => { if (active.current === ctx) stop(); }, 1500);
      await ctx.resume();
      if (active.current !== ctx) return;
      if (ctx.state !== "running") throw Error("Output unavailable");
      ctx.onstatechange = () => { if (active.current === ctx && ctx.state !== "running") stop(); };
      const wave = sineSamples(ctx.sampleRate, level);
      const buffer = ctx.createBuffer(2, wave.length, ctx.sampleRate);
      buffer.getChannelData(channel).set(wave);
      const node = ctx.createBufferSource();
      node.buffer = buffer;
      node.connect(ctx.destination);
      node.onended = () => {
        clearTimeout(timer);
        if (active.current === ctx) stop();
      };
      node.start();
    } catch {
      if (!ctx || active.current === ctx) { stop(); setError(true); }
    }
  };
  return (
    <details className="rc-details" onToggle={e => { if (!e.currentTarget.open) stop(); }}>
      <summary>System test tone</summary>
      <div className="rc-stack">
        <LevelControl label="Tone level" min={-60} max={0} value={level} disabled={disabled || playing}
          onEditing={setEditing} onCommit={setLevel} />
        <div className="rc-row rc-wrap">
          {["Left", "Right"].map((label, i) =>
            <button type="button" className="rc-btn" key={label} disabled={disabled || editing || playing}
              onClick={() => void play(i)}>Play {label.toLowerCase()}</button>)}
          {playing && <button className="rc-btn" type="button" onClick={stop}>Stop</button>}
        </div>
        {error && <span role="alert">Could not start the system audio output.</span>}
      </div>
    </details>
  );
}
