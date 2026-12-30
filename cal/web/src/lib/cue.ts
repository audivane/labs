// Countdown cue: Web Audio beeps (work over plain HTTP after a tap) and
// vibration where the browser has it.

import { BEEP_MS } from "./countdown";

let ctx: AudioContext | null = null;

/** Create or resume the audio context. Call from a user gesture. */
export function unlockCue(): void {
  try {
    const AC = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AC) return;
    if (!ctx) ctx = new AC();
    if (ctx.state === "suspended") void ctx.resume();
  } catch {
    ctx = null;
  }
}

/** Schedule beeps at server times `times`, given the current server time. */
export function scheduleBeeps(times: number[], serverNow: number): () => void {
  const timers: ReturnType<typeof setTimeout>[] = [];
  const nodes: OscillatorNode[] = [];
  times.forEach((t, i) => {
    const dt = (t - serverNow) / 1000;
    if (dt < -0.02) return;
    const last = i === times.length - 1;
    if (ctx && ctx.state === "running") {
      const at = ctx.currentTime + Math.max(0, dt);
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.frequency.value = last ? 1320 : 880;
      g.gain.setValueAtTime(0, at);
      g.gain.linearRampToValueAtTime(0.25, at + 0.008);
      g.gain.setValueAtTime(0.25, at + BEEP_MS / 1000 - 0.02);
      g.gain.linearRampToValueAtTime(0, at + BEEP_MS / 1000);
      osc.connect(g).connect(ctx.destination);
      osc.start(at);
      osc.stop(at + BEEP_MS / 1000 + 0.01);
      nodes.push(osc);
    }
    if (typeof navigator !== "undefined" && "vibrate" in navigator) {
      timers.push(setTimeout(() => navigator.vibrate?.(last ? 160 : 70), Math.max(0, dt * 1000)));
    }
  });
  return () => {
    timers.forEach(clearTimeout);
    for (const n of nodes) {
      try {
        n.stop();
      } catch {
        /* already stopped */
      }
    }
  };
}
