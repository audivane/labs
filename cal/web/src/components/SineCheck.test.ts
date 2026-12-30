import { expect, it } from "vitest";
import { sineSamples } from "./SineCheck";

it("bounds the half-second signal with silent edges and an explicit full-scale peak", () => {
  for (const rate of [44100, 48000, 96000]) {
    for (const level of [-60, -30, 0]) {
      const signal = sineSamples(rate, level);
      expect(signal.length).toBe(rate / 2);
      expect(Math.abs(signal[0]) + Math.abs(signal.at(-1)!)).toBe(0);
      const peak = signal.reduce((p, x) => Math.max(p, Math.abs(x)), 0);
      expect(peak).toBeCloseTo(10 ** (level / 20), 4);
      expect(peak).toBeLessThanOrEqual(1);
    }
  }
  for (const invalid of [1, -61, NaN]) expect(() => sineSamples(48000, invalid)).toThrow();
});
