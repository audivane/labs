import { describe, expect, it } from "vitest";
import { dbRange, edgePoint, gridStep, logX, planExtent } from "./plot";

describe("plot helpers", () => {
  it("maps frequency on a log axis", () => {
    expect(logX(15, 0, 100)).toBeCloseTo(0);
    expect(logX(20000, 0, 100)).toBeCloseTo(100);
    expect(logX(Math.sqrt(15 * 20000), 0, 100)).toBeCloseTo(50);
  });

  it("rounds the dB top up to 5 dB", () => {
    expect(dbRange([[70, 81.2, 60]])).toEqual([45, 85]);
    expect(dbRange([])).toEqual([-40, 0]);
  });

  it("fits spots in the plan and picks a grid", () => {
    expect(planExtent([], 30)).toBe(50);
    expect(planExtent([{ x: 70, y: -5 }], 30)).toBe(90);
    expect(gridStep(50)).toBe(10);
    expect(gridStep(200)).toBe(50);
  });

  it("puts far speakers on the plan edge along their ray", () => {
    const e = edgePoint({ x: -100, y: 173.2 }, 50);
    expect(e.inside).toBe(false);
    expect(Math.max(Math.abs(e.x), Math.abs(e.y))).toBeCloseTo(46);
    expect(e.x / e.y).toBeCloseTo(-100 / 173.2);
  });
});
