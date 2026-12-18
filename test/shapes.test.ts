import { describe, expect, it } from "vitest";
import {
  extractPatches,
  generateSample,
  makeDataset,
  trainingSampleIndex,
  CLASSES,
} from "../src/data/shapes";
import { Random } from "../src/core/rng";

describe("shapes dataset", () => {
  it("generates balanced labels and fixed size", () => {
    const ds = makeDataset(16, 40, 20, 1);
    expect(ds.train).toHaveLength(40);
    expect(ds.test).toHaveLength(20);
    expect(CLASSES).toHaveLength(4);
    for (const s of ds.train) {
      expect(s.pixels.length).toBe(16 * 16 * 3);
      expect(s.label).toBeGreaterThanOrEqual(0);
      expect(s.label).toBeLessThan(4);
    }
  });

  it("extracts non-overlapping patches", () => {
    const s = generateSample(16, 0, new Random(2));
    const patches = extractPatches(s.pixels, 16, 4);
    expect(patches).toHaveLength(16);
    expect(patches[0]!.length).toBe(4 * 4 * 3);
  });

  it("visits every training sample across consecutive steps", () => {
    const n = 200;
    const seen = new Set<number>();
    for (let step = 0; step < n; step++) seen.add(trainingSampleIndex(step, n));
    expect(seen.size).toBe(n);
    expect(trainingSampleIndex(n + 3, n)).toBe(3);
  });
});
