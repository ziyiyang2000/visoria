import { describe, expect, it } from "vitest";
import { makeDataset } from "../src/data/shapes";
import {
  adamWStep,
  createVit,
  evaluate,
  forward,
  backward,
  parameterCount,
  predict,
  serialize,
  loadWeights,
} from "../src/nn/vit";
import weights from "../src/nn/weights.json";

const cfg = { imgSize: 16, patch: 4, dim: 32, depth: 2, heads: 4, mlpRatio: 2, nClass: 4 };

describe("vit", () => {
  it("reports a modest parameter count", () => {
    const m = createVit(cfg, 1);
    const n = parameterCount(m);
    expect(n).toBeGreaterThan(5_000);
    expect(n).toBeLessThan(80_000);
  });

  it("forward produces a valid probability simplex", () => {
    const m = createVit(cfg, 2);
    const ds = makeDataset(16, 8, 4, 3);
    const fr = forward(m, ds.train[0]!, false);
    expect(fr.probs.length).toBe(4);
    let s = 0;
    for (const p of fr.probs) s += p;
    expect(s).toBeCloseTo(1, 5);
    expect(fr.attn).toHaveLength(2);
    expect(fr.attn[0]!.weights).toHaveLength(4);
  });

  it("can overfit a handful of samples", () => {
    const m = createVit(cfg, 5);
    const ds = makeDataset(16, 64, 16, 9);
    const few = [0, 1, 2, 3].map((lab) => ds.train.find((s) => s.label === lab)!);
    const state = new Map();
    for (let step = 1; step <= 250; step++) {
      const s = few[(step - 1) % few.length]!;
      const fr = forward(m, s, true);
      backward(m, s, fr);
      adamWStep(m, state, 0.05, 0.0, 0.9, 0.999, 1e-8, step, 1);
    }
    let ok = 0;
    for (const s of few) if (predict(m, s).label === s.label) ok++;
    expect(ok).toBe(4);
  });

  it("serialize/load round-trips predictions", () => {
    const m = createVit(cfg, 11);
    const ds = makeDataset(16, 4, 4, 12);
    const snap = serialize(m);
    const m2 = createVit(cfg, 99);
    loadWeights(m2, snap);
    const a = predict(m, ds.test[0]!);
    const b = predict(m2, ds.test[0]!);
    expect(b.label).toBe(a.label);
    for (let i = 0; i < 4; i++) expect(b.probs[i]).toBeCloseTo(a.probs[i]!, 5);
  });

  it("shipped weights beat chance on the demo test set", () => {
    const m = createVit(cfg, 11);
    loadWeights(m, weights as never);
    const ds = makeDataset(16, 200, 100, 7);
    const te = evaluate(m, ds.test);
    expect(te.acc).toBeGreaterThan(0.65);
  });
});
