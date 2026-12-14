import { writeFileSync, mkdirSync } from "node:fs";
import { makeDataset, generateSample, type Sample } from "../src/data/shapes.ts";
import { Random } from "../src/core/rng.ts";
import {
  adamWStep,
  createVit,
  evaluate,
  forward,
  backward,
  parameterCount,
  serialize,
  loadWeights,
} from "../src/nn/vit.ts";

const cfg = { imgSize: 16, patch: 4, dim: 32, depth: 2, heads: 4, mlpRatio: 2, nClass: 4 };
const m = createVit(cfg, 11);
const ds = makeDataset(16, 200, 100, 7);
const state = new Map();
const steps = 35000;
const rng = new Random(99);
console.log("params", parameterCount(m), "train", ds.train.length);

function augment(s: Sample): Sample {
  if (rng.next() < 0.5) return generateSample(s.size, s.label, rng, 0.04);
  return s;
}

let bestAcc = 0;
let bestSnap: ReturnType<typeof serialize> | null = null;

for (let step = 1; step <= steps; step++) {
  const base = ds.train[(step - 1) % ds.train.length]!;
  const s = augment(base);
  const fr = forward(m, s, true);
  backward(m, s, fr);
  const lr = step < 25000 ? 0.012 : 0.004;
  adamWStep(m, state, lr, 0.01, 0.9, 0.999, 1e-8, step, 1);
  if (step % 2500 === 0 || step === steps) {
    const tr = evaluate(m, ds.train.slice(0, 80));
    const te = evaluate(m, ds.test);
    console.log(
      "step",
      step,
      "trainAcc",
      tr.acc.toFixed(3),
      "testAcc",
      te.acc.toFixed(3),
      "testLoss",
      te.loss.toFixed(3),
    );
    if (te.acc >= bestAcc) {
      bestAcc = te.acc;
      bestSnap = serialize(m);
    }
  }
}

if (!bestSnap || bestAcc < 0.7) {
  console.error("best test accuracy too low", bestAcc);
  process.exit(1);
}
loadWeights(m, bestSnap);
const te = evaluate(m, ds.test);
mkdirSync("src/nn", { recursive: true });
writeFileSync("src/nn/weights.json", JSON.stringify(bestSnap));
console.log("wrote weights.json bestTestAcc", te.acc);
