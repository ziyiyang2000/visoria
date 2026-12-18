import { Random } from "../core/rng";

export const CLASSES = ["circle", "square", "cross", "stripe"] as const;
export type ShapeClass = (typeof CLASSES)[number];

export interface Sample {
  /** RGB planar or interleaved? We use H×W×3 interleaved float 0..1 */
  pixels: Float32Array;
  label: number;
  size: number;
}

export interface Dataset {
  train: Sample[];
  test: Sample[];
  size: number;
  nClass: number;
}

function setPixel(
  buf: Float32Array,
  size: number,
  x: number,
  y: number,
  r: number,
  g: number,
  b: number,
): void {
  if (x < 0 || y < 0 || x >= size || y >= size) return;
  const i = (y * size + x) * 3;
  buf[i] = r;
  buf[i + 1] = g;
  buf[i + 2] = b;
}

function drawCircle(
  buf: Float32Array,
  size: number,
  cx: number,
  cy: number,
  rad: number,
  rgb: [number, number, number],
): void {
  const r2 = rad * rad;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const d = (x - cx) * (x - cx) + (y - cy) * (y - cy);
      if (d <= r2) setPixel(buf, size, x, y, rgb[0], rgb[1], rgb[2]);
    }
  }
}

function drawSquare(
  buf: Float32Array,
  size: number,
  x0: number,
  y0: number,
  w: number,
  rgb: [number, number, number],
): void {
  for (let y = y0; y < y0 + w; y++) {
    for (let x = x0; x < x0 + w; x++) setPixel(buf, size, x, y, rgb[0], rgb[1], rgb[2]);
  }
}

function drawCross(
  buf: Float32Array,
  size: number,
  cx: number,
  cy: number,
  arm: number,
  thick: number,
  rgb: [number, number, number],
): void {
  for (let t = -thick; t <= thick; t++) {
    for (let a = -arm; a <= arm; a++) {
      setPixel(buf, size, cx + a, cy + t, rgb[0], rgb[1], rgb[2]);
      setPixel(buf, size, cx + t, cy + a, rgb[0], rgb[1], rgb[2]);
    }
  }
}

function drawStripe(
  buf: Float32Array,
  size: number,
  diagonal: boolean,
  thick: number,
  rgb: [number, number, number],
): void {
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = diagonal ? Math.abs(x - y) : Math.abs(x - size / 2);
      if (v <= thick) setPixel(buf, size, x, y, rgb[0], rgb[1], rgb[2]);
    }
  }
}

function randomColor(rng: Random): [number, number, number] {
  // saturated-ish colours so shapes stay visible
  const hues = [
    [0.95, 0.25, 0.3],
    [0.2, 0.75, 0.35],
    [0.25, 0.45, 0.95],
    [0.95, 0.75, 0.2],
    [0.75, 0.3, 0.9],
    [0.2, 0.85, 0.85],
  ] as [number, number, number][];
  const base = hues[rng.int(hues.length)]!;
  return [
    Math.min(1, Math.max(0, base[0] + rng.uniform(-0.08, 0.08))),
    Math.min(1, Math.max(0, base[1] + rng.uniform(-0.08, 0.08))),
    Math.min(1, Math.max(0, base[2] + rng.uniform(-0.08, 0.08))),
  ];
}

export function generateSample(size: number, label: number, rng: Random, noise = 0.04): Sample {
  const pixels = new Float32Array(size * size * 3);
  // dark background with slight noise
  for (let i = 0; i < pixels.length; i++) pixels[i] = 0.06 + rng.uniform(0, 0.05);
  const rgb = randomColor(rng);
  const margin = Math.max(2, Math.floor(size * 0.15));
  if (label === 0) {
    const rad = rng.uniform(size * 0.18, size * 0.32);
    const cx = rng.uniform(margin + rad, size - margin - rad);
    const cy = rng.uniform(margin + rad, size - margin - rad);
    drawCircle(pixels, size, cx, cy, rad, rgb);
  } else if (label === 1) {
    const w = Math.floor(rng.uniform(size * 0.35, size * 0.55));
    const x0 = Math.floor(rng.uniform(margin, size - margin - w));
    const y0 = Math.floor(rng.uniform(margin, size - margin - w));
    drawSquare(pixels, size, x0, y0, w, rgb);
  } else if (label === 2) {
    const arm = Math.floor(rng.uniform(size * 0.22, size * 0.35));
    const thick = Math.max(1, Math.floor(size * 0.06));
    const cx = Math.floor(rng.uniform(margin + arm, size - margin - arm));
    const cy = Math.floor(rng.uniform(margin + arm, size - margin - arm));
    drawCross(pixels, size, cx, cy, arm, thick, rgb);
  } else {
    const thick = Math.max(1, Math.floor(rng.uniform(size * 0.08, size * 0.16)));
    drawStripe(pixels, size, rng.next() > 0.5, thick, rgb);
  }
  if (noise > 0) {
    for (let i = 0; i < pixels.length; i++) {
      pixels[i] = Math.min(1, Math.max(0, pixels[i]! + rng.normal(0, noise)));
    }
  }
  return { pixels, label, size };
}

export function makeDataset(size = 16, nTrain = 240, nTest = 80, seed = 42): Dataset {
  const rng = new Random(seed);
  const train: Sample[] = [];
  const test: Sample[] = [];
  for (let i = 0; i < nTrain; i++) train.push(generateSample(size, i % 4, rng));
  for (let i = 0; i < nTest; i++) test.push(generateSample(size, i % 4, rng, 0.05));
  return { train: rng.shuffle(train), test, size, nClass: 4 };
}

/** Extract non-overlapping patches as flat vectors of length patch*patch*3 */
export function extractPatches(pixels: Float32Array, imgSize: number, patch: number): Float32Array[] {
  const n = imgSize / patch;
  if (!Number.isInteger(n)) throw new Error("imgSize must be divisible by patch");
  const out: Float32Array[] = [];
  const dim = patch * patch * 3;
  for (let py = 0; py < n; py++) {
    for (let px = 0; px < n; px++) {
      const v = new Float32Array(dim);
      let k = 0;
      for (let y = 0; y < patch; y++) {
        for (let x = 0; x < patch; x++) {
          const sx = px * patch + x;
          const sy = py * patch + y;
          const i = (sy * imgSize + sx) * 3;
          v[k++] = pixels[i]!;
          v[k++] = pixels[i + 1]!;
          v[k++] = pixels[i + 2]!;
        }
      }
      out.push(v);
    }
  }
  return out;
}

export function sampleToImageData(sample: Sample): ImageData {
  const { size, pixels } = sample;
  const data = new Uint8ClampedArray(size * size * 4);
  for (let i = 0, j = 0; i < pixels.length; i += 3, j += 4) {
    data[j] = Math.round(pixels[i]! * 255);
    data[j + 1] = Math.round(pixels[i + 1]! * 255);
    data[j + 2] = Math.round(pixels[i + 2]! * 255);
    data[j + 3] = 255;
  }
  return new ImageData(data, size, size);
}

/**
 * Training sample index for optimiser step `step`.
 * Steps advance by one per sample, so consecutive steps visit consecutive
 * samples and every training example is eventually seen.
 */
export function trainingSampleIndex(step: number, nTrain: number): number {
  return step % nTrain;
}
