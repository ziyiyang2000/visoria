import { CLASSES, type Sample } from "../data/shapes";

export function drawSample(canvas: HTMLCanvasElement, sample: Sample): void {
  const ctx = canvas.getContext("2d")!;
  const { size, pixels } = sample;
  const img = ctx.createImageData(size, size);
  for (let i = 0, j = 0; i < pixels.length; i += 3, j += 4) {
    img.data[j] = Math.round(pixels[i]! * 255);
    img.data[j + 1] = Math.round(pixels[i + 1]! * 255);
    img.data[j + 2] = Math.round(pixels[i + 2]! * 255);
    img.data[j + 3] = 255;
  }
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  off.getContext("2d")!.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = "#0b1224";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const pad = 16;
  ctx.drawImage(off, pad, pad, canvas.width - pad * 2, canvas.height - pad * 2);
}

export function drawPatches(
  canvas: HTMLCanvasElement,
  patches: Float32Array[],
  patch: number,
  grid: number,
): void {
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#0b1224";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const cell = Math.floor(canvas.width / grid);
  const gap = 4;
  for (let i = 0; i < patches.length; i++) {
    const px = i % grid;
    const py = Math.floor(i / grid);
    const img = ctx.createImageData(patch, patch);
    const p = patches[i]!;
    for (let k = 0, j = 0; k < p.length; k += 3, j += 4) {
      img.data[j] = Math.round(p[k]! * 255);
      img.data[j + 1] = Math.round(p[k + 1]! * 255);
      img.data[j + 2] = Math.round(p[k + 2]! * 255);
      img.data[j + 3] = 255;
    }
    const off = document.createElement("canvas");
    off.width = patch;
    off.height = patch;
    off.getContext("2d")!.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, px * cell + gap, py * cell + gap, cell - gap * 2, cell - gap * 2);
  }
}

export function drawAttn(
  canvas: HTMLCanvasElement,
  weights: Float32Array,
  tokens: number,
  focusRow = 0,
): void {
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#0b1224";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const n = Math.round(Math.sqrt(tokens - 1));
  const cell = Math.floor(canvas.width / n);
  let max = 0;
  for (let i = 1; i < tokens; i++) max = Math.max(max, weights[focusRow * tokens + i]!);
  for (let i = 0; i < n * n; i++) {
    const v = weights[focusRow * tokens + (i + 1)]! / (max + 1e-9);
    const x = (i % n) * cell;
    const y = Math.floor(i / n) * cell;
    const g = Math.round(40 + v * 200);
    ctx.fillStyle = "rgb(" + (40 + Math.round(v * 40)) + ", " + g + ", " + (180 + Math.round(v * 60)) + ")";
    ctx.fillRect(x + 2, y + 2, cell - 4, cell - 4);
  }
}

export function drawCurves(canvas: HTMLCanvasElement, loss: number[], acc: number[]): void {
  const ctx = canvas.getContext("2d")!;
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#0b1224";
  ctx.fillRect(0, 0, w, h);
  if (loss.length < 2) return;
  const pad = 28;
  const maxL = Math.max(...loss, 1e-6);
  const plot = (arr: number[], color: string, ymin: number, ymax: number) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    for (let i = 0; i < arr.length; i++) {
      const x = pad + (i / (arr.length - 1)) * (w - pad * 2);
      const y = h - pad - ((arr[i]! - ymin) / (ymax - ymin + 1e-9)) * (h - pad * 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  plot(loss, "#38bdf8", 0, maxL);
  plot(acc, "#34d399", 0, 1);
  ctx.fillStyle = "#8a95b5";
  ctx.font = "12px sans-serif";
  ctx.fillText("loss", pad, 16);
  ctx.fillStyle = "#34d399";
  ctx.fillText("acc", pad + 40, 16);
}

export function renderProbs(el: HTMLElement, probs: Float32Array, pred: number, truth: number): void {
  el.innerHTML = "";
  for (let i = 0; i < probs.length; i++) {
    const row = document.createElement("div");
    row.className = "prob-row";
    const label = document.createElement("span");
    label.textContent = CLASSES[i]!;
    const bar = document.createElement("div");
    bar.className = "prob-bar";
    const fill = document.createElement("div");
    fill.style.width = (probs[i]! * 100).toFixed(1) + "%";
    if (i === pred) fill.classList.add(pred === truth ? "ok" : "bad");
    bar.appendChild(fill);
    const val = document.createElement("span");
    val.textContent = probs[i]!.toFixed(3);
    row.append(label, bar, val);
    el.appendChild(row);
  }
}
