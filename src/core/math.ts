export function zeros(n: number): Float32Array {
  return new Float32Array(n);
}

export function fill(n: number, v: number): Float32Array {
  const a = new Float32Array(n);
  a.fill(v);
  return a;
}

export function clone(a: Float32Array): Float32Array {
  return new Float32Array(a);
}

export function addInPlace(a: Float32Array, b: Float32Array, scale = 1): void {
  for (let i = 0; i < a.length; i++) a[i]! += scale * b[i]!;
}

export function scaleInPlace(a: Float32Array, s: number): void {
  for (let i = 0; i < a.length; i++) a[i]! *= s;
}

export function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
  return s;
}

/** y = A @ x  where A is rows×cols row-major */
export function matvec(A: Float32Array, x: Float32Array, rows: number, cols: number, y: Float32Array): void {
  for (let r = 0; r < rows; r++) {
    let s = 0;
    const off = r * cols;
    for (let c = 0; c < cols; c++) s += A[off + c]! * x[c]!;
    y[r] = s;
  }
}

/** y += A^T @ g */
export function matvecTAdd(
  A: Float32Array,
  g: Float32Array,
  rows: number,
  cols: number,
  y: Float32Array,
): void {
  for (let r = 0; r < rows; r++) {
    const gv = g[r]!;
    const off = r * cols;
    for (let c = 0; c < cols; c++) y[c]! += A[off + c]! * gv;
  }
}

/** dA += outer(g, x) */
export function outerAdd(
  g: Float32Array,
  x: Float32Array,
  dA: Float32Array,
  rows: number,
  cols: number,
): void {
  for (let r = 0; r < rows; r++) {
    const gv = g[r]!;
    const off = r * cols;
    for (let c = 0; c < cols; c++) dA[off + c]! += gv * x[c]!;
  }
}

export function softmaxInPlace(logits: Float32Array): void {
  let m = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i]! > m) m = logits[i]!;
  let s = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i]! - m);
    logits[i] = e;
    s += e;
  }
  const inv = 1 / s;
  for (let i = 0; i < logits.length; i++) logits[i]! *= inv;
}

export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh((Math.SQRT2 / Math.sqrt(Math.PI)) * (x + 0.044715 * x * x * x)));
}

export function geluGrad(x: number): number {
  const c = Math.SQRT2 / Math.sqrt(Math.PI);
  const u = c * (x + 0.044715 * x * x * x);
  const t = Math.tanh(u);
  const sech2 = 1 - t * t;
  const du = c * (1 + 3 * 0.044715 * x * x);
  return 0.5 * (1 + t) + 0.5 * x * sech2 * du;
}

export function layerNorm(
  x: Float32Array,
  gain: Float32Array,
  bias: Float32Array,
  eps = 1e-5,
): { y: Float32Array; mean: number; invStd: number } {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i]!;
  mean /= n;
  let var_ = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i]! - mean;
    var_ += d * d;
  }
  var_ /= n;
  const invStd = 1 / Math.sqrt(var_ + eps);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = gain[i]! * (x[i]! - mean) * invStd + bias[i]!;
  return { y, mean, invStd };
}

export function layerNormBackward(
  dy: Float32Array,
  x: Float32Array,
  gain: Float32Array,
  mean: number,
  invStd: number,
  dGain: Float32Array,
  dBias: Float32Array,
  dx: Float32Array,
): void {
  const n = x.length;
  const xhat = new Float32Array(n);
  for (let i = 0; i < n; i++) xhat[i] = (x[i]! - mean) * invStd;
  for (let i = 0; i < n; i++) {
    dBias[i]! += dy[i]!;
    dGain[i]! += dy[i]! * xhat[i]!;
  }
  const dyhat = new Float32Array(n);
  for (let i = 0; i < n; i++) dyhat[i] = dy[i]! * gain[i]!;
  let sumDyhat = 0;
  let sumDyhatXhat = 0;
  for (let i = 0; i < n; i++) {
    sumDyhat += dyhat[i]!;
    sumDyhatXhat += dyhat[i]! * xhat[i]!;
  }
  for (let i = 0; i < n; i++) {
    dx[i]! += invStd * (dyhat[i]! - sumDyhat / n - (xhat[i]! * sumDyhatXhat) / n);
  }
}

export function argmax(a: Float32Array | number[]): number {
  let best = 0;
  let v = -Infinity;
  for (let i = 0; i < a.length; i++) {
    const x = a[i]!;
    if (x > v) {
      v = x;
      best = i;
    }
  }
  return best;
}

export function l2Norm(a: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * a[i]!;
  return Math.sqrt(s);
}
