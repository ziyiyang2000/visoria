import { Random } from "../core/rng";
import {
  zeros,
  clone,
  matvec,
  matvecTAdd,
  outerAdd,
  softmaxInPlace,
  gelu,
  geluGrad,
  layerNorm,
  layerNormBackward,
  argmax,
  l2Norm,
} from "../core/math";
import { extractPatches, type Sample } from "../data/shapes";

export interface VitConfig {
  imgSize: number;
  patch: number;
  dim: number;
  depth: number;
  heads: number;
  mlpRatio: number;
  nClass: number;
}

export interface Linear {
  w: Float32Array; // out × in
  b: Float32Array;
  dw: Float32Array;
  db: Float32Array;
  in: number;
  out: number;
}

export interface LayerNormP {
  g: Float32Array;
  b: Float32Array;
  dg: Float32Array;
  db: Float32Array;
}

export interface VitBlock {
  ln1: LayerNormP;
  qkv: Linear; // 3*dim × dim
  proj: Linear; // dim × dim
  ln2: LayerNormP;
  fc1: Linear;
  fc2: Linear;
}

export interface VitModel {
  cfg: VitConfig;
  nPatch: number;
  patchDim: number;
  patchEmbed: Linear;
  cls: Float32Array;
  dCls: Float32Array;
  pos: Float32Array; // (1+nPatch) × dim
  dPos: Float32Array;
  blocks: VitBlock[];
  lnF: LayerNormP;
  head: Linear;
}

export interface AttnTrace {
  /** heads × tokens × tokens */
  weights: Float32Array[];
}

export interface ForwardResult {
  logits: Float32Array;
  probs: Float32Array;
  loss: number;
  attn: AttnTrace[];
  patches: Float32Array[];
  /** token embeddings after patch embed + pos (incl CLS) for viz */
  tokens: Float32Array[];
}

function linear(inDim: number, outDim: number, rng: Random, scale?: number): Linear {
  const s = scale ?? Math.sqrt(2 / inDim);
  const w = new Float32Array(outDim * inDim);
  const b = zeros(outDim);
  for (let i = 0; i < w.length; i++) w[i] = rng.normal(0, s);
  return { w, b, dw: zeros(w.length), db: zeros(outDim), in: inDim, out: outDim };
}

function ln(dim: number): LayerNormP {
  return { g: new Float32Array(dim).fill(1), b: zeros(dim), dg: zeros(dim), db: zeros(dim) };
}

export function createVit(cfg: VitConfig, seed = 7): VitModel {
  const rng = new Random(seed);
  const nPatch = (cfg.imgSize / cfg.patch) ** 2;
  const patchDim = cfg.patch * cfg.patch * 3;
  const blocks: VitBlock[] = [];
  for (let i = 0; i < cfg.depth; i++) {
    blocks.push({
      ln1: ln(cfg.dim),
      qkv: linear(cfg.dim, 3 * cfg.dim, rng, 0.02),
      proj: linear(cfg.dim, cfg.dim, rng, 0.02),
      ln2: ln(cfg.dim),
      fc1: linear(cfg.dim, Math.floor(cfg.dim * cfg.mlpRatio), rng),
      fc2: linear(Math.floor(cfg.dim * cfg.mlpRatio), cfg.dim, rng, 0.02),
    });
  }
  return {
    cfg,
    nPatch,
    patchDim,
    patchEmbed: linear(patchDim, cfg.dim, rng),
    cls: (() => {
      const a = new Float32Array(cfg.dim);
      for (let i = 0; i < a.length; i++) a[i] = rng.normal(0, 0.02);
      return a;
    })(),
    dCls: zeros(cfg.dim),
    pos: (() => {
      const a = new Float32Array((1 + nPatch) * cfg.dim);
      for (let i = 0; i < a.length; i++) a[i] = rng.normal(0, 0.02);
      return a;
    })(),
    dPos: zeros((1 + nPatch) * cfg.dim),
    blocks,
    lnF: ln(cfg.dim),
    head: linear(cfg.dim, cfg.nClass, rng, 0.02),
  };
}

export function parameterCount(m: VitModel): number {
  let n = m.patchEmbed.w.length + m.patchEmbed.b.length + m.cls.length + m.pos.length;
  n += m.lnF.g.length + m.lnF.b.length + m.head.w.length + m.head.b.length;
  for (const b of m.blocks) {
    n += b.ln1.g.length + b.ln1.b.length + b.ln2.g.length + b.ln2.b.length;
    n += b.qkv.w.length + b.qkv.b.length + b.proj.w.length + b.proj.b.length;
    n += b.fc1.w.length + b.fc1.b.length + b.fc2.w.length + b.fc2.b.length;
  }
  return n;
}

function zeroGrads(m: VitModel): void {
  m.patchEmbed.dw.fill(0);
  m.patchEmbed.db.fill(0);
  m.dCls.fill(0);
  m.dPos.fill(0);
  m.lnF.dg.fill(0);
  m.lnF.db.fill(0);
  m.head.dw.fill(0);
  m.head.db.fill(0);
  for (const b of m.blocks) {
    b.ln1.dg.fill(0);
    b.ln1.db.fill(0);
    b.ln2.dg.fill(0);
    b.ln2.db.fill(0);
    b.qkv.dw.fill(0);
    b.qkv.db.fill(0);
    b.proj.dw.fill(0);
    b.proj.db.fill(0);
    b.fc1.dw.fill(0);
    b.fc1.db.fill(0);
    b.fc2.dw.fill(0);
    b.fc2.db.fill(0);
  }
}

interface TokenCache {
  x: Float32Array;
  lnOut: Float32Array;
  mean: number;
  invStd: number;
}

interface AttnCache {
  qkv: Float32Array[]; // per token, 3*dim
  weights: Float32Array[]; // per head, T×T
  ctx: Float32Array[]; // per token, dim (pre-proj)
  projIn: Float32Array[];
}

interface MlpCache {
  lnOut: Float32Array;
  mean: number;
  invStd: number;
  h: Float32Array;
  hPre: Float32Array;
}

interface BlockCache {
  xIn: Float32Array[];
  attnTok: TokenCache[];
  attn: AttnCache;
  residual1: Float32Array[];
  mlpTok: MlpCache[];
  residual2: Float32Array[];
}

function linForward(L: Linear, x: Float32Array): Float32Array {
  const y = zeros(L.out);
  matvec(L.w, x, L.out, L.in, y);
  for (let i = 0; i < L.out; i++) y[i]! += L.b[i]!;
  return y;
}

function linBackward(L: Linear, x: Float32Array, dy: Float32Array, dx: Float32Array): void {
  outerAdd(dy, x, L.dw, L.out, L.in);
  for (let i = 0; i < L.out; i++) L.db[i]! += dy[i]!;
  matvecTAdd(L.w, dy, L.out, L.in, dx);
}

export function forward(
  m: VitModel,
  sample: Sample,
  train = false,
): ForwardResult & {
  caches?: BlockCache[];
  embed?: Float32Array[];
  clsOut?: { y: Float32Array; mean: number; invStd: number; x: Float32Array };
} {
  const { cfg } = m;
  const patches = extractPatches(sample.pixels, cfg.imgSize, cfg.patch);
  const T = 1 + patches.length;
  const tokens: Float32Array[] = [];
  // CLS
  const clsTok = clone(m.cls);
  for (let d = 0; d < cfg.dim; d++) clsTok[d]! += m.pos[d]!;
  tokens.push(clsTok);
  for (let i = 0; i < patches.length; i++) {
    const e = linForward(m.patchEmbed, patches[i]!);
    for (let d = 0; d < cfg.dim; d++) e[d]! += m.pos[(i + 1) * cfg.dim + d]!;
    tokens.push(e);
  }
  const embed = tokens.map(clone);
  const caches: BlockCache[] = [];
  let x = tokens;

  for (const block of m.blocks) {
    const xIn = x.map(clone);
    const attnTok: TokenCache[] = [];
    const lnTokens: Float32Array[] = [];
    for (let t = 0; t < T; t++) {
      const { y, mean, invStd } = layerNorm(x[t]!, block.ln1.g, block.ln1.b);
      attnTok.push({ x: x[t]!, lnOut: y, mean, invStd });
      lnTokens.push(y);
    }
    const headDim = cfg.dim / cfg.heads;
    const qkv: Float32Array[] = lnTokens.map((t) => linForward(block.qkv, t));
    const weights: Float32Array[] = [];
    const ctx: Float32Array[] = Array.from({ length: T }, () => zeros(cfg.dim));
    for (let h = 0; h < cfg.heads; h++) {
      const attn = new Float32Array(T * T);
      const qs: Float32Array[] = [];
      const ks: Float32Array[] = [];
      const vs: Float32Array[] = [];
      for (let t = 0; t < T; t++) {
        const row = qkv[t]!;
        qs.push(row.subarray(h * headDim, (h + 1) * headDim));
        ks.push(row.subarray(cfg.dim + h * headDim, cfg.dim + (h + 1) * headDim));
        vs.push(row.subarray(2 * cfg.dim + h * headDim, 2 * cfg.dim + (h + 1) * headDim));
      }
      const scale = 1 / Math.sqrt(headDim);
      for (let qi = 0; qi < T; qi++) {
        const logits = new Float32Array(T);
        for (let kj = 0; kj < T; kj++) {
          let s = 0;
          for (let d = 0; d < headDim; d++) s += qs[qi]![d]! * ks[kj]![d]!;
          logits[kj] = s * scale;
        }
        softmaxInPlace(logits);
        for (let kj = 0; kj < T; kj++) attn[qi * T + kj] = logits[kj]!;
        for (let d = 0; d < headDim; d++) {
          let s = 0;
          for (let kj = 0; kj < T; kj++) s += logits[kj]! * vs[kj]![d]!;
          ctx[qi]![h * headDim + d] = s;
        }
      }
      weights.push(attn);
    }
    const projIn = ctx.map(clone);
    const attnOut = ctx.map((c) => linForward(block.proj, c));
    const residual1: Float32Array[] = [];
    for (let t = 0; t < T; t++) {
      const r = clone(xIn[t]!);
      for (let d = 0; d < cfg.dim; d++) r[d]! += attnOut[t]![d]!;
      residual1.push(r);
    }
    const mlpTok: MlpCache[] = [];
    const residual2: Float32Array[] = [];
    for (let t = 0; t < T; t++) {
      const { y, mean, invStd } = layerNorm(residual1[t]!, block.ln2.g, block.ln2.b);
      const hPre = linForward(block.fc1, y);
      const h = new Float32Array(hPre.length);
      for (let i = 0; i < h.length; i++) h[i] = gelu(hPre[i]!);
      const out = linForward(block.fc2, h);
      const r2 = clone(residual1[t]!);
      for (let d = 0; d < cfg.dim; d++) r2[d]! += out[d]!;
      mlpTok.push({ lnOut: y, mean, invStd, h, hPre });
      residual2.push(r2);
    }
    caches.push({
      xIn,
      attnTok,
      attn: { qkv, weights, ctx: projIn, projIn },
      residual1,
      mlpTok,
      residual2,
    });
    x = residual2;
  }

  const clsX = x[0]!;
  const clsNorm = layerNorm(clsX, m.lnF.g, m.lnF.b);
  const logits = linForward(m.head, clsNorm.y);
  const probs = clone(logits);
  softmaxInPlace(probs);
  const y = sample.label;
  const loss = -Math.log(Math.max(probs[y]!, 1e-12));

  const attnTraces: AttnTrace[] = caches.map((c) => ({ weights: c.attn.weights }));
  const result: ForwardResult & {
    caches?: BlockCache[];
    embed?: Float32Array[];
    clsOut?: { y: Float32Array; mean: number; invStd: number; x: Float32Array };
  } = {
    logits,
    probs,
    loss,
    attn: attnTraces,
    patches,
    tokens: embed,
  };
  if (train) {
    result.caches = caches;
    result.embed = embed;
    result.clsOut = { y: clsNorm.y, mean: clsNorm.mean, invStd: clsNorm.invStd, x: clsX };
  }
  return result;
}

export function backward(m: VitModel, sample: Sample, fr: ReturnType<typeof forward>): void {
  if (!fr.caches || !fr.clsOut || !fr.embed) throw new Error("forward must be called with train=true");
  zeroGrads(m);
  const { cfg } = m;
  const T = 1 + fr.patches.length;
  const y = sample.label;
  const dLogits = clone(fr.probs);
  dLogits[y]! -= 1; // softmax + NLL

  const dClsNorm = zeros(cfg.dim);
  linBackward(m.head, fr.clsOut.y, dLogits, dClsNorm);
  const dClsX = zeros(cfg.dim);
  layerNormBackward(
    dClsNorm,
    fr.clsOut.x,
    m.lnF.g,
    fr.clsOut.mean,
    fr.clsOut.invStd,
    m.lnF.dg,
    m.lnF.db,
    dClsX,
  );

  // gradients w.r.t. each token at last residual
  let dx = Array.from({ length: T }, () => zeros(cfg.dim));
  dx[0] = dClsX;

  for (let bi = m.blocks.length - 1; bi >= 0; bi--) {
    const block = m.blocks[bi]!;
    const cache = fr.caches[bi]!;
    // MLP residual
    const dRes1 = dx.map(clone);
    for (let t = 0; t < T; t++) {
      const mc = cache.mlpTok[t]!;
      const dOut = clone(dx[t]!); // grad through residual add into MLP out
      const dH = zeros(mc.h.length);
      linBackward(block.fc2, mc.h, dOut, dH);
      const dHPre = zeros(mc.hPre.length);
      for (let i = 0; i < dH.length; i++) dHPre[i] = dH[i]! * geluGrad(mc.hPre[i]!);
      const dLn = zeros(cfg.dim);
      linBackward(block.fc1, mc.lnOut, dHPre, dLn);
      layerNormBackward(
        dLn,
        cache.residual1[t]!,
        block.ln2.g,
        mc.mean,
        mc.invStd,
        block.ln2.dg,
        block.ln2.db,
        dRes1[t]!,
      );
    }
    // Attention residual
    const dXIn = dRes1.map(clone);
    const dCtx = Array.from({ length: T }, () => zeros(cfg.dim));
    for (let t = 0; t < T; t++) {
      const dAttnOut = clone(dRes1[t]!);
      linBackward(block.proj, cache.attn.projIn[t]!, dAttnOut, dCtx[t]!);
    }
    const headDim = cfg.dim / cfg.heads;
    const dQkv = Array.from({ length: T }, () => zeros(3 * cfg.dim));
    for (let h = 0; h < cfg.heads; h++) {
      const attn = cache.attn.weights[h]!;
      const qs: Float32Array[] = [];
      const ks: Float32Array[] = [];
      const vs: Float32Array[] = [];
      for (let t = 0; t < T; t++) {
        const row = cache.attn.qkv[t]!;
        qs.push(row.subarray(h * headDim, (h + 1) * headDim));
        ks.push(row.subarray(cfg.dim + h * headDim, cfg.dim + (h + 1) * headDim));
        vs.push(row.subarray(2 * cfg.dim + h * headDim, 2 * cfg.dim + (h + 1) * headDim));
      }
      const dV = Array.from({ length: T }, () => zeros(headDim));
      const dAttn = new Float32Array(T * T);
      for (let qi = 0; qi < T; qi++) {
        for (let d = 0; d < headDim; d++) {
          const g = dCtx[qi]![h * headDim + d]!;
          for (let kj = 0; kj < T; kj++) {
            dV[kj]![d]! += attn[qi * T + kj]! * g;
            dAttn[qi * T + kj]! += g * vs[kj]![d]!;
          }
        }
      }
      // softmax backward per row
      const dLogitsA = new Float32Array(T * T);
      for (let qi = 0; qi < T; qi++) {
        const row = attn.subarray(qi * T, (qi + 1) * T);
        let dot = 0;
        for (let kj = 0; kj < T; kj++) dot += dAttn[qi * T + kj]! * row[kj]!;
        for (let kj = 0; kj < T; kj++) dLogitsA[qi * T + kj] = row[kj]! * (dAttn[qi * T + kj]! - dot);
      }
      const scale = 1 / Math.sqrt(headDim);
      const dQ = Array.from({ length: T }, () => zeros(headDim));
      const dK = Array.from({ length: T }, () => zeros(headDim));
      for (let qi = 0; qi < T; qi++) {
        for (let kj = 0; kj < T; kj++) {
          const g = dLogitsA[qi * T + kj]! * scale;
          for (let d = 0; d < headDim; d++) {
            dQ[qi]![d]! += g * ks[kj]![d]!;
            dK[kj]![d]! += g * qs[qi]![d]!;
          }
        }
      }
      for (let t = 0; t < T; t++) {
        for (let d = 0; d < headDim; d++) {
          dQkv[t]![h * headDim + d]! += dQ[t]![d]!;
          dQkv[t]![cfg.dim + h * headDim + d]! += dK[t]![d]!;
          dQkv[t]![2 * cfg.dim + h * headDim + d]! += dV[t]![d]!;
        }
      }
    }
    for (let t = 0; t < T; t++) {
      const dLn = zeros(cfg.dim);
      linBackward(block.qkv, cache.attnTok[t]!.lnOut, dQkv[t]!, dLn);
      layerNormBackward(
        dLn,
        cache.xIn[t]!,
        block.ln1.g,
        cache.attnTok[t]!.mean,
        cache.attnTok[t]!.invStd,
        block.ln1.dg,
        block.ln1.db,
        dXIn[t]!,
      );
    }
    dx = dXIn;
  }

  // embeddings + pos + patch embed
  for (let d = 0; d < cfg.dim; d++) {
    m.dCls[d]! += dx[0]![d]!;
    m.dPos[d]! += dx[0]![d]!;
  }
  for (let i = 0; i < fr.patches.length; i++) {
    const t = i + 1;
    for (let d = 0; d < cfg.dim; d++) m.dPos[t * cfg.dim + d]! += dx[t]![d]!;
    // patch embed: embed[t] = W @ patch + b + pos; grad w.r.t. pre-pos is dx[t]
    // Need grad before adding pos — dx[t] is that.
    // Reconstruct pre-pos activation = embed[t] - pos[t]
    const pre = clone(fr.embed[t]!);
    for (let d = 0; d < cfg.dim; d++) pre[d]! -= m.pos[t * cfg.dim + d]!;
    // Actually linBackward needs input patch, not pre. dw/db from dy=dx[t], x=patch
    linBackward(m.patchEmbed, fr.patches[i]!, dx[t]!, zeros(m.patchDim));
  }
}

export function adamWStep(
  m: VitModel,
  state: Map<Float32Array, { m: Float32Array; v: Float32Array }>,
  lr: number,
  wd: number,
  beta1: number,
  beta2: number,
  eps: number,
  step: number,
  clip = 1.0,
): number {
  const params: { p: Float32Array; g: Float32Array }[] = [
    { p: m.patchEmbed.w, g: m.patchEmbed.dw },
    { p: m.patchEmbed.b, g: m.patchEmbed.db },
    { p: m.cls, g: m.dCls },
    { p: m.pos, g: m.dPos },
    { p: m.lnF.g, g: m.lnF.dg },
    { p: m.lnF.b, g: m.lnF.db },
    { p: m.head.w, g: m.head.dw },
    { p: m.head.b, g: m.head.db },
  ];
  for (const b of m.blocks) {
    params.push(
      { p: b.ln1.g, g: b.ln1.dg },
      { p: b.ln1.b, g: b.ln1.db },
      { p: b.qkv.w, g: b.qkv.dw },
      { p: b.qkv.b, g: b.qkv.db },
      { p: b.proj.w, g: b.proj.dw },
      { p: b.proj.b, g: b.proj.db },
      { p: b.ln2.g, g: b.ln2.dg },
      { p: b.ln2.b, g: b.ln2.db },
      { p: b.fc1.w, g: b.fc1.dw },
      { p: b.fc1.b, g: b.fc1.db },
      { p: b.fc2.w, g: b.fc2.dw },
      { p: b.fc2.b, g: b.fc2.db },
    );
  }
  let total = 0;
  for (const { g } of params) total += l2Norm(g) ** 2;
  const gn = Math.sqrt(total);
  const scale = gn > clip ? clip / gn : 1;
  const bc1 = 1 - beta1 ** step;
  const bc2 = 1 - beta2 ** step;
  for (const { p, g } of params) {
    let st = state.get(p);
    if (!st) {
      st = { m: zeros(p.length), v: zeros(p.length) };
      state.set(p, st);
    }
    for (let i = 0; i < p.length; i++) {
      const gi = g[i]! * scale;
      st.m[i] = beta1 * st.m[i]! + (1 - beta1) * gi;
      st.v[i] = beta2 * st.v[i]! + (1 - beta2) * gi * gi;
      const mhat = st.m[i]! / bc1;
      const vhat = st.v[i]! / bc2;
      p[i]! -= lr * (mhat / (Math.sqrt(vhat) + eps) + wd * p[i]!);
    }
  }
  return gn;
}

export function predict(
  m: VitModel,
  sample: Sample,
): { label: number; probs: Float32Array; loss: number; attn: AttnTrace[]; patches: Float32Array[] } {
  const fr = forward(m, sample, false);
  return { label: argmax(fr.probs), probs: fr.probs, loss: fr.loss, attn: fr.attn, patches: fr.patches };
}

export function evaluate(m: VitModel, data: Sample[]): { acc: number; loss: number } {
  let correct = 0;
  let loss = 0;
  for (const s of data) {
    const p = predict(m, s);
    if (p.label === s.label) correct++;
    loss += p.loss;
  }
  return { acc: correct / data.length, loss: loss / data.length };
}

export function serialize(m: VitModel): object {
  return {
    cfg: m.cfg,
    patchEmbed: { w: [...m.patchEmbed.w], b: [...m.patchEmbed.b] },
    cls: [...m.cls],
    pos: [...m.pos],
    lnF: { g: [...m.lnF.g], b: [...m.lnF.b] },
    head: { w: [...m.head.w], b: [...m.head.b] },
    blocks: m.blocks.map((b) => ({
      ln1: { g: [...b.ln1.g], b: [...b.ln1.b] },
      qkv: { w: [...b.qkv.w], b: [...b.qkv.b] },
      proj: { w: [...b.proj.w], b: [...b.proj.b] },
      ln2: { g: [...b.ln2.g], b: [...b.ln2.b] },
      fc1: { w: [...b.fc1.w], b: [...b.fc1.b] },
      fc2: { w: [...b.fc2.w], b: [...b.fc2.b] },
    })),
  };
}

export function loadWeights(m: VitModel, data: object): void {
  const d = data as {
    patchEmbed: { w: number[]; b: number[] };
    cls: number[];
    pos: number[];
    lnF: { g: number[]; b: number[] };
    head: { w: number[]; b: number[] };
    blocks: {
      ln1: { g: number[]; b: number[] };
      qkv: { w: number[]; b: number[] };
      proj: { w: number[]; b: number[] };
      ln2: { g: number[]; b: number[] };
      fc1: { w: number[]; b: number[] };
      fc2: { w: number[]; b: number[] };
    }[];
  };
  m.patchEmbed.w.set(d.patchEmbed.w);
  m.patchEmbed.b.set(d.patchEmbed.b);
  m.cls.set(d.cls);
  m.pos.set(d.pos);
  m.lnF.g.set(d.lnF.g);
  m.lnF.b.set(d.lnF.b);
  m.head.w.set(d.head.w);
  m.head.b.set(d.head.b);
  for (let i = 0; i < m.blocks.length; i++) {
    const b = m.blocks[i]!;
    const s = d.blocks[i]!;
    b.ln1.g.set(s.ln1.g);
    b.ln1.b.set(s.ln1.b);
    b.qkv.w.set(s.qkv.w);
    b.qkv.b.set(s.qkv.b);
    b.proj.w.set(s.proj.w);
    b.proj.b.set(s.proj.b);
    b.ln2.g.set(s.ln2.g);
    b.ln2.b.set(s.ln2.b);
    b.fc1.w.set(s.fc1.w);
    b.fc1.b.set(s.fc1.b);
    b.fc2.w.set(s.fc2.w);
    b.fc2.b.set(s.fc2.b);
  }
}
