import "./style.css";
import { CLASSES, makeDataset, trainingSampleIndex, type Sample } from "./data/shapes";
import {
  adamWStep,
  createVit,
  evaluate,
  forward,
  backward,
  loadWeights,
  parameterCount,
  predict,
  type VitModel,
} from "./nn/vit";
import { applyLang, currentLang } from "./ui/i18n";
import { drawAttn, drawCurves, drawPatches, drawSample, renderProbs } from "./ui/draw";
import weights from "./nn/weights.json";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const CFG = { imgSize: 16, patch: 4, dim: 32, depth: 2, heads: 4, mlpRatio: 2, nClass: 4 };
const dataset = makeDataset(16, 200, 100, 7);
const state = {
  model: createVit(CFG, 7) as VitModel,
  sampleIdx: 0,
  sample: dataset.test[0] as Sample,
  lastAttn: null as Float32Array[][] | null,
  adam: new Map<Float32Array, { m: Float32Array; v: Float32Array }>(),
  step: 0,
  lossHist: [] as number[],
  accHist: [] as number[],
  training: false,
};

function showTab(name: string) {
  document
    .querySelectorAll<HTMLElement>(".tab")
    .forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  for (const v of ["inspect", "train", "gallery"]) $("view-" + v).classList.toggle("hidden", v !== name);
}
document.querySelectorAll<HTMLElement>(".tab").forEach((b) => (b.onclick = () => showTab(b.dataset.tab!)));

function bindSlider(id: string, outId: string, fmt: (n: number) => string) {
  const el = $<HTMLInputElement>(id);
  const out = $<HTMLOutputElement>(outId);
  const sync = () => (out.textContent = fmt(Number(el.value)));
  el.addEventListener("input", sync);
  sync();
  return el;
}
const layerEl = bindSlider("layer", "layer-val", String);
const headEl = bindSlider("head", "head-val", String);
const stepsEl = bindSlider("steps", "steps-val", String);
const lrEl = bindSlider("lr", "lr-val", (n) => n.toFixed(3));
const setStatus = (s: string) => ($("status").textContent = s);

function loadPretrained() {
  loadWeights(state.model, weights as never);
  state.adam = new Map();
  state.step = 0;
  const te = evaluate(state.model, dataset.test);
  $("param-count").textContent =
    "params=" +
    parameterCount(state.model) +
    " · test acc=" +
    (te.acc * 100).toFixed(1) +
    "% · test loss=" +
    te.loss.toFixed(3);
  $("train-stats").textContent = "pretrained · test acc " + (te.acc * 100).toFixed(1) + "%";
}
function paintSample() {
  drawSample($<HTMLCanvasElement>("img"), state.sample);
}
function paintAttn() {
  if (!state.lastAttn) return;
  const w = state.lastAttn[Number(layerEl.value)]?.[Number(headEl.value)];
  if (!w) return;
  drawAttn($<HTMLCanvasElement>("attn"), w, 1 + (CFG.imgSize / CFG.patch) ** 2, 0);
}
function runForward() {
  const fr = predict(state.model, state.sample);
  state.lastAttn = fr.attn.map((a) => a.weights);
  drawPatches($<HTMLCanvasElement>("patches"), fr.patches, CFG.patch, CFG.imgSize / CFG.patch);
  paintAttn();
  renderProbs($("prob-bars"), fr.probs, fr.label, state.sample.label);
  const ok = fr.label === state.sample.label;
  $("pred-label").textContent =
    "pred=" + CLASSES[fr.label] + " · truth=" + CLASSES[state.sample.label] + " · " + (ok ? "OK" : "miss");
  setStatus(ok ? "correct" : "miss");
}
function nextSample() {
  state.sampleIdx = (state.sampleIdx + 1) % dataset.test.length;
  state.sample = dataset.test[state.sampleIdx]!;
  paintSample();
  runForward();
}
// Incremented on reset so a training run that is waiting to resume stops
// instead of continuing to train the newly initialised model.
let trainRun = 0;

async function trainMore() {
  if (state.training) return;
  state.training = true;
  const run = trainRun;
  const steps = Number(stepsEl.value);
  const lr = Number(lrEl.value);
  setStatus("training...");
  for (let i = 0; i < steps; i++) {
    const s = dataset.train[trainingSampleIndex(state.step, dataset.train.length)]!;
    const fr = forward(state.model, s, true);
    backward(state.model, s, fr);
    state.step += 1;
    adamWStep(state.model, state.adam, lr, 0.02, 0.9, 0.999, 1e-8, state.step, 1);
    if (i % 10 === 9 || i === steps - 1) {
      // Use the full test set so the curve matches the test accuracy shown elsewhere.
      const te = evaluate(state.model, dataset.test);
      state.lossHist.push(te.loss);
      state.accHist.push(te.acc);
      drawCurves($<HTMLCanvasElement>("curves"), state.lossHist, state.accHist);
      $("train-stats").textContent =
        "step " + state.step + " · acc " + (te.acc * 100).toFixed(1) + "% · loss " + te.loss.toFixed(3);
      await new Promise((r) => setTimeout(r, 0));
      if (run !== trainRun) return;
    }
  }
  const te = evaluate(state.model, dataset.test);
  $("param-count").textContent =
    "params=" +
    parameterCount(state.model) +
    " · test acc=" +
    (te.acc * 100).toFixed(1) +
    "% · test loss=" +
    te.loss.toFixed(3);
  runForward();
  refreshGallery();
  setStatus("ready");
  state.training = false;
}
function resetRandom() {
  const wasTraining = state.training;
  trainRun += 1;
  state.training = false;
  state.model = createVit(CFG, (Math.random() * 1e9) | 0);
  state.adam = new Map();
  state.step = 0;
  state.lossHist = [];
  state.accHist = [];
  drawCurves($<HTMLCanvasElement>("curves"), [], []);
  const te = evaluate(state.model, dataset.test);
  $("train-stats").textContent = "random init · test acc " + (te.acc * 100).toFixed(1) + "%";
  $("param-count").textContent =
    "params=" + parameterCount(state.model) + " · test acc=" + (te.acc * 100).toFixed(1) + "%";
  runForward();
  refreshGallery();
  if (wasTraining) setStatus("ready");
}
function refreshGallery() {
  const root = $("gallery");
  root.innerHTML = "";
  for (let i = 0; i < 16; i++) {
    const s = dataset.test[i]!;
    const p = predict(state.model, s);
    const item = document.createElement("div");
    item.className = "gallery-item";
    const c = document.createElement("canvas");
    c.width = 64;
    c.height = 64;
    drawSample(c, s);
    const cap = document.createElement("div");
    const ok = p.label === s.label;
    cap.className = ok ? "ok" : "bad";
    cap.textContent = CLASSES[p.label] + " (" + Math.round(p.probs[p.label]! * 100) + "%)";
    item.append(c, cap);
    root.appendChild(item);
  }
}
$("next-sample").onclick = nextSample;
$("run-forward").onclick = runForward;
$("train-btn").onclick = () => void trainMore();
$("reset-btn").onclick = resetRandom;
$("restore-btn").onclick = () => {
  // Stop any running training loop before replacing the model weights.
  trainRun += 1;
  state.training = false;
  state.lossHist = [];
  state.accHist = [];
  drawCurves($<HTMLCanvasElement>("curves"), [], []);
  loadPretrained();
  runForward();
  refreshGallery();
};
$("refresh-gallery").onclick = refreshGallery;
layerEl.oninput = paintAttn;
headEl.oninput = paintAttn;
$("lang").onclick = () => applyLang(currentLang() === "en" ? "zh" : "en");
applyLang("en");
loadPretrained();
paintSample();
runForward();
refreshGallery();
drawCurves($<HTMLCanvasElement>("curves"), state.lossHist, state.accHist);
