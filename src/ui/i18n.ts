export type Lang = "en" | "zh";

const dict = {
  en: {
    tagline: "Vision Transformer Lab",
    tabInspect: "Inspect",
    tabTrain: "Train",
    tabGallery: "Gallery",
    sample: "Sample image",
    next: "Next sample",
    run: "Run ViT",
    patches: "Patches",
    layer: "Layer",
    head: "Head",
    attn: "Attention (CLS → patches)",
    trainTitle: "Continue training",
    trainHint:
      "Teaching-scale ViT on synthetic 16×16 shapes. Pretrained weights load by default; press Train to keep fitting.",
    steps: "Steps",
    lr: "Learning rate",
    train: "Train",
    reset: "Reset random",
    restore: "Restore pretrained",
    curves: "Loss & accuracy",
    galleryTitle: "Test gallery",
    galleryHint: "Predictions on held-out synthetic shapes (circle, square, cross, stripe).",
    refresh: "Refresh",
  },
  zh: {
    tagline: "视觉 Transformer 实验室",
    tabInspect: "观察",
    tabTrain: "训练",
    tabGallery: "画廊",
    sample: "样本图像",
    next: "下一个样本",
    run: "运行 ViT",
    patches: "图像块",
    layer: "层",
    head: "注意力头",
    attn: "注意力（CLS → 图像块）",
    trainTitle: "继续训练",
    trainHint: "教学规模的 ViT，数据为合成 16×16 形状。默认加载预训练权重；点击训练可继续拟合。",
    steps: "步数",
    lr: "学习率",
    train: "训练",
    reset: "随机重置",
    restore: "恢复预训练权重",
    curves: "损失与准确率",
    galleryTitle: "测试画廊",
    galleryHint: "在留出合成形状上的预测（圆、方、十字、条纹）。",
    refresh: "刷新",
  },
} as const;

export type Key = keyof typeof dict.en;

let lang: Lang = "en";

export function t(key: Key): string {
  return dict[lang][key];
}

export function applyLang(next: Lang): void {
  lang = next;
  document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n as Key;
    if (key && dict[lang][key]) el.textContent = dict[lang][key];
  });
  const btn = document.getElementById("lang");
  if (btn) btn.textContent = lang === "en" ? "中文" : "EN";
}

export function currentLang(): Lang {
  return lang;
}
