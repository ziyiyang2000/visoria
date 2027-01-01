<div align="center">

# VISORIA

### Vision Transformer Lab

[![CI](https://github.com/ziyiyang2000/visoria/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyiyang2000/visoria/actions/workflows/ci.yml)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-success)
![License](https://img.shields.io/badge/license-MIT-green)

[中文说明](README_zh.md) · **[Open the lab →](https://ziyiyang2000.github.io/visoria/)**

**Train and inspect a tiny Vision Transformer entirely in the browser.** Visoria generates a synthetic 16×16 shape dataset (circle, square, cross, stripe), patches the image, runs a from-scratch ViT with multi-head self-attention, and shows patch grids, CLS→patch attention maps, class probabilities and live training curves.

</div>

![Visoria lab](docs/inspect.png)

> Visoria is a **teaching-scale** computer-vision demo: roughly 20k–40k parameters, 16×16 synthetic RGB images, 2 transformer blocks. It uses the same ViT ideas as modern vision models, but it is **not** a production ImageNet model.

## Highlights

- **Synthetic shape dataset** — procedurally generated circles, squares, crosses and stripes with colour jitter and noise (no scraped photos).
- **Patch embedding** — non-overlapping 4×4 patches, CLS token, learned positional embeddings.
- **Tiny ViT** — pre-norm blocks, multi-head self-attention, GELU MLP, AdamW with gradient clipping.
- **Attention microscope** — pick a layer and head; see how the CLS token attends over the patch grid.
- **Train in the browser** — continue from shipped pretrained weights, reset to random initialisation, or restore the shipped pretrained weights without reloading the page.
- **Bilingual UI** — English / 中文. Zero runtime dependencies. GitHub Pages via CI.

## Honest limits

- Image size is 16×16; the model cannot recognise real-world photos.
- High accuracy on the synthetic test set does not transfer to natural images.
- The backward pass is hand-written for clarity, not GPU throughput.

## Develop

```bash
npm ci
npm test
npm run train:weights
npm run dev
```
