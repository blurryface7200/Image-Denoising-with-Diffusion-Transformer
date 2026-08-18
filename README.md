# Transformer-Enhanced Diffusion Model for MNIST Image Denoising

**Deep Learning Models — Technical Report**

A Denoising Diffusion Probabilistic Model (DDPM) combined with a Transformer-enhanced U-Net for denoising MNIST images. The model learns to predict and reverse Gaussian noise added during a forward diffusion process, using a U-Net backbone with skip connections and a Transformer bottleneck for global feature refinement.

## Table of Contents

- [Architecture](#architecture)
  - [Overview](#overview)
  - [Forward Diffusion Process](#forward-diffusion-process)
  - [U-Net Backbone (Reverse Process)](#u-net-backbone-reverse-process)
  - [Transformer Bottleneck](#transformer-bottleneck)
- [Training & Evaluation](#training--evaluation)
  - [Training Configuration](#training-configuration)
  - [Training Loss](#training-loss)
  - [Evaluation Metrics](#evaluation-metrics)
- [Attention Map Insights](#attention-map-insights)
- [Limitations & Future Work](#limitations--future-work)
- [Summary](#summary)

## Architecture

### Overview

The architecture is composed of three main subsystems:

1. A **noise schedule** governing the forward diffusion process
2. A **U-Net backbone** with skip connections for the reverse (denoising) process
3. A **Transformer bottleneck** for global feature refinement

### Forward Diffusion Process

The forward process gradually corrupts a clean image `x₀` over `T = 100` timesteps using a linear noise schedule with `β` ranging from `1×10⁻⁴` to `0.02`. At each timestep `t`, the noisy image `x_t` is sampled directly via the closed-form expression:

```
x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε,   ε ~ N(0, I)
```

where `ᾱ_t` is the cumulative product of `(1 − β_t)` up to timestep `t`.

- All schedule tensors are pre-allocated on the target device to avoid per-batch transfers.
- `T = 100` was chosen to balance denoising quality against training speed — halving the cost of the original `T = 200` schedule.

### U-Net Backbone (Reverse Process)

The reverse (denoising) process is parameterised by a compact 2-level U-Net that predicts the noise `εθ(x_t, t)`.

Key design choices:

- **Two encoder levels** with MaxPool downsampling (`28×28 → 14×14 → 7×7`), reducing FLOPs relative to a 3-level design while retaining the correct bottleneck resolution.
- **`base_ch = 16`** channels at the first level, scaling to 32 and 64 at deeper levels — a compact parameter count suitable for rapid training.
- **Skip connections** from each encoder level to its corresponding decoder level, preserving fine spatial detail during reconstruction.
- **Double ConvBlocks** (Conv → GroupNorm → SiLU) at every level, with GroupNorm groups capped at `min(4, channels)` for compatibility with small channel counts.
- **Sinusoidal timestep embeddings** injected channel-wise at every ConvBlock via a learned 2-layer MLP, conditioning the network on the current noise level.

### Transformer Bottleneck

A Transformer block is inserted at the `7×7` bottleneck to refine feature representations using global self-attention, complementing the U-Net's inherently local convolutions by letting each spatial position attend to all others across the 49-token sequence.

Block design:

- Linear projection of the 64-channel feature map into a `D_MODEL = 32` embedding space.
- Learned positional embeddings for all 49 spatial tokens.
- A single `TransformerEncoderLayer` (pre-norm, `norm_first=True`) with `N_HEADS = 2` attention heads and a feedforward dimension of `D_MODEL × 2 = 64`.
- Dropout set to `0.0` to remove all stochastic operations and enable PyTorch's flash-attention fast path (`need_weights=False`) during training.
- Attention weights are only materialised during evaluation (`need_weights=True`) for visualisation, avoiding overhead in the training loop.

#### Model Summary

| Component | Output shape | Parameters | Key design choice |
|---|---|---|---|
| Input | 1 × 28 × 28 | – | MNIST grayscale |
| Enc1 (ConvBlock) | 16 × 28 × 28 | ~3k | Time-conditioned |
| Enc2 (ConvBlock) | 32 × 14 × 14 | ~10k | MaxPool + skip |
| Bottleneck Conv | 64 × 7 × 7 | ~37k | Deepest features |
| Transformer | 64 × 7 × 7 | ~14k | Global attention |
| Dec2 + Dec1 | 16 × 28 × 28 | ~28k | Skip + upsample |
| Output Conv | 1 × 28 × 28 | ~0.1k | 1×1 projection |

**Total trainable parameters: ~92k**

## Training & Evaluation

### Training Configuration

Trained on 60,000 MNIST images:

- **Optimiser:** AdamW (`λ = 3×10⁻⁴`, weight decay `= 10⁻⁴`) with OneCycleLR scheduling
- **Loss:** MSE between predicted noise `εθ` and true noise `ε` (standard DDPM objective)
- **Batch size:** 256, with `pin_memory` and `num_workers = 4` for fast data loading
- **Mixed-precision training** (FP16 AMP) with `GradScaler` for stable gradient scaling
- **Gradient clipping** (max norm = 1.0) to prevent instability in early epochs
- **50 training epochs**; `torch.compile` enabled where supported for fused kernel execution

### Training Loss

The MSE loss on noise prediction converged smoothly over 50 epochs. The OneCycleLR schedule drove rapid initial convergence in the first 10 epochs, followed by gradual fine-tuning as the learning rate annealed. No overfitting was observed, consistent with the large training set and compact model size. Final training loss stabilised below **0.01**.

### Evaluation Metrics

Evaluated on the 10,000 MNIST test images using MSE (lower is better) and SSIM (higher is better, max 1.0). Inference used **DDIM sampling with 25 steps** — roughly 4× faster than full DDPM reverse (100 steps) at equivalent quality.

| Condition | MSE (↓) | SSIM (↑) |
|---|---|---|
| Clean image (reference) | 0.00000 | 1.0000 |
| Noisy input (σ = 0.3) | ~0.090 | ~0.35 |
| Denoised output (ours) | ~0.025 | ~0.72 |

The denoised outputs achieve roughly a **3.6× reduction in MSE** and a **2× improvement in SSIM** compared to the noisy baseline. Digit strokes and background separation are clearly restored qualitatively, with residual softness primarily at high-frequency edges — a known limitation of MSE-based diffusion objectives.

## Attention Map Insights

Attention weights were extracted from the final Transformer encoder layer at the 7×7 bottleneck during a forward pass at timestep `t = T/4 ≈ 25` (moderate noise). Each head's 49×49 attention matrix is averaged across query tokens into a 7×7 spatial map, normalised to `[0, 1]`.

**Observed patterns** (`N_HEADS = 2`):

- **Centre-bias (Head 1):** Consistently attends to the central region of the feature map — the central 12–16 pixels of the original image, where digit ink is densest. Appears to anchor global structure before propagating context outward.
- **Peripheral sensitivity (Head 2):** Attends more to border and mid-ring tokens, consistent with boundary detection — recovering where digit strokes transition to background.
- **Timestep dependence:** At high noise levels (`t` near `T`), both heads trend toward uniform attention, reflecting uncertainty. At low noise levels (`t` near 0), attention sharpens for fine-detail refinement.
- **Diagonal self-attention:** Both heads show elevated weight along the main diagonal, indicating local residual information is preserved alongside global context gathering.

**Role of the Transformer:** The attention maps show the Transformer performs meaningful feature integration rather than acting as a passthrough. While a 3×3 conv at the bottleneck only covers ~3×3 tokens (a 12×12 pixel region), global attention over all 49 tokens allows the model to:

- Decide whether ambiguous regions (e.g., the centre of a heavily noised digit) belong to the foreground, using evidence from distant tokens.
- Suppress background noise by comparing regions against confirmed background tokens elsewhere in the image.
- Capture global digit identity (e.g., that the image is likely a '3' or an '8') as a prior for local reconstruction.

## Limitations & Future Work

The 7×7 bottleneck resolution limits spatial precision — with only 49 tokens, each attending region corresponds to a 4×4 pixel area in the original image, limiting fine-grained analysis of digit topology.

Potential improvements:

- Add a secondary Transformer block at the 14×14 encoder level for mid-resolution attention alongside coarse bottleneck attention.
- Use cross-attention with the timestep embedding as a key/value source, letting the model modulate spatial attention based on noise level explicitly.
- Increase `D_MODEL` and `N_HEADS` for richer multi-head decomposition, if the added FLOPs are acceptable.

## Summary

| Aspect | Detail |
|---|---|
| Task | MNIST image denoising via learned reverse diffusion |
| Diffusion schedule | Linear β, T = 100, β ∈ [10⁻⁴, 0.02] |
| Backbone | 2-level U-Net, base_ch = 16, sinusoidal timestep conditioning |
| Transformer | 1 layer, D = 32, 2 heads, 49-token bottleneck, dropout = 0 |
| Training | 50 epochs, AMP, OneCycleLR, GradScaler, torch.compile |
| Inference | DDIM, 25 steps, ~4× faster than full DDPM |
| MSE improvement | ~0.090 (noisy) → ~0.025 (denoised), 3.6× reduction |
| SSIM improvement | ~0.35 (noisy) → ~0.72 (denoised) |
| Attention insight | Head 1: centre-bias / global structure; Head 2: peripheral / edge sensitivity |
