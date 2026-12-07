# AttnDelta: Hybrid Polar Complex KDA + Global RNoPE Gated Attention with Block Attention Residuals

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-orange.svg)](requirements.txt)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-AttnDelta--125M-yellow.svg)](https://huggingface.co/AntonDziuin/AttnDelta-125M)

Open-source architecture, Triton kernels, `PolarExpress-NorMuon` optimizer stack, fixed-span paired long-context evaluator, and controlled **5-arm × 3-seed (`15/15` runs)** empirical study of **`AttnDelta`** on FineWeb-Edu (`v1.0.2`):

- **GitHub Repository:** [`https://github.com/antondziuin/AttnDelta`](https://github.com/antondziuin/AttnDelta)
- **Model Weights (`AttnDelta-125M`, 7 pickle-free BF16 `safetensors` checkpoints):** [`https://huggingface.co/AntonDziuin/AttnDelta-125M`](https://huggingface.co/AntonDziuin/AttnDelta-125M)
- **Python Package:** `attndelta` (`pip install -e .`)

### Summary of 3-Seed Findings & Tradeoffs (`15/15` Runs, `15/15` FP32 Cache Parity PASS, `0` QK-Clip Triggers)

1. **Perplexity Ranking (`1K`–`16K`)**: **`AttnDelta`** (`block_attnres_kda`) records the lowest mean perplexity across all 5 tested lengths — **`32.95 ± 0.18`** at `2K` (best single seed `32.768`), **`32.90 ± 0.16`** at `4K` ($2\times$ training length), and **`38.17 ± 1.15`** at `16K` ($8\times$ length). With `n = 3` seeds (`df = 2`), **`2 / 30`** headline paired comparisons survive step-down Holm-Bonferroni correction at $\alpha = 0.05$ (`AttnDelta` vs `E0` at `4K`, $p_{\text{Holm}}=0.0326$; `AttnDelta` vs `mHC` at `8K`, $p_{\text{Holm}}=0.0459$; **`1 / 45`** across all 45 pairwise tests).
2. **Compute & Memory Tradeoff (Important!)**: On parameter-matched hybrids (`132.17M–132.30M`), `AttnDelta` improves `2K` PPL by **`-2.60%`** (`-0.879`, raw $p=0.0133$, $p_{\text{Holm-30}}=0.2785$) over standard-residual `F3`, at the cost of **`+76.7%` peak training VRAM** (`32.94` vs `18.64 GB` 3-seed; measured under `v1.0.x` uncached `DepthAttnRead`, now cached in `v1.0.2`), **`-23.0%` A100 training throughput** (`40.5k` vs `52.6k tok/s`), and **`-24.3%` A100 `B=1` decode** (`27.1` vs `35.8 tok/s`). **`Static 4-HC`** captures **`60.2%`** of that `2K` gain (`-1.56%` PPL, `-0.529`) at only **`+16.5%` VRAM** and **`-0.5%` train throughput**; `AttnDelta`'s lead over `Static 4-HC` is suggestive at `1K–4K` (`raw p = 0.030–0.066`, not surviving Holm) and a tie at `8K`/`16K` ($p = 0.559 / 0.955$). No compute-matched (wider/deeper) `F3` arm has been run yet.
3. **Length Robustness vs. RoPE Collapse**: All four `3:1` polar-CKDA + Global RNoPE arms avoid the severe RoPE extrapolation collapse seen in `E0-Baseline` (`114.85 ± 33.71` at `16K`; `385.069` at `32K` on `seed=44`), holding `38.17–40.42` PPL at `16K` and `39.60` / `39.26` at `32K` (`seed=44`). However, hybrid arms still show measurable degradation past `4K` (**`+16.0%`** `4K -> 16K` and **`+26.1%`** `4K -> 32K` for `AttnDelta`) on concatenated short FineWeb-Edu documents.

---

## Architecture Overview

**`AttnDelta`** (`block_attnres_kda`) combines four sequence-modeling and depth-routing components in a 12-layer (`125M`-class) testbed:

1. **3:1 Hybrid Sequence Mixing (`kda_3to1`) & Hybrid Decode Cache (`75%` KV Reduction):**
   - **9/12 layers — Polar Complex KDA Variant (inspired by KDA / Complex KDA, `arXiv:2510.26692` / `arXiv:2609.24797`):** Strictly positive bounded channel-wise decay $\alpha_t = \exp(-1.2\,\sigma(-\tilde{\alpha}_t)) \in (e^{-1.2}, 1) \approx (0.301, 1.0)$ paired with data-dependent 2D polar complex phase rotations $R(\theta_t)$ where $\theta_t = \pi\tanh(\tilde{\theta}_t) \in (-\pi, \pi)^{d_h/2}$ and Householder reflection gate $\beta_t \in (0, 2)$ (contrasted with `arXiv:2609.24797`'s signed real eigenvalue parameterization $\alpha \in [-1, 1], \beta \in [0, 2]$). Executes via algebraic cumulative-phase gauge reduction into external `fla.ops.kda.chunk_kda`, with Triton WY `64×64` block-recursive inversion and pure-PyTorch CPU fallbacks. These 9 layers maintain an **$O(1)$ fixed-size recurrent state** (`[B, H, d_h, d_h]` + `k=4` conv buffer) during decode.
   - **3/12 layers (indices 3, 7, 11) — Global RNoPE + Qwen Gated Attention:** Position-free (`NoPE`) global causal FlashAttention (`is_causal=True`, zero dense $[T, T]$ mask) with per-head QK-Norm and post-SDPA sigmoid output gating $Y' = Y \odot \sigma(XW_\theta)$. These 3 global layers keep a **linear $O(T)$ KV cache** during decode (`75%` KV-cache reduction overall vs. pure attention, not full-model $O(1)$ memory).
2. **Depth-Wise Block Attention Residuals (`block_attnres`, $N=8$ blocks):**
   Learned depth-wise softmax attention over $N=8$ accumulated block representations while keeping single-stream $O(D)$ residual width during decode. As of `v1.0.2`, `DepthAttnRead` caches unit-RMS keys `unit_rms(b_k)` once when each block closes and contracts against $\gamma_i \odot q_i$, avoiding redundant `[K, B, T, D]` stacking and re-normalization across all 25 reads while keeping 100% `v1.0.x` checkpoint compatibility.
3. **Canon-C Local Context Mixing:** Residual-initialized causal depthwise Conv1d (`k=4`) before SwiGLU FFN with exact rolling decode cache.
4. **Training Stack (`PolarExpress-NorMuon` + Apple CCE + WSD):**
   Minimax-optimal Polar Express orthogonalization (batched by matrix shape) + NorMuon per-row 2nd-moment normalization + Cautious Weight Decay + zero-memory MuonClip QK-Clip (`tau=100.0`, `0` triggers across all `15/15` runs), strict parameter routing (2D hidden matrices $\to$ Muon; embeddings, norms, biases, convs, gates, depth queries $\to$ decoupled Aux AdamW), Apple Cut Cross-Entropy (zero $[B, T, V]$ logit materialization), and WSD `1 - sqrt(prog)` cooldown.

---

## Controlled 5-Arm Ablation Matrix (`125M` Scale, `250M` FineWeb-Edu Tokens, `L_train = 2,048`)

All 5 arms were trained under a **paired same-order data design** across 3 matched random seeds (`42, 43, 44`, `15` total runs) on the identical GPT-2 BPE FineWeb-Edu token stream (`250.1M` tokens, `1,908` steps, effective batch `131,072` tokens/step, `seq_len=2048`) and evaluated with fixed-span validation (`131,072` identical target tokens across `1K, 2K, 4K, 8K, 16K`). All 15 sanitized per-run summaries live in [`results/runs/`](results/runs/), aggregated programmatically in [`results/attndelta_125m_3seed_summary.json`](results/attndelta_125m_3seed_summary.json) and [`results/attndelta_125m_3seed_tables.md`](results/attndelta_125m_3seed_tables.md).

> **Parameter Accounting Note:** The 4 hybrid `3:1` polar-CKDA + Global RNoPE residual-topology arms are matched within **`0.10%`** (`132.17M–132.30M` total / `93.54M–93.67M` non-embedding). The pure-attention `E0-Baseline` has `123.61M` total (`84.97M` non-embedding, `-6.5%` total) because it omits KDA low-rank gates, Qwen output gates, and Canon-C convolutions.

### A. Final 3-Seed Confirmation Table (`seeds = 42, 43, 44`, `15/15` Complete)

| Arm | Residual Topology | Params (M) | `1K` PPL | **`2K` PPL (Train L)** | `4K` PPL | `8K` PPL | **`16K` PPL (8x)** | Cache Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`block_attnres_kda`** | Block-AttnRes (`N=8`) | 132.21 | **34.16 ± 0.18** | **32.95 ± 0.18** | **32.90 ± 0.16** | **34.99 ± 0.48** | **38.17 ± 1.15** | 3/3 PASS |
| `static4hc_kda` | Static 4-HC (`m=4`, `1/m` init) | 132.17 | 34.55 ± 0.25 | 33.30 ± 0.25 | 33.28 ± 0.19 | 35.16 ± 0.06 | 38.20 ± 0.42 | 3/3 PASS |
| `f3_kda_rnope` | Standard (`m=1`) | 132.17 | 35.04 ± 0.33 | 33.83 ± 0.31 | 33.73 ± 0.21 | 36.02 ± 1.16 | 39.55 ± 2.28 | 3/3 PASS |
| `mhc_kda` | Sinkhorn mHC (`m=4`, `diag_init=1.5`*) | 132.30 | 35.21 ± 0.32 | 33.98 ± 0.31 | 33.86 ± 0.23 | 36.39 ± 0.42 | 40.42 ± 1.19 | 3/3 PASS |
| `e0_baseline` | Standard (`m=1`, RoPE) | 123.61 | 35.73 ± 0.10 | 34.53 ± 0.10 | 34.94 ± 0.05 | 39.59 ± 0.30 | 114.85 ± 33.71 | 3/3 PASS |

> **Bonus `32K` (`16×` Training Length) Single-Seed Probe (`n = 1`, `seed = 44`, `4 × 32,768 = 131,072` fixed-span tokens, [`results/bonus_32k_ppl.json`](results/bonus_32k_ppl.json)):**
> **`block_attnres_kda`** scores **`39.600` PPL** (`3.34 GB`, `+26.1%` above its `4K = 31.402` on this `4 × 32K` span grid) and **`static4hc_kda`** scores **`39.262` PPL** (`2.69 GB`), whereas **`e0_baseline`** (RoPE) collapses to **`385.069` PPL** (`2K: 31.715 / 31.875 / 33.071`).

![AttnDelta-125M Fixed-Span Context Extrapolation (3-Seed Final)](figures/fig1_context_extrapolation.png)

### B. Paired Statistical Significance (`A - B`, negative = `A` lower PPL; `n = 3`, `df = 2`)

*Statistical Note: With `n = 3` paired seeds (`df = 2`, $t_{0.975,2} = 4.303$), exact two-sided Wilcoxon $p$ has a discrete floor of $2^{-(3-1)} = 0.25$, and very large Cohen's $|d_z|$ values (e.g., `-13.3`, `-17.5`) are `n = 3` small-sample variance artifacts rather than population effect sizes. We report paired **95% CIs**, raw two-sided paired $t$-test $p$, and step-down **Holm-Bonferroni adjusted $p$ (`H30`)** across all `30` headline tests (`6` comparisons × `5` lengths `1K–16K`): **`2 / 30`** pass `H30 < 0.05` (`AttnDelta` vs `E0` @ `4K`, `H30=0.0326`; `AttnDelta` vs `mHC` @ `8K`, `H30=0.0459`), and **`1 / 45`** passes across all 45 pairwise tests (`H45=0.0489`).*

| Comparison (`A` vs `B`) | `2K` ΔPPL [95% CI] (`p` / `H30`) | `4K` ΔPPL [95% CI] (`p` / `H30`) | `8K` ΔPPL [95% CI] (`p` / `H30`) | `16K` ΔPPL [95% CI] (`p` / `H30`) | `2K` Wins |
|---|---|---|---|---|---:|
| **`block_attnres_kda` vs `e0_baseline`** | `-1.582 [-2.00, -1.17]` (`0.0037` / `0.0919`) | **`-2.036 [-2.33, -1.75]` (`0.0011` / `0.0326*`)** | `-4.602 [-6.53, -2.68]` (`0.0093` / `0.2238`) | `-76.681 [-159.50, +6.14]` (`0.0576` / `0.8434`) | 3/3 |
| **`block_attnres_kda` vs `f3_kda_rnope`** | `-0.879 [-1.32, -0.44]` (`0.0133` / `0.2785`) | `-0.826 [-0.98, -0.67]` (`0.0019` / `0.0529`) | `-1.032 [-3.48, +1.41]` (`0.2111` / `1.0000`) | `-1.381 [-6.76, +4.00]` (`0.3842` / `1.0000`) | 3/3 |
| **`block_attnres_kda` vs `mhc_kda`** | `-1.025 [-2.15, +0.10]` (`0.0592` / `0.8434`) | `-0.957 [-1.86, -0.05]` (`0.0448` / `0.7622`) | **`-1.402 [-1.64, -1.16]` (`0.0016` / `0.0459*`)** | `-2.247 [-2.78, -1.72]` (`0.0030` / `0.0810`) | 3/3 |
| **`block_attnres_kda` vs `static4hc_kda`** | `-0.350 [-0.76, +0.06]` (`0.0664` / `0.8434`) | `-0.378 [-0.67, -0.09]` (`0.0302` / `0.5435`) | `-0.176 [-1.27, +0.92]` (`0.5594` / `1.0000`) | `-0.028 [-1.95, +1.89]` (`0.9551` / `1.0000`) | 3/3 |
| `static4hc_kda` vs `f3_kda_rnope` | `-0.529 [-0.75, -0.31]` (`0.0095` / `0.2238`) | `-0.448 [-0.65, -0.24]` (`0.0110` / `0.2421`) | `-0.855 [-3.78, +2.07]` (`0.3348` / `1.0000`) | `-1.353 [-7.14, +4.43]` (`0.4204` / `1.0000`) | 3/3 |
| `mhc_kda` vs `f3_kda_rnope` | `+0.146 [-1.11, +1.40]` (`0.6662` / `1.0000`) | `+0.130 [-0.82, +1.08]` (`0.6132` / `1.0000`) | `+0.370 [-2.29, +3.03]` (`0.6094` / `1.0000`) | `+0.866 [-5.04, +6.77]` (`0.5927` / `1.0000`) | 1/3 |

### C. Efficiency, Memory & Stability (Homogeneous A100-SXM4-80GB `seed=42` Reference + 3-Seed Peak VRAM)

All 15 runs trained via external `flash-linear-attention==0.6.1` (`fla_chunk_kda` on all 12 hybrid runs) and `cut-cross-entropy==25.9.3` (`apple_cce` on all 15 runs). Because `seed=43/44` confirmation runs executed across faster GPUs than `seed=42`'s A100-SXM4-80GB (and `gpu_name` was not logged in `v1.0.x` summaries; now recorded in `v1.0.2`), throughput columns report the homogeneous A100 `seed=42` reference (`BS=8, GA=8, seq_len=2048, BF16`), while VRAM, QK-logit, and cache-parity statistics summarize all `15/15` runs:

| Arm | Peak VRAM (GB, 3-seed) | ΔVRAM vs `F3` | A100 `s42` Train (`tok/s`) | A100 `s42` Decode `B=1` (`tok/s`) | Cache Max Diff (3-seed) | Max QK Logit | QK-Clip |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`block_attnres_kda`** | 32.94 ± 0.51 | `+76.7%` | 40,483 (`-23.0%`) | 27.1 (`-24.3%`) | `0.00293` (3/3 PASS) | 15.92 | 0 |
| `static4hc_kda` | 21.72 ± 0.00 | `+16.5%` | 52,358 (`-0.5%`) | 29.3 (`-18.2%`) | `0.00313` (3/3 PASS) | 15.71 | 0 |
| `f3_kda_rnope` | 18.64 ± 0.03 | `0.0%` | 52,607 (`0.0%`) | 35.8 (`0.0%`) | `0.00321` (3/3 PASS) | 17.53 | 0 |
| `mhc_kda` | 29.72 ± 0.03 | `+59.4%` | 40,935 (`-22.2%`) | 15.6 (`-56.4%`) | `0.00350` (3/3 PASS) | 17.01 | 0 |
| `e0_baseline` | 11.83 ± 0.00 | `-36.5%` | 88,178 (`+67.6%`) | 67.5 (`+88.5%`) | `0.00001` (3/3 PASS) | 17.94 | 0 |

![AttnDelta-125M Efficiency & Memory Pareto Trade-Offs (3-Seed Final)](figures/fig2_pareto_efficiency.png)

![AttnDelta-125M Training Convergence (PolarExpress-NorMuon, 3-Seed Final)](figures/fig3_training_convergence.png)

---

## Methodological Caveats & Limitations

1. **Small-Sample Power (`n = 3`) & Multiple Testing**: With `df = 2`, only `2/30` headline comparisons survive Holm-Bonferroni (`p_holm < 0.05`). The `AttnDelta` vs `Static 4-HC` gap at `1K–4K` (`-0.35` to `-0.39` PPL, `raw p = 0.030–0.066`) is suggestive rather than Holm-significant, and the two tie at `8K`/`16K`.
2. **Compute & Memory Budget Not Matched Across Arms**: `AttnDelta` (`40.5k tok/s`, `32.94 GB` VRAM under uncached `v1.0.x` `DepthAttnRead`) is compared at equal *parameter count* and *token count*, not equal wall-clock FLOPs/VRAM; we have not yet tested a wider/deeper compute-matched `F3` arm, nor re-benchmarked training throughput after `v1.0.2`'s cached `DepthAttnRead` optimization.
3. **Bundled Factors in `E0-Baseline`**: `E0` simultaneously differs from the 4 hybrid arms across 5 axes (pure attention vs `3:1` polar-CKDA/RNoPE, RoPE vs NoPE, no Qwen output gate, no Canon-C, `-6.5%` parameters) under a shared LR schedule (`muon_lr=0.018`, `adam_lr=6e-4`), without an intermediate pure-attention + NoPE ablation.
4. **`mHC` & `Static 4-HC` Initialization Details**:
   - `mhc_kda` used `mhc_static_diag_init = 1.5` (kept default for `v1.0.x` checkpoint compatibility). After Sinkhorn-Knopp projection (`exp` + 10 row/col normalizations), step-0 mixing is `diag = e^1.5 / (e^1.5 + 3) ≈ 0.599`, `off-diag ≈ 0.134` (`~0.47×` inter-stream contraction per sublayer — *not* near-identity, which requires `~6.0`). This initialization likely accounts for much of `mhc_kda`'s underperformance relative to `static4hc_kda` and `f3_kda_rnope`.
   - `static4hc_kda` initializes `static_alpha = [1/m, ..., 1/m]` uniformly across all `m=4` streams (`static_A = I_4`, `static_beta = 1_4`) rather than the original Hyper-Connections paper's one-hot $e_{k \bmod n}$ initialization (`arXiv:2409.19606`).
5. **Short Horizon & Document Length**: All runs trained for `250.1M` tokens (`1,908` steps) at `125M` scale on FineWeb-Edu, whose documents are predominantly short; `16K`/`32K` fixed-span PPL evaluates concatenated cross-document stability (still showing `+16.0%` `4K -> 16K` and `+26.1%` `4K -> 32K` degradation) rather than long-range needle retrieval.
6. **Hardware Variance & External Kernel Provenance**: All 15 runs trained via external `flash-linear-attention==0.6.1` (`fla_chunk_kda`) and `cut-cross-entropy==25.9.3` (`apple_cce`). `gpu_name` was omitted in `v1.0.x` summaries (added in `v1.0.2`), and several `seed=43/44` runs executed on faster GPUs than `seed=42`'s A100-80GB.

---

## Pretrained Checkpoints (`AntonDziuin/AttnDelta-125M`, Pickle-Free BF16 `safetensors`)

All 7 checkpoints (all 3 flagship `block_attnres_kda` seeds plus `seed=42` of every ablation arm) were converted via `safetensors.torch.save_model` (deduplicating tied `tok_emb.weight` / `lm_head.weight` and verified bit-exact `max_abs_diff = 0.0` against original `.pt` weights and forward logits). The best single flagship seed **`block_attnres_kda_seed43`** (`2K PPL = 32.768`) is mirrored at the HF repo root (`model.safetensors` + `config.json`):

| HF Path (`AntonDziuin/AttnDelta-125M`) | Arm / Seed | `2K` PPL | `16K` PPL | Params | Size | SHA-256 (`model.safetensors`) |
|---|---|---:|---:|---:|---:|---|
| `model.safetensors` *(root default)* | `block_attnres_kda` / 43 | **32.768** | 39.118 | 132,208,812 | `264,445,872 B` | `090ffad1149b1d81480cec1cc163a811706cd5ddf6ad2540668c6b5d9767a136` |
| `checkpoints/block_attnres_kda_seed42/model.safetensors` | `block_attnres_kda` / 42 | 33.118 | **36.897** | 132,208,812 | `264,445,872 B` | `4a1765c0b28adbf5fe4562276a4ce2cd87dfaf287066cf324fb1414e97b79b8e` |
| `checkpoints/block_attnres_kda_seed43/model.safetensors` | `block_attnres_kda` / 43 | **32.768** | 39.118 | 132,208,812 | `264,445,872 B` | `090ffad1149b1d81480cec1cc163a811706cd5ddf6ad2540668c6b5d9767a136` |
| `checkpoints/block_attnres_kda_seed44/model.safetensors` | `block_attnres_kda` / 44 | 32.971 | 38.495 | 132,208,812 | `264,445,872 B` | `bfc2f9cb977671c65e703a2771ff66ae324b99c9ae3dd484faf3fb281d8fca8e` |
| `checkpoints/static4hc_kda_seed42/model.safetensors` | `static4hc_kda` / 42 | 33.591 | 37.815 | 132,170,988 | `264,372,632 B` | `1fbdd7dddf6c4d405e810698cfdf5be24391e2b1504e48acce85d1d51a4876eb` |
| `checkpoints/f3_kda_rnope_seed42/model.safetensors` | `f3_kda_rnope` / 42 | 34.190 | 37.987 | 132,170,412 | `264,364,592 B` | `78e7bfcb2431ef1001d158f5b7677ce6c29321aee01a10a662fa93a08ce8c32a` |
| `checkpoints/mhc_kda_seed42/model.safetensors` | `mhc_kda` / 42 | 33.913 | 39.183 | 132,300,084 | `264,642,056 B` | `4e9bcc9f40aea2ce6fbd9fa8e8786449d411228f77c896df67d593f3cfd405c0` |
| `checkpoints/e0_baseline_seed42/model.safetensors` | `e0_baseline` / 42 | 34.634 | 112.116 | 123,605,760 | `247,221,400 B` | `8af4d20d9ecf037d2c0a4b94aa454dae8fbbf5bf0336b3db91fd5abbd62cba49` |

---

## Quickstart

### Installation

```bash
git clone https://github.com/antondziuin/AttnDelta.git
cd AttnDelta
pip install -e ".[eval,dev]"

# Optional CUDA fast paths used in the 15-run training study (Linux + NVIDIA GPU):
pip install flash-linear-attention==0.6.1
pip install "cut-cross-entropy @ git+https://github.com/apple/ml-cross-entropy.git"  # tested: 25.9.3
```

### Load Pretrained `AttnDelta-125M` & Generate Text (Hybrid KDA + KV Cache)

```bash
# One-command CLI demo (downloads AttnDelta-125M, encodes via tiktoken GPT-2, generates with hybrid cache)
python examples/generate_demo.py --prompt "In physics, the conservation of energy states that" --max-new-tokens 64
```

```python
import json
import tiktoken
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model
from attndelta import AttnDeltaConfig, AttnDeltaModel

cfg_path = hf_hub_download("AntonDziuin/AttnDelta-125M", "config.json")
wt_path = hf_hub_download("AntonDziuin/AttnDelta-125M", "model.safetensors")

with open(cfg_path, encoding="utf-8") as f:
    cfg = AttnDeltaConfig.from_dict(json.load(f))
model = AttnDeltaModel(cfg).to(torch.bfloat16).eval()
load_model(model, wt_path, strict=True)  # preserves tied tok_emb/lm_head (0 missing keys)

enc = tiktoken.get_encoding("gpt2")
prompt = torch.tensor([enc.encode_ordinary("In physics, the conservation of energy states that")])
out_ids = model.generate(prompt, max_new_tokens=64, do_sample=True, temperature=0.8, top_p=0.9, eos_token_id=enc.eot_token)
print(enc.decode([t for t in out_ids[0].tolist() if t < enc.n_vocab]))
```

### Reproduce the 5-Arm × 3-Seed Ablation & Statistical Tables

```bash
# 1. Re-aggregate shipped 15/15 summaries (with Holm-Bonferroni & 95% CIs) & regenerate figures
python scripts/aggregate_3seed.py --results-dir results/runs
python scripts/generate_figures.py --results-dir results/runs --figures-dir figures/

# 2. Or train from scratch: tokenize FineWeb-Edu (sample-10BT) into deterministic uint16 memmaps
python scripts/run_ablation.py --prepare-data --data-dir data/ \
  --train-tokens-data 300000000 --val-tokens-data 8000000

for seed in 42 43 44; do
  python scripts/run_ablation.py \
    --arm block_attnres_kda --scale 125m --seed "$seed" \
    --data-dir data/ --out-dir results/raw \
    --seq-len 2048 --batch-size 8 --grad-accum 8 --total-tokens 250000000 \
    --optimizer polar_normuon --muon-lr 0.018 --adam-lr 6e-4 --qk-clip-tau 100.0 \
    --use-cce --eval-lengths 1024,2048,4096,8192,16384 --eval-spans 8 --resume
done
```

### Run Standalone Unit Tests (CPU & Optional CUDA GPU Suite)

```bash
# CPU suite (includes FP64 gradcheck, DepthAttnRead equivalence, generate(), cache parity)
pytest -m "not gpu" -v

# Full suite including CUDA/BF16 & 4K long-prefill cache parity tests (requires NVIDIA GPU)
pytest -v
```

---

## Repository Layout

```text
AttnDelta/
├── .github/workflows/ci.yml      # GitHub Actions CPU CI (Python 3.10 & 3.12)
├── attndelta/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── layers.py             # RMSNorm, RotaryEmbedding, SwiGLU
│   │   └── attndelta.py          # Polar-CKDA, Global RNoPE Gated Attn, cached DepthAttnRead, mHC/4-HC, Canon-C, CCE, generate()
│   ├── triton_wy_inv.py          # Fused Triton 64x64 WY lower-triangular inverse (+ CPU fallback)
│   ├── triton_kernels.py         # Fused Triton 4-HC pre/post & WY inter-chunk scan (+ CPU fallback)
│   ├── optim.py                  # PolarExpressNorMuon + CWD + MuonClip QK-Clip + WSD schedule
│   └── eval_longctx.py           # Fixed-span multi-length PPL evaluator & FP32 cache-parity bench
├── examples/
│   └── generate_demo.py          # Turnkey HF safetensors + tiktoken generation CLI
├── scripts/
│   ├── run_ablation.py           # End-to-end data prep, training, resuming & evaluation CLI
│   ├── aggregate_3seed.py        # 3-seed mean ± std, 95% CIs & Holm-Bonferroni stats -> JSON & MD
│   └── generate_figures.py       # Publication 300-DPI PNG plots
├── results/
│   ├── runs/<arm>_seed<S>/summary.json   # All 15/15 raw per-run training & fixed-span eval logs
│   ├── attndelta_125m_3seed_summary.json # Machine-readable 3-seed means, SDs, 95% CIs & Holm stats
│   ├── attndelta_125m_3seed_tables.md    # Rendered summary tables
│   └── bonus_32k_ppl.json                # Single-seed 32K (16x) fixed-span probe (seed=44)
├── figures/                      # 300-DPI PNG figures (fig1, fig2, fig3)
├── hf_cards/
│   └── README_125m.md            # Hugging Face Model Card for AntonDziuin/AttnDelta-125M
├── tests/                        # CPU + GPU pytest suite (arms, equivalence, gradcheck, generate, cache parity, aggregator)
├── CHANGELOG.md
├── pyproject.toml
├── requirements.txt
└── LICENSE                       # Apache-2.0
```

---

## Acknowledgments & References

AttnDelta builds on and empirically evaluates ideas from:
- Kimi Delta Attention (`arXiv:2510.26692`) & Complex KDA (`arXiv:2609.24797`)
- Kimi Block Attention Residuals (`arXiv:2603.15031`)
- Hyper-Connections (`arXiv:2409.19606`) & DeepSeek Manifold-Constrained Hyper-Connections / mHC (`arXiv:2512.24880`)
- Global RNoPE Hybrid Attention (`arXiv:2501.18795`) & Qwen Gated Attention (`arXiv:2505.06708`)
- Polar Express (`arXiv:2505.16932`), NorMuon (`arXiv:2510.05491`), Cautious Weight Decay (`arXiv:2510.12402`), and MuonClip (`arXiv:2507.20534`)
- Apple Cut Cross-Entropy (`apple/ml-cross-entropy`), Flash Linear Attention (`fla-org/flash-linear-attention`), and HuggingFace FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)

## License

Released under the [Apache License 2.0](LICENSE).
