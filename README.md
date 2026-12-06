# AttnDelta: Hybrid Complex KDA + Global RNoPE Gated Attention with Block Attention Residuals

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-orange.svg)](requirements.txt)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-AttnDelta--125M-yellow.svg)](https://huggingface.co/AntonDziuin/AttnDelta-125M)

Open-source architecture, fused Triton kernels, `PolarExpress-NorMuon` optimizer stack, zero-confound fixed-span long-context evaluator, and complete controlled **5-arm × 3-seed (`15/15` runs)** empirical study of **`AttnDelta`** on FineWeb-Edu:

- **GitHub Repository:** [`https://github.com/antondziuin/AttnDelta`](https://github.com/antondziuin/AttnDelta)
- **Model Weights (`AttnDelta-125M`, 7 pickle-free BF16 `safetensors` checkpoints):** [`https://huggingface.co/AntonDziuin/AttnDelta-125M`](https://huggingface.co/AntonDziuin/AttnDelta-125M)
- **Python Package:** `attndelta` (`pip install -e .`)

### Key 3-Seed Findings (`15/15` Complete, `15/15` FP32 Cache Parity PASS, `0` QK-Clip Triggers)

1. **`AttnDelta` (`block_attnres_kda`) ranks #1 on mean PPL across all 5 evaluation lengths (`1K`–`16K`)**: achieves **`32.95 ± 0.18`** `2K` validation perplexity (best single seed: `32.768`), **`32.90 ± 0.16`** at `4K` ($2\times$ training length — still improving past training context), and **`38.17 ± 1.15`** at `16K` ($8\times$ extrapolation; statistically tied with Static 4-HC at `16K`, $p = 0.955$).
2. **Eliminates RoPE `8x` Extrapolation Collapse**: `E0-Baseline` (standard RoPE Transformer) degrades from `34.53 ± 0.10` (`2K`) to **`114.85 ± 33.71`** at `16K` (`82.59`–`149.84`), whereas all four `3:1 CKDA + Global RNoPE` arms hold `38.17`–`40.42` PPL (`-76.68` PPL improvement for `AttnDelta` vs `E0`, `3/3` seed wins).
3. **Block Attention Residuals Outperform Every Competing Residual Topology on Parameter-Matched Hybrids (`132.17M–132.30M`)**:
   - vs. **F3 Standard Residual**: **`-0.879 ± 0.177`** at `2K` ($p = 0.0133^*$, $d_z = -4.96$, `3/3` wins) and **`-0.826 ± 0.062`** at `4K` ($p = 0.0019^{**}$, $d_z = -13.27$, `3/3` wins).
   - vs. **Sinkhorn mHC (`m=4`)**: **`-1.025 ± 0.452`** at `2K` ($p = 0.0592$, `3/3` wins), **`-0.957 ± 0.363`** at `4K` ($p = 0.0448^*$), **`-1.402 ± 0.097`** at `8K` ($p = 0.0016^{**}$), and **`-2.247 ± 0.214`** at `16K` ($p = 0.0030^{**}$, $d_z = -10.52$, `3/3` wins) — while decoding **`1.74x` faster** (`27.1` vs `15.6 tok/s` at `B=1` on A100).
   - vs. **Static 4-HC (`m=4`)**: **`-0.350 ± 0.164`** at `2K` ($p = 0.0664$, `3/3` wins) and **`-0.378 ± 0.117`** at `4K` ($p = 0.0302^*$, $d_z = -3.25$, `3/3` wins); `Static 4-HC` sits on the speed/VRAM Pareto frontier (`52.4k tok/s`, `21.72 GB`, `38.20 ± 0.42` at `16K`).

---

## Architecture Overview

**`AttnDelta`** (`block_attnres_kda`) combines four orthogonal sequence-modeling and depth-routing mechanisms under a single unified 12-layer (`125M`-class) testbed:

1. **3:1 Hybrid Sequence Mixing (`kda_3to1`):**
   - **9/12 layers — Complex Kimi Delta Attention (CKDA):** Channel-wise bounded decay $\alpha_t \in (0, 1)^{d_h}$, data-dependent 2D complex phase rotations $R(\theta_t)$ (via algebraic cumulative-phase gauge reduction into `fla.ops.kda.chunk_kda`, with exact Triton WY `64×64` block-recursive inversion and pure-PyTorch CPU fallbacks), Householder reflection gate $\beta_t \in (0, 2)$, short causal depthwise Conv1d (`k=4`), and $O(1)$-memory incremental decode state (`use_cache=True`).
   - **3/12 layers (indices 3, 7, 11) — Global RNoPE + Qwen Gated Attention:** Position-free (`NoPE`) global causal FlashAttention (`is_causal=True`, zero dense $[T, T]$ mask) with per-head QK-Norm and post-SDPA sigmoid output gating $Y' = Y \odot \sigma(XW_\theta)$, enabling clean $8\times$ length extrapolation ($2\text{K} \to 16\text{K}$) where standard RoPE collapses.
2. **Depth-Wise Block Attention Residuals (`block_attnres`, $N=8$ blocks):**
   Replaces both standard additive residuals and multi-stream Hyper-Connections with learned depth-wise attention over $N=8$ accumulated block representations while keeping single-stream $O(D)$ decode activations.
3. **Canon-C Local Context Mixing:** Residual-initialized causal depthwise Conv1d (`k=4`) before SwiGLU FFN with exact rolling decode cache.
4. **Training Stack (`PolarExpress-NorMuon` + Apple CCE + WSD):**
   Minimax-optimal Polar Express orthogonalization (batched by matrix shape) + NorMuon per-row 2nd-moment normalization + Cautious Weight Decay + zero-memory MuonClip QK-Clip (`tau=100.0`, `0` triggers across all `15/15` runs), strict parameter routing (2D hidden matrices $\to$ Muon; embeddings, norms, biases, convs, gates, depth queries $\to$ decoupled Aux AdamW), Apple Cut Cross-Entropy (zero $[B, T, V]$ logit materialization), and WSD `1 - sqrt(prog)` cooldown.

---

## Controlled 5-Arm Ablation Matrix (`125M` Scale, `250M` FineWeb-Edu Tokens, `L_train = 2,048`)

All 5 arms were trained across 3 matched random seeds (`42, 43, 44`, `15` total runs) on the exact same GPT-2 BPE FineWeb-Edu token stream (`250.1M` tokens, `1,908` steps, effective batch `131,072` tokens/step, `seq_len=2048`) and evaluated using our **zero-confound fixed-span evaluator** (`131,072` identical target tokens across `1K, 2K, 4K, 8K, 16K`). All 15 raw sanitized run summaries live in [`results/runs/`](results/runs/), aggregated in [`results/attndelta_125m_3seed_summary.json`](results/attndelta_125m_3seed_summary.json) and [`results/attndelta_125m_3seed_tables.md`](results/attndelta_125m_3seed_tables.md).

> **Parameter Accounting Note:** The 4 hybrid `3:1 CKDA + Global RNoPE` residual-topology arms are matched within **`0.10%`** (`132.17M–132.30M` total / `93.54M–93.67M` non-embedding). The pure-attention `E0-Baseline` has `123.61M` total (`84.97M` non-embedding) parameters (`-6.5%` total) because it omits KDA low-rank gates, Qwen output gates, and Canon-C convolutions.

### A. Final 3-Seed Confirmation Table (`seeds = 42, 43, 44`, `15/15` Complete)

| Arm | Residual Topology | Params (M) | `1K` PPL | **`2K` PPL (Train L)** | `4K` PPL | `8K` PPL | **`16K` PPL (8x)** | Cache Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`block_attnres_kda`** | Block-AttnRes (`N=8`) | 132.21 | **34.16 ± 0.18** | **32.95 ± 0.18** | **32.90 ± 0.16** | **34.99 ± 0.48** | **38.17 ± 1.15** | 3/3 PASS |
| `static4hc_kda` | Static 4-HC (`m=4`) | 132.17 | 34.55 ± 0.25 | 33.30 ± 0.25 | 33.28 ± 0.19 | 35.16 ± 0.06 | 38.20 ± 0.42 | 3/3 PASS |
| `f3_kda_rnope` | Standard (`m=1`) | 132.17 | 35.04 ± 0.33 | 33.83 ± 0.31 | 33.73 ± 0.21 | 36.02 ± 1.16 | 39.55 ± 2.28 | 3/3 PASS |
| `mhc_kda` | Sinkhorn mHC (`m=4`) | 132.30 | 35.21 ± 0.32 | 33.98 ± 0.31 | 33.86 ± 0.23 | 36.39 ± 0.42 | 40.42 ± 1.19 | 3/3 PASS |
| `e0_baseline` | Standard (`m=1`, RoPE) | 123.61 | 35.73 ± 0.10 | 34.53 ± 0.10 | 34.94 ± 0.05 | 39.59 ± 0.30 | 114.85 ± 33.71 | 3/3 PASS |

> **Bonus `32K` (`16×` Training Length) Zero-Shot Probe (`seed=44`, `4 × 32,768 = 131,072` fixed-span tokens, [`results/bonus_32k_ppl.json`](results/bonus_32k_ppl.json)):**
> **`block_attnres_kda`** holds **`39.600` PPL** (`3.34 GB`) and **`static4hc_kda`** holds **`39.262` PPL** (`2.69 GB`) at `32,768` tokens — whereas **`e0_baseline`** (RoPE) collapses nearly **`10×` to `385.069` PPL** (`2K: 31.715 / 31.875 / 33.071` on the same `4 × 32K` span grid).

![AttnDelta-125M Fixed-Span Context Extrapolation (3-Seed Final)](figures/fig1_context_extrapolation.png)

### B. Paired Statistical Significance (`A - B`, negative = `A` lower PPL, matched by seed `n = 3`)

*Note: For `n = 3` paired seeds, the exact two-sided Wilcoxon signed-rank test has a discrete minimum possible p-value of $2^{-(3-1)} = 0.25$. We report paired `mean ± std`, two-sided paired Student $t$-test $p$, exact Wilcoxon $p$, Cohen's $d_z$, and seed win-rate (`wins/3`).*

| Comparison (`A` vs `B`) | `2K` ΔPPL (`t`-test `p`, $d_z$, W `p`) | `4K` ΔPPL (`t`-test `p`, $d_z$) | `8K` ΔPPL (`t`-test `p`) | `16K` ΔPPL (`t`-test `p`, $d_z$) | `2K` Wins |
|---|---|---|---|---|---:|
| **`block_attnres_kda` vs `e0_baseline`** | **`-1.582 ± 0.167`** (`p=0.0037**`, $d_z=-9.50$, W `0.25`) | **`-2.036 ± 0.116`** (`p=0.0011**`, $d_z=-17.50$) | **`-4.602 ± 0.775`** (`p=0.0093**`) | **`-76.681 ± 33.339`** (`p=0.0576`, $d_z=-2.30$) | **3/3** |
| **`block_attnres_kda` vs `f3_kda_rnope`** | **`-0.879 ± 0.177`** (`p=0.0133*`, $d_z=-4.96$, W `0.25`) | **`-0.826 ± 0.062`** (`p=0.0019**`, $d_z=-13.27$) | `-1.032 ± 0.984` (`p=0.2111`) | `-1.381 ± 2.165` (`p=0.3842`, $d_z=-0.64$) | **3/3** |
| **`block_attnres_kda` vs `mhc_kda`** | **`-1.025 ± 0.452`** (`p=0.0592`, $d_z=-2.27$, W `0.25`) | **`-0.957 ± 0.363`** (`p=0.0448*`, $d_z=-2.63$) | **`-1.402 ± 0.097`** (`p=0.0016**`) | **`-2.247 ± 0.214`** (`p=0.0030**`, $d_z=-10.52$) | **3/3** |
| **`block_attnres_kda` vs `static4hc_kda`** | `-0.350 ± 0.164` (`p=0.0664`, $d_z=-2.13$, W `0.25`) | **`-0.378 ± 0.117`** (`p=0.0302*`, $d_z=-3.25$) | `-0.176 ± 0.440` (`p=0.5594`) | `-0.028 ± 0.773` (`p=0.9551`, $d_z=-0.04$) | **3/3** |
| `static4hc_kda` vs `f3_kda_rnope` | **`-0.529 ± 0.090`** (`p=0.0095**`, $d_z=-5.90$, W `0.25`) | **`-0.448 ± 0.082`** (`p=0.0110*`, $d_z=-5.46$) | `-0.855 ± 1.176` (`p=0.3348`) | `-1.353 ± 2.330` (`p=0.4204`, $d_z=-0.58$) | **3/3** |
| `mhc_kda` vs `f3_kda_rnope` | `+0.146 ± 0.505` (`p=0.6662`, $d_z=+0.29$, W `0.75`) | `+0.130 ± 0.381` (`p=0.6132`, $d_z=+0.34$) | `+0.370 ± 1.069` (`p=0.6094`) | `+0.866 ± 2.378` (`p=0.5927`, $d_z=+0.36$) | 1/3 |

### C. Efficiency, Memory & Stability (Homogeneous A100-SXM4-80GB `seed=42` Reference + 3-Seed Peak VRAM)

Because confirmation seeds ran across heterogeneous GPUs (A100-SXM4-80GB and RTX PRO 6000 96 GB), throughput columns report the strictly apples-to-apples homogeneous A100-SXM4-80GB (`seed=42`) reference (`BS=8, GA=8, seq_len=2048, BF16, apple_cce + fla_chunk_kda`), while VRAM, QK-logit, and cache-parity statistics summarize all `15/15` runs:

| Arm | Peak VRAM (GB, 3-seed) | A100 `seed=42` Train (`tok/s`) | A100 `seed=42` Decode `B=1` (`tok/s`) | Cache Max Diff (3-seed mean) | Max QK Logit (mean) | QK-Clip Triggers |
|---|---:|---:|---:|---:|---:|---:|
| **`block_attnres_kda`** | 32.94 ± 0.51 | 40,483 | 27.1 | `0.00293` (3/3 PASS) | 15.92 | 0 |
| `static4hc_kda` | 21.72 ± 0.00 | 52,358 | 29.3 | `0.00313` (3/3 PASS) | 15.71 | 0 |
| `f3_kda_rnope` | 18.64 ± 0.03 | 52,607 | 35.8 | `0.00321` (3/3 PASS) | 17.53 | 0 |
| `mhc_kda` | 29.72 ± 0.03 | 40,935 | 15.6 | `0.00350` (3/3 PASS) | 17.01 | 0 |
| `e0_baseline` | 11.83 ± 0.00 | 88,178 | 67.5 | `0.00001` (3/3 PASS) | 17.94 | 0 |

![AttnDelta-125M Efficiency & Memory Pareto Trade-Offs (3-Seed Final)](figures/fig2_pareto_efficiency.png)

![AttnDelta-125M Training Convergence (PolarExpress-NorMuon, 3-Seed Final)](figures/fig3_training_convergence.png)

---

## Pretrained Checkpoints (`AntonDziuin/AttnDelta-125M`, Pickle-Free BF16 `safetensors`)

All 7 checkpoints (all 3 flagship `block_attnres_kda` seeds plus `seed=42` of every ablation arm) are converted cleanly via `safetensors.torch.save_model` (deduplicating tied `tok_emb.weight` / `lm_head.weight` so Hugging Face Hub detects the exact parameter count and reloads strictly with `max_abs_diff == 0.0` vs original `.pt` training weights and forward logits). The best single flagship checkpoint **`block_attnres_kda_seed43`** (`2K val_ppl = 32.768`, `4K val_ppl = 32.724`) is mirrored at the Hugging Face repository root (`model.safetensors` + `config.json`):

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

# Optional CUDA fast paths (Linux + NVIDIA GPU):
pip install flash-linear-attention
pip install "cut-cross-entropy @ git+https://github.com/apple/ml-cross-entropy.git"
```

### Load Pretrained `AttnDelta-125M` & Run $O(1)$-State Incremental Decode

```python
import json
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model
from attndelta import AttnDeltaConfig, AttnDeltaModel

cfg_path = hf_hub_download("AntonDziuin/AttnDelta-125M", "config.json")
wt_path = hf_hub_download("AntonDziuin/AttnDelta-125M", "model.safetensors")

with open(cfg_path, encoding="utf-8") as f:
    cfg = AttnDeltaConfig.from_dict(json.load(f))
model = AttnDeltaModel(cfg).to(torch.bfloat16).eval()
load_model(model, wt_path, strict=True)  # preserves tied tok_emb/lm_head with 0 missing keys

prompt = torch.randint(0, cfg.vocab_size, (1, 64))
with torch.no_grad():
    logits, cache = model(prompt, use_cache=True)
    next_tok = logits[:, -1:, :].argmax(dim=-1)
    for _ in range(16):
        step_logits, cache = model(next_tok, past_key_values=cache, use_cache=True)
        next_tok = step_logits[:, -1:, :].argmax(dim=-1)
```

### Reproduce the 5-Arm × 3-Seed Ablation & Tables

```bash
# 1. Re-aggregate shipped 15/15 summaries & regenerate all 300-DPI figures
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

### Run Standalone Unit Tests

```bash
pytest
```

---

## Repository Layout

```text
AttnDelta/
├── attndelta/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── layers.py             # RMSNorm, RotaryEmbedding, SwiGLU
│   │   └── attndelta.py          # CKDA, Global RNoPE Gated Attn, Block-AttnRes, mHC/4-HC, Canon-C, CCE
│   ├── triton_wy_inv.py          # Fused Triton 64x64 WY lower-triangular inverse (+ CPU fallback)
│   ├── triton_kernels.py         # Fused Triton 4-HC pre/post & WY inter-chunk scan (+ CPU fallback)
│   ├── optim.py                  # PolarExpressNorMuon + CWD + MuonClip QK-Clip + WSD schedule
│   └── eval_longctx.py           # Fixed-span multi-length PPL evaluator & FP32 cache-parity bench
├── scripts/
│   ├── run_ablation.py           # End-to-end data prep, training, resuming & evaluation CLI
│   ├── aggregate_3seed.py        # 3-seed mean ± std + paired t-test & Wilcoxon stats -> JSON & MD
│   └── generate_figures.py       # Publication 300-DPI PNG plots
├── results/
│   ├── runs/<arm>_seed<S>/summary.json   # All 15/15 raw per-run training & fixed-span eval logs
│   ├── attndelta_125m_3seed_summary.json # Machine-readable 3-seed means, SDs & paired stats
│   ├── attndelta_125m_3seed_tables.md    # Rendered publication summary tables
│   └── bonus_32k_ppl.json                # Bonus 32K (16x) zero-shot fixed-span extrapolation probe
├── figures/                      # 300-DPI PNG figures (fig1, fig2, fig3)
├── hf_cards/
│   └── README_125m.md            # Hugging Face Model Card for AntonDziuin/AttnDelta-125M
├── tests/                        # Standalone pytest suite (shapes, arms, CPU fallback, cache parity, aggregator)
├── pyproject.toml
├── requirements.txt
└── LICENSE                       # Apache-2.0
```

---

## Acknowledgments & References

AttnDelta builds on and empirically evaluates ideas from:
- Kimi Delta Attention (`arXiv:2510.26692`) & Complex KDA (`arXiv:2609.24797`)
- Kimi Block Attention Residuals (`arXiv:2603.15031`)
- DeepSeek Manifold-Constrained Hyper-Connections / mHC (`arXiv:2512.24880`)
- Global RNoPE Hybrid Attention (`arXiv:2501.18795`) & Qwen Gated Attention (`arXiv:2505.06708`)
- Polar Express (`arXiv:2505.16932`), NorMuon (`arXiv:2510.05491`), Cautious Weight Decay (`arXiv:2510.12402`), and MuonClip (`arXiv:2507.20534`)
- Apple Cut Cross-Entropy (`apple/ml-cross-entropy`), Flash Linear Attention (`fla-org/flash-linear-attention`), and HuggingFace FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)

## License

Released under the [Apache License 2.0](LICENSE).
