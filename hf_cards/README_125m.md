---
license: apache-2.0
language:
- en
datasets:
- HuggingFaceFW/fineweb-edu
tags:
- attndelta
- block-attnres
- kda
- rnope
- hybrid-linear-attention
- linear-attention
- triton
- muon
- from-scratch
library_name: pytorch
pipeline_tag: text-generation
---

# AttnDelta-125M

**`AttnDelta-125M`** is a `132.21M`-parameter (`93.58M` non-embedding) hybrid causal language model combining **3:1 Complex Kimi Delta Attention (CKDA) + Global RNoPE Qwen Gated Attention**, **Block Attention Residuals (`N=8`)**, and **Canon-C**, trained from scratch on `250M` tokens of `HuggingFaceFW/fineweb-edu` (`sample-10BT`, GPT-2 BPE tokenizer) using **`PolarExpress-NorMuon`** with WSD `1 - sqrt(prog)` cooldown.

- **Code, Triton Kernels & Evaluation Suite:** [`https://github.com/antondziuin/AttnDelta`](https://github.com/antondziuin/AttnDelta)
- **License:** Apache-2.0
- **Release Contents:** Complete **`15/15` 3-seed empirical study** + **7 pickle-free BF16 `safetensors` checkpoints**:
  - **Repository root (`model.safetensors` + `config.json`)**: Best flagship checkpoint **`block_attnres_kda_seed43`** (`2K val_ppl = 32.768`, `4K val_ppl = 32.724`, `132,208,812` parameters).
  - **`checkpoints/<arm>_seed<S>/`**: All 3 flagship seeds (`block_attnres_kda_seed{42,43,44}`) plus `seed=42` of all 4 controlled ablation arms (`static4hc_kda_seed42`, `f3_kda_rnope_seed42`, `mhc_kda_seed42`, `e0_baseline_seed42`) with `model.safetensors`, `config.json`, and `summary.json`.

---

## Model Specifications

| Property | Value |
|---|---|
| Architecture | `AttnDeltaModel` (`block_attnres_kda`, `125m` scale) |
| Total Parameters | `132,208,812` (`93,575,340` non-embedding + `38,633,472` tied `tok_emb`/`lm_head`) |
| Layers / Width / Heads | `12` layers (`9` CKDA + `3` Global RNoPE Gated-Attn at layers `3, 7, 11`), `d_model = 768`, `n_heads = 12`, `head_dim = 64` |
| Residual Topology | Block Attention Residuals (`block_attnres`, `N = 8` depth blocks, single-stream $O(D)$ decode) |
| Local Context Conv | ShortConv (`k=4`) in CKDA + Canon-C (`k=4`) before SwiGLU FFN |
| Tokenizer / Vocab | `tiktoken` GPT-2 BPE (padded `vocab_size = 50,304`) |
| Training Data | `HuggingFaceFW/fineweb-edu` (`sample-10BT`), `250.1M` tokens (`1,908` steps, `seq_len = 2,048`) |
| Optimizer & Schedule | `PolarExpressNorMuon` (`muon_lr=0.018`, `adam_lr=6e-4`, `qk_clip_tau=100.0`, `0` triggers, CWD) + WSD `1 - sqrt(prog)` |
| Checkpoint Format | Pickle-free BF16 `safetensors` (`safetensors.torch.save_model`, deduplicated tied embeddings, `max_abs_diff = 0.0` vs `.pt`) |

---

## Fixed-Span Long-Context Perplexity (`1K -> 16K`, Zero-Confound `131,072` Identical Tokens)

> **Parameter Accounting Note:** The 4 hybrid `3:1 CKDA + Global RNoPE` residual-topology arms are parameter-matched within **`0.10%`** (`132.17M–132.30M` total / `93.54M–93.67M` non-embedding). The pure-attention `e0_baseline` has `123.61M` total (`84.97M` non-embedding, `-6.5%` total) because it omits KDA low-rank gates, Qwen output gates, and Canon-C convolutions.

### 3-Seed Final Results (`seeds = 42, 43, 44`, `15/15` Complete)

| Arm | Params (M) | `1K` PPL | **`2K` PPL (Train L)** | `4K` PPL | `8K` PPL | **`16K` PPL (8x Extrap)** | Cache Parity |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`AttnDelta-125M` (`block_attnres_kda`)** | 132.21 | **34.16 ± 0.18** | **32.95 ± 0.18** | **32.90 ± 0.16** | **34.99 ± 0.48** | **38.17 ± 1.15** | 3/3 PASS |
| `static4hc_kda` | 132.17 | 34.55 ± 0.25 | 33.30 ± 0.25 | 33.28 ± 0.19 | 35.16 ± 0.06 | 38.20 ± 0.42 | 3/3 PASS |
| `f3_kda_rnope` | 132.17 | 35.04 ± 0.33 | 33.83 ± 0.31 | 33.73 ± 0.21 | 36.02 ± 1.16 | 39.55 ± 2.28 | 3/3 PASS |
| `mhc_kda` | 132.30 | 35.21 ± 0.32 | 33.98 ± 0.31 | 33.86 ± 0.23 | 36.39 ± 0.42 | 40.42 ± 1.19 | 3/3 PASS |
| `e0_baseline` (RoPE Transformer) | 123.61 | 35.73 ± 0.10 | 34.53 ± 0.10 | 34.94 ± 0.05 | 39.59 ± 0.30 | 114.85 ± 33.71 | 3/3 PASS |

> **Bonus `32K` (`16×` Training Length) Zero-Shot Probe (single-seed `n = 1`, `seed = 44`, `4 × 32,768 = 131,072` fixed-span tokens; raw log in GitHub [`results/bonus_32k_ppl.json`](https://github.com/antondziuin/AttnDelta/blob/main/results/bonus_32k_ppl.json)):**
> **`block_attnres_kda`** holds **`39.600` PPL** (`3.34 GB`) and **`static4hc_kda`** holds **`39.262` PPL** (`2.69 GB`) at `32,768` tokens, whereas **`e0_baseline`** (RoPE) collapses nearly **`10×` to `385.069` PPL** (`2K: 31.715 / 31.875 / 33.071` on the same `4 × 32K` span grid).

### Paired Significance (`block_attnres_kda` vs. Baselines, matched across `n = 3` seeds)

*Statistical Note: With `n = 3` paired seeds (`df = 2`), two-sided paired Student $t$-test $p$-values reflect small-sample power, and the exact two-sided Wilcoxon signed-rank test has a discrete minimum possible $p$-value of $2^{-(3-1)} = 0.25$ (achieved whenever `3/3` seeds win). `AttnDelta-125M` ranks #1 on mean PPL at all 5 lengths (statistically tied with `static4hc_kda` at `16K`, `p = 0.955`).*

- **vs. `e0_baseline` (RoPE Transformer):** `2K` **`-1.582 ± 0.167`** (`p = 0.0037**`, $d_z = -9.50$, W `0.25`, `3/3` wins) | `4K` **`-2.036 ± 0.116`** (`p = 0.0011**`, $d_z = -17.50$) | `8K` **`-4.602 ± 0.775`** (`p = 0.0093**`) | `16K` **`-76.681 ± 33.339`** (`p = 0.0576`, $d_z = -2.30$, `3/3` wins).
- **vs. `f3_kda_rnope` (Standard Residual):** `2K` **`-0.879 ± 0.177`** (`p = 0.0133*`, $d_z = -4.96$, W `0.25`, `3/3` wins) | `4K` **`-0.826 ± 0.062`** (`p = 0.0019**`, $d_z = -13.27$, `3/3` wins) | `16K` `-1.381 ± 2.165` (`p = 0.3842`, `2/3` wins).
- **vs. `mhc_kda` (Sinkhorn mHC, `m=4`):** `2K` `-1.025 ± 0.452` (`p = 0.0592`, $d_z = -2.27$, W `0.25`, `3/3` wins) | `4K` **`-0.957 ± 0.363`** (`p = 0.0448*`) | `8K` **`-1.402 ± 0.097`** (`p = 0.0016**`) | `16K` **`-2.247 ± 0.214`** (`p = 0.0030**`, $d_z = -10.52$, `3/3` wins).
- **vs. `static4hc_kda` (Static 4-HC, `m=4`):** `2K` `-0.350 ± 0.164` (`p = 0.0664`, $d_z = -2.13$, W `0.25`, `3/3` wins) | `4K` **`-0.378 ± 0.117`** (`p = 0.0302*`, $d_z = -3.25$, `3/3` wins) | `16K` `-0.028 ± 0.773` (`p = 0.9551`, statistically tied).

### Efficiency & Stability (A100-SXM4-80GB `seed=42` Reference + 3-Seed Peak VRAM)

*Hardware Note: Confirmation seeds ran across heterogeneous GPUs (NVIDIA A100-SXM4-80GB and RTX PRO 6000 96 GB); mathematical quality (`val_ppl`, cache parity) and peak VRAM are hardware-invariant, while throughput columns report the strictly apples-to-apples homogeneous A100-SXM4-80GB (`seed=42`) reference.*

| Arm | Peak VRAM (GB, 3-seed) | A100 Train (`tok/s`) | A100 `B=1` Decode (`tok/s`) | Max QK Logit (mean) | QK-Clip Triggers |
|---|---:|---:|---:|---:|---:|
| **`block_attnres_kda`** | 32.94 ± 0.51 | 40,483 | 27.1 | 15.92 | 0 |
| `static4hc_kda` | 21.72 ± 0.00 | 52,358 | 29.3 | 15.71 | 0 |
| `f3_kda_rnope` | 18.64 ± 0.03 | 52,607 | 35.8 | 17.53 | 0 |
| `mhc_kda` | 29.72 ± 0.03 | 40,935 | 15.6 | 17.01 | 0 |
| `e0_baseline` | 11.83 ± 0.00 | 88,178 | 67.5 | 17.94 | 0 |

![AttnDelta-125M Fixed-Span Context Extrapolation (3-Seed Final)](../figures/fig1_context_extrapolation.png)

![AttnDelta-125M Efficiency & Memory Pareto Trade-Offs (3-Seed Final)](../figures/fig2_pareto_efficiency.png)

![AttnDelta-125M Training Convergence (PolarExpress-NorMuon, 3-Seed Final)](../figures/fig3_training_convergence.png)

---

## Loading Checkpoints

```bash
pip install "attndelta @ git+https://github.com/antondziuin/AttnDelta.git"
```

```python
import json
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model
from attndelta import AttnDeltaConfig, AttnDeltaModel

# Load the root flagship checkpoint (block_attnres_kda_seed43, 2K PPL = 32.768)
# Or pass "checkpoints/<arm>_seed<S>/config.json" & ".../model.safetensors" for any ablation arm
cfg_path = hf_hub_download("AntonDziuin/AttnDelta-125M", "config.json")
wt_path = hf_hub_download("AntonDziuin/AttnDelta-125M", "model.safetensors")

with open(cfg_path, encoding="utf-8") as f:
    cfg = AttnDeltaConfig.from_dict(json.load(f))
model = AttnDeltaModel(cfg).to(torch.bfloat16).eval()
load_model(model, wt_path, strict=True)  # exact tied-embedding reload (0 missing/unexpected keys)

prompt = torch.randint(0, cfg.vocab_size, (1, 64))
with torch.no_grad():
    logits, cache = model(prompt, use_cache=True)
    next_tok = logits[:, -1:, :].argmax(dim=-1)
    for _ in range(16):
        step_logits, cache = model(next_tok, past_key_values=cache, use_cache=True)
        next_tok = step_logits[:, -1:, :].argmax(dim=-1)
```

---

## Checkpoints & SHA-256 Checksums

Every `model.safetensors` file is bit-verified (`max_abs_diff = 0.0` on all weights and forward logits vs. original training `.pt` checkpoints):

| File | Arm / Seed | `2K` / `16K` PPL | Size | SHA-256 |
|---|---|---|---:|---|
| `model.safetensors` *(root)* | `block_attnres_kda` / 43 | `32.768` / `39.118` | `264,445,872 B` | `090ffad1149b1d81480cec1cc163a811706cd5ddf6ad2540668c6b5d9767a136` |
| `config.json` *(root)* | `block_attnres_kda` / 43 | — | `968 B` | `1ee92a4f2da8dea068bf765df7c47bec3571e2c81b39fc926fdd7f227738d68a` |
| `checkpoints/block_attnres_kda_seed42/model.safetensors` | `block_attnres_kda` / 42 | `33.118` / `36.897` | `264,445,872 B` | `4a1765c0b28adbf5fe4562276a4ce2cd87dfaf287066cf324fb1414e97b79b8e` |
| `checkpoints/block_attnres_kda_seed43/model.safetensors` | `block_attnres_kda` / 43 | `32.768` / `39.118` | `264,445,872 B` | `090ffad1149b1d81480cec1cc163a811706cd5ddf6ad2540668c6b5d9767a136` |
| `checkpoints/block_attnres_kda_seed44/model.safetensors` | `block_attnres_kda` / 44 | `32.971` / `38.495` | `264,445,872 B` | `bfc2f9cb977671c65e703a2771ff66ae324b99c9ae3dd484faf3fb281d8fca8e` |
| `checkpoints/static4hc_kda_seed42/model.safetensors` | `static4hc_kda` / 42 | `33.591` / `37.815` | `264,372,632 B` | `1fbdd7dddf6c4d405e810698cfdf5be24391e2b1504e48acce85d1d51a4876eb` |
| `checkpoints/f3_kda_rnope_seed42/model.safetensors` | `f3_kda_rnope` / 42 | `34.190` / `37.987` | `264,364,592 B` | `78e7bfcb2431ef1001d158f5b7677ce6c29321aee01a10a662fa93a08ce8c32a` |
| `checkpoints/mhc_kda_seed42/model.safetensors` | `mhc_kda` / 42 | `33.913` / `39.183` | `264,642,056 B` | `4e9bcc9f40aea2ce6fbd9fa8e8786449d411228f77c896df67d593f3cfd405c0` |
| `checkpoints/e0_baseline_seed42/model.safetensors` | `e0_baseline` / 42 | `34.634` / `112.116` | `247,221,400 B` | `8af4d20d9ecf037d2c0a4b94aa454dae8fbbf5bf0336b3db91fd5abbd62cba49` |

---

## Intended Use & Limitations

`AttnDelta-125M` is a **research base language model** trained on `250M` tokens (`125M`-class scale) for controlled architectural ablation of hybrid linear-attention mixers, depth residual topologies, and zero-shot context length extrapolation. It is **not** instruction-tuned, safety-aligned, or intended for production deployment without further pretraining and post-training.
