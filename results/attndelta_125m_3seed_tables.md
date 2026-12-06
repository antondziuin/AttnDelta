# AttnDelta-125M 3-Seed Ablation Summary Tables

- **Status:** COMPLETE (15/15 runs)
- **Generated:** `2026-12-06 18:08:25`
- **Evaluation Protocol:** Fixed-span zero-confound FineWeb-Edu validation (`131,072` identical target tokens across `1K, 2K, 4K, 8K, 16K`), `250M` training tokens (`1,908` steps), PolarExpress-NorMuon + WSD `1 - sqrt(prog)` cooldown.

## 1. Fixed-Span Context Extrapolation Perplexity (`mean ± std` across seeds)

| Arm | Seeds | Params (M) | 1K PPL | **2K PPL (Train L)** | 4K PPL | 8K PPL | **16K PPL (8x Extrap)** | Cache Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `block_attnres_kda` | 3/3 | 132.21 | 34.16 ± 0.18 | **32.95 ± 0.18** | 32.90 ± 0.16 | 34.99 ± 0.48 | **38.17 ± 1.15** | 3/3 PASS |
| `static4hc_kda` | 3/3 | 132.17 | 34.55 ± 0.25 | **33.30 ± 0.25** | 33.28 ± 0.19 | 35.16 ± 0.06 | **38.20 ± 0.42** | 3/3 PASS |
| `mhc_kda` | 3/3 | 132.30 | 35.21 ± 0.32 | **33.98 ± 0.31** | 33.86 ± 0.23 | 36.39 ± 0.42 | **40.42 ± 1.19** | 3/3 PASS |
| `f3_kda_rnope` | 3/3 | 132.17 | 35.04 ± 0.33 | **33.83 ± 0.31** | 33.73 ± 0.21 | 36.02 ± 1.16 | **39.55 ± 2.28** | 3/3 PASS |
| `e0_baseline` | 3/3 | 123.61 | 35.73 ± 0.10 | **34.53 ± 0.10** | 34.94 ± 0.05 | 39.59 ± 0.30 | **114.85 ± 33.71** | 3/3 PASS |

## 2. Efficiency & Stability (Apples-to-Apples A100-SXM4-80GB `seed=42` + Multi-Seed Peak VRAM)

| Arm | Peak VRAM (GB, mean ± std) | A100-80GB Train (`tok/s`) | A100-80GB Decode `B=1` (`tok/s`) | Max QK Logit (mean) | QK-Clip Triggers |
|---|---:|---:|---:|---:|---:|
| `block_attnres_kda` | 32.94 ± 0.51 | 40,483 | 27.1 | 15.92 | 0 |
| `static4hc_kda` | 21.72 ± 0.00 | 52,358 | 29.3 | 15.71 | 0 |
| `mhc_kda` | 29.72 ± 0.03 | 40,935 | 15.6 | 17.01 | 0 |
| `f3_kda_rnope` | 18.64 ± 0.03 | 52,607 | 35.8 | 17.53 | 0 |
| `e0_baseline` | 11.83 ± 0.00 | 88,178 | 67.5 | 17.94 | 0 |

## 3. Paired Significance Tests (`A - B`, negative = `A` lower PPL; matched by seed)

*Note: For `n = 3` paired seeds, the exact two-sided Wilcoxon signed-rank test has a discrete minimum possible p-value of `2^{-(3-1)} = 0.25`. We therefore report paired `mean ± std`, two-sided paired Student t-test `p`, exact Wilcoxon `p`, Cohen's `d_z`, and seed win-rate (`wins/n`).*

| Comparison (`A` vs `B`) | `n` | `2K` ΔPPL (`t`-test `p` / Wilcoxon `p`) | `4K` ΔPPL (`t`-test `p`) | `16K` ΔPPL (`t`-test `p`) | `2K` Wins |
|---|---:|---|---|---|---:|
| `block_attnres_kda` vs `e0_baseline` | 3 | -1.582 ± 0.167 (p=0.0037 / W p=0.2500) | -2.036 ± 0.116 (p=0.0011) | -76.681 ± 33.339 (p=0.0576) | 3/3 |
| `block_attnres_kda` vs `f3_kda_rnope` | 3 | -0.879 ± 0.177 (p=0.0133 / W p=0.2500) | -0.826 ± 0.062 (p=0.0019) | -1.381 ± 2.165 (p=0.3842) | 3/3 |
| `block_attnres_kda` vs `mhc_kda` | 3 | -1.025 ± 0.452 (p=0.0592 / W p=0.2500) | -0.957 ± 0.363 (p=0.0448) | -2.247 ± 0.214 (p=0.0030) | 3/3 |
| `block_attnres_kda` vs `static4hc_kda` | 3 | -0.350 ± 0.164 (p=0.0664 / W p=0.2500) | -0.378 ± 0.117 (p=0.0302) | -0.028 ± 0.773 (p=0.9551) | 3/3 |
| `static4hc_kda` vs `f3_kda_rnope` | 3 | -0.529 ± 0.090 (p=0.0095 / W p=0.2500) | -0.448 ± 0.082 (p=0.0110) | -1.353 ± 2.330 (p=0.4204) | 3/3 |
| `static4hc_kda` vs `e0_baseline` | 3 | -1.232 ± 0.167 (p=0.0060 / W p=0.2500) | -1.658 ± 0.149 (p=0.0027) | -76.652 ± 33.433 (p=0.0580) | 3/3 |
| `mhc_kda` vs `f3_kda_rnope` | 3 | +0.146 ± 0.505 (p=0.6662 / W p=0.7500) | +0.130 ± 0.381 (p=0.6132) | +0.866 ± 2.378 (p=0.5927) | 1/3 |
| `mhc_kda` vs `e0_baseline` | 3 | -0.557 ± 0.287 (p=0.0784 / W p=0.2500) | -1.079 ± 0.257 (p=0.0184) | -74.433 ± 33.129 (p=0.0601) | 3/3 |
| `f3_kda_rnope` vs `e0_baseline` | 3 | -0.703 ± 0.245 (p=0.0381 / W p=0.2500) | -1.210 ± 0.158 (p=0.0057) | -75.299 ± 35.479 (p=0.0667) | 3/3 |
