# AttnDelta-125M 3-Seed Ablation Summary Tables

- **Status:** COMPLETE (15/15 runs)
- **Generated:** `2026-12-07 02:27:29`
- **Evaluation Protocol:** Fixed-span paired FineWeb-Edu validation (`131,072` identical target tokens across `1K, 2K, 4K, 8K, 16K`), `250M` training tokens (`1,908` steps), PolarExpress-NorMuon + WSD `1 - sqrt(prog)` cooldown.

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

*Note: With `n = 3` paired seeds (`df = 2`, $t_{0.975,2} = 4.303$), the exact two-sided Wilcoxon signed-rank test has discrete minimum $p = 2^{-(3-1)} = 0.25$, and very large Cohen's $|d_z|$ values reflect small-sample variance estimation. Holm-Bonferroni correction at $\alpha = 0.05$: **2/30** survive across the 30 headline comparisons (`6 × 5` lengths) and **1/45** across all 45 comparisons (`9 × 5`).*

| Comparison (`A` vs `B`) | `n` | `2K` ΔPPL [95% CI] (raw `p` / Holm-30 `p`) | `4K` ΔPPL [95% CI] (raw `p` / Holm-30 `p`) | `16K` ΔPPL [95% CI] (raw `p`) | `2K` Wins |
|---|---:|---|---|---|---:|
| `block_attnres_kda` vs `e0_baseline` | 3 | -1.582 [-2.00, -1.17] (p=0.0037 / H30=0.0919) | -2.036 [-2.33, -1.75] (p=0.0011 / H30=0.0326) | -76.681 [-159.50, +6.14] (p=0.0576) | 3/3 |
| `block_attnres_kda` vs `f3_kda_rnope` | 3 | -0.879 [-1.32, -0.44] (p=0.0133 / H30=0.2785) | -0.826 [-0.98, -0.67] (p=0.0019 / H30=0.0529) | -1.381 [-6.76, +4.00] (p=0.3842) | 3/3 |
| `block_attnres_kda` vs `mhc_kda` | 3 | -1.025 [-2.15, +0.10] (p=0.0592 / H30=0.8434) | -0.957 [-1.86, -0.05] (p=0.0448 / H30=0.7622) | -2.247 [-2.78, -1.72] (p=0.0030) | 3/3 |
| `block_attnres_kda` vs `static4hc_kda` | 3 | -0.350 [-0.76, +0.06] (p=0.0664 / H30=0.8434) | -0.378 [-0.67, -0.09] (p=0.0302 / H30=0.5435) | -0.028 [-1.95, +1.89] (p=0.9551) | 3/3 |
| `static4hc_kda` vs `f3_kda_rnope` | 3 | -0.529 [-0.75, -0.31] (p=0.0095 / H30=0.2238) | -0.448 [-0.65, -0.24] (p=0.0110 / H30=0.2421) | -1.353 [-7.14, +4.43] (p=0.4204) | 3/3 |
| `static4hc_kda` vs `e0_baseline` | 3 | -1.232 [-1.65, -0.82] (p=0.0060) | -1.658 [-2.03, -1.29] (p=0.0027) | -76.652 [-159.70, +6.40] (p=0.0580) | 3/3 |
| `mhc_kda` vs `f3_kda_rnope` | 3 | +0.146 [-1.11, +1.40] (p=0.6662 / H30=1.0000) | +0.130 [-0.82, +1.08] (p=0.6132 / H30=1.0000) | +0.866 [-5.04, +6.77] (p=0.5927) | 1/3 |
| `mhc_kda` vs `e0_baseline` | 3 | -0.557 [-1.27, +0.16] (p=0.0784) | -1.079 [-1.72, -0.44] (p=0.0184) | -74.433 [-156.73, +7.86] (p=0.0601) | 3/3 |
| `f3_kda_rnope` vs `e0_baseline` | 3 | -0.703 [-1.31, -0.10] (p=0.0381) | -1.210 [-1.60, -0.82] (p=0.0057) | -75.299 [-163.43, +12.84] (p=0.0667) | 3/3 |
