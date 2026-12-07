# Changelog

All notable changes to **AttnDelta** are documented in this file.

## [1.0.2] - 2026-12-07

### Architecture, Inference & Reliability
- **`DepthAttnRead` Cached Block Normalization**: Compute parameter-free unit-RMS keys `unit_rms(b_k)` once when each Block-AttnRes block closes and contract with `gamma_i * q_i`, eliminating redundant `[K, B, T, D]` stacking and repeated RMSNorm passes across all 25 sublayer reads while maintaining 100% `v1.0.x` checkpoint compatibility (`key_norm.weight`, `query`).
- **`AttnDeltaModel.generate()` & Turnkey Demo**: Added autoregressive generation (greedy + temperature / top-k / top-p sampling with `eos_token_id` stopping) using the hybrid KDA-state + KV cache, plus runnable `examples/generate_demo.py` using GPT-2 `tiktoken`.
- **Warn-Once Fallback Diagnostics**: Replaced silent `except Exception` blocks in `apple_cce` and `fla_chunk_kda` fallback paths with warn-once `RuntimeWarning` emissions.
- **FP64 Accumulation Support for Autograd Testing**: Preserved `torch.float64` accumulators in `_ChunkedLMHeadCEFn`, `DepthAttnRead`, and `sinkhorn_knopp_birkhoff` when given FP64 inputs (zero behavior change for FP32/BF16), enabling exact `torch.autograd.gradcheck`.
- **Hardware & Kernel Provenance Logging**: `scripts/run_ablation.py` now records `torch_version`, `fla_version`, and `cce_version` alongside `gpu_name` in `summary.json`.

### Statistical Rigor & Documentation Calibration
- **Holm-Bonferroni & 95% CIs**: Added programmatic step-down Holm-Bonferroni adjusted p-values (across both the 30 headline tests and all 45 pairwise tests) and paired 95% confidence intervals ($df = 2$, $t_{0.975,2} = 4.303$) to `scripts/aggregate_3seed.py`, `results/attndelta_125m_3seed_summary.json`, `results/attndelta_125m_3seed_tables.md`, `README.md`, and `hf_cards/README_125m.md`.
- **Honest Tradeoff & Limitation Framing**: Surfaced the explicit compute/VRAM tradeoff (`AttnDelta` vs `F3` and `Static 4-HC`), documented the `mhc_static_diag_init = 1.5` Sinkhorn init (`diag ≈ 0.599 / off-diag ≈ 0.134`), `Static 4-HC` uniform `1/m` init, polar complex KDA parameterization (`alpha_t in (0.301, 1.0)` + `theta_t in (-pi, pi)` vs `arXiv:2609.24797`), hybrid decode cache (`9/12` `O(1)` KDA + `3/12` `O(T)` global KV = `75%` KV reduction), `E0` bundled-factor caveat, short `250M`-token horizon, `+16.0%` `4K -> 16K` / `+26.1%` `4K -> 32K` degradation, and external `fla==0.6.1` / `cut-cross-entropy==25.9.3` versions used during training.

### Testing & CI
- Added forward/backward equivalence tests for cached vs naive `DepthAttnRead` (plus cache parity), FP64 CPU `torch.autograd.gradcheck` tests, `model.generate()` unit tests, `@pytest.mark.gpu` CUDA/BF16 + `4K` long-prefill cache parity tests, and GitHub Actions CPU CI (`.github/workflows/ci.yml`).

## [1.0.1] - 2026-12-06
- Added `huggingface-hub>=0.23.0` to `pyproject.toml` and `requirements.txt`.
- Restored canonical Apache-2.0 `LICENSE` text with Appendix for GitHub SPDX detection.
- Added model card disclosures, `16K` statistical tie note vs `Static 4-HC`, and `use_cache=True` snippet.

## [1.0.0] - 2026-12-06
- Initial public release of `AttnDelta` code, Triton kernels, `PolarExpressNorMuon`, 15/15 3-seed study results, 300-DPI figures, and 7 verified BF16 `safetensors` checkpoints on `AntonDziuin/AttnDelta-125M`.
