"""
Cache-parity and fixed-span long-context evaluator unit tests for AttnDelta.
Proves exact numerical equivalence between parallel chunkwise WY forward and
O(1)-memory incremental decode (`use_cache=True`) across all 5 canonical arms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from attndelta import (
    CANONICAL_ARMS,
    AttnDeltaModel,
    MemmapTokenStream,
    bench_cache_parity_and_decode,
    build_attndelta_arm,
    eval_fixed_span_context_ppl,
)


def _tiny_cfg(arm: str, attn_mode: str = "rnope_gated", use_complex_kda: bool = True):
    cfg = build_attndelta_arm(
        arm=arm,
        scale="52m",
        attn_mode=attn_mode,
        use_complex_kda=use_complex_kda,
        max_seq_len=256,
        vocab_size=256,
    )
    cfg.d_model = 64
    cfg.n_heads = 4
    cfg.n_layers = 4
    cfg.kda_chunk_size = 16
    cfg.kda_low_rank_gate = 16
    cfg.kda_use_fla = False
    cfg.use_triton = False
    cfg.attnres_num_blocks = 4
    cfg.swa_window = 16
    return cfg


@pytest.mark.parametrize("arm", CANONICAL_ARMS)
@pytest.mark.parametrize("prefill_len,decode_steps", [(16, 6), (21, 7)])
def test_cache_parity_all_canonical_arms(arm: str, prefill_len: int, decode_steps: int) -> None:
    torch.manual_seed(42)
    cfg = _tiny_cfg(arm)
    model = AttnDeltaModel(cfg).eval()
    res = bench_cache_parity_and_decode(
        model,
        device=torch.device("cpu"),
        prefill_len=prefill_len,
        decode_steps=decode_steps,
        bench_decode_steps=4,
        use_bf16=False,
        parity_tol=1e-4,
    )
    assert res["cache_parity_pass"], f"Cache parity failed for {arm} ({prefill_len}+{decode_steps}): {res}"
    assert res["cache_max_abs_diff"] < 1e-4
    assert res["decode_b1_tok_s"] > 0.0


def test_cache_parity_swa_flex_rolling_window() -> None:
    """Verify rolling KV cache eviction matches parallel SWA beyond swa_window=16."""
    torch.manual_seed(99)
    cfg = _tiny_cfg("block_attnres_kda", attn_mode="swa_flex", use_complex_kda=False)
    model = AttnDeltaModel(cfg).eval()
    res = bench_cache_parity_and_decode(
        model,
        device=torch.device("cpu"),
        prefill_len=22,
        decode_steps=6,
        bench_decode_steps=4,
        use_bf16=False,
        parity_tol=1e-4,
    )
    assert res["cache_parity_pass"], f"SWA rolling cache parity failed: {res}"


def test_fixed_span_evaluator_exact_token_identity(tmp_path: Path) -> None:
    """Verify fixed-span evaluator scores the exact same number of target tokens across all lengths."""
    rng = np.random.default_rng(2026)
    tokens = rng.integers(0, 256, size=2048, dtype=np.uint16)
    bin_path = tmp_path / "val_synth.bin"
    bin_path.write_bytes(tokens.tobytes())

    val_mm = MemmapTokenStream(bin_path)
    torch.manual_seed(42)
    cfg = _tiny_cfg("block_attnres_kda")
    model = AttnDeltaModel(cfg).eval()

    res = eval_fixed_span_context_ppl(
        model,
        val_mm,
        lengths=[16, 32, 64],
        device=torch.device("cpu"),
        num_spans=3,
        use_bf16=False,
        use_cce=False,
    )
    assert res["num_spans"] == 3
    assert res["fixed_span_tokens"] == 3 * 64
    for L in ("16", "32", "64"):
        assert res["lengths"][L]["tokens"] == 3 * 64
        assert res["lengths"][L]["ppl"] > 1.0
        assert f"ppl_{L}" in res and f"loss_{L}" in res
