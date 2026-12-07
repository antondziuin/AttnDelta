"""
CUDA / BF16 GPU tests for AttnDelta (`@pytest.mark.gpu`).

Covers:
  - BF16 autocast forward + backward + finite gradients across all 5 canonical arms
  - Cached vs naive DepthAttnRead equivalence in CUDA BF16
  - Standard & long-prefill (`4K = 4,096` tokens) hybrid KDA + KV cache parity on CUDA
  - CUDA `model.generate()` greedy parity vs uncached recompute
"""

from __future__ import annotations

import math

import pytest
import torch

from attndelta import (
    CANONICAL_ARMS,
    AttnDeltaConfig,
    AttnDeltaModel,
    bench_cache_parity_and_decode,
    build_attndelta_arm,
)
from attndelta.models.attndelta import DepthAttnRead

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available"),
]


def _gpu_tiny_cfg(arm: str, max_seq_len: int = 4608) -> AttnDeltaConfig:
    cfg = build_attndelta_arm(
        arm=arm,
        scale="52m",
        attn_mode="rnope_gated",
        use_complex_kda=True,
        max_seq_len=max_seq_len,
        vocab_size=256,
    )
    cfg.d_model = 128
    cfg.n_heads = 4
    cfg.n_layers = 4
    cfg.kda_chunk_size = 64
    cfg.kda_low_rank_gate = 16
    cfg.attnres_num_blocks = 4
    return cfg


@pytest.mark.parametrize("arm", CANONICAL_ARMS)
def test_gpu_bf16_forward_backward_all_canonical_arms(arm: str) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    cfg = _gpu_tiny_cfg(arm, max_seq_len=512)
    model = AttnDeltaModel(cfg).to(device)
    x = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 128), device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model.compute_loss(x, y, use_cce=True)
    assert math.isfinite(float(loss.item()))
    loss.backward()

    allowed_no_grad = {"attnres_reads.0.key_norm.weight", "attnres_reads.0.query"} if arm == "block_attnres_kda" else set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            assert name in allowed_no_grad, f"Missing grad on {arm}:{name}"
        else:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {arm}:{name}"


def test_gpu_bf16_depth_attn_read_cached_vs_naive() -> None:
    torch.manual_seed(101)
    device = torch.device("cuda")
    d_model = 128
    read = DepthAttnRead(d_model).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        read.query.normal_(0.0, 0.4)
        read.key_norm.weight.uniform_(0.6, 1.4)

    blocks = [torch.randn(2, 64, d_model, device=device, dtype=torch.bfloat16) for _ in range(6)]
    normed = [DepthAttnRead.unit_rms_norm(b, read.key_norm.eps) for b in blocks]

    with torch.no_grad():
        out_cached = read(blocks, normed_blocks=normed)
        stacked = torch.stack(blocks, dim=0)
        keys = read.key_norm(stacked)
        logits = torch.einsum("kbtd,d->kbt", keys.float(), read.query.float()) * read.scale
        weights = torch.softmax(logits, dim=0).to(stacked.dtype).unsqueeze(-1)
        out_naive = (weights * stacked).sum(dim=0)

    max_diff = (out_cached.float() - out_naive.float()).abs().max().item()
    assert max_diff < 2e-2, f"CUDA BF16 DepthAttnRead cached vs naive max_diff={max_diff}"


@pytest.mark.parametrize("arm", ("block_attnres_kda", "e0_baseline"))
def test_gpu_long_4k_prefill_cache_parity_and_bf16_decode(arm: str) -> None:
    """Verify exact hybrid KDA + KV cache parity at 4K (4,096-token) long prefill on CUDA."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    cfg = _gpu_tiny_cfg(arm, max_seq_len=4608)
    model = AttnDeltaModel(cfg).to(device).eval()

    # 1. FP32 4K long-prefill cache parity (4,096 prefill + 8 incremental decode steps)
    res_fp32 = bench_cache_parity_and_decode(
        model,
        device=device,
        prefill_len=4096,
        decode_steps=8,
        bench_decode_steps=4,
        use_bf16=False,
        parity_tol=5e-3,
    )
    assert res_fp32["cache_parity_pass"], f"CUDA FP32 4K cache parity failed for {arm}: {res_fp32}"

    # 2. BF16 CUDA cache parity (512 prefill + 8 decode steps; looser tol for BF16 rounding)
    res_bf16 = bench_cache_parity_and_decode(
        model,
        device=device,
        prefill_len=512,
        decode_steps=8,
        bench_decode_steps=4,
        use_bf16=True,
        parity_tol=5e-2,
    )
    assert res_bf16["cache_parity_pass"], f"CUDA BF16 cache parity failed for {arm}: {res_bf16}"


def test_gpu_generate_greedy_matches_uncached() -> None:
    torch.manual_seed(9)
    device = torch.device("cuda")
    cfg = _gpu_tiny_cfg("block_attnres_kda", max_seq_len=512)
    model = AttnDeltaModel(cfg).to(device).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 70), device=device)

    out_gen = model.generate(prompt, max_new_tokens=6, do_sample=False)
    ref_seq = prompt.clone()
    with torch.no_grad():
        for _ in range(6):
            nxt = model(ref_seq)[:, -1, :].argmax(dim=-1, keepdim=True)
            ref_seq = torch.cat([ref_seq, nxt], dim=1)
    assert torch.equal(out_gen, ref_seq)
