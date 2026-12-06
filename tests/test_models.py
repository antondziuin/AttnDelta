"""
Unit tests for AttnDelta model architectures, all 5 canonical arms, CPU fallbacks,
exact 125M parameter-count checkpoint compatibility, and PolarExpressNorMuon routing.
"""

from __future__ import annotations

import math

import pytest
import torch

from attndelta import (
    CANONICAL_ARMS,
    AttnDeltaConfig,
    AttnDeltaModel,
    NextLLMv2,
    NextLLMv2Config,
    PolarExpressNorMuon,
    build_attndelta_arm,
    wsd_lr_scale,
)
from attndelta.models.attndelta import sinkhorn_knopp_birkhoff
from attndelta.triton_kernels import triton_hc_post, triton_hc_pre, triton_wy_chunk_scan
from attndelta.triton_wy_inv import triton_wy_inv_64


def _tiny_cfg_for_arm(arm: str, use_complex_kda: bool = True, attn_mode: str = "rnope_gated") -> AttnDeltaConfig:
    """Tiny 4-layer CPU-fast config preserving every structural mechanism of each arm."""
    base = build_attndelta_arm(
        arm=arm,
        scale="52m",
        attn_mode=attn_mode,
        use_complex_kda=use_complex_kda,
        max_seq_len=512,
        vocab_size=256,
    )
    base.d_model = 64
    base.n_heads = 4
    base.n_layers = 4
    base.kda_chunk_size = 16
    base.kda_low_rank_gate = 16
    base.kda_use_fla = False
    base.use_triton = False
    base.attnres_num_blocks = 4
    base.swa_window = 32
    return base


@pytest.mark.parametrize("arm", CANONICAL_ARMS)
def test_canonical_arm_forward_backward_and_loss(arm: str) -> None:
    torch.manual_seed(42)
    cfg = _tiny_cfg_for_arm(arm)
    model = AttnDeltaModel(cfg)
    B, T = 2, 36
    x = torch.randint(0, cfg.vocab_size, (B, T))
    y = torch.randint(0, cfg.vocab_size, (B, T))

    logits = model(x)
    assert logits.shape == (B, T, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    loss = model.compute_loss(x, y, use_cce=False)
    assert loss.ndim == 0 and math.isfinite(float(loss.item()))
    assert model._last_ce_backend == "chunked_ce"

    loss.backward()
    # In Block-AttnRes, sublayer 0 has len(blocks)==1 (b_0 only), so attnres_reads.0.* is an identity pass-through.
    allowed_no_grad = {"attnres_reads.0.key_norm.weight", "attnres_reads.0.query"} if arm == "block_attnres_kda" else set()
    missing_grads = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            if name not in allowed_no_grad:
                missing_grads.append(name)
        else:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arm}:{name}"
    assert not missing_grads, f"Unexpected missing grads in {arm}: {missing_grads}"


def test_real_kda_and_swa_flex_fallback() -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg_for_arm("block_attnres_kda", use_complex_kda=False, attn_mode="swa_flex")
    model = AttnDeltaModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 48))
    y = torch.randint(0, cfg.vocab_size, (2, 48))
    loss = model.compute_loss(x, y, use_cce=False)
    loss.backward()
    assert math.isfinite(float(loss.item()))


def test_exact_125m_parameter_counts_match_trained_checkpoints() -> None:
    """Verify exact parameter count parity with A100/RTX PRO 6000 trained 125M checkpoints."""
    expected_total = {
        "e0_baseline": 123_605_760,
        "f3_kda_rnope": 132_170_412,
        "static4hc_kda": 132_170_988,
        "block_attnres_kda": 132_208_812,
        "mhc_kda": 132_300_084,
    }
    for arm, want in expected_total.items():
        cfg = build_attndelta_arm(arm, scale="125m")
        with torch.device("meta"):
            model = AttnDeltaModel(cfg)
            counts = model.count_parameters()
        assert counts["total"] == want, f"{arm}: got {counts['total']:,}, expected {want:,}"


def test_config_roundtrip_and_nextllm_aliases() -> None:
    cfg = build_attndelta_arm("block_attnres_kda", scale="52m")
    d = cfg.to_dict()
    cfg2 = AttnDeltaConfig.from_dict(d)
    assert cfg2 == cfg
    assert NextLLMv2Config is AttnDeltaConfig
    assert NextLLMv2 is AttnDeltaModel


def test_sinkhorn_birkhoff_doubly_stochastic() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 4, 4)
    M = sinkhorn_knopp_birkhoff(logits, n_iters=15)
    assert torch.allclose(M.sum(dim=-1), torch.ones(2, 5, 4), atol=1e-4)
    assert torch.allclose(M.sum(dim=-2), torch.ones(2, 5, 4), atol=1e-4)
    assert (M >= 0).all()


def test_cpu_kernel_fallbacks_math() -> None:
    torch.manual_seed(11)
    # 1. triton_wy_inv_64 CPU fallback: (I + L) @ A == I
    L = torch.tril(torch.randn(3, 64, 64) * 0.05, diagonal=-1)
    A = triton_wy_inv_64(L)
    eye = torch.eye(64).expand_as(L)
    assert torch.allclose((eye + L) @ A, eye, atol=1e-5)

    # 2. HC pre/post CPU fallbacks
    H = torch.randn(2, 5, 4, 32)
    alpha = torch.softmax(torch.randn(2, 5, 4), dim=-1)
    A_hc = sinkhorn_knopp_birkhoff(torch.randn(2, 5, 4, 4))
    beta = torch.sigmoid(torch.randn(2, 5, 4))
    y = torch.randn(2, 5, 32)
    pre = triton_hc_pre(H, alpha)
    post = triton_hc_post(H, A_hc, beta, y)
    assert pre.shape == (2, 5, 32)
    assert post.shape == (2, 5, 4, 32)

    # 3. WY chunk scan CPU fallback
    U = torch.randn(4, 3, 16, 16)
    P = torch.randn(4, 3, 16, 16) * 0.1
    K_dec = torch.randn(4, 3, 16, 16) * 0.1
    gamma = torch.full((4, 3), 0.9)
    W_hist, Delta, W_final = triton_wy_chunk_scan(U, P, K_dec, gamma)
    assert W_hist.shape == (4, 3, 16, 16)
    assert Delta.shape == (4, 3, 16, 16)
    assert W_final.shape == (4, 16, 16)


@pytest.mark.parametrize("arm", CANONICAL_ARMS)
def test_polar_express_normuon_routing_and_step(arm: str) -> None:
    torch.manual_seed(123)
    cfg = _tiny_cfg_for_arm(arm)
    model = AttnDeltaModel(cfg)
    opt = PolarExpressNorMuon(model, muon_lr=0.018, adam_lr=6e-4, qk_clip_tau=100.0)

    # Strict routing check: no embeddings, norms, biases, convs, or gates in Muon
    forbidden = (
        "tok_emb", "lm_head", "norm", "bias", "short_conv", "canon_c",
        "attn_out_gate", "proj_beta", "alpha_up", "theta_up", "hc_", "static_", "dyn_proj", "attnres", "query",
    )
    leaked = [n for n in opt.muon_names if any(tok in n.lower() for tok in forbidden)]
    assert not leaked, f"Leaked params in Muon for {arm}: {leaked}"
    assert len(opt.muon_params) > 0

    x = torch.randint(0, cfg.vocab_size, (2, 24))
    y = torch.randint(0, cfg.vocab_size, (2, 24))
    opt.zero_grad()
    loss = model.compute_loss(x, y, use_cce=False)
    loss.backward()
    opt.step(model=model)
    assert opt.step_count == 1
    assert opt.last_max_qk_logit > 0.0

    # Verify QK-Clip actually rescales offending heads when tau is tight
    opt.zero_grad()
    loss2 = model.compute_loss(x, y, use_cce=False)
    loss2.backward()
    triggered = opt.apply_qk_clip(model, tau=1e-3)
    assert triggered > 0


def test_wsd_lr_schedule_bounds() -> None:
    assert wsd_lr_scale(0, 100, 10) == pytest.approx(0.1)
    assert wsd_lr_scale(9, 100, 10) == pytest.approx(1.0)
    assert wsd_lr_scale(50, 100, 10) == pytest.approx(1.0)
    assert wsd_lr_scale(100, 100, 10, min_scale=0.02) == pytest.approx(0.02)
