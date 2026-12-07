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
from attndelta.models.attndelta import (
    DepthAttnRead,
    _ChunkedLMHeadCEFn,
    _WARNED_FALLBACKS,
    _warn_once,
    sinkhorn_knopp_birkhoff,
)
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


def _naive_depth_attn_read(read_mod: DepthAttnRead, blocks: list[torch.Tensor]) -> torch.Tensor:
    """Reference v1.0.1 naive DepthAttnRead (re-stacks and re-norms every block on every read)."""
    if len(blocks) == 1:
        return blocks[0]
    stacked = torch.stack(blocks, dim=0)
    keys = read_mod.key_norm(stacked)
    logits = torch.einsum("kbtd,d->kbt", keys.float(), read_mod.query.float()) * read_mod.scale
    weights = torch.softmax(logits, dim=0).to(stacked.dtype).unsqueeze(-1)
    return (weights * stacked).sum(dim=0)


def test_depth_attn_read_cached_vs_naive_forward_backward_equivalence() -> None:
    """Verify cached unit-RMS DepthAttnRead matches naive stack+renorm in forward and backward."""
    torch.manual_seed(2026)
    d_model = 64
    B, T, K = 2, 12, 5

    # 1. Module-level forward + backward equivalence with non-trivial learned query & key_norm.weight
    read_fast = DepthAttnRead(d_model)
    with torch.no_grad():
        read_fast.query.normal_(0.0, 0.5)
        read_fast.key_norm.weight.uniform_(0.5, 1.5)

    read_ref = DepthAttnRead(d_model)
    read_ref.load_state_dict(read_fast.state_dict())

    blocks_fast = [torch.randn(B, T, d_model, requires_grad=True) for _ in range(K)]
    blocks_ref = [b.detach().clone().requires_grad_(True) for b in blocks_fast]
    normed_fast = [DepthAttnRead.unit_rms_norm(b, read_fast.key_norm.eps) for b in blocks_fast]

    out_fast = read_fast(blocks_fast, normed_blocks=normed_fast)
    out_ref = _naive_depth_attn_read(read_ref, blocks_ref)
    assert torch.allclose(out_fast, out_ref, atol=1e-6, rtol=1e-5)

    grad_out = torch.randn_like(out_fast)
    out_fast.backward(grad_out)
    out_ref.backward(grad_out)

    assert torch.allclose(read_fast.query.grad, read_ref.query.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(read_fast.key_norm.weight.grad, read_ref.key_norm.weight.grad, atol=1e-5, rtol=1e-4)
    for bf, br in zip(blocks_fast, blocks_ref):
        assert torch.allclose(bf.grad, br.grad, atol=1e-5, rtol=1e-4)

    # 2. Full-model forward + backward equivalence (cached completed_normed vs naive DepthAttnRead)
    cfg = _tiny_cfg_for_arm("block_attnres_kda")
    m_fast = AttnDeltaModel(cfg)
    with torch.no_grad():
        for r in list(m_fast.attnres_reads) + [m_fast.attnres_final_read]:
            r.query.normal_(0.0, 0.3)
            r.key_norm.weight.uniform_(0.7, 1.3)
    m_ref = AttnDeltaModel(cfg)
    m_ref.load_state_dict(m_fast.state_dict())

    x = torch.randint(0, cfg.vocab_size, (2, 24))
    y = torch.randint(0, cfg.vocab_size, (2, 24))

    # Patch m_ref reads to invoke the naive reference implementation
    for r in list(m_ref.attnres_reads) + [m_ref.attnres_final_read]:
        r.forward = (lambda blocks, normed_blocks=None, _r=r: _naive_depth_attn_read(_r, blocks))  # type: ignore[method-assign]

    loss_fast = m_fast.compute_loss(x, y, use_cce=False)
    loss_ref = m_ref.compute_loss(x, y, use_cce=False)
    assert torch.allclose(loss_fast, loss_ref, atol=1e-5, rtol=1e-5)

    loss_fast.backward()
    loss_ref.backward()
    for (n1, p1), (n2, p2) in zip(m_fast.named_parameters(), m_ref.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch on {n1}"


def test_gradcheck_chunked_lm_head_ce_fp64() -> None:
    """Exact FP64 finite-difference gradcheck for custom _ChunkedLMHeadCEFn autograd."""
    torch.manual_seed(17)
    B, T, D, V = 2, 5, 6, 11
    hidden = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(V, D, dtype=torch.float64, requires_grad=True)
    targets = torch.randint(0, V, (B, T), dtype=torch.long)
    targets[0, 2] = -100  # verify ignore_index masking in both forward & backward
    targets[1, 4] = -100

    assert torch.autograd.gradcheck(
        lambda h, w: _ChunkedLMHeadCEFn.apply(h, w, targets, -100, 3),
        (hidden, weight),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_gradcheck_depth_attn_read_and_sinkhorn_fp64() -> None:
    """Exact FP64 finite-difference gradcheck for cached DepthAttnRead and Sinkhorn-Knopp."""
    torch.manual_seed(31)
    read = DepthAttnRead(8).double()
    with torch.no_grad():
        read.query.normal_(0.0, 0.4)
        read.key_norm.weight.uniform_(0.6, 1.4)

    b0 = torch.randn(1, 3, 8, dtype=torch.float64, requires_grad=True)
    b1 = torch.randn(1, 3, 8, dtype=torch.float64, requires_grad=True)
    b2 = torch.randn(1, 3, 8, dtype=torch.float64, requires_grad=True)

    def _read_fn(x0, x1, x2, q, kw):
        read.query.data.copy_(q.detach())
        # Functional check using cached unit_rms_norm
        eps = read.key_norm.eps
        nb = [DepthAttnRead.unit_rms_norm(t, eps) for t in (x0, x1, x2)]
        eff_q = (kw * q) * read.scale
        logits = torch.stack([torch.matmul(n, eff_q) for n in nb], dim=0)
        w = torch.softmax(logits, dim=0)
        return w[0].unsqueeze(-1) * x0 + w[1].unsqueeze(-1) * x1 + w[2].unsqueeze(-1) * x2

    q_in = read.query.detach().clone().requires_grad_(True)
    kw_in = read.key_norm.weight.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(_read_fn, (b0, b1, b2, q_in, kw_in), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Also gradcheck DepthAttnRead.forward directly w.r.t. block inputs
    assert torch.autograd.gradcheck(
        lambda x0, x1, x2: read(
            [x0, x1, x2],
            normed_blocks=[DepthAttnRead.unit_rms_norm(t, read.key_norm.eps) for t in (x0, x1, x2)],
        ),
        (b0, b1, b2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # Sinkhorn-Knopp Birkhoff projection FP64 gradcheck
    mhc_logits = torch.randn(1, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda z: sinkhorn_knopp_birkhoff(z, n_iters=6, eps=1e-9),
        (mhc_logits,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_generate_greedy_sampling_and_eos_stopping() -> None:
    """Verify AttnDeltaModel.generate() greedy parity vs uncached forward, top-p sampling & EOS stop."""
    torch.manual_seed(55)
    cfg = _tiny_cfg_for_arm("block_attnres_kda")
    model = AttnDeltaModel(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 12))

    # 1. max_new_tokens=0 returns prompt clone
    out0 = model.generate(prompt, max_new_tokens=0)
    assert torch.equal(out0, prompt)

    # 2. Greedy cached generate matches uncached full-recompute greedy step-by-step
    out_greedy = model.generate(prompt, max_new_tokens=6, do_sample=False)
    assert out_greedy.shape == (2, 18)
    ref_seq = prompt.clone()
    with torch.no_grad():
        for _ in range(6):
            logits = model(ref_seq)
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref_seq = torch.cat([ref_seq, nxt], dim=1)
    assert torch.equal(out_greedy, ref_seq)

    # 3. Seeded temperature + top-p + top-k sampling is deterministic and valid
    g1 = torch.Generator().manual_seed(777)
    g2 = torch.Generator().manual_seed(777)
    s1 = model.generate(prompt, max_new_tokens=5, do_sample=True, temperature=0.8, top_p=0.9, top_k=32, generator=g1)
    s2 = model.generate(prompt, max_new_tokens=5, do_sample=True, temperature=0.8, top_p=0.9, top_k=32, generator=g2)
    assert torch.equal(s1, s2)
    assert s1.shape == (2, 17)
    assert (s1 >= 0).all() and (s1 < cfg.vocab_size).all()

    # 4. EOS early stopping: force EOS token to be argmax at first step
    eos_id = int(out_greedy[0, 12].item())
    single_out = model.generate(prompt[:1], max_new_tokens=6, do_sample=False, eos_token_id=eos_id)
    assert single_out.shape == (1, 13) and int(single_out[0, -1].item()) == eos_id


def test_fallback_warn_once_emits_single_runtime_warning() -> None:
    """Verify _warn_once emits RuntimeWarning exactly once per fallback key."""
    import warnings

    key = "_unit_test_fallback_key"
    _WARNED_FALLBACKS.discard(key)
    try:
        with pytest.warns(RuntimeWarning, match="test fallback warning"):
            _warn_once(key, "test fallback warning")
        # Second call with same key must NOT warn again
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            _warn_once(key, "test fallback warning")
        assert len(rec) == 0
    finally:
        _WARNED_FALLBACKS.discard(key)
