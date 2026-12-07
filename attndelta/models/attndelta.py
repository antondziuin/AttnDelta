"""
AttnDelta Modular Architecture (`attndelta.models.attndelta`).

Combines:
  1. 3:1 Hybrid Sequence Mixers:
     - Polar Complex KDA Variant (inspired by KDA / Complex KDA, arXiv:2510.26692 /
       arXiv:2609.24797): strictly positive bounded channel-wise decay
       alpha_t in (exp(-max_neg_log_alpha), 1) ~= (0.301, 1.0) + data-dependent 2D
       polar phase rotations R(theta_t), theta_t in (-pi, pi) + Householder reflection
       gate beta_t in (0, 2) (contrasted with arXiv:2609.24797's signed real
       alpha in [-1, 1]), with automatic `fla` Triton fast path (algebraic
       cumulative-phase gauge reduction), fused Triton WY chunkwise inversion
       (`triton_wy_inv_64`) fallback, and O(1)-memory incremental decode state
       on the 9/12 KDA layers (`use_cache=True`).
     - Global RNoPE + Qwen Gated Attention (`attn_mode="rnope_gated"`,
       arXiv:2501.18795, arXiv:2505.06708) on 3/12 layers (indices 3, 7, 11) via
       FlashAttention `is_causal=True` (zero dense [T, T] mask; linear O(T) KV
       cache during decode — 75% KV-cache reduction overall) or compiled
       `flex_attention` SWA (`swa_flex`), with per-head QK-Norm, optional SATFormer
       V_0 value residual, and zero-memory MuonClip QK-Clip max-logit tracking.
  2. Residual Topologies (`residual_mode`):
     - `block_attnres`: Kimi Block Attention Residuals (arXiv:2603.15031, N=8 blocks)
       with cached per-block unit-RMS keys (no redundant stack/re-norm per read).
     - `mhc`: DeepSeek Sinkhorn-Knopp mHC (arXiv:2512.24880, m=4; note default
       `mhc_static_diag_init=1.5` gives Sinkhorn diag ~= 0.599 / off-diag ~= 0.134
       at init — inter-stream contraction ~0.47x/sublayer; near-identity requires ~6.0).
     - `static_4hc`: Static 4-stream Hyper-Connections (`dynamic=False`, m=4,
       uniform `static_alpha=1/m` init rather than arXiv:2409.19606's one-hot e_{k mod n}).
     - `dyn_4hc`: Dynamic 4-stream Hyper-Connections (`dynamic=True`, m=4)
     - `standard`: Single-stream pre-norm residual (`m=1`)
     - Optional Canon-C causal depthwise conv (`k=4`) before FFN with rolling decode cache.
  3. Zero-Logit-Materialization Loss:
     - Apple `cut_cross_entropy.linear_cross_entropy` on CUDA with exact autograd
       chunked cross-entropy fallback on CPU or when `cut_cross_entropy` is absent.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, RotaryEmbedding, SwiGLU, apply_rope
from ..triton_kernels import HAS_TRITON as _HAS_TRITON, triton_hc_post, triton_hc_pre
from ..triton_wy_inv import HAS_TRITON as _HAS_TRITON_WY_INV, triton_wy_inv_64

if _HAS_TRITON:
    import triton
    import triton.language as tl
else:
    triton = None  # type: ignore
    tl = None  # type: ignore

try:
    from fla.ops.kda import chunk_kda as _fla_chunk_kda  # type: ignore
    _HAS_FLA_KDA = True
except Exception:
    _fla_chunk_kda = None
    _HAS_FLA_KDA = False

try:
    from cut_cross_entropy import linear_cross_entropy as _apple_linear_ce  # type: ignore
    _HAS_APPLE_CCE = True
except Exception:
    _apple_linear_ce = None
    _HAS_APPLE_CCE = False

try:
    from torch.nn.attention.flex_attention import (
        create_block_mask as _flex_create_block_mask,
        flex_attention as _flex_attention_eager,
    )
    _HAS_FLEX_ATTN = True
except Exception:
    _flex_create_block_mask = None  # type: ignore
    _flex_attention_eager = None  # type: ignore
    _HAS_FLEX_ATTN = False

_COMPILED_FLEX_ATTN: Optional[Callable] = None
_WARNED_FALLBACKS: Set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    """Emit a RuntimeWarning at most once per process for optional fast-path fallbacks."""
    if key not in _WARNED_FALLBACKS:
        _WARNED_FALLBACKS.add(key)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)


def _get_flex_attention() -> Optional[Callable]:
    global _COMPILED_FLEX_ATTN
    if not _HAS_FLEX_ATTN or _flex_attention_eager is None:
        return None
    if _COMPILED_FLEX_ATTN is None:
        try:
            _COMPILED_FLEX_ATTN = torch.compile(_flex_attention_eager)
        except Exception:
            _COMPILED_FLEX_ATTN = _flex_attention_eager
    return _COMPILED_FLEX_ATTN


# ==============================================================================
# 0. Configuration & Cache Container
# ==============================================================================
@dataclass
class AttnDeltaConfig:
    """Configuration for AttnDelta causal language models and ablation arms."""

    name: str = "attndelta"
    vocab_size: int = 50304
    tie_embeddings: bool = True
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    ffn_mult: float = 8.0 / 3.0
    max_seq_len: int = 16384
    dropout: float = 0.0

    # Mixer topology: "attn" | "kda_3to1" | "kda_1to1" | "kda_only"
    mixer_mode: str = "kda_3to1"
    # Linear mixer options
    use_complex_kda: bool = True
    kda_chunk_size: int = 64
    kda_short_conv: bool = True
    kda_low_rank_gate: int = 64
    kda_max_neg_log_alpha: float = 1.2  # bounds decay alpha_t in (exp(-1.2), 1) ~= (0.301, 1.0)
    kda_use_fla: bool = True

    # Attention layer options: "rnope_gated" | "swa_flex"
    attn_mode: str = "rnope_gated"
    swa_window: int = 256
    qk_norm: bool = True
    gated_attention: bool = True
    attn_use_rope: Optional[bool] = None  # None -> auto (False for hybrid rnope_gated, True for swa_flex / pure attn)
    rope_base: float = 10000.0
    use_sat_v0: bool = False

    # Residual topology: "block_attnres" | "mhc" | "static_4hc" | "dyn_4hc" | "standard"
    residual_mode: str = "block_attnres"
    attnres_num_blocks: int = 8
    num_streams: int = 4
    mhc_sinkhorn_iters: int = 10
    # Kept 1.5 for v1.0.x checkpoint compatibility: after Sinkhorn-Knopp yields diag ~= 0.599 / off-diag ~= 0.134 (~0.47x contraction/sublayer; near-identity needs ~6.0)
    mhc_static_diag_init: float = 1.5
    use_triton: bool = True

    # Canon-C local causal conv (k=4) before FFN
    use_canon_c: bool = True

    def is_attn_layer(self, layer_idx: int) -> bool:
        if self.mixer_mode == "attn":
            return True
        if self.mixer_mode == "kda_only":
            return False
        if self.mixer_mode == "kda_1to1":
            return (layer_idx % 2) == 1
        # Default "kda_3to1": every 4th layer (3, 7, 11, ...) is attention
        return ((layer_idx + 1) % 4) == 0

    def resolved_attn_use_rope(self) -> bool:
        if self.attn_use_rope is not None:
            return bool(self.attn_use_rope)
        if self.mixer_mode == "attn":
            return True
        return self.attn_mode == "swa_flex"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttnDeltaConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid_fields})


class AttnDeltaCache:
    """Hybrid incremental decode cache: O(1) KDA state + k=4 conv buffers on 9/12 KDA layers,
    and linear O(T) KV cache on the 3/12 global RNoPE attention layers (75% KV reduction)."""

    def __init__(self, n_layers: int):
        self.n_layers = n_layers
        self.seq_len: int = 0
        self.layers: List[Dict[str, Optional[torch.Tensor]]] = [{} for _ in range(n_layers)]
        self.v0_cache: Optional[torch.Tensor] = None

    def get_layer(self, idx: int) -> Dict[str, Optional[torch.Tensor]]:
        return self.layers[idx]


# ==============================================================================
# 1. Exact Zero-Logit-Materialization Loss (Apple CCE + Exact Chunked Fallback)
# ==============================================================================
class _ChunkedLMHeadCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        D = hidden.shape[-1]
        h_flat = hidden.reshape(-1, D)
        y_flat = targets.reshape(-1)
        N = h_flat.size(0)
        w_cast = weight.to(h_flat.dtype)

        acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        ce_sum = torch.zeros((), device=hidden.device, dtype=acc_dtype)
        valid_count = torch.zeros((), device=hidden.device, dtype=acc_dtype)

        with torch.no_grad():
            for i in range(0, N, chunk_size):
                hc = h_flat[i : i + chunk_size]
                yc = y_flat[i : i + chunk_size]
                valid = yc != ignore_index
                if not valid.any():
                    continue
                logits = F.linear(hc, w_cast).to(acc_dtype)
                lse = torch.logsumexp(logits, dim=-1)
                yc_safe = yc.clamp(min=0)
                tgt = logits.gather(-1, yc_safe.unsqueeze(-1)).squeeze(-1)
                ce_sum += ((lse - tgt) * valid.to(acc_dtype)).sum()
                valid_count += valid.to(acc_dtype).sum()

        denom = valid_count.clamp(min=1.0)
        loss = ce_sum / denom
        ctx.save_for_backward(hidden, weight, targets, denom)
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hidden, weight, targets, denom = ctx.saved_tensors
        ignore_index = ctx.ignore_index
        chunk_size = ctx.chunk_size

        orig_shape = hidden.shape
        D = orig_shape[-1]
        h_flat = hidden.reshape(-1, D)
        y_flat = targets.reshape(-1)
        N = h_flat.size(0)
        acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        scale = grad_out.to(acc_dtype) / denom

        dh_flat = torch.zeros_like(h_flat)
        dw_acc = torch.zeros_like(weight, dtype=acc_dtype)
        w_cast = weight.to(h_flat.dtype)

        for i in range(0, N, chunk_size):
            hc = h_flat[i : i + chunk_size]
            yc = y_flat[i : i + chunk_size]
            valid = yc != ignore_index
            if not valid.any():
                continue
            logits = F.linear(hc, w_cast).to(acc_dtype)
            probs = torch.softmax(logits, dim=-1)
            yc_safe = yc.clamp(min=0)
            probs.scatter_add_(
                -1,
                yc_safe.unsqueeze(-1),
                torch.full((hc.size(0), 1), -1.0, device=logits.device, dtype=acc_dtype),
            )
            probs.mul_(valid.to(acc_dtype).unsqueeze(-1) * scale)
            dl_cast = probs.to(h_flat.dtype)
            dh_flat[i : i + chunk_size] = torch.matmul(dl_cast, w_cast)
            dw_acc.addmm_(dl_cast.to(acc_dtype).t(), hc.to(acc_dtype))

        return dh_flat.view(orig_shape), dw_acc.to(weight.dtype), None, None, None


def compute_efficient_ce_loss(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    use_cce: bool = True,
    ignore_index: int = -100,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, str]:
    """Compute exact LM cross-entropy without materializing [B, T, V] logits."""
    if use_cce and _HAS_APPLE_CCE and _apple_linear_ce is not None and hidden.is_cuda:
        target_dtype = hidden.dtype
        if target_dtype == torch.float32 and torch.is_autocast_enabled():
            ac_dtype = torch.get_autocast_dtype("cuda")
            if ac_dtype in (torch.bfloat16, torch.float16):
                target_dtype = ac_dtype
        if target_dtype in (torch.bfloat16, torch.float16):
            try:
                e = hidden.to(target_dtype)
                w = lm_head_weight.to(target_dtype)
                loss = _apple_linear_ce(
                    e,
                    w,
                    targets,
                    ignore_index=ignore_index,
                    reduction="mean",
                )
                return loss, "apple_cce"
            except Exception as exc:
                _warn_once(
                    "apple_cce_fallback",
                    f"Apple cut_cross_entropy failed ({type(exc).__name__}: {exc}); falling back to exact chunked_ce.",
                )
    loss = _ChunkedLMHeadCEFn.apply(hidden, lm_head_weight, targets, ignore_index, chunk_size)
    return loss, "chunked_ce"


# ==============================================================================
# 2. Causal Depthwise Conv1d with Exact Rolling Decode Cache (ShortConv & Canon-C)
# ==============================================================================
class CausalDepthwiseConv1d(nn.Module):
    """Exact causal depthwise Conv1d (kernel_size=4) supporting bit-exact decode caching."""

    def __init__(self, channels: int, kernel_size: int = 4, residual_init: bool = False):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))
        self.bias = nn.Parameter(torch.zeros(channels))
        if residual_init:
            nn.init.normal_(self.weight, mean=0.0, std=0.01)
        else:
            bound = 1.0 / math.sqrt(kernel_size)
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(
        self,
        x: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x_t = x.transpose(1, 2)  # [B, D, T]
        pad_k = self.kernel_size - 1
        if conv_state is None:
            x_pad = F.pad(x_t, (pad_k, 0))
        else:
            x_pad = torch.cat([conv_state.to(x_t.dtype), x_t], dim=-1)

        out_t = F.conv1d(
            x_pad,
            self.weight.to(x_t.dtype),
            self.bias.to(x_t.dtype),
            stride=1,
            padding=0,
            groups=x_t.size(1),
        )
        out = out_t.transpose(1, 2)  # [B, T, D]
        new_state = x_pad[:, :, -pad_k:].detach() if return_state else None
        return out, new_state


# ==============================================================================
# 3. Kimi Delta Attention (KDA) & Complex KDA (CKDA) Mixer
# ==============================================================================
def _rot2d_vec(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply R(phi) to last-dim pairs (x0, x1): [x0*c - x1*s, x0*s + x1*c]."""
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


def _rot2d_vec_transpose(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply R(-phi) = R(phi)^T to last-dim pairs: [x0*c + x1*s, -x0*s + x1*c]."""
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos + x1 * sin, -x0 * sin + x1 * cos], dim=-1)


if _HAS_TRITON:
    @triton.jit
    def _ckda_scan_fwd_kernel(
        U_ptr, P_ptr, K_ptr, G_ptr, Cos_ptr, Sin_ptr, Sinit_ptr,
        Whist_ptr, Delta_ptr, Sfinal_ptr,
        NC,
        HAS_INIT: tl.constexpr,
        USE_TF32: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)
        offs_h = tl.arange(0, HALF)

        stride_bh_cd = NC * C * D
        stride_nc_cd = C * D
        stride_bh_dd = NC * D * D
        stride_nc_dd = D * D

        base_u = U_ptr + bh * stride_bh_cd
        base_p = P_ptr + bh * stride_bh_cd
        base_k = K_ptr + bh * stride_bh_cd
        base_del = Delta_ptr + bh * stride_bh_cd
        base_wh = Whist_ptr + bh * stride_bh_dd
        base_g = G_ptr + bh * NC * D
        base_cs = Cos_ptr + bh * NC * HALF
        base_sn = Sin_ptr + bh * NC * HALF

        idx_cd = offs_c[:, None] * D + offs_d[None, :]
        idx_ch0 = offs_c[:, None] * D + offs_h[None, :]
        idx_ch1 = offs_c[:, None] * D + (HALF + offs_h[None, :])
        idx_dh0 = offs_d[:, None] * D + offs_h[None, :]
        idx_dh1 = offs_d[:, None] * D + (HALF + offs_h[None, :])

        if HAS_INIT:
            W0 = tl.load(Sinit_ptr + bh * D * D + idx_dh0).to(tl.float32)
            W1 = tl.load(Sinit_ptr + bh * D * D + idx_dh1).to(tl.float32)
        else:
            W0 = tl.zeros((D, HALF), dtype=tl.float32)
            W1 = tl.zeros((D, HALF), dtype=tl.float32)

        for c in range(NC):
            tl.store(base_wh + c * stride_nc_dd + idx_dh0, W0)
            tl.store(base_wh + c * stride_nc_dd + idx_dh1, W1)

            u_c = tl.load(base_u + c * stride_nc_cd + idx_cd).to(tl.float32)
            p0 = tl.load(base_p + c * stride_nc_cd + idx_ch0).to(tl.float32)
            p1 = tl.load(base_p + c * stride_nc_cd + idx_ch1).to(tl.float32)
            k0 = tl.load(base_k + c * stride_nc_cd + idx_ch0).to(tl.float32)
            k1 = tl.load(base_k + c * stride_nc_cd + idx_ch1).to(tl.float32)

            g0 = tl.load(base_g + c * D + offs_h).to(tl.float32)
            g1 = tl.load(base_g + c * D + HALF + offs_h).to(tl.float32)
            cs = tl.load(base_cs + c * HALF + offs_h).to(tl.float32)
            sn = tl.load(base_sn + c * HALF + offs_h).to(tl.float32)

            del_c = u_c - tl.dot(p0, tl.trans(W0), allow_tf32=USE_TF32) - tl.dot(p1, tl.trans(W1), allow_tf32=USE_TF32)
            tl.store(base_del + c * stride_nc_cd + idx_cd, del_c)

            W0_rot = (W0 * cs[None, :] + W1 * sn[None, :]) * g0[None, :]
            W1_rot = (-W0 * sn[None, :] + W1 * cs[None, :]) * g1[None, :]

            W0 = W0_rot + tl.dot(tl.trans(del_c), k0, allow_tf32=USE_TF32)
            W1 = W1_rot + tl.dot(tl.trans(del_c), k1, allow_tf32=USE_TF32)

        tl.store(Sfinal_ptr + bh * D * D + idx_dh0, W0)
        tl.store(Sfinal_ptr + bh * D * D + idx_dh1, W1)

    @triton.jit
    def _ckda_scan_bwd_kernel(
        P_ptr, K_ptr, G_ptr, Cos_ptr, Sin_ptr, Whist_ptr, Delta_ptr,
        dWhist_ptr, dDelta_ptr,
        dU_ptr, dP_ptr, dK_ptr, dG_ptr, dCos_ptr, dSin_ptr,
        NC,
        C: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)
        offs_h = tl.arange(0, HALF)

        stride_bh_cd = NC * C * D
        stride_nc_cd = C * D
        stride_bh_dd = NC * D * D
        stride_nc_dd = D * D

        base_p = P_ptr + bh * stride_bh_cd
        base_k = K_ptr + bh * stride_bh_cd
        base_del = Delta_ptr + bh * stride_bh_cd
        base_wh = Whist_ptr + bh * stride_bh_dd
        base_g = G_ptr + bh * NC * D
        base_cs = Cos_ptr + bh * NC * HALF
        base_sn = Sin_ptr + bh * NC * HALF

        base_dwh = dWhist_ptr + bh * stride_bh_dd
        base_ddel = dDelta_ptr + bh * stride_bh_cd
        base_du = dU_ptr + bh * stride_bh_cd
        base_dp = dP_ptr + bh * stride_bh_cd
        base_dk = dK_ptr + bh * stride_bh_cd
        base_dg = dG_ptr + bh * NC * D
        base_dcs = dCos_ptr + bh * NC * HALF
        base_dsn = dSin_ptr + bh * NC * HALF

        idx_cd = offs_c[:, None] * D + offs_d[None, :]
        idx_ch0 = offs_c[:, None] * D + offs_h[None, :]
        idx_ch1 = offs_c[:, None] * D + (HALF + offs_h[None, :])
        idx_dh0 = offs_d[:, None] * D + offs_h[None, :]
        idx_dh1 = offs_d[:, None] * D + (HALF + offs_h[None, :])

        dW0 = tl.zeros((D, HALF), dtype=tl.float32)
        dW1 = tl.zeros((D, HALF), dtype=tl.float32)

        for step in range(NC):
            c = NC - 1 - step
            W0 = tl.load(base_wh + c * stride_nc_dd + idx_dh0).to(tl.float32)
            W1 = tl.load(base_wh + c * stride_nc_dd + idx_dh1).to(tl.float32)
            p0 = tl.load(base_p + c * stride_nc_cd + idx_ch0).to(tl.float32)
            p1 = tl.load(base_p + c * stride_nc_cd + idx_ch1).to(tl.float32)
            k0 = tl.load(base_k + c * stride_nc_cd + idx_ch0).to(tl.float32)
            k1 = tl.load(base_k + c * stride_nc_cd + idx_ch1).to(tl.float32)
            del_c = tl.load(base_del + c * stride_nc_cd + idx_cd).to(tl.float32)

            g0 = tl.load(base_g + c * D + offs_h).to(tl.float32)
            g1 = tl.load(base_g + c * D + HALF + offs_h).to(tl.float32)
            cs = tl.load(base_cs + c * HALF + offs_h).to(tl.float32)
            sn = tl.load(base_sn + c * HALF + offs_h).to(tl.float32)

            dwh0 = tl.load(base_dwh + c * stride_nc_dd + idx_dh0).to(tl.float32)
            dwh1 = tl.load(base_dwh + c * stride_nc_dd + idx_dh1).to(tl.float32)
            ddel_ext = tl.load(base_ddel + c * stride_nc_cd + idx_cd).to(tl.float32)

            rot0 = W0 * cs[None, :] + W1 * sn[None, :]
            rot1 = -W0 * sn[None, :] + W1 * cs[None, :]
            tl.store(base_dg + c * D + offs_h, tl.sum(dW0 * rot0, axis=0))
            tl.store(base_dg + c * D + HALF + offs_h, tl.sum(dW1 * rot1, axis=0))

            a0 = dW0 * g0[None, :]
            a1 = dW1 * g1[None, :]
            tl.store(base_dcs + c * HALF + offs_h, tl.sum(a0 * W0 + a1 * W1, axis=0))
            tl.store(base_dsn + c * HALF + offs_h, tl.sum(a0 * W1 - a1 * W0, axis=0))

            tl.store(base_dk + c * stride_nc_cd + idx_ch0, tl.dot(del_c, dW0, allow_tf32=True))
            tl.store(base_dk + c * stride_nc_cd + idx_ch1, tl.dot(del_c, dW1, allow_tf32=True))

            ddel_tot = ddel_ext + tl.dot(k0, tl.trans(dW0), allow_tf32=True) + tl.dot(k1, tl.trans(dW1), allow_tf32=True)
            tl.store(base_du + c * stride_nc_cd + idx_cd, ddel_tot)

            tl.store(base_dp + c * stride_nc_cd + idx_ch0, -tl.dot(ddel_tot, W0, allow_tf32=True))
            tl.store(base_dp + c * stride_nc_cd + idx_ch1, -tl.dot(ddel_tot, W1, allow_tf32=True))

            dW0 = dwh0 + (a0 * cs[None, :] - a1 * sn[None, :]) - tl.dot(tl.trans(ddel_tot), p0, allow_tf32=True)
            dW1 = dwh1 + (a0 * sn[None, :] + a1 * cs[None, :]) - tl.dot(tl.trans(ddel_tot), p1, allow_tf32=True)

    class _TritonCKDAChunkScanFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            U_base: torch.Tensor,
            P: torch.Tensor,
            K_dec: torch.Tensor,
            gamma_end: torch.Tensor,
            cos_end: torch.Tensor,
            sin_end: torch.Tensor,
            S_init: Optional[torch.Tensor],
            use_tf32: bool = True,
        ):
            BH, NC, C, D = U_base.shape
            HALF = D // 2
            U_c = U_base.contiguous().float()
            P_c = P.contiguous().float()
            K_c = K_dec.contiguous().float()
            G_c = gamma_end.contiguous().float()
            Cos_c = cos_end.contiguous().float()
            Sin_c = sin_end.contiguous().float()
            has_init = S_init is not None
            S_in = (
                S_init.contiguous().float().view(BH, D, D)
                if has_init
                else torch.empty(1, device=U_c.device, dtype=torch.float32)
            )

            W_hist = torch.empty((BH, NC, D, D), device=U_c.device, dtype=torch.float32)
            Delta = torch.empty_like(U_c)
            S_final = torch.empty((BH, D, D), device=U_c.device, dtype=torch.float32)

            _ckda_scan_fwd_kernel[(BH,)](
                U_c, P_c, K_c, G_c, Cos_c, Sin_c, S_in,
                W_hist, Delta, S_final,
                NC=NC, HAS_INIT=has_init, USE_TF32=use_tf32, C=C, D=D, HALF=HALF,
                num_stages=1, num_warps=4,
            )
            ctx.save_for_backward(P_c, K_c, G_c, Cos_c, Sin_c, W_hist, Delta)
            return W_hist, Delta, S_final

        @staticmethod
        def backward(ctx, dW_hist: torch.Tensor, dDelta: torch.Tensor, _dS_final: torch.Tensor):
            P_c, K_c, G_c, Cos_c, Sin_c, W_hist, Delta = ctx.saved_tensors
            BH, NC, C, D = P_c.shape
            HALF = D // 2

            dWh_c = dW_hist.contiguous().float()
            dDel_c = dDelta.contiguous().float()
            dU = torch.empty_like(P_c)
            dP = torch.empty_like(P_c)
            dK = torch.empty_like(K_c)
            dG = torch.empty_like(G_c)
            dCos = torch.empty_like(Cos_c)
            dSin = torch.empty_like(Sin_c)

            _ckda_scan_bwd_kernel[(BH,)](
                P_c, K_c, G_c, Cos_c, Sin_c, W_hist, Delta,
                dWh_c, dDel_c, dU, dP, dK, dG, dCos, dSin,
                NC=NC, C=C, D=D, HALF=HALF,
                num_stages=1, num_warps=4,
            )
            return dU, dP, dK, dG, dCos, dSin, None, None


class KDAMixer(nn.Module):
    """
    Polar Complex KDA Variant (inspired by KDA / Complex KDA, arXiv:2510.26692 / arXiv:2609.24797).

    Per-token recurrence (head state S_t in R^{d_h x d_h}, O(1) memory per KDA layer):
        M_t = Diag(alpha_t) * R(theta_t)     (R(theta_t) = I when use_complex_kda=False)
        alpha_t = exp(-max_neg_log_alpha * sigmoid(-alpha_raw)) in (exp(-1.2), 1) ~= (0.301, 1.0)
        theta_t = pi * tanh(theta_raw) in (-pi, pi)^{d_h/2}  (2D polar complex phase rotation;
            contrasted with arXiv:2609.24797's signed real eigenvalue alpha in [-1, 1])
        u_t = beta_t * (v_t - S_{t-1} M_t k_t),     beta_t in (0, 2)
        S_t = S_{t-1} M_t + u_t k_t^T
        y_t = S_t q_t
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 12,
        chunk_size: int = 64,
        use_complex_kda: bool = True,
        use_short_conv: bool = True,
        low_rank_gate: int = 64,
        max_neg_log_alpha: float = 1.2,
        use_fla: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 2 == 0, "head_dim must be even for CKDA 2D rotations"
        self.half_dim = self.head_dim // 2
        self.chunk_size = chunk_size
        self.use_complex_kda = use_complex_kda
        self.max_neg_log_alpha = max_neg_log_alpha
        self.use_fla = use_fla and _HAS_FLA_KDA

        self.short_conv = CausalDepthwiseConv1d(d_model, kernel_size=4) if use_short_conv else None

        self.proj_q = nn.Linear(d_model, d_model, bias=False)
        self.proj_k = nn.Linear(d_model, d_model, bias=False)
        self.proj_v = nn.Linear(d_model, d_model, bias=False)
        self.proj_g = nn.Linear(d_model, d_model, bias=False)

        self.proj_beta = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.proj_beta.weight)
        nn.init.constant_(self.proj_beta.bias, -1.0)

        r = min(low_rank_gate, max(16, d_model // 4))
        alpha_out = n_heads * self.half_dim if use_complex_kda else d_model
        self.alpha_down = nn.Linear(d_model, r, bias=False)
        self.alpha_up = nn.Linear(r, alpha_out, bias=True)
        nn.init.zeros_(self.alpha_up.weight)
        nn.init.constant_(self.alpha_up.bias, 3.0)

        if use_complex_kda:
            self.theta_down = nn.Linear(d_model, r, bias=False)
            self.theta_up = nn.Linear(r, n_heads * self.half_dim, bias=True)
            nn.init.zeros_(self.theta_up.weight)
            nn.init.zeros_(self.theta_up.bias)
        else:
            self.theta_down = None
            self.theta_up = None

        self.head_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._mask_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_kda_backend: str = "uninitialized"

    def _get_masks(self, C: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (C, device)
        val = self._mask_cache.get(key)
        if val is None:
            causal = torch.tril(torch.ones((C, C), device=device, dtype=torch.float32))
            strict = torch.tril(torch.ones((C, C), device=device, dtype=torch.float32), diagonal=-1)
            val = (causal, strict)
            self._mask_cache[key] = val
        return val

    def _compute_gates(self, x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = x_in.shape
        H, d_h, half = self.n_heads, self.head_dim, self.half_dim
        beta = 2.0 * torch.sigmoid(self.proj_beta(x_in).float())
        alpha_raw = self.alpha_up(F.silu(self.alpha_down(x_in))).float()
        log_alpha_base = -self.max_neg_log_alpha * torch.sigmoid(-alpha_raw)
        if self.use_complex_kda:
            la_half = log_alpha_base.view(B, T, H, half)
            log_alpha = torch.cat([la_half, la_half], dim=-1)
            theta_raw = self.theta_up(F.silu(self.theta_down(x_in))).float()  # type: ignore
            theta = math.pi * torch.tanh(theta_raw).view(B, T, H, half)
        else:
            log_alpha = log_alpha_base.view(B, T, H, d_h)
            theta = None
        return beta, log_alpha, theta

    def _recurrent_step(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        beta: torch.Tensor,
        log_alpha: torch.Tensor,
        theta: Optional[torch.Tensor],
        S_init: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact O(1)-state sequential recurrence for incremental decode."""
        B, T, H, d_h = Q.shape
        if S_init is None:
            S = torch.zeros((B, H, d_h, d_h), device=Q.device, dtype=torch.float32)
        else:
            S = S_init.float()

        alpha = torch.exp(log_alpha)
        outs = []
        for t in range(T):
            qt = Q[:, t]
            kt = K[:, t]
            vt = V[:, t]
            bt = beta[:, t]
            at = alpha[:, t]

            if theta is not None:
                th = theta[:, t]
                c = torch.cos(th).unsqueeze(-2)
                s = torch.sin(th).unsqueeze(-2)
                S_dec = _rot2d_vec_transpose(S, c, s) * at.unsqueeze(-2)
            else:
                S_dec = S * at.unsqueeze(-2)

            sk = torch.einsum("bhij,bhj->bhi", S_dec, kt)
            ut = bt.unsqueeze(-1) * (vt - sk)
            S = S_dec + torch.einsum("bhi,bhj->bhij", ut, kt)
            yt = torch.einsum("bhij,bhj->bhi", S, qt)
            outs.append(yt)

        Y = torch.stack(outs, dim=2)
        return Y, S

    def _chunkwise_wy(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        beta: torch.Tensor,
        log_alpha: torch.Tensor,
        theta: Optional[torch.Tensor],
        S_init: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, d_h = Q.shape
        C = self.chunk_size
        pad_len = (C - (T % C)) % C
        if pad_len > 0:
            Q = F.pad(Q, (0, 0, 0, 0, 0, pad_len))
            K = F.pad(K, (0, 0, 0, 0, 0, pad_len))
            V = F.pad(V, (0, 0, 0, 0, 0, pad_len))
            beta = F.pad(beta, (0, 0, 0, pad_len))
            log_alpha = F.pad(log_alpha, (0, 0, 0, 0, 0, pad_len))
            if theta is not None:
                theta = F.pad(theta, (0, 0, 0, 0, 0, pad_len))

        T_pad = T + pad_len
        NC = T_pad // C
        BH = B * H

        Qc = Q.permute(0, 2, 1, 3).reshape(BH, NC, C, d_h)
        Kc = K.permute(0, 2, 1, 3).reshape(BH, NC, C, d_h)
        Vc = V.permute(0, 2, 1, 3).reshape(BH, NC, C, d_h)
        bc = beta.permute(0, 2, 1).reshape(BH, NC, C, 1)
        gc = log_alpha.permute(0, 2, 1, 3).reshape(BH, NC, C, d_h).cumsum(dim=2)

        if theta is not None:
            Phi_c = theta.permute(0, 2, 1, 3).reshape(BH, NC, C, self.half_dim).cumsum(dim=2)
            cos_phi = torch.cos(Phi_c)
            sin_phi = torch.sin(Phi_c)
            Q_rot = _rot2d_vec(Qc, cos_phi, sin_phi)
            K_rot = _rot2d_vec(Kc, cos_phi, sin_phi)
        else:
            Phi_c = None
            Q_rot = Qc
            K_rot = Kc

        gc_mid = gc[:, :, C // 2 : C // 2 + 1, :].detach()
        gc_rel = gc - gc_mid
        exp_rel = torch.exp(gc_rel)
        inv_exp_rel = torch.exp(-gc_rel)

        causal, strict = self._get_masks(C, Q.device)
        K_er_rel = bc * K_rot * exp_rel
        K_inv_rel = K_rot * inv_exp_rel
        L = torch.matmul(K_er_rel, K_inv_rel.transpose(-1, -2)) * strict

        if C == 64 and Q.is_cuda and _HAS_TRITON_WY_INV:
            A_inv = triton_wy_inv_64(L)
        else:
            eye = torch.eye(C, device=Q.device, dtype=torch.float32)
            A_inv = torch.linalg.solve_triangular(eye + L, eye.expand_as(L), upper=False, unitriangular=True)

        exp_gc = torch.exp(gc)
        U_base = torch.matmul(A_inv, bc * Vc)
        P = torch.matmul(A_inv, bc * K_rot * exp_gc)

        g_last = gc[:, :, -1:, :]
        gamma_end = torch.exp(g_last).squeeze(2)
        decay_to_end = torch.exp(g_last - gc)
        if Phi_c is not None:
            Phi_last = Phi_c[:, :, -1:, :]
            dPhi = Phi_last - Phi_c
            K_dec = _rot2d_vec_transpose(Kc, torch.cos(dPhi), torch.sin(dPhi)) * decay_to_end
            cos_end = torch.cos(Phi_last.squeeze(2))
            sin_end = torch.sin(Phi_last.squeeze(2))
        else:
            K_dec = Kc * decay_to_end
            cos_end = None
            sin_end = None

        if (
            _HAS_TRITON
            and Q.is_cuda
            and C in (16, 32, 64)
            and d_h in (32, 64)
            and self.half_dim >= 16
        ):
            if cos_end is None or sin_end is None:
                cos_arg = torch.ones((BH, NC, self.half_dim), device=Q.device, dtype=torch.float32)
                sin_arg = torch.zeros((BH, NC, self.half_dim), device=Q.device, dtype=torch.float32)
            else:
                cos_arg, sin_arg = cos_end, sin_end
            S_hist, U_all, S_cur = _TritonCKDAChunkScanFn.apply(
                U_base, P, K_dec, gamma_end, cos_arg, sin_arg, S_init, self.training
            )
        else:
            if S_init is None:
                S_cur = torch.zeros((BH, d_h, d_h), device=Q.device, dtype=torch.float32)
            else:
                S_cur = S_init.float().reshape(BH, d_h, d_h)

            s_hist = []
            u_list = []
            for c in range(NC):
                s_hist.append(S_cur)
                U_c = U_base[:, c] - torch.bmm(P[:, c], S_cur.transpose(-1, -2))
                u_list.append(U_c)
                if cos_end is not None and sin_end is not None:
                    S_rot = _rot2d_vec_transpose(
                        S_cur,
                        cos_end[:, c].unsqueeze(-2),
                        sin_end[:, c].unsqueeze(-2),
                    )
                    S_cur = S_rot * gamma_end[:, c].unsqueeze(-2) + torch.bmm(U_c.transpose(-1, -2), K_dec[:, c])
                else:
                    S_cur = S_cur * gamma_end[:, c].unsqueeze(-2) + torch.bmm(U_c.transpose(-1, -2), K_dec[:, c])

            S_hist = torch.stack(s_hist, dim=1)
            U_all = torch.stack(u_list, dim=1)

        Q_exp_start = Q_rot * exp_gc
        qk = torch.matmul(Q_rot * exp_rel, K_inv_rel.transpose(-1, -2)) * causal
        Z = torch.matmul(Q_exp_start, S_hist.transpose(-1, -2)) + torch.matmul(qk, U_all)

        Y = Z.view(B, H, T_pad, d_h)[:, :, :T, :]
        S_final = S_cur.view(B, H, d_h, d_h)
        return Y, S_final

    def forward(
        self,
        x: torch.Tensor,
        layer_cache: Optional[Dict[str, Optional[torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, d_h = self.n_heads, self.head_dim
        orig_dtype = x.dtype

        out_gate = F.silu(self.proj_g(x))
        if self.short_conv is not None:
            conv_state = layer_cache.get("short_conv") if layer_cache is not None else None
            x_conv, new_conv_state = self.short_conv(x, conv_state=conv_state, return_state=use_cache)
            x_in = F.silu(x_conv)
            if use_cache and layer_cache is not None:
                layer_cache["short_conv"] = new_conv_state
        else:
            x_in = x

        Q = F.normalize(self.proj_q(x_in).view(B, T, H, d_h).float(), dim=-1, eps=1e-6)
        K = F.normalize(self.proj_k(x_in).view(B, T, H, d_h).float(), dim=-1, eps=1e-6)
        V = self.proj_v(x_in).view(B, T, H, d_h).float()
        beta, log_alpha, theta = self._compute_gates(x_in)

        S_init = layer_cache.get("kda_state") if layer_cache is not None else None
        Y: Optional[torch.Tensor] = None
        S_final: Optional[torch.Tensor] = None

        if self.use_fla and _fla_chunk_kda is not None and x.is_cuda and T > 1:
            try:
                if theta is not None:
                    two_pi = 2.0 * math.pi
                    phi_cum = theta.cumsum(dim=1)
                    phi_wrap = phi_cum - two_pi * torch.floor(phi_cum / two_pi).detach()
                    cos_p = torch.cos(phi_wrap)
                    sin_p = torch.sin(phi_wrap)
                    q_fla = _rot2d_vec(Q, cos_p, sin_p).to(orig_dtype)
                    k_fla = _rot2d_vec(K, cos_p, sin_p).to(orig_dtype)
                else:
                    cos_p = sin_p = None
                    q_fla = Q.to(orig_dtype)
                    k_fla = K.to(orig_dtype)

                s_init_fla = S_init.float().transpose(-1, -2).contiguous() if S_init is not None else None
                y_fla, s_fla = _fla_chunk_kda(
                    q=q_fla,
                    k=k_fla,
                    v=V.to(orig_dtype),
                    g=log_alpha,
                    beta=beta,
                    scale=1.0,
                    initial_state=s_init_fla,
                    output_final_state=use_cache,
                )
                Y = y_fla.permute(0, 2, 1, 3).float()
                if s_fla is not None:
                    S_final = s_fla.float().transpose(-1, -2).contiguous()
                    if cos_p is not None and sin_p is not None:
                        S_final = _rot2d_vec_transpose(
                            S_final,
                            cos_p[:, -1].unsqueeze(-2),
                            sin_p[:, -1].unsqueeze(-2),
                        )
                else:
                    S_final = None
                self._last_kda_backend = "fla_chunk_kda"
            except Exception as exc:
                _warn_once(
                    "fla_chunk_kda_fallback",
                    f"fla.ops.kda.chunk_kda failed ({type(exc).__name__}: {exc}); falling back to WY/recurrent path.",
                )
                Y = None

        if Y is None:
            if T <= 4:
                Y, S_final = self._recurrent_step(Q, K, V, beta, log_alpha, theta, S_init)
                self._last_kda_backend = "recurrent"
            else:
                Y, S_final = self._chunkwise_wy(Q, K, V, beta, log_alpha, theta, S_init)
                self._last_kda_backend = "triton_wy" if (_HAS_TRITON and x.is_cuda) else "pytorch_wy"

        if use_cache and layer_cache is not None and S_final is not None:
            layer_cache["kda_state"] = S_final.detach()

        out = self.head_norm(Y.to(orig_dtype))
        out = out.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        out = out * out_gate
        return self.dropout(self.out_proj(out))


# ==============================================================================
# 4. Global RNoPE + Qwen Gated Attention / Compiled FlexAttention SWA
# ==============================================================================
class PerHeadRMSNorm(nn.Module):
    """Per-head RMSNorm with shape [1, H, 1, d_h] enabling per-head MuonClip QK-Clip."""

    def __init__(self, n_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, n_heads, 1, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.rms_norm(x, (self.head_dim,), None, self.eps)
        return normed * self.weight.to(x.dtype)


class GlobalRNoPEGatedAttention(nn.Module):
    """Global RNoPE + Qwen Gated Attention (or FlexAttention SWA) with QK-Norm & MuonClip tracking."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        attn_mode: str = "rnope_gated",
        swa_window: int = 256,
        qk_norm: bool = True,
        gated_attention: bool = True,
        use_rope: bool = False,
        rope_base: float = 10000.0,
        max_seq_len: int = 16384,
        dropout: float = 0.0,
        use_sat_v0: bool = False,
        is_first_attn: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_mode = attn_mode
        self.swa_window = swa_window
        self.gated_attention = gated_attention
        self.use_rope = use_rope
        self.dropout = dropout
        self.use_sat_v0 = use_sat_v0
        self.is_first_attn = is_first_attn

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_norm = PerHeadRMSNorm(n_heads, self.head_dim) if qk_norm else None
        self.k_norm = PerHeadRMSNorm(n_heads, self.head_dim) if qk_norm else None
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base) if use_rope else None

        if gated_attention:
            self.attn_out_gate = nn.Linear(d_model, d_model, bias=True)
            nn.init.zeros_(self.attn_out_gate.weight)
            nn.init.constant_(self.attn_out_gate.bias, 1.0)
        else:
            self.attn_out_gate = None

        if use_sat_v0 and not is_first_attn:
            self.v_gate = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.v_gate.weight)
            nn.init.constant_(self.v_gate.bias, -2.2)
        else:
            self.v_gate = None

        self._last_max_qk_logits: Optional[torch.Tensor] = None
        self._flex_mask_cache: Dict[Tuple[int, torch.device], Any] = {}

    def _get_flex_swa_mask(self, T: int, device: torch.device):
        key = (T, device)
        bm = self._flex_mask_cache.get(key)
        if bm is None and _flex_create_block_mask is not None:
            W = self.swa_window

            def swa_causal(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & ((q_idx - kv_idx) < W)

            bm = _flex_create_block_mask(swa_causal, B=None, H=None, Q_LEN=T, KV_LEN=T, device=device)
            self._flex_mask_cache[key] = bm
        return bm

    def forward(
        self,
        x: torch.Tensor,
        layer_cache: Optional[Dict[str, Optional[torch.Tensor]]] = None,
        use_cache: bool = False,
        past_len: int = 0,
        v0_box: Optional[Dict[str, Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, d_h = self.n_heads, self.head_dim

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, H, d_h).transpose(1, 2)
        k = k.view(B, T, H, d_h).transpose(1, 2)
        v = v.view(B, T, H, d_h).transpose(1, 2)

        if self.use_sat_v0 and v0_box is not None:
            if self.is_first_attn:
                v0_box["v0"] = v
            elif v0_box.get("v0") is not None and v0_box["v0"].shape == v.shape and self.v_gate is not None:
                lam = torch.sigmoid(self.v_gate(x)).transpose(1, 2).unsqueeze(-1).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0_box["v0"]

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.rope is not None:
            if past_len > 0:
                pos_ids = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(0).expand(B, T)
                cos, sin = self.rope(past_len + T, device=x.device, dtype=q.dtype, pos_ids=pos_ids)
            else:
                cos, sin = self.rope(T, device=x.device, dtype=q.dtype, pos_ids=None)
            q, k = apply_rope(q, k, cos, sin)

        if self.training:
            with torch.no_grad():
                q_max = q.detach().float().norm(dim=-1).amax(dim=(0, 2))
                k_max = k.detach().float().norm(dim=-1).amax(dim=(0, 2))
                cur_max = (q_max * k_max) / math.sqrt(float(d_h))
                if self._last_max_qk_logits is None:
                    self._last_max_qk_logits = cur_max
                else:
                    self._last_max_qk_logits = torch.maximum(self._last_max_qk_logits, cur_max)

        if layer_cache is not None and layer_cache.get("k_cache") is not None:
            k_full = torch.cat([layer_cache["k_cache"], k], dim=2)  # type: ignore
            v_full = torch.cat([layer_cache["v_cache"], v], dim=2)  # type: ignore
        else:
            k_full, v_full = k, v

        if self.attn_mode == "swa_flex" and k_full.size(2) > self.swa_window and (use_cache or past_len > 0):
            k_cache_new = k_full[:, :, -self.swa_window :]
            v_cache_new = v_full[:, :, -self.swa_window :]
        else:
            k_cache_new, v_cache_new = k_full, v_full

        if use_cache and layer_cache is not None:
            layer_cache["k_cache"] = k_cache_new.detach()
            layer_cache["v_cache"] = v_cache_new.detach()

        attn_dropout = self.dropout if self.training else 0.0
        k_len = k_full.size(2)

        if self.attn_mode == "swa_flex" and k_len > self.swa_window:
            if past_len == 0:
                flex_fn = _get_flex_attention()
                if flex_fn is not None and x.is_cuda:
                    try:
                        bm = self._get_flex_swa_mask(T, x.device)
                        out = flex_fn(q, k_full, v_full, block_mask=bm)
                    except Exception:
                        idx = torch.arange(T, device=x.device)
                        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
                        mask = (diff >= 0) & (diff < self.swa_window)
                        out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, dropout_p=attn_dropout, is_causal=False)
                else:
                    idx = torch.arange(T, device=x.device)
                    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
                    mask = (diff >= 0) & (diff < self.swa_window)
                    out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, dropout_p=attn_dropout, is_causal=False)
            elif T == 1:
                out = F.scaled_dot_product_attention(
                    q, k_cache_new, v_cache_new, attn_mask=None, dropout_p=0.0, is_causal=False
                )
            else:
                q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
                k_start = past_len + T - k_full.size(2)
                k_pos = torch.arange(k_start, past_len + T, device=x.device).unsqueeze(0)
                diff = q_pos - k_pos
                mask = (diff >= 0) & (diff < self.swa_window)
                out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, dropout_p=attn_dropout, is_causal=False)
        else:
            if past_len == 0:
                out = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=None, dropout_p=attn_dropout, is_causal=True
                )
            elif T == 1:
                out = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=None, dropout_p=0.0, is_causal=False
                )
            else:
                q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, k_len, device=x.device).unsqueeze(0)
                mask = q_pos >= k_pos
                out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, dropout_p=attn_dropout, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        if self.attn_out_gate is not None:
            out = out * torch.sigmoid(self.attn_out_gate(x))
        return self.out_proj(out)


# ==============================================================================
# 5. Residual Topologies: Block AttnRes & Sinkhorn mHC / Static 4-HC
# ==============================================================================
class DepthAttnRead(nn.Module):
    """Block Attention Residuals depth-wise attention reader (arXiv:2603.15031).

    Exploits the exact algebraic identity:
        <RMSNorm_i(b_k), q_i> = <unit_rms(b_k) * gamma_i, q_i> = <unit_rms(b_k), gamma_i * q_i>
    so each completed block's unit-RMS tensor `unit_rms(b_k)` can be computed ONCE when
    the block closes and reused across all downstream reads without materializing [K, B, T, D]
    stacks or re-normalizing completed blocks on every sublayer read. Parameter names
    (`key_norm.weight`, `query`) remain 100% checkpoint-compatible with v1.0.x weights.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.key_norm = RMSNorm(d_model)
        self.query = nn.Parameter(torch.zeros(d_model))
        self.scale = d_model ** -0.5

    @staticmethod
    def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Parameter-free unit RMS normalization (identical to RMSNorm with weight=1)."""
        return F.rms_norm(x, (x.shape[-1],), None, eps)

    def forward(
        self,
        blocks: List[torch.Tensor],
        normed_blocks: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if len(blocks) == 1:
            return blocks[0]
        acc_dtype = torch.float64 if blocks[0].dtype == torch.float64 else torch.float32
        eff_q = (self.key_norm.weight.to(acc_dtype) * self.query.to(acc_dtype)) * self.scale
        if normed_blocks is None:
            eps = self.key_norm.eps
            normed_blocks = [self.unit_rms_norm(b, eps) for b in blocks]
        # Only stack tiny [K, B, T] scalar logits — never materialize [K, B, T, D]
        logits = torch.stack([torch.matmul(nb.to(acc_dtype), eff_q) for nb in normed_blocks], dim=0)
        weights = F.softmax(logits, dim=0).to(blocks[0].dtype)
        out = weights[0].unsqueeze(-1) * blocks[0]
        for k in range(1, len(blocks)):
            out = out + weights[k].unsqueeze(-1) * blocks[k]
        return out


def sinkhorn_knopp_birkhoff(logits: torch.Tensor, n_iters: int = 10, eps: float = 1e-6) -> torch.Tensor:
    """Projects [..., m, m] onto Birkhoff doubly-stochastic manifold (||A||_2 <= 1)."""
    acc_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    z = logits.to(acc_dtype)
    z = z - z.amax(dim=-1, keepdim=True)
    M = torch.exp(z.clamp(min=-20.0, max=0.0))
    for _ in range(n_iters):
        M = M / (M.sum(dim=-1, keepdim=True) + eps)
        M = M / (M.sum(dim=-2, keepdim=True) + eps)
    return M.to(logits.dtype)


class HyperConnectionGate(nn.Module):
    """Unified 4-stream Static/Dynamic HC & Sinkhorn-Knopp mHC residual router.

    Initialization notes (preserved verbatim for v1.0.x checkpoint compatibility):
      - `mhc`: `static_A = I_m * static_diag_init` (default `1.5`) projected via Sinkhorn-Knopp
        starts with `diag = e^1.5 / (e^1.5 + 3) ~= 0.599`, `off-diag = 1 / (e^1.5 + 3) ~= 0.134`
        (inter-stream contraction `~0.47x` per sublayer, NOT near-identity; near-identity
        `diag > 0.99` through exp + Sinkhorn requires `static_diag_init ~= 6.0`).
      - `static_4hc`: uses uniform `static_alpha = 1/m` across all `m` streams (with `static_A = I_m`,
        `static_beta = 1_m`), differing from the original Hyper-Connections paper's one-hot
        `e_{k mod n}` initialization (arXiv:2409.19606).
    """

    def __init__(
        self,
        d_model: int,
        num_streams: int = 4,
        mode: str = "mhc",
        sinkhorn_iters: int = 10,
        static_diag_init: float = 1.5,
        use_triton: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.m = num_streams
        self.mode = mode
        self.use_mhc = mode == "mhc"
        self.dynamic = mode in ("mhc", "dyn_4hc")
        self.sinkhorn_iters = sinkhorn_iters
        self.use_triton = use_triton and _HAS_TRITON and (num_streams == 4)

        if self.use_mhc:
            self.static_alpha = nn.Parameter(torch.zeros(num_streams))
            self.static_A = nn.Parameter(torch.eye(num_streams) * static_diag_init)
            self.static_beta = nn.Parameter(torch.zeros(num_streams))
        else:
            self.static_alpha = nn.Parameter(torch.full((num_streams,), 1.0 / num_streams))
            self.static_A = nn.Parameter(torch.eye(num_streams))
            self.static_beta = nn.Parameter(torch.ones(num_streams))

        if self.dynamic:
            self.norm = RMSNorm(d_model)
            self.dyn_proj = nn.Linear(d_model, num_streams + 2, bias=False)
            nn.init.normal_(self.dyn_proj.weight, mean=0.0, std=0.02)
            self.s_alpha = nn.Parameter(torch.tensor(0.01))
            self.s_A = nn.Parameter(torch.tensor(0.01))
            self.s_beta = nn.Parameter(torch.tensor(0.01))

    def _compute_coeffs(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, m, _ = H.shape
        if self.dynamic:
            H_norm = self.norm(H)
            dyn = torch.tanh(self.dyn_proj(H_norm))
            alpha_raw = self.static_alpha.view(1, 1, m) + self.s_alpha * dyn[..., 0]
            beta_raw = self.static_beta.view(1, 1, m) + self.s_beta * dyn[..., 1]
            A_raw = self.static_A.view(1, 1, m, m) + self.s_A * dyn[..., 2:]
        else:
            alpha_raw = self.static_alpha.view(1, 1, m).expand(B, T, m)
            beta_raw = self.static_beta.view(1, 1, m).expand(B, T, m)
            A_raw = self.static_A.view(1, 1, m, m).expand(B, T, m, m)

        if self.use_mhc:
            alpha = F.softmax(alpha_raw.float(), dim=-1).to(H.dtype)
            beta = (2.0 * torch.sigmoid(beta_raw.float())).to(H.dtype)
            A = sinkhorn_knopp_birkhoff(A_raw, n_iters=self.sinkhorn_iters).to(H.dtype)
        else:
            alpha = alpha_raw.to(H.dtype)
            beta = beta_raw.to(H.dtype)
            A = A_raw.to(H.dtype)
        return alpha, A, beta

    def apply(self, H: torch.Tensor, subblock_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        alpha, A, beta = self._compute_coeffs(H)
        if self.use_triton and H.is_cuda:
            h_in = triton_hc_pre(H, alpha)
            y = subblock_fn(h_in)
            return triton_hc_post(H, A, beta, y)
        h_in = torch.matmul(alpha.unsqueeze(-2), H).squeeze(-2)
        y = subblock_fn(h_in)
        return torch.matmul(A, H) + beta.unsqueeze(-1) * y.unsqueeze(2)


# ==============================================================================
# 6. AttnDelta Block & Full Causal Language Model
# ==============================================================================
class AttnDeltaBlock(nn.Module):
    """Pre-norm layer combining KDAMixer or GlobalRNoPEGatedAttention with SwiGLU (+ optional Canon-C)."""

    def __init__(self, cfg: AttnDeltaConfig, layer_idx: int, is_first_attn: bool = False):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_attn = cfg.is_attn_layer(layer_idx)
        self.norm1 = RMSNorm(cfg.d_model)

        if self.is_attn:
            self.mixer: nn.Module = GlobalRNoPEGatedAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                attn_mode=cfg.attn_mode,
                swa_window=cfg.swa_window,
                qk_norm=cfg.qk_norm,
                gated_attention=cfg.gated_attention,
                use_rope=cfg.resolved_attn_use_rope(),
                rope_base=cfg.rope_base,
                max_seq_len=cfg.max_seq_len,
                dropout=cfg.dropout,
                use_sat_v0=cfg.use_sat_v0,
                is_first_attn=is_first_attn,
            )
        else:
            self.mixer = KDAMixer(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                chunk_size=cfg.kda_chunk_size,
                use_complex_kda=cfg.use_complex_kda,
                use_short_conv=cfg.kda_short_conv,
                low_rank_gate=cfg.kda_low_rank_gate,
                max_neg_log_alpha=cfg.kda_max_neg_log_alpha,
                use_fla=cfg.kda_use_fla,
                dropout=cfg.dropout,
            )

        self.norm2 = RMSNorm(cfg.d_model)
        self.canon_c = CausalDepthwiseConv1d(cfg.d_model, kernel_size=4, residual_init=True) if cfg.use_canon_c else None
        self.ffn = SwiGLU(cfg.d_model, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout)

    def mixer_subblock(
        self,
        x: torch.Tensor,
        layer_cache: Optional[Dict[str, Optional[torch.Tensor]]] = None,
        use_cache: bool = False,
        past_len: int = 0,
        v0_box: Optional[Dict[str, Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        if self.is_attn:
            return self.mixer(h, layer_cache=layer_cache, use_cache=use_cache, past_len=past_len, v0_box=v0_box)
        return self.mixer(h, layer_cache=layer_cache, use_cache=use_cache)

    def ffn_subblock(
        self,
        x: torch.Tensor,
        layer_cache: Optional[Dict[str, Optional[torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        h = self.norm2(x)
        if self.canon_c is not None:
            c_state = layer_cache.get("canon_c") if layer_cache is not None else None
            c_out, new_c_state = self.canon_c(h, conv_state=c_state, return_state=use_cache)
            if use_cache and layer_cache is not None:
                layer_cache["canon_c"] = new_c_state
            h = h + c_out
        return self.ffn(h)


class AttnDeltaModel(nn.Module):
    """Modular AttnDelta Causal Language Model (bit-exact checkpoint compatible across all ablation arms)."""

    def __init__(self, cfg: AttnDeltaConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

        blocks: List[AttnDeltaBlock] = []
        seen_attn = False
        for i in range(cfg.n_layers):
            is_attn = cfg.is_attn_layer(i)
            is_first = is_attn and (not seen_attn)
            if is_attn:
                seen_attn = True
            blocks.append(AttnDeltaBlock(cfg, layer_idx=i, is_first_attn=is_first))
        self.blocks = nn.ModuleList(blocks)

        self.residual_mode = cfg.residual_mode
        if cfg.residual_mode == "block_attnres":
            total_sublayers = 2 * cfg.n_layers
            n_blks = max(1, min(cfg.attnres_num_blocks, total_sublayers))
            self.attnres_block_size = max(1, math.ceil(total_sublayers / n_blks))
            self.attnres_reads = nn.ModuleList([DepthAttnRead(cfg.d_model) for _ in range(total_sublayers)])
            self.attnres_final_read = DepthAttnRead(cfg.d_model)
            self.hc_attn_gates = None
            self.hc_ffn_gates = None
        elif cfg.residual_mode in ("mhc", "static_4hc", "dyn_4hc"):
            self.attnres_reads = None
            self.attnres_final_read = None
            self.hc_attn_gates = nn.ModuleList([
                HyperConnectionGate(
                    d_model=cfg.d_model,
                    num_streams=cfg.num_streams,
                    mode=cfg.residual_mode,
                    sinkhorn_iters=cfg.mhc_sinkhorn_iters,
                    static_diag_init=cfg.mhc_static_diag_init,
                    use_triton=cfg.use_triton,
                )
                for _ in range(cfg.n_layers)
            ])
            self.hc_ffn_gates = nn.ModuleList([
                HyperConnectionGate(
                    d_model=cfg.d_model,
                    num_streams=cfg.num_streams,
                    mode=cfg.residual_mode,
                    sinkhorn_iters=cfg.mhc_sinkhorn_iters,
                    static_diag_init=cfg.mhc_static_diag_init,
                    use_triton=cfg.use_triton,
                )
                for _ in range(cfg.n_layers)
            ])
        else:
            self.attnres_reads = None
            self.attnres_final_read = None
            self.hc_attn_gates = None
            self.hc_ffn_gates = None

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._last_ce_backend: str = "uninitialized"
        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        skip_tokens = (
            "proj_beta", "alpha_up", "theta_up", "attn_out_gate", "v_gate",
            "dyn_proj", "static_", "s_alpha", "s_A", "s_beta", "query",
        )
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if not self.cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear) and mod is not self.lm_head:
                if any(tok in name for tok in skip_tokens):
                    continue
                std = resid_std if name.endswith(("out_proj", "w_down")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        return {"total": total, "non_emb": total - emb, "emb": emb}

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[AttnDeltaCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[AttnDeltaCache]]:
        B, T = input_ids.shape
        if use_cache and past_key_values is None:
            past_key_values = AttnDeltaCache(self.cfg.n_layers)
        past_len = past_key_values.seq_len if past_key_values is not None else 0

        x = self.emb_drop(self.tok_emb(input_ids))
        if x.is_cuda and torch.is_autocast_enabled():
            ac_dtype = torch.get_autocast_dtype("cuda")
            if ac_dtype in (torch.bfloat16, torch.float16):
                x = x.to(ac_dtype)
        v0_box: Dict[str, Optional[torch.Tensor]] = {"v0": None}

        if self.residual_mode == "block_attnres":
            assert self.attnres_reads is not None and self.attnres_final_read is not None
            norm_eps = self.attnres_final_read.key_norm.eps
            completed_blocks: List[torch.Tensor] = [x]
            completed_normed: List[torch.Tensor] = [DepthAttnRead.unit_rms_norm(x, norm_eps)]
            partial: Optional[torch.Tensor] = None
            sub_idx = 0
            b_size = self.attnres_block_size

            for i, blk in enumerate(self.blocks):
                lcache = past_key_values.get_layer(i) if past_key_values is not None else None

                if partial is not None:
                    cands = completed_blocks + [partial]
                    cands_normed = completed_normed + [DepthAttnRead.unit_rms_norm(partial, norm_eps)]
                else:
                    cands = completed_blocks
                    cands_normed = completed_normed
                h_in = self.attnres_reads[sub_idx](cands, normed_blocks=cands_normed)
                y_mix = blk.mixer_subblock(h_in, layer_cache=lcache, use_cache=use_cache, past_len=past_len, v0_box=v0_box)
                partial = y_mix if partial is None else (partial + y_mix)
                sub_idx += 1
                if (sub_idx % b_size) == 0:
                    completed_blocks.append(partial)
                    completed_normed.append(DepthAttnRead.unit_rms_norm(partial, norm_eps))
                    partial = None

                if partial is not None:
                    cands = completed_blocks + [partial]
                    cands_normed = completed_normed + [DepthAttnRead.unit_rms_norm(partial, norm_eps)]
                else:
                    cands = completed_blocks
                    cands_normed = completed_normed
                h_in = self.attnres_reads[sub_idx](cands, normed_blocks=cands_normed)
                y_ffn = blk.ffn_subblock(h_in, layer_cache=lcache, use_cache=use_cache)
                partial = y_ffn if partial is None else (partial + y_ffn)
                sub_idx += 1
                if (sub_idx % b_size) == 0:
                    completed_blocks.append(partial)
                    completed_normed.append(DepthAttnRead.unit_rms_norm(partial, norm_eps))
                    partial = None

            if partial is not None:
                final_cands = completed_blocks + [partial]
                final_normed = completed_normed + [DepthAttnRead.unit_rms_norm(partial, norm_eps)]
            else:
                final_cands = completed_blocks
                final_normed = completed_normed
            h_out = self.attnres_final_read(final_cands, normed_blocks=final_normed)

        elif self.residual_mode in ("mhc", "static_4hc", "dyn_4hc"):
            assert self.hc_attn_gates is not None and self.hc_ffn_gates is not None
            H = x.unsqueeze(2).expand(B, T, self.cfg.num_streams, self.cfg.d_model).contiguous()
            for i, blk in enumerate(self.blocks):
                lcache = past_key_values.get_layer(i) if past_key_values is not None else None
                H = self.hc_attn_gates[i].apply(
                    H,
                    lambda inp, _b=blk, _lc=lcache: _b.mixer_subblock(
                        inp, layer_cache=_lc, use_cache=use_cache, past_len=past_len, v0_box=v0_box
                    ),
                )
                H = self.hc_ffn_gates[i].apply(
                    H,
                    lambda inp, _b=blk, _lc=lcache: _b.ffn_subblock(inp, layer_cache=_lc, use_cache=use_cache),
                )
            h_out = H.mean(dim=2)

        else:
            h_out = x
            for i, blk in enumerate(self.blocks):
                lcache = past_key_values.get_layer(i) if past_key_values is not None else None
                h_out = h_out + blk.mixer_subblock(h_out, layer_cache=lcache, use_cache=use_cache, past_len=past_len, v0_box=v0_box)
                h_out = h_out + blk.ffn_subblock(h_out, layer_cache=lcache, use_cache=use_cache)

        h_out = self.final_norm(h_out)
        if past_key_values is not None and use_cache:
            past_key_values.seq_len = past_len + T
        return h_out, past_key_values

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[AttnDeltaCache] = None,
        use_cache: bool = False,
        return_hidden: bool = False,
    ):
        hidden, cache = self.forward_hidden(input_ids, past_key_values=past_key_values, use_cache=use_cache)
        if return_hidden:
            return (hidden, cache) if use_cache else hidden
        logits = self.lm_head(hidden)
        return (logits, cache) if use_cache else logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        do_sample: bool = False,
        eos_token_id: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Autoregressive text generation using the hybrid KDA-state + attention KV cache.

        Supports deterministic greedy decoding (`do_sample=False` or `temperature <= 0`) and
        stochastic sampling with temperature, top-k, and top-p (nucleus) filtering.
        """
        if input_ids.ndim != 2 or input_ids.size(1) < 1:
            raise ValueError(f"input_ids must have shape [B, T >= 1], got {tuple(input_ids.shape)}")
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if max_new_tokens == 0:
            return input_ids.clone()
        if top_p <= 0.0 or top_p > 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")

        was_training = self.training
        self.eval()
        try:
            B = input_ids.size(0)
            generated = input_ids
            logits, cache = self(input_ids, use_cache=True)
            finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)

            for step in range(max_new_tokens):
                next_logits = logits[:, -1, :].float()
                if (not do_sample) or (temperature <= 0.0):
                    next_tok = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = next_logits / float(temperature)
                    if top_k > 0 and top_k < scaled.size(-1):
                        kth_vals = torch.topk(scaled, top_k, dim=-1).values[:, -1:]
                        scaled = scaled.masked_fill(scaled < kth_vals, float("-inf"))
                    if top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                        sorted_probs = F.softmax(sorted_logits, dim=-1)
                        cum_probs = torch.cumsum(sorted_probs, dim=-1)
                        remove_mask = (cum_probs - sorted_probs) > float(top_p)
                        remove_mask[:, 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
                    probs = F.softmax(scaled, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1, generator=generator)

                if eos_token_id is not None:
                    next_tok = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(next_tok, int(eos_token_id)),
                        next_tok,
                    )
                    finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))

                generated = torch.cat([generated, next_tok], dim=1)
                if eos_token_id is not None and bool(finished.all().item()):
                    break
                if step + 1 < max_new_tokens:
                    logits, cache = self(next_tok, past_key_values=cache, use_cache=True)
            return generated
        finally:
            if was_training:
                self.train()

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        use_cce: bool = True,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        hidden, _ = self.forward_hidden(input_ids, past_key_values=None, use_cache=False)
        loss, backend = compute_efficient_ce_loss(
            hidden,
            self.lm_head.weight,
            targets,
            use_cce=use_cce,
            ignore_index=ignore_index,
        )
        self._last_ce_backend = backend
        return loss


# ==============================================================================
# 7. Named Scale Presets & Canonical Ablation Arm Builder
# ==============================================================================
SCALE_PRESETS: Dict[str, Dict[str, int]] = {
    "52m": {"d_model": 512, "n_heads": 8, "n_layers": 8},
    "125m": {"d_model": 768, "n_heads": 12, "n_layers": 12},
    "350m": {"d_model": 1024, "n_heads": 16, "n_layers": 24},
}

FRONTIER_ARMS = ("f3_kda_rnope", "block_attnres_kda", "mhc_kda", "static4hc_kda")
CANONICAL_ARMS = ("e0_baseline", "f3_kda_rnope", "block_attnres_kda", "mhc_kda", "static4hc_kda")
ALL_ARMS = ("e0_baseline", "f3_kda_rnope", "block_attnres_kda", "mhc_kda", "static4hc_kda", "dyn4hc_kda")


def build_attndelta_arm(
    arm: str,
    scale: str = "125m",
    attn_mode: str = "rnope_gated",
    use_complex_kda: bool = True,
    use_sat_v0: bool = False,
    max_seq_len: int = 16384,
    vocab_size: int = 50304,
) -> AttnDeltaConfig:
    """Build canonical AttnDelta ablation arm configurations."""
    if scale not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale {scale!r}; choose from {list(SCALE_PRESETS)}")
    dims = SCALE_PRESETS[scale]
    common = dict(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        use_complex_kda=use_complex_kda,
        attn_mode=attn_mode,
        use_sat_v0=use_sat_v0,
        **dims,
    )

    if arm == "e0_baseline":
        return AttnDeltaConfig(
            name=f"e0_baseline_{scale}",
            mixer_mode="attn",
            attn_mode="rnope_gated",
            attn_use_rope=True,
            gated_attention=False,
            residual_mode="standard",
            use_canon_c=False,
            use_sat_v0=False,
            **dims,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
        )
    if arm == "f3_kda_rnope":
        return AttnDeltaConfig(
            name=f"f3_kda_rnope_{scale}",
            mixer_mode="kda_3to1",
            residual_mode="standard",
            use_canon_c=True,
            **common,
        )
    if arm == "block_attnres_kda":
        return AttnDeltaConfig(
            name=f"block_attnres_kda_{scale}",
            mixer_mode="kda_3to1",
            residual_mode="block_attnres",
            attnres_num_blocks=8,
            use_canon_c=True,
            **common,
        )
    if arm == "mhc_kda":
        return AttnDeltaConfig(
            name=f"mhc_kda_{scale}",
            mixer_mode="kda_3to1",
            residual_mode="mhc",
            num_streams=4,
            mhc_sinkhorn_iters=10,
            mhc_static_diag_init=1.5,
            use_canon_c=True,
            **common,
        )
    if arm == "static4hc_kda":
        return AttnDeltaConfig(
            name=f"static4hc_kda_{scale}",
            mixer_mode="kda_3to1",
            residual_mode="static_4hc",
            num_streams=4,
            use_canon_c=True,
            **common,
        )
    if arm == "dyn4hc_kda":
        return AttnDeltaConfig(
            name=f"dyn4hc_kda_{scale}",
            mixer_mode="kda_3to1",
            residual_mode="dyn_4hc",
            num_streams=4,
            use_canon_c=True,
            **common,
        )
    raise ValueError(f"Unknown arm {arm!r}; choose from {list(ALL_ARMS)}")


# Backwards-compatible aliases for loading training-lab checkpoints
NextLLMv2Config = AttnDeltaConfig
NextLLMv2Cache = AttnDeltaCache
NextLLMv2Block = AttnDeltaBlock
NextLLMv2 = AttnDeltaModel
build_nextllm_v2_arm = build_attndelta_arm
