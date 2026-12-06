"""
Core Transformer building blocks for AttnDelta:
- RMSNorm (F.rms_norm with BF16-autocast-safe weight casting)
- RotaryEmbedding (RoPE with dynamic length cache for context extrapolation)
- SwiGLU (64-aligned hidden dimension for Tensor Core efficiency)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Fused-friendly RMSNorm that casts weight to input dtype under BF16 autocast."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


class RotaryEmbedding(nn.Module):
    """RoPE with dynamic cos/sin cache supporting arbitrary length extrapolation."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, f"head_dim must be even for RoPE, got {head_dim}"
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_seq_len_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device, dtype=torch.float32)

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        self._max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]
        self.cos_cached = emb.cos().to(dtype=dtype)
        self.sin_cached = emb.sin().to(dtype=dtype)

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        pos_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_needed = int(pos_ids.max().item()) + 1 if pos_ids is not None else seq_len
        if (
            max_needed > self._max_seq_len_cached
            or self.cos_cached.device != device
            or self.cos_cached.dtype != dtype
        ):
            new_len = max(max_needed, self._max_seq_len_cached)
            self._build_cache(new_len, device=device, dtype=dtype)
        if pos_ids is not None:
            # pos_ids: [B, T] -> cos, sin: [B, 1, T, head_dim]
            return self.cos_cached[pos_ids].unsqueeze(1), self.sin_cached[pos_ids].unsqueeze(1)
        return self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0), self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q and k of shape [B, H, T, head_dim]."""
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network with 64-aligned hidden dimension."""

    def __init__(self, d_model: int, ffn_mult: float = 8.0 / 3.0, dropout: float = 0.0):
        super().__init__()
        hidden_dim = int(d_model * ffn_mult)
        hidden_dim = ((hidden_dim + 63) // 64) * 64
        self.hidden_dim = hidden_dim
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))
