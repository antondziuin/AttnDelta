"""
AttnDelta Optimizer & LR Schedule Stack:
- PolarExpressNorMuon:
  * Polar Express minimax polar decomposition (Amsel et al., arXiv:2505.16932), batched by shape
  * NorMuon post-polar neuron-level per-row 2nd-moment normalization (arXiv:2510.05491)
  * Cautious Weight Decay (CWD, arXiv:2510.12402) preserving spectral updates
  * MuonClip / QK-Clip (arXiv:2507.20534) zero-vocab-logit per-head QK logit clipping
  * Strict parameter routing: ONLY 2D hidden linear weights -> PolarExpress/NorMuon;
    tok_emb, lm_head, 1D norms/biases/convs/gates/HC/AttnRes -> decoupled Aux AdamW
- WSD (`1 - sqrt(prog)` cooldown) learning rate schedule
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def wsd_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_start_frac: float = 0.80,
    min_scale: float = 0.02,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule with `1 - sqrt(progress)` cooldown."""
    if step < warmup_steps:
        return float(step + 1) / max(1, warmup_steps)
    decay_start = int(total_steps * decay_start_frac)
    if step < decay_start:
        return 1.0
    prog = float(step - decay_start) / max(1, total_steps - decay_start)
    prog = min(1.0, max(0.0, prog))
    return max(min_scale, 1.0 - math.sqrt(prog))


def _optimal_quintic_remez(l_bound: float, u_bound: float) -> Tuple[float, float, float]:
    """Exact Chebyshev equioscillation solver from Polar Express (arXiv:2505.16932 App. G)."""
    if 1.0 - 5e-6 <= l_bound / u_bound:
        return (15.0 / 8.0) / u_bound, (-10.0 / 8.0) / (u_bound ** 3), (3.0 / 8.0) / (u_bound ** 5)
    q = (3.0 * l_bound + u_bound) / 4.0
    r = (l_bound + 3.0 * u_bound) / 4.0
    E = float("inf")
    old_E: Optional[float] = None
    a = b = c = 0.0
    for _ in range(64):
        if old_E is not None and abs(old_E - E) <= 1e-14:
            break
        old_E = E
        LHS = np.array([
            [l_bound, l_bound ** 3, l_bound ** 5, 1.0],
            [q, q ** 3, q ** 5, -1.0],
            [r, r ** 3, r ** 5, 1.0],
            [u_bound, u_bound ** 3, u_bound ** 5, -1.0],
        ], dtype=np.float64)
        a, b, c, E = np.linalg.solve(LHS, np.ones(4, dtype=np.float64))
        disc = max(0.0, 9.0 * b * b - 20.0 * a * c)
        sq = math.sqrt(disc)
        q2 = max(1e-18, (-3.0 * b - sq) / (10.0 * c))
        r2 = max(1e-18, (-3.0 * b + sq) / (10.0 * c))
        q, r = math.sqrt(q2), math.sqrt(r2)
    return float(a), float(b), float(c)


_POLAR_COEFFS_CACHE: Dict[Tuple[int, float, float], Tuple[Tuple[float, float, float], ...]] = {}


def compute_polar_express_coeffs(
    num_iters: int = 5,
    lower: float = 1e-3,
    safety_factor: float = 1.01,
    cushion: float = 0.02407327424182761,
) -> Tuple[Tuple[float, float, float], ...]:
    """Compute BF16-safe minimax-optimal Polar Express polynomial coefficients."""
    key = (num_iters, lower, safety_factor)
    cached = _POLAR_COEFFS_CACHE.get(key)
    if cached is not None:
        return cached
    l_cur = lower
    u_cur = 1.0
    coeffs: List[Tuple[float, float, float]] = []
    for i in range(num_iters):
        a, b, c = _optimal_quintic_remez(max(l_cur, cushion * u_cur), u_cur)
        if cushion * u_cur > l_cur:
            pl = a * l_cur + b * (l_cur ** 3) + c * (l_cur ** 5)
            pu = a * u_cur + b * (u_cur ** 3) + c * (u_cur ** 5)
            rescaler = 2.0 / (pl + pu)
            a *= rescaler
            b *= rescaler
            c *= rescaler
        if i < num_iters - 1 and safety_factor > 1.0:
            a /= safety_factor
            b /= (safety_factor ** 3)
            c /= (safety_factor ** 5)
        xs = np.linspace(l_cur, u_cur, 4096, dtype=np.float64)
        ys = a * xs + b * (xs ** 3) + c * (xs ** 5)
        l_cur = max(1e-7, float(ys.min()))
        u_cur = float(ys.max())
        coeffs.append((float(a), float(b), float(c)))
    result = tuple(coeffs)
    _POLAR_COEFFS_CACHE[key] = result
    return result


@torch.no_grad()
def _polar_express_batched(G_batch: torch.Tensor, coeffs: Tuple[Tuple[float, float, float], ...]) -> torch.Tensor:
    """Batched Polar Express polar factor computation for [N, R, C] matrix stack in BF16."""
    assert G_batch.ndim == 3
    X = G_batch.bfloat16()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    norms = X.float().flatten(1).norm(dim=1).view(-1, 1, 1).to(X.dtype)
    X = X / (1.02 * norms + 1e-7)
    for a, b, c in coeffs:
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2)
    return X


class PolarExpressNorMuon:
    """
    Hybrid Matrix Optimizer for AttnDelta:
      - Polar Express (arXiv:2505.16932): minimax iteration-dependent polar decomposition, batched by shape
      - NorMuon (arXiv:2510.05491): post-polar neuron-level 2nd-moment row RMS normalization
      - Cautious Weight Decay (CWD, arXiv:2510.12402): sign-aligned weight decay
      - MuonClip / QK-Clip (arXiv:2507.20534): zero-vocab-logit per-head QK logit clipping
      - Strict routing: ONLY 2D hidden linear weights -> PolarExpress/NorMuon;
        tok_emb, lm_head, engrams, 1D norms/biases/convs/gates/HC/AttnRes -> decoupled Aux AdamW.
    """

    EXCLUDED_NAME_SUBSTRINGS = (
        "tok_emb", "lm_head", "engram", "norm", "bias", "short_conv", "canon_c",
        "proj_beta", "alpha_down", "alpha_up", "theta_down", "theta_up",
        "attn_out_gate", "v_gate", "sdg_gate", "hc_", "static_", "dyn_proj",
        "s_alpha", "s_a", "s_beta", "attnres", "depth_read", "query",
    )

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.018,
        adam_lr: float = 6e-4,
        beta1: float = 0.95,
        beta2: float = 0.99,
        ns_steps: int = 5,
        weight_decay: float = 0.05,
        adam_weight_decay: float = 0.1,
        use_cwd: bool = True,
        qk_clip_tau: float = 100.0,
        eps: float = 1e-8,
    ):
        self.muon_lr = muon_lr
        self.adam_lr = adam_lr
        self._cur_muon_lr = muon_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        self.use_cwd = use_cwd
        self.qk_clip_tau = qk_clip_tau
        self.eps = eps
        self.step_count = 0
        self.qk_clip_triggers = 0
        self.last_max_qk_logit = 0.0
        self.polar_coeffs = compute_polar_express_coeffs(num_iters=ns_steps)

        muon_params: List[torch.Tensor] = []
        muon_names: List[str] = []
        adam_decay_params: List[torch.Tensor] = []
        adam_nodecay_params: List[torch.Tensor] = []
        adam_decay_names: List[str] = []
        adam_nodecay_names: List[str] = []

        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            lname = name.lower()
            is_excluded = any(sub in lname for sub in self.EXCLUDED_NAME_SUBSTRINGS)
            if p.ndim == 2 and not is_excluded and min(p.shape) >= 32:
                muon_params.append(p)
                muon_names.append(name)
            else:
                is_no_wd = (
                    p.ndim < 2
                    or any(
                        sub in lname
                        for sub in (
                            "norm", "bias", "short_conv", "canon_c", "hc_", "static_",
                            "s_alpha", "s_a", "s_beta", "attnres", "query",
                            "attn_out_gate", "v_gate", "sdg_gate", "proj_beta", "alpha_up", "theta_up",
                        )
                    )
                )
                if is_no_wd:
                    adam_nodecay_params.append(p)
                    adam_nodecay_names.append(name)
                else:
                    adam_decay_params.append(p)
                    adam_decay_names.append(name)

        self.muon_params = muon_params
        self.muon_names = muon_names
        self.adam_decay_names = adam_decay_names
        self.adam_nodecay_names = adam_nodecay_names
        # Duck-typed detection of attention modules with QK-Clip tracking so optim.py has zero circular imports
        self._attn_modules = [m for m in model.modules() if hasattr(m, "_last_max_qk_logits")]

        self.m_bufs = [torch.zeros_like(p) for p in muon_params]
        self.v_row_bufs = [torch.zeros((p.size(0), 1), device=p.device, dtype=torch.float32) for p in muon_params]

        shape_groups: Dict[Tuple[Tuple[int, int], torch.device, torch.dtype], List[int]] = defaultdict(list)
        for idx, p in enumerate(muon_params):
            shape_groups[(tuple(p.shape), p.device, p.dtype)].append(idx)
        self._shape_groups = list(shape_groups.values())

        adam_groups = []
        if adam_decay_params:
            adam_groups.append({"params": adam_decay_params, "weight_decay": adam_weight_decay})
        if adam_nodecay_params:
            adam_groups.append({"params": adam_nodecay_params, "weight_decay": 0.0})

        use_fused = any(p.is_cuda for p in (adam_decay_params + adam_nodecay_params))
        try:
            self.adam = torch.optim.AdamW(adam_groups, lr=adam_lr, betas=(0.9, 0.95), fused=use_fused)
        except Exception:
            self.adam = torch.optim.AdamW(adam_groups, lr=adam_lr, betas=(0.9, 0.95), fused=False)

    def param_routing_summary(self) -> Dict[str, Any]:
        return {
            "muon_tensors": len(self.muon_params),
            "muon_params": sum(p.numel() for p in self.muon_params),
            "muon_shape_buckets": len(self._shape_groups),
            "adam_decay_tensors": len(self.adam_decay_names),
            "adam_nodecay_tensors": len(self.adam_nodecay_names),
            "adam_params": sum(p.numel() for g in self.adam.param_groups for p in g["params"]),
        }

    def set_lr_scale(self, scale: float) -> None:
        self._cur_muon_lr = self.muon_lr * scale
        for pg in self.adam.param_groups:
            pg["lr"] = self.adam_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        for mod in self._attn_modules:
            mod._last_max_qk_logits = None

    @torch.no_grad()
    def step(self, model: Optional[nn.Module] = None) -> None:
        self.step_count += 1
        lr = self._cur_muon_lr
        bc2 = 1.0 - (self.beta2 ** self.step_count)

        for idxs in self._shape_groups:
            active_idxs = [i for i in idxs if self.muon_params[i].grad is not None]
            if not active_idxs:
                continue

            g_nesterov_list = []
            for i in active_idxs:
                g = self.muon_params[i].grad
                buf = self.m_bufs[i]
                buf.mul_(self.beta1).add_(g)
                g_nesterov_list.append(g.add(buf, alpha=self.beta1))

            G_stack = torch.stack(g_nesterov_list, dim=0)
            U_stack = _polar_express_batched(G_stack, self.polar_coeffs)

            rows, cols = U_stack.size(1), U_stack.size(2)
            aspect_scale = math.sqrt(max(1.0, float(rows) / float(cols)))

            for k_pos, i in enumerate(active_idxs):
                p = self.muon_params[i]
                u = U_stack[k_pos].float()

                row_sq = u.pow(2).mean(dim=-1, keepdim=True)
                v_row = self.v_row_bufs[i]
                v_row.mul_(self.beta2).add_(row_sq, alpha=1.0 - self.beta2)
                v_hat = v_row / bc2

                u_rms_before = u.pow(2).mean().add(self.eps).sqrt()
                u_norm = u / (v_hat.sqrt() + self.eps)
                u_rms_after = u_norm.pow(2).mean().add(self.eps).sqrt()
                u_final = u_norm * (u_rms_before / u_rms_after) * aspect_scale

                if self.weight_decay > 0.0:
                    if self.use_cwd:
                        wd_mask = (u_final * p.float() >= 0.0).to(p.dtype)
                        p.addcmul_(p, wd_mask, value=-lr * self.weight_decay)
                    else:
                        p.mul_(1.0 - lr * self.weight_decay)

                p.add_(u_final.to(p.dtype), alpha=-lr)

        self.adam.step()

        if model is not None and self.qk_clip_tau > 0.0:
            self.apply_qk_clip(model, tau=self.qk_clip_tau)

    @torch.no_grad()
    def apply_qk_clip(self, model: nn.Module, tau: float = 100.0) -> int:
        """MuonClip / QK-Clip: rescales offending heads' Q/K weights when max QK logit > tau."""
        triggered = 0
        global_max = 0.0
        for mod in model.modules():
            if hasattr(mod, "_last_max_qk_logits") and mod._last_max_qk_logits is not None:
                s_max_h = mod._last_max_qk_logits  # [H]
                cur_max = float(s_max_h.max().item())
                if cur_max > global_max:
                    global_max = cur_max
                over = s_max_h > tau
                if bool(over.any().item()):
                    H, d_h = mod.n_heads, mod.head_dim
                    gammas = torch.where(over, torch.sqrt(tau / s_max_h.clamp(min=1e-6)), torch.ones_like(s_max_h))
                    if getattr(mod, "q_norm", None) is not None and getattr(mod, "k_norm", None) is not None:
                        g_view = gammas.view(1, H, 1, 1).to(mod.q_norm.weight.dtype)
                        mod.q_norm.weight.mul_(g_view)
                        mod.k_norm.weight.mul_(g_view)
                    else:
                        g_rows = gammas.repeat_interleave(d_h).view(-1, 1).to(mod.qkv.weight.dtype)
                        D = mod.d_model
                        mod.qkv.weight[:D].mul_(g_rows)
                        mod.qkv.weight[D : 2 * D].mul_(g_rows)
                    triggered += int(over.sum().item())
                mod._last_max_qk_logits = None
        self.last_max_qk_logit = global_max
        self.qk_clip_triggers += triggered
        return triggered

    def state_dict(self) -> Dict[str, Any]:
        return {
            "step_count": self.step_count,
            "qk_clip_triggers": self.qk_clip_triggers,
            "m_bufs": [b.detach().cpu() for b in self.m_bufs],
            "v_row_bufs": [b.detach().cpu() for b in self.v_row_bufs],
            "adam": self.adam.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.step_count = int(state.get("step_count", 0))
        self.qk_clip_triggers = int(state.get("qk_clip_triggers", 0))
        for dst, src in zip(self.m_bufs, state["m_bufs"]):
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.v_row_bufs, state["v_row_bufs"]):
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        self.adam.load_state_dict(state["adam"])
