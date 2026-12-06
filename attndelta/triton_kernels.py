"""
Fused Triton CUDA kernels (with exact autograd forward & backward + CPU fallbacks) for:
1. Multi-Stream Hyper-Connections (Pre-Mix & Post-Mix, m=4):
   Eliminates memory-bandwidth overhead of repeated [B, T, m, D] reads/writes.
2. Exact Chunkwise WY-Gated DeltaNet Inter-Chunk Recurrence:
   Keeps the [d_h, d_h] fast-weight state W_c (and dW_c in backward) entirely
   in on-chip SRAM/registers across all chunks using Tensor Core tl.dot.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    HAS_TRITON = False


if HAS_TRITON:
    # ==========================================================================
    # 1. Fused Triton Kernels for Multi-Stream Hyper-Connections (m = 4)
    # ==========================================================================
    @triton.jit
    def _hc_pre_fwd_kernel(H_ptr, alpha_ptr, out_ptr, N, D, BLOCK_D: tl.constexpr):
        """Compute out[n, d] = sum_{i=0..3} alpha[n, i] * H[n, i, d]."""
        n = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        a0 = tl.load(alpha_ptr + n * 4 + 0).to(tl.float32)
        a1 = tl.load(alpha_ptr + n * 4 + 1).to(tl.float32)
        a2 = tl.load(alpha_ptr + n * 4 + 2).to(tl.float32)
        a3 = tl.load(alpha_ptr + n * 4 + 3).to(tl.float32)

        base = n * 4 * D + offs_d
        h0 = tl.load(H_ptr + base + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
        h1 = tl.load(H_ptr + base + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
        h2 = tl.load(H_ptr + base + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
        h3 = tl.load(H_ptr + base + 3 * D, mask=mask_d, other=0.0).to(tl.float32)

        acc = a0 * h0 + a1 * h1 + a2 * h2 + a3 * h3
        tl.store(out_ptr + n * D + offs_d, acc, mask=mask_d)

    @triton.jit
    def _hc_pre_bwd_kernel(H_ptr, alpha_ptr, dout_ptr, dH_ptr, dalpha_ptr, N, D, BLOCK_D: tl.constexpr):
        """Fused backward for pre-mix (1 block per token n, BLOCK_D >= D)."""
        n = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        dout = tl.load(dout_ptr + n * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        a0 = tl.load(alpha_ptr + n * 4 + 0).to(tl.float32)
        a1 = tl.load(alpha_ptr + n * 4 + 1).to(tl.float32)
        a2 = tl.load(alpha_ptr + n * 4 + 2).to(tl.float32)
        a3 = tl.load(alpha_ptr + n * 4 + 3).to(tl.float32)

        base = n * 4 * D + offs_d
        h0 = tl.load(H_ptr + base + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
        h1 = tl.load(H_ptr + base + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
        h2 = tl.load(H_ptr + base + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
        h3 = tl.load(H_ptr + base + 3 * D, mask=mask_d, other=0.0).to(tl.float32)

        tl.store(dH_ptr + base + 0 * D, dout * a0, mask=mask_d)
        tl.store(dH_ptr + base + 1 * D, dout * a1, mask=mask_d)
        tl.store(dH_ptr + base + 2 * D, dout * a2, mask=mask_d)
        tl.store(dH_ptr + base + 3 * D, dout * a3, mask=mask_d)

        tl.store(dalpha_ptr + n * 4 + 0, tl.sum(dout * h0, axis=0))
        tl.store(dalpha_ptr + n * 4 + 1, tl.sum(dout * h1, axis=0))
        tl.store(dalpha_ptr + n * 4 + 2, tl.sum(dout * h2, axis=0))
        tl.store(dalpha_ptr + n * 4 + 3, tl.sum(dout * h3, axis=0))

    @triton.jit
    def _hc_post_fwd_kernel(H_ptr, A_ptr, beta_ptr, y_ptr, out_ptr, N, D, BLOCK_D: tl.constexpr):
        """Compute out[n, j, d] = sum_{i=0..3} A[n, j, i] * H[n, i, d] + beta[n, j] * y[n, d]."""
        n = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        base = n * 4 * D + offs_d
        h0 = tl.load(H_ptr + base + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
        h1 = tl.load(H_ptr + base + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
        h2 = tl.load(H_ptr + base + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
        h3 = tl.load(H_ptr + base + 3 * D, mask=mask_d, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + n * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        A_base = A_ptr + n * 16
        b_base = beta_ptr + n * 4

        for j in tl.static_range(4):
            a0 = tl.load(A_base + j * 4 + 0).to(tl.float32)
            a1 = tl.load(A_base + j * 4 + 1).to(tl.float32)
            a2 = tl.load(A_base + j * 4 + 2).to(tl.float32)
            a3 = tl.load(A_base + j * 4 + 3).to(tl.float32)
            bj = tl.load(b_base + j).to(tl.float32)
            oj = a0 * h0 + a1 * h1 + a2 * h2 + a3 * h3 + bj * yv
            tl.store(out_ptr + base + j * D, oj, mask=mask_d)

    @triton.jit
    def _hc_post_bwd_kernel(
        H_ptr, A_ptr, beta_ptr, y_ptr, dout_ptr,
        dH_ptr, dA_ptr, dbeta_ptr, dy_ptr,
        N, D, BLOCK_D: tl.constexpr,
    ):
        """Fused single-pass backward for post-mix (1 block per token n, BLOCK_D >= D)."""
        n = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        base = n * 4 * D + offs_d
        h0 = tl.load(H_ptr + base + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
        h1 = tl.load(H_ptr + base + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
        h2 = tl.load(H_ptr + base + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
        h3 = tl.load(H_ptr + base + 3 * D, mask=mask_d, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + n * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        do0 = tl.load(dout_ptr + base + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
        do1 = tl.load(dout_ptr + base + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
        do2 = tl.load(dout_ptr + base + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
        do3 = tl.load(dout_ptr + base + 3 * D, mask=mask_d, other=0.0).to(tl.float32)

        A_base = A_ptr + n * 16
        b_base = beta_ptr + n * 4
        dA_base = dA_ptr + n * 16
        db_base = dbeta_ptr + n * 4

        b0 = tl.load(b_base + 0).to(tl.float32)
        b1 = tl.load(b_base + 1).to(tl.float32)
        b2 = tl.load(b_base + 2).to(tl.float32)
        b3 = tl.load(b_base + 3).to(tl.float32)

        dy = b0 * do0 + b1 * do1 + b2 * do2 + b3 * do3
        tl.store(dy_ptr + n * D + offs_d, dy, mask=mask_d)

        tl.store(db_base + 0, tl.sum(do0 * yv, axis=0))
        tl.store(db_base + 1, tl.sum(do1 * yv, axis=0))
        tl.store(db_base + 2, tl.sum(do2 * yv, axis=0))
        tl.store(db_base + 3, tl.sum(do3 * yv, axis=0))

        for i in tl.static_range(4):
            hi = h0 if i == 0 else (h1 if i == 1 else (h2 if i == 2 else h3))
            a0i = tl.load(A_base + 0 * 4 + i).to(tl.float32)
            a1i = tl.load(A_base + 1 * 4 + i).to(tl.float32)
            a2i = tl.load(A_base + 2 * 4 + i).to(tl.float32)
            a3i = tl.load(A_base + 3 * 4 + i).to(tl.float32)
            dhi = a0i * do0 + a1i * do1 + a2i * do2 + a3i * do3
            tl.store(dH_ptr + base + i * D, dhi, mask=mask_d)

            tl.store(dA_base + 0 * 4 + i, tl.sum(do0 * hi, axis=0))
            tl.store(dA_base + 1 * 4 + i, tl.sum(do1 * hi, axis=0))
            tl.store(dA_base + 2 * 4 + i, tl.sum(do2 * hi, axis=0))
            tl.store(dA_base + 3 * 4 + i, tl.sum(do3 * hi, axis=0))

    class _TritonHCPreFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, H: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
            B, T, m, D = H.shape
            assert m == 4
            H_c = H.contiguous()
            a_c = alpha.contiguous()
            N = B * T
            out = torch.empty((B, T, D), device=H.device, dtype=H.dtype)
            BLOCK_D = min(512, triton.next_power_of_2(D))
            grid = (N, triton.cdiv(D, BLOCK_D))
            _hc_pre_fwd_kernel[grid](H_c, a_c, out, N, D, BLOCK_D=BLOCK_D)
            ctx.save_for_backward(H_c, a_c)
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            H_c, a_c = ctx.saved_tensors
            B, T, _, D = H_c.shape
            N = B * T
            dout_c = dout.contiguous()
            dH = torch.empty_like(H_c)
            dalpha = torch.empty_like(a_c)
            BLOCK_D = triton.next_power_of_2(D)
            assert BLOCK_D <= 2048
            _hc_pre_bwd_kernel[(N,)](H_c, a_c, dout_c, dH, dalpha, N, D, BLOCK_D=BLOCK_D)
            return dH, dalpha

    class _TritonHCPostFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, H: torch.Tensor, A: torch.Tensor, beta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            B, T, m, D = H.shape
            assert m == 4
            H_c = H.contiguous()
            A_c = A.contiguous()
            b_c = beta.contiguous()
            y_c = y.contiguous()
            N = B * T
            out = torch.empty_like(H_c)
            BLOCK_D = min(512, triton.next_power_of_2(D))
            grid = (N, triton.cdiv(D, BLOCK_D))
            _hc_post_fwd_kernel[grid](H_c, A_c, b_c, y_c, out, N, D, BLOCK_D=BLOCK_D)
            ctx.save_for_backward(H_c, A_c, b_c, y_c)
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            H_c, A_c, b_c, y_c = ctx.saved_tensors
            B, T, _, D = H_c.shape
            N = B * T
            dout_c = dout.contiguous()
            dH = torch.empty_like(H_c)
            dA = torch.empty_like(A_c)
            dbeta = torch.empty_like(b_c)
            dy = torch.empty_like(y_c)
            BLOCK_D = triton.next_power_of_2(D)
            assert BLOCK_D <= 2048
            _hc_post_bwd_kernel[(N,)](
                H_c, A_c, b_c, y_c, dout_c, dH, dA, dbeta, dy, N, D, BLOCK_D=BLOCK_D
            )
            return dH, dA, dbeta, dy

    # ==========================================================================
    # 2. Fused Triton Kernel for Exact WY-Gated DeltaNet Inter-Chunk Recurrence
    # ==========================================================================
    @triton.jit
    def _wy_scan_fwd_kernel(
        U_ptr, P_ptr, K_ptr, gamma_ptr,
        W_hist_ptr, Delta_ptr, W_final_ptr,
        NC, C: tl.constexpr, D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)

        W = tl.zeros((D, D), dtype=tl.float32)

        stride_bh_cd = NC * C * D
        stride_nc_cd = C * D
        stride_bh_dd = NC * D * D
        stride_nc_dd = D * D

        base_u = U_ptr + bh * stride_bh_cd
        base_p = P_ptr + bh * stride_bh_cd
        base_k = K_ptr + bh * stride_bh_cd
        base_del = Delta_ptr + bh * stride_bh_cd
        base_wh = W_hist_ptr + bh * stride_bh_dd
        base_g = gamma_ptr + bh * NC

        idx_cd = offs_c[:, None] * D + offs_d[None, :]
        idx_dd = offs_d[:, None] * D + offs_d[None, :]

        for c in range(NC):
            tl.store(base_wh + c * stride_nc_dd + idx_dd, W)
            u_c = tl.load(base_u + c * stride_nc_cd + idx_cd).to(tl.float32)
            p_c = tl.load(base_p + c * stride_nc_cd + idx_cd).to(tl.float32)
            k_c = tl.load(base_k + c * stride_nc_cd + idx_cd).to(tl.float32)
            gam = tl.load(base_g + c).to(tl.float32)

            delta_c = u_c - tl.dot(p_c, tl.trans(W), allow_tf32=True)
            tl.store(base_del + c * stride_nc_cd + idx_cd, delta_c)
            W = gam * W + tl.dot(tl.trans(delta_c), k_c, allow_tf32=True)

        tl.store(W_final_ptr + bh * D * D + idx_dd, W)

    @triton.jit
    def _wy_scan_bwd_kernel(
        P_ptr, K_ptr, gamma_ptr, W_hist_ptr, Delta_ptr,
        dW_hist_ptr, dDelta_ptr,
        dU_ptr, dP_ptr, dK_ptr, dgamma_ptr,
        NC, C: tl.constexpr, D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)

        dW = tl.zeros((D, D), dtype=tl.float32)

        stride_bh_cd = NC * C * D
        stride_nc_cd = C * D
        stride_bh_dd = NC * D * D
        stride_nc_dd = D * D

        base_p = P_ptr + bh * stride_bh_cd
        base_k = K_ptr + bh * stride_bh_cd
        base_del = Delta_ptr + bh * stride_bh_cd
        base_wh = W_hist_ptr + bh * stride_bh_dd
        base_g = gamma_ptr + bh * NC

        base_dwh = dW_hist_ptr + bh * stride_bh_dd
        base_ddel = dDelta_ptr + bh * stride_bh_cd
        base_du = dU_ptr + bh * stride_bh_cd
        base_dp = dP_ptr + bh * stride_bh_cd
        base_dk = dK_ptr + bh * stride_bh_cd
        base_dg = dgamma_ptr + bh * NC

        idx_cd = offs_c[:, None] * D + offs_d[None, :]
        idx_dd = offs_d[:, None] * D + offs_d[None, :]

        for step in range(NC):
            c = NC - 1 - step
            w_c = tl.load(base_wh + c * stride_nc_dd + idx_dd).to(tl.float32)
            p_c = tl.load(base_p + c * stride_nc_cd + idx_cd).to(tl.float32)
            k_c = tl.load(base_k + c * stride_nc_cd + idx_cd).to(tl.float32)
            del_c = tl.load(base_del + c * stride_nc_cd + idx_cd).to(tl.float32)
            gam = tl.load(base_g + c).to(tl.float32)
            dwh_c = tl.load(base_dwh + c * stride_nc_dd + idx_dd).to(tl.float32)
            ddel_ext = tl.load(base_ddel + c * stride_nc_cd + idx_cd).to(tl.float32)

            dgam = tl.sum(dW * w_c)
            tl.store(base_dg + c, dgam)

            dk_c = tl.dot(del_c, dW, allow_tf32=True)
            tl.store(base_dk + c * stride_nc_cd + idx_cd, dk_c)

            ddel_tot = ddel_ext + tl.dot(k_c, tl.trans(dW), allow_tf32=True)
            tl.store(base_du + c * stride_nc_cd + idx_cd, ddel_tot)

            dp_c = -tl.dot(ddel_tot, w_c, allow_tf32=True)
            tl.store(base_dp + c * stride_nc_cd + idx_cd, dp_c)

            dW = dwh_c + gam * dW - tl.dot(tl.trans(ddel_tot), p_c, allow_tf32=True)

    class _TritonWYChunkScanFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, U: torch.Tensor, P: torch.Tensor, K_dec: torch.Tensor, gamma: torch.Tensor):
            BH, NC, C, D = U.shape
            assert C in (16, 32, 64) and D in (16, 32, 64), f"Unsupported C={C}, D={D}"
            U_c = U.contiguous().float()
            P_c = P.contiguous().float()
            K_c = K_dec.contiguous().float()
            g_c = gamma.contiguous().float()

            W_hist = torch.empty((BH, NC, D, D), device=U.device, dtype=torch.float32)
            Delta = torch.empty_like(U_c)
            W_final = torch.empty((BH, D, D), device=U.device, dtype=torch.float32)

            _wy_scan_fwd_kernel[(BH,)](
                U_c, P_c, K_c, g_c, W_hist, Delta, W_final,
                NC=NC, C=C, D=D, num_stages=1, num_warps=4,
            )
            ctx.save_for_backward(P_c, K_c, g_c, W_hist, Delta)
            return W_hist, Delta, W_final

        @staticmethod
        def backward(ctx, dW_hist: torch.Tensor, dDelta: torch.Tensor, _dW_final: torch.Tensor):
            P_c, K_c, g_c, W_hist, Delta = ctx.saved_tensors
            BH, NC, C, D = P_c.shape
            dW_hist_c = dW_hist.contiguous().float()
            dDelta_c = dDelta.contiguous().float()

            dU = torch.empty_like(P_c)
            dP = torch.empty_like(P_c)
            dK = torch.empty_like(K_c)
            dg = torch.empty_like(g_c)

            _wy_scan_bwd_kernel[(BH,)](
                P_c, K_c, g_c, W_hist, Delta,
                dW_hist_c, dDelta_c, dU, dP, dK, dg,
                NC=NC, C=C, D=D, num_stages=1, num_warps=4,
            )
            return dU, dP, dK, dg


def triton_hc_pre(H: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Fused 4-stream HC pre-mix on CUDA (exact PyTorch fallback on CPU)."""
    if HAS_TRITON and H.is_cuda and H.shape[2] == 4:
        return _TritonHCPreFn.apply(H, alpha)
    return torch.matmul(alpha.unsqueeze(-2), H).squeeze(-2)


def triton_hc_post(H: torch.Tensor, A: torch.Tensor, beta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Fused 4-stream HC post-mix on CUDA (exact PyTorch fallback on CPU)."""
    if HAS_TRITON and H.is_cuda and H.shape[2] == 4:
        return _TritonHCPostFn.apply(H, A, beta, y)
    return torch.matmul(A, H) + beta.unsqueeze(-1) * y.unsqueeze(2)


def triton_wy_chunk_scan(
    U: torch.Tensor, P: torch.Tensor, K_dec: torch.Tensor, gamma: torch.Tensor
):
    """Fused WY inter-chunk recurrence on CUDA (exact PyTorch fallback on CPU)."""
    if HAS_TRITON and U.is_cuda and U.shape[2] in (16, 32, 64) and U.shape[3] in (16, 32, 64):
        return _TritonWYChunkScanFn.apply(U, P, K_dec, gamma)
    BH, NC, _, D = U.shape
    W = torch.zeros((BH, D, D), device=U.device, dtype=torch.float32)
    w_hist = []
    deltas = []
    for c in range(NC):
        w_hist.append(W)
        dc = U[:, c].float() - torch.bmm(P[:, c].float(), W.transpose(-1, -2))
        deltas.append(dc)
        W = gamma[:, c].float().view(BH, 1, 1) * W + torch.bmm(dc.transpose(-1, -2), K_dec[:, c].float())
    return torch.stack(w_hist, dim=1), torch.stack(deltas, dim=1), W
