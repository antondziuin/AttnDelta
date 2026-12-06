"""
Fused Triton Block-Recursive Unit Lower-Triangular Matrix Inverse A = (I + L)^{-1}
for Chunkwise WY-Gated DeltaNet / KDA (C = 64), replacing cuBLAS `solve_triangular`
in both forward and backward passes on CUDA (with transparent PyTorch fallback on CPU).

Algorithm (Block-2x2 Recursive Inversion in on-chip SRAM):
  Given strictly lower-triangular L of shape [M, 64, 64]:
  1. Invert four 16x16 diagonal blocks A_00, A_11, A_22, A_33 via exact 4-step nilpotent doubling:
       (I + L_16)^{-1} = (I - L)(I + L^2)(I + L^4)(I + L^8)   [exact since L^16 == 0]
  2. Merge 16x16 -> 32x32 off-diagonal blocks via Tensor-Core tl.dot:
       A_10 = -A_11 @ L_10 @ A_00,   A_32 = -A_33 @ L_32 @ A_22
  3. Merge 32x32 -> 64x64 bottom-left block via Tensor-Core tl.dot:
       A_BL = -A_BR @ L_BL @ A_TL
  4. Backward (exact matrix calculus):
       Since A(I + L) = I => dL = -tril(A^T @ dA @ A^T, diagonal=-1)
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
    @triton.jit
    def _load_16x16(base_ptr, rb: tl.constexpr, cb: tl.constexpr):
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)
        return tl.load(base_ptr + (rb + r[:, None]) * 64 + (cb + c[None, :])).to(tl.float32)

    @triton.jit
    def _store_16x16(base_ptr, rb: tl.constexpr, cb: tl.constexpr, val):
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)
        tl.store(base_ptr + (rb + r[:, None]) * 64 + (cb + c[None, :]), val)

    @triton.jit
    def _tril_inv_16_step(L_blk):
        """Exact inverse of (I_16 + L_blk) where L_blk is strictly lower triangular [16, 16]."""
        offs = tl.arange(0, 16)
        eye = (offs[:, None] == offs[None, :]).to(tl.float32)
        A = eye - L_blk
        P = tl.dot(L_blk, L_blk, input_precision="ieee")
        A = A + tl.dot(A, P, input_precision="ieee")
        P = tl.dot(P, P, input_precision="ieee")
        A = A + tl.dot(A, P, input_precision="ieee")
        P = tl.dot(P, P, input_precision="ieee")
        A = A + tl.dot(A, P, input_precision="ieee")
        return A

    @triton.jit
    def _wy_inv_64_fwd_kernel(L_ptr, A_ptr, stride_m):
        """1 Triton program per 64x64 chunk matrix (M = B*H*NC programs in parallel)."""
        pid = tl.program_id(0)
        base_L = L_ptr + pid * stride_m
        base_A = A_ptr + pid * stride_m

        zeros = tl.zeros((16, 16), dtype=tl.float32)
        _store_16x16(base_A, 0, 16, zeros)
        _store_16x16(base_A, 0, 32, zeros)
        _store_16x16(base_A, 0, 48, zeros)
        _store_16x16(base_A, 16, 32, zeros)
        _store_16x16(base_A, 16, 48, zeros)
        _store_16x16(base_A, 32, 48, zeros)

        A00 = _tril_inv_16_step(_load_16x16(base_L, 0, 0))
        A11 = _tril_inv_16_step(_load_16x16(base_L, 16, 16))
        A22 = _tril_inv_16_step(_load_16x16(base_L, 32, 32))
        A33 = _tril_inv_16_step(_load_16x16(base_L, 48, 48))

        _store_16x16(base_A, 0, 0, A00)
        _store_16x16(base_A, 16, 16, A11)
        _store_16x16(base_A, 32, 32, A22)
        _store_16x16(base_A, 48, 48, A33)

        L10 = _load_16x16(base_L, 16, 0)
        A10 = -tl.dot(tl.dot(A11, L10, input_precision="ieee"), A00, input_precision="ieee")
        _store_16x16(base_A, 16, 0, A10)

        L32 = _load_16x16(base_L, 48, 32)
        A32 = -tl.dot(tl.dot(A33, L32, input_precision="ieee"), A22, input_precision="ieee")
        _store_16x16(base_A, 48, 32, A32)

        L20 = _load_16x16(base_L, 32, 0)
        L21 = _load_16x16(base_L, 32, 16)
        L30 = _load_16x16(base_L, 48, 0)
        L31 = _load_16x16(base_L, 48, 16)

        M20 = tl.dot(L20, A00, input_precision="ieee") + tl.dot(L21, A10, input_precision="ieee")
        M21 = tl.dot(L21, A11, input_precision="ieee")
        M30 = tl.dot(L30, A00, input_precision="ieee") + tl.dot(L31, A10, input_precision="ieee")
        M31 = tl.dot(L31, A11, input_precision="ieee")

        A20 = -tl.dot(A22, M20, input_precision="ieee")
        A21 = -tl.dot(A22, M21, input_precision="ieee")
        A30 = -(tl.dot(A32, M20, input_precision="ieee") + tl.dot(A33, M30, input_precision="ieee"))
        A31 = -(tl.dot(A32, M21, input_precision="ieee") + tl.dot(A33, M31, input_precision="ieee"))

        _store_16x16(base_A, 32, 0, A20)
        _store_16x16(base_A, 32, 16, A21)
        _store_16x16(base_A, 48, 0, A30)
        _store_16x16(base_A, 48, 16, A31)

    class _TritonWYInv64Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, L: torch.Tensor) -> torch.Tensor:
            orig_shape = L.shape
            assert orig_shape[-1] == 64 and orig_shape[-2] == 64
            L_flat = L.contiguous().view(-1, 64, 64).float()
            M = L_flat.size(0)
            A_flat = torch.empty_like(L_flat)
            _wy_inv_64_fwd_kernel[(M,)](L_flat, A_flat, L_flat.stride(0), num_warps=4)
            A = A_flat.view(orig_shape)
            ctx.save_for_backward(A)
            return A

        @staticmethod
        def backward(ctx, dA: torch.Tensor):
            (A,) = ctx.saved_tensors
            AT = A.transpose(-1, -2)
            dL = -torch.matmul(torch.matmul(AT, dA.float()), AT)
            dL = torch.tril(dL, diagonal=-1)
            return dL


def triton_wy_inv_64(L: torch.Tensor) -> torch.Tensor:
    """Fast exact inverse A = (I + L)^{-1} for strictly lower-triangular [..., 64, 64] L.

    Uses the fused Triton kernel on CUDA when Triton is installed, falling back to
    exact PyTorch `solve_triangular` on CPU or non-Triton environments.
    """
    if HAS_TRITON and L.is_cuda and L.shape[-1] == 64 and L.shape[-2] == 64:
        return _TritonWYInv64Fn.apply(L)
    C = L.shape[-1]
    eye = torch.eye(C, device=L.device, dtype=torch.float32)
    return torch.linalg.solve_triangular(eye + L.float(), eye.expand_as(L).float(), upper=False, unitriangular=True)
