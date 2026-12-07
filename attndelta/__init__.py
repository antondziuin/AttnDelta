"""
AttnDelta: Hybrid 3:1 Complex Kimi Delta Attention + Global RNoPE Gated Attention
with Block Attention Residuals (Block-AttnRes) and PolarExpress-NorMuon.
"""

__version__ = "1.0.2"

from .eval_longctx import MemmapTokenStream, bench_cache_parity_and_decode, eval_fixed_span_context_ppl
from .models import (
    ALL_ARMS,
    CANONICAL_ARMS,
    FRONTIER_ARMS,
    SCALE_PRESETS,
    AttnDeltaBlock,
    AttnDeltaCache,
    AttnDeltaConfig,
    AttnDeltaModel,
    NextLLMv2,
    NextLLMv2Cache,
    NextLLMv2Config,
    build_attndelta_arm,
    build_nextllm_v2_arm,
    compute_efficient_ce_loss,
)
from .optim import PolarExpressNorMuon, compute_polar_express_coeffs, wsd_lr_scale

__all__ = [
    "__version__",
    "ALL_ARMS",
    "CANONICAL_ARMS",
    "FRONTIER_ARMS",
    "SCALE_PRESETS",
    "AttnDeltaBlock",
    "AttnDeltaCache",
    "AttnDeltaConfig",
    "AttnDeltaModel",
    "MemmapTokenStream",
    "NextLLMv2",
    "NextLLMv2Cache",
    "NextLLMv2Config",
    "PolarExpressNorMuon",
    "bench_cache_parity_and_decode",
    "build_attndelta_arm",
    "build_nextllm_v2_arm",
    "compute_efficient_ce_loss",
    "compute_polar_express_coeffs",
    "eval_fixed_span_context_ppl",
    "wsd_lr_scale",
]
