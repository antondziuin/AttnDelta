"""
Long-Context Evaluation & Decode Parity Utilities for AttnDelta:
  1. `MemmapTokenStream`: deterministic zero-copy uint16 memmap dataset reader.
  2. `eval_fixed_span_context_ppl`: zero-confound multi-length context PPL evaluator
     evaluating EVERY length L in {1K, 2K, 4K, 8K, 16K} over the EXACT SAME set of
     contiguous target tokens via zero-logit-materialization CCE / chunked CE.
  3. `bench_cache_parity_and_decode`: strict IEEE FP32 parallel vs prefill+incremental
     decode parity verifier and real B=1 incremental decode throughput benchmark.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .models.attndelta import AttnDeltaModel, compute_efficient_ce_loss


class MemmapTokenStream:
    """Zero-copy deterministic uint16 memmap token loader."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n = int(self.data.shape[0])

    def sample_batch(
        self,
        rng: np.random.Generator,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = self.n - seq_len - 1
        if max_start <= 0:
            raise ValueError(f"Token stream {self.path} too small ({self.n}) for seq_len={seq_len}")
        starts = rng.integers(0, max_start, size=batch_size)
        x = np.empty((batch_size, seq_len), dtype=np.int64)
        y = np.empty((batch_size, seq_len), dtype=np.int64)
        for i, s in enumerate(starts):
            sl = self.data[s : s + seq_len + 1]
            x[i] = sl[:-1]
            y[i] = sl[1:]
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )


@torch.no_grad()
def eval_fixed_span_context_ppl(
    model: AttnDeltaModel,
    val_mm: MemmapTokenStream,
    lengths: List[int],
    device: torch.device,
    num_spans: int = 8,
    use_bf16: bool = True,
    use_cce: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate causal LM loss & PPL across multiple context lengths (e.g. 1K, 2K, 4K, 8K, 16K)
    over the EXACT SAME contiguous token spans.

    For max_len = max(lengths):
      - Carves `num_spans` evenly spaced non-overlapping spans of length `max_len + 1`.
      - For every length L in `lengths` (requiring max_len % L == 0):
        slices each span into `max_len // L` adjacent windows of length L so the union
        of target tokens is 100% identical across all evaluated lengths.
    """
    was_training = model.training
    model.eval()

    sorted_lens = sorted(set(int(L) for L in lengths))
    max_len = sorted_lens[-1]
    for L in sorted_lens:
        if max_len % L != 0:
            raise ValueError(f"max(lengths)={max_len} must be divisible by every eval length L={L}")

    max_possible_spans = (val_mm.n - 1) // max_len
    actual_spans = max(1, min(num_spans, max_possible_spans))
    span_stride = (val_mm.n - max_len - 1) // max(1, actual_spans) if actual_spans > 1 else max_len
    span_stride = max(max_len, span_stride)

    spans_x: List[np.ndarray] = []
    spans_y: List[np.ndarray] = []
    for k in range(actual_spans):
        start = k * span_stride
        if start + max_len + 1 > val_mm.n:
            break
        raw = val_mm.data[start : start + max_len + 1].astype(np.int64)
        spans_x.append(raw[:-1])
        spans_y.append(raw[1:])

    n_spans_used = len(spans_x)
    exact_eval_tokens = n_spans_used * max_len

    results: Dict[str, Any] = {
        "fixed_span_tokens": exact_eval_tokens,
        "num_spans": n_spans_used,
        "span_length": max_len,
        "lengths": {},
    }
    amp_enabled = use_bf16 and (device.type == "cuda")

    base_ppl: Optional[float] = None
    for L in sorted_lens:
        chunks_per_span = max_len // L
        mb = 4 if L <= 2048 else (2 if L <= 4096 else 1)

        all_x = []
        all_y = []
        for sx, sy in zip(spans_x, spans_y):
            for c in range(chunks_per_span):
                all_x.append(sx[c * L : (c + 1) * L])
                all_y.append(sy[c * L : (c + 1) * L])

        total_nll = 0.0
        total_tok = 0
        for i in range(0, len(all_x), mb):
            bx = torch.from_numpy(np.stack(all_x[i : i + mb])).to(device, non_blocking=True)
            by = torch.from_numpy(np.stack(all_y[i : i + mb])).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                hidden, _ = model.forward_hidden(bx, past_key_values=None, use_cache=False)
                loss, _ = compute_efficient_ce_loss(hidden, model.lm_head.weight, by, use_cce=use_cce)
            n_tok = int(by.numel())
            total_nll += float(loss.item()) * n_tok
            total_tok += n_tok

        assert total_tok == exact_eval_tokens, f"Token mismatch at L={L}: {total_tok} vs {exact_eval_tokens}"
        avg_loss = total_nll / max(1, total_tok)
        ppl = math.exp(min(avg_loss, 20.0))
        if base_ppl is None:
            base_ppl = ppl
        results["lengths"][str(L)] = {
            "loss": round(avg_loss, 5),
            "ppl": round(ppl, 3),
            "tokens": total_tok,
            "ppl_delta_vs_shortest": round(ppl - base_ppl, 3),
        }
        results[f"loss_{L}"] = round(avg_loss, 5)
        results[f"ppl_{L}"] = round(ppl, 3)

    if was_training:
        model.train()
    return results


@torch.no_grad()
def bench_cache_parity_and_decode(
    model: AttnDeltaModel,
    device: torch.device,
    prefill_len: int = 73,
    decode_steps: int = 7,
    bench_decode_steps: int = 64,
    use_bf16: bool = True,
    parity_tol: float = 5e-3,
) -> Dict[str, Any]:
    """
    1. Verifies IEEE FP32 parity between parallel full-sequence forward(x) and
       prefill(x[:, :prefill_len], use_cache=True) + step-by-step decode(x[:, t:t+1]).
    2. Benchmarks real B=1 incremental decode throughput using `use_cache=True`.
    """
    was_training = model.training
    model.eval()
    total_len = prefill_len + decode_steps

    g = torch.Generator(device="cpu").manual_seed(1234)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, total_len), generator=g).to(device)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        par_logits = model(tokens, use_cache=False)
        pre_logits, cache = model(tokens[:, :prefill_len], use_cache=True)
        step_logits = [pre_logits]
        for t in range(prefill_len, total_len):
            lt, cache = model(tokens[:, t : t + 1], past_key_values=cache, use_cache=True)
            step_logits.append(lt)
        inc_logits = torch.cat(step_logits, dim=1)
        max_abs_diff = float((par_logits.float() - inc_logits.float()).abs().max().item())
        mean_abs_diff = float((par_logits.float() - inc_logits.float()).abs().mean().item())
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    amp_enabled = use_bf16 and (device.type == "cuda")
    bench_prompt = torch.randint(0, model.cfg.vocab_size, (1, min(128, model.cfg.max_seq_len)), generator=g).to(device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        _, bcache = model(bench_prompt, use_cache=True)
        cur_tok = bench_prompt[:, -1:]
        for _ in range(min(8, max(1, bench_decode_steps // 4))):
            logits_w, bcache = model(cur_tok, past_key_values=bcache, use_cache=True)
            cur_tok = logits_w[:, -1:, :].argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(bench_decode_steps):
            logits_s, bcache = model(cur_tok, past_key_values=bcache, use_cache=True)
            cur_tok = logits_s[:, -1:, :].argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

    decode_tok_s = bench_decode_steps / max(dt, 1e-6)
    if was_training:
        model.train()
    return {
        "prefill_len": prefill_len,
        "decode_steps_checked": decode_steps,
        "cache_max_abs_diff": round(max_abs_diff, 6),
        "cache_mean_abs_diff": round(mean_abs_diff, 6),
        "cache_parity_pass": bool(max_abs_diff < parity_tol),
        "decode_b1_tok_s": round(decode_tok_s, 1),
    }
