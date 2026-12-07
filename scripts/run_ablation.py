#!/usr/bin/env python3
"""
AttnDelta Multi-Seed Ablation Runner & Fixed-Span Context Evaluator.

Reproduces all 5 canonical AttnDelta-125M ablation arms on FineWeb-Edu:
  - `e0_baseline`       : Pre-Norm RoPE + QK-Norm + SwiGLU Transformer (standard residual)
  - `f3_kda_rnope`      : 3:1 CKDA + Global RNoPE Gated-Attn + Canon-C (standard residual)
  - `block_attnres_kda` : 3:1 CKDA + Global RNoPE Gated-Attn + Block AttnRes (N=8) + Canon-C
  - `mhc_kda`           : 3:1 CKDA + Global RNoPE Gated-Attn + Sinkhorn mHC (m=4) + Canon-C
  - `static4hc_kda`     : 3:1 CKDA + Global RNoPE Gated-Attn + Static 4-HC (m=4) + Canon-C

Example:
    python scripts/run_ablation.py --prepare-data --data-dir data/ --train-tokens-data 300000000 --val-tokens-data 8000000
    python scripts/run_ablation.py --arm block_attnres_kda --scale 125m --seed 42 --data-dir data/ --out-dir results/raw --total-tokens 250000000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from attndelta import (
    ALL_ARMS,
    FRONTIER_ARMS,
    AttnDeltaModel,
    MemmapTokenStream,
    PolarExpressNorMuon,
    bench_cache_parity_and_decode,
    build_attndelta_arm,
    eval_fixed_span_context_ppl,
    wsd_lr_scale,
)

DEFAULT_DATA_DIR = _REPO_ROOT / "data"
DEFAULT_OUT_DIR = _REPO_ROOT / "results" / "raw"


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def prepare_finewebedu_tokens(
    data_dir: Path,
    train_tokens: int = 300_000_000,
    val_tokens: int = 8_000_000,
) -> Tuple[Path, Path]:
    """Stream & tokenize HuggingFaceFW/fineweb-edu (sample-10BT) into uint16 .bin files."""
    import tiktoken
    from datasets import load_dataset

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    train_tag = f"{train_tokens // 1_000_000}M"
    val_tag = f"{val_tokens // 1_000_000}M"
    train_bin = data_dir / f"finewebedu_train_{train_tag}.bin"
    val_bin = data_dir / f"finewebedu_val_{val_tag}.bin"

    if train_bin.exists() and val_bin.exists():
        print(
            f"[{_ts()}] [prepare] Cached: {train_bin} ({train_bin.stat().st_size / 1e6:.1f} MB), "
            f"{val_bin} ({val_bin.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        return train_bin, val_bin

    t0 = time.perf_counter()
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    n_threads = min(8, os.cpu_count() or 4)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it = iter(ds)

    def _dump(out_path: Path, limit: int) -> None:
        if out_path.exists():
            return
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        buf: List[int] = []
        written = 0
        doc_batch = 256
        with open(tmp_path, "wb") as f:
            while written < limit:
                texts: List[str] = []
                for _ in range(doc_batch):
                    try:
                        texts.append(next(it)["text"])
                    except StopIteration:
                        break
                if not texts:
                    break
                encoded = enc.encode_ordinary_batch(texts, num_threads=n_threads)
                for toks in encoded:
                    buf.extend(toks)
                    buf.append(eot)
                if len(buf) >= 2_000_000:
                    take = min(len(buf), limit - written)
                    arr = np.asarray(buf[:take], dtype=np.uint16)
                    f.write(arr.tobytes())
                    written += take
                    buf = buf[take:]
                    if written % 50_000_000 < 2_000_000 or written >= limit:
                        dt = time.perf_counter() - t0
                        print(
                            f"[{_ts()}] [prepare] {out_path.name}: {written / 1e6:.1f}M / {limit / 1e6:.1f}M "
                            f"({written / max(dt, 1e-3) / 1e6:.2f}M tok/s)",
                            flush=True,
                        )
            if buf and written < limit:
                take = min(len(buf), limit - written)
                arr = np.asarray(buf[:take], dtype=np.uint16)
                f.write(arr.tobytes())
                written += take
        os.replace(tmp_path, out_path)
        print(f"[{_ts()}] [prepare] Wrote {out_path} ({written:,} uint16 tokens).", flush=True)

    # Carve validation split first from a disjoint prefix of the stream
    _dump(val_bin, val_tokens)
    _dump(train_bin, train_tokens)
    return train_bin, val_bin


def _resolve_data_bins(train_bin: Optional[Path], val_bin: Optional[Path], data_dir: Optional[Path]) -> Tuple[Path, Path]:
    if train_bin is not None and val_bin is not None:
        return train_bin, val_bin
    search_dirs = [d for d in [data_dir, DEFAULT_DATA_DIR] if d is not None and d.exists()]
    for d in search_dirs:
        trains = sorted(d.glob("finewebedu_train_*.bin"), key=lambda p: p.stat().st_size, reverse=True)
        vals = sorted(d.glob("finewebedu_val_*.bin"), key=lambda p: p.stat().st_size, reverse=True)
        if trains and vals:
            return trains[0], vals[0]
    raise FileNotFoundError(
        f"No finewebedu_*.bin found in {search_dirs}. Pass --train-bin/--val-bin or run --prepare-data first."
    )


def _update_aggregate_summary(out_dir: Path) -> Dict[str, Any]:
    runs: Dict[str, Any] = {}
    for sp in sorted(out_dir.glob("*_seed*/summary.json")):
        try:
            d = json.loads(sp.read_text(encoding="utf-8"))
            key = f"{d['arm']}_seed{d['seed']}"
            runs[key] = {
                "arm": d["arm"],
                "seed": d["seed"],
                "val_loss": d["val_loss"],
                "val_ppl": d["val_ppl"],
                "avg_tok_s": d["avg_tok_s"],
                "peak_vram_gb": d["peak_vram_gb"],
                "decode_b1_tok_s": d["decode_bench"]["decode_b1_tok_s"],
                "cache_parity_pass": d["decode_bench"]["cache_parity_pass"],
                "fixed_span_eval": {k: v for k, v in d["fixed_span_eval"].items() if k != "lengths"},
            }
        except Exception:
            pass
    agg = {"updated_at": _ts(), "runs": runs}
    _atomic_write_json(out_dir / "ablation_summary.json", agg)
    return agg


def run_single_arm(args: argparse.Namespace, arm: str, seed: int) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_bin, val_bin = _resolve_data_bins(args.train_bin, args.val_bin, args.data_dir)
    train_mm = MemmapTokenStream(train_bin)
    val_mm = MemmapTokenStream(val_bin)

    run_dir = Path(args.out_dir) / f"{arm}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    ckpt_latest = run_dir / "ckpt_latest.pt"
    ckpt_final = run_dir / "ckpt_final.pt"

    if args.resume and summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing.get("status") == "done":
                print(f"[{_ts()}] [SKIP] {arm} seed={seed} already done (val_loss={existing.get('val_loss')}).", flush=True)
                return existing
        except Exception:
            pass

    _set_seed(seed)
    rng = np.random.default_rng(seed * 10007 + 1337)

    cfg = build_attndelta_arm(
        arm=arm,
        scale=args.scale,
        attn_mode=args.attn_mode,
        use_complex_kda=not args.no_complex_kda,
        use_sat_v0=args.sat_v0,
        max_seq_len=max(16384, args.seq_len),
    )
    model = AttnDeltaModel(cfg).to(device)
    pcounts = model.count_parameters()

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = args.steps if (args.steps is not None and args.steps > 0) else max(1, math.ceil(args.total_tokens / tokens_per_step))
    warmup_steps = max(1, int(total_steps * args.warmup_frac)) if total_steps >= 20 else max(1, total_steps // 5)

    if args.optimizer == "polar_normuon":
        optimizer: Any = PolarExpressNorMuon(
            model,
            muon_lr=args.muon_lr,
            adam_lr=args.adam_lr,
            weight_decay=args.muon_wd,
            adam_weight_decay=args.adam_wd,
            ns_steps=args.ns_steps,
            use_cwd=not args.no_cwd,
            qk_clip_tau=args.qk_clip_tau,
        )
        routing_info = optimizer.param_routing_summary()
    else:
        decay_p, nodecay_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or any(k in n.lower() for k in ("norm", "bias", "gate", "conv", "query", "static_", "hc_")):
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        optimizer = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": args.adam_wd}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=args.adam_lr,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )
        routing_info = {"optimizer": "adamw", "decay_tensors": len(decay_p), "nodecay_tensors": len(nodecay_p)}

    start_step = 0
    tokens_seen = 0
    history: List[Dict[str, Any]] = []
    if args.resume and ckpt_latest.exists():
        print(f"[{_ts()}] [resume] Loading {ckpt_latest}...", flush=True)
        ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        tokens_seen = int(ck.get("tokens_seen", start_step * tokens_per_step))
        history = list(ck.get("history", []))
        if "rng_bitgen_state" in ck:
            rng.bit_generator.state = ck["rng_bitgen_state"]
        print(f"[{_ts()}] [resume] Resumed {arm} seed={seed} at step {start_step}/{total_steps}.", flush=True)

    print(
        f"[{_ts()}] === AttnDelta | arm={arm} | scale={args.scale} | seed={seed} | "
        f"params={pcounts['total']/1e6:.2f}M (non-emb={pcounts['non_emb']/1e6:.2f}M) | "
        f"mixer={cfg.mixer_mode} (ckda={cfg.use_complex_kda}, attn={cfg.attn_mode}, rope={cfg.resolved_attn_use_rope()}) | "
        f"resid={cfg.residual_mode} | canon_c={cfg.use_canon_c} | "
        f"steps={total_steps} ({total_steps * tokens_per_step / 1e6:.1f}M tok) ===",
        flush=True,
    )
    print(f"[{_ts()}] [opt] {routing_info}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    amp_enabled = (not args.no_bf16) and (device.type == "cuda")
    model.train()
    t_start = time.perf_counter()
    t_window = t_start
    tok_window = 0
    last_loss = float("nan")
    last_grad_norm = 0.0

    for step in range(start_step, total_steps):
        lr_scale = wsd_lr_scale(step, total_steps, warmup_steps, args.decay_start, args.min_lr_scale)
        if isinstance(optimizer, PolarExpressNorMuon):
            optimizer.set_lr_scale(lr_scale)
        else:
            for pg in optimizer.param_groups:
                pg["lr"] = args.adam_lr * lr_scale

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum):
            bx, by = train_mm.sample_batch(rng, args.batch_size, args.seq_len, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                loss = model.compute_loss(bx, by, use_cce=args.use_cce)
            (loss / float(args.grad_accum)).backward()
            loss_accum += float(loss.item()) / float(args.grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        if not math.isfinite(loss_accum) or not math.isfinite(grad_norm):
            print(
                f"[{_ts()}] [ERROR] Non-finite loss={loss_accum} or grad_norm={grad_norm} at step {step + 1}.",
                flush=True,
            )
            sys.exit(3)

        if isinstance(optimizer, PolarExpressNorMuon):
            optimizer.step(model=model)
        else:
            optimizer.step()

        last_loss = loss_accum
        last_grad_norm = grad_norm
        tokens_seen += tokens_per_step
        tok_window += tokens_per_step
        cur_step = step + 1

        if cur_step == 1 or cur_step % args.log_every == 0 or cur_step == total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            tok_s = tok_window / max(now - t_window, 1e-6)
            t_window = now
            tok_window = 0
            qk_max = optimizer.last_max_qk_logit if isinstance(optimizer, PolarExpressNorMuon) else 0.0
            qk_trig = optimizer.qk_clip_triggers if isinstance(optimizer, PolarExpressNorMuon) else 0
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
            kda_backends = {getattr(blk.mixer, "_last_kda_backend", "") for blk in model.blocks if not blk.is_attn}
            kda_backend = sorted(b for b in kda_backends if b)[0] if kda_backends else "attn_only"
            rec = {
                "step": cur_step,
                "tokens_seen": tokens_seen,
                "train_loss": round(last_loss, 5),
                "grad_norm": round(last_grad_norm, 4),
                "lr_scale": round(lr_scale, 5),
                "tok_s": round(tok_s, 1),
                "max_qk_logit": round(qk_max, 2),
                "qk_clip_triggers": qk_trig,
                "ce_backend": model._last_ce_backend,
                "kda_backend": kda_backend,
                "peak_vram_gb": round(vram_gb, 2),
            }
            history.append(rec)
            print(
                f"[{_ts()}] step {cur_step:5d}/{total_steps} | loss={last_loss:.4f} | gnorm={last_grad_norm:.2f} | "
                f"lr_s={lr_scale:.3f} | tok/s={tok_s:,.0f} | qk_max={qk_max:.1f} (clip={qk_trig}) | "
                f"ce={model._last_ce_backend} | kda={kda_backend} | vram={vram_gb:.2f}GB",
                flush=True,
            )

        if args.save_every > 0 and (cur_step % args.save_every == 0) and cur_step < total_steps:
            _atomic_torch_save(
                ckpt_latest,
                {
                    "step": cur_step,
                    "tokens_seen": tokens_seen,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng_bitgen_state": rng.bit_generator.state,
                    "history": history,
                    "cfg": cfg.to_dict(),
                },
            )
            print(f"[{_ts()}] [ckpt] Saved atomic checkpoint at step {cur_step} -> {ckpt_latest}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_wall_s = time.perf_counter() - t_start
    avg_tok_s = max(1, tokens_seen - start_step * tokens_per_step) / max(total_wall_s, 1e-6)
    peak_vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0

    eval_lengths = [int(x) for x in args.eval_lengths.split(",") if x.strip()]
    print(f"[{_ts()}] [eval] Running fixed-span context PPL across lengths={eval_lengths}...", flush=True)
    ppl_res = eval_fixed_span_context_ppl(
        model,
        val_mm,
        lengths=eval_lengths,
        device=device,
        num_spans=args.eval_spans,
        use_bf16=not args.no_bf16,
        use_cce=args.use_cce,
    )
    decode_res = bench_cache_parity_and_decode(
        model,
        device=device,
        prefill_len=73,
        decode_steps=7,
        bench_decode_steps=args.bench_decode_steps,
        use_bf16=not args.no_bf16,
    )

    primary_L = str(args.seq_len) if str(args.seq_len) in ppl_res["lengths"] else str(eval_lengths[0])
    primary_loss = ppl_res["lengths"][primary_L]["loss"]
    primary_ppl = ppl_res["lengths"][primary_L]["ppl"]
    train_kda_backend = history[-1].get("kda_backend", "unknown") if history else "unknown"

    def _pkg_ver(pkg_name: str) -> Optional[str]:
        try:
            from importlib.metadata import version as _dist_version
            return _dist_version(pkg_name)
        except Exception:
            return None

    summary: Dict[str, Any] = {
        "status": "done",
        "arm": arm,
        "seed": seed,
        "scale": args.scale,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "fla_version": _pkg_ver("flash-linear-attention"),
        "cce_version": _pkg_ver("cut-cross-entropy"),
        "cfg": cfg.to_dict(),
        "params": pcounts,
        "optimizer_routing": routing_info,
        "ce_backend": model._last_ce_backend,
        "kda_backend": train_kda_backend,
        "steps": total_steps,
        "tokens_seen": tokens_seen,
        "wall_time_sec": round(total_wall_s, 2),
        "avg_tok_s": round(avg_tok_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "final_train_loss": round(last_loss, 5),
        "primary_eval_len": int(primary_L),
        "val_loss": primary_loss,
        "val_ppl": primary_ppl,
        "fixed_span_eval": ppl_res,
        "decode_bench": decode_res,
        "qk_clip_triggers": optimizer.qk_clip_triggers if isinstance(optimizer, PolarExpressNorMuon) else 0,
        "max_qk_logit": round(optimizer.last_max_qk_logit, 2) if isinstance(optimizer, PolarExpressNorMuon) else 0.0,
        "history": history,
    }

    if args.save_final_ckpt:
        compact_sd = {
            k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu())
            for k, v in model.state_dict().items()
        }
        _atomic_torch_save(
            ckpt_final,
            {
                "step": total_steps,
                "tokens_seen": tokens_seen,
                "model": compact_sd,
                "cfg": cfg.to_dict(),
                "summary": {k: v for k, v in summary.items() if k != "history"},
            },
        )
    if ckpt_latest.exists() and not args.keep_rolling_ckpt:
        try:
            ckpt_latest.unlink()
        except OSError:
            pass

    _atomic_write_json(summary_path, summary)
    _update_aggregate_summary(Path(args.out_dir))
    print(
        f"[{_ts()}] [DONE] {arm} seed={seed} | val_loss@{primary_L}={primary_loss:.4f} (ppl={primary_ppl:.2f}) | "
        f"ppl_maxL={ppl_res.get(f'ppl_{max(eval_lengths)}')} | decode_b1={decode_res['decode_b1_tok_s']} tok/s | "
        f"cache_diff={decode_res['cache_max_abs_diff']} | avg_tok/s={avg_tok_s:,.0f}",
        flush=True,
    )
    return summary


def evaluate_seed0_gate(out_dir: Path, seed: int = 42, margin: float = 0.0) -> Dict[str, Any]:
    """Evaluate Seed-0 triage arms against e0_baseline and write triage_seed0_gate.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_data: Dict[str, Dict[str, Any]] = {}
    for arm in ALL_ARMS:
        sp = out_dir / f"{arm}_seed{seed}" / "summary.json"
        if sp.exists():
            d = json.loads(sp.read_text(encoding="utf-8"))
            arms_data[arm] = {
                "val_loss": float(d["val_loss"]),
                "val_ppl": float(d["val_ppl"]),
                "avg_tok_s": float(d["avg_tok_s"]),
                "decode_b1_tok_s": float(d["decode_bench"]["decode_b1_tok_s"]),
                "ppl_16384": d["fixed_span_eval"].get("ppl_16384"),
            }

    if "e0_baseline" not in arms_data:
        raise FileNotFoundError(f"Missing e0_baseline seed={seed} summary in {out_dir}")

    e0_loss = arms_data["e0_baseline"]["val_loss"]
    frontier_present = [(arm, arms_data[arm]["val_loss"]) for arm in FRONTIER_ARMS if arm in arms_data]
    frontier_present.sort(key=lambda kv: kv[1])
    if not frontier_present:
        raise RuntimeError(f"No frontier arm summaries found in {out_dir} for seed={seed}")

    best_arm, best_loss = frontier_present[0]
    delta_vs_e0 = round(best_loss - e0_loss, 5)
    top2_arms = [a for a, _ in frontier_present[:2]]
    beats = bool(best_loss <= (e0_loss - margin))

    gate_payload = {
        "evaluated_at": _ts(),
        "seed": seed,
        "e0_val_loss": e0_loss,
        "best_arm": best_arm,
        "best_val_loss": best_loss,
        "delta_val_loss_vs_e0": delta_vs_e0,
        "margin_required": margin,
        "frontier_beats_baseline": beats,
        "top2_arms": top2_arms,
        "arms": arms_data,
    }
    _atomic_write_json(out_dir / "triage_seed0_gate.json", gate_payload)
    return gate_payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AttnDelta Multi-Seed Ablation Runner")
    p.add_argument("--prepare-data", action="store_true", help="Stream & tokenize FineWeb-Edu uint16 .bin files")
    p.add_argument("--evaluate-gate", action="store_true", help="Evaluate Seed-0 triage gate vs e0_baseline")
    p.add_argument("--run-top-k-seeds", action="store_true", help="Run confirmation seeds for top-K arms from gate JSON")

    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--train-bin", type=Path, default=None)
    p.add_argument("--val-bin", type=Path, default=None)
    p.add_argument("--train-tokens-data", type=int, default=300_000_000)
    p.add_argument("--val-tokens-data", type=int, default=8_000_000)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)

    p.add_argument("--arm", type=str, default="block_attnres_kda", choices=list(ALL_ARMS))
    p.add_argument("--scale", type=str, default="125m", choices=["52m", "125m", "350m"])
    p.add_argument("--attn-mode", type=str, default="rnope_gated", choices=["rnope_gated", "swa_flex"])
    p.add_argument("--no-complex-kda", action="store_true")
    p.add_argument("--sat-v0", action="store_true")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=str, default="43,44")
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--gate-margin", type=float, default=0.0)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--total-tokens", type=int, default=250_000_000)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--decay-start", type=float, default=0.80)
    p.add_argument("--min-lr-scale", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--optimizer", type=str, default="polar_normuon", choices=["polar_normuon", "adamw"])
    p.add_argument("--muon-lr", type=float, default=0.018)
    p.add_argument("--adam-lr", type=float, default=6e-4)
    p.add_argument("--muon-wd", type=float, default=0.05)
    p.add_argument("--adam-wd", type=float, default=0.10)
    p.add_argument("--ns-steps", type=int, default=5)
    p.add_argument("--no-cwd", action="store_true")
    p.add_argument("--qk-clip-tau", type=float, default=100.0)
    p.add_argument("--use-cce", action="store_true", default=True)
    p.add_argument("--no-cce", dest="use_cce", action="store_false")
    p.add_argument("--no-bf16", action="store_true")

    p.add_argument("--eval-lengths", type=str, default="1024,2048,4096,8192,16384")
    p.add_argument("--eval-spans", type=int, default=8)
    p.add_argument("--bench-decode-steps", type=int, default=64)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-final-ckpt", action="store_true", default=True)
    p.add_argument("--no-save-final-ckpt", dest="save_final_ckpt", action="store_false")
    p.add_argument("--keep-rolling-ckpt", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.prepare_data:
        prepare_finewebedu_tokens(args.data_dir, args.train_tokens_data, args.val_tokens_data)
        return
    if args.evaluate_gate:
        evaluate_seed0_gate(Path(args.out_dir), seed=args.seed, margin=args.gate_margin)
        return
    if args.run_top_k_seeds:
        gate_path = Path(args.out_dir) / "triage_seed0_gate.json"
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        top_arms = list(gate.get("top2_arms", []))[: args.top_k]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        for arm in top_arms:
            for sd in seeds:
                run_single_arm(args, arm=arm, seed=sd)
        return
    run_single_arm(args, arm=args.arm, seed=args.seed)


if __name__ == "__main__":
    main()
