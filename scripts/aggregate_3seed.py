#!/usr/bin/env python3
"""
AttnDelta-125M 3-Seed Statistical Aggregator & Markdown Table Generator.

Reads all `*_seed*/summary.json` files from `--results-dir` (e.g. all 15 runs across
5 arms x 3 seeds {42, 43, 44}), computes:
  - Per-arm `mean ± std`, `min`, `max`, and per-seed breakdowns for fixed-span
    Validation PPL & Loss across 1K, 2K, 4K, 8K, 16K, final train loss, cache parity,
    throughput (`avg_tok_s`, `decode_b1_tok_s`), and peak VRAM.
  - Separate homogeneous-GPU (`seed=42`, A100-SXM4-80GB) throughput comparison so
    multi-worker confirmation runs on heterogeneous GPUs never bias speed metrics.
  - Paired statistical tests across shared seeds (two-sided paired Student t-test,
    exact two-sided Wilcoxon signed-rank test, Cohen's d_z, and seed win-rate)
    for every key pairwise arm comparison across all 5 context lengths.
  - Writes machine-readable `results/attndelta_125m_3seed_summary.json` and
    publication-ready Markdown tables `results/attndelta_125m_3seed_tables.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except Exception:
    scipy_stats = None  # type: ignore
    HAS_SCIPY = False


ARM_ORDER: Tuple[str, ...] = (
    "block_attnres_kda",
    "static4hc_kda",
    "mhc_kda",
    "f3_kda_rnope",
    "e0_baseline",
)

ARM_DISPLAY_NAMES: Dict[str, str] = {
    "block_attnres_kda": "AttnDelta (Block-AttnRes + 3:1 CKDA/RNoPE)",
    "static4hc_kda": "Static 4-HC + 3:1 CKDA/RNoPE",
    "mhc_kda": "Sinkhorn mHC (m=4) + 3:1 CKDA/RNoPE",
    "f3_kda_rnope": "F3 Standard Resid + 3:1 CKDA/RNoPE",
    "e0_baseline": "E0 Baseline (RoPE + QK-Norm + SwiGLU)",
}

CONTEXT_LENGTHS: Tuple[int, ...] = (1024, 2048, 4096, 8192, 16384)
EXPECTED_SEEDS: Tuple[int, ...] = (42, 43, 44)

PAIRWISE_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("block_attnres_kda", "e0_baseline"),
    ("block_attnres_kda", "f3_kda_rnope"),
    ("block_attnres_kda", "mhc_kda"),
    ("block_attnres_kda", "static4hc_kda"),
    ("static4hc_kda", "f3_kda_rnope"),
    ("static4hc_kda", "e0_baseline"),
    ("mhc_kda", "f3_kda_rnope"),
    ("mhc_kda", "e0_baseline"),
    ("f3_kda_rnope", "e0_baseline"),
)


def _mean_std(values: Sequence[float]) -> Dict[str, Optional[float]]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    mean_v = float(arr.mean())
    std_v = float(arr.std(ddof=1)) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(mean_v, 5),
        "std": round(std_v, 5),
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
    }


def _paired_stats(a_vals: Sequence[float], b_vals: Sequence[float]) -> Dict[str, Any]:
    """Compute paired two-sided t-test, exact Wilcoxon signed-rank p-value, Cohen's d_z, and win count.

    Convention: diff = A - B (for PPL / Loss, negative diff means A is better than B).
    """
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert a.shape == b.shape
    n = int(a.size)
    diffs = a - b
    if n == 0:
        return {
            "n_paired": 0,
            "mean_diff": None,
            "std_diff": None,
            "cohen_dz": None,
            "t_stat": None,
            "t_pvalue": None,
            "wilcoxon_stat": None,
            "wilcoxon_pvalue": None,
            "a_better_count": 0,
        }

    mean_d = float(diffs.mean())
    std_d = float(diffs.std(ddof=1)) if n >= 2 else 0.0
    a_better = int((diffs < 0.0).sum())
    cohen_dz = (mean_d / std_d) if (n >= 2 and std_d > 1e-12) else None

    t_stat: Optional[float] = None
    t_pval: Optional[float] = None
    w_stat: Optional[float] = None
    w_pval: Optional[float] = None

    if n >= 2:
        if HAS_SCIPY and scipy_stats is not None:
            if std_d > 1e-12:
                res_t = scipy_stats.ttest_rel(a, b, alternative="two-sided")
                t_stat = float(res_t.statistic) if math.isfinite(float(res_t.statistic)) else None
                t_pval = float(res_t.pvalue) if math.isfinite(float(res_t.pvalue)) else None
            else:
                t_stat = 0.0 if abs(mean_d) <= 1e-12 else math.copysign(float("inf"), mean_d)
                t_pval = 1.0 if abs(mean_d) <= 1e-12 else 0.0

            nonzero = diffs[np.abs(diffs) > 1e-12]
            if nonzero.size >= 1:
                try:
                    res_w = scipy_stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="exact")
                    w_stat = float(res_w.statistic)
                    w_pval = float(res_w.pvalue)
                except Exception:
                    w_stat = None
                    w_pval = None
            else:
                w_stat = 0.0
                w_pval = 1.0
        elif std_d > 1e-12:
            t_stat = float(mean_d / (std_d / math.sqrt(n)))

    return {
        "n_paired": n,
        "mean_diff": round(mean_d, 5),
        "std_diff": round(std_d, 5),
        "cohen_dz": round(cohen_dz, 4) if cohen_dz is not None else None,
        "t_stat": round(t_stat, 4) if (t_stat is not None and math.isfinite(t_stat)) else None,
        "t_pvalue": round(t_pval, 6) if t_pval is not None else None,
        "wilcoxon_stat": round(w_stat, 4) if w_stat is not None else None,
        "wilcoxon_pvalue": round(w_pval, 6) if w_pval is not None else None,
        "wilcoxon_min_possible_p": round(2.0 ** (-(n - 1)), 6) if n >= 1 else None,
        "a_better_count": a_better,
    }


def load_run_summaries(results_dir: Path, expected_seeds: Sequence[int] = EXPECTED_SEEDS) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Load all completed `*_seed*/summary.json` files grouped by arm -> seed -> summary."""
    by_arm: Dict[str, Dict[int, Dict[str, Any]]] = {arm: {} for arm in ARM_ORDER}
    allowed_seeds = set(int(s) for s in expected_seeds)
    for sp in sorted(results_dir.glob("*_seed*/summary.json")):
        data = json.loads(sp.read_text(encoding="utf-8"))
        if data.get("status") != "done":
            continue
        arm = str(data["arm"])
        seed = int(data["seed"])
        if allowed_seeds and seed not in allowed_seeds:
            continue
        by_arm.setdefault(arm, {})[seed] = data
    return by_arm


def aggregate_3seed(
    results_dir: Path,
    expected_seeds: Sequence[int] = EXPECTED_SEEDS,
    lengths: Sequence[int] = CONTEXT_LENGTHS,
) -> Dict[str, Any]:
    """Aggregate multi-seed summaries and run paired significance tests."""
    by_arm = load_run_summaries(results_dir, expected_seeds=expected_seeds)
    expected_total = len(ARM_ORDER) * len(expected_seeds)
    completed_runs = sum(len(by_arm.get(a, {})) for a in ARM_ORDER)
    missing_runs = [
        f"{arm}_seed{sd}"
        for arm in ARM_ORDER
        for sd in expected_seeds
        if sd not in by_arm.get(arm, {})
    ]

    arms_summary: Dict[str, Any] = {}
    for arm in ARM_ORDER:
        seed_map = by_arm.get(arm, {})
        seeds_present = sorted(seed_map.keys())
        runs = [seed_map[s] for s in seeds_present]

        ppl_by_len: Dict[str, Any] = {}
        loss_by_len: Dict[str, Any] = {}
        for L in lengths:
            ppls = [float(r["fixed_span_eval"][f"ppl_{L}"]) for r in runs if f"ppl_{L}" in r.get("fixed_span_eval", {})]
            losses = [float(r["fixed_span_eval"][f"loss_{L}"]) for r in runs if f"loss_{L}" in r.get("fixed_span_eval", {})]
            ppl_by_len[str(L)] = {
                **_mean_std(ppls),
                "per_seed": {str(s): float(seed_map[s]["fixed_span_eval"][f"ppl_{L}"]) for s in seeds_present if f"ppl_{L}" in seed_map[s].get("fixed_span_eval", {})},
            }
            loss_by_len[str(L)] = {
                **_mean_std(losses),
                "per_seed": {str(s): float(seed_map[s]["fixed_span_eval"][f"loss_{L}"]) for s in seeds_present if f"loss_{L}" in seed_map[s].get("fixed_span_eval", {})},
            }

        parity_flags = [bool(r["decode_bench"]["cache_parity_pass"]) for r in runs]
        parity_diffs = [float(r["decode_bench"]["cache_max_abs_diff"]) for r in runs]
        tok_s_vals = [float(r["avg_tok_s"]) for r in runs]
        dec_vals = [float(r["decode_bench"]["decode_b1_tok_s"]) for r in runs]
        vram_vals = [float(r["peak_vram_gb"]) for r in runs]
        train_loss_vals = [float(r["final_train_loss"]) for r in runs]
        qk_clip_vals = [int(r.get("qk_clip_triggers", 0)) for r in runs]
        qk_max_vals = [float(r.get("max_qk_logit", 0.0)) for r in runs]

        s42 = seed_map.get(42)
        ref_a100 = None
        if s42 is not None:
            ref_a100 = {
                "seed": 42,
                "avg_tok_s": float(s42["avg_tok_s"]),
                "decode_b1_tok_s": float(s42["decode_bench"]["decode_b1_tok_s"]),
                "peak_vram_gb": float(s42["peak_vram_gb"]),
            }

        params_info = runs[0]["params"] if runs else None
        arms_summary[arm] = {
            "display_name": ARM_DISPLAY_NAMES.get(arm, arm),
            "seeds_present": seeds_present,
            "n_seeds": len(seeds_present),
            "complete": len(seeds_present) == len(expected_seeds),
            "params": params_info,
            "val_ppl": ppl_by_len,
            "val_loss": loss_by_len,
            "final_train_loss": _mean_std(train_loss_vals),
            "peak_vram_gb": _mean_std(vram_vals),
            "avg_tok_s_all_runs": _mean_std(tok_s_vals),
            "decode_b1_tok_s_all_runs": _mean_std(dec_vals),
            "a100_seed42_reference_efficiency": ref_a100,
            "cache_parity_pass_count": sum(1 for x in parity_flags if x),
            "cache_parity_total_count": len(parity_flags),
            "cache_max_abs_diff": _mean_std(parity_diffs),
            "total_qk_clip_triggers": sum(qk_clip_vals),
            "max_qk_logit": _mean_std(qk_max_vals),
        }

    # Pairwise paired tests across shared seeds
    paired_tests: Dict[str, Any] = {}
    for arm_a, arm_b in PAIRWISE_COMPARISONS:
        map_a = by_arm.get(arm_a, {})
        map_b = by_arm.get(arm_b, {})
        shared_seeds = sorted(set(map_a.keys()) & set(map_b.keys()))
        comp_key = f"{arm_a}__vs__{arm_b}"
        by_len: Dict[str, Any] = {}
        for L in lengths:
            ppl_a = [float(map_a[s]["fixed_span_eval"][f"ppl_{L}"]) for s in shared_seeds]
            ppl_b = [float(map_b[s]["fixed_span_eval"][f"ppl_{L}"]) for s in shared_seeds]
            loss_a = [float(map_a[s]["fixed_span_eval"][f"loss_{L}"]) for s in shared_seeds]
            loss_b = [float(map_b[s]["fixed_span_eval"][f"loss_{L}"]) for s in shared_seeds]
            by_len[str(L)] = {
                "val_ppl": _paired_stats(ppl_a, ppl_b),
                "val_loss": _paired_stats(loss_a, loss_b),
            }
        paired_tests[comp_key] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "shared_seeds": shared_seeds,
            "n_shared": len(shared_seeds),
            "by_length": by_len,
        }

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "expected_arms": list(ARM_ORDER),
        "expected_seeds": list(expected_seeds),
        "completed_runs": completed_runs,
        "expected_runs": expected_total,
        "is_complete_3seed": completed_runs == expected_total,
        "missing_runs": missing_runs,
        "scipy_available": HAS_SCIPY,
        "note_efficiency_hardware": (
            "Mathematical quality (fixed-span Val PPL/Loss, cache parity, peak VRAM) is hardware-invariant across "
            "A100-80GB and RTX PRO 6000 96 GB. Because confirmation seeds ran across heterogeneous GPUs, use "
            "`a100_seed42_reference_efficiency` for strictly apples-to-apples throughput comparison."
        ),
        "arms": arms_summary,
        "paired_tests": paired_tests,
    }


def _fmt_ms(stat: Dict[str, Optional[float]], dec: int = 2) -> str:
    n = stat.get("n") or 0
    if n == 0 or stat.get("mean") is None:
        return "PENDING"
    m = float(stat["mean"])
    if n == 1:
        return f"{m:.{dec}f} *(n=1)*"
    s = float(stat["std"] or 0.0)
    return f"{m:.{dec}f} ± {s:.{dec}f}"


def render_markdown_tables(agg: Dict[str, Any]) -> str:
    """Render publication-ready Markdown summary tables from aggregated JSON."""
    status = (
        f"COMPLETE ({agg['completed_runs']}/{agg['expected_runs']} runs)"
        if agg["is_complete_3seed"]
        else f"IN PROGRESS ({agg['completed_runs']}/{agg['expected_runs']} runs; missing: {', '.join(agg['missing_runs'])})"
    )
    lines: List[str] = [
        "# AttnDelta-125M 3-Seed Ablation Summary Tables",
        "",
        f"- **Status:** {status}",
        f"- **Generated:** `{agg['generated_at']}`",
        "- **Evaluation Protocol:** Fixed-span zero-confound FineWeb-Edu validation (`131,072` identical target tokens across `1K, 2K, 4K, 8K, 16K`), `250M` training tokens (`1,908` steps), PolarExpress-NorMuon + WSD `1 - sqrt(prog)` cooldown.",
        "",
        "## 1. Fixed-Span Context Extrapolation Perplexity (`mean ± std` across seeds)",
        "",
        "| Arm | Seeds | Params (M) | 1K PPL | **2K PPL (Train L)** | 4K PPL | 8K PPL | **16K PPL (8x Extrap)** | Cache Parity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARM_ORDER:
        a = agg["arms"][arm]
        params_m = f"{a['params']['total'] / 1e6:.2f}" if a["params"] else "PENDING"
        par_str = f"{a['cache_parity_pass_count']}/{a['cache_parity_total_count']} PASS" if a["cache_parity_total_count"] else "PENDING"
        row = (
            f"| `{arm}` | {a['n_seeds']}/3 | {params_m} | "
            f"{_fmt_ms(a['val_ppl']['1024'])} | **{_fmt_ms(a['val_ppl']['2048'])}** | "
            f"{_fmt_ms(a['val_ppl']['4096'])} | {_fmt_ms(a['val_ppl']['8192'])} | "
            f"**{_fmt_ms(a['val_ppl']['16384'])}** | {par_str} |"
        )
        lines.append(row)

    lines.extend([
        "",
        "## 2. Efficiency & Stability (Apples-to-Apples A100-SXM4-80GB `seed=42` + Multi-Seed Peak VRAM)",
        "",
        "| Arm | Peak VRAM (GB, mean ± std) | A100-80GB Train (`tok/s`) | A100-80GB Decode `B=1` (`tok/s`) | Max QK Logit (mean) | QK-Clip Triggers |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for arm in ARM_ORDER:
        a = agg["arms"][arm]
        ref = a["a100_seed42_reference_efficiency"]
        tr_tps = f"{ref['avg_tok_s']:,.0f}" if ref else "PENDING"
        dec_tps = f"{ref['decode_b1_tok_s']:.1f}" if ref else "PENDING"
        qk_m = f"{a['max_qk_logit']['mean']:.2f}" if a["max_qk_logit"]["mean"] is not None else "PENDING"
        lines.append(
            f"| `{arm}` | {_fmt_ms(a['peak_vram_gb'])} | {tr_tps} | {dec_tps} | {qk_m} | {a['total_qk_clip_triggers']} |"
        )

    lines.extend([
        "",
        "## 3. Paired Significance Tests (`A - B`, negative = `A` lower PPL; matched by seed)",
        "",
        "*Note: For `n = 3` paired seeds, the exact two-sided Wilcoxon signed-rank test has a discrete minimum possible p-value of `2^{-(3-1)} = 0.25`. We therefore report paired `mean ± std`, two-sided paired Student t-test `p`, exact Wilcoxon `p`, Cohen's `d_z`, and seed win-rate (`wins/n`).*",
        "",
        "| Comparison (`A` vs `B`) | `n` | `2K` ΔPPL (`t`-test `p` / Wilcoxon `p`) | `4K` ΔPPL (`t`-test `p`) | `16K` ΔPPL (`t`-test `p`) | `2K` Wins |",
        "|---|---:|---|---|---|---:|",
    ])
    for comp_key, comp in agg["paired_tests"].items():
        n_sh = comp["n_shared"]
        if n_sh == 0:
            lines.append(f"| `{comp['arm_a']}` vs `{comp['arm_b']}` | 0 | PENDING | PENDING | PENDING | — |")
            continue
        p2 = comp["by_length"]["2048"]["val_ppl"]
        p4 = comp["by_length"]["4096"]["val_ppl"]
        p16 = comp["by_length"]["16384"]["val_ppl"]

        def _fmt_p(d: Dict[str, Any], include_w: bool = False) -> str:
            md = d["mean_diff"]
            sd = d["std_diff"]
            tp = d["t_pvalue"]
            wp = d["wilcoxon_pvalue"]
            if md is None:
                return "PENDING"
            base = f"{md:+.3f}" if n_sh < 2 else f"{md:+.3f} ± {sd:.3f}"
            if n_sh < 2:
                return f"{base} *(n=1)*"
            tp_s = f"p={tp:.4f}" if tp is not None else "p=—"
            if include_w:
                wp_s = f"W p={wp:.4f}" if wp is not None else "W p=—"
                return f"{base} ({tp_s} / {wp_s})"
            return f"{base} ({tp_s})"

        lines.append(
            f"| `{comp['arm_a']}` vs `{comp['arm_b']}` | {n_sh} | "
            f"{_fmt_p(p2, include_w=True)} | {_fmt_p(p4)} | {_fmt_p(p16)} | {p2['a_better_count']}/{n_sh} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Aggregate AttnDelta-125M 3-seed results & compute paired stats")
    p.add_argument(
        "--results-dir",
        type=Path,
        default=repo_root / "results" / "raw",
        help="Directory containing `<arm>_seed<S>/summary.json` folders",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=repo_root / "results" / "attndelta_125m_3seed_summary.json",
    )
    p.add_argument(
        "--out-md",
        type=Path,
        default=repo_root / "results" / "attndelta_125m_3seed_tables.md",
    )
    p.add_argument("--seeds", type=str, default="42,43,44")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    agg = aggregate_3seed(args.results_dir, expected_seeds=seeds)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown_tables(agg)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(
        f"[OK] Aggregated {agg['completed_runs']}/{agg['expected_runs']} runs "
        f"(complete={agg['is_complete_3seed']}) -> {args.out_json} & {args.out_md}"
    )


if __name__ == "__main__":
    main()
