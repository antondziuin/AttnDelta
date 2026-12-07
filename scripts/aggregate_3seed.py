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

# 6 headline comparisons reported in README Table B (6 x 5 lengths = 30 tests)
HEADLINE_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("block_attnres_kda", "e0_baseline"),
    ("block_attnres_kda", "f3_kda_rnope"),
    ("block_attnres_kda", "mhc_kda"),
    ("block_attnres_kda", "static4hc_kda"),
    ("static4hc_kda", "f3_kda_rnope"),
    ("mhc_kda", "f3_kda_rnope"),
)


def apply_holm_bonferroni(pvals: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Compute step-down Holm-Bonferroni adjusted p-values across a family of tests."""
    valid = [(k, float(v)) for k, v in pvals.items() if v is not None and math.isfinite(float(v))]
    m = len(valid)
    adjusted: Dict[str, Optional[float]] = {k: None for k in pvals}
    if m == 0:
        return adjusted
    valid.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for rank, (k, p) in enumerate(valid):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 6)
    return adjusted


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
            "ci95_low": None,
            "ci95_high": None,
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
    ci95_low: Optional[float] = None
    ci95_high: Optional[float] = None

    if n >= 2:
        se = std_d / math.sqrt(n)
        if HAS_SCIPY and scipy_stats is not None:
            t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
            ci95_low = mean_d - t_crit * se
            ci95_high = mean_d + t_crit * se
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
        else:
            if n == 3:
                t_crit = 4.302652729911275
                ci95_low = mean_d - t_crit * se
                ci95_high = mean_d + t_crit * se
            if std_d > 1e-12:
                t_stat = float(mean_d / se)

    return {
        "n_paired": n,
        "mean_diff": round(mean_d, 5),
        "std_diff": round(std_d, 5),
        "ci95_low": round(ci95_low, 5) if ci95_low is not None else None,
        "ci95_high": round(ci95_high, 5) if ci95_high is not None else None,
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

    # Holm-Bonferroni multiple-testing correction across:
    # (1) 30 headline paired tests (6 headline README comparisons x 5 lengths)
    # (2) all 45 paired tests (9 pairwise comparisons x 5 lengths)
    headline_keys = {f"{a}__vs__{b}" for a, b in HEADLINE_COMPARISONS}
    raw_p_30: Dict[str, Optional[float]] = {}
    raw_p_all: Dict[str, Optional[float]] = {}
    for comp_key, comp in paired_tests.items():
        for L in lengths:
            tid = f"{comp_key}@{L}"
            pv = comp["by_length"][str(L)]["val_ppl"]["t_pvalue"]
            raw_p_all[tid] = pv
            if comp_key in headline_keys:
                raw_p_30[tid] = pv

    holm_30 = apply_holm_bonferroni(raw_p_30)
    holm_all = apply_holm_bonferroni(raw_p_all)

    for comp_key, comp in paired_tests.items():
        for L in lengths:
            tid = f"{comp_key}@{L}"
            entry = comp["by_length"][str(L)]["val_ppl"]
            entry["t_pvalue_holm_all"] = holm_all.get(tid)
            if comp_key in headline_keys:
                entry["t_pvalue_holm_30"] = holm_30.get(tid)

    surv_30 = sorted(
        [(k, raw_p_30[k], v) for k, v in holm_30.items() if v is not None and v < 0.05],
        key=lambda x: x[2],
    )
    surv_all = sorted(
        [(k, raw_p_all[k], v) for k, v in holm_all.items() if v is not None and v < 0.05],
        key=lambda x: x[2],
    )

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
            "Confirmation seeds ran across heterogeneous GPUs (A100-SXM4-80GB for seed=42; faster GPUs for "
            "several seed=43/44 runs; gpu_name was not logged in v1.0.x summaries). Use "
            "`a100_seed42_reference_efficiency` for homogeneous throughput comparison."
        ),
        "holm_bonferroni": {
            "headline_30": {
                "n_tests": sum(1 for v in raw_p_30.values() if v is not None),
                "n_significant_005": len(surv_30),
                "survivors": [{"test": k, "raw_p": rp, "holm_p": hp} for k, rp, hp in surv_30],
            },
            "all_45": {
                "n_tests": sum(1 for v in raw_p_all.values() if v is not None),
                "n_significant_005": len(surv_all),
                "survivors": [{"test": k, "raw_p": rp, "holm_p": hp} for k, rp, hp in surv_all],
            },
        },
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
        "- **Evaluation Protocol:** Fixed-span paired FineWeb-Edu validation (`131,072` identical target tokens across `1K, 2K, 4K, 8K, 16K`), `250M` training tokens (`1,908` steps), PolarExpress-NorMuon + WSD `1 - sqrt(prog)` cooldown.",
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

    hb30 = agg.get("holm_bonferroni", {}).get("headline_30", {})
    hb45 = agg.get("holm_bonferroni", {}).get("all_45", {})
    lines.extend([
        "",
        "## 3. Paired Significance Tests (`A - B`, negative = `A` lower PPL; matched by seed)",
        "",
        (
            f"*Note: With `n = 3` paired seeds (`df = 2`, $t_{{0.975,2}} = 4.303$), the exact two-sided Wilcoxon "
            f"signed-rank test has discrete minimum $p = 2^{{-(3-1)}} = 0.25$, and very large Cohen's $|d_z|$ "
            f"values reflect small-sample variance estimation. Holm-Bonferroni correction at $\\alpha = 0.05$: "
            f"**{hb30.get('n_significant_005', 0)}/{hb30.get('n_tests', 30)}** survive across the 30 headline "
            f"comparisons (`6 × 5` lengths) and **{hb45.get('n_significant_005', 0)}/{hb45.get('n_tests', 45)}** "
            f"across all 45 comparisons (`9 × 5`).*"
        ),
        "",
        "| Comparison (`A` vs `B`) | `n` | `2K` ΔPPL [95% CI] (raw `p` / Holm-30 `p`) | `4K` ΔPPL [95% CI] (raw `p` / Holm-30 `p`) | `16K` ΔPPL [95% CI] (raw `p`) | `2K` Wins |",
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

        def _fmt_p(d: Dict[str, Any], include_holm: bool = False) -> str:
            md = d["mean_diff"]
            lo = d.get("ci95_low")
            hi = d.get("ci95_high")
            tp = d["t_pvalue"]
            hp = d.get("t_pvalue_holm_30")
            if md is None:
                return "PENDING"
            if n_sh < 2:
                return f"{md:+.3f} *(n=1)*"
            ci_s = f"[{lo:+.2f}, {hi:+.2f}]" if (lo is not None and hi is not None) else ""
            tp_s = f"p={tp:.4f}" if tp is not None else "p=—"
            if include_holm and hp is not None:
                return f"{md:+.3f} {ci_s} ({tp_s} / H30={hp:.4f})"
            return f"{md:+.3f} {ci_s} ({tp_s})"

        lines.append(
            f"| `{comp['arm_a']}` vs `{comp['arm_b']}` | {n_sh} | "
            f"{_fmt_p(p2, include_holm=True)} | {_fmt_p(p4, include_holm=True)} | {_fmt_p(p16)} | {p2['a_better_count']}/{n_sh} |"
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
