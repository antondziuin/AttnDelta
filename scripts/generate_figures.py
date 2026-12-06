#!/usr/bin/env python3
"""
Publication-Quality 300-DPI Figure Generator for AttnDelta-125M.

Generates three figures from raw `*_seed*/summary.json` files (works cleanly both
on live partial confirmation runs and on the final 15/15 3-seed dataset):
  1. `fig1_context_extrapolation.png`: 5-arm 1K -> 16K fixed-span context extrapolation
     curves with ±1 SD shaded bands + zoomed [32, 40.5] PPL inset comparing residual topologies.
  2. `fig2_pareto_efficiency.png`: Two-panel efficiency frontier:
     (a) 2K Val PPL vs Homogeneous A100-80GB Training Throughput (tok/s)
     (b) 16K Extrapolation PPL vs Peak Training VRAM (GB)
  3. `fig3_training_convergence.png`: Multi-seed training loss convergence (0 -> 250M tokens)
     with ±1 SD bands, WSD cooldown onset marker (200M tok), and final-cooldown zoom inset.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from aggregate_3seed import ARM_ORDER, CONTEXT_LENGTHS, EXPECTED_SEEDS, aggregate_3seed, load_run_summaries

# Colorblind-safe Okabe-Ito inspired publication palette
ARM_STYLE: Dict[str, Dict[str, Any]] = {
    "block_attnres_kda": {"label": "AttnDelta (Block-AttnRes)", "color": "#0072B2", "marker": "o", "ls": "-", "zorder": 6},
    "static4hc_kda":     {"label": "Static 4-HC + CKDA/RNoPE",  "color": "#009E73", "marker": "s", "ls": "-", "zorder": 5},
    "mhc_kda":           {"label": "Sinkhorn mHC + CKDA/RNoPE", "color": "#CC79A7", "marker": "^", "ls": "--", "zorder": 4},
    "f3_kda_rnope":      {"label": "F3 Std Resid + CKDA/RNoPE", "color": "#E69F00", "marker": "D", "ls": "-.", "zorder": 4},
    "e0_baseline":       {"label": "E0 Baseline (RoPE Attn)",   "color": "#D55E00", "marker": "X", "ls": ":", "zorder": 3},
}


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def plot_context_extrapolation(agg: Dict[str, Any], out_path: Path) -> None:
    """Figure 1: 5-arm 1K -> 16K fixed-span extrapolation curves with ±1 SD bands + inset zoom."""
    fig, (ax_main, ax_zoom) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.05, 1.0]})
    xs = np.array(CONTEXT_LENGTHS, dtype=np.float64)
    x_ticks = list(CONTEXT_LENGTHS)
    x_labels = ["1K", "2K\n(train)", "4K\n(2x)", "8K\n(4x)", "16K\n(8x)"]

    for ax, is_zoom in ((ax_main, False), (ax_zoom, True)):
        ax.axvline(2048, color="#555555", linestyle="--", linewidth=1.1, alpha=0.65, zorder=1)
        for arm in ARM_ORDER:
            if is_zoom and arm == "e0_baseline":
                continue
            arm_d = agg["arms"][arm]
            if arm_d["n_seeds"] == 0:
                continue
            means = np.array([arm_d["val_ppl"][str(L)]["mean"] for L in CONTEXT_LENGTHS], dtype=np.float64)
            stds = np.array([arm_d["val_ppl"][str(L)]["std"] or 0.0 for L in CONTEXT_LENGTHS], dtype=np.float64)
            st = ARM_STYLE[arm]
            lbl = f"{st['label']} (n={arm_d['n_seeds']})"
            ax.plot(xs, means, label=lbl, color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=2.2, markersize=6.5, zorder=st["zorder"])
            if arm_d["n_seeds"] >= 2:
                ax.fill_between(xs, means - stds, means + stds, color=st["color"], alpha=0.15, zorder=st["zorder"] - 1)

        ax.set_xscale("log", base=2)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Evaluation Context Length (Fixed-Span 131K Identical Tokens)")
        ax.set_ylabel("Validation Perplexity (Lower is Better)")

    ax_main.set_title("A. Full Extrapolation (1K -> 16K): RoPE Collapse vs Hybrid RNoPE")
    e0_16k = agg["arms"]["e0_baseline"]["val_ppl"]["16384"]["mean"]
    att_16k = agg["arms"]["block_attnres_kda"]["val_ppl"]["16384"]["mean"]
    if e0_16k is not None:
        ax_main.annotate(
            f"RoPE collapse\n({e0_16k:.1f} PPL)",
            xy=(16384, e0_16k),
            xytext=(5800, e0_16k - 14.0),
            arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.3},
            fontsize=9,
            fontweight="bold",
            color="#D55E00",
        )
    kda_16k = [
        agg["arms"][a]["val_ppl"]["16384"]["mean"]
        for a in ("block_attnres_kda", "static4hc_kda", "mhc_kda", "f3_kda_rnope")
        if agg["arms"][a]["val_ppl"]["16384"]["mean"] is not None
    ]
    if kda_16k:
        lo_k, hi_k = min(kda_16k), max(kda_16k)
        ax_main.annotate(
            f"All 4 CKDA/RNoPE arms\n({lo_k:.1f}-{hi_k:.1f} PPL)",
            xy=(16384, lo_k),
            xytext=(4000, 56.0),
            arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.3},
            fontsize=8.8,
            fontweight="bold",
            color="#0072B2",
        )
    ax_main.legend(loc="upper left", fontsize=8.3)

    ax_zoom.set_title("B. Zoom on Hybrid 3:1 CKDA/RNoPE Residual Topologies")
    ax_zoom.legend(loc="upper left", fontsize=8.3)

    status_tag = "3-Seed Final (15/15)" if agg["is_complete_3seed"] else f"Preliminary ({agg['completed_runs']}/{agg['expected_runs']} runs)"
    fig.suptitle(f"AttnDelta-125M Fixed-Span Context Extrapolation — {status_tag}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_efficiency(agg: Dict[str, Any], out_path: Path) -> None:
    """Figure 2: Two-panel Pareto frontier (2K PPL vs A100 tok/s, 16K PPL vs Peak VRAM)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    pts1: List[Tuple[float, float, str]] = []
    for arm in ARM_ORDER:
        a = agg["arms"][arm]
        ref = a["a100_seed42_reference_efficiency"]
        ppl2k = a["val_ppl"]["2048"]["mean"]
        ppl2k_sd = a["val_ppl"]["2048"]["std"] or 0.0
        ppl16k = a["val_ppl"]["16384"]["mean"]
        ppl16k_sd = a["val_ppl"]["16384"]["std"] or 0.0
        vram = a["peak_vram_gb"]["mean"]
        if ref is None or ppl2k is None or ppl16k is None or vram is None:
            continue
        st = ARM_STYLE[arm]
        tps_k = ref["avg_tok_s"] / 1000.0
        pts1.append((tps_k, ppl2k, arm))

        ax1.errorbar(
            tps_k,
            ppl2k,
            yerr=(ppl2k_sd if a["n_seeds"] >= 2 else None),
            fmt=st["marker"],
            color=st["color"],
            markersize=9.5,
            capsize=4,
            linewidth=1.6,
            label=st["label"],
            zorder=st["zorder"],
        )
        ax1.annotate(
            f"{st['label'].split(' ')[0]}\n({ppl2k:.2f})",
            (tps_k, ppl2k),
            textcoords="offset points",
            xytext=(
                (-40, -28) if arm == "e0_baseline"
                else (8, 16) if arm == "f3_kda_rnope"
                else (8, -14) if arm in ("block_attnres_kda", "static4hc_kda")
                else (8, 7)
            ),
            fontsize=8.3,
            color=st["color"],
            fontweight="bold",
        )

        ax2.errorbar(
            vram,
            ppl16k,
            yerr=(ppl16k_sd if a["n_seeds"] >= 2 else None),
            fmt=st["marker"],
            color=st["color"],
            markersize=9.5,
            capsize=4,
            linewidth=1.6,
            label=st["label"],
            zorder=st["zorder"],
        )
        ax2.annotate(
            f"{st['label'].split(' ')[0]}\n({ppl16k:.1f})",
            (vram, ppl16k),
            textcoords="offset points",
            xytext=(
                (-28, -26) if arm == "block_attnres_kda"
                else (8, -14) if arm == "e0_baseline"
                else (7, 10) if arm in ("mhc_kda", "f3_kda_rnope")
                else (8, -14)
            ),
            fontsize=8.3,
            color=st["color"],
            fontweight="bold",
        )

    # Highlight Pareto frontier on Panel A (maximize tok/s, minimize 2K PPL)
    if pts1:
        pts_sorted = sorted(pts1, key=lambda x: -x[0])
        frontier = []
        best_ppl = float("inf")
        for x, y, _ in pts_sorted:
            if y < best_ppl:
                frontier.append((x, y))
                best_ppl = y
        if len(frontier) >= 2:
            fx, fy = zip(*frontier)
            ax1.plot(fx, fy, color="#444444", linestyle="--", linewidth=1.2, alpha=0.65, label="Pareto Frontier", zorder=1)

    ax1.set_xlabel("A100-SXM4-80GB Training Throughput (K tok/s, seed=42 ref)")
    ax1.set_ylabel("2K Validation Perplexity (Lower is Better)")
    ax1.set_title("A. Quality vs. Training Speed Pareto Frontier")
    ax1.margins(x=0.10, y=0.12)
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2.set_xlabel("Peak Training VRAM (GB, BS=8 x GA=8, Apple CCE)")
    ax2.set_ylabel("16K Extrapolation Perplexity (Log Scale)")
    ax2.set_yscale("log")
    ax2.set_yticks([35, 40, 50, 70, 100, 120, 150])
    ax2.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.margins(x=0.14, y=0.14)
    ax2.set_title("B. 8x Extrapolation Quality vs. Peak Memory")

    status_tag = "3-Seed Final (15/15)" if agg["is_complete_3seed"] else f"Preliminary ({agg['completed_runs']}/{agg['expected_runs']} runs)"
    fig.suptitle(f"AttnDelta-125M Efficiency & Memory Pareto Trade-Offs — {status_tag}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_convergence(by_arm: Dict[str, Dict[int, Dict[str, Any]]], agg: Dict[str, Any], out_path: Path) -> None:
    """Figure 3: Multi-seed training loss curves (0 -> 250M tokens) with WSD cooldown inset."""
    fig, (ax_full, ax_cool) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    for arm in ARM_ORDER:
        seed_map = by_arm.get(arm, {})
        if not seed_map:
            continue
        histories = [r.get("history", []) for r in seed_map.values() if r.get("history")]
        if not histories:
            continue

        # Align on common logged step indices
        common_steps = sorted(set.intersection(*(set(int(h["step"]) for h in hist) for hist in histories)))
        if not common_steps:
            continue
        tok_m = np.array([next(h["tokens_seen"] for h in histories[0] if int(h["step"]) == s) / 1e6 for s in common_steps], dtype=np.float64)
        loss_mat = np.array([[next(float(h["train_loss"]) for h in hist if int(h["step"]) == s) for s in common_steps] for hist in histories], dtype=np.float64)

        mean_l = loss_mat.mean(axis=0)
        std_l = loss_mat.std(axis=0, ddof=1) if loss_mat.shape[0] >= 2 else np.zeros_like(mean_l)
        st = ARM_STYLE[arm]
        lbl = f"{st['label']} (n={loss_mat.shape[0]})"

        # Skip step-1 init spike (>7.0) for cleaner readability while keeping step 50..1908
        mask_full = tok_m >= 5.0
        ax_full.plot(tok_m[mask_full], mean_l[mask_full], label=lbl, color=st["color"], linestyle=st["ls"], linewidth=2.0, zorder=st["zorder"])
        if loss_mat.shape[0] >= 2:
            ax_full.fill_between(tok_m[mask_full], (mean_l - std_l)[mask_full], (mean_l + std_l)[mask_full], color=st["color"], alpha=0.14, zorder=st["zorder"] - 1)

        mask_cool = tok_m >= 170.0
        if mask_cool.any():
            ax_cool.plot(tok_m[mask_cool], mean_l[mask_cool], label=lbl, color=st["color"], linestyle=st["ls"], marker=st["marker"], markersize=4.5, linewidth=2.0, zorder=st["zorder"])
            if loss_mat.shape[0] >= 2:
                ax_cool.fill_between(tok_m[mask_cool], (mean_l - std_l)[mask_cool], (mean_l + std_l)[mask_cool], color=st["color"], alpha=0.14, zorder=st["zorder"] - 1)

    for ax in (ax_full, ax_cool):
        ax.axvline(200.0, color="#555555", linestyle="--", linewidth=1.2, alpha=0.75)
        ax.set_xlabel("Training Tokens Seen (Millions, FineWeb-Edu)")
        ax.set_ylabel("Training Cross-Entropy Loss (Nats)")

    ax_full.set_title("A. Full Training Trajectory (Step 50 -> 1,908)")
    ylo, yhi = ax_full.get_ylim()
    ax_full.text(197.0, ylo + 0.38 * (yhi - ylo), "WSD 1-sqrt\ncooldown ->", fontsize=8.5, color="#444444", ha="right", va="center")
    ax_full.legend(loc="upper right", fontsize=8.1)

    ax_cool.set_title("B. Cooldown Phase Zoom (170M -> 250M Tokens)")
    ax_cool.legend(loc="upper right", fontsize=8.1)

    status_tag = "3-Seed Final (15/15)" if agg["is_complete_3seed"] else f"Preliminary ({agg['completed_runs']}/{agg['expected_runs']} runs)"
    fig.suptitle(f"AttnDelta-125M Training Convergence (PolarExpress-NorMuon) — {status_tag}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(results_dir: Path, figures_dir: Path, seeds: Sequence[int] = EXPECTED_SEEDS) -> List[Path]:
    _configure_matplotlib()
    agg = aggregate_3seed(results_dir, expected_seeds=seeds)
    by_arm = load_run_summaries(results_dir, expected_seeds=seeds)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        figures_dir / "fig1_context_extrapolation.png",
        figures_dir / "fig2_pareto_efficiency.png",
        figures_dir / "fig3_training_convergence.png",
    ]
    plot_context_extrapolation(agg, outputs[0])
    plot_pareto_efficiency(agg, outputs[1])
    plot_training_convergence(by_arm, agg, outputs[2])
    return outputs


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Generate 300-DPI publication figures for AttnDelta-125M")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results" / "raw")
    p.add_argument("--figures-dir", type=Path, default=repo_root / "figures")
    p.add_argument("--seeds", type=str, default="42,43,44")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    outs = generate_all_figures(args.results_dir, args.figures_dir, seeds=seeds)
    for p in outs:
        print(f"[OK] Wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
