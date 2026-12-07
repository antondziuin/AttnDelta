"""
Unit tests for `scripts/aggregate_3seed.py` (mean ± std, paired t-test, exact Wilcoxon,
JSON + Markdown tables, partial vs complete detection) and `scripts/generate_figures.py`
(300-DPI PNG generation).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

import aggregate_3seed as agg_mod
import generate_figures as fig_mod


def _write_synthetic_run(
    root: Path,
    arm: str,
    seed: int,
    base_ppl_2k: float,
    ppl_16k: float,
    vram_gb: float,
    tok_s: float,
) -> None:
    run_dir = root / f"{arm}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_offset = {42: 0.0, 43: -0.22, 44: 0.18}[seed]
    ppls: Dict[int, float] = {
        1024: round(base_ppl_2k + 1.15 + seed_offset, 3),
        2048: round(base_ppl_2k + seed_offset, 3),
        4096: round(base_ppl_2k - 0.08 + seed_offset, 3),
        8192: round(base_ppl_2k + 1.35 + seed_offset, 3),
        16384: round(ppl_16k + seed_offset * 1.5, 3),
    }
    fse: Dict[str, object] = {"fixed_span_tokens": 131072, "num_spans": 8, "span_length": 16384, "lengths": {}}
    for L, p in ppls.items():
        loss = round(math.log(p), 5)
        fse[f"ppl_{L}"] = p
        fse[f"loss_{L}"] = loss
        fse["lengths"][str(L)] = {"loss": loss, "ppl": p, "tokens": 131072}  # type: ignore

    history = []
    for step in (1, 50, 500, 1000, 1500, 1600, 1800, 1908):
        frac = step / 1908.0
        loss_val = round(math.log(base_ppl_2k) + 1.8 * math.exp(-3.5 * frac) + seed_offset * 0.01, 5)
        history.append({"step": step, "tokens_seen": step * 131072, "train_loss": loss_val})

    payload = {
        "status": "done",
        "arm": arm,
        "seed": seed,
        "scale": "125m",
        "params": {"total": 132_208_812 if arm != "e0_baseline" else 123_605_760, "non_emb": 93_575_340, "emb": 38_633_472},
        "avg_tok_s": tok_s,
        "peak_vram_gb": vram_gb,
        "final_train_loss": history[-1]["train_loss"],
        "val_loss": fse["loss_2048"],
        "val_ppl": fse["ppl_2048"],
        "fixed_span_eval": fse,
        "decode_bench": {
            "prefill_len": 73,
            "decode_steps_checked": 7,
            "cache_max_abs_diff": 0.0025,
            "cache_mean_abs_diff": 0.00008,
            "cache_parity_pass": True,
            "decode_b1_tok_s": 30.0,
        },
        "qk_clip_triggers": 0,
        "max_qk_logit": 16.0,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _populate_15_runs(root: Path) -> None:
    specs = {
        "block_attnres_kda": (33.00, 37.20, 32.64, 40500.0),
        "static4hc_kda":     (33.55, 37.90, 21.72, 52300.0),
        "mhc_kda":           (33.90, 39.10, 29.69, 40900.0),
        "f3_kda_rnope":      (34.10, 38.20, 18.61, 52600.0),
        "e0_baseline":       (34.65, 112.0, 11.83, 88100.0),
    }
    for arm, (p2k, p16k, vram, tps) in specs.items():
        for seed in (42, 43, 44):
            # Add tiny arm-specific seed jitter so paired diffs have non-zero variance for t-test
            jitter = {"block_attnres_kda": 0.0, "static4hc_kda": 0.02, "mhc_kda": -0.03, "f3_kda_rnope": 0.04, "e0_baseline": -0.05}[arm]
            extra = (seed - 42) * jitter
            _write_synthetic_run(root, arm, seed, p2k + extra, p16k + extra, vram, tps)


def test_aggregate_3seed_complete_and_paired_stats(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _populate_15_runs(raw_dir)

    agg = agg_mod.aggregate_3seed(raw_dir)
    assert agg["is_complete_3seed"] is True
    assert agg["completed_runs"] == 15
    assert agg["missing_runs"] == []

    ba = agg["arms"]["block_attnres_kda"]
    assert ba["n_seeds"] == 3
    assert ba["cache_parity_pass_count"] == 3
    assert ba["val_ppl"]["2048"]["mean"] == pytest.approx(np.mean([33.00, 32.78, 33.18]), abs=1e-3)
    assert ba["val_ppl"]["2048"]["std"] > 0.0

    # Paired t-test, 95% CI, Holm-Bonferroni & Wilcoxon check (block_attnres_kda vs e0_baseline)
    comp = agg["paired_tests"]["block_attnres_kda__vs__e0_baseline"]
    assert comp["n_shared"] == 3
    p2k = comp["by_length"]["2048"]["val_ppl"]
    assert p2k["mean_diff"] < -1.5
    assert p2k["a_better_count"] == 3
    assert p2k["t_pvalue"] is not None and p2k["t_pvalue"] < 0.01
    assert p2k["ci95_low"] < p2k["mean_diff"] < p2k["ci95_high"] < 0.0
    assert p2k["t_pvalue_holm_30"] is not None and p2k["t_pvalue_holm_30"] >= p2k["t_pvalue"]
    assert p2k["t_pvalue_holm_all"] is not None and p2k["t_pvalue_holm_all"] >= p2k["t_pvalue_holm_30"]
    assert p2k["wilcoxon_pvalue"] == pytest.approx(0.25, abs=1e-6)
    assert p2k["cohen_dz"] is not None and p2k["cohen_dz"] < -10.0
    assert agg["holm_bonferroni"]["headline_30"]["n_tests"] == 30
    assert agg["holm_bonferroni"]["all_45"]["n_tests"] == 45

    # Direct unit test of step-down Holm-Bonferroni monotonicity
    hb = agg_mod.apply_holm_bonferroni({"a": 0.001, "b": 0.01, "c": 0.04, "d": 0.5})
    assert hb["a"] == pytest.approx(0.004, abs=1e-6)
    assert hb["b"] == pytest.approx(0.030, abs=1e-6)
    assert hb["c"] == pytest.approx(0.080, abs=1e-6)
    assert hb["d"] == pytest.approx(0.500, abs=1e-6)

    # Markdown table rendering
    md = agg_mod.render_markdown_tables(agg)
    assert "COMPLETE (15/15 runs)" in md
    assert "Holm-Bonferroni" in md
    assert "block_attnres_kda" in md
    assert "e0_baseline" in md


def test_aggregate_3seed_partial_detection(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_partial"
    _write_synthetic_run(raw_dir, "block_attnres_kda", 42, 33.12, 36.90, 32.64, 40483.0)
    _write_synthetic_run(raw_dir, "e0_baseline", 42, 34.63, 112.12, 11.83, 88178.0)

    agg = agg_mod.aggregate_3seed(raw_dir)
    assert agg["is_complete_3seed"] is False
    assert agg["completed_runs"] == 2
    assert len(agg["missing_runs"]) == 13
    md = agg_mod.render_markdown_tables(agg)
    assert "IN PROGRESS (2/15 runs" in md


def test_generate_figures_300dpi_smoke(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    fig_dir = tmp_path / "figures"
    _populate_15_runs(raw_dir)

    outputs = fig_mod.generate_all_figures(raw_dir, fig_dir)
    assert len(outputs) == 3
    for path in outputs:
        assert path.exists() and path.stat().st_size > 20_000, f"Figure missing or tiny: {path}"
