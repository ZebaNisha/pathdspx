"""Tests for statistical comparisons, Holm correction, and bootstrap CIs (S8)."""

from __future__ import annotations

import numpy as np
import pytest

from src.stats import holm_bonferroni, paired_comparison


def test_paired_comparison_identical_predictions() -> None:
    """Identical arrays must yield mean difference 0.0, CI [0, 0], and p = 1.0."""
    vals = np.array([0.85, 0.92, 1.05, 0.78, 1.12, 0.95, 1.01, 0.88])
    res = paired_comparison(vals, vals.copy(), n_boot=2000, boot_seed=0)

    assert res["mean_diff"] == 0.0
    assert res["rel_diff_pct"] == 0.0
    assert res["wilcoxon_p"] == 1.0
    assert res["ci_low"] == 0.0
    assert res["ci_high"] == 0.0


def test_paired_comparison_constant_shift() -> None:
    """A constant 0.1 shift must produce mean_diff == 0.1 and bootstrap CI excluding 0."""
    ref = np.linspace(0.5, 1.5, 25)
    shifted = ref + 0.1
    res = paired_comparison(ref, shifted, n_boot=2000, boot_seed=0)

    assert res["mean_diff"] == pytest.approx(0.1)
    assert res["ci_low"] == pytest.approx(0.1)
    assert res["ci_high"] == pytest.approx(0.1)
    assert res["ci_low"] > 0.0
    assert res["wilcoxon_p"] < 1e-4


def test_holm_bonferroni_adjustment() -> None:
    """Verify exact step-down Holm-Bonferroni corrected p-values."""
    raw = [0.001, 0.04, 0.03, 0.20]
    adj = holm_bonferroni(raw)
    # Sorted: 0.001 (*4=0.004), 0.03 (*3=0.09), 0.04 (*2=0.08 -> monotone 0.09), 0.20 (*1=0.20)
    assert adj == pytest.approx([0.004, 0.09, 0.09, 0.20])

