"""Tests for evaluation metrics and per-group metrics (S5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import mae, pearson, per_group_metrics, r2, rmse, spearman


def test_scalar_metrics_known_arrays() -> None:
    """Verify mae, rmse, r2, pearson, and spearman on known small arrays."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 3.0, 3.0, 5.0])

    assert mae(y_true, y_pred) == pytest.approx(0.5)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(0.5))
    # SS_res = 2, SS_tot = sum(([-1.5,-0.5,0.5,1.5])^2) = 5 -> R2 = 1 - 2/5 = 0.6
    assert r2(y_true, y_pred) == pytest.approx(0.6)
    assert pearson(y_true, y_pred) == pytest.approx(np.corrcoef(y_true, y_pred)[0, 1])
    # Ranks of [1, 3, 3, 5] are [1, 2.5, 2.5, 4]
    assert spearman(y_true, y_pred) == pytest.approx(
        np.corrcoef([1.0, 2.0, 3.0, 4.0], [1.0, 2.5, 2.5, 4.0])[0, 1]
    )


def test_per_group_metrics_min_rows_filter() -> None:
    """Verify per_group_metrics filters groups below min_rows and returns expected columns."""
    rows = []
    # Group A: 12 rows, exact predictions
    for i in range(12):
        rows.append({"drug": "DrugA", "y_true": float(i), "y_pred": float(i)})
    # Group B: 9 rows (below min_rows=10 -> must be excluded)
    for i in range(9):
        rows.append({"drug": "DrugB", "y_true": float(i), "y_pred": float(i) + 1.0})

    df = pd.DataFrame(rows)
    out = per_group_metrics(df, group_col="drug", min_rows=10)

    assert list(out.columns) == ["group", "n", "rmse", "spearman"]
    assert len(out) == 1
    assert out.iloc[0]["group"] == "DrugA"
    assert int(out.iloc[0]["n"]) == 12
    assert out.iloc[0]["rmse"] == pytest.approx(0.0)
    assert out.iloc[0]["spearman"] == pytest.approx(1.0)

