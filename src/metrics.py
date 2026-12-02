"""Evaluation metrics and per-group summaries for PathDSP-X."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats
from sklearn.metrics import r2_score


def _to_1d_float(arr: ArrayLike) -> np.ndarray:
    """Convert array-like input to a 1D float64 NumPy array."""
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if out.size == 0:
        raise ValueError("Metric input array must be non-empty.")
    return out


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Absolute Error."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Root Mean Squared Error."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute coefficient of determination R^2."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    return float(r2_score(yt, yp))


def pearson(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Pearson correlation coefficient using scipy.stats."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    if np.std(yt) == 0.0 or np.std(yp) == 0.0:
        return 0.0
    res = stats.pearsonr(yt, yp)
    return float(res.statistic)


def spearman(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Spearman rank correlation coefficient using scipy.stats."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    if np.std(yt) == 0.0 or np.std(yp) == 0.0:
        return 0.0
    res = stats.spearmanr(yt, yp)
    val = float(res.statistic)
    return 0.0 if np.isnan(val) else val


def per_group_metrics(
    df_with_ytrue_ypred: pd.DataFrame,
    group_col: str,
    min_rows: int = 10,
) -> pd.DataFrame:
    """Compute per-group RMSE and Spearman correlation for groups with >= min_rows rows.

    Args:
        df_with_ytrue_ypred: DataFrame containing ``group_col``, ``y_true``, and ``y_pred``.
        group_col: Column name to group by (e.g. ``'drug'`` or ``'cell'``).
        min_rows: Minimum number of rows required for a group to be included.

    Returns:
        DataFrame with columns ``[group, n, rmse, spearman]``.
    """
    required = {group_col, "y_true", "y_pred"}
    missing = required - set(df_with_ytrue_ypred.columns)
    if missing:
        raise ValueError(f"Missing required columns for per_group_metrics: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for group_val, sub in df_with_ytrue_ypred.groupby(group_col, sort=True):
        n_rows = int(len(sub))
        if n_rows < min_rows:
            continue
        yt = sub["y_true"].to_numpy(dtype=np.float64)
        yp = sub["y_pred"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "group": group_val,
                "n": n_rows,
                "rmse": rmse(yt, yp),
                "spearman": spearman(yt, yp),
            }
        )
    return pd.DataFrame(rows, columns=["group", "n", "rmse", "spearman"])
