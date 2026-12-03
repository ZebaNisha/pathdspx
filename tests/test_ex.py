"""Unit tests for explainability helpers (TASK FINAL)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.ex_attribution import compute_shap_or_ig, permutation_importance


class _LinearZeroColModel(nn.Module):
    """Synthetic linear model where feature index 1 has strictly zero weight."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor([2.0, 0.0, -1.5], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.w).sum(dim=-1)


def test_permutation_zero_importance_feature() -> None:
    """Permuting a zero-importance feature must leave delta RMSE at exactly 0."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 3)).astype(np.float32)
    y = (2.0 * x[:, 0] - 1.5 * x[:, 2]).astype(np.float64)
    model = _LinearZeroColModel()
    model.eval()

    def _pred(arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(arr)).numpy().astype(np.float64)

    imp = permutation_importance(
        predict_fn=_pred,
        x_scaled=x,
        y_true=y,
        col_groups={"f0": [0], "f1_zero": [1], "f2": [2]},
        n_repeats=5,
        rng=np.random.default_rng(0),
    )
    assert imp["f1_zero"][0] == 0.0
    assert imp["f1_zero"][1] == 0.0
    assert imp["f0"][0] > 0.1
    assert imp["f2"][0] > 0.1


def test_shap_or_ig_wrapper_shape() -> None:
    """Attribution wrapper must return shape (n_eval, n_features)."""
    rng = np.random.default_rng(7)
    x_bg = rng.normal(size=(20, 3)).astype(np.float32)
    x_ev = rng.normal(size=(15, 3)).astype(np.float32)
    model = _LinearZeroColModel()
    attr, method = compute_shap_or_ig(model, x_bg, x_ev, ig_steps=10)
    assert attr.shape == (15, 3)
    assert np.all(np.isfinite(attr))
    assert isinstance(method, str) and len(method) > 0
