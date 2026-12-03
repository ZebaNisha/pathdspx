"""Tests for BaselineFNN and PathDSPX training, scaling, and split isolation (S5/S6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.io_blocks import load_config
from src.splits import make_splits, make_val_split
from src.train import fit_and_apply_scaler, train_one


def _make_synthetic_dataset(
    seed: int = 11,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Create a 400-row synthetic table (20 drugs x 20 cells) with drug_features."""
    rng = np.random.default_rng(seed)
    drugs = [f"Drug_{i:02d}" for i in range(20)]
    cells = [f"Cell_{j:02d}" for j in range(20)]

    d_f1 = {d: float(rng.normal()) for d in drugs}
    d_f2 = {d: float(rng.normal()) for d in drugs}
    c_f3 = {c: float(rng.normal()) for c in cells}

    rows = []
    for d in drugs:
        for c in cells:
            f1 = d_f1[d]
            f2 = d_f2[d]
            f3 = c_f3[c]
            y = 2.0 * f1 - 1.5 * f2 + 3.0 * f3
            rows.append(
                {
                    "drug": d,
                    "cell": c,
                    "CHEM_0": int(f1 > 0),
                    "TARGETnNEIGHBOR_1": f1,
                    "TARGETnNEIGHBOR_2": f2,
                    "EXP_1": f3,
                    "MUT_1": float(rng.normal() * 0.01),
                    "CNV_1": float(rng.normal() * 0.01),
                    "resp": y,
                }
            )
    df = pd.DataFrame(rows)
    blocks = {
        "chem": ["CHEM_0"],
        "dg": ["TARGETnNEIGHBOR_1", "TARGETnNEIGHBOR_2"],
        "exp": ["EXP_1"],
        "mut": ["MUT_1"],
        "cnv": ["CNV_1"],
    }
    drug_features = pd.DataFrame(
        {
            "maccs_1": [int(d_f1[d] > 0) for d in drugs],
            "desc_0": [d_f2[d] for d in drugs],
        },
        index=pd.Index(drugs, name="drug"),
    )
    splits_df = make_splits(
        df,
        drugs_ok=drugs,
        seed=seed,
        folds_cfg={"s1": 10, "s2": 5, "s3": 5},
    )
    return df, blocks, splits_df, drug_features


def test_scaler_fitted_on_fit_rows_only() -> None:
    """Changing test features to extreme values must not alter fit/val scaling."""
    rng = np.random.default_rng(7)
    x_fit = rng.normal(size=(50, 4))
    x_val = rng.normal(size=(10, 4))
    x_test_normal = rng.normal(size=(15, 4))
    x_test_huge = x_test_normal * 1e6 + 1e9

    fit_a, val_a, _ = fit_and_apply_scaler(x_fit, x_val, x_test_normal, std_eps=1e-8, clip_val=10.0)
    fit_b, val_b, _ = fit_and_apply_scaler(x_fit, x_val, x_test_huge, std_eps=1e-8, clip_val=10.0)

    np.testing.assert_allclose(fit_a, fit_b)
    np.testing.assert_allclose(val_a, val_b)

    # scaler_clip=None preserves extreme values without clipping
    x_extreme = np.array([[0.0], [1.0], [100.0]])
    scaled_noclip, _, _ = fit_and_apply_scaler(x_extreme, x_extreme, x_extreme, std_eps=1e-8, clip_val=None)
    assert float(np.max(np.abs(scaled_noclip))) > 1.0
    # Wait: for 3 points [0, 1, 100], z-score of 100 is sqrt(2) ~ 1.414; test > 10 with 200 rows:
    x_many = np.vstack([np.zeros((200, 1)), np.array([[100.0]])])
    scaled_many, _, _ = fit_and_apply_scaler(x_many, x_many, x_many, std_eps=1e-8, clip_val=None)
    assert float(np.max(scaled_many)) > 10.0


def test_train_one_linear_synthetic_and_s2_isolation(tmp_path: Path) -> None:
    """BaselineFNN reaches R2 > 0.9 within 30 epochs and preserves s2 drug isolation."""
    cfg = load_config("configs/config.yaml")
    cfg = {**cfg}
    cfg["paths"] = {
        "data_raw": str(tmp_path),
        "processed": str(tmp_path),
        "results": str(tmp_path / "results"),
    }
    cfg["baseline"] = {
        **cfg["baseline"],
        "hidden": [64, 32],
        "dropout": 0.0,
        "lr": 0.01,
        "batch": 32,
        "max_epochs": 30,
        "patience": 30,
    }

    df, blocks, splits_df, _ = _make_synthetic_dataset(seed=11)
    tables = {"df": df, "blocks": blocks, "splits": splits_df}

    sub = splits_df[(splits_df["protocol"] == "s2") & (splits_df["seed"] == 11)]
    test_ids = sub.loc[sub["fold"] == 0, "row_id"].to_numpy()
    train_ids = sub.loc[sub["fold"] != 0, "row_id"].to_numpy()
    fit_ids, val_ids = make_val_split(df, train_ids, protocol="s2", seed=11, fold=0)

    test_drugs = set(df.iloc[test_ids]["drug"])
    fit_drugs = set(df.iloc[fit_ids]["drug"])
    val_drugs = set(df.iloc[val_ids]["drug"])
    assert test_drugs.isdisjoint(fit_drugs)
    assert test_drugs.isdisjoint(val_drugs)

    metrics, pred_df = train_one(
        config_name="C0",
        protocol="s1",
        fold=0,
        seed=11,
        tables=tables,
        cfg=cfg,
    )
    assert metrics["r2"] > 0.9
    assert metrics["epochs"] <= 30
    assert "sec_per_epoch" in metrics
    assert (tmp_path / "results" / "runs.csv").is_file()
    assert (tmp_path / "results" / "preds" / "C0_s1_11.parquet").is_file()
    assert list(pred_df.columns) == ["drug", "cell", "fold", "y_true", "y_pred"]


def test_train_one_configs_c1_c2_c3_and_tag(tmp_path: Path) -> None:
    """Verify C1, C2, and C3 train cleanly on synthetic data with --tag support."""
    cfg = load_config("configs/config.yaml")
    cfg = {**cfg}
    cfg["paths"] = {
        "data_raw": str(tmp_path),
        "processed": str(tmp_path),
        "results": str(tmp_path / "results"),
    }
    cfg["baseline"] = {**cfg["baseline"], "hidden": [32, 16], "batch": 32, "max_epochs": 2, "patience": 2}
    cfg["x_model"] = {**cfg["x_model"], "enc_dim": 16, "head_hidden": [32, 16], "batch": 32, "max_epochs": 2, "patience": 2}

    df, blocks, splits_df, drug_features = _make_synthetic_dataset(seed=11)
    tables = {"df": df, "blocks": blocks, "splits": splits_df, "drug_features": drug_features}

    for config_name in ("C1", "C1a", "C1b", "C2", "C3"):
        metrics, pred_df = train_one(
            config_name=config_name,
            protocol="s2",
            fold=0,
            seed=11,
            tables=tables,
            cfg=cfg,
            tag="smoke",
        )
        assert np.isfinite(metrics["rmse"])
        assert metrics["sec_per_epoch"] >= 0.0
        assert (tmp_path / "results" / "preds" / f"{config_name}_s2_11_smoke.parquet").is_file()
        assert not pred_df.empty
    assert (tmp_path / "results" / "runs_smoke.csv").is_file()


def test_c1a_and_c1b_feature_assembly_dims() -> None:
    """Verify C1a uses chem+maccs_ only and C1b uses chem+desc_ only."""
    from src.train import _assemble_features

    df, blocks, _, drug_features = _make_synthetic_dataset(seed=11)
    # Add extra maccs_ and desc_ columns so C1a != C1b
    drug_features["maccs_2"] = 1.0
    drug_features["desc_1"] = -0.5
    drug_features["desc_2"] = 0.25

    row_ids = np.arange(10, dtype=np.int64)
    x0, d0 = _assemble_features(df, row_ids, blocks, "drug", "cell", "resp", "C0", drug_features)
    xa, da = _assemble_features(df, row_ids, blocks, "drug", "cell", "resp", "C1a", drug_features)
    xb, db = _assemble_features(df, row_ids, blocks, "drug", "cell", "resp", "C1b", drug_features)
    x1, d1 = _assemble_features(df, row_ids, blocks, "drug", "cell", "resp", "C1", drug_features)

    # C0 has 1 chem; maccs has 2 cols; desc has 3 cols; other blocks have 5 cols
    assert d0["drug"] == 1 and x0.shape[1] == 6
    assert da["drug"] == 1 + 2 and xa.shape[1] == 8
    assert db["drug"] == 1 + 3 and xb.shape[1] == 9
    assert d1["drug"] == 1 + 2 + 3 and x1.shape[1] == 11
