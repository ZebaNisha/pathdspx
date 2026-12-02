"""Diagnostic audits (D1-D4) for PathDSP-X."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from src.io_blocks import load_config, load_table
from src.metrics import rmse
from src.splits import make_val_split
from src.train import train_one

BLOCKS_ORDER = ("chem", "dg", "exp", "mut", "cnv")
DIAG_SEED = 11
DIAG_BATCH = 128
DIAG_LR = 0.001
DIAG_MAX_EPOCHS = 300
DIAG_PATIENCE = 20
DIAG_CLIP_Z = 10.0
DIAG_STD_EPS = 1e-8


def run_d1_scale_audit(
    df: pd.DataFrame,
    blocks: dict[str, Any],
    splits_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> str:
    """D1: Scale audit per block on all rows + fraction |z| > 10 on s1 fold 0 fit rows."""
    sub_s1 = splits_df[(splits_df["protocol"] == "s1") & (splits_df["seed"] == DIAG_SEED)]
    train_ids = np.sort(
        sub_s1.loc[sub_s1["fold"] != 0, "row_id"].to_numpy(dtype=np.int64)
    )
    fit_ids, _ = make_val_split(
        df,
        train_ids,
        protocol="s1",
        seed=DIAG_SEED,
        fold=0,
        val_fraction=float(cfg["val_fraction"]),
        val_seed_multiplier=int(cfg["val_seed_multiplier"]),
    )

    lines = ["=== D1: Scale Audit (ALL rows & s1 fold 0 FIT rows) ==="]
    lines.append(
        f"{'block':>6s} | {'cols':>4s} | {'std_min':>10s} | {'std_med':>10s} | "
        f"{'std_max':>10s} | {'n<1e-8':>6s} | {'mean|mu|':>9s} | {'mean_std':>9s} | {'frac|z|>10':>10s}"
    )

    total_gt10 = 0
    total_vals = 0
    for block in BLOCKS_ORDER:
        cols = list(blocks[block])
        arr_all = df[cols].to_numpy(dtype=np.float64)
        col_means = arr_all.mean(axis=0)
        col_stds = arr_all.std(axis=0, ddof=0)

        arr_fit = df.iloc[fit_ids][cols].to_numpy(dtype=np.float64)
        fit_mean = arr_fit.mean(axis=0)
        fit_std = arr_fit.std(axis=0, ddof=0)
        low_std = fit_std < DIAG_STD_EPS
        safe_std = np.where(low_std, 1.0, fit_std)
        z_fit = (arr_fit - fit_mean) / safe_std
        if np.any(low_std):
            z_fit[:, low_std] = 0.0

        n_gt10 = int(np.sum(np.abs(z_fit) > DIAG_CLIP_Z))
        n_vals = int(z_fit.size)
        total_gt10 += n_gt10
        total_vals += n_vals
        frac_gt10 = n_gt10 / n_vals if n_vals > 0 else 0.0

        lines.append(
            f"{block:>6s} | {len(cols):4d} | {col_stds.min():10.6f} | "
            f"{np.median(col_stds):10.6f} | {col_stds.max():10.6f} | "
            f"{int(np.sum(col_stds < DIAG_STD_EPS)):6d} | {np.mean(np.abs(col_means)):9.6f} | "
            f"{col_stds.mean():9.6f} | {frac_gt10:10.6f}"
        )

    overall_frac = total_gt10 / total_vals if total_vals > 0 else 0.0
    lines.append(f"Overall s1 fold 0 FIT rows |z| > 10 fraction: {overall_frac:.6f} ({total_gt10}/{total_vals})")
    return "\n".join(lines) + "\n"


def _matched_cfg(base_cfg: dict[str, Any], std_eps: float, clip_val: float | None) -> dict[str, Any]:
    """Return a deep-copied config with matched training settings and scaler options."""
    cfg = copy.deepcopy(base_cfg)
    cfg["scaler_std_eps"] = float(std_eps)
    cfg["scaler_clip"] = clip_val
    for section in ("baseline", "x_model"):
        cfg[section]["batch"] = DIAG_BATCH
        cfg[section]["lr"] = DIAG_LR
        cfg[section]["max_epochs"] = DIAG_MAX_EPOCHS
        cfg[section]["patience"] = DIAG_PATIENCE
    return cfg


def run_d2_sensitivity(
    tables: dict[str, Any],
    base_cfg: dict[str, Any],
) -> str:
    """D2: Scaler sensitivity (Run A eps=1e-8, clip=10 vs Run B eps=1e-12, clip=None)."""
    lines = ["=== D2: Scaler Sensitivity (C0, matched settings, seed=11, tag='diag') ==="]
    cases = [("s1", 0), ("s2", 1)]
    variants = [
        ("RunA_eps1e-8_clip10", 1e-8, 10.0),
        ("RunB_eps1e-12_noclip", 1e-12, None),
    ]
    for protocol, fold in cases:
        for label, eps, clip in variants:
            cfg = _matched_cfg(base_cfg, std_eps=eps, clip_val=clip)
            metrics, _ = train_one(
                config_name="C0",
                protocol=protocol,
                fold=fold,
                seed=DIAG_SEED,
                tables=tables,
                cfg=cfg,
                tag="diag",
            )
            lines.append(
                f"  {label:<22s} | {protocol} fold={fold} | rmse={metrics['rmse']:.6f} | "
                f"mae={metrics['mae']:.6f} | epochs={metrics['epochs']} | sec={metrics['seconds']:.2f}"
            )
    return "\n".join(lines) + "\n"


def run_d3_trivial_baselines(
    df: pd.DataFrame,
    splits_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> str:
    """D3: Trivial baselines fitted on training rows only across all folds of s1, s2, s3 (seed 11)."""
    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    y_col = str(df.columns[-1])

    drugs_all = df[drug_col].astype(str)
    cells_all = df[cell_col].astype(str)
    y_all = df[y_col].to_numpy(dtype=np.float64)

    lines = [f"=== D3: Trivial Baselines (seed={DIAG_SEED}, mean RMSE over folds) ==="]

    for protocol in ("s1", "s2", "s3"):
        n_folds = int(cfg["folds"][protocol])
        sub = splits_df[(splits_df["protocol"] == protocol) & (splits_df["seed"] == DIAG_SEED)]

        scores: dict[str, list[float]] = {"global_mean": []}
        if protocol in ("s1", "s3"):
            scores["drug_mean"] = []
        if protocol in ("s1", "s2"):
            scores["cell_mean"] = []
        if protocol == "s1":
            scores["ridge_drug_plus_cell"] = []

        for fold in range(n_folds):
            test_ids = sub.loc[sub["fold"] == fold, "row_id"].to_numpy(dtype=np.int64)
            train_ids = sub.loc[sub["fold"] != fold, "row_id"].to_numpy(dtype=np.int64)

            y_train = y_all[train_ids]
            y_test = y_all[test_ids]
            global_mean = float(np.mean(y_train))

            scores["global_mean"].append(rmse(y_test, np.full_like(y_test, global_mean)))

            train_df = pd.DataFrame(
                {
                    "drug": drugs_all.iloc[train_ids].to_numpy(),
                    "cell": cells_all.iloc[train_ids].to_numpy(),
                    "y": y_train,
                }
            )

            if "drug_mean" in scores:
                d_means = train_df.groupby("drug")["y"].mean().to_dict()
                pred_d = np.array(
                    [d_means.get(d, global_mean) for d in drugs_all.iloc[test_ids]],
                    dtype=np.float64,
                )
                scores["drug_mean"].append(rmse(y_test, pred_d))

            if "cell_mean" in scores:
                c_means = train_df.groupby("cell")["y"].mean().to_dict()
                pred_c = np.array(
                    [c_means.get(c, global_mean) for c in cells_all.iloc[test_ids]],
                    dtype=np.float64,
                )
                scores["cell_mean"].append(rmse(y_test, pred_c))

            if "ridge_drug_plus_cell" in scores:
                enc = OneHotEncoder(handle_unknown="ignore")
                x_tr = enc.fit_transform(train_df[["drug", "cell"]])
                x_te = enc.transform(
                    pd.DataFrame(
                        {
                            "drug": drugs_all.iloc[test_ids].to_numpy(),
                            "cell": cells_all.iloc[test_ids].to_numpy(),
                        }
                    )
                )
                reg = Ridge(alpha=1.0)
                reg.fit(x_tr, y_train)
                pred_r = reg.predict(x_te)
                scores["ridge_drug_plus_cell"].append(rmse(y_test, pred_r))

        summary = " | ".join(
            f"{name}={float(np.mean(vals)):.4f} (std={float(np.std(vals)):.4f})"
            for name, vals in scores.items()
        )
        lines.append(f"  {protocol} ({n_folds} folds): {summary}")

    return "\n".join(lines) + "\n"


def run_d4_smoke_all_configs(
    tables: dict[str, Any],
    base_cfg: dict[str, Any],
) -> str:
    """D4: Smoke test C0..C3 on s2 fold 0 seed 11 with matched settings and tag='smoke'."""
    cfg = _matched_cfg(
        base_cfg,
        std_eps=float(base_cfg["scaler_std_eps"]),
        clip_val=None if base_cfg["scaler_clip"] is None else float(base_cfg["scaler_clip"]),
    )
    lines = ["=== D4: Smoke Test C0-C3 (s2 fold=0 seed=11, matched, tag='smoke') ==="]
    for config_name in ("C0", "C1", "C2", "C3"):
        metrics, _ = train_one(
            config_name=config_name,
            protocol="s2",
            fold=0,
            seed=DIAG_SEED,
            tables=tables,
            cfg=cfg,
            tag="smoke",
        )
        assert np.isfinite(metrics["rmse"]), f"{config_name} produced non-finite RMSE!"
        assert np.isfinite(metrics["mae"]), f"{config_name} produced non-finite MAE!"
        lines.append(
            f"  {config_name}: rmse={metrics['rmse']:.6f} | epochs={metrics['epochs']} | "
            f"sec_per_epoch={metrics['sec_per_epoch']:.4f} | sec={metrics['seconds']:.2f}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run selected diagnostic checks and write results/tables/diagnostics.txt."""
    parser = argparse.ArgumentParser(description="Run PathDSP-X diagnostics (D1-D4).")
    parser.add_argument(
        "--sections",
        nargs="+",
        default=["D1", "D2", "D3", "D4"],
        choices=["D1", "D2", "D3", "D4"],
        help="Diagnostic sections to run.",
    )
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(cfg["paths"]["data_raw"])
    proc_dir = Path(cfg["paths"]["processed"])
    results_dir = Path(cfg["paths"]["results"])

    df = load_table(raw_dir / "input.txt")
    blocks = json.loads((proc_dir / "blocks.json").read_text(encoding="utf-8"))
    splits_df = pd.read_parquet(proc_dir / "splits.parquet")
    tables: dict[str, Any] = {"df": df, "blocks": blocks, "splits": splits_df}
    if "D4" in args.sections:
        tables["drug_features"] = pd.read_parquet(proc_dir / "drug_features.parquet")

    outputs: list[str] = []
    if "D1" in args.sections:
        sec = run_d1_scale_audit(df, blocks, splits_df, cfg)
        print(sec, flush=True)
        outputs.append(sec)
    if "D2" in args.sections:
        sec = run_d2_sensitivity(tables, cfg)
        print(sec, flush=True)
        outputs.append(sec)
    if "D3" in args.sections:
        sec = run_d3_trivial_baselines(df, splits_df, cfg)
        print(sec, flush=True)
        outputs.append(sec)
    if "D4" in args.sections:
        sec = run_d4_smoke_all_configs(tables, cfg)
        print(sec, flush=True)
        outputs.append(sec)

    out_path = results_dir / "tables" / "diagnostics.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(outputs), encoding="utf-8")
    print(f"Saved diagnostics to {out_path}")


if __name__ == "__main__":
    main()

