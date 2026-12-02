"""Leakage-free split generator for PathDSP-X (S1 random, S2 drug-blind, S3 cell-blind)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.io_blocks import load_config, load_table


def _load_drugs_ok(status_path: str | Path) -> set[str]:
    """Read drugs with status == 'ok' from drug_status.csv."""
    path = Path(status_path)
    if not path.is_file():
        raise FileNotFoundError(f"drug_status.csv not found: {path}")
    status_df = pd.read_csv(path, dtype=str)
    if not {"drug", "status"}.issubset(status_df.columns):
        raise ValueError(f"{path} must contain 'drug' and 'status' columns.")
    ok = status_df.loc[status_df["status"] == "ok", "drug"].astype(str)
    return set(ok.tolist())


def _assign_group_folds(
    groups: pd.Series,
    n_folds: int,
    seed: int,
) -> np.ndarray:
    """Assign each row a test fold by shuffling sorted distinct groups."""
    distinct = np.array(sorted(groups.astype(str).unique()))
    if len(distinct) < n_folds:
        raise ValueError(
            f"Cannot create {n_folds} folds from only {len(distinct)} distinct groups."
        )
    rng = np.random.default_rng(seed)
    permuted = rng.permutation(distinct)
    group_to_fold = {grp: int(idx % n_folds) for idx, grp in enumerate(permuted)}
    return groups.astype(str).map(group_to_fold).to_numpy(dtype=np.int64)


def make_splits(
    df: pd.DataFrame,
    drugs_ok: Iterable[str],
    seed: int,
    folds_cfg: dict[str, int] | None = None,
    config_path: str | Path = "configs/config.yaml",
) -> pd.DataFrame:
    """Generate test fold assignments for protocols s1, s2, and s3.

    Args:
        df: Input PathDSP DataFrame (positional index ``0..N-1``).
        drugs_ok: Collection of drug names with valid SMILES/features.
        seed: Random seed controlling fold shuffling.
        folds_cfg: Optional mapping ``{'s1': int, 's2': int, 's3': int}``.
        config_path: Path to YAML config used when ``folds_cfg`` is omitted.

    Returns:
        DataFrame with columns ``[row_id, protocol, fold, seed]``.
    """
    if folds_cfg is None:
        cfg = load_config(config_path)
        folds_cfg = {k: int(v) for k, v in cfg["folds"].items()}

    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])

    ok_set = set(str(d) for d in drugs_ok)
    all_row_ids = np.arange(len(df), dtype=np.int64)
    mask = df[drug_col].astype(str).isin(ok_set).to_numpy()
    kept_row_ids = all_row_ids[mask]
    kept_df = df.iloc[kept_row_ids]

    if kept_df.empty:
        raise ValueError("No rows remain after filtering to drugs_ok.")

    records: list[pd.DataFrame] = []

    # s1: random KFold over rows
    n_s1 = int(folds_cfg["s1"])
    kf = KFold(n_splits=n_s1, shuffle=True, random_state=int(seed))
    s1_folds = np.empty(len(kept_row_ids), dtype=np.int64)
    for fold_idx, (_, test_pos) in enumerate(kf.split(kept_row_ids)):
        s1_folds[test_pos] = fold_idx
    records.append(
        pd.DataFrame(
            {
                "row_id": kept_row_ids,
                "protocol": "s1",
                "fold": s1_folds,
                "seed": int(seed),
            }
        )
    )

    # s2: drug-blind grouped folds
    n_s2 = int(folds_cfg["s2"])
    s2_folds = _assign_group_folds(kept_df[drug_col], n_folds=n_s2, seed=int(seed))
    records.append(
        pd.DataFrame(
            {
                "row_id": kept_row_ids,
                "protocol": "s2",
                "fold": s2_folds,
                "seed": int(seed),
            }
        )
    )

    # s3: cell-blind grouped folds
    n_s3 = int(folds_cfg["s3"])
    s3_folds = _assign_group_folds(kept_df[cell_col], n_folds=n_s3, seed=int(seed))
    records.append(
        pd.DataFrame(
            {
                "row_id": kept_row_ids,
                "protocol": "s3",
                "fold": s3_folds,
                "seed": int(seed),
            }
        )
    )

    return pd.concat(records, ignore_index=True)


def make_val_split(
    df: pd.DataFrame,
    train_row_ids: np.ndarray | list[int],
    protocol: str,
    seed: int,
    fold: int,
    val_fraction: float | None = None,
    val_seed_multiplier: int | None = None,
    config_path: str | Path = "configs/config.yaml",
) -> tuple[np.ndarray, np.ndarray]:
    """Split training row IDs into (fit_row_ids, val_row_ids) without leakage.

    Args:
        df: Full input DataFrame (indexed positionally by ``row_id``).
        train_row_ids: Training row indices for the current fold.
        protocol: One of ``'s1'``, ``'s2'``, or ``'s3'``.
        seed: Experiment seed.
        fold: Current test fold index.
        val_fraction: Fraction of training rows/groups held out for validation.
        val_seed_multiplier: Multiplier for deterministic validation RNG seed.
        config_path: Config YAML path used when optional args are omitted.

    Returns:
        Tuple ``(fit_row_ids, val_row_ids)`` of sorted ``np.int64`` arrays.
    """
    if val_fraction is None or val_seed_multiplier is None:
        cfg = load_config(config_path)
        if val_fraction is None:
            val_fraction = float(cfg["val_fraction"])
        if val_seed_multiplier is None:
            val_seed_multiplier = int(cfg["val_seed_multiplier"])

    train_ids = np.asarray(train_row_ids, dtype=np.int64)
    if train_ids.size < 2:
        raise ValueError(f"Need at least 2 training rows to form val split, got {train_ids.size}.")

    rng = np.random.default_rng(int(seed) * int(val_seed_multiplier) + int(fold))
    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])

    if protocol == "s1":
        n_val = max(1, int(round(len(train_ids) * float(val_fraction))))
        n_val = min(n_val, len(train_ids) - 1)
        val_pos = rng.choice(len(train_ids), size=n_val, replace=False)
        val_mask = np.zeros(len(train_ids), dtype=bool)
        val_mask[val_pos] = True
        return np.sort(train_ids[~val_mask]), np.sort(train_ids[val_mask])

    if protocol == "s2":
        group_series = df.iloc[train_ids][drug_col].astype(str).to_numpy()
    elif protocol == "s3":
        group_series = df.iloc[train_ids][cell_col].astype(str).to_numpy()
    else:
        raise ValueError(f"Unknown protocol: {protocol!r}. Expected 's1', 's2', or 's3'.")

    distinct_groups = np.array(sorted(set(group_series.tolist())))
    if len(distinct_groups) < 2:
        raise ValueError(
            f"Need at least 2 distinct training groups for {protocol} val split."
        )
    n_val_groups = max(1, int(round(len(distinct_groups) * float(val_fraction))))
    n_val_groups = min(n_val_groups, len(distinct_groups) - 1)
    val_groups = set(rng.choice(distinct_groups, size=n_val_groups, replace=False).tolist())
    val_mask = np.isin(group_series, list(val_groups))
    return np.sort(train_ids[~val_mask]), np.sort(train_ids[val_mask])


def build_split_summary(df: pd.DataFrame, splits_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(protocol, seed, fold) test row, drug, and cell counts."""
    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])

    meta = pd.DataFrame(
        {
            "row_id": np.arange(len(df), dtype=np.int64),
            "drug": df[drug_col].astype(str).to_numpy(),
            "cell": df[cell_col].astype(str).to_numpy(),
        }
    )
    merged = splits_df.merge(meta, on="row_id", how="left")
    summary = (
        merged.groupby(["protocol", "seed", "fold"], sort=True)
        .agg(
            n_test_rows=("row_id", "count"),
            n_test_drugs=("drug", "nunique"),
            n_test_cells=("cell", "nunique"),
        )
        .reset_index()
    )
    return summary


def generate_and_save_splits(
    table_path: str | Path | None = None,
    status_path: str | Path | None = None,
    config_path: str | Path = "configs/config.yaml",
) -> tuple[Path, Path]:
    """Generate splits for all configured seeds and write splits.parquet + split_summary.csv."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["data_raw"])
    processed_dir = Path(cfg["paths"]["processed"])
    results_dir = Path(cfg["paths"]["results"])

    resolved_table = Path(table_path) if table_path is not None else raw_dir / "input.txt"
    resolved_status = (
        Path(status_path) if status_path is not None else processed_dir / "drug_status.csv"
    )

    df = load_table(resolved_table)
    drugs_ok = _load_drugs_ok(resolved_status)
    folds_cfg = {k: int(v) for k, v in cfg["folds"].items()}
    seeds = [int(s) for s in cfg["seeds"]]

    split_parts = [
        make_splits(df, drugs_ok=drugs_ok, seed=seed, folds_cfg=folds_cfg)
        for seed in seeds
    ]
    splits_df = pd.concat(split_parts, ignore_index=True)

    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_out = processed_dir / "splits.parquet"
    splits_df.to_parquet(splits_out, index=False)

    summary_df = build_split_summary(df, splits_df)
    summary_out = results_dir / "tables" / "split_summary.csv"
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_out, index=False)

    print(f"Saved splits to {splits_out} (rows={len(splits_df)}, seeds={seeds})")
    print(f"Saved split summary to {summary_out} (rows={len(summary_df)})")
    return splits_out, summary_out


def main() -> None:
    """CLI entry point for generating leakage-free CV splits."""
    parser = argparse.ArgumentParser(description="Generate PathDSP-X CV splits (S4).")
    parser.add_argument("--path", default=None, help="Path to raw input table.")
    parser.add_argument("--status", default=None, help="Path to drug_status.csv.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()
    generate_and_save_splits(
        table_path=args.path,
        status_path=args.status,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
