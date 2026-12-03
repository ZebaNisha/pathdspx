"""Leakage-free split verification tests on real splits.parquet and synthetic scaffolds (S4 / SC)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.io_blocks import load_config, load_table
from src.splits import _load_drugs_ok, compute_drug_scaffolds, make_splits, make_val_split


@pytest.fixture(scope="module")
def split_context() -> dict[str, object]:
    """Load real input metadata, drugs_ok, scaffolds, and splits.parquet once."""
    cfg = load_config("configs/config.yaml")
    raw_dir = Path(cfg["paths"]["data_raw"])
    proc_dir = Path(cfg["paths"]["processed"])

    df = load_table(raw_dir / "input.txt")
    drugs_ok = _load_drugs_ok(proc_dir / "drug_status.csv")
    splits_df = pd.read_parquet(proc_dir / "splits.parquet")
    scaf_path = proc_dir / "drug_scaffolds.json"
    drug_scaffolds = json.loads(scaf_path.read_text(encoding="utf-8"))

    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    kept_mask = df[drug_col].astype(str).isin(drugs_ok).to_numpy()
    kept_rows = set(np.flatnonzero(kept_mask).tolist())

    return {
        "cfg": cfg,
        "df": df[[drug_col, cell_col]].copy(),
        "drugs_ok": drugs_ok,
        "drug_scaffolds": drug_scaffolds,
        "splits_df": splits_df,
        "kept_rows": kept_rows,
        "drug_arr": df[drug_col].astype(str).to_numpy(),
        "cell_arr": df[cell_col].astype(str).to_numpy(),
    }


def test_splits_no_leakage_and_completeness(split_context: dict[str, object]) -> None:
    """Verify criteria 1-5 across every protocol (s1-s4), fold, and seed in splits.parquet."""
    cfg = split_context["cfg"]
    df: pd.DataFrame = split_context["df"]  # type: ignore[assignment]
    splits_df: pd.DataFrame = split_context["splits_df"]  # type: ignore[assignment]
    drug_scaffolds: dict[str, str] = split_context["drug_scaffolds"]  # type: ignore[assignment]
    kept_rows: set[int] = split_context["kept_rows"]  # type: ignore[assignment]
    drug_arr: np.ndarray = split_context["drug_arr"]  # type: ignore[assignment]
    cell_arr: np.ndarray = split_context["cell_arr"]  # type: ignore[assignment]

    folds_cfg = {k: int(v) for k, v in cfg["folds"].items()}
    seeds = [int(s) for s in cfg["seeds"]]
    val_fraction = float(cfg["val_fraction"])
    val_mult = int(cfg["val_seed_multiplier"])

    for seed in seeds:
        for protocol, n_folds in folds_cfg.items():
            sub = splits_df[(splits_df["seed"] == seed) & (splits_df["protocol"] == protocol)]

            # Every row appears in exactly one test fold per (protocol, seed)
            assert len(sub) == len(kept_rows)
            row_ids = sub["row_id"].to_numpy(dtype=np.int64)
            assert len(set(row_ids.tolist())) == len(kept_rows)
            assert set(row_ids.tolist()) == kept_rows

            fold_arr = sub["fold"].to_numpy(dtype=np.int64)
            assert set(np.unique(fold_arr).tolist()) == set(range(n_folds))

            group_counts_per_fold: list[int] = []

            for fold in range(n_folds):
                test_ids = row_ids[fold_arr == fold]
                train_ids = row_ids[fold_arr != fold]
                test_set = set(test_ids.tolist())
                train_set = set(train_ids.tolist())

                # Train and test disjoint, union == all rows
                assert len(test_set) > 0
                assert test_set.isdisjoint(train_set)
                assert (test_set | train_set) == kept_rows

                # Group disjointness
                if protocol == "s2":
                    train_drugs = set(drug_arr[train_ids].tolist())
                    test_drugs = set(drug_arr[test_ids].tolist())
                    assert train_drugs.isdisjoint(test_drugs)
                    group_counts_per_fold.append(len(test_drugs))
                elif protocol == "s3":
                    train_cells = set(cell_arr[train_ids].tolist())
                    test_cells = set(cell_arr[test_ids].tolist())
                    assert train_cells.isdisjoint(test_cells)
                    group_counts_per_fold.append(len(test_cells))
                elif protocol == "s4":
                    train_scafs = {drug_scaffolds[d] for d in drug_arr[train_ids]}
                    test_scafs = {drug_scaffolds[d] for d in drug_arr[test_ids]}
                    assert train_scafs.isdisjoint(test_scafs)
                    train_drugs = set(drug_arr[train_ids].tolist())
                    test_drugs = set(drug_arr[test_ids].tolist())
                    assert train_drugs.isdisjoint(test_drugs)

                # Val/fit disjointness, union == train, val non-empty, group disjoint
                fit_ids, val_ids = make_val_split(
                    df,
                    train_ids,
                    protocol=protocol,
                    seed=seed,
                    fold=fold,
                    val_fraction=val_fraction,
                    val_seed_multiplier=val_mult,
                    drug_scaffolds=drug_scaffolds,
                )
                fit_set = set(fit_ids.tolist())
                val_set = set(val_ids.tolist())
                assert len(val_set) > 0
                assert fit_set.isdisjoint(val_set)
                assert (fit_set | val_set) == train_set

                if protocol == "s2":
                    fit_drugs = set(drug_arr[fit_ids].tolist())
                    val_drugs = set(drug_arr[val_ids].tolist())
                    assert fit_drugs.isdisjoint(val_drugs)
                elif protocol == "s3":
                    fit_cells = set(cell_arr[fit_ids].tolist())
                    val_cells = set(cell_arr[val_ids].tolist())
                    assert fit_cells.isdisjoint(val_cells)
                elif protocol == "s4":
                    fit_scafs = {drug_scaffolds[d] for d in drug_arr[fit_ids]}
                    val_scafs = {drug_scaffolds[d] for d in drug_arr[val_ids]}
                    assert fit_scafs.isdisjoint(val_scafs)

            # Group count balance for s2/s3
            if protocol in ("s2", "s3"):
                assert max(group_counts_per_fold) - min(group_counts_per_fold) <= 1


def test_splits_determinism_and_seed_sensitivity(split_context: dict[str, object]) -> None:
    """Same seed -> identical output; different seeds -> different assignments."""
    cfg = split_context["cfg"]
    df: pd.DataFrame = split_context["df"]  # type: ignore[assignment]
    drugs_ok: set[str] = split_context["drugs_ok"]  # type: ignore[assignment]
    drug_scaffolds: dict[str, str] = split_context["drug_scaffolds"]  # type: ignore[assignment]
    folds_cfg = {k: int(v) for k, v in cfg["folds"].items()}
    s1, s2 = int(cfg["seeds"][0]), int(cfg["seeds"][1])

    a1 = make_splits(df, drugs_ok=drugs_ok, seed=s1, folds_cfg=folds_cfg, drug_scaffolds=drug_scaffolds)
    a2 = make_splits(df, drugs_ok=drugs_ok, seed=s1, folds_cfg=folds_cfg, drug_scaffolds=drug_scaffolds)
    b1 = make_splits(df, drugs_ok=drugs_ok, seed=s2, folds_cfg=folds_cfg, drug_scaffolds=drug_scaffolds)

    pd.testing.assert_frame_equal(a1, a2)
    for protocol in folds_cfg:
        f_a = a1.loc[a1["protocol"] == protocol, "fold"].to_numpy()
        f_b = b1.loc[b1["protocol"] == protocol, "fold"].to_numpy()
        assert not np.array_equal(f_a, f_b)


def test_empty_scaffold_molecules_get_own_groups() -> None:
    """Two molecules with empty Murcko scaffolds (e.g. ethanol, urea) get separate groups."""
    smiles_map = {
        "ethanol": "CCO",
        "urea": "NC(=O)N",
        "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "benzene_deriv": "Cc1ccccc1",
    }
    scafs = compute_drug_scaffolds(list(smiles_map.keys()), smiles_map)
    assert scafs["ethanol"] != scafs["urea"]
    assert scafs["ethanol"].startswith("__empty__")
    assert scafs["urea"].startswith("__empty__")
    assert scafs["aspirin"] == "c1ccccc1"
    assert scafs["benzene_deriv"] == "c1ccccc1"
