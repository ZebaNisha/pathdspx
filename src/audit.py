"""Read-only end-to-end verification audit for PathDSP-X (TASK AUDIT)."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats as scipy_stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from src.io_blocks import load_config, load_table
from src.metrics import mae, pearson, r2, rmse, spearman
from src.train import _assemble_features, fit_and_apply_scaler, train_one
from src.splits import make_val_split

EXPECTED_MATCHED_COUNTS: dict[tuple[str, str], int] = {
    ("C0", "s1"): 30,
    ("C0", "s2"): 15,
    ("C0", "s3"): 15,
    ("C0", "s4"): 15,
    ("C1", "s1"): 30,
    ("C1", "s2"): 15,
    ("C1", "s3"): 15,
    ("C1", "s4"): 15,
    ("C2", "s1"): 30,
    ("C2", "s2"): 15,
    ("C2", "s3"): 15,
    ("C3", "s1"): 30,
    ("C3", "s2"): 15,
    ("C3", "s3"): 15,
    ("C3", "s4"): 15,
    ("C1a", "s2"): 15,
    ("C1a", "s4"): 15,
    ("C1b", "s2"): 15,
    ("C1b", "s4"): 15,
}


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def _canonical_smiles_and_morgan(
    smiles: str, radius: int, nbits: int
) -> tuple[str | None, Any | None, str]:
    """Return canonical SMILES, Morgan fingerprint bitvect, and Murcko scaffold."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None, ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, ""
    can = Chem.MolToSmiles(mol, canonical=True)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=int(radius), nBits=int(nbits))
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return can, fp, scaf


def check_a1_environment(
    cfg_path: Path, audit_dir: Path
) -> tuple[bool, str, dict[str, Any]]:
    """A1: Run pytest -q, inspect git commit/cleanliness, snapshot config.yaml."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        capture_output=True,
        text=True,
        check=False,
    )
    pytest_ok = proc.returncode == 0
    pytest_summary = (proc.stdout.strip().splitlines() or ["no output"])[-1]

    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    commit_hash = rev.stdout.strip() if rev.returncode == 0 else "unknown"

    st = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    dirty_lines = [ln for ln in st.stdout.splitlines() if ln.strip()]
    is_clean = len(dirty_lines) == 0

    snapshot_path = audit_dir / "config_snapshot.yaml"
    shutil.copy2(cfg_path, snapshot_path)

    passed = pytest_ok and snapshot_path.is_file()
    summary = (
        f"pytest={pytest_summary!r} (rc={proc.returncode}); "
        f"git_commit={commit_hash}; working_tree={'clean' if is_clean else f'dirty ({len(dirty_lines)} entries)'}; "
        f"snapshot={snapshot_path}"
    )
    return passed, summary, {
        "pytest_rc": proc.returncode,
        "pytest_summary": pytest_summary,
        "git_commit": commit_hash,
        "git_clean": is_clean,
        "git_dirty_count": len(dirty_lines),
    }


def check_a2_data_integrity(
    df: pd.DataFrame,
    blocks: dict[str, Any],
    drug_feats: pd.DataFrame,
) -> tuple[bool, str]:
    """A2: Verify table dimensions, unique drugs/cells, no duplicates/NaNs, blocks & drug_features."""
    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    y_col = str(df.columns[-1])
    feat_cols = list(df.columns[2:-1])

    n_rows = int(len(df))
    n_drugs = int(df[drug_col].astype(str).nunique())
    n_cells = int(df[cell_col].astype(str).nunique())
    n_dup = int(df.duplicated(subset=[drug_col, cell_col]).sum())

    feat_vals = df[feat_cols].to_numpy(dtype=np.float64)
    y_vals = df[y_col].to_numpy(dtype=np.float64)
    n_nonfinite_feat = int((~np.isfinite(feat_vals)).sum())
    n_nonfinite_y = int((~np.isfinite(y_vals)).sum())

    block_counts = {k: len(blocks[k]) for k in ("chem", "dg", "exp", "mut", "cnv")}
    total_blocks = sum(block_counts.values())
    expected_blocks = {"chem": 256, "dg": 196, "exp": 187, "mut": 196, "cnv": 196}

    df_rows, df_cols = drug_feats.shape
    df_nonfinite = int((~np.isfinite(drug_feats.to_numpy(dtype=np.float64))).sum())

    table_drugs = set(df[drug_col].astype(str).unique())
    feat_drugs = set(drug_feats.index.astype(str))
    drugs_match = table_drugs == feat_drugs

    passed = (
        n_rows == 37732
        and n_drugs == 144
        and n_cells == 319
        and n_dup == 0
        and n_nonfinite_feat == 0
        and n_nonfinite_y == 0
        and block_counts == expected_blocks
        and total_blocks == 1031
        and df_rows == 144
        and df_cols == 343
        and df_nonfinite == 0
        and drugs_match
    )
    summary = (
        f"rows={n_rows}, drugs={n_drugs}, cells={n_cells}, dup_pairs={n_dup}, "
        f"nonfinite_feat={n_nonfinite_feat}, nonfinite_resp={n_nonfinite_y}, "
        f"blocks={block_counts} (total={total_blocks}), "
        f"drug_features=({df_rows}, {df_cols}, nonfinite={df_nonfinite}), drugs_match={drugs_match}"
    )
    return passed, summary


def check_a3_split_integrity(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    smiles_df: pd.DataFrame,
    cfg: dict[str, Any],
    audit_dir: Path,
) -> tuple[bool, str]:
    """A3: Independently verify s1-s4 split disjointness, coverage, blindness, and scaffold separation."""
    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    n_rows = int(len(df))
    all_row_set = set(range(n_rows))

    drug_to_scaf: dict[str, str] = {}
    for row in smiles_df.itertuples(index=False):
        d = str(row.drug)
        smi = str(row.smiles) if pd.notna(row.smiles) else ""
        _, _, scaf = _canonical_smiles_and_morgan(
            smi,
            radius=int(cfg["stats"]["sim_morgan_radius"]),
            nbits=int(cfg["stats"]["sim_morgan_nbits"]),
        )
        drug_to_scaf[d] = scaf

    fold_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    for protocol, n_folds in cfg["folds"].items():
        for seed in cfg["seeds"]:
            sub = splits[(splits["protocol"] == protocol) & (splits["seed"] == int(seed))]
            seen_test_rows: list[int] = []
            for fold in range(int(n_folds)):
                test_ids = sub.loc[sub["fold"] == fold, "row_id"].to_numpy(dtype=np.int64)
                train_ids = sub.loc[sub["fold"] != fold, "row_id"].to_numpy(dtype=np.int64)
                test_set = set(test_ids.tolist())
                train_set = set(train_ids.tolist())

                if test_set & train_set:
                    errors.append(f"{protocol} s={seed} f={fold}: train/test overlap")
                if (test_set | train_set) != all_row_set:
                    errors.append(f"{protocol} s={seed} f={fold}: union != all rows")

                seen_test_rows.extend(test_ids.tolist())
                train_drugs = set(df.iloc[train_ids][drug_col].astype(str).unique())
                test_drugs = set(df.iloc[test_ids][drug_col].astype(str).unique())
                train_cells = set(df.iloc[train_ids][cell_col].astype(str).unique())
                test_cells = set(df.iloc[test_ids][cell_col].astype(str).unique())

                if protocol in ("s2", "s4") and (train_drugs & test_drugs):
                    errors.append(f"{protocol} s={seed} f={fold}: shared drugs")
                if protocol == "s3" and (train_cells & test_cells):
                    errors.append(f"{protocol} s={seed} f={fold}: shared cells")
                if protocol == "s4":
                    tr_scafs = {drug_to_scaf.get(d, "") for d in train_drugs} - {""}
                    te_scafs = {drug_to_scaf.get(d, "") for d in test_drugs} - {""}
                    shared_scaf = tr_scafs & te_scafs
                    if shared_scaf:
                        errors.append(
                            f"s4 s={seed} f={fold}: shared non-empty scaffolds={len(shared_scaf)}"
                        )

                fold_rows.append(
                    {
                        "protocol": protocol,
                        "seed": int(seed),
                        "fold": int(fold),
                        "n_train": int(len(train_ids)),
                        "n_test": int(len(test_ids)),
                        "n_test_drugs": int(len(test_drugs)),
                        "n_test_cells": int(len(test_cells)),
                    }
                )

            if len(seen_test_rows) != n_rows or set(seen_test_rows) != all_row_set:
                errors.append(f"{protocol} s={seed}: test folds do not partition all rows")

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(audit_dir / "split_fold_sizes.csv", index=False)

    stats_by_proto = (
        fold_df.groupby("protocol")["n_test"]
        .agg(["min", "max", "mean"])
        .to_dict(orient="index")
    )
    proto_str = "; ".join(
        f"{p}: n_test=[{int(v['min'])},{int(v['max'])}] (mean={v['mean']:.1f})"
        for p, v in stats_by_proto.items()
    )
    passed = len(errors) == 0
    summary = f"errors={len(errors)} ({errors[:3]}); {proto_str}"
    return passed, summary


def check_a4_run_completeness(
    runs_matched: pd.DataFrame,
    runs_authors: pd.DataFrame,
    preds_dir: Path,
) -> tuple[bool, str]:
    """A4: Verify expected matched runs, no duplicates/NaNs, authors coverage, and pred row counts."""
    errors: list[str] = []

    counts = (
        runs_matched.groupby(["config", "protocol"]).size().to_dict()
    )
    for key, exp_n in EXPECTED_MATCHED_COUNTS.items():
        got = int(counts.get(key, 0))
        if got != exp_n:
            errors.append(f"Expected {key}={exp_n}, got {got}")
    extra_keys = set(counts.keys()) - set(EXPECTED_MATCHED_COUNTS.keys())
    if extra_keys:
        errors.append(f"Unexpected (config, protocol) keys: {sorted(extra_keys)}")

    dup_n = int(runs_matched.duplicated(subset=["config", "protocol", "fold", "seed"]).sum())
    if dup_n > 0:
        errors.append(f"Duplicate keys in runs_matched: {dup_n}")

    metric_cols = ["mae", "rmse", "r2", "pearson", "spearman", "epochs", "seconds", "sec_per_epoch"]
    nan_n = int(runs_matched[metric_cols].isna().sum().sum())
    if nan_n > 0:
        errors.append(f"NaN metric entries in runs_matched: {nan_n}")

    for (cfg_name, proto, seed), grp in runs_matched.groupby(["config", "protocol", "seed"]):
        p_path = preds_dir / f"{cfg_name}_{proto}_{int(seed)}_matched.parquet"
        if not p_path.is_file():
            errors.append(f"Missing pred file {p_path.name}")
            continue
        p_df = pd.read_parquet(p_path)
        if int(len(p_df)) != int(grp["n_test"].sum()):
            errors.append(
                f"{p_path.name}: rows={len(p_df)} != sum(n_test)={int(grp['n_test'].sum())}"
            )

    present_authors = {
        (str(r.protocol), int(r.fold), int(r.seed))
        for r in runs_authors.itertuples(index=False)
    }
    expected_authors_s1_s3 = (
        {("s1", f, 11) for f in range(10)}
        | {("s2", f, 11) for f in range(5)}
        | {("s3", f, 11) for f in range(5)}
    )
    missing_authors = sorted(expected_authors_s1_s3 - present_authors)

    passed = len(errors) == 0
    summary = (
        f"matched_rows={len(runs_matched)} (expected 345), dup={dup_n}, nan={nan_n}, "
        f"errors={len(errors)} ({errors[:3]}); "
        f"authors_present={len(present_authors)} (seed 11), "
        f"authors_missing_from_s1_s3={len(missing_authors)} {missing_authors}"
    )
    return passed, summary


def check_a5_metric_recompute(
    runs_matched: pd.DataFrame,
    preds_dir: Path,
    audit_dir: Path,
) -> tuple[bool, str]:
    """A5: Recompute MAE, RMSE, Pearson, Spearman, R2 from pred parquets and compare to runs_matched.csv."""
    diff_rows: list[dict[str, Any]] = []
    pred_cache: dict[tuple[str, str, int], pd.DataFrame] = {}

    for row in runs_matched.itertuples(index=False):
        key = (str(row.config), str(row.protocol), int(row.seed))
        if key not in pred_cache:
            pred_cache[key] = pd.read_parquet(
                preds_dir / f"{key[0]}_{key[1]}_{key[2]}_matched.parquet"
            )
        p_df = pred_cache[key]
        sub = p_df[p_df["fold"] == int(row.fold)]
        yt = sub["y_true"].to_numpy(dtype=np.float64)
        yp = sub["y_pred"].to_numpy(dtype=np.float64)
        diff_rows.append(
            {
                "config": row.config,
                "protocol": row.protocol,
                "fold": int(row.fold),
                "seed": int(row.seed),
                "diff_mae": abs(mae(yt, yp) - float(row.mae)),
                "diff_rmse": abs(rmse(yt, yp) - float(row.rmse)),
                "diff_r2": abs(r2(yt, yp) - float(row.r2)),
                "diff_pearson": abs(pearson(yt, yp) - float(row.pearson)),
                "diff_spearman": abs(spearman(yt, yp) - float(row.spearman)),
            }
        )

    diff_df = pd.DataFrame(diff_rows)
    agg = (
        diff_df.groupby(["config", "protocol"])[
            ["diff_mae", "diff_rmse", "diff_r2", "diff_pearson", "diff_spearman"]
        ]
        .max()
        .reset_index()
    )
    agg.to_csv(audit_dir / "metric_recompute.csv", index=False)

    global_max = float(
        diff_df[["diff_mae", "diff_rmse", "diff_r2", "diff_pearson", "diff_spearman"]]
        .to_numpy()
        .max()
    )
    passed = global_max <= 1e-5
    summary = f"checked_runs={len(diff_df)}, global_max_abs_diff={global_max:.3e} (tol=1e-5)"
    return passed, summary


def check_a6_leakage_in_runs(
    df: pd.DataFrame,
    blocks: dict[str, Any],
    splits: pd.DataFrame,
    runs_matched: pd.DataFrame,
    preds_dir: Path,
    cfg: dict[str, Any],
) -> tuple[bool, str, str]:
    """A6: Check pred files for blind-split leakage and unit-check scaler on one real fold."""
    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    y_col = str(df.columns[-1])

    leak_count = 0
    for (cfg_name, proto, seed), grp in runs_matched.groupby(["config", "protocol", "seed"]):
        if proto not in ("s2", "s3", "s4"):
            continue
        p_df = pd.read_parquet(preds_dir / f"{cfg_name}_{proto}_{int(seed)}_matched.parquet")
        sub_splits = splits[(splits["protocol"] == proto) & (splits["seed"] == int(seed))]
        for fold in grp["fold"].unique():
            train_ids = sub_splits.loc[sub_splits["fold"] != int(fold), "row_id"].to_numpy(dtype=np.int64)
            f_preds = p_df[p_df["fold"] == int(fold)]
            if proto in ("s2", "s4"):
                tr_drugs = set(df.iloc[train_ids][drug_col].astype(str).unique())
                te_drugs = set(f_preds["drug"].astype(str).unique())
                if tr_drugs & te_drugs:
                    leak_count += 1
            elif proto == "s3":
                tr_cells = set(df.iloc[train_ids][cell_col].astype(str).unique())
                te_cells = set(f_preds["cell"].astype(str).unique())
                if tr_cells & te_cells:
                    leak_count += 1

    # Read src/train.py scaler lines & unit-check on C0 s2 fold 0 seed 11
    train_lines = Path("src/train.py").read_text(encoding="utf-8").splitlines()
    scaler_snippet = "\n".join(
        f"{i + 1}: {train_lines[i]}" for i in range(53, 75)
    ) + "\n...\n" + "\n".join(
        f"{i + 1}: {train_lines[i]}" for i in range(322, 331)
    )

    sub_s2 = splits[(splits["protocol"] == "s2") & (splits["seed"] == 11)]
    test_ids = np.sort(sub_s2.loc[sub_s2["fold"] == 0, "row_id"].to_numpy(dtype=np.int64))
    train_ids = np.sort(sub_s2.loc[sub_s2["fold"] != 0, "row_id"].to_numpy(dtype=np.int64))
    fit_ids, val_ids = make_val_split(
        df=df,
        train_row_ids=train_ids,
        protocol="s2",
        seed=11,
        fold=0,
        val_fraction=float(cfg["val_fraction"]),
        val_seed_multiplier=int(cfg["val_seed_multiplier"]),
    )
    x_fit_raw, _ = _assemble_features(df, fit_ids, blocks, drug_col, cell_col, y_col, "C0", None)
    x_val_raw, _ = _assemble_features(df, val_ids, blocks, drug_col, cell_col, y_col, "C0", None)
    x_test_raw, _ = _assemble_features(df, test_ids, blocks, drug_col, cell_col, y_col, "C0", None)

    std_eps = float(cfg["scaler_std_eps"])
    clip_val = float(cfg["scaler_clip"])
    _, _, fn_test = fit_and_apply_scaler(x_fit_raw, x_val_raw, x_test_raw, std_eps, clip_val)

    # Independent refit on fit_ids only
    mean_ref = x_fit_raw.mean(axis=0)
    std_ref = x_fit_raw.std(axis=0, ddof=0)
    low_std = std_ref < std_eps
    safe_std = np.where(low_std, 1.0, std_ref)
    indep_test = (x_test_raw - mean_ref) / safe_std
    indep_test[:, low_std] = 0.0
    indep_test = np.clip(indep_test, -clip_val, clip_val).astype(np.float32)

    scaler_max_diff = float(np.max(np.abs(fn_test - indep_test)))
    passed = leak_count == 0 and scaler_max_diff < 1e-6
    summary = f"blind_fold_leaks={leak_count}, scaler_unit_check_max_diff={scaler_max_diff:.3e}"
    return passed, summary, scaler_snippet


def check_a7_config_consistency(
    runs_matched: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[bool, str]:
    """A7: Verify config hyperparameters, weight decays, epoch bounds, and sec_per_epoch."""
    b_cfg = cfg["baseline"]
    x_cfg = cfg["x_model"]

    wd_ok = (
        abs(float(b_cfg["weight_decay"]) - 1e-5) < 1e-12
        and abs(float(x_cfg["weight_decay"]) - 1e-4) < 1e-12
    )
    max_ep_seen = int(runs_matched["epochs"].max())
    min_ep_seen = int(runs_matched["epochs"].min())
    min_spe = float(runs_matched["sec_per_epoch"].min())
    max_spe = float(runs_matched["sec_per_epoch"].max())
    ep_ok = max_ep_seen <= 300 and min_ep_seen >= 1
    spe_ok = np.isfinite(min_spe) and np.isfinite(max_spe) and min_spe > 0.0

    passed = wd_ok and ep_ok and spe_ok
    summary = (
        f"baseline_wd={b_cfg['weight_decay']}, x_model_wd={x_cfg['weight_decay']}; "
        f"runs_matched epochs=[{min_ep_seen}, {max_ep_seen}] (<=300), "
        f"sec_per_epoch=[{min_spe:.4f}, {max_spe:.4f}]; "
        f"note: batch/lr/max_epochs/patience are CLI args not persisted in runs_matched.csv"
    )
    return passed, summary


def check_a8_stats_recompute(
    preds_dir: Path,
    table_stats: pd.DataFrame,
    cfg: dict[str, Any],
    audit_dir: Path,
) -> tuple[bool, str]:
    """A8: Independently recompute s2 C0 vs C3 and C0 vs C1 per-drug stats & Holm correction."""
    seeds = [int(s) for s in cfg["seeds"]]
    min_rows = int(cfg["stats"]["min_group_rows"])
    n_boot = int(cfg["stats"]["bootstrap_resamples"])
    boot_seed = int(cfg["stats"]["bootstrap_seed"])

    def _per_drug_seed_avg_rmse(config_name: str, protocol: str) -> tuple[pd.Series, list[str]]:
        per_seed: list[pd.Series] = []
        excluded: set[str] = set()
        for s in seeds:
            p_df = pd.read_parquet(preds_dir / f"{config_name}_{protocol}_{s}_matched.parquet")
            vals: dict[str, float] = {}
            for drug, grp in p_df.groupby("drug"):
                if len(grp) < min_rows:
                    excluded.add(str(drug))
                    continue
                vals[str(drug)] = rmse(
                    grp["y_true"].to_numpy(dtype=np.float64),
                    grp["y_pred"].to_numpy(dtype=np.float64),
                )
            per_seed.append(pd.Series(vals, dtype=np.float64))
        df_s = pd.concat(per_seed, axis=1)
        return df_s.mean(axis=1), sorted(excluded)

    s2_c0, excl_c0 = _per_drug_seed_avg_rmse("C0", "s2")
    s2_c1, _ = _per_drug_seed_avg_rmse("C1", "s2")
    s2_c3, _ = _per_drug_seed_avg_rmse("C3", "s2")
    common_drugs = sorted(set(s2_c0.index) & set(s2_c1.index) & set(s2_c3.index))

    rows_out: list[dict[str, Any]] = []
    max_diff = 0.0
    for comp_label, cmp_ser in [("C3 vs C0", s2_c3), ("C1 vs C0", s2_c1)]:
        ref = s2_c0.loc[common_drugs].to_numpy(dtype=np.float64)
        cmp_arr = cmp_ser.loc[common_drugs].to_numpy(dtype=np.float64)
        diff = cmp_arr - ref
        w_p = float(scipy_stats.wilcoxon(cmp_arr, ref, alternative="two-sided").pvalue)
        rng = np.random.default_rng(boot_seed)
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        ci_low, ci_high = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        mean_diff = float(np.mean(diff))
        rel_pct = float(mean_diff / np.mean(ref) * 100.0)

        t_row = table_stats[
            (table_stats["comparison"] == comp_label) & (table_stats["protocol"] == "s2")
        ].iloc[0]
        d_md = abs(mean_diff - float(t_row["mean_diff"]))
        d_rel = abs(rel_pct - float(t_row["rel_diff_pct"]))
        d_p = abs(w_p - float(t_row["wilcoxon_p"]))
        d_lo = abs(float(ci_low) - float(t_row["ci_low"]))
        d_hi = abs(float(ci_high) - float(t_row["ci_high"]))
        max_diff = max(max_diff, d_md, d_rel, d_p, d_lo, d_hi)

        rows_out.append(
            {
                "comparison": comp_label,
                "n_drugs": len(common_drugs),
                "mean_diff": mean_diff,
                "rel_diff_pct": rel_pct,
                "wilcoxon_p": w_p,
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "max_diff_vs_table_stats": max(d_md, d_rel, d_p, d_lo, d_hi),
            }
        )

    # Verify Holm correction on the 4 primary p-values
    primary_pairs = [("C3 vs C0", "s1"), ("C3 vs C0", "s2"), ("C3 vs C0", "s3"), ("C1 vs C0", "s2")]
    raw_p: list[float] = []
    stored_holm: list[float] = []
    for comp, proto in primary_pairs:
        r = table_stats[
            (table_stats["comparison"] == comp) & (table_stats["protocol"] == proto)
        ].iloc[0]
        raw_p.append(float(r["wilcoxon_p"]))
        stored_holm.append(float(r["holm_p"]))
    recomp_holm = _holm_bonferroni(raw_p)
    holm_diff = max(abs(a - b) for a, b in zip(recomp_holm, stored_holm))
    max_diff = max(max_diff, holm_diff)

    pd.DataFrame(rows_out).to_csv(audit_dir / "stats_recompute.csv", index=False)
    passed = max_diff <= 1e-6 and len(common_drugs) == 138
    summary = (
        f"paired_drugs={len(common_drugs)}, excluded_lt10={len(excl_c0)} {excl_c0}, "
        f"max_diff_vs_table_stats={max_diff:.3e}, holm_max_diff={holm_diff:.3e}"
    )
    return passed, summary


def check_a9_baselines_recompute(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    preds_dir: Path,
    table_main: pd.DataFrame,
    cfg: dict[str, Any],
    audit_dir: Path,
) -> tuple[bool, str]:
    """A9: Independently recompute B_global, B_drug, B_cell, B_ridge for seed 11 and compare."""
    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    y_col = str(df.columns[-1])
    alpha = float(cfg["stats"]["ridge_alpha"])

    proto_baselines = {
        "s1": ("B_global", "B_drug", "B_ridge"),
        "s2": ("B_global", "B_cell"),
        "s3": ("B_global", "B_drug"),
        "s4": ("B_global", "B_cell"),
    }

    rows_out: list[dict[str, Any]] = []
    max_pred_diff = 0.0
    for proto, b_names in proto_baselines.items():
        n_folds = int(cfg["folds"][proto])
        sub = splits[(splits["protocol"] == proto) & (splits["seed"] == 11)]
        for b_name in b_names:
            stored_df = pd.read_parquet(preds_dir / f"{b_name}_{proto}_11_matched.parquet")
            fold_rmses_recomp: list[float] = []
            fold_rmses_stored: list[float] = []
            for fold in range(n_folds):
                tr_ids = np.sort(sub.loc[sub["fold"] != fold, "row_id"].to_numpy(dtype=np.int64))
                te_ids = np.sort(sub.loc[sub["fold"] == fold, "row_id"].to_numpy(dtype=np.int64))
                tr_sub = df.iloc[tr_ids]
                te_sub = df.iloc[te_ids]
                y_tr = tr_sub[y_col].to_numpy(dtype=np.float64)
                y_te = te_sub[y_col].to_numpy(dtype=np.float64)
                g_mean = float(np.mean(y_tr))

                if b_name == "B_global":
                    yp = np.full(len(te_sub), g_mean, dtype=np.float64)
                elif b_name == "B_drug":
                    d_means = tr_sub.groupby(drug_col)[y_col].mean()
                    yp = te_sub[drug_col].map(d_means).fillna(g_mean).to_numpy(dtype=np.float64)
                elif b_name == "B_cell":
                    c_means = tr_sub.groupby(cell_col)[y_col].mean()
                    yp = te_sub[cell_col].map(c_means).fillna(g_mean).to_numpy(dtype=np.float64)
                elif b_name == "B_ridge":
                    enc = OneHotEncoder(handle_unknown="ignore")
                    x_tr = enc.fit_transform(tr_sub[[drug_col, cell_col]].astype(str))
                    x_te = enc.transform(te_sub[[drug_col, cell_col]].astype(str))
                    reg = Ridge(alpha=alpha)
                    reg.fit(x_tr, y_tr)
                    yp = reg.predict(x_te).astype(np.float64)
                else:
                    raise ValueError(b_name)

                st_fold = stored_df[stored_df["fold"] == fold]
                max_pred_diff = max(
                    max_pred_diff,
                    float(np.max(np.abs(yp - st_fold["y_pred"].to_numpy(dtype=np.float64)))),
                )
                fold_rmses_recomp.append(rmse(y_te, yp))
                fold_rmses_stored.append(
                    rmse(
                        st_fold["y_true"].to_numpy(dtype=np.float64),
                        st_fold["y_pred"].to_numpy(dtype=np.float64),
                    )
                )

            tm_row = table_main[
                (table_main["protocol"] == proto) & (table_main["config"] == b_name)
            ].iloc[0]
            rows_out.append(
                {
                    "protocol": proto,
                    "baseline": b_name,
                    "seed11_recomp_rmse_mean": float(np.mean(fold_rmses_recomp)),
                    "seed11_stored_rmse_mean": float(np.mean(fold_rmses_stored)),
                    "table_main_3seed_rmse_mean": float(tm_row["rmse_mean"]),
                }
            )

    pd.DataFrame(rows_out).to_csv(audit_dir / "baselines_recompute.csv", index=False)
    passed = max_pred_diff <= 1e-6
    summary = f"checked={len(rows_out)} baselines (seed 11), max_pred_diff={max_pred_diff:.3e}"
    return passed, summary


def check_a10_aggregation_labels(audit_dir: Path) -> tuple[bool, str]:
    """A10: Write aggregation_table.csv defining every headline metric."""
    rows = [
        {
            "metric_label": "fold-level mean (rmse_mean / mae_mean / r2_mean / pearson_mean / spearman_mean)",
            "table_column": "table_main.csv: *_mean, *_std",
            "definition": "Unweighted arithmetic mean and sample std (ddof=1) over all (fold x seed) runs (n_runs = n_folds * n_seeds).",
            "unit_of_analysis": "fold-seed run",
        },
        {
            "metric_label": "pooled RMSE (rmse_pooled)",
            "table_column": "table_main.csv: rmse_pooled",
            "definition": "Root mean squared error computed over all concatenated test predictions across all folds and seeds.",
            "unit_of_analysis": "drug-cell test row",
        },
        {
            "metric_label": "per-seed mean (rmse_per_seed_mean / std)",
            "table_column": "table_main.csv: rmse_per_seed_mean, rmse_per_seed_std",
            "definition": "For each seed, RMSE pooled over all folds of that seed; then mean and std (ddof=1) across seeds.",
            "unit_of_analysis": "seed",
        },
        {
            "metric_label": "per-drug mean (s2 / s4)",
            "table_column": "table_perdrug.csv, table_perdrug_s4.csv, table_stats.csv",
            "definition": "For each drug with >= 10 test rows, RMSE computed per seed across that drug's test rows, averaged across seeds; paired comparisons resample drugs.",
            "unit_of_analysis": "drug (n=138)",
        },
        {
            "metric_label": "per-cell mean (s3)",
            "table_column": "table_percell.csv, table_stats.csv",
            "definition": "For each cell with >= 10 test rows, RMSE computed per seed across that cell's test rows, averaged across seeds; paired comparisons resample cells.",
            "unit_of_analysis": "cell",
        },
    ]
    out_path = audit_dir / "aggregation_table.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path.is_file(), f"wrote {len(rows)} definitions to {out_path}"


def check_a11_near_duplicates(
    df: pd.DataFrame,
    blocks: dict[str, Any],
    splits: pd.DataFrame,
    smiles_df: pd.DataFrame,
    cfg: dict[str, Any],
    audit_dir: Path,
) -> tuple[bool, str]:
    """A11: Pairwise Morgan r=3 2048b Tanimoto, canonical SMILES, CHEM and DG-Net vector identity."""
    drug_col = str(df.columns[0])
    radius = int(cfg["stats"]["sim_morgan_radius"])
    nbits = int(cfg["stats"]["sim_morgan_nbits"])

    drugs = sorted(df[drug_col].astype(str).unique())
    smi_map = {str(r.drug): (str(r.smiles) if pd.notna(r.smiles) else "") for r in smiles_df.itertuples(index=False)}

    can_map: dict[str, str | None] = {}
    fp_map: dict[str, Any] = {}
    for d in drugs:
        can, fp, _ = _canonical_smiles_and_morgan(smi_map.get(d, ""), radius=radius, nbits=nbits)
        can_map[d] = can
        fp_map[d] = fp

    # Drug-level CHEM and DG vectors from table.parquet (check if constant per drug)
    chem_cols = list(blocks["chem"])
    dg_cols = list(blocks["dg"])
    chem_by_drug = df.groupby(drug_col)[chem_cols].first().loc[drugs].to_numpy(dtype=np.float64)
    dg_by_drug = df.groupby(drug_col)[dg_cols].first().loc[drugs].to_numpy(dtype=np.float64)

    pair_rows: list[dict[str, Any]] = []
    high_sim_neighbors: dict[str, set[str]] = {d: set() for d in drugs}

    n = len(drugs)
    for i in range(n):
        d1 = drugs[i]
        fp1 = fp_map[d1]
        for j in range(i + 1, n):
            d2 = drugs[j]
            fp2 = fp_map[d2]
            tan = float(DataStructs.TanimotoSimilarity(fp1, fp2)) if (fp1 is not None and fp2 is not None) else 0.0
            same_can = bool(can_map[d1] is not None and can_map[d1] == can_map[d2])
            same_chem = bool(np.array_equal(chem_by_drug[i], chem_by_drug[j]))
            same_dg = bool(np.array_equal(dg_by_drug[i], dg_by_drug[j]))
            if tan >= 0.8:
                high_sim_neighbors[d1].add(d2)
                high_sim_neighbors[d2].add(d1)
            if tan >= 0.8 or same_can or same_chem or same_dg:
                pair_rows.append(
                    {
                        "drug_1": d1,
                        "drug_2": d2,
                        "tanimoto_r3_2048": tan,
                        "identical_canonical_smiles": same_can,
                        "identical_chem_vec": same_chem,
                        "identical_dg_vec": same_dg,
                    }
                )

    pair_df = pd.DataFrame(pair_rows)
    if not pair_df.empty:
        pair_df = pair_df.sort_values("tanimoto_r3_2048", ascending=False)
    pair_df.to_csv(audit_dir / "near_duplicates.csv", index=False)

    # s2 per fold (seed 11): how many test drugs have a training drug with Tanimoto >= 0.8
    sub_s2 = splits[(splits["protocol"] == "s2") & (splits["seed"] == 11)]
    fold_dup_rows: list[dict[str, Any]] = []
    for fold in range(int(cfg["folds"]["s2"])):
        tr_ids = sub_s2.loc[sub_s2["fold"] != fold, "row_id"].to_numpy(dtype=np.int64)
        te_ids = sub_s2.loc[sub_s2["fold"] == fold, "row_id"].to_numpy(dtype=np.int64)
        tr_drugs = set(df.iloc[tr_ids][drug_col].astype(str).unique())
        te_drugs = set(df.iloc[te_ids][drug_col].astype(str).unique())
        n_te_with_near = sum(1 for d in te_drugs if (high_sim_neighbors[d] & tr_drugs))
        fold_dup_rows.append(
            {
                "fold": fold,
                "n_test_drugs": len(te_drugs),
                "n_test_drugs_with_train_tanimoto_ge_0_8": n_te_with_near,
            }
        )
    pd.DataFrame(fold_dup_rows).to_csv(audit_dir / "s2_near_dup_folds.csv", index=False)

    n_ge_08 = int((pair_df["tanimoto_r3_2048"] >= 0.8).sum()) if not pair_df.empty else 0
    n_can = int(pair_df["identical_canonical_smiles"].sum()) if not pair_df.empty else 0
    n_chem = int(pair_df["identical_chem_vec"].sum()) if not pair_df.empty else 0
    n_dg = int(pair_df["identical_dg_vec"].sum()) if not pair_df.empty else 0
    s2_str = ", ".join(
        f"f{r['fold']}:{r['n_test_drugs_with_train_tanimoto_ge_0_8']}/{r['n_test_drugs']}"
        for r in fold_dup_rows
    )
    summary = (
        f"pairs_ge_0.8={n_ge_08}, identical_can_smiles={n_can}, identical_chem={n_chem}, "
        f"identical_dg={n_dg}; s2_seed11_test_drugs_with_train_sim_ge_0.8=[{s2_str}]"
    )
    return True, summary


def check_a12_reproducibility_spot_check(
    df: pd.DataFrame,
    blocks: dict[str, Any],
    splits: pd.DataFrame,
    drug_feats: pd.DataFrame,
    runs_matched: pd.DataFrame,
    cfg: dict[str, Any],
    audit_dir: Path,
) -> tuple[bool, str]:
    """A12: Rerun C0 and C3 on s2 fold 0 seed 11 with matched settings into results_audit/runs_audit.csv."""
    audit_cfg = copy.deepcopy(cfg)
    for section in ("baseline", "x_model"):
        audit_cfg[section]["batch"] = 128
        audit_cfg[section]["lr"] = 0.001
        audit_cfg[section]["max_epochs"] = 300
        audit_cfg[section]["patience"] = 20
    audit_cfg["paths"]["results"] = str(audit_dir)

    # Ensure clean runs_audit.csv for this run
    runs_audit_path = audit_dir / "runs_audit.csv"
    if runs_audit_path.exists():
        runs_audit_path.unlink()

    tables = {
        "df": df,
        "blocks": blocks,
        "splits": splits,
        "drug_features": drug_feats,
    }

    details: list[str] = []
    max_diff = 0.0
    for cfg_name in ("C0", "C3"):
        metrics, _ = train_one(
            config_name=cfg_name,
            protocol="s2",
            fold=0,
            seed=11,
            tables=tables,
            cfg=audit_cfg,
            tag="audit",
        )
        stored_rmse = float(
            runs_matched[
                (runs_matched["config"] == cfg_name)
                & (runs_matched["protocol"] == "s2")
                & (runs_matched["fold"] == 0)
                & (runs_matched["seed"] == 11)
            ]["rmse"].iloc[0]
        )
        rerun_rmse = float(metrics["rmse"])
        diff = abs(rerun_rmse - stored_rmse)
        max_diff = max(max_diff, diff)
        details.append(
            f"{cfg_name}: stored={stored_rmse:.6f}, rerun={rerun_rmse:.6f}, diff={diff:.6f}"
        )

    passed = max_diff <= 0.03
    summary = "; ".join(details) + f" (tol=0.03)"
    return passed, summary


def check_a13_sanity_ranges(
    runs_matched: pd.DataFrame,
    preds_dir: Path,
    cfg: dict[str, Any],
    audit_dir: Path,
) -> tuple[bool, str]:
    """A13: Check y_pred min/max/mean per (config, protocol), flag outside [-6, 6], and RMSE vs n_rows corr."""
    range_rows: list[dict[str, Any]] = []
    outside_count = 0
    for (cfg_name, proto), grp in runs_matched.groupby(["config", "protocol"]):
        parts = [
            pd.read_parquet(preds_dir / f"{cfg_name}_{proto}_{int(s)}_matched.parquet")
            for s in sorted(grp["seed"].unique())
        ]
        all_p = pd.concat(parts, ignore_index=True)
        yp = all_p["y_pred"].to_numpy(dtype=np.float64)
        n_out = int(((yp < -6.0) | (yp > 6.0)).sum())
        outside_count += n_out
        range_rows.append(
            {
                "config": cfg_name,
                "protocol": proto,
                "n_preds": int(len(yp)),
                "min_y_pred": float(np.min(yp)),
                "max_y_pred": float(np.max(yp)),
                "mean_y_pred": float(np.mean(yp)),
                "n_outside_minus6_6": n_out,
            }
        )
    pd.DataFrame(range_rows).to_csv(audit_dir / "sanity_ranges.csv", index=False)

    # Correlation between per-drug RMSE and n_test_rows on s2 (C0 & C3)
    corr_strs: list[str] = []
    seeds = [int(s) for s in cfg["seeds"]]
    for cfg_name in ("C0", "C3"):
        per_seed = []
        counts_map: dict[str, int] = {}
        for s in seeds:
            p_df = pd.read_parquet(preds_dir / f"{cfg_name}_s2_{s}_matched.parquet")
            vals: dict[str, float] = {}
            for drug, grp in p_df.groupby("drug"):
                vals[str(drug)] = rmse(
                    grp["y_true"].to_numpy(dtype=np.float64),
                    grp["y_pred"].to_numpy(dtype=np.float64),
                )
                counts_map[str(drug)] = int(len(grp))
            per_seed.append(pd.Series(vals, dtype=np.float64))
        mean_rmse = pd.concat(per_seed, axis=1).mean(axis=1)
        n_rows_arr = np.array([counts_map[d] for d in mean_rmse.index], dtype=np.float64)
        r_p = float(scipy_stats.pearsonr(mean_rmse.to_numpy(), n_rows_arr).statistic)
        r_s = float(scipy_stats.spearmanr(mean_rmse.to_numpy(), n_rows_arr).statistic)
        corr_strs.append(f"{cfg_name}_s2(pearson={r_p:.4f}, spearman={r_s:.4f})")

    passed = outside_count == 0
    summary = f"outside_[-6,6]={outside_count}; rmse_vs_nrows_corr: {', '.join(corr_strs)}"
    return passed, summary


def main() -> None:
    """Run all TASK AUDIT checks A1-A13, write results_audit/audit_report.md, and exit non-zero on any FAIL."""
    parser = argparse.ArgumentParser(description="Read-only verification audit (TASK AUDIT).")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--audit-dir", default="results_audit", help="Output directory for audit files.")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    audit_dir = Path(args.audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = Path(cfg["paths"]["data_raw"])
    proc_dir = Path(cfg["paths"]["processed"])
    results_dir = Path(cfg["paths"]["results"])
    preds_dir = results_dir / "preds"

    df = load_table(raw_dir / "input.txt")
    blocks = json.loads((proc_dir / "blocks.json").read_text(encoding="utf-8"))
    drug_feats = pd.read_parquet(proc_dir / "drug_features.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")
    smiles_df = pd.read_csv(proc_dir / "smiles_cache.csv")
    runs_matched = pd.read_csv(results_dir / "runs_matched.csv")
    runs_authors = pd.read_csv(results_dir / "runs_authors.csv")
    table_stats = pd.read_csv(results_dir / "tables" / "table_stats.csv")
    table_main = pd.read_csv(results_dir / "tables" / "table_main.csv")

    results: list[tuple[str, bool, str]] = []

    p1, s1, _ = check_a1_environment(cfg_path, audit_dir)
    results.append(("A1 Environment", p1, s1))

    p2, s2 = check_a2_data_integrity(df, blocks, drug_feats)
    results.append(("A2 Data integrity", p2, s2))

    p3, s3 = check_a3_split_integrity(df, splits, smiles_df, cfg, audit_dir)
    results.append(("A3 Split integrity", p3, s3))

    p4, s4 = check_a4_run_completeness(runs_matched, runs_authors, preds_dir)
    results.append(("A4 Run completeness", p4, s4))

    p5, s5 = check_a5_metric_recompute(runs_matched, preds_dir, audit_dir)
    results.append(("A5 Metric recomputation", p5, s5))

    p6, s6, scaler_snippet = check_a6_leakage_in_runs(df, blocks, splits, runs_matched, preds_dir, cfg)
    results.append(("A6 Leakage in real runs", p6, s6))

    p7, s7 = check_a7_config_consistency(runs_matched, cfg)
    results.append(("A7 Config consistency", p7, s7))

    p8, s8 = check_a8_stats_recompute(preds_dir, table_stats, cfg, audit_dir)
    results.append(("A8 Statistics recompute", p8, s8))

    p9, s9 = check_a9_baselines_recompute(df, splits, preds_dir, table_main, cfg, audit_dir)
    results.append(("A9 Trivial baselines", p9, s9))

    p10, s10 = check_a10_aggregation_labels(audit_dir)
    results.append(("A10 Aggregation labels", p10, s10))

    p11, s11 = check_a11_near_duplicates(df, blocks, splits, smiles_df, cfg, audit_dir)
    results.append(("A11 Near-duplicate drugs", p11, s11))

    p12, s12 = check_a12_reproducibility_spot_check(
        df, blocks, splits, drug_feats, runs_matched, cfg, audit_dir
    )
    results.append(("A12 Reproducibility spot check", p12, s12))

    p13, s13 = check_a13_sanity_ranges(runs_matched, preds_dir, cfg, audit_dir)
    results.append(("A13 Sanity ranges", p13, s13))

    all_pass = all(ok for _, ok, _ in results)
    for name, ok, msg in results:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {msg}")

    # Write results_audit/audit_report.md
    lines: list[str] = [
        "# PathDSP-X Audit Report",
        "",
        "| Check | Status | Key Numbers / Details |",
        "| :--- | :---: | :--- |",
    ]
    for name, ok, msg in results:
        status = "PASS" if ok else "FAIL"
        safe_msg = msg.replace("|", "\\|")
        lines.append(f"| {name} | {status} | {safe_msg} |")

    lines.extend(
        [
            "",
            "## A6 Scaler Inspection (`src/train.py`)",
            "",
            "```python",
            scaler_snippet,
            "```",
            "",
            "## A7 Disclosure: Differences Between C0/C1/C1a/C1b and C2/C3",
            "",
            "- **Architecture**: `C0`/`C1`/`C1a`/`C1b` use `BaselineFNN` (flat MLP `[1000, 800, 500, 100]` with ReLU); `C2`/`C3` use `PathDSPX` (modality-specific Linear+LayerNorm+GELU encoders with `enc_dim=128`, drug/cell projections, explicit `[d, c, d*c, |d-c|]` interaction, and MLP head `[256, 64]`).",
            "- **Loss function**: `C0`/`C1`/`C1a`/`C1b` use `MSELoss`; `C2`/`C3` use `HuberLoss(delta=1.0)`.",
            "- **Weight decay**: `C0`/`C1`/`C1a`/`C1b` use `1e-5`; `C2`/`C3` use `1e-4`.",
            "- **Dropout**: `C0`/`C1`/`C1a`/`C1b` use `0.1`; `C2`/`C3` use `drug_dropout=0.3` and `dropout=0.2`.",
            "- **Matched training schedule**: All matched runs (`C0..C3`, `C1a`, `C1b`) were invoked with CLI overrides `--batch 128 --lr 0.001 --max_epochs 300 --patience 20` (note: CLI override values are not stored as columns in `runs_matched.csv`; `epochs <= 300` is verified directly from `runs_matched.csv`).",
            "",
            "AUDIT PASSED" if all_pass else "AUDIT FAILED",
            "",
        ]
    )
    (audit_dir / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("AUDIT PASSED" if all_pass else "AUDIT FAILED")

    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
