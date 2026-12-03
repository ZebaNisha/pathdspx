"""Twin-stratified per-drug analysis (PART 1 / A14) from existing predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.io_blocks import load_config, load_table
from src.metrics import rmse
from src.stats import paired_comparison


def _drug_dg_vectors(df: pd.DataFrame, blocks: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extract per-drug DG-Net feature vectors from the master table."""
    drug_col = str(df.columns[0])
    dg_cols = list(blocks["dg"])
    grouped = df.groupby(drug_col)[dg_cols].first()
    return {
        str(drug): grouped.loc[drug].to_numpy(dtype=np.float64)
        for drug in grouped.index
    }


def _classify_drugs_twin_status(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    dg_vecs: dict[str, np.ndarray],
    protocol: str,
    seeds: list[int],
    n_folds: int,
) -> dict[str, str]:
    """Classify each drug into 'T' (has identical DG-Net twin in training) or 'N' (no twin).

    For a given protocol and seed, each drug is a test drug in one fold. We check
    whether at least one training drug in that fold has an exact-equal DG-Net vector.
    If a drug is 'T' in any seed, we mark it 'T' (and also track per-seed).
    """
    drug_col = str(df.columns[0])
    t_drugs: set[str] = set()
    all_drugs: set[str] = set()

    for seed in seeds:
        sub = splits[(splits["protocol"] == protocol) & (splits["seed"] == int(seed))]
        for fold in range(n_folds):
            tr_ids = sub.loc[sub["fold"] != fold, "row_id"].to_numpy(dtype=np.int64)
            te_ids = sub.loc[sub["fold"] == fold, "row_id"].to_numpy(dtype=np.int64)
            tr_drugs = sorted(df.iloc[tr_ids][drug_col].astype(str).unique())
            te_drugs = sorted(df.iloc[te_ids][drug_col].astype(str).unique())
            all_drugs.update(te_drugs)

            tr_mat = np.vstack([dg_vecs[d] for d in tr_drugs])
            for td in te_drugs:
                vec = dg_vecs[td]
                if np.any(np.all(tr_mat == vec, axis=1)):
                    t_drugs.add(td)

    return {d: ("T" if d in t_drugs else "N") for d in sorted(all_drugs)}


def run_twin_analysis(
    config_path: str | Path = "configs/config.yaml",
    tag: str = "matched",
    out_csv: str | Path = "results_audit/twin_stratified.csv",
) -> pd.DataFrame:
    """Compute twin-stratified (T vs N) per-drug RMSE and paired tests on s2 and s4."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["data_raw"])
    proc_dir = Path(cfg["paths"]["processed"])
    preds_dir = Path(cfg["paths"]["results"]) / "preds"

    df = load_table(raw_dir / "input.txt")
    blocks = json.loads((proc_dir / "blocks.json").read_text(encoding="utf-8"))
    splits = pd.read_parquet(proc_dir / "splits.parquet")
    dg_vecs = _drug_dg_vectors(df, blocks)

    seeds = [int(s) for s in cfg["seeds"]]
    min_rows = int(cfg["stats"]["min_group_rows"])
    n_boot = int(cfg["stats"]["bootstrap_resamples"])
    boot_seed = int(cfg["stats"]["bootstrap_seed"])

    rows_out: list[dict[str, Any]] = []
    for proto in ("s2", "s4"):
        n_folds = int(cfg["folds"][proto])
        drug_group = _classify_drugs_twin_status(df, splits, dg_vecs, proto, seeds, n_folds)

        per_cfg_drug: dict[str, pd.Series] = {}
        for cfg_name in ("C0", "C1", "C3"):
            per_seed: list[pd.Series] = []
            for seed in seeds:
                p_df = pd.read_parquet(preds_dir / f"{cfg_name}_{proto}_{seed}_{tag}.parquet")
                vals: dict[str, float] = {}
                for drug, grp in p_df.groupby("drug"):
                    if len(grp) < min_rows:
                        continue
                    vals[str(drug)] = rmse(
                        grp["y_true"].to_numpy(dtype=np.float64),
                        grp["y_pred"].to_numpy(dtype=np.float64),
                    )
                per_seed.append(pd.Series(vals, dtype=np.float64))
            per_cfg_drug[cfg_name] = pd.concat(per_seed, axis=1).mean(axis=1)

        common_drugs = sorted(
            set(per_cfg_drug["C0"].index)
            & set(per_cfg_drug["C1"].index)
            & set(per_cfg_drug["C3"].index)
        )

        for grp_label in ("T", "N"):
            grp_drugs = [d for d in common_drugs if drug_group.get(d) == grp_label]
            n_grp = len(grp_drugs)
            if n_grp == 0:
                continue
            c0_vals = per_cfg_drug["C0"].loc[grp_drugs].to_numpy(dtype=np.float64)
            c1_vals = per_cfg_drug["C1"].loc[grp_drugs].to_numpy(dtype=np.float64)
            c3_vals = per_cfg_drug["C3"].loc[grp_drugs].to_numpy(dtype=np.float64)

            c0_mean = float(np.mean(c0_vals))
            c1_mean = float(np.mean(c1_vals))
            c3_mean = float(np.mean(c3_vals))

            for comp_name, cmp_vals in [("C3 vs C0", c3_vals), ("C1 vs C0", c1_vals)]:
                if n_grp < 8:
                    diff = float(np.mean(cmp_vals - c0_vals))
                    rel_pct = diff / c0_mean * 100.0 if c0_mean != 0.0 else 0.0
                    rows_out.append(
                        {
                            "protocol": proto,
                            "group": grp_label,
                            "n_drugs": n_grp,
                            "comparison": comp_name,
                            "C0_rmse_mean": c0_mean,
                            "C1_rmse_mean": c1_mean,
                            "C3_rmse_mean": c3_mean,
                            "mean_diff": diff,
                            "rel_diff_pct": rel_pct,
                            "wilcoxon_p": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "note": "skipped (< 8 drugs)",
                        }
                    )
                else:
                    res = paired_comparison(
                        ref_vals=c0_vals,
                        cmp_vals=cmp_vals,
                        n_boot=n_boot,
                        boot_seed=boot_seed,
                    )
                    rows_out.append(
                        {
                            "protocol": proto,
                            "group": grp_label,
                            "n_drugs": n_grp,
                            "comparison": comp_name,
                            "C0_rmse_mean": c0_mean,
                            "C1_rmse_mean": c1_mean,
                            "C3_rmse_mean": c3_mean,
                            "mean_diff": res["mean_diff"],
                            "rel_diff_pct": res["rel_diff_pct"],
                            "wilcoxon_p": res["wilcoxon_p"],
                            "ci_low": res["ci_low"],
                            "ci_high": res["ci_high"],
                            "note": "tested",
                        }
                    )

    out_df = pd.DataFrame(rows_out)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    return out_df


def main() -> None:
    """CLI entry point for twin-stratified analysis."""
    parser = argparse.ArgumentParser(description="Twin-stratified per-drug analysis (PART 1).")
    parser.add_argument("--config", default="configs/config.yaml", help="Config YAML path.")
    parser.add_argument("--tag", default="matched", help="Results tag.")
    parser.add_argument("--out", default="results_audit/twin_stratified.csv", help="Output CSV path.")
    args = parser.parse_args()
    run_twin_analysis(config_path=args.config, tag=args.tag, out_csv=args.out)


if __name__ == "__main__":
    main()
