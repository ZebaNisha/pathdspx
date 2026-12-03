"""Statistical evaluation, trivial baselines, tables, and figures for PathDSP-X (S8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from src.io_blocks import load_config, load_table
from src.metrics import mae, pearson, per_group_metrics, r2, rmse, spearman

MODEL_CONFIGS = ("C0", "C1", "C1a", "C1b", "C2", "C3")
TRIVIAL_PROTOCOLS: dict[str, tuple[str, ...]] = {
    "s1": ("B_global", "B_drug", "B_ridge"),
    "s2": ("B_global", "B_cell"),
    "s3": ("B_global", "B_drug"),
    "s4": ("B_global", "B_cell"),
}
PROTOCOL_ORDER = ("s1", "s2", "s3", "s4")
PROTOCOL_LABELS = {
    "s1": "s1 (Random 10-fold)",
    "s2": "s2 (Drug-blind 5-fold)",
    "s3": "s3 (Cell-blind 5-fold)",
    "s4": "s4 (Scaffold-blind 5-fold)",
}
PREDS_COLUMNS = ["drug", "cell", "fold", "y_true", "y_pred"]


def _pred_filename(config_name: str, protocol: str, seed: int, tag: str | None) -> str:
    """Return standardized prediction parquet filename."""
    if tag:
        return f"{config_name}_{protocol}_{int(seed)}_{tag}.parquet"
    return f"{config_name}_{protocol}_{int(seed)}.parquet"


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni correction to a list of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_comparison(
    ref_vals: np.ndarray,
    cmp_vals: np.ndarray,
    n_boot: int = 2000,
    boot_seed: int = 0,
) -> dict[str, float]:
    """Compute paired Wilcoxon signed-rank p-value and bootstrap 95% CI of (cmp - ref).

    Args:
        ref_vals: Reference model values (e.g. ``C0`` per-drug RMSE).
        cmp_vals: Comparison model values (e.g. ``C3`` per-drug RMSE).
        n_boot: Number of bootstrap resamples.
        boot_seed: Seed for ``numpy.random.default_rng``.

    Returns:
        Dictionary with ``n_units``, ``mean_ref``, ``mean_cmp``, ``mean_diff``,
        ``rel_diff_pct``, ``wilcoxon_p``, ``ci_low``, ``ci_high``.
    """
    ref = np.asarray(ref_vals, dtype=np.float64).reshape(-1)
    cmp_arr = np.asarray(cmp_vals, dtype=np.float64).reshape(-1)
    if ref.shape != cmp_arr.shape or ref.size == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {ref.shape} vs {cmp_arr.shape}")

    diff = cmp_arr - ref
    mean_ref = float(np.mean(ref))
    mean_cmp = float(np.mean(cmp_arr))
    mean_diff = float(np.mean(diff))
    rel_diff_pct = (mean_diff / mean_ref * 100.0) if mean_ref != 0.0 else 0.0

    if np.allclose(diff, 0.0, atol=1e-15):
        return {
            "n_units": int(ref.size),
            "mean_ref": mean_ref,
            "mean_cmp": mean_cmp,
            "mean_diff": 0.0,
            "rel_diff_pct": 0.0,
            "wilcoxon_p": 1.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
        }

    w_res = scipy_stats.wilcoxon(cmp_arr, ref, alternative="two-sided")
    wilcoxon_p = float(w_res.pvalue)

    rng = np.random.default_rng(int(boot_seed))
    n = diff.size
    boot_idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diff[boot_idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_units": int(n),
        "mean_ref": mean_ref,
        "mean_cmp": mean_cmp,
        "mean_diff": mean_diff,
        "rel_diff_pct": float(rel_diff_pct),
        "wilcoxon_p": wilcoxon_p,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def generate_trivial_baselines(
    df: pd.DataFrame,
    splits_df: pd.DataFrame,
    cfg: dict[str, Any],
    preds_dir: Path,
    tag: str | None,
) -> pd.DataFrame:
    """Fit trivial baselines on training rows per fold and save prediction parquets."""
    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    y_col = str(df.columns[-1])

    drugs_all = df[drug_col].astype(str).to_numpy()
    cells_all = df[cell_col].astype(str).to_numpy()
    y_all = df[y_col].to_numpy(dtype=np.float64)

    seeds = [int(s) for s in cfg["seeds"]]
    ridge_alpha = float(cfg["stats"]["ridge_alpha"])
    preds_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []

    for protocol, baseline_names in TRIVIAL_PROTOCOLS.items():
        n_folds = int(cfg["folds"][protocol])
        for seed in seeds:
            sub = splits_df[
                (splits_df["protocol"] == protocol) & (splits_df["seed"] == seed)
            ]
            pred_buffers: dict[str, list[pd.DataFrame]] = {b: [] for b in baseline_names}

            for fold in range(n_folds):
                test_ids = np.sort(
                    sub.loc[sub["fold"] == fold, "row_id"].to_numpy(dtype=np.int64)
                )
                train_ids = np.sort(
                    sub.loc[sub["fold"] != fold, "row_id"].to_numpy(dtype=np.int64)
                )
                y_train = y_all[train_ids]
                y_test = y_all[test_ids]
                d_train = drugs_all[train_ids]
                c_train = cells_all[train_ids]
                d_test = drugs_all[test_ids]
                c_test = cells_all[test_ids]

                global_mean = float(np.mean(y_train))
                preds_by_model: dict[str, np.ndarray] = {}

                if "B_global" in baseline_names:
                    preds_by_model["B_global"] = np.full_like(y_test, global_mean)

                if "B_drug" in baseline_names:
                    train_d = pd.Series(y_train).groupby(d_train).mean().to_dict()
                    preds_by_model["B_drug"] = np.array(
                        [train_d.get(d, global_mean) for d in d_test], dtype=np.float64
                    )

                if "B_cell" in baseline_names:
                    train_c = pd.Series(y_train).groupby(c_train).mean().to_dict()
                    preds_by_model["B_cell"] = np.array(
                        [train_c.get(c, global_mean) for c in c_test], dtype=np.float64
                    )

                if "B_ridge" in baseline_names:
                    enc = OneHotEncoder(handle_unknown="ignore")
                    x_tr = enc.fit_transform(np.column_stack([d_train, c_train]))
                    x_te = enc.transform(np.column_stack([d_test, c_test]))
                    reg = Ridge(alpha=ridge_alpha)
                    reg.fit(x_tr, y_train)
                    preds_by_model["B_ridge"] = reg.predict(x_te).astype(np.float64)

                for b_name, y_pred in preds_by_model.items():
                    pred_buffers[b_name].append(
                        pd.DataFrame(
                            {
                                "drug": d_test,
                                "cell": c_test,
                                "fold": int(fold),
                                "y_true": y_test,
                                "y_pred": y_pred,
                            },
                            columns=PREDS_COLUMNS,
                        )
                    )
                    run_rows.append(
                        {
                            "config": b_name,
                            "protocol": protocol,
                            "fold": int(fold),
                            "seed": int(seed),
                            "n_train": int(len(train_ids)),
                            "n_test": int(len(test_ids)),
                            "mae": mae(y_test, y_pred),
                            "rmse": rmse(y_test, y_pred),
                            "r2": r2(y_test, y_pred),
                            "pearson": pearson(y_test, y_pred),
                            "spearman": spearman(y_test, y_pred),
                        }
                    )

            for b_name, parts in pred_buffers.items():
                out_df = pd.concat(parts, ignore_index=True)
                out_path = preds_dir / _pred_filename(b_name, protocol, seed, tag)
                out_df.to_parquet(out_path, index=False)

    return pd.DataFrame(run_rows)


def _load_preds_for_config(
    preds_dir: Path,
    config_name: str,
    protocol: str,
    seeds: list[int],
    tag: str | None,
) -> pd.DataFrame:
    """Load and concatenate prediction parquets across requested seeds."""
    parts: list[pd.DataFrame] = []
    for seed in seeds:
        path = preds_dir / _pred_filename(config_name, protocol, seed, tag)
        if path.is_file():
            df = pd.read_parquet(path)
            df["seed"] = int(seed)
            parts.append(df)
    if not parts:
        return pd.DataFrame(columns=PREDS_COLUMNS + ["seed"])
    return pd.concat(parts, ignore_index=True)


def build_table_main(
    runs_df: pd.DataFrame,
    preds_dir: Path,
    cfg: dict[str, Any],
    tag: str | None,
    authors_runs_df: pd.DataFrame | None = None,
    authors_tag: str | None = None,
) -> pd.DataFrame:
    """Aggregate per-fold metrics and pooled RMSE per (protocol, config)."""
    seeds = [int(s) for s in cfg["seeds"]]
    all_runs = [runs_df.copy()]
    if authors_runs_df is not None and not authors_runs_df.empty:
        auth = authors_runs_df.copy()
        auth["config"] = "C0-authors"
        all_runs.append(auth)
    combined = pd.concat(all_runs, ignore_index=True)

    rows: list[dict[str, Any]] = []
    config_order = list(MODEL_CONFIGS) + ["C0-authors", "B_global", "B_drug", "B_cell", "B_ridge"]

    for protocol in PROTOCOL_ORDER:
        proto_df = combined[combined["protocol"] == protocol]
        if proto_df.empty:
            continue
        present_configs = [c for c in config_order if c in set(proto_df["config"])]
        for config_name in present_configs:
            sub = proto_df[proto_df["config"] == config_name]
            is_auth = config_name == "C0-authors"
            cfg_key = "C0" if is_auth else config_name
            cfg_tag = authors_tag if is_auth else tag
            cfg_seeds = sorted(sub["seed"].astype(int).unique().tolist())

            pred_df = _load_preds_for_config(preds_dir, cfg_key, protocol, cfg_seeds, cfg_tag)
            if not pred_df.empty:
                rmse_pooled = rmse(pred_df["y_true"], pred_df["y_pred"])
                seed_rmses = [
                    rmse(s_df["y_true"], s_df["y_pred"])
                    for _, s_df in pred_df.groupby("seed")
                ]
                rmse_seed_mean = float(np.mean(seed_rmses))
                rmse_seed_std = float(np.std(seed_rmses, ddof=1)) if len(seed_rmses) > 1 else 0.0
            else:
                rmse_pooled = float("nan")
                rmse_seed_mean = float("nan")
                rmse_seed_std = float("nan")

            rows.append(
                {
                    "protocol": protocol,
                    "config": config_name,
                    "n_runs": int(len(sub)),
                    "mae_mean": float(sub["mae"].mean()),
                    "mae_std": float(sub["mae"].std(ddof=1)) if len(sub) > 1 else 0.0,
                    "rmse_mean": float(sub["rmse"].mean()),
                    "rmse_std": float(sub["rmse"].std(ddof=1)) if len(sub) > 1 else 0.0,
                    "rmse_pooled": float(rmse_pooled),
                    "rmse_per_seed_mean": rmse_seed_mean,
                    "rmse_per_seed_std": rmse_seed_std,
                    "r2_mean": float(sub["r2"].mean()),
                    "r2_std": float(sub["r2"].std(ddof=1)) if len(sub) > 1 else 0.0,
                    "pearson_mean": float(sub["pearson"].mean()),
                    "pearson_std": float(sub["pearson"].std(ddof=1)) if len(sub) > 1 else 0.0,
                    "spearman_mean": float(sub["spearman"].mean()),
                    "spearman_std": float(sub["spearman"].std(ddof=1)) if len(sub) > 1 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _seed_averaged_group_metrics(
    preds_dir: Path,
    config_name: str,
    protocol: str,
    seeds: list[int],
    group_col: str,
    min_rows: int,
    tag: str | None,
    allowed_folds: set[int] | None = None,
) -> pd.DataFrame:
    """Compute per-group RMSE and Spearman averaged across seeds."""
    seed_tables: list[pd.DataFrame] = []
    for seed in seeds:
        path = preds_dir / _pred_filename(config_name, protocol, seed, tag)
        if not path.is_file():
            continue
        df = pd.read_parquet(path)
        if allowed_folds is not None:
            df = df[df["fold"].isin(allowed_folds)]
        if df.empty:
            continue
        gm = per_group_metrics(df, group_col=group_col, min_rows=min_rows)
        gm["seed"] = int(seed)
        seed_tables.append(gm)

    if not seed_tables:
        return pd.DataFrame(columns=["group", "n", "rmse", "spearman"])

    all_gm = pd.concat(seed_tables, ignore_index=True)
    return (
        all_gm.groupby("group", as_index=False)
        .agg(n=("n", "mean"), rmse=("rmse", "mean"), spearman=("spearman", "mean"))
        .sort_values("group")
        .reset_index(drop=True)
    )


def build_per_group_table(
    preds_dir: Path,
    protocol: str,
    group_col: str,
    configs: list[str],
    cfg: dict[str, Any],
    tag: str | None,
) -> pd.DataFrame:
    """Build wide per-drug (s2) or per-cell (s3) table across all configs."""
    seeds = [int(s) for s in cfg["seeds"]]
    min_rows = int(cfg["stats"]["min_group_rows"])

    merged: pd.DataFrame | None = None
    for config_name in configs:
        gm = _seed_averaged_group_metrics(
            preds_dir=preds_dir,
            config_name=config_name,
            protocol=protocol,
            seeds=seeds,
            group_col=group_col,
            min_rows=min_rows,
            tag=tag,
        )
        if gm.empty:
            continue
        renamed = gm.rename(
            columns={
                "n": "n_rows",
                "rmse": f"{config_name}_rmse",
                "spearman": f"{config_name}_spearman",
            }
        )
        if merged is None:
            merged = renamed
        else:
            merged = merged.merge(
                renamed[["group", f"{config_name}_rmse", f"{config_name}_spearman"]],
                on="group",
                how="outer",
            )
    if merged is None:
        return pd.DataFrame(columns=["group", "n_rows"])
    return merged.sort_values("group").reset_index(drop=True)


def build_table_stats(
    runs_df: pd.DataFrame,
    preds_dir: Path,
    cfg: dict[str, Any],
    tag: str | None,
    authors_runs_df: pd.DataFrame | None = None,
    authors_tag: str | None = None,
) -> pd.DataFrame:
    """Compute all paired Wilcoxon + bootstrap CI tests and Holm correction."""
    seeds = [int(s) for s in cfg["seeds"]]
    n_boot = int(cfg["stats"]["bootstrap_resamples"])
    boot_seed = int(cfg["stats"]["bootstrap_seed"])
    min_rows = int(cfg["stats"]["min_group_rows"])

    comparisons = [
        ("C3", "C0"),
        ("C1", "C0"),
        ("C2", "C0"),
        ("C3", "C1"),
        ("C1a", "C0"),
        ("C1b", "C0"),
        ("C1a", "C1"),
        ("C1b", "C1"),
    ]
    primary_holm_keys = {
        ("C3 vs C0", "s1"),
        ("C3 vs C0", "s2"),
        ("C3 vs C0", "s3"),
        ("C1 vs C0", "s2"),
    }

    rows: list[dict[str, Any]] = []

    for cmp_cfg, ref_cfg in comparisons:
        label = f"{cmp_cfg} vs {ref_cfg}"

        # s1: paired on 10 fold RMSEs averaged over seeds
        s1_sub = runs_df[runs_df["protocol"] == "s1"]
        ref_folds = s1_sub[s1_sub["config"] == ref_cfg].groupby("fold")["rmse"].mean()
        cmp_folds = s1_sub[s1_sub["config"] == cmp_cfg].groupby("fold")["rmse"].mean()
        common_folds = ref_folds.index.intersection(cmp_folds.index)
        if not common_folds.empty:
            res_s1 = paired_comparison(
                ref_folds.loc[common_folds].to_numpy(),
                cmp_folds.loc[common_folds].to_numpy(),
                n_boot=n_boot,
                boot_seed=boot_seed,
            )
            rows.append({"comparison": label, "protocol": "s1", "unit": "fold", **res_s1})

        # s2 (drugs), s3 (cells), s4 (drugs / scaffold-blind)
        for proto, group_col, unit_name in (
            ("s2", "drug", "drug"),
            ("s3", "cell", "cell"),
            ("s4", "drug", "drug"),
        ):
            gm_ref = _seed_averaged_group_metrics(
                preds_dir, ref_cfg, proto, seeds, group_col, min_rows, tag
            )
            gm_cmp = _seed_averaged_group_metrics(
                preds_dir, cmp_cfg, proto, seeds, group_col, min_rows, tag
            )
            if gm_ref.empty or gm_cmp.empty:
                continue
            joined = gm_ref.merge(gm_cmp, on="group", suffixes=("_ref", "_cmp"))
            if joined.empty:
                continue
            res = paired_comparison(
                joined["rmse_ref"].to_numpy(),
                joined["rmse_cmp"].to_numpy(),
                n_boot=n_boot,
                boot_seed=boot_seed,
            )
            rows.append({"comparison": label, "protocol": proto, "unit": unit_name, **res})

    # C3 vs C0-authors (seed 11 only, overlapping folds present in authors_runs_df)
    if authors_runs_df is not None and not authors_runs_df.empty:
        auth_seed = int(authors_runs_df["seed"].iloc[0])
        for proto in ("s1", "s2", "s3"):
            auth_proto = authors_runs_df[authors_runs_df["protocol"] == proto]
            if auth_proto.empty:
                continue
            shared_folds = sorted(auth_proto["fold"].astype(int).unique().tolist())
            if proto == "s1":
                ref_f = auth_proto.set_index("fold")["rmse"].loc[shared_folds]
                c3_s1 = runs_df[
                    (runs_df["config"] == "C3")
                    & (runs_df["protocol"] == "s1")
                    & (runs_df["seed"] == auth_seed)
                ].set_index("fold")["rmse"].loc[shared_folds]
                res_a = paired_comparison(
                    ref_f.to_numpy(), c3_s1.to_numpy(), n_boot=n_boot, boot_seed=boot_seed
                )
                rows.append(
                    {
                        "comparison": f"C3 vs C0-authors (seed {auth_seed})",
                        "protocol": proto,
                        "unit": "fold",
                        **res_a,
                    }
                )
            else:
                group_col = "drug" if proto == "s2" else "cell"
                gm_ref = _seed_averaged_group_metrics(
                    preds_dir,
                    "C0",
                    proto,
                    [auth_seed],
                    group_col,
                    min_rows,
                    authors_tag,
                    allowed_folds=set(shared_folds),
                )
                gm_cmp = _seed_averaged_group_metrics(
                    preds_dir,
                    "C3",
                    proto,
                    [auth_seed],
                    group_col,
                    min_rows,
                    tag,
                    allowed_folds=set(shared_folds),
                )
                joined = gm_ref.merge(gm_cmp, on="group", suffixes=("_ref", "_cmp"))
                res_a = paired_comparison(
                    joined["rmse_ref"].to_numpy(),
                    joined["rmse_cmp"].to_numpy(),
                    n_boot=n_boot,
                    boot_seed=boot_seed,
                )
                rows.append(
                    {
                        "comparison": f"C3 vs C0-authors (seed {auth_seed})",
                        "protocol": proto,
                        "unit": group_col,
                        **res_a,
                    }
                )

    stats_df = pd.DataFrame(rows)
    stats_df["is_primary_holm"] = [
        (row.comparison, row.protocol) in primary_holm_keys
        for row in stats_df.itertuples(index=False)
    ]
    stats_df["holm_p"] = np.nan
    primary_mask = stats_df["is_primary_holm"].to_numpy()
    if np.any(primary_mask):
        raw_p = stats_df.loc[primary_mask, "wilcoxon_p"].astype(float).tolist()
        stats_df.loc[primary_mask, "holm_p"] = holm_bonferroni(raw_p)

    return stats_df


def format_verdict(stats_df: pd.DataFrame, cfg: dict[str, Any]) -> str:
    """Evaluate H1-H3 and secondary C1 vs C0 against fixed pre-registered thresholds."""
    s_cfg = cfg["stats"]
    h1_thresh = float(s_cfg["h1_rel_threshold_pct"])
    h2_thresh = float(s_cfg["h2_rel_threshold_pct"])
    h3_max_diff = float(s_cfg["h3_abs_diff_max"])

    def _get_row(comp: str, proto: str) -> pd.Series:
        sub = stats_df[(stats_df["comparison"] == comp) & (stats_df["protocol"] == proto)]
        if sub.empty:
            raise ValueError(f"Missing row in table_stats for ({comp}, {proto}).")
        return sub.iloc[0]

    r_h1 = _get_row("C3 vs C0", "s2")
    h1_red = -float(r_h1["rel_diff_pct"])
    h1_met = (h1_red >= h1_thresh) and (float(r_h1["ci_high"]) < 0.0)

    r_h2 = _get_row("C3 vs C0", "s3")
    h2_red = -float(r_h2["rel_diff_pct"])
    h2_met = (h2_red >= h2_thresh) and (float(r_h2["ci_high"]) < 0.0)

    r_h3 = _get_row("C3 vs C0", "s1")
    h3_diff = float(r_h3["mean_diff"])
    h3_met = h3_diff <= h3_max_diff

    r_sec = _get_row("C1 vs C0", "s2")
    sec_red = -float(r_sec["rel_diff_pct"])
    sec_met = (sec_red >= h1_thresh) and (float(r_sec["ci_high"]) < 0.0)

    lines = [
        "=== Pre-registered Hypothesis Verdict ===",
        (
            f"H1 (s2 C3 vs C0, >= {h1_thresh:.1f}% rel reduction & 95% CI < 0): "
            f"{'met' if h1_met else 'not met'} | "
            f"C0={r_h1['mean_ref']:.4f}, C3={r_h1['mean_cmp']:.4f}, "
            f"diff={r_h1['mean_diff']:+.4f} ({r_h1['rel_diff_pct']:+.2f}%), "
            f"95% CI=[{r_h1['ci_low']:+.4f}, {r_h1['ci_high']:+.4f}], "
            f"p={r_h1['wilcoxon_p']:.3e}, holm_p={r_h1['holm_p']:.3e}"
        ),
        (
            f"H2 (s3 C3 vs C0, >= {h2_thresh:.1f}% rel reduction & 95% CI < 0): "
            f"{'met' if h2_met else 'not met'} | "
            f"C0={r_h2['mean_ref']:.4f}, C3={r_h2['mean_cmp']:.4f}, "
            f"diff={r_h2['mean_diff']:+.4f} ({r_h2['rel_diff_pct']:+.2f}%), "
            f"95% CI=[{r_h2['ci_low']:+.4f}, {r_h2['ci_high']:+.4f}], "
            f"p={r_h2['wilcoxon_p']:.3e}, holm_p={r_h2['holm_p']:.3e}"
        ),
        (
            f"H3 (s1 C3 vs C0, C3 - C0 <= {h3_max_diff:.2f}): "
            f"{'met' if h3_met else 'not met'} | "
            f"C0={r_h3['mean_ref']:.4f}, C3={r_h3['mean_cmp']:.4f}, "
            f"diff={h3_diff:+.4f} ({r_h3['rel_diff_pct']:+.2f}%), "
            f"95% CI=[{r_h3['ci_low']:+.4f}, {r_h3['ci_high']:+.4f}], "
            f"p={r_h3['wilcoxon_p']:.3e}, holm_p={r_h3['holm_p']:.3e}"
        ),
        (
            f"Secondary (s2 C1 vs C0, >= {h1_thresh:.1f}% rel reduction & 95% CI < 0): "
            f"{'met' if sec_met else 'not met'} | "
            f"C0={r_sec['mean_ref']:.4f}, C1={r_sec['mean_cmp']:.4f}, "
            f"diff={r_sec['mean_diff']:+.4f} ({r_sec['rel_diff_pct']:+.2f}%), "
            f"95% CI=[{r_sec['ci_low']:+.4f}, {r_sec['ci_high']:+.4f}], "
            f"p={r_sec['wilcoxon_p']:.3e}, holm_p={r_sec['holm_p']:.3e}"
        ),
    ]
    return "\n".join(lines) + "\n"


def generate_figures(
    table_main: pd.DataFrame,
    table_perdrug: pd.DataFrame,
    runs_df: pd.DataFrame,
    baseline_runs_df: pd.DataFrame,
    preds_dir: Path,
    figures_dir: Path,
    cfg: dict[str, Any],
    tag: str | None,
) -> list[Path]:
    """Generate all four 300-dpi figures with no titles inside the images."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(cfg["stats"]["fig_dpi"])
    seeds = [int(s) for s in cfg["seeds"]]
    plt.rcParams.update({"font.size": 10})

    saved: list[Path] = []

    # 1. fig_ablation.png: grouped bars of mean RMSE across protocols with std error bars
    all_configs = ["C0", "C1", "C1a", "C1b", "C2", "C3", "B_ridge", "B_drug", "B_cell", "B_global"]
    protocols = [p for p in PROTOCOL_ORDER if p in set(table_main["protocol"])]
    cmap = plt.get_cmap("tab10")
    color_map = {cfg_name: cmap(i % 10) for i, cfg_name in enumerate(all_configs)}

    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    present_global = [c for c in all_configs if c in set(table_main["config"])]
    bar_width = 0.82 / max(len(present_global), 1)
    used_labels: set[str] = set()

    for p_idx, proto in enumerate(protocols):
        sub_p = table_main[table_main["protocol"] == proto]
        proto_cfgs = [c for c in present_global if c in set(sub_p["config"])]
        n_bars = len(proto_cfgs)
        for j, config_name in enumerate(proto_cfgs):
            row = sub_p[sub_p["config"] == config_name].iloc[0]
            pos = p_idx + (j - (n_bars - 1) / 2.0) * bar_width
            label = config_name if config_name not in used_labels else None
            if label:
                used_labels.add(config_name)
            ax.bar(
                pos,
                float(row["rmse_mean"]),
                width=bar_width * 0.92,
                yerr=float(row["rmse_std"]),
                capsize=2.5,
                color=color_map[config_name],
                label=label,
            )

    ax.set_xticks(np.arange(len(protocols)))
    ax.set_xticklabels([PROTOCOL_LABELS[p] for p in protocols])
    ax.set_ylabel("RMSE (-log10 IC50 units)")
    ax.set_xlabel("Evaluation Protocol")
    ax.legend(ncol=4, frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p1 = figures_dir / "fig_ablation.png"
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    saved.append(p1)

    # 2. fig_perdrug_scatter.png: per-drug RMSE C0 (x) vs C3 (y) on s2
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    valid_pd = table_perdrug.dropna(subset=["C0_rmse", "C3_rmse"])
    x_vals = valid_pd["C0_rmse"].to_numpy(dtype=np.float64)
    y_vals = valid_pd["C3_rmse"].to_numpy(dtype=np.float64)
    lim_min = float(min(x_vals.min(), y_vals.min())) * 0.95
    lim_max = float(max(x_vals.max(), y_vals.max())) * 1.05
    ax.scatter(x_vals, y_vals, alpha=0.75, s=28, edgecolors="none")
    ax.plot([lim_min, lim_max], [lim_min, lim_max], linestyle="--", color="black", linewidth=1.0)
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel("C0 Per-Drug RMSE (-log10 IC50)")
    ax.set_ylabel("C3 Per-Drug RMSE (-log10 IC50)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p2 = figures_dir / "fig_perdrug_scatter.png"
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    saved.append(p2)

    # 3. fig_error_hist.png: residual histogram C0 vs C3 (s2)
    pred_c0 = _load_preds_for_config(preds_dir, "C0", "s2", seeds, tag)
    pred_c3 = _load_preds_for_config(preds_dir, "C3", "s2", seeds, tag)
    res_c0 = (pred_c0["y_pred"] - pred_c0["y_true"]).to_numpy(dtype=np.float64)
    res_c3 = (pred_c3["y_pred"] - pred_c3["y_true"]).to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bins = np.linspace(-4.0, 4.0, 65)
    ax.hist(res_c0, bins=bins, density=True, alpha=0.5, label="C0")
    ax.hist(res_c3, bins=bins, density=True, alpha=0.5, label="C3")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Prediction Residual (y_pred - y_true, -log10 IC50)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p3 = figures_dir / "fig_error_hist.png"
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    saved.append(p3)

    # 4. fig_seed_stability.png: RMSE per seed for each config and protocol
    combined_runs = pd.concat([runs_df, baseline_runs_df], ignore_index=True)
    seed_summary = (
        combined_runs.groupby(["protocol", "config", "seed"], as_index=False)["rmse"].mean()
    )
    fig, axes = plt.subplots(1, len(protocols), figsize=(4.2 * len(protocols), 4.2), sharex=True)
    if len(protocols) == 1:
        axes = [axes]
    for ax_i, proto in zip(axes, protocols):
        sub_p = seed_summary[seed_summary["protocol"] == proto]
        for config_name in [c for c in MODEL_CONFIGS if c in set(sub_p["config"])]:
            sub_c = sub_p[sub_p["config"] == config_name].sort_values("seed")
            ax_i.plot(sub_c["seed"], sub_c["rmse"], marker="o", linewidth=1.6, label=config_name)
        ax_i.set_xticks(seeds)
        ax_i.set_xlabel(f"Seed ({proto})")
        if proto == "s1":
            ax_i.set_ylabel("Mean Fold RMSE (-log10 IC50)")
        ax_i.grid(alpha=0.25)
        ax_i.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p4 = figures_dir / "fig_seed_stability.png"
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    saved.append(p4)

    return saved


def run_s4_similarity_analysis(
    df: pd.DataFrame,
    splits_df: pd.DataFrame,
    preds_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    cfg: dict[str, Any],
    tag: str | None,
) -> pd.DataFrame:
    """Compute s4 max Tanimoto similarity to train drugs, save s4_similarity.csv and figure."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    from src.splits import load_smiles_map

    proc_dir = Path(cfg["paths"]["processed"])
    smiles_map = load_smiles_map(proc_dir / "smiles_cache.csv")

    s_cfg = cfg["stats"]
    radius = int(s_cfg["sim_morgan_radius"])
    n_bits = int(s_cfg["sim_morgan_nbits"])
    bins = [float(b) for b in s_cfg["sim_bins"]]
    bin_labels = [str(lbl) for lbl in s_cfg["sim_bin_labels"]]
    dpi = int(s_cfg["fig_dpi"])
    seeds = [int(s) for s in cfg["seeds"]]
    n_folds = int(cfg["folds"]["s4"])

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    drug_col = str(df.columns[0])
    s4_splits = splits_df[splits_df["protocol"] == "s4"]
    all_s4_drugs = sorted(df.iloc[s4_splits["row_id"].unique()][drug_col].astype(str).unique())

    fps: dict[str, Any] = {}
    for d in all_s4_drugs:
        smi = smiles_map.get(d, "")
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None:
            fps[d] = gen.GetFingerprint(mol)

    # Load s4 predictions per config & seed
    s4_preds: dict[tuple[str, int], pd.DataFrame] = {}
    avail_configs: list[str] = []
    for cfg_name in ("C0", "C1", "C1a", "C1b", "C2", "C3"):
        found_any = False
        for seed in seeds:
            p = preds_dir / _pred_filename(cfg_name, "s4", seed, tag)
            if p.is_file():
                s4_preds[(cfg_name, seed)] = pd.read_parquet(p)
                found_any = True
        if found_any:
            avail_configs.append(cfg_name)

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        sub_s = s4_splits[s4_splits["seed"] == seed]
        for fold in range(n_folds):
            test_ids = sub_s.loc[sub_s["fold"] == fold, "row_id"].to_numpy(dtype=np.int64)
            train_ids = sub_s.loc[sub_s["fold"] != fold, "row_id"].to_numpy(dtype=np.int64)
            test_drugs = sorted(df.iloc[test_ids][drug_col].astype(str).unique().tolist())
            train_drugs = [
                d for d in sorted(df.iloc[train_ids][drug_col].astype(str).unique().tolist())
                if d in fps
            ]
            train_fps = [fps[d] for d in train_drugs]

            for d in test_drugs:
                if d not in fps or not train_fps:
                    max_sim = float("nan")
                else:
                    sims = DataStructs.BulkTanimotoSimilarity(fps[d], train_fps)
                    max_sim = float(max(sims))

                row_rec: dict[str, Any] = {
                    "seed": int(seed),
                    "fold": int(fold),
                    "drug": d,
                    "max_tanimoto": max_sim,
                }
                n_test_rows = 0
                for cfg_name in avail_configs:
                    pdf = s4_preds.get((cfg_name, seed))
                    if pdf is None:
                        row_rec[f"{cfg_name}_rmse"] = float("nan")
                        continue
                    d_sub = pdf[(pdf["fold"] == fold) & (pdf["drug"] == d)]
                    if d_sub.empty:
                        row_rec[f"{cfg_name}_rmse"] = float("nan")
                    else:
                        n_test_rows = int(len(d_sub))
                        row_rec[f"{cfg_name}_rmse"] = rmse(d_sub["y_true"], d_sub["y_pred"])
                row_rec["n_test_rows"] = n_test_rows
                rows.append(row_rec)

    sim_df = pd.DataFrame(rows)
    sim_df["sim_bin"] = pd.cut(
        sim_df["max_tanimoto"],
        bins=bins,
        labels=bin_labels,
        include_lowest=True,
        right=False,
    )
    sim_df.to_csv(tables_dir / "s4_similarity.csv", index=False)

    # Seed-averaged per-drug similarity and RMSE for summary + figure
    agg_cols: dict[str, str] = {"max_tanimoto": "mean", "n_test_rows": "mean"}
    for cfg_name in avail_configs:
        agg_cols[f"{cfg_name}_rmse"] = "mean"
    drug_avg = sim_df.groupby("drug", as_index=False).agg(agg_cols)
    drug_avg["sim_bin"] = pd.cut(
        drug_avg["max_tanimoto"],
        bins=bins,
        labels=bin_labels,
        include_lowest=True,
        right=False,
    )

    bin_rows: list[dict[str, Any]] = []
    for lbl in bin_labels:
        b_sub = drug_avg[drug_avg["sim_bin"] == lbl]
        rec: dict[str, Any] = {"sim_bin": lbl, "n_drugs": int(len(b_sub))}
        for cfg_name in avail_configs:
            col = f"{cfg_name}_rmse"
            vals = b_sub[col].dropna()
            rec[f"{cfg_name}_rmse_mean"] = float(vals.mean()) if not vals.empty else float("nan")
            rec[f"{cfg_name}_rmse_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        bin_rows.append(rec)
    bins_df = pd.DataFrame(bin_rows)
    bins_df.to_csv(tables_dir / "s4_similarity_bins.csv", index=False)

    # Plot C0 vs C3 (and C1 if present) per-drug RMSE across similarity bins
    plot_configs = [c for c in ("C0", "C1", "C3") if c in avail_configs]
    if plot_configs:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        x = np.arange(len(bin_labels))
        width = 0.72 / len(plot_configs)
        for idx, cfg_name in enumerate(plot_configs):
            means = [
                float(bins_df.loc[bins_df["sim_bin"] == lbl, f"{cfg_name}_rmse_mean"].iloc[0])
                for lbl in bin_labels
            ]
            stds = [
                float(bins_df.loc[bins_df["sim_bin"] == lbl, f"{cfg_name}_rmse_std"].iloc[0])
                for lbl in bin_labels
            ]
            offsets = x + (idx - (len(plot_configs) - 1) / 2.0) * width
            ax.bar(offsets, np.nan_to_num(means, nan=0.0), width=width * 0.9, yerr=stds, capsize=3, label=cfg_name)

        counts = [
            int(bins_df.loc[bins_df["sim_bin"] == lbl, "n_drugs"].iloc[0])
            for lbl in bin_labels
        ]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lbl}\n(n={n})" for lbl, n in zip(bin_labels, counts)])
        ax.set_xlabel("Max Tanimoto Similarity to Training Drugs (Morgan r=3, 2048 bits)")
        ax.set_ylabel("Per-Drug RMSE (-log10 IC50)")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures_dir / "fig_s4_similarity.png", dpi=dpi)
        plt.close(fig)

    print("\n=== S4 Similarity Bins (seed-averaged per drug) ===")
    print(bins_df.to_string(index=False))
    return sim_df


def make_report(
    tag: str | None = "matched",
    authors_tag: str | None = None,
    config_path: str | Path = "configs/config.yaml",
) -> str:
    """Run full S8/SC reporting pipeline and write tables, figures, and verdict."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["data_raw"])
    proc_dir = Path(cfg["paths"]["processed"])
    results_dir = Path(cfg["paths"]["results"])
    preds_dir = results_dir / "preds"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)

    runs_file = results_dir / (f"runs_{tag}.csv" if tag else "runs.csv")
    if not runs_file.is_file():
        raise FileNotFoundError(f"Runs CSV not found: {runs_file}")
    runs_df = pd.read_csv(runs_file)

    authors_runs_df: pd.DataFrame | None = None
    if authors_tag:
        auth_file = results_dir / f"runs_{authors_tag}.csv"
        if not auth_file.is_file():
            raise FileNotFoundError(f"Authors runs CSV not found: {auth_file}")
        authors_runs_df = pd.read_csv(auth_file)

    df = load_table(raw_dir / "input.txt")
    splits_df = pd.read_parquet(proc_dir / "splits.parquet")

    baseline_runs_df = generate_trivial_baselines(
        df=df,
        splits_df=splits_df,
        cfg=cfg,
        preds_dir=preds_dir,
        tag=tag,
    )

    combined_runs = pd.concat([runs_df, baseline_runs_df], ignore_index=True)
    table_main = build_table_main(
        runs_df=combined_runs,
        preds_dir=preds_dir,
        cfg=cfg,
        tag=tag,
        authors_runs_df=authors_runs_df,
        authors_tag=authors_tag,
    )
    table_main.to_csv(tables_dir / "table_main.csv", index=False)

    s2_configs = [c for c in ("C0", "C1", "C1a", "C1b", "C2", "C3", "B_global", "B_cell")]
    table_perdrug = build_per_group_table(
        preds_dir=preds_dir,
        protocol="s2",
        group_col="drug",
        configs=s2_configs,
        cfg=cfg,
        tag=tag,
    )
    table_perdrug.to_csv(tables_dir / "table_perdrug.csv", index=False)

    s3_configs = [c for c in ("C0", "C1", "C2", "C3", "B_global", "B_drug")]
    table_percell = build_per_group_table(
        preds_dir=preds_dir,
        protocol="s3",
        group_col="cell",
        configs=s3_configs,
        cfg=cfg,
        tag=tag,
    )
    table_percell.to_csv(tables_dir / "table_percell.csv", index=False)

    if "s4" in set(runs_df["protocol"]):
        s4_configs = [c for c in ("C0", "C1", "C1a", "C1b", "C2", "C3", "B_global", "B_cell")]
        table_perdrug_s4 = build_per_group_table(
            preds_dir=preds_dir,
            protocol="s4",
            group_col="drug",
            configs=s4_configs,
            cfg=cfg,
            tag=tag,
        )
        table_perdrug_s4.to_csv(tables_dir / "table_perdrug_s4.csv", index=False)
        run_s4_similarity_analysis(
            df=df,
            splits_df=splits_df,
            preds_dir=preds_dir,
            tables_dir=tables_dir,
            figures_dir=figures_dir,
            cfg=cfg,
            tag=tag,
        )

    table_stats = build_table_stats(
        runs_df=runs_df,
        preds_dir=preds_dir,
        cfg=cfg,
        tag=tag,
        authors_runs_df=authors_runs_df,
        authors_tag=authors_tag,
    )
    table_stats.to_csv(tables_dir / "table_stats.csv", index=False)

    generate_figures(
        table_main=table_main,
        table_perdrug=table_perdrug,
        runs_df=runs_df,
        baseline_runs_df=baseline_runs_df,
        preds_dir=preds_dir,
        figures_dir=figures_dir,
        cfg=cfg,
        tag=tag,
    )

    verdict_text = format_verdict(table_stats, cfg)
    (tables_dir / "verdict.txt").write_text(verdict_text, encoding="utf-8")
    print(verdict_text, end="")
    return verdict_text
