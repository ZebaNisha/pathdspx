"""Explainability, sensitivity, SHAP/IG, stability, and case studies (PART 2/3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit.Chem import MACCSkeys
from scipy import stats as scipy_stats

from src.io_blocks import load_config, load_table
from src.metrics import rmse
from src.models import BaselineFNN, PathDSPX
from src.splits import make_val_split
from src.train import _assemble_features

BLOCK_PREFIXES: dict[str, str] = {
    "dg": "TARGETnNEIGHBOR_",
    "exp": "EXP_",
    "mut": "MUT_",
    "cnv": "CNV_",
}


def strip_pathway_prefix(col_name: str) -> tuple[str, str]:
    """Return (block_name, pathway_name) by stripping known modality prefixes."""
    for block_name, prefix in BLOCK_PREFIXES.items():
        if col_name.startswith(prefix):
            return block_name, col_name[len(prefix) :]
    return "other", col_name


def scale_with_saved_stats(
    x_raw: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    std_eps: float,
    clip_val: float | None,
) -> np.ndarray:
    """Apply saved fit-row z-score scaler statistics and optional clipping."""
    low_std = std < float(std_eps)
    safe_std = np.where(low_std, 1.0, std)
    scaled = (x_raw - mean) / safe_std
    if np.any(low_std):
        scaled[:, low_std] = 0.0
    if clip_val is not None:
        scaled = np.clip(scaled, -float(clip_val), float(clip_val))
    return scaled.astype(np.float32)


def load_saved_model(
    ckpt_path: str | Path, device: torch.device | None = None
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a saved checkpoint from results_ex/models/ and rebuild the model."""
    dev = device or torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg_name = str(ckpt["config_name"])
    dims = {str(k): int(v) for k, v in ckpt["dims"].items()}
    model_cfg = dict(ckpt["model_cfg"])

    if cfg_name in ("C0", "C1", "C1a", "C1b"):
        model: torch.nn.Module = BaselineFNN(
            in_dim=sum(dims.values()),
            hidden=[int(h) for h in model_cfg["hidden"]],
            dropout=float(model_cfg["dropout"]),
        )
    elif cfg_name in ("C2", "C3"):
        model = PathDSPX(dims=dims, cfg=model_cfg)
    else:
        raise ValueError(f"Unsupported config in checkpoint: {cfg_name!r}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    model.eval()
    return model, ckpt


def _predict_numpy(
    model: torch.nn.Module, x_scaled: np.ndarray, batch_size: int = 8192
) -> np.ndarray:
    """Run batched inference on scaled numpy features."""
    dev = next(model.parameters()).device
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_scaled), batch_size):
            xb = torch.from_numpy(x_scaled[start : start + batch_size]).to(dev)
            preds.append(model(xb).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(preds, axis=0) if preds else np.empty(0, dtype=np.float64)


def permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_scaled: np.ndarray,
    y_true: np.ndarray,
    col_groups: dict[str, list[int]],
    n_repeats: int,
    rng: np.random.Generator,
) -> dict[str, tuple[float, float]]:
    """Compute joint-column permutation increase in RMSE for each feature group."""
    base_rmse = rmse(y_true, predict_fn(x_scaled))
    n_rows = int(x_scaled.shape[0])
    out: dict[str, tuple[float, float]] = {}

    for group_name, col_idx in col_groups.items():
        if not col_idx or n_rows <= 1:
            out[group_name] = (0.0, 0.0)
            continue
        deltas: list[float] = []
        x_perm = x_scaled.copy()
        idx_arr = np.asarray(col_idx, dtype=np.int64)
        for _ in range(int(n_repeats)):
            perm = rng.permutation(n_rows)
            x_perm[:, idx_arr] = x_scaled[perm][:, idx_arr]
            perm_rmse = rmse(y_true, predict_fn(x_perm))
            deltas.append(float(perm_rmse - base_rmse))
            x_perm[:, idx_arr] = x_scaled[:, idx_arr]
        arr = np.asarray(deltas, dtype=np.float64)
        out[group_name] = (float(np.mean(arr)), float(np.std(arr, ddof=0)))
    return out


def compute_shap_or_ig(
    model: torch.nn.Module,
    x_bg_scaled: np.ndarray,
    x_eval_scaled: np.ndarray,
    ig_steps: int = 50,
) -> tuple[np.ndarray, str]:
    """Compute feature attributions via shap.GradientExplainer, falling back to Integrated Gradients."""
    dev = next(model.parameters()).device
    model.eval()
    try:
        import shap  # type: ignore

        class _Out2D(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.inner(x).unsqueeze(-1)

        wrapped = _Out2D(model).to(dev)
        bg_t = torch.from_numpy(x_bg_scaled).to(dev)
        ev_t = torch.from_numpy(x_eval_scaled).to(dev)
        explainer = shap.GradientExplainer(wrapped, bg_t)
        vals = explainer.shap_values(ev_t)
        if isinstance(vals, list):
            vals = vals[0]
        arr = np.asarray(vals, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.shape == x_eval_scaled.shape:
            return arr, "shap.GradientExplainer"
    except Exception as exc:
        print(f"[WARN] shap.GradientExplainer failed ({exc}); using Integrated Gradients (50 steps).")

    # Integrated Gradients from zero baseline in scaled space
    x_t = torch.from_numpy(x_eval_scaled).to(dev)
    alphas = torch.linspace(0.0, 1.0, steps=int(ig_steps) + 1, device=dev)[1:]
    grad_sum = torch.zeros_like(x_t)
    for alpha in alphas:
        inp = (x_t * alpha).detach().requires_grad_(True)
        out = model(inp).sum()
        grad = torch.autograd.grad(out, inp)[0]
        grad_sum += grad.detach()
    ig = (x_t * (grad_sum / float(ig_steps))).detach().cpu().numpy().astype(np.float64)
    return ig, f"integrated_gradients_{ig_steps}_steps"


def _feature_names_and_blocks(
    config_name: str,
    blocks: dict[str, Any],
    drug_feats: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Return ordered feature names and block labels matching _assemble_features."""
    names: list[str] = []
    block_labels: list[str] = []

    for c in blocks["chem"]:
        names.append(str(c))
        block_labels.append("chem")
    if config_name in ("C1", "C3"):
        for c in drug_feats.columns:
            sc = str(c)
            names.append(sc)
            if sc.startswith("maccs_"):
                block_labels.append("maccs")
            elif sc.startswith("desc_"):
                block_labels.append("desc")
            else:
                block_labels.append("drug_other")
    for b in ("dg", "exp", "mut", "cnv"):
        for c in blocks[b]:
            names.append(str(c))
            block_labels.append(b)
    return names, block_labels


def _maccs_smarts_name(col_name: str) -> str:
    """Map maccs_k to RDKit MACCS SMARTS pattern string."""
    if not col_name.startswith("maccs_"):
        return col_name
    try:
        bit = int(col_name.split("_", 1)[1])
        pat = MACCSkeys.smartsPatts.get(bit)
        if pat is not None:
            return f"MACCS_{bit}: {pat[0]}"
    except Exception:
        pass
    return col_name


def compare_ex_vs_matched(
    ex_dir: Path, results_dir: Path
) -> pd.DataFrame:
    """Compare runs_ex.csv RMSE against stored runs_matched.csv (info only, tol=0.05)."""
    ex_csv = ex_dir / "runs_ex.csv"
    matched_csv = results_dir / "runs_matched.csv"
    if not ex_csv.is_file() or not matched_csv.is_file():
        print("not found: runs_ex.csv or runs_matched.csv for PART 2 comparison")
        return pd.DataFrame()

    ex_df = pd.read_csv(ex_csv)
    m_df = pd.read_csv(matched_csv)
    merged = ex_df.merge(
        m_df[["config", "protocol", "fold", "seed", "rmse"]],
        on=["config", "protocol", "fold", "seed"],
        suffixes=("_ex", "_matched"),
    )
    merged["abs_diff"] = (merged["rmse_ex"] - merged["rmse_matched"]).abs()
    merged["within_0.05"] = merged["abs_diff"] <= 0.05
    merged.to_csv(ex_dir / "runs_ex_vs_matched.csv", index=False)
    print(
        f"[PART 2] Compared {len(merged)} runs: max_abs_rmse_diff={merged['abs_diff'].max():.6f}, "
        f"mean_abs_diff={merged['abs_diff'].mean():.6f}, "
        f"within_0.05={int(merged['within_0.05'].sum())}/{len(merged)}"
    )
    return merged


def run_explainability(
    config_path: str | Path = "configs/config.yaml",
    ex_dir_path: str | Path = "results_ex",
) -> None:
    """Execute PART 2 comparison, E2-E8 explainability, and H4 verdict."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["data_raw"])
    proc_dir = Path(cfg["paths"]["processed"])
    results_dir = Path(cfg["paths"]["results"])
    ex_dir = Path(ex_dir_path)
    models_dir = ex_dir / "models"
    ex_dir.mkdir(parents=True, exist_ok=True)

    compare_ex_vs_matched(ex_dir, results_dir)

    df = load_table(raw_dir / "input.txt")
    blocks = json.loads((proc_dir / "blocks.json").read_text(encoding="utf-8"))
    drug_feats = pd.read_parquet(proc_dir / "drug_features.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")

    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    y_col = str(df.columns[-1])
    dpi = int(cfg["stats"]["fig_dpi"])

    targets = [
        ("C0", "s2", [11, 22, 33]),
        ("C3", "s2", [11, 22, 33]),
        ("C0", "s3", [11]),
        ("C3", "s3", [11]),
    ]

    block_rows: list[dict[str, Any]] = []
    pathway_rows: list[dict[str, Any]] = []
    drug_feat_rows: list[dict[str, Any]] = []
    shap_rows: list[dict[str, Any]] = []
    shap_perm_corr_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []

    rng_global = np.random.default_rng(0)

    for cfg_name, proto, seeds in targets:
        n_folds = int(cfg["folds"][proto])
        feat_names, block_labels = _feature_names_and_blocks(cfg_name, blocks, drug_feats)

        # Group indices by block
        block_idx_map: dict[str, list[int]] = {}
        for idx, bl in enumerate(block_labels):
            block_idx_map.setdefault(bl, []).append(idx)

        # Group indices by pathway (multi-block and single-block)
        pw_multi_map: dict[str, list[int]] = {}
        pw_single_map: dict[tuple[str, str], list[int]] = {}
        for idx, (fn, bl) in enumerate(zip(feat_names, block_labels)):
            if bl in ("dg", "exp", "mut", "cnv"):
                _, pw = strip_pathway_prefix(fn)
                pw_multi_map.setdefault(pw, []).append(idx)
                pw_single_map.setdefault((bl, pw), []).append(idx)

        drug_feat_idx_map: dict[str, list[int]] = {}
        if cfg_name == "C3" and proto == "s2":
            for idx, (fn, bl) in enumerate(zip(feat_names, block_labels)):
                if bl in ("desc", "maccs"):
                    drug_feat_idx_map[fn] = [idx]

        for seed in seeds:
            sub_splits = splits[(splits["protocol"] == proto) & (splits["seed"] == int(seed))]
            for fold in range(n_folds):
                ckpt_path = models_dir / f"{cfg_name}_{proto}_{seed}_f{fold}.pt"
                if not ckpt_path.is_file():
                    print(f"not found: {ckpt_path}")
                    continue

                model, ckpt = load_saved_model(ckpt_path)
                test_ids = np.sort(
                    sub_splits.loc[sub_splits["fold"] == fold, "row_id"].to_numpy(dtype=np.int64)
                )
                train_ids = np.sort(
                    sub_splits.loc[sub_splits["fold"] != fold, "row_id"].to_numpy(dtype=np.int64)
                )
                df_arg = drug_feats if cfg_name in ("C1", "C3") else None
                x_test_raw, _ = _assemble_features(
                    df, test_ids, blocks, drug_col, cell_col, y_col, cfg_name, df_arg
                )
                x_test = scale_with_saved_stats(
                    x_test_raw,
                    ckpt["scaler_mean"],
                    ckpt["scaler_std"],
                    ckpt["scaler_std_eps"],
                    ckpt["scaler_clip"],
                )
                y_test = df.iloc[test_ids][y_col].to_numpy(dtype=np.float64)
                pred_fn = lambda arr, m=model: _predict_numpy(m, arr)

                # E2 Block sensitivity (10 repeats)
                b_imp = permutation_importance(
                    pred_fn, x_test, y_test, block_idx_map, n_repeats=10, rng=rng_global
                )
                for b_name, (d_mean, d_std) in b_imp.items():
                    block_rows.append(
                        {
                            "config": cfg_name,
                            "protocol": proto,
                            "seed": seed,
                            "fold": fold,
                            "block": b_name,
                            "delta_rmse_mean": d_mean,
                            "delta_rmse_std": d_std,
                        }
                    )

                # E3 Pathway sensitivity (5 repeats, multi-block + one-block)
                pw_imp = permutation_importance(
                    pred_fn, x_test, y_test, pw_multi_map, n_repeats=5, rng=rng_global
                )
                for pw_name, (d_mean, d_std) in pw_imp.items():
                    pathway_rows.append(
                        {
                            "config": cfg_name,
                            "protocol": proto,
                            "seed": seed,
                            "fold": fold,
                            "scope": "multi_block",
                            "pathway": pw_name,
                            "delta_rmse_mean": d_mean,
                            "delta_rmse_std": d_std,
                        }
                    )
                pw_single_imp = permutation_importance(
                    pred_fn,
                    x_test,
                    y_test,
                    {f"{b}:{p}": idxs for (b, p), idxs in pw_single_map.items()},
                    n_repeats=5,
                    rng=rng_global,
                )
                for key_bp, (d_mean, d_std) in pw_single_imp.items():
                    b_n, pw_n = key_bp.split(":", 1)
                    pathway_rows.append(
                        {
                            "config": cfg_name,
                            "protocol": proto,
                            "seed": seed,
                            "fold": fold,
                            "scope": f"block_{b_n}",
                            "pathway": pw_n,
                            "delta_rmse_mean": d_mean,
                            "delta_rmse_std": d_std,
                        }
                    )

                # E4 Drug-feature sensitivity (C3, s2, 5 repeats)
                if drug_feat_idx_map:
                    df_imp = permutation_importance(
                        pred_fn, x_test, y_test, drug_feat_idx_map, n_repeats=5, rng=rng_global
                    )
                    for fn, (d_mean, d_std) in df_imp.items():
                        drug_feat_rows.append(
                            {
                                "seed": seed,
                                "fold": fold,
                                "feature": fn,
                                "delta_rmse_mean": d_mean,
                                "delta_rmse_std": d_std,
                            }
                        )

                # E5 SHAP / IG on fold 0, seed 11
                if fold == 0 and seed == 11:
                    fit_ids, _ = make_val_split(
                        df=df,
                        train_row_ids=train_ids,
                        protocol=proto,
                        seed=seed,
                        fold=fold,
                        val_fraction=float(cfg["val_fraction"]),
                        val_seed_multiplier=int(cfg["val_seed_multiplier"]),
                    )
                    rng_sh = np.random.default_rng(11)
                    bg_pick = rng_sh.choice(fit_ids, size=min(100, len(fit_ids)), replace=False)
                    ev_pick = rng_sh.choice(len(test_ids), size=min(500, len(test_ids)), replace=False)
                    x_bg_raw, _ = _assemble_features(
                        df, bg_pick, blocks, drug_col, cell_col, y_col, cfg_name, df_arg
                    )
                    x_bg = scale_with_saved_stats(
                        x_bg_raw,
                        ckpt["scaler_mean"],
                        ckpt["scaler_std"],
                        ckpt["scaler_std_eps"],
                        ckpt["scaler_clip"],
                    )
                    attr, method_used = compute_shap_or_ig(model, x_bg, x_test[ev_pick])
                    mean_abs = np.mean(np.abs(attr), axis=0)
                    mean_signed = np.mean(attr, axis=0)

                    pw_shap_sum: dict[str, float] = {}
                    for fn, bl, ma, ms in zip(feat_names, block_labels, mean_abs, mean_signed):
                        shap_rows.append(
                            {
                                "config": cfg_name,
                                "protocol": proto,
                                "method": method_used,
                                "feature": fn,
                                "block": bl,
                                "mean_abs_attr": float(ma),
                                "mean_signed_attr": float(ms),
                            }
                        )
                        if bl in ("dg", "exp", "mut", "cnv"):
                            _, pw = strip_pathway_prefix(fn)
                            pw_shap_sum[pw] = pw_shap_sum.get(pw, 0.0) + float(ma)

                    common_pws = sorted(set(pw_shap_sum.keys()) & set(pw_imp.keys()))
                    sp_val = float(
                        scipy_stats.spearmanr(
                            [pw_shap_sum[p] for p in common_pws],
                            [pw_imp[p][0] for p in common_pws],
                        ).statistic
                    )
                    shap_perm_corr_rows.append(
                        {
                            "config": cfg_name,
                            "protocol": proto,
                            "method": method_used,
                            "n_pathways": len(common_pws),
                            "spearman_attr_vs_perm": sp_val,
                        }
                    )

                # E7 Case studies (seed 11)
                if seed == 11 and proto == "s2":
                    te_drugs_sub = df.iloc[test_ids][drug_col].astype(str).to_numpy()
                    bet_targets = ["JQ1", "I-BET-762", "OTX015", "RVX-208"]
                    kw_list = ["ALK1", "ALK2", "WNT", "RETINOIC", "BMP"]
                    for bt in bet_targets:
                        mask = np.char.find(np.char.upper(te_drugs_sub.astype(str)), bt.upper()) >= 0
                        if not np.any(mask):
                            continue
                        n_bt_rows = int(np.sum(mask))
                        bt_imp = permutation_importance(
                            pred_fn, x_test[mask], y_test[mask], pw_multi_map, n_repeats=5, rng=rng_global
                        )
                        ranked = sorted(bt_imp.items(), key=lambda kv: kv[1][0], reverse=True)
                        rank_map = {pw: r + 1 for r, (pw, _) in enumerate(ranked)}
                        for pw, r_idx in rank_map.items():
                            if any(kw in pw.upper() for kw in kw_list):
                                case_rows.append(
                                    {
                                        "study": "BET_s2",
                                        "config": cfg_name,
                                        "entity": bt,
                                        "n_rows": n_bt_rows,
                                        "low_support": n_bt_rows < 10,
                                        "block_scope": "multi_block",
                                        "pathway": pw,
                                        "rank": r_idx,
                                        "total_pathways": len(ranked),
                                        "delta_rmse": bt_imp[pw][0],
                                    }
                                )

                if seed == 11 and proto == "s3":
                    te_cells_sub = df.iloc[test_ids][cell_col].astype(str).to_numpy()
                    mask_c = te_cells_sub == "SIDM00482"
                    if np.any(mask_c):
                        n_c_rows = int(np.sum(mask_c))
                        for bl_target, kw in [("cnv", "GLYPICAN"), ("exp", "SYNDECAN")]:
                            sub_map = {
                                pw: idxs
                                for (b_n, pw), idxs in pw_single_map.items()
                                if b_n == bl_target
                            }
                            c_imp = permutation_importance(
                                pred_fn, x_test[mask_c], y_test[mask_c], sub_map, n_repeats=5, rng=rng_global
                            )
                            ranked = sorted(c_imp.items(), key=lambda kv: kv[1][0], reverse=True)
                            for r_idx, (pw, (val, _)) in enumerate(ranked, start=1):
                                if kw in pw.upper():
                                    case_rows.append(
                                        {
                                            "study": "SIDM00482_s3",
                                            "config": cfg_name,
                                            "entity": "SIDM00482",
                                            "n_rows": n_c_rows,
                                            "low_support": n_c_rows < 10,
                                            "block_scope": f"block_{bl_target}",
                                            "pathway": pw,
                                            "rank": r_idx,
                                            "total_pathways": len(ranked),
                                            "delta_rmse": val,
                                        }
                                    )

    # Save E2 block sensitivity
    block_df = pd.DataFrame(block_rows)
    if not block_df.empty:
        block_agg = (
            block_df.groupby(["config", "protocol", "block"])["delta_rmse_mean"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .rename(columns={"mean": "delta_rmse_mean", "std": "delta_rmse_fold_std", "count": "n_runs"})
        )
        block_agg.to_csv(ex_dir / "block_sensitivity.csv", index=False)

    # Save E3 pathway sensitivity
    pw_df = pd.DataFrame(pathway_rows)
    top20_all: list[pd.DataFrame] = []
    if not pw_df.empty:
        pw_agg = (
            pw_df.groupby(["config", "protocol", "scope", "pathway"])["delta_rmse_mean"]
            .agg(["mean", "std"])
            .reset_index()
            .rename(columns={"mean": "delta_rmse_mean", "std": "delta_rmse_std"})
        )
        pw_agg.to_csv(ex_dir / "pathway_sensitivity.csv", index=False)
        for (c_n, p_n), grp in pw_agg[pw_agg["scope"] == "multi_block"].groupby(["config", "protocol"]):
            top20_all.append(grp.sort_values("delta_rmse_mean", ascending=False).head(20))
        if top20_all:
            pd.concat(top20_all, ignore_index=True).to_csv(
                ex_dir / "pathway_sensitivity_top20.csv", index=False
            )

    # Save E4 drug features top 15
    df_feat_df = pd.DataFrame(drug_feat_rows)
    if not df_feat_df.empty:
        df_agg = (
            df_feat_df.groupby("feature")["delta_rmse_mean"]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("mean", ascending=False)
            .head(15)
        )
        df_agg["readable_name"] = [
            _maccs_smarts_name(f) if f.startswith("maccs_") else f.replace("desc_", "", 1)
            for f in df_agg["feature"]
        ]
        df_agg.to_csv(ex_dir / "drug_feature_top15.csv", index=False)

    # Save E5 SHAP/IG
    if shap_rows:
        pd.DataFrame(shap_rows).to_csv(ex_dir / "shap_features.csv", index=False)
    if shap_perm_corr_rows:
        pd.DataFrame(shap_perm_corr_rows).to_csv(ex_dir / "shap_vs_perm.csv", index=False)

    # E6 Stability on s2
    stab_rows: list[dict[str, Any]] = []
    c0_vs_c3_spearman = float("nan")
    if not pw_df.empty:
        s2_multi = pw_df[(pw_df["protocol"] == "s2") & (pw_df["scope"] == "multi_block")]
        for c_n in ("C0", "C3"):
            sub_c = s2_multi[s2_multi["config"] == c_n]
            by_seed = {
                int(s): grp.groupby("pathway")["delta_rmse_mean"].mean()
                for s, grp in sub_c.groupby("seed")
            }
            seed_list = sorted(by_seed.keys())
            for i in range(len(seed_list)):
                for j in range(i + 1, len(seed_list)):
                    s_a, s_b = seed_list[i], seed_list[j]
                    ser_a, ser_b = by_seed[s_a], by_seed[s_b]
                    top_a = set(ser_a.sort_values(ascending=False).head(20).index)
                    top_b = set(ser_b.sort_values(ascending=False).head(20).index)
                    jacc = len(top_a & top_b) / float(len(top_a | top_b)) if (top_a | top_b) else 0.0
                    common = sorted(set(ser_a.index) & set(ser_b.index))
                    sp = float(scipy_stats.spearmanr(ser_a.loc[common], ser_b.loc[common]).statistic)
                    stab_rows.append(
                        {
                            "comparison": f"{c_n}_seed{s_a}_vs_seed{s_b}",
                            "top20_jaccard": jacc,
                            "spearman": sp,
                        }
                    )
        c0_mean_pw = s2_multi[s2_multi["config"] == "C0"].groupby("pathway")["delta_rmse_mean"].mean()
        c3_mean_pw = s2_multi[s2_multi["config"] == "C3"].groupby("pathway")["delta_rmse_mean"].mean()
        common_c = sorted(set(c0_mean_pw.index) & set(c3_mean_pw.index))
        if common_c:
            c0_vs_c3_spearman = float(
                scipy_stats.spearmanr(c0_mean_pw.loc[common_c], c3_mean_pw.loc[common_c]).statistic
            )
            stab_rows.append(
                {
                    "comparison": "C0_vs_C3_s2_mean",
                    "top20_jaccard": np.nan,
                    "spearman": c0_vs_c3_spearman,
                }
            )
        pd.DataFrame(stab_rows).to_csv(ex_dir / "stability.csv", index=False)

    # E7 Case studies check for missing names
    all_drugs_upper = {str(d).upper() for d in df[drug_col].unique()}
    for bt in ("JQ1", "I-BET-762", "OTX015", "RVX-208"):
        if not any(bt.upper() in d for d in all_drugs_upper):
            print(f"not found: drug {bt}")
    if "SIDM00482" not in set(df[cell_col].astype(str).unique()):
        print("not found: cell SIDM00482")
    case_df = pd.DataFrame(case_rows)
    case_df.to_csv(ex_dir / "case_studies.csv", index=False)

    # E8 Figures (300 dpi, no titles inside images)
    if not block_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, proto in zip(axes, ("s2", "s3")):
            sub = block_agg[block_agg["protocol"] == proto]
            blocks_ord = sorted(sub["block"].unique())
            x = np.arange(len(blocks_ord))
            w = 0.35
            c0_y = [float(sub[(sub["config"] == "C0") & (sub["block"] == b)]["delta_rmse_mean"].sum()) for b in blocks_ord]
            c3_y = [float(sub[(sub["config"] == "C3") & (sub["block"] == b)]["delta_rmse_mean"].sum()) for b in blocks_ord]
            ax.bar(x - w / 2, c0_y, width=w, label="C0")
            ax.bar(x + w / 2, c3_y, width=w, label="C3")
            ax.set_xticks(x)
            ax.set_xticklabels(blocks_ord, rotation=30, ha="right")
            ax.set_ylabel("Mean delta RMSE")
            ax.set_xlabel(proto)
            ax.legend()
        fig.tight_layout()
        fig.savefig(ex_dir / "fig_block_sensitivity.png", dpi=dpi)
        plt.close(fig)

    if not pw_df.empty:
        c3_top20 = pw_agg[
            (pw_agg["config"] == "C3") & (pw_agg["protocol"] == "s2") & (pw_agg["scope"] == "multi_block")
        ].sort_values("delta_rmse_mean", ascending=False).head(20)
        if not c3_top20.empty:
            single_s2_c3 = pw_agg[
                (pw_agg["config"] == "C3") & (pw_agg["protocol"] == "s2") & (pw_agg["scope"].str.startswith("block_"))
            ]
            dom_blocks: list[str] = []
            for pw in c3_top20["pathway"]:
                s_rows = single_s2_c3[single_s2_c3["pathway"] == pw]
                dom = s_rows.sort_values("delta_rmse_mean", ascending=False).iloc[0]["scope"].replace("block_", "") if not s_rows.empty else "dg"
                dom_blocks.append(dom)
            color_map = {"dg": "#1f77b4", "exp": "#2ca02c", "mut": "#ff7f0e", "cnv": "#d62728"}
            colors = [color_map.get(b, "#7f7f7f") for b in dom_blocks]
            fig, ax = plt.subplots(figsize=(8, 6))
            y_pos = np.arange(len(c3_top20))
            ax.barh(y_pos, c3_top20["delta_rmse_mean"].to_numpy(), color=colors)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(c3_top20["pathway"].tolist(), fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel("Mean delta RMSE (C3, s2)")
            fig.tight_layout()
            fig.savefig(ex_dir / "fig_pathway_top20.png", dpi=dpi)
            plt.close(fig)

    if not df_feat_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        y_pos = np.arange(len(df_agg))
        ax.barh(y_pos, df_agg["mean"].to_numpy())
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_agg["readable_name"].tolist(), fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Mean delta RMSE (C3, s2)")
        fig.tight_layout()
        fig.savefig(ex_dir / "fig_drug_feat_top15.png", dpi=dpi)
        plt.close(fig)

    # H4 verdict
    alk1_top10_bets: set[str] = set()
    if not case_df.empty:
        alk_hits = case_df[
            (case_df["study"] == "BET_s2")
            & (case_df["pathway"].str.upper().str.contains("ALK1"))
            & (case_df["rank"] <= 10)
        ]
        alk1_top10_bets = set(alk_hits["entity"].astype(str).unique())

    h4_met = (not np.isnan(c0_vs_c3_spearman) and c0_vs_c3_spearman >= 0.5) and (
        len(alk1_top10_bets) >= 2
    )
    h4_status = "met" if h4_met else "not met"
    print(
        f"[H4 VERDICT] {h4_status} | C0_vs_C3_s2_spearman={c0_vs_c3_spearman:.4f} (thr>=0.5), "
        f"BET_drugs_with_ALK1_in_top10={len(alk1_top10_bets)} ({sorted(alk1_top10_bets)}, thr>=2)"
    )

    summary_lines = [
        "# PathDSP-X Explainability Summary",
        "",
        "## Caveats",
        "- All attributions are associations, not causal effects.",
        "- DG-Net features are constant within a drug.",
        "- Permutation and SHAP importances are unreliable for correlated features.",
        "",
        "## H4 Verdict",
        f"- Status: **{h4_status}**",
        f"- Spearman(C0 vs C3 pathway importances on s2): `{c0_vs_c3_spearman:.4f}` (threshold `>= 0.5`)",
        f"- BET inhibitors with ALK1 pathway in top 10: `{len(alk1_top10_bets)}` ({sorted(alk1_top10_bets)}, threshold `>= 2`)",
    ]
    (ex_dir / "ex_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def main() -> None:
    """CLI entry point for PART 3 explainability suite."""
    parser = argparse.ArgumentParser(description="Run PathDSP-X explainability (PART 3).")
    parser.add_argument("--config", default="configs/config.yaml", help="Config YAML path.")
    parser.add_argument("--ex-dir", default="results_ex", help="Explainability output directory.")
    args = parser.parse_args()
    run_explainability(config_path=args.config, ex_dir_path=args.ex_dir)


if __name__ == "__main__":
    main()
