"""Single-fold training and evaluation pipeline for PathDSP-X."""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.io_blocks import load_config, load_table
from src.metrics import mae, pearson, r2, rmse, spearman
from src.models import BaselineFNN, PathDSPX
from src.splits import make_val_split

RUNS_COLUMNS = [
    "config",
    "protocol",
    "fold",
    "seed",
    "n_train",
    "n_test",
    "mae",
    "rmse",
    "r2",
    "pearson",
    "spearman",
    "epochs",
    "seconds",
    "sec_per_epoch",
]
PREDS_COLUMNS = ["drug", "cell", "fold", "y_true", "y_pred"]
CELL_AND_DG_BLOCKS = ("dg", "exp", "mut", "cnv")
IMPLEMENTED_CONFIGS = ("C0", "C1", "C1a", "C1b", "C2", "C3")


def set_global_seed(seed: int) -> None:
    """Set random, numpy, and torch RNG seeds for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fit_and_apply_scaler(
    x_fit: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    std_eps: float,
    clip_val: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit z-score scaler on fit rows only, zero constant columns, and optionally clip."""
    mean = x_fit.mean(axis=0)
    std = x_fit.std(axis=0, ddof=0)
    low_std = std < std_eps
    safe_std = np.where(low_std, 1.0, std)

    def _transform(arr: np.ndarray) -> np.ndarray:
        scaled = (arr - mean) / safe_std
        if np.any(low_std):
            scaled[:, low_std] = 0.0
        if clip_val is not None:
            scaled = np.clip(scaled, -clip_val, clip_val)
        return scaled.astype(np.float32)

    return _transform(x_fit), _transform(x_val), _transform(x_test)


def _assemble_features(
    df: pd.DataFrame,
    row_ids: np.ndarray,
    blocks: dict[str, Any],
    drug_col: str,
    cell_col: str,
    y_col: str,
    config_name: str,
    drug_features: pd.DataFrame | None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Assemble feature matrix ordered [drug | dg | exp | mut | cnv] and return modality dims."""
    forbidden = {drug_col, cell_col, y_col}
    chem_cols: list[str] = list(blocks["chem"])
    other_cols: list[str] = []
    for block_name in CELL_AND_DG_BLOCKS:
        other_cols.extend(blocks[block_name])

    if any(col in forbidden for col in chem_cols + other_cols):
        raise ValueError("Forbidden id or target column found in block feature columns.")

    sub = df.iloc[row_ids]
    x_chem = sub[chem_cols].to_numpy(dtype=np.float64)
    x_other = sub[other_cols].to_numpy(dtype=np.float64)

    if config_name in ("C0", "C2"):
        x_drug_block = x_chem
    elif config_name in ("C1", "C1a", "C1b", "C3"):
        if drug_features is None:
            raise ValueError(f"drug_features table is required for config {config_name}.")
        if any(str(col) in forbidden for col in drug_features.columns):
            raise ValueError("Forbidden id or target column found in drug_features.")
        drugs = sub[drug_col].astype(str).tolist()
        missing_drugs = set(drugs) - set(drug_features.index.astype(str))
        if missing_drugs:
            raise ValueError(f"Drugs missing from drug_features: {sorted(missing_drugs)[:10]}")
        if config_name == "C1a":
            extra_cols = [c for c in drug_features.columns if str(c).startswith("maccs_")]
            if not extra_cols:
                raise ValueError("No maccs_ columns found in drug_features for C1a.")
            x_drug_extra = drug_features.loc[drugs, extra_cols].to_numpy(dtype=np.float64)
        elif config_name == "C1b":
            extra_cols = [c for c in drug_features.columns if str(c).startswith("desc_")]
            if not extra_cols:
                raise ValueError("No desc_ columns found in drug_features for C1b.")
            x_drug_extra = drug_features.loc[drugs, extra_cols].to_numpy(dtype=np.float64)
        else:
            x_drug_extra = drug_features.loc[drugs].to_numpy(dtype=np.float64)
        x_drug_block = np.hstack([x_chem, x_drug_extra])
    else:
        raise ValueError(f"Unsupported config_name: {config_name!r}")

    # Exact column order required by PathDSPX: [drug | dg | exp | mut | cnv]
    x_full = np.hstack([x_drug_block, x_other])
    if not bool(np.all(np.isfinite(x_full))):
        raise ValueError(f"Non-finite (NaN/inf) values detected in features for {config_name}.")

    dims = {
        "drug": int(x_drug_block.shape[1]),
        "dg": int(len(blocks["dg"])),
        "exp": int(len(blocks["exp"])),
        "mut": int(len(blocks["mut"])),
        "cnv": int(len(blocks["cnv"])),
    }
    return x_full, dims


def _predict_tensor_chunks(
    model: nn.Module,
    x_tensor: torch.Tensor,
    eval_batch_size: int,
) -> torch.Tensor:
    """Run model inference in large chunks directly on device tensors."""
    model.eval()
    preds: list[torch.Tensor] = []
    bs = max(int(eval_batch_size), 1)
    n_rows = int(x_tensor.shape[0])
    with torch.no_grad():
        for start in range(0, n_rows, bs):
            preds.append(model(x_tensor[start : start + bs]))
    return torch.cat(preds, dim=0)


def _load_default_tables(cfg: dict[str, Any], need_drug_feats: bool) -> dict[str, Any]:
    """Load dataset tables referenced by config paths."""
    raw_dir = Path(cfg["paths"]["data_raw"])
    proc_dir = Path(cfg["paths"]["processed"])
    tables: dict[str, Any] = {
        "df": load_table(raw_dir / "input.txt"),
        "blocks": json.loads((proc_dir / "blocks.json").read_text(encoding="utf-8")),
        "splits": pd.read_parquet(proc_dir / "splits.parquet"),
    }
    if need_drug_feats:
        tables["drug_features"] = pd.read_parquet(proc_dir / "drug_features.parquet")
    scaf_path = proc_dir / "drug_scaffolds.json"
    if scaf_path.is_file():
        tables["drug_scaffolds"] = json.loads(scaf_path.read_text(encoding="utf-8"))
    return tables


def _append_run_row(runs_path: Path, row_dict: dict[str, Any]) -> None:
    """Append exactly one run summary row to runs CSV."""
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not runs_path.is_file()) or (
        not runs_path.read_text(encoding="utf-8").strip()
    )
    row_df = pd.DataFrame([row_dict], columns=RUNS_COLUMNS)
    mode = "w" if write_header else "a"
    row_df.to_csv(runs_path, mode=mode, header=write_header, index=False)


def _save_fold_predictions(preds_path: Path, pred_df: pd.DataFrame, fold: int) -> None:
    """Create or extend per-run test prediction parquet file."""
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    if preds_path.is_file() and preds_path.stat().st_size > 0:
        existing = pd.read_parquet(preds_path)
        existing = existing[existing["fold"] != int(fold)]
        combined = pd.concat([existing, pred_df], ignore_index=True)
    else:
        combined = pred_df
    combined[PREDS_COLUMNS].to_parquet(preds_path, index=False)


def _build_model_and_loss(
    config_name: str,
    dims: dict[str, int],
    cfg: dict[str, Any],
) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Instantiate model, criterion, and active hyperparameter dict by config name."""
    if config_name in ("C0", "C1", "C1a", "C1b"):
        model_cfg = cfg["baseline"]
        in_dim = sum(dims.values())
        model: nn.Module = BaselineFNN(
            in_dim=in_dim,
            hidden=[int(h) for h in model_cfg["hidden"]],
            dropout=float(model_cfg["dropout"]),
        )
        loss_name = str(model_cfg["loss"]).lower()
        if loss_name == "mse":
            criterion: nn.Module = nn.MSELoss()
        elif loss_name == "huber":
            criterion = nn.HuberLoss(delta=float(model_cfg.get("huber_delta", 1.0)))
        else:
            raise ValueError(f"Unsupported baseline loss: {loss_name!r}")
        return model, criterion, model_cfg

    if config_name in ("C2", "C3"):
        model_cfg = cfg["x_model"]
        model = PathDSPX(dims=dims, cfg=model_cfg)
        loss_name = str(model_cfg["loss"]).lower()
        if loss_name == "huber":
            criterion = nn.HuberLoss(delta=float(model_cfg["huber_delta"]))
        elif loss_name == "mse":
            criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported x_model loss: {loss_name!r}")
        return model, criterion, model_cfg

    raise ValueError(f"Unknown config name: {config_name!r}")


def train_one(
    config_name: str,
    protocol: str,
    fold: int,
    seed: int,
    tables: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
    tag: str | None = None,
    save_models: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train and evaluate a single (config, protocol, fold, seed) experiment run.

    Args:
        config_name: Model configuration name (``'C0'``, ``'C1'``, ``'C2'``, ``'C3'``).
        protocol: CV protocol (``'s1'``, ``'s2'``, or ``'s3'``).
        fold: Test fold index.
        seed: Random seed.
        tables: Optional preloaded dict containing ``df``, ``blocks``, ``splits``,
            and optionally ``drug_features``.
        cfg: Optional loaded configuration dictionary.
        tag: Optional tag suffix for separating benchmark runs (e.g. ``runs_{tag}.csv``).

    Returns:
        Tuple ``(metrics_dict, pred_df)``.
    """
    if config_name not in IMPLEMENTED_CONFIGS:
        raise ValueError(f"Unknown config name: {config_name!r}")

    if cfg is None:
        cfg = load_config("configs/config.yaml")

    set_global_seed(int(seed))
    print(f"[seed={int(seed)}] Starting {config_name} | protocol={protocol} | fold={fold}")

    need_drug_feats = config_name in ("C1", "C1a", "C1b", "C3")
    if tables is None:
        tables = _load_default_tables(cfg, need_drug_feats=need_drug_feats)

    df: pd.DataFrame = tables["df"]
    blocks: dict[str, Any] = tables["blocks"]
    splits_df: pd.DataFrame = tables["splits"]
    drug_features: pd.DataFrame | None = tables.get("drug_features")

    drug_col = str(df.columns[0])
    cell_col = str(df.columns[1])
    y_col = str(df.columns[-1])

    sub_splits = splits_df[
        (splits_df["protocol"] == protocol) & (splits_df["seed"] == int(seed))
    ]
    if sub_splits.empty:
        raise ValueError(f"No splits found for protocol={protocol!r}, seed={seed}.")

    test_row_ids = np.sort(
        sub_splits.loc[sub_splits["fold"] == int(fold), "row_id"].to_numpy(dtype=np.int64)
    )
    train_row_ids = np.sort(
        sub_splits.loc[sub_splits["fold"] != int(fold), "row_id"].to_numpy(dtype=np.int64)
    )
    if test_row_ids.size == 0 or train_row_ids.size == 0:
        raise ValueError(
            f"Empty split for protocol={protocol}, fold={fold}, seed={seed}: "
            f"n_train={train_row_ids.size}, n_test={test_row_ids.size}"
        )

    fit_row_ids, val_row_ids = make_val_split(
        df=df,
        train_row_ids=train_row_ids,
        protocol=protocol,
        seed=int(seed),
        fold=int(fold),
        val_fraction=float(cfg["val_fraction"]),
        val_seed_multiplier=int(cfg["val_seed_multiplier"]),
        drug_scaffolds=tables.get("drug_scaffolds"),
    )

    x_fit_raw, dims = _assemble_features(
        df, fit_row_ids, blocks, drug_col, cell_col, y_col, config_name, drug_features
    )
    x_val_raw, _ = _assemble_features(
        df, val_row_ids, blocks, drug_col, cell_col, y_col, config_name, drug_features
    )
    x_test_raw, _ = _assemble_features(
        df, test_row_ids, blocks, drug_col, cell_col, y_col, config_name, drug_features
    )

    raw_clip = cfg["scaler_clip"]
    clip_val = None if raw_clip is None else float(raw_clip)
    x_fit, x_val, x_test = fit_and_apply_scaler(
        x_fit_raw,
        x_val_raw,
        x_test_raw,
        std_eps=float(cfg["scaler_std_eps"]),
        clip_val=clip_val,
    )

    y_fit = df.iloc[fit_row_ids][y_col].to_numpy(dtype=np.float32)
    y_val = df.iloc[val_row_ids][y_col].to_numpy(dtype=np.float32)
    y_test = df.iloc[test_row_ids][y_col].to_numpy(dtype=np.float64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, criterion, model_cfg = _build_model_and_loss(config_name, dims, cfg)
    model = model.to(device)

    batch_size = int(model_cfg["batch"])
    eval_batch_size = int(cfg["eval_batch_size"])
    lr = float(model_cfg["lr"])
    weight_decay = float(model_cfg["weight_decay"])
    max_epochs = int(model_cfg["max_epochs"])
    patience = int(model_cfg["patience"])

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Place tensors on device once to avoid per-epoch transfers and DataLoader overhead
    x_fit_t = torch.from_numpy(x_fit).to(device)
    y_fit_t = torch.from_numpy(y_fit).to(device)
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    x_test_t = torch.from_numpy(x_test).to(device)

    n_fit = int(x_fit_t.shape[0])
    dl_gen = torch.Generator().manual_seed(int(seed))

    t0 = time.perf_counter()
    best_val_rmse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    epochs_run = 0

    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        perm = torch.randperm(n_fit, generator=dl_gen).to(device)
        for start in range(0, n_fit, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            pred = model(x_fit_t[idx])
            loss = criterion(pred, y_fit_t[idx])
            loss.backward()
            optimizer.step()

        val_pred_t = _predict_tensor_chunks(model, x_val_t, eval_batch_size=eval_batch_size)
        val_rmse_score = float(torch.sqrt(torch.mean((val_pred_t - y_val_t) ** 2)).item())
        if val_rmse_score < best_val_rmse:
            best_val_rmse = val_rmse_score
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    test_pred_t = _predict_tensor_chunks(model, x_test_t, eval_batch_size=eval_batch_size)
    test_pred = test_pred_t.detach().cpu().numpy().astype(np.float64)
    elapsed = float(time.perf_counter() - t0)
    sec_per_epoch = float(elapsed / epochs_run) if epochs_run > 0 else 0.0

    metrics_dict: dict[str, Any] = {
        "config": config_name,
        "protocol": protocol,
        "fold": int(fold),
        "seed": int(seed),
        "n_train": int(len(train_row_ids)),
        "n_test": int(len(test_row_ids)),
        "mae": mae(y_test, test_pred),
        "rmse": rmse(y_test, test_pred),
        "r2": r2(y_test, test_pred),
        "pearson": pearson(y_test, test_pred),
        "spearman": spearman(y_test, test_pred),
        "epochs": int(epochs_run),
        "seconds": round(elapsed, 3),
        "sec_per_epoch": round(sec_per_epoch, 4),
    }

    test_sub = df.iloc[test_row_ids]
    pred_df = pd.DataFrame(
        {
            "drug": test_sub[drug_col].astype(str).to_numpy(),
            "cell": test_sub[cell_col].astype(str).to_numpy(),
            "fold": int(fold),
            "y_true": y_test.astype(np.float64),
            "y_pred": test_pred.astype(np.float64),
        },
        columns=PREDS_COLUMNS,
    )

    results_dir = Path("results_ex") if (save_models and tag == "ex") else Path(cfg["paths"]["results"])
    runs_filename = f"runs_{tag}.csv" if tag else "runs.csv"
    pred_filename = (
        f"{config_name}_{protocol}_{int(seed)}_{tag}.parquet"
        if tag
        else f"{config_name}_{protocol}_{int(seed)}.parquet"
    )
    _append_run_row(results_dir / runs_filename, metrics_dict)
    _save_fold_predictions(
        results_dir / "preds" / pred_filename,
        pred_df,
        fold=int(fold),
    )

    if save_models:
        models_dir = Path("results_ex") / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        ckpt = {
            "config_name": config_name,
            "protocol": protocol,
            "fold": int(fold),
            "seed": int(seed),
            "dims": dims,
            "model_state_dict": cpu_state,
            "scaler_mean": x_fit_raw.mean(axis=0).astype(np.float64),
            "scaler_std": x_fit_raw.std(axis=0, ddof=0).astype(np.float64),
            "scaler_std_eps": float(cfg["scaler_std_eps"]),
            "scaler_clip": clip_val,
            "model_cfg": model_cfg,
        }
        torch.save(
            ckpt,
            models_dir / f"{config_name}_{protocol}_{int(seed)}_f{int(fold)}.pt",
        )

    return metrics_dict, pred_df
