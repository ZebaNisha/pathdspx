"""Experiment orchestration runner for PathDSP-X."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.io_blocks import load_config, load_table
from src.train import IMPLEMENTED_CONFIGS, train_one


def _load_completed_runs(runs_path: Path) -> set[tuple[str, str, int, int]]:
    """Read already-completed (config, protocol, fold, seed) keys from runs CSV."""
    if not runs_path.is_file() or not runs_path.read_text(encoding="utf-8").strip():
        return set()
    df = pd.read_csv(runs_path)
    if df.empty:
        return set()
    return {
        (str(row.config), str(row.protocol), int(row.fold), int(row.seed))
        for row in df.itertuples(index=False)
    }


def run_experiments(
    configs: list[str],
    protocols: list[str],
    seeds: list[int],
    folds: list[int] | None = None,
    max_epochs: int | None = None,
    batch: int | None = None,
    lr: float | None = None,
    patience: int | None = None,
    tag: str | None = None,
    config_path: str | Path = "configs/config.yaml",
    save_models: bool = False,
) -> None:
    """Loop over requested experiments, skipping completed runs."""
    for config_name in configs:
        if config_name not in IMPLEMENTED_CONFIGS:
            raise ValueError(f"Unknown config name: {config_name!r}")

    cfg = copy.deepcopy(load_config(config_path))
    for section in ("baseline", "x_model"):
        if max_epochs is not None:
            cfg[section]["max_epochs"] = int(max_epochs)
        if batch is not None:
            cfg[section]["batch"] = int(batch)
        if lr is not None:
            cfg[section]["lr"] = float(lr)
        if patience is not None:
            cfg[section]["patience"] = int(patience)

    for protocol in protocols:
        if protocol not in cfg["folds"]:
            raise ValueError(f"Unknown protocol {protocol!r}; expected one of {list(cfg['folds'])}")

    raw_dir = Path(cfg["paths"]["data_raw"])
    proc_dir = Path(cfg["paths"]["processed"])
    results_dir = Path("results_ex") if (save_models and tag == "ex") else Path(cfg["paths"]["results"])

    need_drug_feats = any(c in ("C1", "C1a", "C1b", "C3") for c in configs)
    tables: dict[str, Any] = {
        "df": load_table(raw_dir / "input.txt"),
        "blocks": json.loads((proc_dir / "blocks.json").read_text(encoding="utf-8")),
        "splits": pd.read_parquet(proc_dir / "splits.parquet"),
    }
    if need_drug_feats:
        tables["drug_features"] = pd.read_parquet(proc_dir / "drug_features.parquet")
    scaf_path = proc_dir / "drug_scaffolds.json"
    if "s4" in protocols and scaf_path.is_file():
        tables["drug_scaffolds"] = json.loads(scaf_path.read_text(encoding="utf-8"))

    runs_filename = f"runs_{tag}.csv" if tag else "runs.csv"
    completed = _load_completed_runs(results_dir / runs_filename)

    for config_name in configs:
        for protocol in protocols:
            n_folds = int(cfg["folds"][protocol])
            target_folds = list(range(n_folds)) if not folds else [int(f) for f in folds]
            for f_idx in target_folds:
                if f_idx < 0 or f_idx >= n_folds:
                    raise ValueError(
                        f"Invalid fold {f_idx} for protocol {protocol} (n_folds={n_folds})."
                    )
            for seed in seeds:
                for fold in target_folds:
                    key = (config_name, protocol, int(fold), int(seed))
                    if key in completed:
                        print(
                            f"[SKIP] {config_name} | {protocol} | fold={fold} | seed={seed} (already in {runs_filename})"
                        )
                        continue

                    metrics, _ = train_one(
                        config_name=config_name,
                        protocol=protocol,
                        fold=int(fold),
                        seed=int(seed),
                        tables=tables,
                        cfg=cfg,
                        tag=tag,
                        save_models=save_models,
                    )
                    completed.add(key)
                    print(
                        f"[DONE] {config_name} | {protocol} | fold={fold} | seed={seed} | "
                        f"rmse={metrics['rmse']:.4f} | mae={metrics['mae']:.4f} | "
                        f"r2={metrics['r2']:.4f} | epochs={metrics['epochs']} | "
                        f"{metrics['seconds']:.1f}s ({metrics['sec_per_epoch']:.3f}s/ep)"
                    )


def main() -> None:
    """CLI entry point for running PathDSP-X experiments."""
    parser = argparse.ArgumentParser(description="Run PathDSP-X experiments.")
    parser.add_argument("--configs", nargs="+", required=True, help="Configs (C0 C1 C1a C1b C2 C3).")
    parser.add_argument("--protocols", nargs="+", required=True, help="Protocols (s1 s2 s3 s4).")
    parser.add_argument("--seeds", nargs="+", type=int, required=True, help="Seeds (e.g. 11).")
    parser.add_argument("--folds", nargs="*", type=int, default=None, help="Optional fold subset.")
    parser.add_argument("--max_epochs", type=int, default=None, help="Optional max_epochs override.")
    parser.add_argument("--batch", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--lr", type=float, default=None, help="Optional learning rate override.")
    parser.add_argument("--patience", type=int, default=None, help="Optional patience override.")
    parser.add_argument("--tag", default=None, help="Optional output tag for runs/preds files.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--save_models",
        action="store_true",
        default=False,
        help="Save best-epoch weights and scaler stats to results_ex/models/.",
    )
    args = parser.parse_args()

    run_experiments(
        configs=args.configs,
        protocols=args.protocols,
        seeds=args.seeds,
        folds=args.folds,
        max_epochs=args.max_epochs,
        batch=args.batch,
        lr=args.lr,
        patience=args.patience,
        tag=args.tag,
        config_path=args.config,
        save_models=args.save_models,
    )


if __name__ == "__main__":
    main()
