"""Inspect the raw PathDSP input table and write a diagnostic summary."""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.io_blocks import load_config, load_table

FEATURE_ANON_PATTERN = re.compile(r"^feature_\d+$")
DEFAULT_SAMPLE_FEATURES = 20


def _is_id_series(series: pd.Series) -> bool:
    """Return True if series holds non-numeric strings/objects or integer IDs."""
    if pd.api.types.is_bool_dtype(series):
        return False
    return bool(
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_integer_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def inspect_dataframe(
    df: pd.DataFrame,
    seed: int,
    n_sample_features: int = DEFAULT_SAMPLE_FEATURES,
) -> tuple[str, list[str]]:
    """Build an inspection report for a PathDSP table and collect validation errors.

    Args:
        df: Loaded input DataFrame.
        seed: Random seed used to sample feature column names deterministically.
        n_sample_features: Number of feature names to include in the report.

    Returns:
        Tuple of (formatted report text, list of failed assertion messages).
    """
    if df.shape[1] < 4:
        raise ValueError(
            f"Expected at least 4 columns [drug, cell, feature..., y], got {df.shape[1]}"
        )

    errors: list[str] = []
    cols = list(df.columns)
    drug_col, cell_col = cols[0], cols[1]
    feature_cols = cols[2:-1]
    y_col = cols[-1]

    dtype_summary = df.dtypes.astype(str).value_counts().to_dict()

    drug_ok = _is_id_series(df[drug_col])
    cell_ok = _is_id_series(df[cell_col])
    if not (drug_ok and cell_ok):
        errors.append(
            f"First two columns ({drug_col!r}, {cell_col!r}) must be non-numeric or integer IDs; "
            f"got dtypes ({df[drug_col].dtype}, {df[cell_col].dtype})."
        )

    y_series = df[y_col]
    y_numeric = bool(
        pd.api.types.is_numeric_dtype(y_series) and not pd.api.types.is_bool_dtype(y_series)
    )
    if not y_numeric:
        errors.append(f"Last column {y_col!r} must be numeric; got dtype {y_series.dtype}.")
        y_stats_line = f"Target stats ({y_col}): NOT NUMERIC ({y_series.dtype})"
    else:
        y_stats_line = (
            f"Target stats ({y_col}): min={float(y_series.min()):.6g}, "
            f"max={float(y_series.max()):.6g}, mean={float(y_series.mean()):.6g}, "
            f"std={float(y_series.std()):.6g}"
        )

    has_descriptive_names = any(
        not FEATURE_ANON_PATTERN.fullmatch(str(col)) for col in feature_cols
    )
    rng = random.Random(seed)
    sample_k = min(n_sample_features, len(feature_cols))
    sampled_features = rng.sample(feature_cols, k=sample_k)

    nan_counts = df.isna().sum()
    nan_cols = {str(col): int(cnt) for col, cnt in nan_counts.items() if cnt > 0}
    total_nans = int(nan_counts.sum())

    num_df = df.select_dtypes(include=[np.number])
    inf_cols: dict[str, int] = {}
    if not num_df.empty:
        inf_mask = np.isinf(num_df.to_numpy(dtype=np.float64, copy=False))
        col_infs = inf_mask.sum(axis=0)
        for col_name, cnt in zip(num_df.columns, col_infs):
            if int(cnt) > 0:
                inf_cols[str(col_name)] = int(cnt)
    total_infs = sum(inf_cols.values())

    if total_nans > 0:
        errors.append(f"Found {total_nans} NaN values in columns: {list(nan_cols.keys())[:20]}")
    if total_infs > 0:
        errors.append(f"Found {total_infs} infinity values in columns: {list(inf_cols.keys())[:20]}")

    dup_count = int(df.duplicated(subset=[drug_col, cell_col]).sum())
    if dup_count > 0:
        errors.append(f"Found {dup_count} duplicated ({drug_col}, {cell_col}) pairs.")

    drug_counts = df[drug_col].value_counts()
    cell_counts = df[cell_col].value_counts()

    lines = [
        f"Shape: {df.shape}",
        f"Dtypes summary: {dtype_summary}",
        f"First 3 columns: {cols[:3]}",
        f"Last column: {y_col}",
        f"Distinct {drug_col}: {int(df[drug_col].nunique())}",
        f"Distinct {cell_col}: {int(df[cell_col].nunique())}",
        y_stats_line,
        f"Feature columns count: {len(feature_cols)}",
        f"Descriptive feature names (not feature_<digits>): {has_descriptive_names}",
        f"Sample {sample_k} feature names (seed={seed}): {sampled_features}",
        f"Total NaNs: {total_nans}" + (f" | Columns: {nan_cols}" if nan_cols else ""),
        f"Total infinities: {total_infs}" + (f" | Columns: {inf_cols}" if inf_cols else ""),
        f"Duplicated ({drug_col}, {cell_col}) pairs: {dup_count}",
        (
            f"Rows per {drug_col}: min={int(drug_counts.min())}, "
            f"median={float(drug_counts.median()):.2f}, max={int(drug_counts.max())}"
        ),
        (
            f"Rows per {cell_col}: min={int(cell_counts.min())}, "
            f"median={float(cell_counts.median()):.2f}, max={int(cell_counts.max())}"
        ),
    ]
    return "\n".join(lines) + "\n", errors


def inspect_file(
    table_path: str | Path,
    config_path: str | Path = "configs/config.yaml",
    out_path: str | Path | None = None,
) -> Path:
    """Load table, generate inspection report, save it, and validate assertions.

    Args:
        table_path: Path to the input dataset.
        config_path: Path to YAML config (used for seed and results directory).
        out_path: Optional override path for saving the report.

    Returns:
        Path where the inspection report was saved.
    """
    cfg = load_config(config_path)
    seed = int(cfg["seeds"][0])
    results_dir = Path(cfg["paths"]["results"])
    report_path = Path(out_path) if out_path is not None else results_dir / "tables" / "inspect.txt"

    df = load_table(table_path)
    report, errors = inspect_dataframe(df, seed=seed)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report, end="")

    if errors:
        raise AssertionError("Inspection validation failed:\n- " + "\n- ".join(errors))
    return report_path


def main() -> None:
    """CLI entry point for inspecting an input table."""
    parser = argparse.ArgumentParser(description="Inspect PathDSP input table.")
    parser.add_argument("--path", required=True, help="Path to raw input table.")
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to configuration YAML.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output path for inspect.txt.",
    )
    args = parser.parse_args()
    inspect_file(args.path, config_path=args.config, out_path=args.out)


if __name__ == "__main__":
    main()

