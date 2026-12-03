


"""I/O utilities and block identification for PathDSP-X."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PREFIX_TO_BLOCK: dict[str, str] = {
    "CHEM_": "chem",
    "TARGETnNEIGHBOR_": "dg",
    "EXP_": "exp",
    "MUT_": "mut",
    "CNV_": "cnv",
}
BLOCK_TO_PREFIX: dict[str, str] = {v: k for k, v in PREFIX_TO_BLOCK.items()}
DRUG_BLOCKS = ("chem", "dg")
CELL_BLOCKS = ("exp", "mut", "cnv")
PATHWAY_BLOCKS = ("dg", "exp", "mut", "cnv")


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration from disk.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file must define a YAML mapping: {path}")
    return cfg


def _detect_separator(path: Path) -> str:
    """Detect delimiter from file extension or header line."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return ","
    if suffix == ".tsv":
        return "\t"
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline()
    return "\t" if "\t" in header else ","


def load_table(
    path: str | Path,
    cache_parquet: str | Path | None = None,
) -> pd.DataFrame:
    """Load the PathDSP tabular dataset, caching raw input.txt as float32 Parquet.

    Args:
        path: Path to the input dataset file.
        cache_parquet: Optional explicit Parquet cache path. If omitted and ``path``
            is ``.../raw/input.txt``, caches to ``.../processed/table.parquet``.

    Returns:
        Loaded dataset as a pandas DataFrame.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input table not found: {file_path}")

    if file_path.suffix.lower() == ".parquet":
        return pd.read_parquet(file_path)

    cache_path: Path | None = None
    if cache_parquet is not None:
        cache_path = Path(cache_parquet)
    elif file_path.name == "input.txt" and file_path.parent.name == "raw":
        cache_path = file_path.parents[1] / "processed" / "table.parquet"

    if (
        cache_path is not None
        and cache_path.is_file()
        and cache_path.stat().st_mtime >= file_path.stat().st_mtime
    ):
        return pd.read_parquet(cache_path)

    sep = _detect_separator(file_path)
    df = pd.read_csv(file_path, sep=sep, low_memory=False)

    if cache_path is not None:
        if df.shape[1] >= 4:
            feature_cols = list(df.columns[2:-1])
            y_col = df.columns[-1]
            cached_df = df.copy()
            cached_df[feature_cols] = cached_df[feature_cols].astype(np.float32)
            cached_df[y_col] = cached_df[y_col].astype(np.float64)
        else:
            cached_df = df

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached_df.to_parquet(cache_path, index=False)

        # Verify cached parquet matches raw txt shape and first-1000-rows y exactly
        check_rows = min(1000, len(df))
        verify_df = pd.read_parquet(cache_path)
        assert verify_df.shape == df.shape, (
            f"Parquet cache shape {verify_df.shape} != raw {df.shape}"
        )
        np.testing.assert_array_equal(
            verify_df.iloc[:check_rows, -1].to_numpy(dtype=np.float64),
            df.iloc[:check_rows, -1].to_numpy(dtype=np.float64),
        )
        return verify_df

    return df


def identify_blocks(
    df: pd.DataFrame,
    drug_col: str = "drug",
    cell_col: str = "cell",
    y_col: str = "resp",
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Assign feature columns to modality blocks by prefix and verify variance invariants.

    Args:
        df: Input PathDSP DataFrame.
        drug_col: Name of the drug identifier column.
        cell_col: Name of the cell line identifier column.
        y_col: Name of the response target column.
        tol: Maximum allowed within-group variance for drug- or cell-level blocks.

    Returns:
        Dictionary with keys ``chem``, ``dg``, ``exp``, ``mut``, ``cnv``,
        ``counts``, and ``order_assumed`` (``False``).
    """
    for required_col in (drug_col, cell_col, y_col):
        if required_col not in df.columns:
            raise ValueError(f"Required column {required_col!r} not found in DataFrame.")

    excluded = {drug_col, cell_col, y_col}
    feature_cols = [col for col in df.columns if col not in excluded]

    blocks: dict[str, list[str]] = {block: [] for block in BLOCK_TO_PREFIX}
    unknown_cols: list[str] = []
    ambiguous_cols: list[str] = []

    for col in feature_cols:
        matched = [block for prefix, block in PREFIX_TO_BLOCK.items() if col.startswith(prefix)]
        if len(matched) == 0:
            unknown_cols.append(col)
        elif len(matched) > 1:
            ambiguous_cols.append(col)
        else:
            blocks[matched[0]].append(col)

    if unknown_cols:
        raise ValueError(
            f"Feature columns with unknown prefix ({len(unknown_cols)}): {unknown_cols[:10]}"
        )
    if ambiguous_cols:
        raise ValueError(
            f"Feature columns matching multiple prefixes ({len(ambiguous_cols)}): {ambiguous_cols[:10]}"
        )

    empty_blocks = [name for name, cols in blocks.items() if len(cols) == 0]
    if empty_blocks:
        raise ValueError(f"One or more modality blocks are empty: {empty_blocks}")

    total_assigned = sum(len(cols) for cols in blocks.values())
    if total_assigned != len(feature_cols):
        raise ValueError(
            f"Assigned feature count ({total_assigned}) != total feature count ({len(feature_cols)})."
        )

    # Vectorised within-drug variance verification for drug-level blocks (chem, dg)
    drug_level_cols = blocks["chem"] + blocks["dg"]
    within_drug_var = (
        df.groupby(drug_col, sort=False)[drug_level_cols].var(ddof=0).mean(axis=0)
    )
    drug_offenders = within_drug_var[within_drug_var > tol]
    if not drug_offenders.empty:
        details = {str(k): float(v) for k, v in drug_offenders.items()}
        raise ValueError(
            f"Drug-level columns exceed within-drug variance tol={tol}: {details}"
        )

    # Vectorised within-cell variance verification for cell-level blocks (exp, mut, cnv)
    cell_level_cols = blocks["exp"] + blocks["mut"] + blocks["cnv"]
    within_cell_var = (
        df.groupby(cell_col, sort=False)[cell_level_cols].var(ddof=0).mean(axis=0)
    )
    cell_offenders = within_cell_var[within_cell_var > tol]
    if not cell_offenders.empty:
        details = {str(k): float(v) for k, v in cell_offenders.items()}
        raise ValueError(
            f"Cell-level columns exceed within-cell variance tol={tol}: {details}"
        )

    # Binary check on CHEM columns
    chem_vals = df[blocks["chem"]].to_numpy()
    is_binary = (chem_vals == 0) | (chem_vals == 1)
    if not bool(np.all(is_binary)):
        bad_mask = ~np.all(is_binary, axis=0)
        bad_cols = [col for col, is_bad in zip(blocks["chem"], bad_mask) if is_bad]
        raise ValueError(f"CHEM columns contain non-binary values outside {{0, 1}}: {bad_cols[:10]}")

    counts = {block: len(cols) for block, cols in blocks.items()}
    counts["total"] = total_assigned
    return {
        "chem": blocks["chem"],
        "dg": blocks["dg"],
        "exp": blocks["exp"],
        "mut": blocks["mut"],
        "cnv": blocks["cnv"],
        "counts": counts,
        "order_assumed": False,
    }


def summarize_pathway_consistency(blocks: dict[str, Any]) -> dict[str, list[str]]:
    """Compute missing pathway names per pathway block relative to their union.

    Args:
        blocks: Output dictionary from ``identify_blocks``.

    Returns:
        Mapping from each pathway block (``dg``, ``exp``, ``mut``, ``cnv``) to a
        sorted list of pathway names missing from that block relative to the union.
    """
    stripped: dict[str, set[str]] = {}
    for block in PATHWAY_BLOCKS:
        prefix = BLOCK_TO_PREFIX[block]
        stripped[block] = {col[len(prefix) :] for col in blocks[block]}

    union_pathways = set().union(*stripped.values())
    return {block: sorted(union_pathways - stripped[block]) for block in PATHWAY_BLOCKS}
