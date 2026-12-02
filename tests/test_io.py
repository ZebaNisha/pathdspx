"""Tests for data loading and table inspection (S1)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.inspect_table import inspect_dataframe, inspect_file
from src.io_blocks import load_table


def _write_synthetic_csv(path: Path) -> Path:
    df = pd.DataFrame(
        {
            "drug": ["DrugA", "DrugA", "DrugB", "DrugB"],
            "cell": ["Cell1", "Cell2", "Cell1", "Cell2"],
            "CHEM_mBit_0": [0, 0, 1, 1],
            "EXP_PATHWAY_1": [0.1, 0.2, 0.1, 0.2],
            "CNV_PATHWAY_2": [-0.3, 0.4, -0.3, 0.4],
            "resp": [-1.2, 0.5, 1.1, -0.4],
        }
    )
    df.to_csv(path, index=False)
    return path


def test_load_table_and_inspect_csv(tmp_path: Path) -> None:
    """Load synthetic CSV and verify inspection report and validations."""
    csv_path = _write_synthetic_csv(tmp_path / "tiny.csv")
    out_path = tmp_path / "inspect.txt"

    loaded = load_table(csv_path)
    assert loaded.shape == (4, 6)
    assert list(loaded.columns) == [
        "drug",
        "cell",
        "CHEM_mBit_0",
        "EXP_PATHWAY_1",
        "CNV_PATHWAY_2",
        "resp",
    ]

    saved_path = inspect_file(csv_path, out_path=out_path)
    assert saved_path == out_path
    text = out_path.read_text(encoding="utf-8")
    assert "Shape: (4, 6)" in text
    assert "Distinct drug: 2" in text
    assert "Distinct cell: 2" in text
    assert "Feature columns count: 3" in text
    assert "Descriptive feature names (not feature_<digits>): True" in text
    assert "Total NaNs: 0" in text
    assert "Total infinities: 0" in text
    assert "Duplicated (drug, cell) pairs: 0" in text


def test_inspect_detects_nan_and_duplicate() -> None:
    """Verify inspect_dataframe flags NaNs and duplicate (drug, cell) pairs."""
    df = pd.DataFrame(
        {
            "drug": ["DrugA", "DrugA"],
            "cell": ["Cell1", "Cell1"],
            "feature_0": [1.0, float("nan")],
            "resp": [0.2, 0.3],
        }
    )
    _, errors = inspect_dataframe(df, seed=11)
    assert len(errors) == 2
    assert any("NaN" in err for err in errors)
    assert any("duplicated" in err for err in errors)

