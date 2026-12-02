"""Tests for modality block identification (S2)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.io_blocks import identify_blocks


def _make_synthetic_table() -> pd.DataFrame:
    """Build a synthetic 4 drugs x 5 cells table with valid modality blocks."""
    drugs = ["D1", "D2", "D3", "D4"]
    cells = ["C1", "C2", "C3", "C4", "C5"]

    chem_map = {"D1": 0, "D2": 1, "D3": 0, "D4": 1}
    dg_map = {"D1": 0.1, "D2": 0.2, "D3": 0.3, "D4": 0.4}
    exp_map = {"C1": 1.1, "C2": 1.2, "C3": 1.3, "C4": 1.4, "C5": 1.5}
    mut_map = {"C1": 0.0, "C2": 0.5, "C3": 1.0, "C4": 1.5, "C5": 2.0}
    cnv_map = {"C1": -0.2, "C2": -0.1, "C3": 0.0, "C4": 0.1, "C5": 0.2}

    rows = []
    for i, d in enumerate(drugs):
        for j, c in enumerate(cells):
            rows.append(
                {
                    "drug": d,
                    "cell": c,
                    "CHEM_x": chem_map[d],
                    "TARGETnNEIGHBOR_PID_a": dg_map[d],
                    "EXP_PID_a": exp_map[c],
                    "MUT_PID_a": mut_map[c],
                    "CNV_PID_a": cnv_map[c],
                    "resp": float(i - j) * 0.1,
                }
            )
    return pd.DataFrame(rows)


def test_identify_blocks_valid() -> None:
    """Verify prefix assignment, counts, and order_assumed=False on valid synthetic table."""
    df = _make_synthetic_table()
    blocks = identify_blocks(df)

    assert blocks["chem"] == ["CHEM_x"]
    assert blocks["dg"] == ["TARGETnNEIGHBOR_PID_a"]
    assert blocks["exp"] == ["EXP_PID_a"]
    assert blocks["mut"] == ["MUT_PID_a"]
    assert blocks["cnv"] == ["CNV_PID_a"]
    assert blocks["counts"] == {
        "chem": 1,
        "dg": 1,
        "exp": 1,
        "mut": 1,
        "cnv": 1,
        "total": 5,
    }
    assert blocks["order_assumed"] is False


def test_drug_level_column_named_exp_raises() -> None:
    """A drug-level column mislabeled as EXP_ must fail within-cell variance verification."""
    df = _make_synthetic_table()
    # Replace EXP_PID_a with drug-level values (varies across drugs within each cell)
    drug_values = {"D1": 0.1, "D2": 0.9, "D3": 1.7, "D4": 2.5}
    df["EXP_PID_a"] = df["drug"].map(drug_values)

    with pytest.raises(ValueError, match="Cell-level columns exceed within-cell variance"):
        identify_blocks(df)


def test_unknown_prefix_raises() -> None:
    """A feature column without a recognized modality prefix must raise ValueError."""
    df = _make_synthetic_table()
    df.insert(3, "UNKNOWN_foo", 0.5)

    with pytest.raises(ValueError, match="unknown prefix"):
        identify_blocks(df)

