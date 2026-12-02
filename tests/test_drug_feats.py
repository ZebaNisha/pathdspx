"""Tests for enhanced drug feature extraction (S3)."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from src.drug_feats import compute_drug_features


def test_compute_drug_features_ethanol_aspirin_and_invalid() -> None:
    """Verify MACCS length 166, invalid SMILES flagging, and zero-variance filtering."""
    drug_smiles = {
        "ethanol": "CCO",
        "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "broken": "NOT_A_VALID_SMILES",
    }
    features_df, status_df, n_desc = compute_drug_features(drug_smiles)

    assert list(features_df.index) == ["ethanol", "aspirin"]
    maccs_cols = [c for c in features_df.columns if c.startswith("maccs_")]
    desc_cols = [c for c in features_df.columns if c.startswith("desc_")]

    assert len(maccs_cols) == 166
    assert n_desc == len(desc_cols)
    assert n_desc > 0

    # Zero-variance descriptor columns must be dropped
    variances = features_df[desc_cols].var(axis=0, ddof=0)
    assert bool((variances > 0.0).all())
    assert not features_df.isna().any().any()

    # Check a known zero-variance descriptor between ethanol and aspirin is absent
    mol_eth = Chem.MolFromSmiles("CCO")
    mol_asp = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    zero_var_names = [
        f"desc_{name}"
        for name, func in Descriptors._descList
        if np.isfinite(func(mol_eth))
        and np.isfinite(func(mol_asp))
        and float(func(mol_eth)) == float(func(mol_asp))
    ]
    assert len(zero_var_names) > 0
    for col in zero_var_names:
        assert col not in desc_cols

    # Invalid SMILES must be flagged in status_df without crashing
    status_map = dict(zip(status_df["drug"], status_df["status"]))
    assert status_map == {"ethanol": "ok", "aspirin": "ok", "broken": "failed"}
    broken_reason = status_df.loc[status_df["drug"] == "broken", "reason"].iloc[0]
    assert broken_reason == "invalid_smiles"

