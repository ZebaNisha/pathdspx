"""Enhanced drug feature generation via PubChemPy SMILES and RDKit descriptors."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pubchempy as pcp
from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

from src.io_blocks import load_config, load_table


def _extract_smiles_from_compound(compound: Any) -> str | None:
    """Return canonical SMILES (or isomeric/connectivity fallback) from a PubChemPy compound."""
    for attr in ("canonical_smiles", "isomeric_smiles", "smiles", "connectivity_smiles"):
        val = getattr(compound, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def get_smiles(name: str, sleep_sec: float = 0.3) -> str | None:
    """Query PubChem by compound name and return canonical SMILES if found.

    Args:
        name: Drug name to look up on PubChem.
        sleep_sec: Delay in seconds after the API request to respect rate limits.

    Returns:
        Canonical (or isomeric) SMILES string, or ``None`` if not found.
    """
    compounds: list[Any] = []
    max_attempts = 4
    for attempt in range(max_attempts):
        try:
            compounds = pcp.get_compounds(name, "name")
            break
        except pcp.NotFoundError:
            compounds = []
            break
        except pcp.PubChemHTTPError as exc:
            msg = str(exc)
            if "NotFound" in msg or "404" in msg or "BadRequest" in msg or "400" in msg:
                compounds = []
                break
            transient = any(code in msg for code in ("ServerBusy", "503", "502", "504", "500"))
            if attempt < max_attempts - 1 and transient:
                time.sleep(max(sleep_sec, 1.0) * (2**attempt))
                continue
            raise
        except OSError:
            if attempt < max_attempts - 1:
                time.sleep(max(sleep_sec, 1.0) * (2**attempt))
                continue
            raise
        finally:
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    for comp in compounds:
        smi = _extract_smiles_from_compound(comp)
        if smi:
            return smi
    return None


def _clean_drug_name_variants(name: str) -> list[str]:
    """Generate cleaned drug-name variants for Fallback 1 without inventing SMILES."""
    variants: list[str] = []
    no_parens = re.sub(r"\s*\([^)]*\)", "", name).strip()
    if no_parens and no_parens != name:
        variants.append(no_parens)

    no_suffix = re.sub(r"[-\s]*\d+$", "", no_parens).rstrip("-").strip()
    if no_suffix and no_suffix not in {name, no_parens}:
        variants.append(no_suffix)
    return variants


def _load_smiles_cache(cache_path: Path) -> dict[str, tuple[str, str]]:
    """Load existing SMILES cache mapping drug -> (smiles, source)."""
    if not cache_path.is_file():
        return {}
    df = pd.read_csv(cache_path, dtype=str, keep_default_na=False)
    cache: dict[str, tuple[str, str]] = {}
    for row in df.itertuples(index=False):
        cache[str(row.drug)] = (str(row.smiles), str(row.source))
    return cache


def _save_smiles_cache(cache_path: Path, cache: dict[str, tuple[str, str]]) -> None:
    """Persist SMILES cache atomically to CSV."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"drug": drug, "smiles": smi, "source": src}
        for drug, (smi, src) in cache.items()
    ]
    pd.DataFrame(rows, columns=["drug", "smiles", "source"]).to_csv(cache_path, index=False)


def _load_manual_smiles(manual_path: Path) -> dict[str, str]:
    """Load optional manual_smiles.csv mapping drug -> smiles."""
    if not manual_path.is_file():
        return {}
    df = pd.read_csv(manual_path, dtype=str, keep_default_na=False)
    if not {"drug", "smiles"}.issubset(df.columns):
        raise ValueError(f"{manual_path} must contain columns 'drug' and 'smiles'.")
    return {
        str(row.drug).strip(): str(row.smiles).strip()
        for row in df.itertuples(index=False)
        if str(row.smiles).strip()
    }


def resolve_all_smiles(
    drugs: list[str],
    cache_path: Path,
    manual_path: Path,
    sleep_sec: float,
) -> dict[str, tuple[str, str]]:
    """Resolve SMILES for all drugs using cache, PubChem, Fallback 1, and Fallback 2.

    Args:
        drugs: Ordered list of distinct drug names.
        cache_path: Path to resumable ``smiles_cache.csv``.
        manual_path: Path to optional ``data/raw/manual_smiles.csv``.
        sleep_sec: Sleep duration between PubChem API calls.

    Returns:
        Mapping ``drug -> (smiles, source)``.
    """
    cache = _load_smiles_cache(cache_path)
    manual_map = _load_manual_smiles(manual_path)

    # Initial PubChem pass (resumable)
    queried = 0
    for drug in drugs:
        if drug in cache:
            continue
        smi = get_smiles(drug, sleep_sec=sleep_sec)
        cache[drug] = (smi, "pubchem") if smi else ("", "failed")
        queried += 1
        _save_smiles_cache(cache_path, cache)

    if queried > 0:
        print(f"Queried PubChem for {queried} uncached drugs (sleep={sleep_sec}s).")

    failed_initial = [d for d in drugs if not cache.get(d, ("", ""))[0]]
    if failed_initial:
        print(f"Initial PubChem lookup failed for {len(failed_initial)} drugs: {failed_initial}")

    # Fallback 1: retry cleaned drug names (strip parentheses and trailing '-' or digits)
    for drug in failed_initial:
        if cache.get(drug, ("", ""))[0]:
            continue
        for variant in _clean_drug_name_variants(drug):
            smi = get_smiles(variant, sleep_sec=sleep_sec)
            if smi:
                cache[drug] = (smi, "pubchem_fallback1")
                _save_smiles_cache(cache_path, cache)
                break

    # Fallback 2: optional manual_smiles.csv
    for drug in drugs:
        if not cache.get(drug, ("", ""))[0] and drug in manual_map:
            cache[drug] = (manual_map[drug], "manual")
            _save_smiles_cache(cache_path, cache)

    _save_smiles_cache(cache_path, cache)
    return cache


def compute_drug_features(
    drug_smiles: dict[str, str],
    maccs_start_bit: int = 1,
    maccs_num_bits: int = 167,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Compute MACCS keys and filtered/transformed RDKit 2D descriptors.

    Args:
        drug_smiles: Mapping from drug name to SMILES string (empty string if missing).
        maccs_start_bit: Starting bit index for MACCS keys (1 drops always-zero bit 0).
        maccs_num_bits: Total bits generated by RDKit MACCS keys (167).

    Returns:
        Tuple of ``(features_df, status_df, n_desc_kept)``.
    """
    desc_specs = list(Descriptors._descList)
    maccs_cols = [f"maccs_{i}" for i in range(maccs_start_bit, maccs_num_bits)]

    status_rows: list[dict[str, str]] = []
    ok_drugs: list[str] = []
    maccs_rows: list[list[int]] = []
    desc_rows: list[list[float]] = []

    for drug, smiles in drug_smiles.items():
        if not smiles:
            status_rows.append({"drug": drug, "status": "failed", "reason": "missing_smiles"})
            continue

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            status_rows.append({"drug": drug, "status": "failed", "reason": "invalid_smiles"})
            continue

        fp = MACCSkeys.GenMACCSKeys(mol)
        bits = [int(fp.GetBit(i)) for i in range(maccs_start_bit, maccs_num_bits)]

        vals: list[float] = []
        for _, func in desc_specs:
            try:
                vals.append(float(func(mol)))
            except Exception:
                vals.append(float("nan"))

        ok_drugs.append(drug)
        maccs_rows.append(bits)
        desc_rows.append(vals)
        status_rows.append({"drug": drug, "status": "ok", "reason": "ok"})

    status_df = pd.DataFrame(status_rows, columns=["drug", "status", "reason"])

    if not ok_drugs:
        empty_df = pd.DataFrame(index=pd.Index([], name="drug"), columns=maccs_cols)
        return empty_df, status_df, 0

    maccs_df = pd.DataFrame(
        maccs_rows,
        index=pd.Index(ok_drugs, name="drug"),
        columns=maccs_cols,
        dtype=np.int64,
    )

    raw_desc_cols = [f"desc_{name}" for name, _ in desc_specs]
    raw_desc_arr = np.asarray(desc_rows, dtype=np.float64)

    finite_mask = np.all(np.isfinite(raw_desc_arr), axis=0)
    non_zero_var_mask = np.zeros(raw_desc_arr.shape[1], dtype=bool)
    if np.any(finite_mask):
        finite_arr = raw_desc_arr[:, finite_mask]
        non_zero_var_mask[finite_mask] = np.var(finite_arr, axis=0) > 0.0

    keep_mask = finite_mask & non_zero_var_mask
    kept_desc_cols = [col for col, keep in zip(raw_desc_cols, keep_mask) if keep]
    kept_arr = raw_desc_arr[:, keep_mask]
    transformed_arr = np.sign(kept_arr) * np.log1p(np.abs(kept_arr))

    # Guard against post-transform zero variance
    post_var_mask = np.var(transformed_arr, axis=0) > 0.0
    kept_desc_cols = [col for col, keep in zip(kept_desc_cols, post_var_mask) if keep]
    transformed_arr = transformed_arr[:, post_var_mask]

    desc_df = pd.DataFrame(
        transformed_arr,
        index=pd.Index(ok_drugs, name="drug"),
        columns=kept_desc_cols,
        dtype=np.float64,
    )
    features_df = pd.concat([maccs_df, desc_df], axis=1)
    return features_df, status_df, len(kept_desc_cols)


def run_morgan_soft_check(
    table_df: pd.DataFrame,
    chem_cols: list[str],
    drug_smiles: dict[str, str],
    ok_drugs: list[str],
    radii: list[int],
    n_bits: int,
) -> str:
    """Compare RDKit Morgan fingerprints (radii 1..3) against table CHEM_ columns."""
    drug_col = str(table_df.columns[0])
    chem_by_drug = table_df.groupby(drug_col, sort=False)[chem_cols].first()

    lines = [
        f"Morgan Soft Check vs. table CHEM_ ({len(chem_cols)} bits) on {len(ok_drugs)} ok drugs:"
    ]
    for radius in radii:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=int(radius), fpSize=int(n_bits))
        exact_matches = 0
        tanimotos: list[float] = []

        for drug in ok_drugs:
            mol = Chem.MolFromSmiles(drug_smiles[drug])
            if mol is None:
                continue
            fp = gen.GetFingerprintAsNumPy(mol).astype(np.int64)
            ref = chem_by_drug.loc[drug].to_numpy(dtype=np.int64)
            if np.array_equal(fp, ref):
                exact_matches += 1
            inter = int(np.sum((fp == 1) & (ref == 1)))
            union = int(np.sum((fp == 1) | (ref == 1)))
            tanimotos.append(inter / union if union > 0 else 1.0)

        frac = exact_matches / len(ok_drugs) if ok_drugs else 0.0
        mean_tan = float(np.mean(tanimotos)) if tanimotos else 0.0
        lines.append(
            f"  radius={radius}: exact_match={exact_matches}/{len(ok_drugs)} ({frac:.4f}), "
            f"mean_tanimoto={mean_tan:.4f}"
        )
    return "\n".join(lines) + "\n"


def build_drug_features(
    table_path: str | Path | None = None,
    blocks_path: str | Path | None = None,
    config_path: str | Path = "configs/config.yaml",
) -> None:
    """Run full S3 pipeline: SMILES lookup, RDKit features, parquet/CSV export, soft check."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["data_raw"])
    processed_dir = Path(cfg["paths"]["processed"])
    results_dir = Path(cfg["paths"]["results"])
    df_cfg = cfg["drug_feats"]

    resolved_table = Path(table_path) if table_path is not None else raw_dir / "input.txt"
    resolved_blocks = Path(blocks_path) if blocks_path is not None else processed_dir / "blocks.json"

    if not resolved_blocks.is_file():
        raise FileNotFoundError(f"blocks.json not found: {resolved_blocks}")

    blocks = json.loads(resolved_blocks.read_text(encoding="utf-8"))
    chem_cols: list[str] = list(blocks["chem"])

    table_df = load_table(resolved_table)
    drug_col = str(table_df.columns[0])
    distinct_drugs = list(dict.fromkeys(table_df[drug_col].astype(str).tolist()))
    print(f"Found {len(distinct_drugs)} distinct drugs in {resolved_table}.")

    cache_path = processed_dir / "smiles_cache.csv"
    manual_path = raw_dir / "manual_smiles.csv"
    cache = resolve_all_smiles(
        distinct_drugs,
        cache_path=cache_path,
        manual_path=manual_path,
        sleep_sec=float(df_cfg["pubchem_sleep_sec"]),
    )

    drug_smiles = {drug: cache.get(drug, ("", "failed"))[0] for drug in distinct_drugs}
    features_df, status_df, n_desc = compute_drug_features(
        drug_smiles,
        maccs_start_bit=int(df_cfg["maccs_start_bit"]),
        maccs_num_bits=int(df_cfg["maccs_num_bits"]),
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    feat_path = processed_dir / "drug_features.parquet"
    status_path = processed_dir / "drug_status.csv"
    features_df.to_parquet(feat_path)
    status_df.to_csv(status_path, index=False)

    n_ok = int((status_df["status"] == "ok").sum())
    n_failed = int((status_df["status"] == "failed").sum())
    failed_list = status_df.loc[status_df["status"] == "failed", "drug"].tolist()
    print(f"Drug status: ok={n_ok}, failed={n_failed}, desc_kept={n_desc}, total_cols={features_df.shape[1]}")
    if failed_list:
        print(f"Failed drugs ({n_failed}): {failed_list}")

    ok_drugs = list(features_df.index.astype(str))
    check_text = run_morgan_soft_check(
        table_df=table_df,
        chem_cols=chem_cols,
        drug_smiles=drug_smiles,
        ok_drugs=ok_drugs,
        radii=[int(r) for r in df_cfg["morgan_radii"]],
        n_bits=int(df_cfg["morgan_nbits"]),
    )
    check_path = results_dir / "tables" / "smiles_check.txt"
    check_path.parent.mkdir(parents=True, exist_ok=True)
    check_path.write_text(check_text, encoding="utf-8")
    print(check_text, end="")


def main() -> None:
    """CLI entry point for building enhanced drug features."""
    parser = argparse.ArgumentParser(description="Build enhanced RDKit drug features (S3).")
    parser.add_argument("--path", default=None, help="Path to raw input table.")
    parser.add_argument("--blocks", default=None, help="Path to blocks.json.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()
    build_drug_features(table_path=args.path, blocks_path=args.blocks, config_path=args.config)


if __name__ == "__main__":
    main()
