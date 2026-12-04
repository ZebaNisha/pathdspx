"""Verify the published explainability ledger and the frozen file inventory."""

import csv
import json
from pathlib import Path

from src.freeze_report import sha


def test_disk_permutation_preserves_result_and_rng(tmp_path: Path) -> None:
    import numpy as np
    from src.ex_attribution import permutation_importance
    from src.freeze_ex_disk import permute_mapped

    inputs = np.asfortranarray(np.arange(24,dtype="float32").reshape(6,4))
    y = np.arange(6,dtype="float64")
    groups = {"joint":[3,0],"single":[1],"empty":[]}
    direct, disk = (np.random.default_rng(11) for _ in range(2))
    def predict(x):
        return x[:,0]*x[:,1] + x[:,3]
    expected = permutation_importance(predict,inputs,y,groups,5,direct)
    assert permute_mapped(predict,inputs,y,groups,5,disk,scratch=tmp_path)==expected
    assert direct.bit_generator.state==disk.bit_generator.state


def test_ex_ledger_sources_and_keys() -> None:
    """Both representations must contain identical, unique, attributable claims."""
    root = Path("paper_package")
    entries = json.loads((root/"paper_numbers.json").read_text(encoding="utf8"))
    assert any(entry["key"].startswith("ex.") for entry in entries)
    assert len(entries)==len({entry["key"] for entry in entries})
    with (root/"claims_ledger.csv").open(encoding="utf8",newline="") as stream:
        assert list(csv.DictReader(stream))==[{k:str(v) for k,v in row.items()} for row in entries]
    for entry in entries:
        source = Path(entry["source_file"])
        assert entry["source_column_or_row"] and (source.is_file() or (Path("results_final")/source).is_file())


def test_ex_manifest_and_checkpoint_exclusion() -> None:
    """Check completeness as well as hashes, sizes and checkpoint exclusion."""
    root = Path("results_final")
    manifest = root/"MANIFEST.csv"
    files = {p.relative_to(root).as_posix():p for p in root.rglob("*") if p.is_file() and p!=manifest}
    assert not any(p.suffix.lower()==".pt" for p in files.values())
    with manifest.open(encoding="utf8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows)==len(files)
    assert {row["path"] for row in rows}==set(files)
    for row in rows:
        p = files[row["path"]]
        assert sha(p)==row["sha256"]
        assert p.stat().st_size==int(row["size_bytes"])
