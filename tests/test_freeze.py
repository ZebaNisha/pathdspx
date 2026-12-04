"""Release artifact tests; run after the manifest and paper ledger exist."""

import csv
import json
from pathlib import Path

from src.freeze_report import sha


def test_ledger_sources_and_unique_keys() -> None:
    root = Path("paper_package")
    entries = json.loads((root/"paper_numbers.json").read_text(encoding="utf8"))
    assert entries
    with (root/"claims_ledger.csv").open(encoding="utf8",newline="") as stream:
        assert list(csv.DictReader(stream)) == [{k:str(v) for k,v in row.items()} for row in entries]
    assert len({r["key"] for r in entries}) == len(entries)
    for r in entries:
        assert r["source_column_or_row"] and r["source_file"] and Path(r["source_file"]).is_file()


def test_manifest_hashes() -> None:
    root = Path("results_final")
    manifest = root/"MANIFEST.csv"
    with manifest.open(encoding="utf8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p!=manifest}
    assert len(rows) == len(files)
    assert {row["path"] for row in rows} == files
    for row in rows:
        path = root/row["path"]
        assert path.stat().st_size == int(row["size_bytes"])
        assert sha(path) == row["sha256"]
