"""Assemble snapshot and paper package after report regeneration."""

import csv
import re
import shutil
from pathlib import Path

from src.freeze_numbers import AUDIT, EX, MISSING, TABLES, build, missing, records
from src.freeze_paper import tables_and_figures, text_files
from src.freeze_report import FINAL, sha


def snapshot() -> None:
    for folder in [Path("results"), AUDIT.parent, EX]:
        if not folder.is_dir():
            missing(folder.as_posix()+"/")
            continue
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix==".pt":
                continue
            if folder.name=="results" and any(p.lower().startswith("results_ex") for p in path.parts[1:]):
                continue
            dst = FINAL/path
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst)
    for path in [Path("configs/config.yaml"),*(Path("data/processed")/name for name in
                ["blocks.json","splits.parquet","drug_features.parquet","smiles_cache.csv"])]:
        if path.is_file():
            (FINAL/path).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,FINAL/path)
        else:
            missing(path.as_posix())


def manifest() -> None:
    path = FINAL/"MANIFEST.csv"
    with path.open("w",newline="",encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path","size_bytes","sha256"])
        for p in sorted(FINAL.rglob("*")):
            if p.is_file() and p!=path:
                writer.writerow([p.relative_to(FINAL).as_posix(),p.stat().st_size,sha(p)])


def main() -> None:
    rows = records(TABLES/"table_main.csv")
    for col, name in [("config","C1a"),("config","C1b"),("config","C0-authors"),("protocol","s4")]:
        if not any(r.get(col)==name for r in rows):
            missing(f"regenerated table: {name}")
    if MISSING:
        raise SystemExit(1)
    ledger, checks = build()
    tables_and_figures()
    text_files(ledger)
    snapshot()
    for path in [AUDIT,EX/"ex_summary.md"]:
        if path.is_file():
            flags = [s for s in path.read_text(encoding="utf8").splitlines()
                     if re.search(r"\b(causes|drives|mechanisms?)\b",s,re.I)]
            print("Causal wording:",path,flags)
    for line in (FINAL/"PREFLIGHT.txt").read_text().splitlines():
        if line.startswith("MISSING: "):
            missing(line.removeprefix("MISSING: "))
    missing("exact historical experiment command transcripts")
    selected = []
    for proto in ("s1","s2","s3","s4"):
        group = [r for r in rows if r["protocol"]==proto]
        best = min((r for r in group if r["config"].startswith("B_")),key=lambda r:float(r["rmse_mean"]))
        for r in group:
            if r["config"] in ["C0","C3",best["config"]]:
                selected.append({k:r[k] for k in ["protocol","config","rmse_mean","mae_mean","pearson_mean","spearman_mean"]})
    print("Protocol metrics: fold-level means (results/tables/table_main.csv)")
    for row in selected:
        print(*row.values())
    print("Checks:",checks)
    (FINAL/"MISSING.txt").write_text("\n".join("MISSING: "+s for s in MISSING)+"\n",encoding="utf8")
    manifest()
    raise SystemExit(int(not all(checks.values())))


if __name__ == "__main__":
    main()
