"""Regenerate report outputs in isolation; never publish regenerated predictions."""

import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd


FINAL = Path("results_final")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protected() -> dict:
    return {p.as_posix():sha(p) for pat in ["results/runs_*.csv","results/preds/*.parquet"]
            for p in sorted(Path().glob(pat))}


def regenerate() -> None:
    root = Path.cwd()
    with (FINAL/"step2_hashes.csv").open() as stream:
        before = {r["path"]:r["before"] for r in csv.DictReader(stream)}
    if before != protected():
        raise ValueError("Protected files already differ from pre-test hashes")
    with tempfile.TemporaryDirectory(dir=FINAL.resolve()) as temp:
        work = Path(temp)
        for directory in ["results/preds","results/figures","data/raw","data/processed","configs"]:
            (work/directory).mkdir(parents=True,exist_ok=True)
        for path in [Path("configs/config.yaml"),Path("data/raw/input.txt"),*Path("data/processed").glob("*")]:
            if path.is_file():
                shutil.copy2(path,work/path)
        for path in before:
            shutil.copy2(path,work/path)
        with (FINAL/"report.txt").open("w",encoding="utf8") as log:
            subprocess.run([sys.executable,"-m","src.make_report","--tag","matched","--authors-tag","authors"],
                           cwd=work,env=dict(os.environ,PYTHONPATH=str(root),PYTHONUTF8="1"),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        with (FINAL/"regenerated_baselines.csv").open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["file","original_sha256","regenerated_sha256","max_absolute_prediction_difference"])
            for path in sorted(Path("results/preds").glob("B_*_matched.parquet")):
                original, regenerated = pd.read_parquet(path), pd.read_parquet(work/path)
                pd.testing.assert_frame_equal(original.drop(columns="y_pred"),regenerated.drop(columns="y_pred"),check_exact=True)
                writer.writerow([path.as_posix(),sha(path),sha(work/path),(original.y_pred-regenerated.y_pred).abs().max()])
        for directory in ["tables","figures"]:
            shutil.copytree(work/"results"/directory,Path("results")/directory,dirs_exist_ok=True)
    after = protected()
    with (FINAL/"step2_hashes.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path","before","after"])
        for p in sorted(before.keys()|after.keys()):
            row = [p,before.get(p),after.get(p)]
            writer.writerow(row)
            print(*row)
    if before != after:
        raise ValueError("Protected files changed")


if __name__ == "__main__":
    regenerate()
