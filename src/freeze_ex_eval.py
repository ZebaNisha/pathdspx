"""Stage and verify the saved checkpoints, then run the unmodified attribution CLI."""

import csv
from pathlib import Path
import shutil
import subprocess
import sys

from src.freeze_report import protected, sha


EX = Path("results_ex")
BEFORE = EX/"freeze_protected_before.csv"


def verify_protected() -> bool:
    """Compare sets of files and bytes with the before-evaluation inventory."""
    with BEFORE.open() as stream:
        before = dict(csv.reader(stream))
    after = protected()
    with (EX/"freeze_protected_hashes.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path","before","after"])
        for path in sorted(before.keys() | after.keys()):
            row = [path,before.get(path),after.get(path)]
            writer.writerow(row)
            print(*row)
    return before == after


def evaluate() -> None:
    sources = [p/"results_ex" for p in Path("results").rglob("results_ex*") if (p/"results_ex").is_dir()]
    if len(sources)!=1:
        raise SystemExit(f"MISSING: unambiguous nested results_ex directory: {sources}")
    source, = sources
    print(source.resolve())
    files = sorted(p for p in source.rglob("*") if p.is_file())
    for p in files:
        print(p.relative_to(source), p.stat().st_size)
    models = list((source/"models").glob("*.pt"))
    print("Checkpoints:",len(models))
    required = [f"{c}_{protocol}_{seed}_f{fold}.pt" for c in ("C0","C3")
                for protocol,seeds in [("s2",(11,22,33)),("s3",(11,))] for seed in seeds for fold in range(5)]
    missing = sorted(set(required)-{p.name for p in models})
    if missing:
        for name in missing:
            print("MISSING:",name)
        raise SystemExit(1)
    EX.mkdir(exist_ok=True)
    if not BEFORE.exists():
        with BEFORE.open("x",newline="") as stream:
            csv.writer(stream).writerows(protected().items())
    if not verify_protected():
        raise SystemExit("Protected files changed")
    with (EX/"freeze_copy_hashes.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source","destination","source_sha256","destination_sha256"])
        for p in files:
            dest = EX/p.relative_to(source)
            dest.parent.mkdir(parents=True,exist_ok=True)
            digest = sha(p)
            if not dest.exists() or digest != sha(dest):
                if dest.exists():
                    print("Overwriting:", dest)
                shutil.copy2(p,dest)
            actual = sha(dest)
            writer.writerow([p.as_posix(),dest.as_posix(),digest,actual])
            if digest!=actual:
                raise SystemExit(f"Copy mismatch: {dest}")
    print("Runs:",(EX/"runs_ex.csv").resolve(),"predictions:",(EX/"preds").resolve())
    try:
        import shap
        print("SHAP",shap.__version__)
    except ImportError:
        print("MISSING: shap\npip install shap\nIntegrated-gradients fallback requested by existing evaluator.")
    try:
        sys.stdout.flush()
        subprocess.run([sys.executable,"-u","-m","src.ex_attribution","--ex-dir",str(EX)],check=True)
    finally:
        if not verify_protected():
            raise SystemExit("Protected files changed")


if __name__ == "__main__":
    evaluate()
