"""Build a source-indexed paper ledger from stored results. Never fits a model."""

import ast
import csv
import json
import random
import re
from pathlib import Path

import pandas as pd
import yaml


PAPER = Path("paper_package")
TABLES = Path("results/tables")
AUDIT = Path("results_audit/audit_report.md")
EX = Path("results_ex")
MISSING: list[str] = []


def missing(item: str) -> None:
    if item not in MISSING:
        print("MISSING:", item)
        MISSING.append(item)


def records(path: Path) -> list[dict[str, str]]:
    """Read decimal spellings unchanged, including empty (not applicable) fields."""
    if not path.is_file():
        missing(path.as_posix())
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def measure(column: str, level: str, paired_unit: str) -> tuple[str, str]:
    if column in ("holm_p", "wilcoxon_p"):
        return "probability", "p-value"
    if column.startswith("ci_"):
        return "RMSE difference", "CI"
    if column.startswith("n_"):
        return (paired_unit if column == "n_units" else column[2:]), "count" if column != "n_runs" else "n runs"
    if column == "rmse_pooled":
        return "response", "pooled"
    if column == "rel_diff_pct":
        return "%", level
    if column in ("is_primary_holm", "note"):
        return "label", "metadata"
    unit = "dimensionless" if any(k in column for k in ("spearman", "pearson", "r2")) else "response"
    if "per_seed" in column:
        level = "seed-level"
    if column.endswith("_std"):
        return unit, level.replace(" mean", "") + " standard deviation"
    return unit, level


def build() -> tuple[dict, dict[str, bool]]:
    """Write both ledger formats and independently check sampled fold metrics."""
    ledger = {}
    checks = {}

    def add(key, value, unit, aggregation, path, where):
        if key in ledger:
            raise ValueError(f"Duplicate ledger key: {key}")
        ledger[key] = dict(key=key, value=value, unit=unit, aggregation=aggregation,
                           source_file=path.as_posix(), source_column_or_row=where)

    for prefix, path, ids, default_level in (
        ("main", TABLES/"table_main.csv", ["protocol", "config"], "fold-level mean"),
        ("stats", TABLES/"table_stats.csv", ["protocol", "comparison", "unit"], ""),
        ("twin", AUDIT.parent/"twin_stratified.csv", ["protocol", "group", "comparison"], "per-drug mean"),
        ("similarity", TABLES/"s4_similarity_bins.csv", ["sim_bin"], "per-drug mean"),
        ("near", AUDIT.parent/"s2_near_dup_folds.csv", ["fold"], "fold"),
    ):
        for row in records(path):
            if any(k not in row for k in ids):
                missing(f"{path}: {ids}")
                break
            key = ".".join([prefix, *(row[k] for k in ids)])
            paired = row.get("unit", "")
            level = default_level or {"drug":"per-drug mean", "cell":"per-cell mean", "fold":"fold-level mean"}[paired]
            for column, value in row.items():
                if column not in ids and value:
                    unit, agg = measure(column, level, paired)
                    add(f"{key}.{column}", value, unit, agg, path, f"{key}: {column}")

    ref = Path("results_final/original_paper_excerpt.txt")
    add("original.rmse", re.search(r"RMSE of ([\d.]+)", ref.read_text(encoding="utf8"))[1],
        "response", "fold-level mean", ref, "Results: Model selection")
    verdict = TABLES/"verdict.txt"
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    for label, protocol, cmp, threshold in (
        ("H1", "s2", "C3", "h1_rel_threshold_pct"), ("H2", "s3", "C3", "h2_rel_threshold_pct"),
        ("H3", "s1", "C3", "h3_abs_diff_max"), ("Secondary", "s2", "C1", "h1_rel_threshold_pct"),
    ):
        line = next((s for s in verdict.read_text().splitlines() if s.startswith(label+" ")), "")
        key = f"stats.{protocol}.{cmp} vs C0." + {"s1":"fold", "s2":"drug", "s3":"cell"}[protocol]
        try:
            diff, pct, high = (float(ledger[key+"."+c]["value"]) for c in ("mean_diff","rel_diff_pct","ci_high"))
            cutoff = cfg["stats"][threshold]
            met = diff <= cutoff if label=="H3" else -pct >= cutoff and high < 0
            checks[label] = (": met |" if met else ": not met |") in line
            print(line, f"[raw diff={diff}, relative %={pct}, CI upper={high}, threshold={cutoff}]")
            add("verdict."+label, line, "verdict", "metadata", verdict, label)
        except KeyError as err:
            missing(str(err))
            checks[label] = False

    audit = AUDIT.read_text(encoding="utf8")
    statuses = re.findall(r"^\| A(\d+) [^|]+\| (PASS|FAIL) \|", audit, re.M)
    checks["stored audit"] = statuses == [(str(i), "FAIL" if i==12 else "PASS") for i in range(1,14)]
    for check in ["A2","A8","A11","A12"]:
        line = next((s for s in audit.splitlines() if s.startswith("| "+check+" ")), "")
        add("audit."+check, line, "audit finding", "metadata", AUDIT, check)
        if check=="A11":
            for name, number in re.findall(r"(pairs_ge_0\.8|identical_can_smiles|identical_chem|identical_dg)=(\d+)", line):
                add("near."+name, number, "pairs", "count", AUDIT, check+" "+name)
        if check=="A8":
            for name in ast.literal_eval(re.search(r"excluded_lt10=\d+ (\[.*?\])", line)[1]):
                add("excluded."+name, name, "drug", "metadata", AUDIT, check)
        if check=="A12":
            for model, stored, rerun in re.findall(r"(C\d): stored=([\d.]+), rerun=([\d.]+)", line):
                for name, value in [("stored",stored),("rerun",rerun)]:
                    add(f"a12.{model}.{name}", value, "RMSE", "single run", AUDIT, f"{check} {model} {name}")
    variation = re.search(r"up to about `([\d.]+)` RMSE", audit)
    if variation:
        add("a12.disclosure", f"single drug-blind runs vary by about {variation[1]} RMSE", "disclosure",
            "metadata", AUDIT, "A12 documented limitation")

    auth_path = Path("results/runs_authors.csv")
    auth = pd.read_csv(auth_path)
    for protocol, group in auth[auth.seed==11].groupby("protocol"):
        folds = sorted(group.fold.unique())
        add(f"authors.{protocol}.folds", len(folds), "folds", "count", auth_path, f"{protocol} seed 11: unique fold")
        pred = Path(f"results/preds/C0_{protocol}_11_authors.parquet")
        df = pd.read_parquet(pred)
        df = df[df.fold.isin(folds)]
        if protocol in ("s2","s3"):
            col = "drug" if protocol=="s2" else "cell"
            df = df[df.groupby(col)[col].transform("size") >= cfg["stats"]["min_group_rows"]]
        add(f"authors.{protocol}.drugs", df.drug.nunique(), "drugs", "count", pred, "unique drugs after shared fold and group size filters")

    summary = EX/"ex_summary.md"
    lines = summary.read_text(encoding="utf8") if summary.exists() else ""
    status = re.search(r"Status: \*\*(met|not met)\*\*", lines)
    if status:
        stability = records(EX/"stability.csv")
        cases = records(EX/"case_studies.csv")
        row = next((r for r in stability if r.get("comparison")=="C0_vs_C3_s2_mean"), {})
        if "spearman" in row and cases:
            corr = float(row["spearman"])
            bets = sorted({r["entity"] for r in cases if r["study"]=="BET_s2" and "ALK1" in r["pathway"].upper() and float(r["rank"])<=10})
            checks["H4"] = (status[1]=="met") == (corr>=0.5 and len(bets)>=2)
            checks["ex summary"] = (f"`{corr:.4f}` (threshold `>= 0.5`)" in lines and
                                    f"`{len(bets)}` ({bets}, threshold `>= 2`)" in lines)
            add("verdict.H4", status[0], "verdict", "metadata", summary, "H4 Verdict")
        else:
            checks["H4"] = checks["ex summary"] = False
    else:
        missing(str(summary) if not summary.exists() else "H4 verdict")
        missing("H4 verdict")

    runs = pd.read_csv("results/runs_matched.csv", float_precision="round_trip")
    candidates = [k for k in ledger if re.fullmatch(r"main\.s\d\.C(?:\d[a-b]?)\.(rmse|mae|spearman|pearson)_(mean|std)",k)]
    checks["ledger sample"] = True
    for key in random.Random(11).sample(candidates, 10):
        _, proto, config, column = key.split(".")
        metric, agg = column.split("_")
        sample = runs.loc[(runs.protocol==proto)&(runs.config==config),metric]
        actual = sample.mean() if agg=="mean" else sample.std()
        delta = abs(actual-float(ledger[key]["value"]))
        print(key, "recomputed", actual, "absolute difference", delta)
        checks["ledger sample"] &= bool(delta<=1e-9)

    PAPER.mkdir(exist_ok=True)
    values = list(ledger.values())
    (PAPER/"paper_numbers.json").write_text(json.dumps(values,indent=2),encoding="utf8")
    with (PAPER/"claims_ledger.csv").open("w",newline="",encoding="utf8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    for agg in dict.fromkeys(r["aggregation"] for r in values):
        entry = next(r for r in values if r["aggregation"]==agg)
        print(agg, entry["key"], entry["value"])
    return ledger, checks


if __name__ == "__main__":
    _, results = build()
    print(results, "MISSING:", MISSING)
    raise SystemExit(int(not all(results.values())))
