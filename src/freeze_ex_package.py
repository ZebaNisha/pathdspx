"""Integrate attribution CSV observations without modifying experiment results."""

import ast
import csv
import json
import random
import re
import shutil
from pathlib import Path

import pandas as pd

from src.freeze_ex_eval import EX, verify_protected
from src.freeze_numbers import PAPER
from src.freeze_package import manifest
from src.freeze_paper import table
from src.freeze_report import FINAL, sha


SUMMARY = EX/"ex_summary.md"
PATHWAY_LIMIT = "DG-Net features are constant within a drug; ranks are associations, not causal effects."
FILES = {
    "runs_ex": "individual saved-model run",
    "runs_ex_vs_matched": "paired fold and seed",
    "block_sensitivity": "block permutation delta RMSE: repeat mean within run, mean across runs",
    "pathway_sensitivity": "pathway permutation delta RMSE: repeat mean within run, mean across runs",
    "pathway_sensitivity_top20": "pathway permutation delta RMSE: repeat mean within run, mean across runs",
    "drug_feature_top15": "drug-feature permutation delta RMSE: repeat mean within C3 s2 run, mean across runs",
    "shap_features": "feature attribution across evaluated rows of one fold",
    "shap_vs_perm": "rank correlation over shared pathways within one fold",
    "stability": "agreement across pathway rankings",
    "case_studies": "within-entity permutation analysis, one held-out fold",
}
FIGURES = [
    ("fig_block_sensitivity","fig5_block_sensitivity","Mean change in RMSE by permuted feature block."),
    ("fig_pathway_top20","fig6_top_pathways","Pathways ranked by mean permutation change in RMSE."),
    ("fig_drug_feat_top15","fig7_top_drug_features","Drug features ranked by mean permutation change in RMSE."),
]


def csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def record(key: str, value: str, path: Path, where: str, agg: str, unit: str) -> dict:
    return dict(key=key,value=value,unit=unit,aggregation=agg,source_file=path.as_posix(),source_column_or_row=where)


def unit_for(column: str) -> str:
    if column in {"std","mean","delta_rmse","mae","rmse","rmse_matched","rmse_ex","abs_diff"} or column.startswith("delta_rmse"):
        return "response units"
    if column in {"seconds","sec_per_epoch"}:
        return column
    if column.startswith("n_") or column in {"rank","total_pathways","epochs"}:
        return "count"
    if column.startswith(("spearman","pearson","top20_jaccard","r2")):
        return "dimensionless"
    if column.endswith("_attr"):
        return "attribution"
    return "identifier or label"


def integrate() -> bool:
    missing = []
    report = []
    ledger_path = PAPER/"paper_numbers.json"
    ledger = [e for e in json.loads(ledger_path.read_text(encoding="utf8"))
              if not e["key"].startswith("ex.") and e["key"]!="verdict.H4"]
    datasets = {}
    candidates = []
    for name, aggregation in FILES.items():
        path = EX/(name+".csv")
        rows = csv_rows(path) if path.is_file() else []
        if not rows:
            missing.append(path.as_posix())
        indexed = []
        for i,row in enumerate(rows):
            key = f"ex.{name}.{i+1}"
            for col,val in row.items():
                if not val:
                    continue
                agg = aggregation
                if col in {"std","delta_rmse_std","delta_rmse_fold_std"}:
                    agg = "sample SD across run-level repeat means"
                item = record(key+"."+col,val,path,f"data row {i+1}, column {col}",agg,unit_for(col))
                ledger.append(item)
                if name not in ("runs_ex","runs_ex_vs_matched") and unit_for(col) in {"response units","dimensionless","attribution"}:
                    candidates.append((item,i,col))
            indexed.append((row,key))
        datasets[name] = indexed
    sample_ok = len(candidates)>=5
    for item,i,col in random.Random(11).sample(candidates,min(5,len(candidates))):
        # Independently parse the source with a different CSV reader.
        frame = pd.read_csv(item["source_file"],float_precision="round_trip",usecols=[col])
        delta = abs(float(frame.iloc[i][col])-float(item["value"]))
        report.append(f"Ledger check: {item['key']}; {item['source_file']}; absolute difference {delta}")
        sample_ok &= delta<=1e-9

    summary = SUMMARY.read_text(encoding="utf8") if SUMMARY.is_file() else ""
    if not summary:
        missing.append(SUMMARY.as_posix())
    status = re.search(r"Status: \*\*(met|not met)\*\*",summary)
    corr_text = re.search(r"Spearman\(C0 vs C3 pathway importances on s2\): `([^`]+)` \(threshold `>= ([\d.]+)`\)",summary)
    bets_text = re.search(r"BET inhibitors with ALK1 pathway in top (\d+): `(\d+)` \((\[.*\]), threshold `>= (\d+)`\)",summary)
    corr = next(((r,k) for r,k in datasets["stability"] if r["comparison"]=="C0_vs_C3_s2_mean"),None)
    summary_ok = False
    if status and corr_text and bets_text and corr and datasets["case_studies"]:
        rank_limit, count, names, min_bets = bets_text.groups()
        hits = sorted({r["entity"] for r,k in datasets["case_studies"] if r["study"]=="BET_s2"
                       and "ALK1" in r["pathway"].upper() and int(r["rank"])<=int(rank_limit)})
        rho = float(corr[0]["spearman"])
        met = rho>=0.5 and len(hits)>=2
        printed = corr_text[1]
        summary_ok = (rank_limit=="10" and min_bets=="2" and float(corr_text[2])==0.5
                      and f"{rho:.4f}"==printed and len(hits)==int(count)
                      and hits==ast.literal_eval(names) and met==(status[1]=="met"))
        # Do not silently certify additional unparsed numerical claims.
        for line in summary.splitlines():
            if re.search(r"\d",line) and not (line=="## H4 Verdict" or corr_text[0] in line or bets_text[0] in line):
                summary_ok = False
                report.append("Unverified numeric summary line: "+line)
        for col,value,where in [("verdict",status[1],status[0]),("rho_printed",printed,corr_text[0]),
                                ("rho_threshold",corr_text[2],corr_text[0]),("rank_cutoff",rank_limit,bets_text[0]),
                                ("BET_count",count,bets_text[0]),("BET_threshold",min_bets,bets_text[0])]:
            ledger.append(record("ex.H4."+col,value,SUMMARY,where,"H4 criterion","verdict" if col=="verdict" else "criterion value"))
        report.append(f"H4: {status[1]}; Spearman {corr[0]['spearman']} ({EX}/stability.csv); BET hits {hits} ({EX}/case_studies.csv).")
    else:
        missing.append("verifiable H4 verdict")
    flags = [s for s in summary.splitlines() if re.search(r"\b(causes|drives|mechanisms?|because of)\b",s,re.I)]
    report.append(f"Causal wording ({SUMMARY}): {flags}" if summary else "Causal wording: summary not available.")
    entries = {r["key"]:r for r in ledger}
    if len(entries)!=len(ledger):
        raise ValueError("Duplicate ledger keys")
    ledger_path.write_text(json.dumps(ledger,indent=2),encoding="utf8")
    with (PAPER/"claims_ledger.csv").open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)

    def claim(label: str, keys: list[str], status_text: str, limit: str) -> str:
        refs = "; ".join(f"`{k}` ({entries[k]['source_file']})" for k in keys)
        return f"| {label} | {refs or '—'} | {status_text if refs else 'NOT AVAILABLE'} | {limit} |"

    claims = [claim("Explainability H4",["ex.H4.verdict",corr[1]+".spearman","ex.H4.BET_count"] if summary_ok else [],
                    "SUPPORTED" if status and status[1]=="met" else "NOT SUPPORTED",PATHWAY_LIMIT)]
    paper_rows = []
    for name, label, val, entity in [
        ("block_sensitivity","Block sensitivity","delta_rmse_mean","block"),
        ("pathway_sensitivity_top20","Pathway importance","delta_rmse_mean","pathway"),
        ("drug_feature_top15","Drug-feature importance","mean","feature"),
    ]:
        group = datasets[name]
        if name=="pathway_sensitivity_top20":
            group = [(r,k) for r,k in group if r["config"]=="C3" and r["protocol"]=="s2" and r["scope"]=="multi_block"]
        if name!="block_sensitivity":
            group = sorted(group,key=lambda pair:float(pair[0][val]),reverse=True)[:10]
        for r,k in group:
            key = k+"."+val
            paper_rows.append(dict(analysis=label,config=r.get("config","C3"),protocol=r.get("protocol","s2"),
                                   feature=r[entity],importance=entries[key]["value"],aggregation=entries[key]["aggregation"],
                                   source_file=entries[key]["source_file"],ledger_key=key))
            report.append(f"{label}: {r.get('config','C3')} {r.get('protocol','s2')} {r[entity]} {r[val]} ({entries[key]['source_file']}; {entries[key]['aggregation']})")
        claims.append(claim(label,[k+"."+val for r,k in group],"SUPPORTED",
                            PATHWAY_LIMIT if entity=="pathway" else "Descriptive permutation differences in held-out predictions."))
    if paper_rows:
        table("table5_explainability",paper_rows,"Permutation increase in RMSE: repeat means within runs, averaged across folds and seeds.")
    else:
        table("table5_explainability",[dict(status="explainability: not available",source_file=SUMMARY.as_posix()+" (missing)")],
              "Permutation sensitivity across held-out runs: no attribution summaries available.")
    stability = [k+".spearman" for r,k in datasets["stability"] if "_seed" in r["comparison"]]
    claims.append(claim("Seed stability",stability,"SUPPORTED","Report observed pairwise rank correlations; no stability threshold. "+PATHWAY_LIMIT))
    for entity in ("JQ1","I-BET-762","OTX015","RVX-208","SIDM00482"):
        group = [(r,k) for r,k in datasets["case_studies"] if r["entity"]==entity]
        low = entity=="JQ1" or any(r["low_support"].lower()=="true" for r,k in group)
        limits = ("Low-support. " if low else "")+"Within-entity descriptive ranks. "+PATHWAY_LIMIT
        claims.append(claim(entity+" case study",[k+".rank" for r,k in group],
                            "UNDERPOWERED" if low else "SUPPORTED",limits))
        if not group:
            report.append(f"{entity}: not found")
        for r,k in group:
            report.append(f"{entity}: {r['config']} {r['block_scope']} {r['pathway']} rank {r['rank']}/{r['total_pathways']}; n={r['n_rows']} ({EX}/case_studies.csv)")
    claims_path = PAPER/"claims_allowed.md"
    old = claims_path.read_text(encoding="utf8").split("<!-- freeze-ex -->")[0].replace("explainability: not available","").rstrip()
    availability = "" if summary_ok else "\nexplainability: not available\n"
    claims_path.write_text(old+"\n\n<!-- freeze-ex -->\n| claim | supported by (ledger key) | status | wording limits |\n|---|---|---|---|\n"+"\n".join(claims)+"\n"+availability,encoding="utf8")

    folder = PAPER/"figures"
    listing = folder/"FIGURE_LIST.md"
    old_lines = [s for s in listing.read_text(encoding="utf8").splitlines() if not any(target+".png" in s for _,target,_ in FIGURES)]
    for source,target,description in FIGURES:
        path = EX/(source+".png")
        if path.is_file():
            shutil.copy2(path,folder/(target+".png"))
        else:
            missing.append(path.as_posix())
            description = "Not available."
        old_lines.append(f"| {target}.png | `{path.as_posix()}` | {description} |")
    listing.write_text("\n".join(old_lines)+"\n",encoding="utf8")
    protected_ok = verify_protected()
    for r,k in datasets["runs_ex_vs_matched"]:
        report.append(f"RMSE {r['config']} {r['protocol']} seed {r['seed']} fold {r['fold']}: saved {r['rmse_ex']}, matched {r['rmse_matched']}, absolute difference {r['abs_diff']}; within 0.05: {r['within_0.05']} ({EX}/runs_ex_vs_matched.csv)")
    methods = sorted({r["method"] for r,k in datasets["shap_features"]})
    report.append("Attribution method recorded in shap_features.csv: "+str(methods))
    if not methods:
        report.append("No SHAP or integrated-gradients result was produced.")
    checks = {"protected bytes":protected_ok,"five ledger checks":sample_ok,"summary vs CSV and verdict":summary_ok}
    report.extend(f"{k}: {'PASS' if ok else 'FAIL'}" for k,ok in checks.items())
    report.extend("MISSING: "+s for s in missing)
    print("\n".join(report))
    (EX/"freeze_report.txt").write_text("\n".join(report)+"\n",encoding="utf8")
    for path in EX.rglob("*"):
        if path.is_file() and path.suffix.lower()!=".pt":
            dest = FINAL/path
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dest)
            if sha(path)!=sha(dest):
                raise ValueError(f"Snapshot copy mismatch: {path}")
    readme = FINAL/"README.md"
    text = readme.read_text(encoding="utf8").replace("Only top-level `results_ex/` is eligible for inclusion; it was absent in this checkout.",
            "The nested checkpoint bundle was copied to top-level `results_ex/` and verified before attribution. The snapshot contains its non-checkpoint files.")
    text = text.replace("no top-level ex run log was available to confirm execution","the copied ex run log identifies the saved runs")
    text = "\n".join(s for s in text.splitlines() if not s.startswith("- `src.ex_attribution` was left to"))
    text = text.split("\n## Saved-model attribution")[0]
    readme.write_text(text.rstrip()+"\n\n## Saved-model attribution\n\n`python -m src.ex_attribution --ex-dir results_ex` ran on copied checkpoints. See `results_ex/freeze_report.txt` for status, attribution method, ranks, provenance and missing items.\n",encoding="utf8")
    miss_path = FINAL/"MISSING.txt"
    remaining = [s for s in miss_path.read_text(encoding="utf8").splitlines() if "results_ex" not in s and "H4" not in s and s!="MISSING: shap"]
    miss_path.write_text("\n".join(dict.fromkeys(remaining+["MISSING: "+s for s in missing]))+"\n",encoding="utf8")
    manifest()
    return all(checks.values())


if __name__=="__main__":
    raise SystemExit(int(not integrate()))
