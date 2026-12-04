"""Render copy-ready tables and claims from the frozen observations."""

from pathlib import Path
import json
import shutil

import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.freeze_numbers import AUDIT, EX, PAPER, TABLES, missing, records


def table(name: str, rows: list[dict], caption: str) -> None:
    """Preserve CSV decimal text; attach the source to each CSV row and LaTeX table."""
    folder = PAPER/"tables"
    folder.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    sources = ", ".join(frame.source_file.unique())
    frame.to_csv(folder/f"{name}.csv", index=False)
    tex = frame.drop(columns="source_file").fillna("").to_latex(index=False, escape=True, caption=caption)
    (folder/f"{name}.tex").write_text(f"% Sources: {sources}\n"+tex, encoding="utf8")


def sourced(path: Path) -> list[dict]:
    return [dict(row, source_file=path.as_posix()) for row in records(path)]


def tables_and_figures() -> None:
    main = sourced(TABLES/"table_main.csv")
    columns = ["protocol","config","n_runs","rmse_mean","rmse_std","mae_mean","pearson_mean","spearman_mean","source_file"]
    table("table1_main", [{k:r[k] for k in columns} for r in main if r["protocol"]!="s4"],
          "Fold-level means across observed fold and seed combinations; RMSE SD across runs.")
    stats = sourced(TABLES/"table_stats.csv")
    drug = [r for r in stats if r["unit"]=="drug"]
    table("table2_drug_blind", drug, "Drug- and scaffold-blind paired per-drug RMSE comparisons.")
    table("table3_ablation", [r for r in drug if "authors" not in r["comparison"]],
          "Ablation contrasts: paired per-drug RMSE, averaged across seeds before comparison.")
    table("table4_twin", sourced(AUDIT.parent/"twin_stratified.csv"),
          "Paired per-drug RMSE within twin strata; confidence intervals resample drugs.")
    ex_rows = []
    for filename in ["block_sensitivity.csv","pathway_sensitivity_top20.csv","drug_feature_top15.csv"]:
        rows = sourced(EX/filename)
        if filename.startswith("pathway") and rows:
            frame = pd.DataFrame(rows)
            frame["order"] = pd.to_numeric(frame.delta_rmse_mean)
            rows = frame.sort_values("order",ascending=False).groupby(["config","protocol"]).head(10).drop(columns="order").to_dict("records")
        if filename.startswith("drug"):
            rows = rows[:10]
        ex_rows.extend(rows)
    if not ex_rows:
        ex_rows = [{"status":"explainability: not available","source_file":"results_ex/ex_summary.md (missing)"}]
    table("table5_explainability", ex_rows, "Explainability: permutation changes in RMSE averaged over available runs.")
    figures = PAPER/"figures"
    figures.mkdir(exist_ok=True)
    lines = ["| Figure | Source | Description |","|---|---|---|"]
    for i,(name,source,description) in enumerate([
        ("ablation","fig_ablation","Fold-level RMSE by configuration and protocol."),
        ("perdrug_scatter","fig_perdrug_scatter","Paired per-drug RMSE for the reference and combined models."),
        ("seed_stability","fig_seed_stability","Mean fold RMSE by seed."),
        ("similarity_bins","fig_s4_similarity","Scaffold-blind RMSE by similarity to training drugs."),
        ("block_sensitivity","fig_block_sensitivity","Permutation sensitivity by feature block."),
        ("top_pathways","fig_pathway_top20","Pathways ranked by permutation sensitivity."),
        ("top_drug_features","fig_drug_feat_top15","Drug features ranked by permutation sensitivity."),
    ],1):
        path = (EX if i>=5 else Path("results/figures"))/(source+".png")
        target = f"fig{i}_{name}.png"
        if path.is_file():
            shutil.copy2(path, figures/target)
        else:
            missing(path.as_posix())
            description = "Unavailable; source image missing."
        lines.append(f"| {target} | `{path.as_posix()}` | {description} |")
    (figures/"FIGURE_LIST.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def text_files(ledger: dict) -> None:
    def value(key):
        return ledger[key]["value"]

    lines = ["| claim | supported by (ledger key) | status | wording limits |","|---|---|---|---|"]

    def claim(label, keys, status, limits):
        cites = "; ".join(f"`{key}` ({ledger[key]['source_file']})" for key in keys)
        lines.append(f"| {label} | {cites} | {status} | {limits} |")

    for label in ["H1","H2","H3","Secondary","H4"]:
        key = "verdict."+label
        if key in ledger:
            text = value(key)
            claim(label,[key],"NOT SUPPORTED" if "not met" in text else "SUPPORTED",text.replace("|",r"\|"))
    for prefix, label in [("stats.s4.C3 vs C0.drug","Scaffold-blind robustness"),
                          *((f"twin.{p}.{g}.C3 vs C0",f"Twin group {g}, {p}") for p in ["s2","s4"] for g in ["T","N"])]:
        keys = [prefix+"."+k for k in ("mean_diff","ci_low","ci_high")]
        lower,upper = map(float, map(value,keys[1:]))
        status = "SUPPORTED" if upper<0 else "UNDERPOWERED" if lower<=0<=upper and ".T." in prefix else "NOT SUPPORTED"
        claim(label,keys,status,f"Post hoc paired per-drug difference {value(keys[0])}; CI [{value(keys[1])}, {value(keys[2])}].")
    keys = [f"stats.s2.{cmp}.drug.ci_high" for cmp in ("C1 vs C0","C1a vs C0","C1b vs C0","C2 vs C0","C3 vs C0","C3 vs C1")]
    claim("Drug features versus architecture on s2",keys,"SUPPORTED",
          "Feature-augmented flat models with descriptors show a gain. The MACCS-only and architecture-only contrasts do not establish a gain; the incremental architecture effect with all features is uncertain. No causal partition.")
    claim("Beats the original paper",["main.s1.C0.rmse_mean","original.rmse"],"NOT SUPPORTED",
          f"C0 {value('main.s1.C0.rmse_mean')} versus published {value('original.rmse')}; no like-for-like test or established cause.")
    if "verdict.H4" not in ledger:
        lines.append("\nexplainability: not available")
    (PAPER/"claims_allowed.md").write_text("\n".join(lines)+"\n",encoding="utf8")

    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    blocks = json.loads(Path("data/processed/blocks.json").read_text())["counts"]
    features = pq.ParquetFile("data/processed/drug_features.parquet").schema.names
    audit = AUDIT.read_text(encoding="utf8").splitlines()
    facts = [
        "PathDSP drug–cell responses (negative log IC50). "+value("audit.A2").split("PASS | ")[1].strip("| ")+" — `results_audit/audit_report.md`, A2; `src/stats.py`.",
        f"Feature block sizes: {blocks}. EXP has {blocks['exp']} of {blocks['mut']} pathways. — `data/processed/blocks.json`.",
        f"Added {sum(c.startswith('maccs_') for c in features)} MACCS bits and {sum(c.startswith('desc_') for c in features)} descriptors alongside original CHEM. C0/C2 use original features; C1/C3 add both families; C1a adds MACCS, C1b descriptors. — `data/processed/drug_features.parquet`; `src/train.py`.",
        f"Random pair, drug-, cell- and scaffold-blind folds respectively: {cfg['folds']}; seeds {cfg['seeds']}. Grouped drug/cell folds replace leave-one-out. — `configs/config.yaml`, `src/splits.py`; original paper cited in `results_final/original_paper_excerpt.txt`.",
        *[line[2:]+" — `results_audit/audit_report.md`." for line in audit if line.startswith("- **")],
        *[f"{k} defaults: {cfg[k]}. — `configs/config.yaml`." for k in ("baseline","x_model")],
        f"Validation fraction {cfg['val_fraction']}; fit-only z-score, low-SD cutoff {cfg['scaler_std_eps']}, clipping at ±{cfg['scaler_clip']}. — `configs/config.yaml`; `src/train.py`.",
        "Metrics: RMSE, MAE, R-squared, Pearson and Spearman. Paired Wilcoxon signed-rank tests, paired bootstrap intervals and Holm adjustment for the designated family. — `src/metrics.py`; `src/stats.py`.",
        f"Bootstrap resamples {cfg['stats']['bootstrap_resamples']}, bootstrap seed {cfg['stats']['bootstrap_seed']}; minimum group size {cfg['stats']['min_group_rows']}. — `configs/config.yaml`.",
        "Original fingerprint check: "+"; ".join((TABLES/"smiles_check.txt").read_text().splitlines()[::3])+" — `results/tables/smiles_check.txt`.",
        f"C0 random-split RMSE {value('main.s1.C0.rmse_mean')} versus published {value('original.rmse')}; cause not established. — `results/tables/table_main.csv`; `results_final/original_paper_excerpt.txt`.",
        "Scaffold-blind and twin analyses were post hoc. — `RULES.md` (prespecified hypotheses); `src/twin.py`; `results/tables/s4_similarity_bins.csv`.",
        value("verdict.H2")+" — `results/tables/verdict.txt`.",
        value("a12.disclosure")+" — `results_audit/audit_report.md`.",
        "Upstream cell features were computed unsupervised on all cells (investigator disclosure); downstream scaling uses fit rows only. — `results_final/README.md` (investigator disclosure); `src/train.py`.",
        "Attributions are associations, not causal effects. — `src/ex_attribution.py`.",
    ]
    (PAPER/"methods_facts.md").write_text("\n".join("- "+s for s in facts)+"\n",encoding="utf8")
    limits = [
        "Drug-blind runs vary across reruns; A12 failed at the original tolerance (`a12.disclosure`, audit A12).",
        "Incomplete authors-settings coverage and single seed (audit A4; `authors.s1.folds`).",
        "Sparse drugs excluded from paired estimates (`audit.A8`); near-duplicate DG profiles present (`audit.A11`).",
        "Cell-blind relative improvement missed the threshold (`verdict.H2`).",
        "Twin-stratum intervals include zero (`twin.s2.T.C3 vs C0.ci_high`, `twin.s4.T.C3 vs C0.ci_high`); scaffold-blind comparisons are post hoc (`stats.s4.C3 vs C0.drug.mean_diff`).",
        "No like-for-like comparison to the published result (`original.rmse`, `main.s1.C0.rmse_mean`).",
        "Feature and architecture comparisons are predictive contrasts; loss, dropout and weight decay differ (audit A7).",
    ]
    (PAPER/"limitations.md").write_text("\n".join("- "+s for s in limits)+"\n\nSources: `paper_package/claims_ledger.csv`; `results_audit/audit_report.md`.\n",encoding="utf8")
