# PathDSP-X Project Rules (Prompt P0)

You are my coding agent for a bioinformatics ML project called `pathdsp_x`.
Rules you must follow in every task:

1. **Language & Style**: Python 3.10+. Type hints, docstrings, no notebooks except `colab_runner.ipynb`.
2. **Layout**: Repository layout exactly as in the `Layout` section below (create missing folders).
3. **Configuration**: All hyperparameters live in `configs/config.yaml`. No magic numbers in code.
4. **Determinism**: Set `random`, `numpy`, and `torch` seeds from the config; log the seed.
5. **NO DATA LEAKAGE**: Scalers, descriptor filters, and early-stopping sets are fitted using training rows/drugs/cells of the current fold ONLY.
6. **Experiment Logging**: Every experiment run appends exactly one row to `results/runs.csv` with columns:
   `config, protocol, fold, seed, n_train, n_test, mae, rmse, r2, pearson, spearman, epochs, seconds, sec_per_epoch`.
   Before running, skip any `(config, protocol, fold, seed)` already present (resumable).
7. **Predictions**: Save per-row test predictions to `results/preds/{config}_{protocol}_{seed}.parquet` with columns `drug, cell, fold, y_true, y_pred`.
8. **Testing**: Write a pytest test for every module named. Tests must pass with `pytest -q`.
9. **Data Integrity**: Never edit files in `data/raw`. Never download data silently: print URL and file size.
10. **Fail-Fast**: If anything in instructions is ambiguous or a file does not match what is described, STOP and print a clear error message instead of guessing.

## Layout

```text
pathdsp_x/
  RULES.md
  requirements.txt
  configs/config.yaml
  data/raw/
  data/processed/ (blocks.json, drug_features.parquet, splits.parquet)
  src/io_blocks.py
  src/drug_feats.py
  src/splits.py
  src/metrics.py
  src/models.py
  src/train.py
  src/run_experiments.py
  src/stats.py
  src/explain.py
  tests/
  results/runs.csv
  results/preds/
  results/figures/
  results/tables/
  colab_runner.ipynb
```

## Hypotheses

- **H1 (primary)**: Drug-blind 5-fold CV (S2), per-drug RMSE paired over drugs (C3 vs C0) — Mean RMSE reduced by >= 5% relative AND 95% bootstrap CI of the difference excludes 0.
- **H2**: Cell-blind 5-fold CV (S3), per-cell RMSE paired over cells (C3 vs C0) — Mean RMSE reduced by >= 3% relative AND 95% bootstrap CI excludes 0.
- **H3 (non-inferiority)**: Random 10-fold CV (S1) — RMSE not worse than baseline C0 by more than 0.01 absolute.
- **H4 (explainability kept)**: Spearman of SHAP importances (C0 vs C3) >= 0.5 on 500 shared rows; ALK1 pathway appears in top-10 for >= 2 of 4 BET inhibitors in at least one model (skipped in fast mode).

## Algorithm 4.A (Block Identification)

1. For every feature column `f`:
   - `within_drug_var(f)` = mean over drugs of `Var(f among rows of that drug)` (`ddof=0`)
   - `within_cell_var(f)` = mean over cells of `Var(f among rows of that cell)` (`ddof=0`)
2. `drug_level = {f : within_drug_var(f) <= 1e-12}`, `cell_level = {f : within_cell_var(f) <= 1e-12}`. Assert disjoint.
3. If column names carry modality prefixes/suffixes (`chem`/`fingerprint`, `dg`, `exp`, `mut`, `cnv`/`copy`), use them and verify agreement with step 2. Otherwise:
   - `CHEM` = columns in `drug_level` whose unique values are a subset of `{0, 1}`
   - `DG` = remaining `drug_level` columns
   - `cell_level` split into `EXP`, `MUT`, `CNV` in file order, 196 columns each (`order_assumed: true`).
4. Assert `|CHEM| == 256`, `|DG| == 196`, `|cell_level| == 588` (else raise with counts and apply Decision Rule R2).
