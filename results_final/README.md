# PathDSP-X paper snapshot

`results/` contains stored runs and predictions, regenerated statistics and figures, and historical transfer artifacts. Nested explainability copies and their archives are excluded. `results_audit/` is the stored audit. The nested checkpoint bundle was copied to top-level `results_ex/` and verified before attribution. The snapshot contains its non-checkpoint files. Model checkpoints are excluded. `configs/` and `data/processed/` contain the configuration, feature definitions, features, splits and SMILES cache. Paths in the paper ledger are relative to the project root.

`MANIFEST.csv` covers every snapshot file except itself (a file cannot contain its own SHA-256). `ENVIRONMENT.txt` records package versions and `pip freeze`; `../requirements.lock` pins installed distribution versions. `PREFLIGHT.txt` records the initial working tree. `step2_hashes.csv` records both protected-file digests. `regenerated_baselines.csv` records differences in the temporary report copy. Only the regenerated tables and figures were published. All original prediction files were retained.

## Commands and provenance

Executed during evaluation: `python -m pytest -q` and `python -m src.make_report --tag matched --authors-tag authors`. The report ran against a temporary copy because it rewrites trivial-baseline prediction files. `python -m src.freeze_report` documents that isolation. No experiment block was launched.

Historical shell transcripts are missing. The following are **equivalent commands reconstructed from the observed grid**, not a record of the exact invocations. Sources: `results/runs_matched.csv`, `results/runs_authors.csv`, `results/ab_results/runs_ab.csv`, `results_audit/audit_report.md` (matched overrides), `src/run_experiments.py`, `src/ex_attribution.py` (expected checkpoint grid). The final ablation rows use the `matched` tag. The ex commands describe the intended checkpoint grid only; the copied ex run log identifies the saved runs.

```text
python -m src.run_experiments --configs C0 C1 C2 C3 --protocols s1 s2 s3 --seeds 11 22 33 --tag matched --batch 128 --lr 0.001 --max_epochs 300 --patience 20
python -m src.run_experiments --configs C0 --protocols s2 s3 --seeds 11 --tag authors
python -m src.run_experiments --configs C0 --protocols s1 --seeds 11 --folds 0 1 2 3 --tag authors
python -m src.run_experiments --configs C0 C1 C3 --protocols s4 --seeds 11 22 33 --tag matched --batch 128 --lr 0.001 --max_epochs 300 --patience 20
python -m src.run_experiments --configs C1a C1b --protocols s2 s4 --seeds 11 22 33 --tag ab --batch 128 --lr 0.001 --max_epochs 300 --patience 20
python -m src.run_experiments --configs C0 C3 --protocols s2 --seeds 11 22 33 --tag ex --save_models --batch 128 --lr 0.001 --max_epochs 300 --patience 20
python -m src.run_experiments --configs C0 C3 --protocols s3 --seeds 11 --tag ex --save_models --batch 128 --lr 0.001 --max_epochs 300 --patience 20
```

## Gates not rerun

- `src.audit` was not executed by agreement. Stored check statuses were verified. **A12 not rerun**; its documented failure and tolerance remain unchanged.
- `src.twin` reused: the stored twin-stratified CSV is newer than `results/runs_matched.csv`.

Investigator disclosures supplied with the freeze: scaffold-blind and twin analyses were post hoc; upstream cell features were computed unsupervised on all cells. These statements concern analysis design and upstream processing, not fold-specific scaler fitting. No further experiments after release commit.

## Saved-model attribution

`python -m src.ex_attribution --ex-dir results_ex` ran on copied checkpoints. See `results_ex/freeze_report.txt` for status, attribution method, ranks, provenance and missing items.
