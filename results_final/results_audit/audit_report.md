# PathDSP-X Audit Report

| Check | Status | Key Numbers / Details |
| :--- | :---: | :--- |
| A1 Environment | PASS | pytest='21 passed in 21.07s' (rc=0); git_commit=b7aa7e0b58e3b9b4f4f6c62a2dcf05b48bf274d7; working_tree=dirty (12 entries); snapshot=results_audit\config_snapshot.yaml |
| A2 Data integrity | PASS | rows=37732, drugs=144, cells=319, dup_pairs=0, nonfinite_feat=0, nonfinite_resp=0, blocks={'chem': 256, 'dg': 196, 'exp': 187, 'mut': 196, 'cnv': 196} (total=1031), drug_features=(144, 343, nonfinite=0), drugs_match=True |
| A3 Split integrity | PASS | errors=0 ([]); s1: n_test=[3773,3774] (mean=3773.2); s2: n_test=[6667,8180] (mean=7546.4); s3: n_test=[7190,7773] (mean=7546.4); s4: n_test=[6923,8086] (mean=7546.4) |
| A4 Run completeness | PASS | matched_rows=345 (expected 345), dup=0, nan=0, errors=0 ([]); authors_present=14 (seed 11), authors_missing_from_s1_s3=6 [('s1', 4, 11), ('s1', 5, 11), ('s1', 6, 11), ('s1', 7, 11), ('s1', 8, 11), ('s1', 9, 11)] |
| A5 Metric recomputation | PASS | checked_runs=345, global_max_abs_diff=6.661e-16 (tol=1e-5) |
| A6 Leakage in real runs | PASS | blind_fold_leaks=0, scaler_unit_check_max_diff=0.000e+00 |
| A7 Config consistency | PASS | baseline_wd=1e-05, x_model_wd=0.0001; runs_matched epochs=[21, 115] (<=300), sec_per_epoch=[0.4186, 4.0665]; note: batch/lr/max_epochs/patience are CLI args not persisted in runs_matched.csv |
| A8 Statistics recompute | PASS | paired_drugs=138, excluded_lt10=6 ['BI-2536', 'Doramapimod', 'JQ1', 'NU7441', 'Ribociclib', 'ZM447439'], max_diff_vs_table_stats=2.776e-17, holm_max_diff=0.000e+00 |
| A9 Trivial baselines | PASS | checked=9 baselines (seed 11), max_pred_diff=0.000e+00 |
| A10 Aggregation labels | PASS | wrote 5 definitions to results_audit\aggregation_table.csv |
| A11 Near-duplicate drugs | PASS | pairs_ge_0.8=0, identical_can_smiles=0, identical_chem=0, identical_dg=11; s2_seed11_test_drugs_with_train_sim_ge_0.8=[f0:0/29, f1:0/29, f2:0/29, f3:0/29, f4:0/28] |
| A12 Reproducibility spot check | FAIL | C0: stored=1.009209, rerun=1.025717, diff=0.016508; C3: stored=0.974425, rerun=0.936497, diff=0.037928 (tol=0.03) |
| A13 Sanity ranges | PASS | outside_[-6,6]=0; rmse_vs_nrows_corr: C0_s2(pearson=0.0261, spearman=0.0557), C3_s2(pearson=-0.0108, spearman=0.1759) |

## A6 Scaler Inspection (`src/train.py`)

```python
54: def fit_and_apply_scaler(
55:     x_fit: np.ndarray,
56:     x_val: np.ndarray,
57:     x_test: np.ndarray,
58:     std_eps: float,
59:     clip_val: float | None,
60: ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
61:     """Fit z-score scaler on fit rows only, zero constant columns, and optionally clip."""
62:     mean = x_fit.mean(axis=0)
63:     std = x_fit.std(axis=0, ddof=0)
64:     low_std = std < std_eps
65:     safe_std = np.where(low_std, 1.0, std)
66: 
67:     def _transform(arr: np.ndarray) -> np.ndarray:
68:         scaled = (arr - mean) / safe_std
69:         if np.any(low_std):
70:             scaled[:, low_std] = 0.0
71:         if clip_val is not None:
72:             scaled = np.clip(scaled, -clip_val, clip_val)
73:         return scaled.astype(np.float32)
74: 
75:     return _transform(x_fit), _transform(x_val), _transform(x_test)
...
323:     raw_clip = cfg["scaler_clip"]
324:     clip_val = None if raw_clip is None else float(raw_clip)
325:     x_fit, x_val, x_test = fit_and_apply_scaler(
326:         x_fit_raw,
327:         x_val_raw,
328:         x_test_raw,
329:         std_eps=float(cfg["scaler_std_eps"]),
330:         clip_val=clip_val,
331:     )
```

## A7 Disclosure: Differences Between C0/C1/C1a/C1b and C2/C3

- **Architecture**: `C0`/`C1`/`C1a`/`C1b` use `BaselineFNN` (flat MLP `[1000, 800, 500, 100]` with ReLU); `C2`/`C3` use `PathDSPX` (modality-specific Linear+LayerNorm+GELU encoders with `enc_dim=128`, drug/cell projections, explicit `[d, c, d*c, |d-c|]` interaction, and MLP head `[256, 64]`).
- **Loss function**: `C0`/`C1`/`C1a`/`C1b` use `MSELoss`; `C2`/`C3` use `HuberLoss(delta=1.0)`.
- **Weight decay**: `C0`/`C1`/`C1a`/`C1b` use `1e-5`; `C2`/`C3` use `1e-4`.
- **Dropout**: `C0`/`C1`/`C1a`/`C1b` use `0.1`; `C2`/`C3` use `drug_dropout=0.3` and `dropout=0.2`.
- **Matched training schedule**: All matched runs (`C0..C3`, `C1a`, `C1b`) were invoked with CLI overrides `--batch 128 --lr 0.001 --max_epochs 300 --patience 20` (note: CLI override values are not stored as columns in `runs_matched.csv`; `epochs <= 300` is verified directly from `runs_matched.csv`).

AUDIT FAILED

## A12 documented limitation

- C0 `s2` fold `0` seed `11` stored `1.009209` vs rerun `1.025717` (difference `0.016508`).
- C3 `s2` fold `0` seed `11` stored `0.974425` vs rerun `0.936497` (difference `0.037928`, ~`0.038`).
- Single drug-blind runs vary by up to about `0.04` RMSE between hardware/reruns, so conclusions rest on multi-seed paired tests.
- The A12 tolerance (`0.03`) was not changed after the fact.

## Additional Audit Disclosures

- **6 drugs excluded from per-drug statistics (`<10` test rows)**: `BI-2536`, `Doramapimod`, `JQ1`, `NU7441`, `Ribociclib`, `ZM447439`.
- **Authors' baseline coverage (`runs_authors.csv`)**: covers `s2` and `s3` only (`s1` has folds `0-3` only, missing folds `4-9`).
