- Drug-blind runs vary across reruns; A12 failed at the original tolerance (`a12.disclosure`, audit A12).
- Incomplete authors-settings coverage and single seed (audit A4; `authors.s1.folds`).
- Sparse drugs excluded from paired estimates (`audit.A8`); near-duplicate DG profiles present (`audit.A11`).
- Cell-blind relative improvement missed the threshold (`verdict.H2`).
- Twin-stratum intervals include zero (`twin.s2.T.C3 vs C0.ci_high`, `twin.s4.T.C3 vs C0.ci_high`); scaffold-blind comparisons are post hoc (`stats.s4.C3 vs C0.drug.mean_diff`).
- No like-for-like comparison to the published result (`original.rmse`, `main.s1.C0.rmse_mean`).
- Feature and architecture comparisons are predictive contrasts; loss, dropout and weight decay differ (audit A7).

Sources: `paper_package/claims_ledger.csv`; `results_audit/audit_report.md`.
