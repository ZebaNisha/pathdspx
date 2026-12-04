| claim | supported by (ledger key) | status | wording limits |
|---|---|---|---|
| H1 | `verdict.H1` (results/tables/verdict.txt) | SUPPORTED | H1 (s2 C3 vs C0, >= 5.0% rel reduction & 95% CI < 0): met \| C0=0.9747, C3=0.8696, diff=-0.1052 (-10.79%), 95% CI=[-0.1616, -0.0467], p=4.351e-05, holm_p=1.740e-04 |
| H2 | `verdict.H2` (results/tables/verdict.txt) | NOT SUPPORTED | H2 (s3 C3 vs C0, >= 3.0% rel reduction & 95% CI < 0): not met \| C0=0.5957, C3=0.5781, diff=-0.0176 (-2.95%), 95% CI=[-0.0258, -0.0096], p=6.623e-05, holm_p=1.987e-04 |
| H3 | `verdict.H3` (results/tables/verdict.txt) | SUPPORTED | H3 (s1 C3 vs C0, C3 - C0 <= 0.01): met \| C0=0.4211, C3=0.4061, diff=-0.0150 (-3.56%), 95% CI=[-0.0169, -0.0130], p=1.953e-03, holm_p=1.953e-03 |
| Secondary | `verdict.Secondary` (results/tables/verdict.txt) | SUPPORTED | Secondary (s2 C1 vs C0, >= 5.0% rel reduction & 95% CI < 0): met \| C0=0.9747, C1=0.8926, diff=-0.0821 (-8.43%), 95% CI=[-0.1248, -0.0382], p=1.569e-04, holm_p=3.139e-04 |
| Scaffold-blind robustness | `stats.s4.C3 vs C0.drug.mean_diff` (results/tables/table_stats.csv); `stats.s4.C3 vs C0.drug.ci_low` (results/tables/table_stats.csv); `stats.s4.C3 vs C0.drug.ci_high` (results/tables/table_stats.csv) | SUPPORTED | Post hoc paired per-drug difference -0.08431049880037203; CI [-0.14645141515115379, -0.018854903854640743]. |
| Twin group T, s2 | `twin.s2.T.C3 vs C0.mean_diff` (results_audit/twin_stratified.csv); `twin.s2.T.C3 vs C0.ci_low` (results_audit/twin_stratified.csv); `twin.s2.T.C3 vs C0.ci_high` (results_audit/twin_stratified.csv) | UNDERPOWERED | Post hoc paired per-drug difference -0.05000313887636074; CI [-0.15180356038830786, 0.052342936200352186]. |
| Twin group N, s2 | `twin.s2.N.C3 vs C0.mean_diff` (results_audit/twin_stratified.csv); `twin.s2.N.C3 vs C0.ci_low` (results_audit/twin_stratified.csv); `twin.s2.N.C3 vs C0.ci_high` (results_audit/twin_stratified.csv) | SUPPORTED | Post hoc paired per-drug difference -0.11396366430287996; CI [-0.17914363965253202, -0.051991459418188675]. |
| Twin group T, s4 | `twin.s4.T.C3 vs C0.mean_diff` (results_audit/twin_stratified.csv); `twin.s4.T.C3 vs C0.ci_low` (results_audit/twin_stratified.csv); `twin.s4.T.C3 vs C0.ci_high` (results_audit/twin_stratified.csv) | UNDERPOWERED | Post hoc paired per-drug difference -0.030157749365178232; CI [-0.15825219279547909, 0.09340991457141284]. |
| Twin group N, s4 | `twin.s4.N.C3 vs C0.mean_diff` (results_audit/twin_stratified.csv); `twin.s4.N.C3 vs C0.ci_low` (results_audit/twin_stratified.csv); `twin.s4.N.C3 vs C0.ci_high` (results_audit/twin_stratified.csv) | SUPPORTED | Post hoc paired per-drug difference -0.09295673610515087; CI [-0.1646055722200624, -0.021228677839867514]. |
| Drug features versus architecture on s2 | `stats.s2.C1 vs C0.drug.ci_high` (results/tables/table_stats.csv); `stats.s2.C1a vs C0.drug.ci_high` (results/tables/table_stats.csv); `stats.s2.C1b vs C0.drug.ci_high` (results/tables/table_stats.csv); `stats.s2.C2 vs C0.drug.ci_high` (results/tables/table_stats.csv); `stats.s2.C3 vs C0.drug.ci_high` (results/tables/table_stats.csv); `stats.s2.C3 vs C1.drug.ci_high` (results/tables/table_stats.csv) | SUPPORTED | Feature-augmented flat models with descriptors show a gain. The MACCS-only and architecture-only contrasts do not establish a gain; the incremental architecture effect with all features is uncertain. No causal partition. |
| Beats the original paper | `main.s1.C0.rmse_mean` (results/tables/table_main.csv); `original.rmse` (results_final/original_paper_excerpt.txt) | NOT SUPPORTED | C0 0.42113125633074355 versus published 0.35; no like-for-like test or established cause. |

<!-- freeze-ex -->
| claim | supported by (ledger key) | status | wording limits |
|---|---|---|---|
| Explainability H4 | — | NOT AVAILABLE | DG-Net features are constant within a drug; ranks are associations, not causal effects. |
| Block sensitivity | — | NOT AVAILABLE | Descriptive permutation differences in held-out predictions. |
| Pathway importance | — | NOT AVAILABLE | DG-Net features are constant within a drug; ranks are associations, not causal effects. |
| Drug-feature importance | — | NOT AVAILABLE | Descriptive permutation differences in held-out predictions. |
| Seed stability | — | NOT AVAILABLE | Report observed pairwise rank correlations; no stability threshold. DG-Net features are constant within a drug; ranks are associations, not causal effects. |
| JQ1 case study | — | NOT AVAILABLE | Low-support. Within-entity descriptive ranks. DG-Net features are constant within a drug; ranks are associations, not causal effects. |
| I-BET-762 case study | — | NOT AVAILABLE | Within-entity descriptive ranks. DG-Net features are constant within a drug; ranks are associations, not causal effects. |
| OTX015 case study | — | NOT AVAILABLE | Within-entity descriptive ranks. DG-Net features are constant within a drug; ranks are associations, not causal effects. |
| RVX-208 case study | — | NOT AVAILABLE | Within-entity descriptive ranks. DG-Net features are constant within a drug; ranks are associations, not causal effects. |
| SIDM00482 case study | — | NOT AVAILABLE | Within-entity descriptive ranks. DG-Net features are constant within a drug; ranks are associations, not causal effects. |

explainability: not available
