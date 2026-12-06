# PathDSP-X workbench audit and release checks

## Findings before changes

- **Architecture:** `src/` runs PyTorch experiments and attribution; `configs/`, `data/processed/`, the result directories, and `paper_package/` hold inputs, fold definitions and provenance. FastAPI serves predictions using a separate implementation of the model architecture, the saved fold scaler, and compact drug/cell feature stores. React uses JSON, session cookies and a CSRF header. Persistence is SQLite natively and PostgreSQL in Compose.
- **Already working:** all 31 original tests passed in the existing environment, including a real C3 API regression. The raw research table, processed features, stored predictions, and the ignored C3 checkpoint exist locally. There is no dataset-upload endpoint: the inference workflow selects precomputed profiles.
- **Backend errors:** the workstation Conda interpreter can abort on conflicting OpenMP libraries when PyTorch is imported before pandas. The prior Compose backend log records successful startup and 404s on `/v1/models`, which is not a PathDSP route. The old container exited with code 255, no recorded engine error and no OOM flag. There was no traceback establishing the cause of that exit.
- **Release blockers:** Compose allowed demo readiness, disabled secure cookies, supplied example credentials, and passed a build-time Vite variable at runtime. The preview server defaulted to a loopback proxy inside its own container. SHAP was absent from backend requirements. Broad Docker COPY rules could package the working SQLite database; the clean checkout alone also lacks the model. Some required auth, migration, and UI files were untracked in the supplied working tree.
- **Integration defects:** CORS excluded the history DELETE method. Logout discarded cookies without revoking sessions. The emailed reset link had no matching UI route. The frontend retained the previous user's active result and could submit a different drug/cell than the filtered selectors displayed. Model descriptions misstated MACCS and descriptor counts.

## ML verification

Tang & Gottlieb (2021), [doi:10.1038/s41598-021-82612-7](https://doi.org/10.1038/s41598-021-82612-7), describe Morgan fingerprints, drug-target network enrichment, expression ssGSEA, mutation and CNV network enrichment, a flat FNN, and SHAP. Their Methods describe 196 EXP pathways. The supplied PathDSP-X table has **187 EXP**; serving accepts this trained shape. The C3 model adds chemical descriptors and separate modality encoders with explicit drug–cell interaction. The API consumes previously computed enrichments; it does not run STRING diffusion, ssGSEA, or network permutation tests on demand.

| Served feature columns | Count | Verification against existing research input |
|---|---:|---|
| Morgan | 256 | All processed table rows matched |
| MACCS / RDKit descriptors | 166 / 177 | All 144 drug profiles matched |
| DG-Net | 196 | All processed table rows matched |
| EXP / MUT-Net / CNV-Net | 187 / 196 / 196 | All processed table rows matched |

The reference table contains 37,732 pairs and 319 cell lines. For `C3_s2_11_f0.pt` the expected input width is 1,374. Running the model in batches with the serving columns and saved scaler on all **7,912** fold-0 rows produced maximum absolute difference **1.1921e-6** versus `results_ex/preds/C3_s2_11_ex.parquet`. The authenticated API regression separately exercises the actual single-row assembler. No training run, upstream enrichment recomputation, or paper-performance reproduction was performed. The frozen research audit's A12 retraining discrepancy and missing verifiable H4 verdict remain limitations.

## Verification results

| Check | Result |
|---|---|
| New Python 3.12 environment, documented research + backend requirements | Installed; `pip check` passed |
| Full Python suite including auth, APIs, models, feature engineering, training helpers and frozen artifact integrity | 33 passed; one Starlette TestClient deprecation warning |
| Frontend clean install, production build, dependency audit | Passed; 0 reported npm advisories after updating Vite |
| Local Docker stack, CPU model, PostgreSQL and same-origin static frontend | Readiness passed; actual HTTP prediction and history retrieval succeeded |
| Chrome user flow | Registration → pair selection → prediction → pathway inspection → history → reopen → logout passed |
| Example result | `AT13148` / `SIDM00003`: `-1.662305` on the response scale, `45.952049 µM`, `shap.GradientExplainer`, 20 top pathway entries |
| Error handling | Missing model (503), invalid input (422), unknown entity (422), unauthenticated access (401), missing CSRF (403), cross-owner access (404), rate limiting (429), invalid/used reset token handling tested |
| Deployment beyond the workstation | No authorized public host/domain configured. Public TLS, external ingress and live SMTP delivery unverified |

The deployed example uses a single cross-validation checkpoint for research inference. Its zero-baseline local SHAP explanation is distinct from the historical global results, and first-layer weight norms are not SHAP values.

## Files changed during stabilization

- **Backend:** `backend/app/main.py`, `api/deps.py`, `api/routes/auth.py`, `core/{config,errors,security}.py`, `database/db.py`, `ml/{feature_processor,model_loader}.py`, `schemas/prediction.py`, and `services/{email_service,prediction_service}.py` (paths after `main.py` relative to `backend/app/`). These changes cover request validation, model readiness, bounded inference, session revocation, reset transactions, and error responses. `backend/tests/test_api.py` checks the reference prediction, genuine SHAP and failure paths.
- **Frontend:** `frontend/src/App.jsx`, `services/api.js`, `components/StatusBadge.jsx`, `pages/{AuthPages,HistoryPage,PredictWorkspacePage,LandingPage,MethodologyPage,AboutPage}.jsx` (relative to `frontend/src/`), plus `frontend/package.json` and `frontend/package-lock.json`.
- **Packaging and operation:** `.dockerignore`, `.env.example`, `docker-compose.yml`, `backend/Dockerfile`, `backend/requirements.txt`, `backend/requirements-linux-cpu.lock`, `frontend/Dockerfile`, `frontend/nginx.conf`, `README.md`, `WEB_APP_README.md`, `BACKEND_DEPLOYMENT.md`, and this audit. The existing `.gitignore` already excludes local secrets and databases.

An intermediate browser check caught that an empty cell search still enabled submission; the rebuilt frontend passed the same check, including a second login after logout. A clean-suite launch attempted before package installation completed failed collection; the completed installation passed all tests. Re-running schema initialization twice against a temporary copy of the existing SQLite database preserved its prediction count.
