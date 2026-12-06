# PathDSP-X — Pathway-Enriched Drug Sensitivity Prediction (Extended)

PathDSP-X is an end-to-end research and web software platform for predicting anticancer drug response in tumor cell lines (`-log10(IC50)`) and explaining local predictions at the modality and biological pathway levels. It combines an audited PyTorch research training and evaluation pipeline (`src/`) with a production-ready FastAPI + React web workbench (`backend/`, `frontend/`).

---

## 1. Project Overview & Problem Statement

Standard drug-sensitivity deep neural networks often perform well when tested on random splits of known drugs, yet degrade sharply when asked to predict responses for **unseen drugs** or **novel chemical scaffolds**. PathDSP-X investigates this gap on the Genomics of Drug Sensitivity in Cancer (GDSC) benchmark (`37,732` drug–cell pairs across `144` drugs and `319` cancer cell lines) by:

- Augmenting 256-bit chemical fingerprints with 166 MACCS structural keys and 177 RDKit 2D physicochemical descriptors (`599` drug chemical features).
- Encoding drug chemistry, drug-target network pathways (`DG-Net`), and cell-line omics pathways (`EXP`, `MUT-Net`, `CNV-Net`) through dedicated **modality-wise encoders** with explicit `[d, c, d * c, |d - c|]` interaction modeling and Huber regression (`C3`).
- Enforcing strict fold-isolated z-score scaling and evaluating random (`s1`), drug-blind (`s2`), cell-blind (`s3`), and Murcko scaffold-blind (`s4`) protocols.
- Providing an authenticated web workbench for interactive inference and local attribution inspection.

> **Research-Use Disclaimer:** PathDSP-X is a computational research tool. It is **not** clinically validated and must **not** be used for medical diagnosis or patient treatment decisions.

---

## 2. Key Features

- **Audited Research Pipeline (`src/`)**: Leakage-free splitting (`s1`–`s4`), train-only scaler fitting, automated ablation suite (`C0`, `C1`, `C1a`, `C1b`, `C2`, `C3`), paired Wilcoxon + 2,000-resample bootstrap statistics, DG-twin stratification, and SHA-256 manifest verification.
- **Trained `C3` Inference Engine (`backend/`)**: Loads the `C3_s2_11_f0.pt` PyTorch checkpoint (`1,374` features) once at startup, runs under `torch.inference_mode()`, and matches stored research predictions (`max diff <= 1.2e-6`).
- **Disclosed Local Explanations**: Computes local signed attributions via `shap.GradientExplainer` (or discloses `integrated_gradients_50_steps` when falling back), alongside modality block shares and non-blocking failure handling.
- **Mandatory Authentication & Ownership**: Argon2id password hashing, HTTP-only JWT session cookies, double-submit CSRF protection, per-endpoint rate limiting, optional SMTP password recovery, and strictly user-scoped prediction/explanation storage.
- **Interactive Web Workbench (`frontend/`)**: Public landing page & methodology documentation, protected prediction workspace with searchable drug/cell selectors, pathway filters, interactive diverging attribution bars, and personal history.

---

## 3. Scientific Background & Accessibility Guide

- **What is a cancer cell line?** A population of tumor cells derived from a human cancer sample and grown in the laboratory (`319` GDSC cell lines identified by Sanger Cell Line IDs such as `SIDM00482`), profiled here via pathway enrichment across transcriptomics, somatic mutations, and copy-number variations.
- **What do `IC50` and predicted `-log10(IC50)` mean?** `IC50` is the drug concentration required to inhibit 50% of cell viability. Under the GDSC convention used by Tang & Gottlieb (2021), the model predicts `y = -log10(IC50 in uM)`, where higher `y` indicates lower `IC50` (higher predicted sensitivity), derived as `IC50 (uM) = 10^(-y)`. No universal binary threshold classifies "sensitive" vs. "resistant".
- **What are the five feature groups (`1,374` total in `C3`)?**
  1. `CHEM` (`256` Morgan bits + `166` MACCS keys + `177` RDKit 2D descriptors = `599` features, drug-level)
  2. `DG-Net` (`196` NetPEA drug-target PPI pathways, constant within each drug)
  3. `EXP` (`187` ssGSEA gene expression pathways, cell-level)
  4. `MUT-Net` (`196` co-expression-weighted mutation pathways, cell-level)
  5. `CNV-Net` (`196` GISTIC copy-number pathways, cell-level)
- **How do pathway-level explanations and SHAP work?** Local attributions quantify how each input feature shifted a specific prediction up (`+`, higher predicted sensitivity) or down (`-`, lower predicted sensitivity) relative to a zero reference in scaled space. **Important:** Feature attributions represent associative model sensitivities, not causal biological mechanisms.
- **Precomputed Features vs. Online Enrichment:** The web backend retrieves **precomputed** chemical and pathway features from `backend/data/drug_store.parquet` (`144` drugs) and `backend/data/cell_store.parquet` (`319` cells). Raw dataset uploads and on-demand ssGSEA / STRING PPI diffusion are **not** implemented (planned for future work).

---

## 4. Benchmark Summary (Matched Protocols)

| Protocol | `C0` Base RMSE | `C3` PathDSP-X RMSE | Paired Contrast (`C3 vs C0`) | Pre-Registered Verdict |
| :--- | :---: | :---: | :--- | :--- |
| **`s1` Random (10-fold, 30 runs)** | `0.4211 ± 0.0086` | `0.4061 ± 0.0080` | `-0.0150` (`-3.56%`, Holm `p=1.95e-3`) | **H3 Met** (`<= 0.01`) |
| **`s2` Drug-blind (5-fold, 15 runs)** | `1.1194 ± 0.1691` | `1.0048 ± 0.1779` | Per-drug: `0.9747 -> 0.8696` (**`-10.79%`**, `p=1.74e-4`) | **H1 Met** (`>= 5%` & CI `< 0`) |
| **`s3` Cell-blind (5-fold, 15 runs)** | `0.6234 ± 0.0244` | `0.6002 ± 0.0207` | Per-cell: `0.5957 -> 0.5781` (**`-2.95%`**, `p=1.99e-4`) | **H2 Not Met** (`0.05%` below `3%` bar) |
| **`s4` Scaffold-blind (5-fold, 15 runs)** | `1.1193 ± 0.1143` | `1.0380 ± 0.1176` | Per-drug: `0.9746 -> 0.8903` (**`-8.65%`**, `p=5.64e-3`) | Post-hoc evaluation |

- Neither `C0-authors` (`0.4318` on `s1` folds `0-3`) nor `C3` (`0.4061`) reproduces the original Tang & Gottlieb (2021) published `0.35` RMSE on the `144`-drug public table (`9` drugs omitted relative to the paper's `153`-drug table). See [`paper_package/`](paper_package/) and [`WORKBENCH_AUDIT.md`](WORKBENCH_AUDIT.md).

---

## 5. Architecture & Technology Stack

- **Frontend (`frontend/`)**: React 18, Vite 6, custom scientific CSS design system, animated SVG pipeline hero, Nginx reverse proxy in Docker.
- **Backend (`backend/`)**: Python 3.10–3.12, FastAPI, Uvicorn, Pydantic v2, PyTorch (`inference_mode`), SHAP (`GradientExplainer` with 50-step Integrated Gradients fallback), Argon2id (`argon2-cffi`), PyJWT, SQLite (dev) / PostgreSQL (`psycopg[binary]`, production).
- **Research Pipeline (`src/`)**: PyTorch, RDKit, scikit-learn, SciPy, NumPy, Pandas, PyArrow, Matplotlib.

```text
pathdsp-x/
├── backend/                  # FastAPI production API, auth, SQL migrations, ML inference & SHAP
│   ├── app/
│   │   ├── api/routes/       # auth, system (/health, /drugs, /cell-lines), predictions
│   │   ├── core/             # env config, security (Argon2/JWT/CSRF), rate limiting, logging
│   │   ├── database/         # SQLite/PostgreSQL manager + migrations/001_initial.sql
│   │   ├── ml/               # PathDSPX loader, feature processor, C3 predictor, explainer
│   │   ├── schemas/          # Pydantic request/response contracts
│   │   └── services/         # prediction & SMTP email services
│   ├── data/                 # Compact serving feature stores (drug_store.parquet, cell_store.parquet)
│   └── tests/                # Auth, isolation, C3 parity, explainability, and readiness tests
├── frontend/                 # React + Vite web workbench + Nginx config
├── src/                      # Research pipeline (splits, training, stats, audit, twin, attribution)
├── configs/config.yaml       # Research hyperparameters and protocol settings
├── data/processed/           # Processed splits, block definitions, drug features, SMILES cache
├── paper_package/            # Reproducible paper numbers JSON, ledger CSV, tables, and figures
├── results_audit/            # Verification audit outputs and twin-stratified analysis
├── results_final/            # Frozen reproducible snapshot with SHA-256 MANIFEST.csv
├── docker-compose.yml        # PostgreSQL + FastAPI backend + Nginx/React frontend stack
└── .env.example              # Environment variable template
```

---

## 6. Prerequisites & Local Setup

- **Python** `3.10+` (`3.12` recommended for clean OpenMP/SHAP wheel compatibility on Windows/Linux)
- **Node.js** `20+` and `npm` (for local frontend dev/build)
- **Docker & Docker Compose** (optional, for containerized PostgreSQL stack)
- **Required checkpoint for real inference:** `results_ex/models/C3_s2_11_f0.pt` (excluded from Git; verified SHA-256 `df4bbf9821423b83ea5fc4028e0b7561ba05f32109874f2b8a0484bb815a7303`).

### Environment Configuration
Copy `.env.example` to `.env` (never commit `.env`):
```sh
cp .env.example .env
```
Key variables (see [`.env.example`](.env.example)):
- `PATHDSP_ENV`: `development` or `production` (`production` requires a strong 32+ char `PATHDSP_JWT_SECRET`).
- `PATHDSP_MODEL_MODE`: `auto`, `real`, or `demo`.
- `PATHDSP_MODEL_PATH`: path to `C3_s2_11_f0.pt`.
- `DATABASE_URL`: PostgreSQL URL in production; omit locally to use SQLite (`backend/data/predictions.db`). Schema initializes automatically on startup via [`001_initial.sql`](backend/app/database/migrations/001_initial.sql).
- `PATHDSP_CORS_ORIGINS` & `PATHDSP_FRONTEND_URL`: allowed frontend origin(s).
- `PATHDSP_SMTP_*`: optional SMTP settings for password recovery (recovery honestly reports unavailable if unset).

### Running Locally (Without Docker)
1. **Backend (`http://127.0.0.1:8000`)**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python -m pip install -r backend/requirements.txt
   $env:PATHDSP_MODEL_MODE = "real"
   .\.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
   ```
   Swagger documentation is available at `http://127.0.0.1:8000/docs`.

2. **Frontend (`http://localhost:5173`)**:
   ```powershell
   cd frontend
   npm ci
   npm run dev
   ```
   See [`WEB_APP_README.md`](WEB_APP_README.md) for additional local notes.

### Running with Docker Compose
```sh
docker compose up --build -d --wait
```
Open `http://localhost:5173` (Nginx proxies `/api`, `/health`, and `/docs` to `backend:8000` on the internal network; PostgreSQL persists data to the `pgdata` volume). See [`BACKEND_DEPLOYMENT.md`](BACKEND_DEPLOYMENT.md) for production HTTPS, secrets, and backup instructions.

---

## 7. API Endpoints Summary

- **System & Catalog (Public)**:
  - `GET /health`, `GET /health/live`, `GET /health/ready`
  - `GET /api/v1/metadata`
  - `GET /api/v1/drugs`, `GET /api/v1/drugs/{drug_id}`
  - `GET /api/v1/cell-lines`, `GET /api/v1/cell-lines/{cell_id}`
- **Authentication (Rate-Limited)**:
  - `POST /api/v1/auth/register`
  - `POST /api/v1/auth/login`
  - `POST /api/v1/auth/logout` *(CSRF)*
  - `GET /api/v1/auth/me`
  - `POST /api/v1/auth/forgot-password`, `POST /api/v1/auth/reset-password`
- **Predictions & Explanations (Authenticated + Owner-Scoped)**:
  - `POST /api/v1/predict` *(CSRF)*
  - `GET /api/v1/predictions`
  - `GET /api/v1/predictions/{prediction_id}`
  - `GET /api/v1/predictions/{prediction_id}/explanation`
  - `DELETE /api/v1/predictions/{prediction_id}` *(CSRF)*

---

## 8. Running Tests & Research Experiments

- **Backend API & Auth Tests**:
  ```sh
  python -m pytest backend/tests/ -q
  ```
- **Full Research + Backend Suite**:
  ```sh
  python -m pytest -q
  ```
- **Frontend Production Build Check**:
  ```sh
  cd frontend
  npm run build
  ```
- **Research Experiment (Training Pipeline)** *(requires raw `data/raw/input.txt`, excluded from Git)*:
  ```sh
  python -m pip install -r requirements.txt
  python -m src.run_experiments --configs C0 C3 --protocols s2 --seeds 11 --folds 0 --tag example
  ```

---

## 9. Known Limitations & Security Notes

- Predictions use precomputed GDSC feature stores (`144` drugs × `319` cell lines); arbitrary SMILES or patient RNA-seq uploads are not yet supported.
- Offline batch attribution across all 40 fold checkpoints (`H4` verdict) remains incomplete locally due to CPU/memory constraints, whereas single-pair live inference + SHAP/IG attribution runs interactively in the web backend.
- Auth rate limiting uses an in-memory sliding window (single backend worker per instance; deploy with Redis if scaling horizontally).
- Never commit `.env`, SQLite `.db` files, or private signing keys.

---

## 10. Citation & Acknowledgements

Base research methodology adapted and extended from:
> Tang, Y.C. & Gottlieb, A. (2021). Explainable drug sensitivity prediction through cancer pathway enrichment. *Scientific Reports*, 11, 3128. https://doi.org/10.1038/s41598-021-82612-7

No repository license file is included yet; please contact the repository maintainers regarding licensing terms.
