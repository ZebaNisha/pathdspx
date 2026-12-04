# PathDSP-X Web Workbench (Frontend + Backend)

## Architecture Overview
- **Backend (`backend/`)**: Modular FastAPI service exposing `/health`, `/api/v1/metadata`, `/api/v1/predict`, `/api/v1/predictions`, and `/api/v1/predictions/{prediction_id}`, backed by SQLite (`backend/data/predictions.db`), strict Pydantic schemas, compact molecular/omics feature stores (`backend/data/drug_store.parquet`, `backend/data/cell_store.parquet`), trained PyTorch `PathDSPX` (`C3_s2_11_f0.pt`) inference, 50-step Integrated Gradients (or `shap.GradientExplainer` when `shap` is installed), and an isolated Demo Mode fallback.
- **Frontend (`frontend/`)**: Responsive React + Vite scientific research dashboard with five views: **Dashboard**, **Drug Sensitivity Prediction** (searchable drug/cell selectors, inference mode selector, optional JSON custom feature overrides), **Prediction Results**, **Explainability Explorer**, and **About Project**.

## Local Setup & Execution

### 1. Start the Backend (FastAPI + Swagger UI)
```powershell
cd e:\pathdsp-x\backend
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Swagger Docs: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/health

### 2. Start the Frontend (React + Vite)
```powershell
cd e:\pathdsp-x\frontend
npm install
npm run dev
```
- Web UI: http://localhost:5173

## Running Automated Tests
```powershell
cd e:\pathdsp-x
python -m pytest backend/tests/test_api.py -q
```

## Docker Compose Deployment
```powershell
docker compose up --build
```
