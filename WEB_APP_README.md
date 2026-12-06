# Native development and testing

Run in PowerShell from the repository root. Use a fresh Python 3.12 environment; the system Conda installation on the audit machine had conflicting OpenMP runtimes. Do not suppress duplicate-runtime errors.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r backend/requirements.txt -r requirements.txt
.\.venv\Scripts\python -m pip check
$env:PATHDSP_MODEL_MODE = 'real'
.\.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --port 8000
```

The native service reads process environment variables, defaults to SQLite in `backend/data/`, and locates the feature stores and checkpoint relative to the code. For frontend development, in another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` and `/health` to port 8000. Register or sign in, choose **Predict**, select the drug and cell line, and submit. Results show the prediction scale, converted IC50, attribution method, interactive pathways, and modality shares. Open **History** to retrieve the saved result. SMTP is optional; without it recovery reports that delivery is unavailable.

## Checks

```powershell
# Repository root, after installing the dependencies above
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python -m pytest -q
cd frontend
npm ci
npm audit
npm run build
```

The API regression uses the local trained C3 checkpoint, a temporary database, and the saved `AT13148` / `SIDM00003` reference. Research snapshot tests also require the files referenced by the frozen manifest. `requirements.lock` is a historical workstation inventory, not a portable install target.
