# Contributing to PathDSP-X

Thank you for your interest in PathDSP-X. Please follow these guidelines to preserve research reproducibility and web security:

1. **Preserve Research Artifacts**: Do not alter `configs/config.yaml`, trained checkpoints, `data/processed/`, `results_final/`, or `paper_package/` numbers without regenerating audited manifests.
2. **Environment & Secrets**: Never commit `.env`, database files (`*.db`), API credentials, or `*.pt` checkpoints. Use `.env.example` as a template.
3. **Code Standards**:
   - Python 3.10+ with type hints and docstrings; keep routes thin and place logic in `backend/app/services/` or `backend/app/ml/`.
   - Never fake predictions or mask Integrated Gradients outputs as SHAP.
4. **Testing Before PRs**:
   - Run `python -m pytest backend/tests/ -q` and `python -m pytest -q`.
   - Run `npm run build` inside `frontend/`.
   - Validate `docker compose config --quiet`.
