# PathDSP-X

PathDSP-X predicts drug sensitivity in cancer cell lines using drug structure, target-pathway features, and cell-line expression, mutation, and copy-number profiles. The repository includes the PyTorch experiment pipeline, a frozen research snapshot, and a web workbench for exploring predictions and feature attributions.

## Run the web workbench

From the repository root, start the React frontend and FastAPI backend with Docker Compose:

```sh
docker compose up --build
```

Open the [workbench](http://localhost:5173) to select a drug and cell line. The [API documentation](http://localhost:8000/docs) lists the prediction, history, and metadata endpoints.

The default `auto` mode uses demo predictions when no trained checkpoint is available. Demo values are illustrative. To run trained inference with Compose, place the compatible checkpoint at `results_ex/models/C3_s2_11_f0.pt` before starting the services. See the [web setup guide](WEB_APP_README.md) for running the services separately and [`.env.example`](.env.example) for configuration options.

## Run a research experiment

Use Python 3.10+ and run commands from the repository root. Training requires the original PathDSP `data/raw/input.txt` corresponding to the supplied feature definitions and splits; the raw table is excluded from Git. The web demo does not require it.

```sh
python -m pip install -r requirements.txt
python -m src.run_experiments --configs C0 C3 --protocols s2 --seeds 11 --folds 0 --tag example
```

This compares the baseline (`C0`) and PathDSP-X (`C3`) on one drug-blind fold. Metrics go to `results/runs_example.csv` and row-level predictions to `results/preds/`. Fold counts, seeds, and training settings are in [`configs/config.yaml`](configs/config.yaml).

## Explore the results

- [Paper tables, figures, and claims ledger](paper_package/): reported numbers and their source files.
- [Frozen results and provenance](results_final/README.md): evaluated configurations, reproduction commands, and a SHA-256 manifest.
- [Project rules](RULES.md): feature definitions, evaluation hypotheses, and leakage controls.
