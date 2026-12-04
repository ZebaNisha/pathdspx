import React, { useEffect, useMemo, useState } from "react";
import { api } from "../services/api";

export function PredictPage({ metadata, health, backendOnline, onPredictionComplete }) {
  const drugs = metadata?.supported_drugs || [];
  const cells = metadata?.supported_cells || [];

  const [drugFilter, setDrugFilter] = useState("");
  const [cellFilter, setCellFilter] = useState("");
  const [drugId, setDrugId] = useState("");
  const [cellId, setCellId] = useState("");
  const [mode, setMode] = useState("auto");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [customJson, setCustomJson] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    if (!drugId && drugs.length > 0) {
      setDrugId(drugs.includes("AT13148") ? "AT13148" : drugs[0]);
    }
    if (!cellId && cells.length > 0) {
      setCellId(cells.includes("SIDM00003") ? "SIDM00003" : cells[0]);
    }
  }, [drugs, cells, drugId, cellId]);

  const filteredDrugs = useMemo(() => {
    const q = drugFilter.trim().toLowerCase();
    return q ? drugs.filter((d) => d.toLowerCase().includes(q)) : drugs;
  }, [drugs, drugFilter]);

  const filteredCells = useMemo(() => {
    const q = cellFilter.trim().toLowerCase();
    return q ? cells.filter((c) => c.toLowerCase().includes(q)) : cells;
  }, [cells, cellFilter]);

  async function handleSubmit(e) {
    e.preventDefault();
    setErrorMsg("");

    if (!backendOnline) {
      setErrorMsg("Backend server is offline. Cannot execute prediction.");
      return;
    }
    if (!drugId || !cellId) {
      setErrorMsg("Please select both a drug and a cancer cell line.");
      return;
    }

    let parsedCustom = null;
    if (showAdvanced && customJson.trim()) {
      try {
        const obj = JSON.parse(customJson);
        if (typeof obj !== "object" || obj === null || Array.isArray(obj)) {
          throw new Error("Custom features must be a JSON object mapping feature_name -> numeric value.");
        }
        parsedCustom = obj;
      } catch (err) {
        setErrorMsg(`Invalid custom features JSON: ${err.message}`);
        return;
      }
    }

    setSubmitting(true);
    try {
      const result = await api.predict({
        drug_id: drugId,
        cell_id: cellId,
        mode,
        custom_features: parsedCustom,
      });
      onPredictionComplete(result);
    } catch (err) {
      setErrorMsg(err.message || "Prediction failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div>
      {mode === "demo" && (
        <div className="alert alert-warn">
          <strong>Demo Mode selected:</strong> Predictions and pathway values returned in Demo Mode are
          non-scientific placeholders. Use <strong>Auto</strong> or <strong>Real Model</strong> for actual
          PyTorch PathDSP-X inference.
        </div>
      )}

      {errorMsg && (
        <div className="alert alert-error" role="alert">
          <strong>Validation / API Error:</strong> {errorMsg}
        </div>
      )}

      <form className="card" onSubmit={handleSubmit}>
        <h3 className="card-title">Select Drug &amp; Cancer Cell Line</h3>
        <div className="form-grid">
          <div className="field">
            <label htmlFor="drug-search">Filter &amp; Select Drug ({drugs.length})</label>
            <input
              id="drug-search"
              className="input"
              placeholder="Search drug (e.g. OTX015, AT13148, Bortezomib)..."
              value={drugFilter}
              onChange={(e) => setDrugFilter(e.target.value)}
              style={{ marginBottom: "8px" }}
            />
            <select
              id="drug-select"
              className="select"
              value={drugId}
              onChange={(e) => setDrugId(e.target.value)}
            >
              {filteredDrugs.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="cell-search">Filter &amp; Select Cell Line ({cells.length})</label>
            <input
              id="cell-search"
              className="input"
              placeholder="Search cell ID (e.g. SIDM00482, SIDM00003)..."
              value={cellFilter}
              onChange={(e) => setCellFilter(e.target.value)}
              style={{ marginBottom: "8px" }}
            />
            <select
              id="cell-select"
              className="select"
              value={cellId}
              onChange={(e) => setCellId(e.target.value)}
            >
              {filteredCells.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="mode-select">Inference Mode</label>
            <select
              id="mode-select"
              className="select"
              value={mode}
              onChange={(e) => setMode(e.target.value)}
            >
              <option value="auto">
                Auto ({health?.model_loaded ? "Loaded PyTorch C3" : "Demo Fallback"})
              </option>
              <option value="real">Real PyTorch Model (Strict)</option>
              <option value="demo">Demo Mode (Placeholder)</option>
            </select>
            <div className="kpi-sub" style={{ marginTop: "8px" }}>
              Strict mode fails with HTTP 503 if weights are absent, or HTTP 422 if any required block is missing.
            </div>
          </div>
        </div>

        <div style={{ marginTop: "20px", borderTop: "1px solid #dce3ec", paddingTop: "16px" }}>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => setShowAdvanced((v) => !v)}
          >
            {showAdvanced ? "Hide" : "Show"} Feature Input Layer ({metadata?.total_features || 1374} features)
          </button>

          {showAdvanced && (
            <div style={{ marginTop: "14px" }}>
              <div className="alert alert-info">
                <strong>Feature Retrieval Architecture:</strong> Selected IDs retrieve pre-computed CHEM,
                MACCS, RDKit-2D, DG-Net, EXP, MUT-Net, and CNV-Net blocks from the backend store in exact
                checkpoint order. You may optionally supply JSON feature overrides below (or extend for CSV upload).
              </div>
              <div className="field">
                <label htmlFor="custom-json">Optional Custom Feature Overrides (JSON)</label>
                <textarea
                  id="custom-json"
                  className="textarea mono"
                  rows={4}
                  placeholder='{"EXP_ALK1_PATHWAY": 1.25}'
                  value={customJson}
                  onChange={(e) => setCustomJson(e.target.value)}
                />
              </div>
            </div>
          )}
        </div>

        <div style={{ marginTop: "20px", display: "flex", alignItems: "center", gap: "12px" }}>
          <button type="submit" className="btn btn-primary" disabled={submitting || !backendOnline}>
            {submitting ? "Running Inference & Attribution..." : "Predict Drug Sensitivity"}
          </button>
          <span className="kpi-sub">
            Outputs predicted <span className="mono">-log10(IC50)</span>, derived IC50 (µM), and feature attributions.
          </span>
        </div>
      </form>
    </div>
  );
}
