import React, { useEffect, useMemo, useState } from "react";
import { ContributionChart } from "../components/ContributionChart";
import { TooltipTerm } from "../components/TooltipTerm";
import { api } from "../services/api";

const MODALITY_FILTERS = [
  { id: "ALL", label: "All Pathways" },
  { id: "DG", label: "DG-Net" },
  { id: "EXP", label: "Gene Expression" },
  { id: "MUT", label: "Mutation" },
  { id: "CNV", label: "Copy Number" },
];

export function PredictWorkspacePage({
  metadata,
  health,
  backendOnline,
  activePrediction,
  onPredictionComplete,
}) {
  const drugs = metadata?.supported_drugs || [];
  const cells = metadata?.supported_cells || [];

  const [drugFilter, setDrugFilter] = useState("");
  const [cellFilter, setCellFilter] = useState("");
  const [drugId, setDrugId] = useState("");
  const [cellId, setCellId] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [modalityFilter, setModalityFilter] = useState("ALL");
  const [inspectedItem, setInspectedItem] = useState(null);

  useEffect(() => {
    if (!drugId && drugs.length > 0) {
      setDrugId(drugs.includes("OTX015") ? "OTX015" : drugs[0]);
    }
    if (!cellId && cells.length > 0) {
      setCellId(cells.includes("SIDM00482") ? "SIDM00482" : cells[0]);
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

  const pathways = activePrediction?.explanation?.top_pathways || [];
  const filteredPathways = useMemo(() => {
    if (modalityFilter === "ALL") return pathways;
    return pathways.filter((p) => p.block === modalityFilter);
  }, [pathways, modalityFilter]);

  async function handlePredict(e) {
    e.preventDefault();
    setErrorMsg("");
    if (!backendOnline) {
      setErrorMsg("Backend API is currently unavailable. Please verify the server is running.");
      return;
    }
    if (!drugId || !cellId) {
      setErrorMsg("Please select both a drug and a cancer cell line ID before predicting.");
      return;
    }

    setSubmitting(true);
    setInspectedItem(null);
    try {
      const res = await api.predict({
        drug_id: drugId,
        cell_id: cellId,
        mode: "auto",
      });
      onPredictionComplete(res);
    } catch (err) {
      setErrorMsg(err.message || "Prediction failed. Please try again.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h1 className="page-h1">Prediction Workspace</h1>
          <p className="muted-p">
            Estimate <TooltipTerm term="Drug sensitivity">drug sensitivity</TooltipTerm> for a compound–cell pair using the trained PathDSP-X (C3) model.
          </p>
        </div>
        {metadata && (
          <div className="verified-counts">
            Verified store: <span className="mono">{metadata.total_drugs}</span> drugs ·{" "}
            <span className="mono">{metadata.total_cells}</span> cell lines ·{" "}
            <span className="mono">{metadata.num_cancer_pathways}</span> pathways
          </div>
        )}
      </div>

      {errorMsg && (
        <div className="alert alert-error" role="alert">
          <strong>Unable to complete prediction:</strong> {errorMsg}
        </div>
      )}

      {/* Step A: Input */}
      <form className="card" onSubmit={handlePredict}>
        <h2 className="card-title">Step 1 · Choose Drug &amp; Cancer Cell Line</h2>
        <div className="form-grid">
          <div className="selection-card">
            <div className="field">
              <label htmlFor="drug-search">
                Anticancer Drug ({filteredDrugs.length} available)
              </label>
              <input
                id="drug-search"
                className="input"
                placeholder="Search drug name (e.g. OTX015, AT13148)..."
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
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>
            </div>
            <p className="selection-help">
              A compound whose chemical structure (Morgan, MACCS, RDKit 2D) and target pathway profile (DG-Net) are encoded for testing.
            </p>
          </div>

          <div className="selection-card">
            <div className="field">
              <label htmlFor="cell-search">
                <TooltipTerm term="Cancer cell lines">Cancer Cell Line ID</TooltipTerm> ({filteredCells.length} available)
              </label>
              <input
                id="cell-search"
                className="input"
                placeholder="Search Cell Line ID (e.g. SIDM00482)..."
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
                  <option key={c} value={c}>Cell Line ID: {c}</option>
                ))}
              </select>
            </div>
            <p className="selection-help">
              Sanger/GDSC Cell Line ID representing a tumor cell line&apos;s <TooltipTerm term="Gene expression">expression</TooltipTerm>,{" "}
              <TooltipTerm term="Mutation pathway">mutation</TooltipTerm>, and copy-number pathway profile.
            </p>
          </div>
        </div>

        <div className="pair-summary-card">
          <div>
            <div className="kpi-label">Selected Pair for Prediction</div>
            <div style={{ fontSize: "1.05rem", fontWeight: 700 }}>
              <span>{drugId || "—"}</span>
              <span style={{ margin: "0 8px", color: "#64748b" }}>×</span>
              <span className="mono">{cellId ? `Cell Line ID: ${cellId}` : "—"}</span>
            </div>
          </div>
          <div className="kpi-sub" style={{ maxWidth: "420px" }}>
            Clicking <strong>Predict Drug Sensitivity</strong> retrieves 1,374 molecular &amp; pathway features, runs the C3 model, and computes{" "}
            <TooltipTerm term="SHAP explanations">SHAP / attribution</TooltipTerm> scores.
          </div>
        </div>

        <div style={{ marginTop: "18px", display: "flex", alignItems: "center", gap: "14px", flexWrap: "wrap" }}>
          <button
            type="submit"
            className="btn btn-teal predict-cta"
            disabled={submitting || !backendOnline}
          >
            {submitting ? "Processing Molecular & Pathway Profiles..." : "Predict Drug Sensitivity"}
          </button>
          <span className="kpi-sub">
            {health?.model_loaded
              ? `Model ready: ${health.model_name}`
              : "Model checkpoint unavailable (Demo fallback)"}
          </span>
        </div>
      </form>

      {/* Step B: Prediction Result */}
      {activePrediction && (
        <>
          {activePrediction.explanation.is_demo && (
            <div className="alert alert-warn">
              <strong>Demo Fallback Output:</strong> Placeholder numbers shown because no trained checkpoint was loaded.
            </div>
          )}

          <div className="card result-hero-card">
            <div className="result-head">
              <div>
                <span className="hero-eyebrow" style={{ color: "#0f766e" }}>
                  Computational Prediction (Not an Experimental Measurement)
                </span>
                <h2 className="card-title" style={{ fontSize: "1.25rem", marginTop: "4px" }}>
                  {activePrediction.drug_id} × Cell Line ID: <span className="mono">{activePrediction.cell_id}</span>
                </h2>
              </div>
              <span className={`badge ${activePrediction.model_mode === "Loaded" ? "badge-loaded" : "badge-demo"}`}>
                {activePrediction.model_mode} · {activePrediction.model_name}
              </span>
            </div>

            <div className="grid-kpi" style={{ marginBottom: "14px" }}>
              <div className="metric-box">
                <div className="kpi-label">
                  Predicted -log10(<TooltipTerm term="IC50">IC50</TooltipTerm>)
                </div>
                <div className="kpi-value mono">{activePrediction.predicted_neg_log10_ic50.toFixed(4)}</div>
                <div className="kpi-sub">Higher predicted -log10(IC50) corresponds to lower predicted IC50.</div>
              </div>
              <div className="metric-box">
                <div className="kpi-label">Derived IC50 (µM)</div>
                <div className="kpi-value mono">{activePrediction.predicted_ic50_um.toFixed(4)} µM</div>
                <div className="kpi-sub">Derived as 10^(-y) under GDSC -log10(µM).</div>
              </div>
              <div className="metric-box">
                <div className="kpi-label">GDSC Distributional Context</div>
                <div className="kpi-value">{activePrediction.interpretation.percentile_in_gdsc.toFixed(1)}%</div>
                <div className="kpi-sub">
                  z-score: {activePrediction.interpretation.z_score_vs_gdsc >= 0 ? "+" : ""}
                  {activePrediction.interpretation.z_score_vs_gdsc.toFixed(2)}
                </div>
              </div>
            </div>

            <p style={{ margin: "0 0 8px", fontSize: "0.9rem" }}>
              {activePrediction.interpretation.provisional_note}
            </p>
            <div className="alert alert-warn" style={{ marginBottom: 0 }}>
              <strong>Research-Use Disclaimer:</strong> {activePrediction.interpretation.threshold_warning}{" "}
              These results are computational predictions, not clinical recommendations.
            </div>
          </div>

          {/* Step C: Local Explanation */}
          <div className="card">
            <div className="result-head">
              <div>
                <h2 className="card-title">
                  Step 3 · Local <TooltipTerm term="SHAP explanations">SHAP / Feature Attribution</TooltipTerm>
                </h2>
                <p className="kpi-sub">
                  Method used: <span className="mono">{activePrediction.explanation.method}</span>.{" "}
                  Each contribution shows how a feature influenced the model&apos;s prediction relative to its reference.
                </p>
              </div>
            </div>

            <div className="pill-row">
              {MODALITY_FILTERS.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  className={`pill-btn ${modalityFilter === f.id ? "active" : ""}`}
                  onClick={() => {
                    setModalityFilter(f.id);
                    setInspectedItem(null);
                  }}
                >
                  {f.label}
                </button>
              ))}
            </div>

            <ContributionChart
              items={filteredPathways}
              selectedItem={inspectedItem}
              onSelect={(item) => setInspectedItem(item)}
            />

            {inspectedItem && (
              <div className="inspector-box">
                <h4>Selected Pathway: {inspectedItem.pathway} [{inspectedItem.block}]</h4>
                <p>
                  Raw <TooltipTerm term="Pathway enrichment">enrichment score</TooltipTerm>:{" "}
                  <span className="mono">{inspectedItem.enrichment_score.toFixed(5)}</span> · Attribution:{" "}
                  <span className={`mono ${inspectedItem.attribution >= 0 ? "pos-text" : "neg-text"}`}>
                    {inspectedItem.attribution >= 0 ? "+" : ""}
                    {inspectedItem.attribution.toFixed(6)}
                  </span>{" "}
                  (
                  {inspectedItem.attribution >= 0
                    ? "positive contribution: shifts predicted -log10(IC50) upward"
                    : "negative contribution: shifts predicted -log10(IC50) downward"}
                  ).
                </p>
              </div>
            )}

            <div className="alert alert-info" style={{ marginTop: "14px", marginBottom: 0 }}>
              <strong>Methodological Limitation:</strong> {activePrediction.explanation.caveat}
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Modality Block Share</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Modality</th>
                      <th>Features</th>
                      <th>Share</th>
                      <th>Signed Sum</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activePrediction.explanation.block_contributions.map((b) => (
                      <tr key={b.block}>
                        <td><strong>{b.label}</strong></td>
                        <td className="mono">{b.n_features}</td>
                        <td className="mono">{b.share_pct.toFixed(1)}%</td>
                        <td className={`mono ${b.signed_attribution >= 0 ? "pos-text" : "neg-text"}`}>
                          {b.signed_attribution >= 0 ? "+" : ""}{b.signed_attribution.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">Top Individual Local Features</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Feature</th>
                      <th>Block</th>
                      <th>Raw</th>
                      <th>Attribution</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activePrediction.explanation.top_features.slice(0, 10).map((f) => (
                      <tr key={f.feature}>
                        <td className="mono" style={{ fontSize: "0.78rem" }}>{f.feature}</td>
                        <td>{f.block}</td>
                        <td className="mono">{f.raw_value.toFixed(3)}</td>
                        <td className={`mono ${f.attribution >= 0 ? "pos-text" : "neg-text"}`}>
                          {f.attribution >= 0 ? "+" : ""}{f.attribution.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
