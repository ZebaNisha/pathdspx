import React from "react";

export function DashboardPage({
  health,
  metadata,
  history,
  backendOnline,
  bootError,
  onSelectPrediction,
  onNavigate,
}) {
  const hasMeta = Boolean(metadata);
  const modelStatus = !backendOnline
    ? "Offline"
    : health?.model_status || metadata?.model_status || "Demo";

  return (
    <div>
      {!backendOnline && (
        <div className="alert alert-error">
          <strong>Backend unavailable:</strong> {bootError || "API unreachable."} Start the FastAPI
          server to load live model metadata and run predictions.
        </div>
      )}

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "16px", flexWrap: "wrap" }}>
          <div>
            <h3 className="card-title" style={{ fontSize: "1.2rem" }}>
              {metadata?.project_name || "PathDSP"} — Cancer Drug Sensitivity Workbench
            </h3>
            <p style={{ margin: 0, color: "#52647f", maxWidth: "780px", fontSize: "0.92rem" }}>
              Pathway-based deep neural network integrating drug chemical structures and targets (CHEM, DG-Net)
              with cancer cell line multi-omics pathway enrichment (EXP, MUT-Net, CNV-Net) to predict GDSC{" "}
              <span className="mono">-log10(IC50)</span> and modality/pathway attributions.
            </p>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate("predict")}>
            New Prediction
          </button>
        </div>
      </div>

      <div className="grid-kpi">
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="kpi-label">Supported Drugs (Live Metadata)</div>
          <div className="kpi-value">{hasMeta ? metadata.total_drugs : "—"}</div>
          <div className="kpi-sub">
            {hasMeta ? "Verified in drug feature store" : "Unavailable while offline"}
          </div>
        </div>

        <div className="card" style={{ marginBottom: 0 }}>
          <div className="kpi-label">Supported Cancer Cell Lines</div>
          <div className="kpi-value">{hasMeta ? metadata.total_cells : "—"}</div>
          <div className="kpi-sub">
            {hasMeta ? "GDSC cell line omics store" : "Unavailable while offline"}
          </div>
        </div>

        <div className="card" style={{ marginBottom: 0 }}>
          <div className="kpi-label">Cancer Pathways</div>
          <div className="kpi-value">{hasMeta ? metadata.num_cancer_pathways : "—"}</div>
          <div className="kpi-sub">
            {hasMeta ? `${metadata.total_features} total assembled features` : "PID pathway enrichment"}
          </div>
        </div>

        <div className="card" style={{ marginBottom: 0 }}>
          <div className="kpi-label">Model Status</div>
          <div className="kpi-value" style={{ fontSize: "1.25rem" }}>
            {modelStatus}
          </div>
          <div className="kpi-sub">
            {health?.model_loaded
              ? `Checkpoint: ${health.model_name}`
              : "Demonstration mode when checkpoint absent"}
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">Recent Prediction History</h3>
        {history.length === 0 ? (
          <p className="kpi-sub">No predictions recorded yet. Run a drug-cell prediction to populate history.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Drug</th>
                  <th>Cell Line</th>
                  <th>-log10(IC50)</th>
                  <th>IC50 (µM)</th>
                  <th>Mode</th>
                  <th>Timestamp (UTC)</th>
                </tr>
              </thead>
              <tbody>
                {history.map((item) => (
                  <tr
                    key={item.prediction_id}
                    className="clickable"
                    onClick={() => onSelectPrediction(item.prediction_id)}
                  >
                    <td style={{ fontWeight: 600 }}>{item.drug_id}</td>
                    <td className="mono">{item.cell_id}</td>
                    <td className="mono">{Number(item.predicted_neg_log10_ic50).toFixed(4)}</td>
                    <td className="mono">
                      {item.predicted_ic50_um != null ? Number(item.predicted_ic50_um).toFixed(4) : "—"}
                    </td>
                    <td>
                      <span className={`badge ${item.model_mode === "Loaded" ? "badge-loaded" : "badge-demo"}`}>
                        {item.model_mode}
                      </span>
                    </td>
                    <td style={{ color: "#52647f", fontSize: "0.8rem" }}>
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
