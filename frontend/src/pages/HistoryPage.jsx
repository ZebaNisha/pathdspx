import React, { useEffect, useMemo, useState } from "react";
import { api } from "../services/api";

export function HistoryPage({ onOpenPrediction }) {
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [modeFilter, setModeFilter] = useState("ALL");

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const data = await api.listPredictions(100);
        if (active) setRows(data);
      } catch (err) {
        if (active) setError(err.message || "Failed to load prediction history.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rows.filter((r) => {
      if (modeFilter !== "ALL" && r.model_mode !== modeFilter) return false;
      if (!q) return true;
      return (
        r.drug_id.toLowerCase().includes(q) ||
        r.cell_id.toLowerCase().includes(q)
      );
    });
  }, [rows, query, modeFilter]);

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h1 className="page-h1">Personal Prediction History</h1>
          <p className="muted-p">
            Predictions stored privately under your authenticated account. Click any row to inspect its result and explanation.
          </p>
        </div>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="card">
        <div className="form-grid" style={{ marginBottom: "16px" }}>
          <div className="field">
            <label htmlFor="hist-search">Search Drug or Cell Line</label>
            <input
              id="hist-search"
              className="input"
              placeholder="Filter by drug or cell ID..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="hist-mode">Inference Mode</label>
            <select
              id="hist-mode"
              className="select"
              value={modeFilter}
              onChange={(e) => setModeFilter(e.target.value)}
            >
              <option value="ALL">All Modes</option>
              <option value="Loaded">Loaded (Real C3 Model)</option>
              <option value="Demo">Demo Mode</option>
            </select>
          </div>
        </div>

        {loading ? (
          <p className="kpi-sub">Loading your prediction history...</p>
        ) : filtered.length === 0 ? (
          <p className="kpi-sub">No matching predictions found for your account.</p>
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
                  <th>Date</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((item) => (
                  <tr
                    key={item.prediction_id}
                    className="clickable"
                    onClick={() => onOpenPrediction(item.prediction_id).catch(err => setError(err.message))}
                  >
                    <td><strong>{item.drug_id}</strong></td>
                    <td className="mono">{item.cell_id}</td>
                    <td className="mono">{Number(item.predicted_neg_log10_ic50).toFixed(4)}</td>
                    <td className="mono">
                      {item.predicted_ic50_um != null ? `${Number(item.predicted_ic50_um).toFixed(4)} µM` : "—"}
                    </td>
                    <td>
                      <span className={`badge ${item.model_mode === "Loaded" ? "badge-loaded" : "badge-demo"}`}>
                        {item.model_mode}
                      </span>
                    </td>
                    <td style={{ fontSize: "0.82rem", color: "#52647f" }}>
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
