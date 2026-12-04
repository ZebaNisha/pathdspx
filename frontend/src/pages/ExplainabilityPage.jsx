import React, { useMemo, useState } from "react";
import { ContributionChart } from "../components/ContributionChart";

const CATEGORIES = ["ALL", "DG", "EXP", "MUT", "CNV"];

export function ExplainabilityPage({ prediction, metadata, onNavigate }) {
  const [selectedCategory, setSelectedCategory] = useState("ALL");
  const [inspectedPathway, setInspectedPathway] = useState(null);

  const pathways = prediction?.explanation?.top_pathways || [];
  const filteredPathways = useMemo(() => {
    if (selectedCategory === "ALL") return pathways;
    return pathways.filter((p) => p.block === selectedCategory);
  }, [pathways, selectedCategory]);

  if (!prediction) {
    return (
      <div className="card">
        <h3 className="card-title">Explainability Explorer</h3>
        <p className="kpi-sub">
          Run a drug-cell prediction first to inspect local pathway enrichment scores and modality attributions.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => onNavigate("predict")}>
          Run a Prediction
        </button>
      </div>
    );
  }

  const activeItem = inspectedPathway || filteredPathways[0] || null;

  return (
    <div>
      {prediction.explanation.is_demo && (
        <div className="alert alert-warn">
          <strong>Demonstration Explanation:</strong> Showing Demo Mode placeholder attributions, not actual
          model gradients or SHAP values.
        </div>
      )}

      <div className="card">
        <h3 className="card-title">
          Pathway Attribution Explorer — {prediction.drug_id} × {prediction.cell_id}
        </h3>
        <p className="kpi-sub" style={{ marginBottom: "12px" }}>
          Method: <span className="mono">{prediction.explanation.method}</span>.{" "}
          {prediction.explanation.caveat}
        </p>

        <div className="pill-row">
          {CATEGORIES.map((cat) => (
            <button
              key={cat}
              type="button"
              className={`pill-btn ${selectedCategory === cat ? "active" : ""}`}
              onClick={() => {
                setSelectedCategory(cat);
                setInspectedPathway(null);
              }}
            >
              {cat === "ALL" ? "All Pathway Blocks" : cat}
            </button>
          ))}
        </div>

        <ContributionChart
          items={filteredPathways}
          selectedItem={activeItem}
          onSelect={(item) => setInspectedPathway(item)}
        />
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">Individual Pathway Inspector</h3>
          {activeItem ? (
            <div>
              <p style={{ fontWeight: 700, margin: "0 0 8px" }}>
                {activeItem.pathway} <span className="mono">[{activeItem.block}]</span>
              </p>
              <table>
                <tbody>
                  <tr>
                    <th>Raw Enrichment Score</th>
                    <td className="mono">{activeItem.enrichment_score.toFixed(5)}</td>
                  </tr>
                  <tr>
                    <th>Attribution Value</th>
                    <td className={`mono ${activeItem.attribution >= 0 ? "pos-text" : "neg-text"}`}>
                      {activeItem.attribution >= 0 ? "+" : ""}
                      {activeItem.attribution.toFixed(6)}
                    </td>
                  </tr>
                  <tr>
                    <th>Model Output Effect</th>
                    <td>
                      {activeItem.attribution >= 0
                        ? "Positive contribution: increases predicted -log10(IC50) (lower IC50 / higher sensitivity)."
                        : "Negative contribution: decreases predicted -log10(IC50) (higher IC50 / lower sensitivity)."}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          ) : (
            <p className="kpi-sub">Click any pathway bar above to inspect its raw enrichment score and attribution.</p>
          )}
        </div>

        <div className="card">
          <h3 className="card-title">Five Feature Categories</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Category</th>
                  <th>Count</th>
                  <th>Entity</th>
                </tr>
              </thead>
              <tbody>
                {(metadata?.feature_blocks || []).map((b) => (
                  <tr key={b.name}>
                    <td style={{ fontWeight: 600 }}>{b.name}</td>
                    <td className="mono">{b.count}</td>
                    <td>{b.entity}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
