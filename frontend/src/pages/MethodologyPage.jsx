import React from "react";

export function MethodologyPage() {
  return (
    <div>
      <div className="page-header-row">
        <div>
          <h1 className="page-h1">PathDSP-X Methodology &amp; Limitations</h1>
          <p className="muted-p">
            Scientific architecture, evaluation protocols, and transparent boundaries.
          </p>
        </div>
      </div>

      <div className="card">
        <h2 className="card-title">1. Research Problem &amp; Base PathDSP</h2>
        <p className="muted-p">
          Predicting anticancer drug response (<code>-log10(IC50)</code>) across heterogeneous tumors requires
          integrating chemical structure with cellular pathway state. Tang &amp; Gottlieb (2021) introduced{" "}
          <strong>PathDSP</strong>, mapping drug targets, gene expression, somatic mutations, and copy-number
          variations onto 196 curated PID cancer signaling pathways.
        </p>
      </div>

      <div className="card">
        <h2 className="card-title">2. Extensions in PathDSP-X (C3 Architecture)</h2>
        <ul>
          <li><strong>Expanded Drug Features (+343 cols):</strong> Augments 256-bit Morgan fingerprints with 166 retained MACCS structural keys and 177 RDKit 2D physicochemical descriptors.</li>
          <li><strong>Modality-Wise Encoders:</strong> Separate <code>Linear + LayerNorm + GELU</code> encoders (128-d) for Drug, DG-Net, EXP, MUT-Net, and CNV-Net.</li>
          <li><strong>Explicit Interaction Fusion:</strong> Combines drug and cell projections via <code>[d, c, d*c, |d-c|]</code> before Huber regression (<code>δ=1.0</code>).</li>
          <li><strong>Strict Fold Isolation:</strong> Z-score scalers are fit exclusively on training rows of each fold to prevent data leakage.</li>
        </ul>
      </div>

      <div className="card">
        <h2 className="card-title">3. Evaluation Protocols &amp; Explainability</h2>
        <p className="muted-p">
          Evaluated across Random 10-fold (<code>s1</code>), Drug-blind 5-fold (<code>s2</code>), Cell-blind 5-fold (<code>s3</code>), and Murcko Scaffold-blind 5-fold (<code>s4</code>) cross-validation.
        </p>
        <p className="muted-p" style={{ marginBottom: 0 }}>
          Local explanations use <code>shap.GradientExplainer</code> when available, or 50-step PyTorch Integrated Gradients from a zero baseline in scaled space, with explicit method disclosure.
        </p>
      </div>

      <div className="card">
        <h2 className="card-title">4. Limitations &amp; Reference</h2>
        <ul>
          <li>Computational research tool only — not clinically validated and not for treatment decisions.</li>
          <li>Attributions are associative model sensitivities, not causal biological mechanisms.</li>
          <li>DG-Net pathway features are constant within each drug across cell lines.</li>
        </ul>
        <div className="alert alert-info" style={{ marginBottom: 0 }}>
          <strong>Base Reference:</strong> Tang, Y.C. &amp; Gottlieb, A. (2021). Explainable drug sensitivity
          prediction through cancer pathway enrichment. <em>Scientific Reports</em>, 11, 3128.
        </div>
      </div>
    </div>
  );
}
