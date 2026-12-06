import React from "react";
import { WorkflowHero } from "../components/WorkflowHero";

export function LandingPage({ metadata, user, onNavigate }) {
  const startTarget = user ? "predict" : "register";

  return (
    <div className="landing-wrap">
      {/* 1. Hero Section */}
      <section className="hero-section">
        <div className="hero-inner">
          <div className="hero-copy">
            <span className="hero-eyebrow">PathDSP-X · Pathway-Enriched Drug Sensitivity Prediction — Extended</span>
            <h1 className="hero-title">
              Understand cancer drug response through AI and pathway-level intelligence.
            </h1>
            <p className="hero-subtitle">
              Predict drug sensitivity. Explore molecular contributions. Interpret every result.
            </p>
            <div className="hero-actions">
              <button
                type="button"
                className="btn btn-teal"
                onClick={() => onNavigate(startTarget)}
              >
                {user ? "Open Prediction Workspace" : "Start Prediction"}
              </button>
              <button
                type="button"
                className="btn btn-outline-light"
                onClick={() => onNavigate("methodology")}
              >
                Explore Methodology
              </button>
            </div>
            <p className="hero-disclaimer">
              Computational research platform predicting GDSC <span className="mono">-log10(IC50)</span>. Not for clinical diagnosis or treatment decisions.
            </p>
          </div>

          {/* 2. Animated PathDSP-X Workflow */}
          <WorkflowHero />
        </div>
      </section>

      {/* 3. How It Works */}
      <section className="landing-section">
        <div className="section-head">
          <h2>How PathDSP-X Works</h2>
          <p>Four transparent steps from molecular identity to pathway-level interpretation.</p>
        </div>
        <div className="steps-grid">
          <div className="step-card">
            <span className="step-num">01</span>
            <h3>Select Drug &amp; Cell Line</h3>
            <p>Choose from {metadata?.total_drugs || 144} drugs and {metadata?.total_cells || 319} cancer cell lines verified in the feature store.</p>
          </div>
          <div className="step-card">
            <span className="step-num">02</span>
            <h3>Retrieve &amp; Normalize Blocks</h3>
            <p>Assemble chemical fingerprints, descriptors, and 196-pathway multi-omics profiles with fold-fit scaling.</p>
          </div>
          <div className="step-card">
            <span className="step-num">03</span>
            <h3>Predict with C3 Encoders</h3>
            <p>Modality-wise encoders and explicit drug–cell interaction layers output continuous -log10(IC50).</p>
          </div>
          <div className="step-card">
            <span className="step-num">04</span>
            <h3>Inspect Attributions</h3>
            <p>Examine positive and negative local feature and pathway contributions using SHAP or Integrated Gradients.</p>
          </div>
        </div>
      </section>

      {/* 4. Feature Groups */}
      <section className="landing-section section-alt">
        <div className="section-head">
          <h2>Five Integrated Molecular &amp; Pathway Feature Groups</h2>
          <p>Combining chemical structure with curated cancer signaling pathway enrichment.</p>
        </div>
        <div className="cards-grid-5">
          {(metadata?.feature_blocks || [
            { name: "CHEM", count: 599, entity: "drug", description: "Morgan 256-bit fingerprints, 166 MACCS keys, and 177 RDKit 2D descriptors." },
            { name: "DG-Net", count: 196, entity: "drug", description: "Drug-target PPI NetPEA pathway enrichment (constant within each drug)." },
            { name: "EXP", count: 187, entity: "cell", description: "Transcriptomic ssGSEA pathway enrichment scores." },
            { name: "MUT-Net", count: 196, entity: "cell", description: "Co-expression-weighted somatic mutation pathway enrichment." },
            { name: "CNV-Net", count: 196, entity: "cell", description: "Copy-number variation NetPEA pathway enrichment." },
          ]).map((b) => (
            <div key={b.name} className="info-card">
              <div className="info-card-top">
                <span className="tag-chip">{b.entity}</span>
                <span className="mono count-chip">{b.count}d</span>
              </div>
              <h3>{b.name}</h3>
              <p>{b.description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* 5 & 6. Explainability + Research */}
      <section className="landing-section">
        <div className="grid-2">
          <div className="card">
            <h3 className="card-title">Transparent Local Explainability</h3>
            <p className="muted-p">
              Every prediction reports local signed attributions showing which pathways and chemical features pushed predicted <span className="mono">-log10(IC50)</span> higher or lower.
            </p>
            <p className="muted-p" style={{ marginBottom: 0 }}>
              PathDSP-X always discloses whether <span className="mono">shap.GradientExplainer</span> or the 50-step Integrated Gradients fallback was used, and never presents associative attributions as causal biology.
            </p>
          </div>
          <div className="card">
            <h3 className="card-title">Audited Research Foundation</h3>
            <p className="muted-p">
              Extending Tang &amp; Gottlieb (2021), PathDSP-X evaluates random, drug-blind, cell-blind, and Murcko scaffold-blind cross-validation with train-only scaling.
            </p>
            <button type="button" className="btn btn-secondary" onClick={() => onNavigate("methodology")}>
              Read Methodology &amp; Limitations
            </button>
          </div>
        </div>
      </section>

      {/* 7 & 8. Disclaimer + CTA */}
      <section className="landing-section">
        <div className="cta-banner">
          <div>
            <h3>Ready to run a pathway-explained prediction?</h3>
            <p>
              Sign in or create a research account to access the PathDSP-X prediction workspace and personal history.
              These results are computational predictions, not clinical recommendations.
            </p>
          </div>
          <button type="button" className="btn btn-teal" onClick={() => onNavigate(startTarget)}>
            {user ? "Go to Workspace" : "Start Prediction"}
          </button>
        </div>
      </section>

      {/* 9. Footer */}
      <footer className="landing-footer">
        <div>
          <strong>PathDSP-X</strong> — Pathway-Enriched Drug Sensitivity Prediction (Extended)
        </div>
        <div>
          Base Research Reference: Tang, Y.C. &amp; Gottlieb, A. (2021). <em>Scientific Reports</em>, 11, 3128.
        </div>
      </footer>
    </div>
  );
}
