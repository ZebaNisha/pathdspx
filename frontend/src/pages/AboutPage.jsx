import React from "react";

export function AboutPage() {
  return (
    <div>
      <div className="card">
        <h3 className="card-title">About PathDSP &amp; PathDSP-X</h3>
        <p style={{ fontSize: "0.94rem", marginTop: 0 }}>
          <strong>Drug sensitivity prediction</strong> estimates how strongly an anticancer compound inhibits the
          growth of a tumor cell line (measured as <span className="mono">-log10(IC50)</span> in GDSC). Accurate
          in-silico models prioritize candidate compounds for unseen drugs or untested cancer cell lines before
          wet-lab screening.
        </p>
        <p style={{ fontSize: "0.94rem" }}>
          <strong>PathDSP</strong> maps high-dimensional molecular and multi-omics measurements into curated{" "}
          <strong>196 PID cancer signaling pathways</strong> alongside chemical fingerprints, improving biological
          interpretability over raw gene-level or mutation-level inputs.
        </p>
      </div>

      <div className="card">
        <h3 className="card-title">The Five Feature Groups</h3>
        <ul>
          <li><strong>CHEM</strong>: 256-bit Morgan chemical structure fingerprints (augmented with 166 MACCS keys and 177 RDKit 2D descriptors in PathDSP-X).</li>
          <li><strong>DG-Net</strong>: Drug-associated gene network pathway enrichment over 196 PID pathways (expanded via DGIdb and STRING PPI; constant within each drug).</li>
          <li><strong>EXP</strong>: Gene expression ssGSEA normalized enrichment scores across 187 retained PID pathways per cell line.</li>
          <li><strong>MUT-Net</strong>: Co-expression-weighted NetPEA somatic mutation pathway enrichment across 196 pathways.</li>
          <li><strong>CNV-Net</strong>: NetPEA copy-number variation pathway enrichment across 196 pathways.</li>
        </ul>
      </div>

      <div className="card">
        <h3 className="card-title">Why Explainability Matters</h3>
        <p style={{ fontSize: "0.94rem", marginTop: 0 }}>
          Surfacing modality-level and pathway-level attributions helps oncology researchers verify whether model
          predictions rely on chemically meaningful structure, known signaling pathways, or training-set artifacts,
          while keeping clear that associative attributions do not imply causal biological mechanisms.
        </p>
        <div className="alert alert-info" style={{ marginBottom: 0 }}>
          <strong>Reference:</strong> Tang, Y.C. &amp; Gottlieb, A. (2021). Explainable drug sensitivity
          prediction through cancer pathway enrichment. <em>Scientific Reports</em>, 11, 3128.
        </div>
      </div>
    </div>
  );
}
