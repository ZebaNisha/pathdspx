import React, { useState } from "react";

const GLOSSARY = {
  IC50: "Half-maximal inhibitory concentration: drug concentration needed to inhibit 50% of cell growth.",
  "Drug sensitivity": "How strongly a cancer cell line responds to a compound; higher -log10(IC50) means lower IC50.",
  "Cancer cell lines": "Laboratory-grown tumor cell populations (identified here by GDSC/Sanger Cell Line IDs such as SIDM00482).",
  "Pathway enrichment": "Aggregated activity score of genes, mutations, or copy-number changes within a curated biological signaling pathway.",
  "SHAP explanations": "SHapley Additive exPlanations: game-theoretic attribution estimating how each feature shifted the prediction.",
  SHAP: "SHapley Additive exPlanations: game-theoretic attribution estimating each feature's contribution to a prediction.",
  "Feature attribution": "Local signed score showing how much a feature pushed the prediction up or down relative to a baseline.",
  "Mutation pathway": "Network-propagated enrichment score summarizing somatic mutations across pathway genes.",
  "Gene expression": "Transcriptomic pathway activity measured via single-sample GSEA normalized enrichment scores.",
};

export function TooltipTerm({ term, children }) {
  const [open, setOpen] = useState(false);
  const text = GLOSSARY[term];
  if (!text) return <span>{children || term}</span>;

  return (
    <span
      className="tooltip-wrap"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
      tabIndex={0}
      role="button"
      aria-label={`${term}: ${text}`}
    >
      <span className="tooltip-trigger">
        {children || term} <span className="info-icon" aria-hidden="true">ⓘ</span>
      </span>
      {open && <span className="tooltip-bubble">{text}</span>}
    </span>
  );
}
