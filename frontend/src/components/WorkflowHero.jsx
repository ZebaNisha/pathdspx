import React from "react";

export function WorkflowHero() {
  return (
    <div className="hero-visual" aria-label="Animated PathDSP-X prediction pipeline">
      <svg viewBox="0 0 640 420" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="flowTeal" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#2dd4bf" stopOpacity="0.2" />
            <stop offset="50%" stopColor="#38bdf8" stopOpacity="0.95" />
            <stop offset="100%" stopColor="#818cf8" stopOpacity="0.3" />
          </linearGradient>
          <filter id="glow">
            <feGaussianBlur stdDeviation="2.5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Step 1: Drug + Cell */}
        <g transform="translate(24, 24)">
          <rect width="272" height="62" rx="10" fill="#0d213f" stroke="#2dd4bf" strokeWidth="1.4" />
          <circle cx="28" cy="31" r="10" fill="none" stroke="#5eead4" strokeWidth="1.8" className="pulse-node" />
          <circle cx="44" cy="24" r="4" fill="#38bdf8" />
          <circle cx="44" cy="38" r="4" fill="#818cf8" />
          <text x="64" y="27" fill="#5eead4" fontSize="10.5" fontWeight="700" letterSpacing="0.06em">STEP 1 · INPUTS</text>
          <text x="64" y="45" fill="#f8fafc" fontSize="12.5" fontWeight="600">Drug Molecule + Cancer Cell Profile</text>
        </g>

        <g transform="translate(344, 24)">
          <rect width="272" height="62" rx="10" fill="#0d213f" stroke="#38bdf8" strokeWidth="1.4" />
          <text x="20" y="27" fill="#38bdf8" fontSize="10.5" fontWeight="700" letterSpacing="0.06em">STEP 2 · EXTRACTION</text>
          <text x="20" y="45" fill="#f8fafc" fontSize="12.5" fontWeight="600">Molecular &amp; Omics Feature Extraction</text>
        </g>

        {/* Animated flow connector 1->2 */}
        <line x1="296" y1="55" x2="344" y2="55" stroke="url(#flowTeal)" strokeWidth="2.5" className="flow-line" />

        {/* Step 3: Pathway-Enriched Representation */}
        <g transform="translate(110, 126)">
          <rect width="420" height="68" rx="10" fill="#10294d" stroke="#5eead4" strokeWidth="1.5" />
          <text x="22" y="26" fill="#5eead4" fontSize="10.5" fontWeight="700" letterSpacing="0.06em">STEP 3 · PATHWAY-ENRICHED REPRESENTATION</text>
          <text x="22" y="47" fill="#e2e8f0" fontSize="12">CHEM + MACCS + Desc (599) · DG-Net (196) · EXP (187) · MUT (196) · CNV (196)</text>
          <circle cx="388" cy="24" r="4" fill="#2dd4bf" className="pulse-node" filter="url(#glow)" />
          <circle cx="400" cy="38" r="4" fill="#38bdf8" className="pulse-node-delay" filter="url(#glow)" />
          <circle cx="378" cy="44" r="4" fill="#818cf8" className="pulse-node" filter="url(#glow)" />
        </g>

        <line x1="480" y1="86" x2="420" y2="126" stroke="#38bdf8" strokeWidth="2" className="flow-line" />

        {/* Step 4: C3 Prediction Model */}
        <g transform="translate(175, 232)">
          <rect width="290" height="62" rx="12" fill="#0f766e" stroke="#99f6e4" strokeWidth="1.8" filter="url(#glow)" />
          <text x="145" y="26" textAnchor="middle" fill="#ccfbf1" fontSize="10.5" fontWeight="700" letterSpacing="0.08em">STEP 4 · C3 PREDICTION MODEL</text>
          <text x="145" y="46" textAnchor="middle" fill="#ffffff" fontSize="13.5" fontWeight="700">PathDSP-X Modality Encoders</text>
        </g>

        <line x1="320" y1="194" x2="320" y2="232" stroke="#2dd4bf" strokeWidth="2.5" className="flow-line" />

        {/* Step 5 & 6: Output + Attribution */}
        <g transform="translate(24, 330)">
          <rect width="272" height="66" rx="10" fill="#0d213f" stroke="#2dd4bf" strokeWidth="1.4" />
          <text x="18" y="25" fill="#5eead4" fontSize="10.5" fontWeight="700" letterSpacing="0.06em">STEP 5 · RESPONSE</text>
          <text x="18" y="47" fill="#ffffff" fontSize="13.5" fontWeight="700">-log10(IC50) &amp; IC50 (µM)</text>
        </g>

        <g transform="translate(344, 330)">
          <rect width="272" height="66" rx="10" fill="#0d213f" stroke="#818cf8" strokeWidth="1.4" />
          <text x="18" y="24" fill="#c7d2fe" fontSize="10.5" fontWeight="700" letterSpacing="0.06em">STEP 6 · ATTRIBUTION</text>
          <rect x="18" y="34" width="110" height="8" rx="3" fill="#2dd4bf" className="bar-grow" />
          <rect x="18" y="48" width="76" height="8" rx="3" fill="#fb923c" className="bar-grow" />
          <text x="140" y="42" fill="#99f6e4" fontSize="10.5">+ Increases sensitivity</text>
          <text x="140" y="56" fill="#fdba74" fontSize="10.5">- Decreases sensitivity</text>
        </g>

        <line x1="250" y1="294" x2="180" y2="330" stroke="#2dd4bf" strokeWidth="2" className="flow-line" />
        <line x1="390" y1="294" x2="460" y2="330" stroke="#818cf8" strokeWidth="2" className="flow-line" />
      </svg>
    </div>
  );
}
