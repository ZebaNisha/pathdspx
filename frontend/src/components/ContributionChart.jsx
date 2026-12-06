import React from "react";

/**
 * Interactive diverging horizontal bar chart in clean SVG.
 * Positive attributions push -log10(IC50) higher (increased predicted sensitivity).
 * Negative attributions push -log10(IC50) lower (decreased predicted sensitivity).
 */
export function ContributionChart({
  items,
  labelKey = "pathway",
  valueKey = "attribution",
  selectedItem = null,
  onSelect = null,
}) {
  if (!items || items.length === 0) {
    return <p className="kpi-sub">No pathway attribution data available.</p>;
  }

  const maxAbs = Math.max(
    1e-6,
    ...items.map((item) => Math.abs(Number(item[valueKey]) || 0))
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
      {items.map((item, idx) => {
        const val = Number(item[valueKey]) || 0;
        const pct = Math.min(100, (Math.abs(val) / maxAbs) * 100);
        const isPos = val >= 0;
        const label = String(item[labelKey]);
        const isSelected = selectedItem && selectedItem[labelKey] === label && selectedItem.block === item.block;

        return (
          <div
            key={`${label}-${item.block || idx}`}
            role={onSelect ? "button" : undefined}
            tabIndex={onSelect ? 0 : undefined}
            aria-pressed={onSelect ? Boolean(isSelected) : undefined}
            onKeyDown={event => {
              if (onSelect && (event.key === "Enter" || event.key === " ")) {
                event.preventDefault();
                onSelect(item);
              }
            }}
            onClick={() => onSelect && onSelect(item)}
            style={{
              display: "grid",
              gridTemplateColumns: "minmax(0, 2fr) minmax(24px, 3fr) auto",
              alignItems: "center",
              gap: "12px",
              padding: "6px 8px",
              borderRadius: "6px",
              cursor: onSelect ? "pointer" : "default",
              background: isSelected ? "#eff6ff" : "transparent",
              border: isSelected ? "1px solid #93c5fd" : "1px solid transparent",
            }}
          >
            <div style={{ fontSize: "0.8rem", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={label}>
              <span style={{ fontWeight: 600 }}>{label}</span>
              {item.block && (
                <span style={{ marginLeft: "6px", fontSize: "0.72rem", color: "#64748b" }}>
                  [{item.block}]
                </span>
              )}
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                alignItems: "center",
                height: "14px",
                background: "#f1f5f9",
                borderRadius: "4px",
                overflow: "hidden",
              }}
            >
              <div style={{ display: "flex", justifyContent: "flex-end", height: "100%" }}>
                {!isPos && (
                  <div
                    style={{
                      width: `${pct}%`,
                      height: "100%",
                      backgroundColor: "#c2410c",
                    }}
                  />
                )}
              </div>
              <div style={{ display: "flex", justifyContent: "flex-start", height: "100%", borderLeft: "1px solid #94a3b8" }}>
                {isPos && (
                  <div
                    style={{
                      width: `${pct}%`,
                      height: "100%",
                      backgroundColor: "#0f766e",
                    }}
                  />
                )}
              </div>
            </div>

            <div className={`mono ${isPos ? "pos-text" : "neg-text"}`} style={{ fontSize: "0.78rem", textAlign: "right" }}>
              {val >= 0 ? "+" : ""}
              {val.toFixed(4)}
            </div>
          </div>
        );
      })}
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.75rem", color: "#52647f", marginTop: "4px" }}>
        <span>Negative: lowers predicted -log10(IC50)</span>
        <span>Positive: raises predicted -log10(IC50)</span>
      </div>
    </div>
  );
}
