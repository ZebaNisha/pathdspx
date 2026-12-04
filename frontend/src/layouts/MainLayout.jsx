import React from "react";
import { StatusBadge } from "../components/StatusBadge";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard" },
  { id: "predict", label: "Drug Sensitivity Prediction" },
  { id: "results", label: "Prediction Results" },
  { id: "explainability", label: "Explainability Explorer" },
  { id: "about", label: "About Project" },
];

export function MainLayout({
  activePage,
  onNavigate,
  health,
  backendOnline,
  onRefresh,
  children,
}) {
  const currentTitle =
    NAV_ITEMS.find((item) => item.id === activePage)?.label || "PathDSP";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <h1 className="brand-title">PathDSP</h1>
          <p className="brand-sub">Pathway-Enriched Drug Sensitivity Workbench</p>
        </div>

        <nav className="nav-list" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-btn ${activePage === item.id ? "active" : ""}`}
              onClick={() => onNavigate(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div>Tang &amp; Gottlieb (2021) + PathDSP-X</div>
          <div style={{ marginTop: "4px" }}>
            {health ? `Attribution: ${health.attribution_backend}` : "API offline"}
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <h2 className="topbar-title">{currentTitle}</h2>
          <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
            <StatusBadge
              status={health?.model_status || "Demo"}
              online={backendOnline}
            />
            <button type="button" className="btn btn-secondary" onClick={onRefresh}>
              Refresh
            </button>
          </div>
        </header>

        <main className="content">{children}</main>
      </div>
    </div>
  );
}
