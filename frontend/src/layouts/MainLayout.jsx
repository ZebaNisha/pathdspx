import React from "react";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../hooks/useAuth";

export function MainLayout({
  activePage,
  onNavigate,
  health,
  backendOnline,
  children,
}) {
  const { user, logout } = useAuth();

  const navItems = [
    { id: "landing", label: "Home", public: true },
    { id: "predict", label: "Predict", public: false },
    { id: "history", label: "History", public: false },
    { id: "methodology", label: "Methodology", public: true },
  ];

  return (
    <div className="app-root">
      <header className="top-nav">
        <div className="top-nav-inner">
          <button
            type="button"
            className="brand-btn"
            onClick={() => onNavigate("landing")}
          >
            <span className="brand-dot" />
            <span className="brand-name">PathDSP-X</span>
          </button>

          <nav className="top-nav-links" aria-label="Primary navigation">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`top-nav-link ${activePage === item.id ? "active" : ""}`}
                onClick={() => onNavigate(item.id)}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="top-nav-right">
            <StatusBadge
              status={health?.model_status || "Demo"}
              online={backendOnline}
            />
            {user ? (
              <div className="user-menu">
                <span className="user-pill" title={user.email}>
                  {user.full_name}
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={async () => {
                    await logout();
                    onNavigate("landing");
                  }}
                >
                  Log out
                </button>
              </div>
            ) : (
              <div className="user-menu">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => onNavigate("login")}
                >
                  Sign In
                </button>
                <button
                  type="button"
                  className="btn btn-teal btn-sm"
                  onClick={() => onNavigate("register")}
                >
                  Register
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      <main className={activePage === "landing" ? "" : "page-shell"}>
        {children}
      </main>
    </div>
  );
}
