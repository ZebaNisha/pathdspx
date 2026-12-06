import React, { useEffect, useState } from "react";
import { AuthProvider, useAuth } from "./hooks/useAuth";
import { MainLayout } from "./layouts/MainLayout";
import { api } from "./services/api";
import { LandingPage } from "./pages/LandingPage";
import { MethodologyPage } from "./pages/MethodologyPage";
import { ForgotPasswordPage, LoginPage, RegisterPage, ResetPasswordPage } from "./pages/AuthPages";
import { PredictWorkspacePage } from "./pages/PredictWorkspacePage";
import { HistoryPage } from "./pages/HistoryPage";

const PROTECTED_PAGES = new Set(["predict", "history"]);

function parseHashRoute() {
  const raw = window.location.hash.replace(/^#\/?/, "").split("?")[0].trim();
  const valid = new Set([
    "landing",
    "predict",
    "history",
    "methodology",
    "login",
    "register",
    "forgot-password",
    "reset-password",
  ]);
  return valid.has(raw) ? raw : "landing";
}

function AppShell() {
  const { user, loadingAuth } = useAuth();
  const [activePage, setActivePage] = useState(parseHashRoute);
  const [returnTo, setReturnTo] = useState("predict");
  const [health, setHealth] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [activePrediction, setActivePrediction] = useState(null);
  useEffect(() => setActivePrediction(null), [user?.id]);

  useEffect(() => {
    const onHashChange = () => setActivePage(parseHashRoute());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    async function boot() {
      try {
        const [h, m] = await Promise.all([api.getHealth(), api.getMetadata()]);
        setHealth(h);
        setMetadata(m);
        setBackendOnline(true);
      } catch {
        setBackendOnline(false);
      }
    }
    boot();
  }, []);

  function navigate(page) {
    if (PROTECTED_PAGES.has(page) && !user && !loadingAuth) {
      setReturnTo(page);
      window.location.hash = "#/login";
      setActivePage("login");
      return;
    }
    window.location.hash = `#/${page === "landing" ? "" : page}`;
    setActivePage(page);
  }

  useEffect(() => {
    if (!loadingAuth && !user && PROTECTED_PAGES.has(activePage)) {
      setReturnTo(activePage);
      window.location.hash = "#/login";
      setActivePage("login");
    }
  }, [loadingAuth, user, activePage]);

  async function handleOpenPrediction(predictionId) {
    const full = await api.getPrediction(predictionId);
    setActivePrediction(full);
    navigate("predict");
  }

  return (
    <MainLayout
      activePage={activePage}
      onNavigate={navigate}
      health={health}
      backendOnline={backendOnline}
    >
      {activePage === "landing" && (
        <LandingPage metadata={metadata} user={user} onNavigate={navigate} />
      )}
      {activePage === "methodology" && <MethodologyPage />}
      {activePage === "login" && (
        <LoginPage
          onSuccess={() => { window.location.hash = `#/${returnTo}`; }}
          onNavigate={navigate}
        />
      )}
      {activePage === "register" && (
        <RegisterPage
          onSuccess={() => { window.location.hash = `#/${returnTo}`; }}
          onNavigate={navigate}
        />
      )}
      {activePage === "forgot-password" && (
        <ForgotPasswordPage onNavigate={navigate} />
      )}
      {activePage === "reset-password" && <ResetPasswordPage onNavigate={navigate} />}
      {activePage === "predict" && user && (
        <PredictWorkspacePage
          metadata={metadata}
          health={health}
          backendOnline={backendOnline}
          activePrediction={activePrediction}
          onPredictionComplete={setActivePrediction}
        />
      )}
      {activePage === "history" && user && (
        <HistoryPage onOpenPrediction={handleOpenPrediction} />
      )}
    </MainLayout>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <AppShell />
    </AuthProvider>
  );
}
