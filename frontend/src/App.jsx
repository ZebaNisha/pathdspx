import React, { useState } from "react";
import { MainLayout } from "./layouts/MainLayout";
import { usePathdspData } from "./hooks/usePathdspData";
import { api } from "./services/api";
import { DashboardPage } from "./pages/DashboardPage";
import { PredictPage } from "./pages/PredictPage";
import { ResultsPage } from "./pages/ResultsPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { AboutPage } from "./pages/AboutPage";

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [activePrediction, setActivePrediction] = useState(null);
  const [historyError, setHistoryError] = useState("");
  const { health, metadata, history, backendOnline, bootError, refreshAll } =
    usePathdspData();

  async function handleSelectHistory(predictionId) {
    setHistoryError("");
    try {
      const full = await api.getPrediction(predictionId);
      setActivePrediction(full);
      setActivePage("results");
    } catch (err) {
      setHistoryError(err.message || "Could not load saved prediction.");
    }
  }

  function handlePredictionComplete(result) {
    setActivePrediction(result);
    refreshAll();
    setActivePage("results");
  }

  return (
    <MainLayout
      activePage={activePage}
      onNavigate={setActivePage}
      health={health}
      backendOnline={backendOnline}
      onRefresh={refreshAll}
    >
      {historyError && (
        <div className="alert alert-error">{historyError}</div>
      )}

      {activePage === "dashboard" && (
        <DashboardPage
          health={health}
          metadata={metadata}
          history={history}
          backendOnline={backendOnline}
          bootError={bootError}
          onSelectPrediction={handleSelectHistory}
          onNavigate={setActivePage}
        />
      )}

      {activePage === "predict" && (
        <PredictPage
          metadata={metadata}
          health={health}
          backendOnline={backendOnline}
          onPredictionComplete={handlePredictionComplete}
        />
      )}

      {activePage === "results" && (
        <ResultsPage
          prediction={activePrediction}
          onNavigate={setActivePage}
        />
      )}

      {activePage === "explainability" && (
        <ExplainabilityPage
          prediction={activePrediction}
          metadata={metadata}
          onNavigate={setActivePage}
        />
      )}

      {activePage === "about" && <AboutPage />}
    </MainLayout>
  );
}
