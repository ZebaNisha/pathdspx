import { useCallback, useEffect, useState } from "react";
import { api } from "../services/api";

export function usePathdspData() {
  const [health, setHealth] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const [history, setHistory] = useState([]);
  const [backendOnline, setBackendOnline] = useState(false);
  const [loadingBoot, setLoadingBoot] = useState(true);
  const [bootError, setBootError] = useState("");

  const refreshAll = useCallback(async () => {
    setLoadingBoot(true);
    setBootError("");
    try {
      const [h, m, hist] = await Promise.all([
        api.getHealth(),
        api.getMetadata(),
        api.listPredictions(25),
      ]);
      setHealth(h);
      setMetadata(m);
      setHistory(hist);
      setBackendOnline(true);
    } catch (err) {
      setBackendOnline(false);
      setBootError(err.message || "Backend service unavailable.");
    } finally {
      setLoadingBoot(false);
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  return {
    health,
    metadata,
    history,
    backendOnline,
    loadingBoot,
    bootError,
    refreshAll,
  };
}
