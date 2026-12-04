import React from "react";

export function StatusBadge({ status, online }) {
  if (!online) {
    return <span className="badge badge-offline">Backend Offline</span>;
  }
  if (status === "Loaded") {
    return <span className="badge badge-loaded">Model: Loaded (Real ML)</span>;
  }
  return <span className="badge badge-demo">Model: Demo Mode</span>;
}
