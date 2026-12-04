const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`;
  let response;
  try {
    response = await fetch(url, {
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });
  } catch (networkErr) {
    throw new Error(
      "Unable to reach backend API. Verify the FastAPI server is running on port 8000."
    );
  }

  let body = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    body = await response.json();
  }

  if (!response.ok) {
    const detail =
      (body && (body.detail || body.message)) ||
      `Request failed with status ${response.status}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return body;
}

export const api = {
  getHealth: () => request("/health"),
  getMetadata: () => request("/api/v1/metadata"),
  predict: (payload) =>
    request("/api/v1/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listPredictions: (limit = 25) => request(`/api/v1/predictions?limit=${limit}`),
  getPrediction: (id) => request(`/api/v1/predictions/${encodeURIComponent(id)}`),
};
