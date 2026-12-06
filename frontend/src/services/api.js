const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

let csrfToken = "";

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`;
  const method = (options.method || "GET").toUpperCase();
  const headers = {
    "Content-Type": "application/json",
    ...(options.headers || {}),
  };

  if (method !== "GET" && method !== "HEAD") {
    if (csrfToken) {
      headers["X-CSRF-Token"] = csrfToken;
    }
  }

  let response;
  try {
    response = await fetch(url, {
      ...options,
      method,
      headers,
      credentials: "include",
      signal: AbortSignal.timeout(95000),
    });
  } catch {
    throw new Error(
      "Unable to reach the PathDSP-X backend API. Check server connectivity."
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
    const message = Array.isArray(detail)
      ? detail.map(({ loc, msg }) => `${loc.slice(1).join(".") || "Request"}: ${msg}`).join("; ")
      : detail;
    const err = new Error(message);
    err.status = response.status;
    throw err;
  }
  if (body && typeof body.authenticated === "boolean") csrfToken = body.csrf_token || "";
  if (body?.status === "logged_out") csrfToken = "";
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
  listPredictions: (limit = 50) => request(`/api/v1/predictions?limit=${limit}`),
  getPrediction: (id) => request(`/api/v1/predictions/${encodeURIComponent(id)}`),
  auth: {
    me: () => request("/api/v1/auth/session"),
    register: (payload) =>
      request("/api/v1/auth/register", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    login: (payload) =>
      request("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    logout: () =>
      request("/api/v1/auth/logout", {
        method: "POST",
      }),
    forgotPassword: (email) =>
      request("/api/v1/auth/forgot-password", {
        method: "POST",
        body: JSON.stringify({ email }),
      }),
    resetPassword: (token, new_password) =>
      request("/api/v1/auth/reset-password", {
        method: "POST",
        body: JSON.stringify({ token, new_password }),
      }),
  },
};
