import React, { useState } from "react";
import { api } from "../services/api";
import { useAuth } from "../hooks/useAuth";

export function LoginPage({ onSuccess, onNavigate }) {
  const { login } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await login(email, password);
      onSuccess();
    } catch (err) {
      setError(err.message || "Login failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-container">
      <div className="card auth-card">
        <h2 className="card-title" style={{ fontSize: "1.3rem" }}>Sign in to PathDSP-X</h2>
        <p className="muted-p">Authenticate to access the drug sensitivity prediction workspace and your saved history.</p>
        {error && <div className="alert alert-error">{error}</div>}
        <form onSubmit={handleSubmit} className="auth-form">
          <div className="field">
            <label htmlFor="login-email">Email</label>
            <input
              id="login-email"
              type="email"
              className="input"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="researcher@institute.org"
            />
          </div>
          <div className="field">
            <label htmlFor="login-password">Password</label>
            <input
              id="login-password"
              type="password"
              className="input"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter your password"
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Signing in..." : "Sign In"}
          </button>
        </form>
        <div className="auth-links">
          <button type="button" className="link-btn" onClick={() => onNavigate("forgot-password")}>
            Forgot password?
          </button>
          <button type="button" className="link-btn" onClick={() => onNavigate("register")}>
            Create an account
          </button>
        </div>
      </div>
    </div>
  );
}

export function RegisterPage({ onSuccess, onNavigate }) {
  const { register } = useAuth();
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    if (password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    setLoading(true);
    try {
      await register(email, fullName, password);
      onSuccess();
    } catch (err) {
      setError(err.message || "Registration failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-container">
      <div className="card auth-card">
        <h2 className="card-title" style={{ fontSize: "1.3rem" }}>Create Research Account</h2>
        <p className="muted-p">Your predictions and pathway explanations are stored privately under your account.</p>
        {error && <div className="alert alert-error">{error}</div>}
        <form onSubmit={handleSubmit} className="auth-form">
          <div className="field">
            <label htmlFor="reg-name">Full Name</label>
            <input
              id="reg-name"
              type="text"
              className="input"
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Dr. Jane Doe"
            />
          </div>
          <div className="field">
            <label htmlFor="reg-email">Email</label>
            <input
              id="reg-email"
              type="email"
              className="input"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="researcher@institute.org"
            />
          </div>
          <div className="field">
            <label htmlFor="reg-password">Password (min 8 characters)</label>
            <input
              id="reg-password"
              type="password"
              className="input"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 8 characters"
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Creating account..." : "Create Account"}
          </button>
        </form>
        <div className="auth-links">
          <button type="button" className="link-btn" onClick={() => onNavigate("login")}>
            Already have an account? Sign in
          </button>
        </div>
      </div>
    </div>
  );
}

export function ResetPasswordPage({ onNavigate }) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  async function submit(event) {
    event.preventDefault();
    const token = new URLSearchParams(window.location.hash.split("?")[1]).get("token");
    const password = new FormData(event.currentTarget).get("password");
    setBusy(true);
    try {
      await api.auth.resetPassword(token, password);
      onNavigate("login");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }
  return <form className="auth-card card auth-form" onSubmit={submit}>
    <h2>Reset password</h2>
    <label>New password <input name="password" type="password" autoComplete="new-password" minLength={8} maxLength={128} required /></label>
    {error && <p role="alert">{error}</p>}
    <button className="btn btn-primary" disabled={busy}>Update password</button>
  </form>;
}

export function ForgotPasswordPage({ onNavigate }) {
  const [email, setEmail] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    setLoading(true);
    try {
      const res = await api.auth.forgotPassword(email);
      setResult(res);
    } catch (err) {
      setError(err.message || "Request failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-container">
      <div className="card auth-card">
        <h2 className="card-title" style={{ fontSize: "1.3rem" }}>Password Recovery</h2>
        <p className="muted-p">Enter your account email to request a password reset link.</p>
        {error && <div className="alert alert-error">{error}</div>}
        {result && (
          <div className={`alert ${result.email_delivery_configured ? "alert-info" : "alert-warn"}`}>
            {result.message}
          </div>
        )}
        <form onSubmit={handleSubmit} className="auth-form">
          <div className="field">
            <label htmlFor="fp-email">Email</label>
            <input
              id="fp-email"
              type="email"
              className="input"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="researcher@institute.org"
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Submitting..." : "Send Reset Link"}
          </button>
        </form>
        <div className="auth-links">
          <button type="button" className="link-btn" onClick={() => onNavigate("login")}>
            Back to Sign In
          </button>
        </div>
      </div>
    </div>
  );
}
