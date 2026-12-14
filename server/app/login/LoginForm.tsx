"use client";
import { useState } from "react";

export function LoginForm({ needsCode }: { needsCode: boolean }) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    setBusy(true); setError(null);
    try {
      const r = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ password: f.get("password"), totp: f.get("totp") ?? "" }),
      });
      if (r.ok) { location.href = "/"; return; }
      setError((await r.json().catch(() => null))?.error ?? "Sign-in failed.");
    } catch { setError("Network error."); }
    setBusy(false);
  }
  return (
    <form onSubmit={submit}>
      <label>Passphrase<input name="password" type="password" autoComplete="current-password" required autoFocus /></label>
      {needsCode && (
        <label>Authenticator code<input name="totp" inputMode="numeric" autoComplete="one-time-code" pattern="[0-9 ]{6,7}" placeholder="123 456" required /></label>
      )}
      {error && <div className="error" role="alert">{error}</div>}
      <button className="btn primary" disabled={busy} style={{ padding: "11px 14px" }}>{busy ? "Checking…" : "Open the library"}</button>
    </form>
  );
}
