"use client";

import React, { useState } from "react";

interface ModelStat {
  key: string;
  label: string;
  provider: string;
  model_id: string;
  id_verified: boolean;
  enabled: boolean;
  requests: number;
  errors: number;
  last_error?: string;
}

interface ModeGroup {
  slug: string;
  display_name: string;
  daily_limit: number;
  models: ModelStat[];
}

export default function AdminModelsPage() {
  const [password, setPassword] = useState("");
  const [authed, setAuthed] = useState(false);
  const [modes, setModes] = useState<ModeGroup[]>([]);
  const [adminModels, setAdminModels] = useState<ModelStat[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [nemoPrompt, setNemoPrompt] = useState("");
  const [nemoReply, setNemoReply] = useState<string | null>(null);

  const loadOverview = async (pw: string) => {
    setError(null);
    const res = await fetch("/api/lumo/admin/models", {
      headers: { "X-Admin-Password": pw },
      cache: "no-store",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setAuthed(false);
      setError(String(data?.detail || "Invalid admin password"));
      return;
    }
    setModes(Array.isArray(data?.modes) ? data.modes : []);
    setAdminModels(Array.isArray(data?.admin_only_models) ? data.admin_only_models : []);
    setAuthed(true);
  };

  const toggleModel = async (modelKey: string, nextEnabled: boolean) => {
    setBusyKey(modelKey);
    try {
      const res = await fetch("/api/lumo/admin/models?action=toggle", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Admin-Password": password },
        body: JSON.stringify({ model_key: modelKey, enabled: nextEnabled }),
      });
      if (res.ok) await loadOverview(password);
    } finally {
      setBusyKey(null);
    }
  };

  const runNemotron = async () => {
    if (!nemoPrompt.trim()) return;
    setBusyKey("nemotron");
    setNemoReply(null);
    try {
      const res = await fetch("/api/lumo/admin/models?action=nemotron", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Admin-Password": password },
        body: JSON.stringify({ prompt: nemoPrompt.trim() }),
      });
      const data = await res.json().catch(() => ({}));
      setNemoReply(res.ok ? String(data?.content || "") : `Error: ${data?.detail || res.status}`);
      await loadOverview(password);
    } finally {
      setBusyKey(null);
    }
  };

  return (
    <main style={{ minHeight: "100vh", background: "#070b16", color: "#e2e8f0", padding: "24px 16px" }}>
      <div style={{ maxWidth: 880, margin: "0 auto" }}>
        <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 6 }}>LUMO Admin — Models &amp; Quotas</h1>
        <p style={{ fontSize: 13, color: "#94a3b8", marginBottom: 18 }}>
          Server-verified password required. API keys stay strictly on the server.
        </p>

        {!authed ? (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void loadOverview(password);
            }}
            style={{ display: "flex", gap: 8, maxWidth: 420 }}
          >
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter ADMIN_PANEL_PASSWORD"
              style={{
                flex: 1,
                padding: "9px 12px",
                borderRadius: 10,
                border: "1px solid rgba(148,163,184,0.3)",
                background: "#0f172a",
                color: "#f8fafc",
              }}
            />
            <button
              type="submit"
              style={{
                padding: "9px 16px",
                borderRadius: 10,
                border: "none",
                background: "#2563eb",
                color: "#fff",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              Unlock
            </button>
          </form>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
            {modes.map((m) => (
              <section
                key={m.slug}
                style={{
                  padding: 14,
                  borderRadius: 14,
                  background: "rgba(15,23,42,0.85)",
                  border: "1px solid rgba(148,163,184,0.2)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 10 }}>
                  <strong style={{ fontSize: 15 }}>{m.display_name}</strong>
                  <span style={{ fontSize: 12, color: "#93c5fd" }}>Daily limit: {m.daily_limit} / user</span>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {m.models.map((item, idx) => (
                    <div
                      key={item.key}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 10,
                        padding: "8px 10px",
                        borderRadius: 10,
                        background: "rgba(2,6,23,0.55)",
                      }}
                    >
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontSize: 13, fontWeight: 600 }}>
                          {idx + 1}. {item.label}{" "}
                          {!item.id_verified ? (
                            <span style={{ fontSize: 11, color: "#fbbf24" }}>(ID unverified)</span>
                          ) : null}
                        </div>
                        <div style={{ fontSize: 11.5, color: "#94a3b8" }}>
                          {item.model_id} · Requests: <b>{item.requests}</b> · Errors: <b>{item.errors}</b>
                        </div>
                      </div>
                      <button
                        type="button"
                        disabled={busyKey === item.key}
                        onClick={() => void toggleModel(item.key, !item.enabled)}
                        style={{
                          padding: "5px 12px",
                          borderRadius: 999,
                          border: "1px solid rgba(148,163,184,0.3)",
                          background: item.enabled ? "rgba(16,185,129,0.22)" : "rgba(239,68,68,0.2)",
                          color: item.enabled ? "#a7f3d0" : "#fecaca",
                          fontSize: 12,
                          fontWeight: 700,
                          cursor: "pointer",
                        }}
                      >
                        {item.enabled ? "ON" : "OFF"}
                      </button>
                    </div>
                  ))}
                </div>
              </section>
            ))}

            <section
              style={{
                padding: 14,
                borderRadius: 14,
                background: "rgba(30,27,75,0.45)",
                border: "1px solid rgba(129,140,248,0.35)",
              }}
            >
              <strong style={{ fontSize: 15 }}>Admin-Only Model (Never in Public Fallback)</strong>
              {adminModels.map((item) => (
                <div
                  key={item.key}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                    marginTop: 10,
                    padding: "8px 10px",
                    borderRadius: 10,
                    background: "rgba(2,6,23,0.6)",
                  }}
                >
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600 }}>{item.label}</div>
                    <div style={{ fontSize: 11.5, color: "#94a3b8" }}>
                      {item.model_id} · Requests: <b>{item.requests}</b> · Errors: <b>{item.errors}</b>
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={busyKey === item.key}
                    onClick={() => void toggleModel(item.key, !item.enabled)}
                    style={{
                      padding: "5px 12px",
                      borderRadius: 999,
                      border: "1px solid rgba(148,163,184,0.3)",
                      background: item.enabled ? "rgba(16,185,129,0.22)" : "rgba(239,68,68,0.2)",
                      color: item.enabled ? "#a7f3d0" : "#fecaca",
                      fontSize: 12,
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    {item.enabled ? "ON" : "OFF"}
                  </button>
                </div>
              ))}

              <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
                <input
                  type="text"
                  value={nemoPrompt}
                  onChange={(e) => setNemoPrompt(e.target.value)}
                  placeholder="Test NVIDIA Nemotron 3 Ultra (Admin Only)..."
                  style={{
                    flex: 1,
                    padding: "8px 10px",
                    borderRadius: 9,
                    border: "1px solid rgba(148,163,184,0.3)",
                    background: "#020617",
                    color: "#f8fafc",
                    fontSize: 12.5,
                  }}
                />
                <button
                  type="button"
                  disabled={busyKey === "nemotron"}
                  onClick={() => void runNemotron()}
                  style={{
                    padding: "8px 14px",
                    borderRadius: 9,
                    border: "none",
                    background: "#4f46e5",
                    color: "#fff",
                    fontWeight: 700,
                    fontSize: 12.5,
                    cursor: "pointer",
                  }}
                >
                  Run
                </button>
              </div>
              {nemoReply ? (
                <pre
                  style={{
                    marginTop: 10,
                    padding: 10,
                    borderRadius: 9,
                    background: "#020617",
                    color: "#cbd5e1",
                    fontSize: 12,
                    whiteSpace: "pre-wrap",
                  }}
                >
                  {nemoReply}
                </pre>
              ) : null}
            </section>
          </div>
        )}

        {error ? <p style={{ color: "#f87171", marginTop: 12, fontSize: 13 }}>{error}</p> : null}
      </div>
    </main>
  );
}
