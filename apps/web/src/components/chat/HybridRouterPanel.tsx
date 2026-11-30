"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Markdown } from "./Markdown";

type RoutingPolicy = "balanced" | "speed_first" | "quality_first" | "cost_saver" | "cascade";

interface CircuitInfo {
  slug: string;
  state: "CLOSED" | "HALF_OPEN" | "OPEN";
  success_count: number;
  failure_count: number;
  avg_latency_ms: number;
  last_error: string | null;
}

interface TierInfo {
  slug: string;
  display_name: string;
  rank: number;
  recommended_thinking: string;
  relative_cost_per_1k: number;
  est_ttft_ms: number;
  est_tps: number;
  engine_hint: string;
  circuit: CircuitInfo;
}

interface DecisionRecord {
  decision_id: string;
  timestamp: string;
  prompt_preview: string;
  policy: RoutingPolicy;
  complexity_score: number;
  complexity_tier: string;
  intent_domain: string;
  primary_model: string;
  selected_model: string;
  thinking_mode: string;
  fallback_chain: string[];
  failover_triggered: boolean;
  cache_hit: boolean;
  cache_similarity: number;
  est_cost_savings_pct: number;
  est_latency_ms: number;
  actual_latency_ms?: number | null;
  reasons: string[];
  signals: Record<string, number>;
}

interface RouterStatusPayload {
  ready: boolean;
  llm_configured: boolean;
  default_policy: RoutingPolicy;
  cache_enabled: boolean;
  cache_entries: number;
  tiers: TierInfo[];
  telemetry: {
    total_routed: number;
    cache_hits: number;
    cache_hit_rate_pct: number;
    cumulative_cost_savings_pct: number;
    tier_distribution: Record<string, number>;
    recent_decisions: DecisionRecord[];
  };
}

export interface HybridRouterPanelProps {
  onSelectModel?: (modelSlug: string) => void;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

const TEST_PRESETS = [
  {
    label: "⚡ Simple QA",
    prompt: "25% of 480 kitna hota hai?",
  },
  {
    label: "💻 Code Debug",
    prompt: "Fix this FastAPI async SQLAlchemy session leak and optimize the SQL query:\n```python\nasync def get_users(db):\n    return await db.execute('SELECT * FROM users')\n```",
  },
  {
    label: "🏗️ Distributed Arch",
    prompt: "Design a production-grade zero-trust distributed RAG architecture using Next.js 15, FastAPI, Neon PostgreSQL pgvector, vLLM continuous batching, and SSRF protection with trade-offs and failure modes.",
  },
  {
    label: "📚 Ultra Longform",
    prompt: "Write a 10k lines comprehensive production engineering whitepaper and multi-file implementation blueprint for a private self-hosted AI platform.",
  },
];

const POLICY_META: Array<{ id: RoutingPolicy; label: string; hint: string }> = [
  { id: "balanced", label: "⚖️ Balanced", hint: "Optimal quality-to-speed ratio" },
  { id: "speed_first", label: "⚡ Speed First", hint: "Lowest TTFT / fast tier priority" },
  { id: "quality_first", label: "🧠 Quality First", hint: "Biases toward Pro Ultra / Max" },
  { id: "cost_saver", label: "💰 Cost Saver", hint: "Aggressive downshift + cache priority" },
  { id: "cascade", label: "🌊 Cascade", hint: "Fast tier first, escalate on high complexity" },
];

export const HybridRouterPanel: React.FC<HybridRouterPanelProps> = ({
  onSelectModel,
  onClose,
  onToast,
}) => {
  const [status, setStatus] = useState<RouterStatusPayload | null>(null);
  const [policy, setPolicy] = useState<RoutingPolicy>("balanced");
  const [prompt, setPrompt] = useState(TEST_PRESETS[2].prompt);
  const [decision, setDecision] = useState<DecisionRecord | null>(null);
  const [streamOutput, setStreamOutput] = useState("");
  const [isRunning, setIsRunning] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const loadStatus = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/router", { method: "GET" });
      const data = await res.json().catch(() => null);
      if (res.ok && data?.tiers) {
        setStatus(data as RouterStatusPayload);
        setPolicy(data.default_policy || "balanced");
      }
    } catch {}
  }, []);

  useEffect(() => {
    loadStatus();
  }, [loadStatus]);

  const applyPolicy = async (nextPolicy: RoutingPolicy) => {
    setPolicy(nextPolicy);
    const res = await fetch("/api/lumo/router", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "policy", default_policy: nextPolicy }),
    });
    const data = await res.json().catch(() => null);
    if (res.ok && data?.tiers) {
      setStatus(data as RouterStatusPayload);
      if (onToast) onToast("Routing policy switched to " + nextPolicy.toUpperCase());
    }
  };

  const toggleCircuit = async (slug: string, currentState: string) => {
    setBusy(slug);
    try {
      const res = await fetch("/api/lumo/router", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "circuit",
          model_slug: slug,
          circuit_action: currentState === "OPEN" ? "reset" : "trip",
        }),
      });
      const data = await res.json().catch(() => null);
      if (res.ok && data?.status) {
        setStatus(data.status as RouterStatusPayload);
        if (onToast) {
          onToast(
            slug + (currentState === "OPEN" ? " circuit RESET (healthy)" : " circuit TRIPPED (failover active)")
          );
        }
      }
    } finally {
      setBusy(null);
    }
  };

  const runDryInspect = async () => {
    if (prompt.trim().length < 2) return;
    setBusy("decide");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/router", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "decide",
          prompt: prompt.trim(),
          policy,
          record_telemetry: true,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data?.decision) {
        setDecision(data.decision as DecisionRecord);
        if (data.status) setStatus(data.status as RouterStatusPayload);
        if (onSelectModel) onSelectModel(data.decision.selected_model);
      } else {
        setErrorMsg(data?.detail || "Route classification failed.");
      }
    } finally {
      setBusy(null);
    }
  };

  const runAutoRoutedStream = async () => {
    if (prompt.trim().length < 2 || isRunning) return;
    setIsRunning(true);
    setErrorMsg(null);
    setStreamOutput("");

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/router", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          action: "stream",
          prompt: prompt.trim(),
          policy,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(errData?.detail || "Auto-Routed execution failed.");
        setIsRunning(false);
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let currentEvent = "message";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (line.startsWith("event:")) {
            currentEvent = line.slice(6).trim();
            continue;
          }
          if (!line.startsWith("data:")) continue;
          const payloadStr = line.slice(5).trim();
          if (!payloadStr || payloadStr === "[DONE]") continue;
          try {
            const payload = JSON.parse(payloadStr);
            if (currentEvent === "routing_decision") {
              setDecision(payload as DecisionRecord);
              if (onSelectModel && payload.selected_model) {
                onSelectModel(String(payload.selected_model));
              }
            } else if (currentEvent === "token" && typeof payload.delta === "string") {
              setStreamOutput((prev) => prev + payload.delta);
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Routing error.");
            }
          } catch {}
        }
      }
      await loadStatus();
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsRunning(false);
      abortRef.current = null;
    }
  };

  const scoreColor =
    !decision
      ? "#F97316"
      : decision.complexity_score < 25
      ? "#22C55E"
      : decision.complexity_score < 55
      ? "#38BDF8"
      : decision.complexity_score < 78
      ? "#F97316"
      : "#EC4899";

  return (
    <div
      style={{
        background: "linear-gradient(155deg, #060a14 0%, #0f172a 100%)",
        border: "1px solid rgba(249, 115, 22, 0.42)",
        borderRadius: 18,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        boxShadow: "0 20px 55px rgba(0, 0, 0, 0.52)",
      }}
    >
      <style>{`
        @keyframes lumoRoutePulse {
          0%, 100% { box-shadow: 0 0 8px #F97316; transform: scale(1); }
          50% { box-shadow: 0 0 18px #38BDF8; transform: scale(1.18); }
        }
      `}</style>

      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span
            style={{
              width: 10,
              height: 10,
              borderRadius: "50%",
              background: "#F97316",
              animation: "lumoRoutePulse 2s infinite",
            }}
          />
          <div>
            <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316" }}>
              🧭 LUMO Smart Hybrid Auto-Routing Control Plane
            </div>
            <div style={{ fontSize: 12, color: "#94A3B8" }}>
              6-signal complexity classifier · Circuit-breaker failover · Semantic cache · Live cost/latency telemetry
            </div>
          </div>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            onClick={async () => {
              await fetch("/api/lumo/router", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ action: "clear_cache" }),
              });
              await loadStatus();
              if (onToast) onToast("Semantic cache cleared!");
            }}
            style={{
              background: "rgba(255,255,255,0.06)",
              border: "1px solid rgba(255,255,255,0.12)",
              color: "#CBD5E1",
              borderRadius: 8,
              padding: "6px 10px",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            🗑️ Clear Cache ({status?.cache_entries ?? 0})
          </button>
          {onClose && (
            <button
              type="button"
              onClick={() => {
                abortRef.current?.abort();
                onClose();
              }}
              style={{
                background: "rgba(255,255,255,0.06)",
                border: "1px solid rgba(255,255,255,0.12)",
                color: "#E2E8F0",
                borderRadius: 8,
                padding: "6px 10px",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              Close
            </button>
          )}
        </div>
      </div>

      {/* Policy Pills */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {POLICY_META.map((p) => (
          <button
            key={p.id}
            type="button"
            title={p.hint}
            onClick={() => applyPolicy(p.id)}
            style={{
              padding: "6px 12px",
              borderRadius: 999,
              fontSize: 12,
              fontWeight: 700,
              cursor: "pointer",
              background: policy === p.id ? "#F97316" : "rgba(255,255,255,0.06)",
              color: policy === p.id ? "#0B1120" : "#CBD5E1",
              border: policy === p.id ? "1px solid #F97316" : "1px solid rgba(255,255,255,0.12)",
            }}
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Telemetry Summary Strip */}
      {status && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: 8 }}>
          {[
            ["Est. Cost Savings", status.telemetry.cumulative_cost_savings_pct + "%", "#22C55E"],
            ["Routed Decisions", String(status.telemetry.total_routed), "#38BDF8"],
            ["Cache Hit Rate", status.telemetry.cache_hit_rate_pct + "%", "#A855F7"],
            ["Active Policy", status.default_policy.toUpperCase(), "#F97316"],
          ].map(([lbl, val, col]) => (
            <div
              key={lbl}
              style={{
                background: "rgba(255,255,255,0.03)",
                border: "1px solid rgba(255,255,255,0.09)",
                borderRadius: 10,
                padding: 10,
              }}
            >
              <div style={{ fontSize: 11, color: "#94A3B8", textTransform: "uppercase" }}>{lbl}</div>
              <div style={{ fontSize: 16, fontWeight: 800, color: col, marginTop: 2 }}>{val}</div>
            </div>
          ))}
        </div>
      )}

      {/* Circuit Breakers Grid (Trip / Reset live failover) */}
      {status && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(195px, 1fr))", gap: 8 }}>
          {status.tiers.map((t) => {
            const isOpen = t.circuit.state === "OPEN";
            const isSelected = decision?.selected_model === t.slug;
            return (
              <div
                key={t.slug}
                style={{
                  background: isSelected ? "rgba(249, 115, 22, 0.12)" : "rgba(255,255,255,0.03)",
                  border: isOpen
                    ? "1px solid rgba(239, 68, 68, 0.55)"
                    : isSelected
                    ? "1px solid #F97316"
                    : "1px solid rgba(255,255,255,0.1)",
                  borderRadius: 12,
                  padding: 10,
                  display: "flex",
                  flexDirection: "column",
                  gap: 5,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong style={{ fontSize: 13 }}>{t.display_name}</strong>
                  <span
                    style={{
                      fontSize: 10.5,
                      fontWeight: 800,
                      color: isOpen ? "#FCA5A5" : "#4ADE80",
                    }}
                  >
                    ● {t.circuit.state}
                  </span>
                </div>
                <div style={{ fontSize: 11, color: "#94A3B8" }}>
                  ~{t.est_ttft_ms}ms TTFT · {t.est_tps} tok/s · Cost {t.relative_cost_per_1k}x
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 2 }}>
                  <span style={{ fontSize: 10.5, color: "#CBD5E1" }}>
                    Hits: {status.telemetry.tier_distribution[t.slug] || 0}
                  </span>
                  <button
                    type="button"
                    disabled={busy === t.slug}
                    onClick={() => toggleCircuit(t.slug, t.circuit.state)}
                    style={{
                      background: isOpen ? "rgba(34, 197, 94, 0.16)" : "rgba(239, 68, 68, 0.14)",
                      border: isOpen
                        ? "1px solid rgba(34, 197, 94, 0.4)"
                        : "1px solid rgba(239, 68, 68, 0.35)",
                      color: isOpen ? "#86EFAC" : "#FCA5A5",
                      borderRadius: 6,
                      padding: "2px 8px",
                      fontSize: 11,
                      cursor: "pointer",
                    }}
                  >
                    {isOpen ? "Reset Circuit" : "Simulate Outage"}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Test Prompt Presets */}
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
        <span style={{ fontSize: 11.5, color: "#94A3B8", fontWeight: 700 }}>TEST PROMPTS:</span>
        {TEST_PRESETS.map((tp) => (
          <button
            key={tp.label}
            type="button"
            onClick={() => setPrompt(tp.prompt)}
            style={{
              background: "rgba(255,255,255,0.05)",
              border: "1px solid rgba(255,255,255,0.12)",
              color: "#E2E8F0",
              borderRadius: 999,
              padding: "4px 10px",
              fontSize: 11.5,
              cursor: "pointer",
            }}
          >
            {tp.label}
          </button>
        ))}
      </div>

      {/* Prompt Box + Action Buttons */}
      <textarea
        rows={3}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="Enter any prompt to inspect complexity signals, fallback chain, and auto-routed execution..."
        style={{
          background: "#111827",
          border: "1px solid rgba(255,255,255,0.14)",
          borderRadius: 10,
          padding: 10,
          color: "#F8FAFC",
          fontSize: 13,
        }}
      />

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        <button
          type="button"
          disabled={busy === "decide"}
          onClick={runDryInspect}
          style={{
            background: "rgba(56, 189, 248, 0.16)",
            border: "1px solid rgba(56, 189, 248, 0.4)",
            color: "#7DD3FC",
            borderRadius: 10,
            padding: "8px 16px",
            fontWeight: 700,
            cursor: "pointer",
            fontSize: 13,
          }}
        >
          {busy === "decide" ? "Classifying..." : "🔍 Inspect Route (Dry-Run)"}
        </button>
        <button
          type="button"
          onClick={
            isRunning
              ? () => {
                  abortRef.current?.abort();
                  setIsRunning(false);
                }
              : runAutoRoutedStream
          }
          style={{
            background: isRunning ? "#EF4444" : "linear-gradient(135deg, #F97316, #EA580C)",
            color: isRunning ? "#FFF" : "#0B1120",
            border: "none",
            borderRadius: 10,
            padding: "8px 18px",
            fontWeight: 800,
            cursor: "pointer",
            fontSize: 13,
          }}
        >
          {isRunning ? "Stop" : "🚀 Auto-Route & Stream"}
        </button>
      </div>

      {errorMsg && (
        <div
          style={{
            background: "rgba(239, 68, 68, 0.12)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            borderRadius: 10,
            padding: "8px 12px",
            color: "#FCA5A5",
            fontSize: 13,
          }}
        >
          {errorMsg}
        </div>
      )}

      {/* Complexity Signal Breakdown & Fallback Chain */}
      {decision && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(249, 115, 22, 0.32)",
            borderRadius: 14,
            padding: 14,
            display: "flex",
            flexDirection: "column",
            gap: 10,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <div>
              <span style={{ fontSize: 12, color: "#94A3B8" }}>SELECTED TARGET: </span>
              <strong style={{ fontSize: 15, color: "#F97316" }}>{decision.selected_model}</strong>
              <span style={{ fontSize: 12, color: "#CBD5E1", marginLeft: 8 }}>
                Thinking: <strong>{decision.thinking_mode.toUpperCase()}</strong> · Intent:{" "}
                <strong>{decision.intent_domain}</strong>
              </span>
            </div>
            <div style={{ fontSize: 13, fontWeight: 800, color: scoreColor }}>
              Complexity {decision.complexity_score} / 100 ({decision.complexity_tier.toUpperCase()}) ·{" "}
              Save {decision.est_cost_savings_pct}%
            </div>
          </div>

          {/* 6-Axis Signal Bars */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 8 }}>
            {Object.entries(decision.signals).map(([sigName, pct]) => (
              <div key={sigName} style={{ fontSize: 11.5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", color: "#CBD5E1", marginBottom: 3 }}>
                  <span>{sigName.replace(/_/g, " ")}</span>
                  <strong>{pct}%</strong>
                </div>
                <div style={{ height: 6, background: "rgba(255,255,255,0.08)", borderRadius: 999, overflow: "hidden" }}>
                  <div
                    style={{
                      width: Math.max(3, pct) + "%",
                      height: "100%",
                      background: "linear-gradient(90deg, #F97316, #38BDF8)",
                      transition: "width 0.45s ease",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div style={{ fontSize: 12, color: "#CBD5E1" }}>
            <strong>Fallback Chain:</strong> {decision.fallback_chain.join("  →  ")}
            {decision.failover_triggered && (
              <span style={{ color: "#FCA5A5", marginLeft: 8, fontWeight: 700 }}>
                (Failover triggered from {decision.primary_model}!)
              </span>
            )}
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 12, color: "#94A3B8" }}>
            {decision.reasons.map((r, i) => (
              <div key={i}>• {r}</div>
            ))}
          </div>
        </div>
      )}

      {/* Live Auto-Routed Output */}
      {streamOutput && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 12,
            padding: 14,
          }}
        >
          {React.createElement(Markdown, {
            content: streamOutput,
            isStreaming: isRunning,
            onToast,
          })}
        </div>
      )}
    </div>
  );
};
