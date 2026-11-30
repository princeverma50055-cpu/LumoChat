"use client";

import React, { useState } from "react";

type Strategy = "balanced" | "aggressive" | "preserve_code";

interface AnalysisResult {
  message_count: number;
  estimated_tokens: number;
  max_context_tokens: number;
  utilization_percent: number;
  needs_compression: boolean;
  code_block_count: number;
  recommended_strategy: Strategy;
}

interface CompressionOutput {
  summary_text: string;
  engine_used: string;
  strategy: string;
  original_message_count: number;
  compressed_message_count: number;
  original_tokens: number;
  compressed_tokens: number;
  tokens_saved: number;
  savings_percent: number;
  compression_ratio: number;
  latency_ms: number;
  compressed_messages: Array<{ role: string; content: string }>;
}

const SAMPLE_LONG_CHAT = JSON.stringify(
  [
    { role: "system", content: "You are LUMO AI, a self-hosted engineering assistant." },
    { role: "user", content: "We are deploying LUMO on Vercel (Next.js 15) and Render (FastAPI + Neon PostgreSQL pgvector)." },
    { role: "assistant", content: "Great stack. We decided to use SSE streaming on /api/v1/ai/stream and strict SSRF validation for web tools." },
    { role: "user", content: "Fix the 422 payload validation error where thinking_level sends balanced instead of standard." },
    { role: "assistant", content: "Fixed by adding mapThinkingLevelForBackend in route.ts:\n```ts\nfunction mapThinkingLevelForBackend(t: string) {\n  if (t === 'fast') return 'fast';\n  if (t === 'deep' || t === 'high') return 'high';\n  return 'standard';\n}\n```" },
    { role: "user", content: "Now add Deep Research Mode, Multi-Agent Council, Scheduled Agents, Browser Agent, and MCP Hub." },
    { role: "assistant", content: "All five autonomous agent modules are built and wired into backend/app/main.py and apps/web/src/app/page.tsx." },
    { role: "user", content: "What should we build next to handle very long conversations without hitting token limits?" },
  ],
  null,
  2
);

export interface ContextCompressionPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const ContextCompressionPanel: React.FC<ContextCompressionPanelProps> = ({
  modelSlug = "lumo-lite",
  onClose,
  onToast,
}) => {
  const [messagesJson, setMessagesJson] = useState(SAMPLE_LONG_CHAT);
  const [strategy, setStrategy] = useState<Strategy>("preserve_code");
  const [keepRecent, setKeepRecent] = useState(2);
  const [maxBudget, setMaxBudget] = useState(8192);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [result, setResult] = useState<CompressionOutput | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const parseMessages = () => {
    try {
      const parsed = JSON.parse(messagesJson);
      if (!Array.isArray(parsed) || parsed.length === 0) {
        setErrorMsg("Provide a non-empty JSON array of {role, content} messages.");
        return null;
      }
      return parsed;
    } catch {
      setErrorMsg("Invalid JSON format in messages input.");
      return null;
    }
  };

  const runAnalyze = async () => {
    const msgs = parseMessages();
    if (!msgs) return;
    setBusy("analyze");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/context", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "analyze",
          messages: msgs,
          max_context_tokens: maxBudget,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setAnalysis(data as AnalysisResult);
      } else {
        setErrorMsg(data?.detail || "Context analysis failed.");
      }
    } finally {
      setBusy(null);
    }
  };

  const runCompress = async () => {
    const msgs = parseMessages();
    if (!msgs) return;
    setBusy("compress");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/context", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "compress",
          messages: msgs,
          strategy,
          keep_recent_turns: keepRecent,
          model_slug: modelSlug,
          prefer_llm: true,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setResult(data as CompressionOutput);
        if (onToast) onToast("Context compressed! Saved " + String(data.savings_percent || 0) + "% tokens.");
      } else {
        setErrorMsg(data?.detail || "Context compression failed.");
      }
    } finally {
      setBusy(null);
    }
  };

  return (
    <div
      style={{
        background: "#0B1120",
        border: "1px solid rgba(249, 115, 22, 0.35)",
        borderRadius: 16,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <div>
          <div style={{ fontWeight: 700, fontSize: 16, color: "#F97316" }}>
            LUMO Smart Context Compression
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Infinite-length chat memory · Sliding window preservation · Code-safe token compression
          </div>
        </div>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            style={{
              background: "rgba(255,255,255,0.06)",
              border: "1px solid rgba(255,255,255,0.12)",
              color: "#E2E8F0",
              borderRadius: 8,
              padding: "6px 10px",
              cursor: "pointer",
              fontSize: 12,
            }}
          >
            Close
          </button>
        )}
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
        {(["balanced", "aggressive", "preserve_code"] as Strategy[]).map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => setStrategy(s)}
            style={{
              padding: "6px 12px",
              borderRadius: 999,
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
              background: strategy === s ? "#F97316" : "rgba(255,255,255,0.06)",
              color: strategy === s ? "#0B1120" : "#CBD5E1",
              border: "1px solid rgba(255,255,255,0.12)",
            }}
          >
            {s === "balanced" ? "Balanced" : s === "aggressive" ? "Aggressive" : "Preserve Code"}
          </button>
        ))}

        <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", alignItems: "center", gap: 5 }}>
          Keep Recent:
          <input
            type="number"
            min={1}
            max={12}
            value={keepRecent}
            onChange={(e) => setKeepRecent(Number(e.target.value || 2))}
            style={{
              width: 54,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 6,
              padding: "4px 6px",
              color: "#F8FAFC",
              fontSize: 12,
            }}
          />
        </label>

        <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", alignItems: "center", gap: 5 }}>
          Window:
          <select
            value={maxBudget}
            onChange={(e) => setMaxBudget(Number(e.target.value))}
            style={{
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 6,
              padding: "4px 8px",
              color: "#F8FAFC",
              fontSize: 12,
            }}
          >
            <option value={4096}>4K tokens</option>
            <option value={8192}>8K tokens</option>
            <option value={32768}>32K tokens</option>
            <option value={131072}>128K tokens</option>
          </select>
        </label>
      </div>

      <textarea
        rows={6}
        value={messagesJson}
        onChange={(e) => setMessagesJson(e.target.value)}
        style={{
          background: "#111827",
          border: "1px solid rgba(255,255,255,0.14)",
          borderRadius: 10,
          padding: 10,
          color: "#F8FAFC",
          fontFamily: "monospace",
          fontSize: 12,
        }}
      />

      <div style={{ display: "flex", gap: 8 }}>
        <button
          type="button"
          disabled={busy !== null}
          onClick={runAnalyze}
          style={{
            background: "rgba(255,255,255,0.08)",
            border: "1px solid rgba(255,255,255,0.14)",
            color: "#F8FAFC",
            borderRadius: 8,
            padding: "8px 14px",
            fontWeight: 600,
            cursor: "pointer",
            fontSize: 13,
          }}
        >
          {busy === "analyze" ? "Analyzing..." : "Analyze Budget"}
        </button>
        <button
          type="button"
          disabled={busy !== null}
          onClick={runCompress}
          style={{
            background: "#F97316",
            color: "#0B1120",
            border: "none",
            borderRadius: 8,
            padding: "8px 16px",
            fontWeight: 700,
            cursor: "pointer",
            fontSize: 13,
          }}
        >
          {busy === "compress" ? "Compressing..." : "Compress Context"}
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

      {analysis && (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 10,
            padding: 12,
            fontSize: 12.5,
          }}
        >
          <div>
            <strong>Token Utilization:</strong> {analysis.estimated_tokens} / {analysis.max_context_tokens} tokens (
            {analysis.utilization_percent}%) · Code blocks: {analysis.code_block_count} · Recommended:{" "}
            <strong style={{ color: "#F97316" }}>{analysis.recommended_strategy}</strong>
          </div>
          <div
            style={{
              marginTop: 6,
              height: 8,
              background: "#1E293B",
              borderRadius: 999,
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: Math.min(100, analysis.utilization_percent) + "%",
                height: "100%",
                background: analysis.needs_compression ? "#EF4444" : "#22C55E",
              }}
            />
          </div>
        </div>
      )}

      {result && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(249, 115, 22, 0.3)",
            borderRadius: 12,
            padding: 12,
            display: "flex",
            flexDirection: "column",
            gap: 8,
          }}
        >
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5 }}>
            <span>
              <strong>Engine:</strong> {result.engine_used}
            </span>
            <span>
              <strong>Tokens:</strong> {result.original_tokens} → {result.compressed_tokens}
            </span>
            <span style={{ color: "#22C55E", fontWeight: 700 }}>
              Saved {result.tokens_saved} tokens ({result.savings_percent}% · {result.compression_ratio}x)
            </span>
            <span>
              <strong>Messages:</strong> {result.original_message_count} → {result.compressed_message_count}
            </span>
          </div>

          {result.summary_text && (
            <pre
              style={{
                background: "#020617",
                border: "1px solid rgba(255,255,255,0.08)",
                borderRadius: 8,
                padding: 10,
                fontSize: 12,
                whiteSpace: "pre-wrap",
                color: "#FDBA74",
                maxHeight: 240,
                overflowY: "auto",
              }}
            >
              {result.summary_text}
            </pre>
          )}
        </div>
      )}
    </div>
  );
};
