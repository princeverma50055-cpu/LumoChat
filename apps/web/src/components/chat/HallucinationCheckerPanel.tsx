"use client";

import React, { useRef, useState } from "react";
import { Markdown } from "./Markdown";

type ClaimVerdict = "SUPPORTED" | "PARTIALLY_SUPPORTED" | "CONTRADICTED" | "UNVERIFIED";

interface ClaimResultItem {
  claim_id: string;
  index: number;
  text: string;
  category: string;
  verdict: ClaimVerdict;
  confidence: number;
  similarity_score: number;
  evidence_snippet: string | null;
  source_index: number | null;
  explanation: string;
  suggested_fix: string | null;
}

interface CitationAuditInfo {
  cited_indices: number[];
  source_count: number;
  orphan_citations: number[];
  urls_found: string[];
  suspicious_urls: string[];
  citation_integrity_pct: number;
}

interface AuditSummary {
  total_claims: number;
  counts: Record<ClaimVerdict, number>;
  trust_score: number;
  hallucination_risk_pct: number;
  grade: string;
  citation_audit: CitationAuditInfo;
  internal_conflicts: Array<{ claim_a_id: string; claim_b_id: string; reason: string }>;
}

export interface HallucinationCheckerPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

const VERIFY_PRESETS = [
  {
    label: "⚠️ Numeric & Citation Hallucination",
    draft:
      "LUMO AI runs its FastAPI backend on Render with Neon PostgreSQL pgvector [1]. " +
      "The system currently initializes 64 database tables on startup and launched in 2022 [1]. " +
      "LUMO does not support Server-Sent Events streaming for chat responses [4]. " +
      "The Next.js 15 frontend is deployed on Vercel for global edge access [2].",
    sources:
      "LUMO Unified Backend runs on FastAPI deployed on Render with Neon PostgreSQL pgvector extension. Startup automatically initializes 32 LUMO tables in 2026 and supports Server-Sent Events (SSE) streaming for real-time AI responses.\n---\nThe LUMO web frontend uses Next.js 15 and TypeScript deployed on Vercel.",
  },
  {
    label: "✅ Clean Grounded Answer",
    draft:
      "LUMO uses FastAPI on the backend and Next.js 15 on the frontend [1]. " +
      "PostgreSQL with pgvector stores vector embeddings on Neon DB [1]. " +
      "Razorpay handles UPI and subscription billing workflows [2].",
    sources:
      "LUMO combines a FastAPI Python backend, a Next.js 15 TypeScript frontend, and Neon PostgreSQL with pgvector for vector embeddings.\n---\nBilling and UPI checkout workflows are integrated with Razorpay.",
  },
];

const VERDICT_STYLES: Record<ClaimVerdict, { bg: string; border: string; badge: string; icon: string }> = {
  SUPPORTED: {
    bg: "rgba(34, 197, 94, 0.08)",
    border: "rgba(34, 197, 94, 0.35)",
    badge: "#4ADE80",
    icon: "✅",
  },
  PARTIALLY_SUPPORTED: {
    bg: "rgba(234, 179, 8, 0.08)",
    border: "rgba(234, 179, 8, 0.35)",
    badge: "#FACC15",
    icon: "🟡",
  },
  CONTRADICTED: {
    bg: "rgba(239, 68, 68, 0.11)",
    border: "rgba(239, 68, 68, 0.45)",
    badge: "#FCA5A5",
    icon: "❌",
  },
  UNVERIFIED: {
    bg: "rgba(148, 163, 184, 0.08)",
    border: "rgba(148, 163, 184, 0.3)",
    badge: "#CBD5E1",
    icon: "⚠️",
  },
};

export const HallucinationCheckerPanel: React.FC<HallucinationCheckerPanelProps> = ({
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [draftText, setDraftText] = useState(VERIFY_PRESETS[0].draft);
  const [sourcesText, setSourcesText] = useState(VERIFY_PRESETS[0].sources);
  const [autoRewrite, setAutoRewrite] = useState(false);

  const [isChecking, setIsChecking] = useState(false);
  const [claims, setClaims] = useState<ClaimResultItem[]>([]);
  const [summary, setSummary] = useState<AuditSummary | null>(null);
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [rewrittenText, setRewrittenText] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const parseSources = (): string[] =>
    sourcesText
      .split(/\n---\n/)
      .map((s) => s.trim())
      .filter(Boolean);

  const stopCheck = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsChecking(false);
  };

  const runVerification = async (withRewrite: boolean) => {
    if (draftText.trim().length < 10 || isChecking) return;

    setIsChecking(true);
    setErrorMsg(null);
    setClaims([]);
    setSummary(null);
    setSelectedClaimId(null);
    setRewrittenText("");

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/hallucination", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          action: "stream",
          response_text: draftText.trim(),
          sources: parseSources(),
          auto_rewrite: withRewrite,
          model_slug: modelSlug,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(
          errData?.detail || errData?.error || "Verification failed (HTTP " + res.status + ")."
        );
        setIsChecking(false);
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
            if (currentEvent === "claim_verified") {
              setClaims((prev) => [...prev, payload as ClaimResultItem]);
            } else if (currentEvent === "audit_summary") {
              setSummary(payload as AuditSummary);
            } else if (currentEvent === "token" && typeof payload.delta === "string") {
              setRewrittenText((prev) => prev + payload.delta);
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Verification error.");
            }
          } catch {}
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsChecking(false);
      abortRef.current = null;
    }
  };

  const copyRewritten = async () => {
    if (!rewrittenText) return;
    try {
      await navigator.clipboard.writeText(rewrittenText);
      if (onToast) onToast("Grounded rewritten answer copied!");
    } catch {}
  };

  const score = summary?.trust_score ?? 0;
  const gaugeColor =
    score >= 85 ? "#22C55E" : score >= 65 ? "#38BDF8" : score >= 45 ? "#EAB308" : "#EF4444";
  const radius = 38;
  const circ = 2 * Math.PI * radius;
  const dashOffset = circ - (score / 100) * circ;

  return (
    <div
      style={{
        background: "linear-gradient(155deg, #060b16 0%, #0f172a 100%)",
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
      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div>
          <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316" }}>
            🛡️ LUMO Inline Hallucination Checker & Claim Verifier
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Atomic claim decomposition · Numeric & polarity contradiction guard · Citation integrity · Grounded rewrite
          </div>
        </div>
        {onClose && (
          <button
            type="button"
            onClick={() => {
              stopCheck();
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

      {/* Presets */}
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
        <span style={{ fontSize: 11.5, color: "#94A3B8", fontWeight: 700 }}>SAMPLES:</span>
        {VERIFY_PRESETS.map((p) => (
          <button
            key={p.label}
            type="button"
            onClick={() => {
              setDraftText(p.draft);
              setSourcesText(p.sources);
              setClaims([]);
              setSummary(null);
              setRewrittenText("");
            }}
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
            {p.label}
          </button>
        ))}
      </div>

      {/* Dual Inputs: Draft AI Output + Ground-Truth Sources */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 10 }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
          <label style={{ fontSize: 11.5, fontWeight: 700, color: "#CBD5E1" }}>
            AI RESPONSE TO VERIFY
          </label>
          <textarea
            rows={5}
            value={draftText}
            onChange={(e) => setDraftText(e.target.value)}
            placeholder="Paste any AI answer here to check every factual claim..."
            style={{
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 10,
              padding: 10,
              color: "#F8FAFC",
              fontSize: 12.5,
            }}
          />
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
          <label style={{ fontSize: 11.5, fontWeight: 700, color: "#CBD5E1" }}>
            GROUND-TRUTH SOURCES (Separate multiple sources with --- on a new line)
          </label>
          <textarea
            rows={5}
            value={sourcesText}
            onChange={(e) => setSourcesText(e.target.value)}
            placeholder="Paste RAG chunks, docs, or factual notes..."
            style={{
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 10,
              padding: 10,
              color: "#F8FAFC",
              fontSize: 12.5,
            }}
          />
        </div>
      </div>

      {/* Action Bar */}
      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
        {isChecking ? (
          <button
            type="button"
            onClick={stopCheck}
            style={{
              background: "#EF4444",
              color: "#FFF",
              border: "none",
              borderRadius: 10,
              padding: "8px 16px",
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            Stop
          </button>
        ) : (
          <>
            <button
              type="button"
              onClick={() => runVerification(autoRewrite)}
              style={{
                background: "linear-gradient(135deg, #F97316, #EA580C)",
                color: "#0B1120",
                border: "none",
                borderRadius: 10,
                padding: "8px 18px",
                fontWeight: 800,
                cursor: "pointer",
                fontSize: 13,
              }}
            >
              🛡️ Verify Claims
            </button>
            <button
              type="button"
              onClick={() => runVerification(true)}
              style={{
                background: "rgba(34, 197, 94, 0.16)",
                border: "1px solid rgba(34, 197, 94, 0.4)",
                color: "#86EFAC",
                borderRadius: 10,
                padding: "8px 14px",
                fontWeight: 700,
                cursor: "pointer",
                fontSize: 12.5,
              }}
            >
              ✨ Verify & Auto-Fix Rewrite
            </button>
          </>
        )}
        <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", alignItems: "center", gap: 5, marginLeft: "auto" }}>
          <input
            type="checkbox"
            checked={autoRewrite}
            onChange={(e) => setAutoRewrite(e.target.checked)}
          />
          Always generate grounded rewrite
        </label>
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

      {/* Animated Trust Score Gauge & Summary */}
      {summary && (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 14,
            padding: 14,
            display: "flex",
            alignItems: "center",
            gap: 18,
            flexWrap: "wrap",
          }}
        >
          <svg width="96" height="96" viewBox="0 0 96 96">
            <circle cx="48" cy="48" r={radius} fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth="8" />
            <circle
              cx="48"
              cy="48"
              r={radius}
              fill="none"
              stroke={gaugeColor}
              strokeWidth="8"
              strokeLinecap="round"
              strokeDasharray={circ}
              strokeDashoffset={dashOffset}
              transform="rotate(-90 48 48)"
              style={{ transition: "stroke-dashoffset 0.7s ease" }}
            />
            <text x="48" y="46" textAnchor="middle" fill="#F8FAFC" fontSize="16" fontWeight="800">
              {Math.round(summary.trust_score)}%
            </text>
            <text x="48" y="61" textAnchor="middle" fill="#94A3B8" fontSize="8.5">
              TRUST
            </text>
          </svg>

          <div style={{ flex: 1, minWidth: 220, display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ fontSize: 15, fontWeight: 800, color: gaugeColor }}>
              {summary.grade} · Hallucination Risk {summary.hallucination_risk_pct}%
            </div>
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap", fontSize: 12 }}>
              <span style={{ color: "#4ADE80" }}>✅ Supported: {summary.counts.SUPPORTED}</span>
              <span style={{ color: "#FACC15" }}>🟡 Partial: {summary.counts.PARTIALLY_SUPPORTED}</span>
              <span style={{ color: "#FCA5A5" }}>❌ Contradicted: {summary.counts.CONTRADICTED}</span>
              <span style={{ color: "#CBD5E1" }}>⚠️ Unverified: {summary.counts.UNVERIFIED}</span>
            </div>
            <div style={{ fontSize: 11.5, color: "#94A3B8" }}>
              Citation Integrity: <strong>{summary.citation_audit.citation_integrity_pct}%</strong>
              {summary.citation_audit.orphan_citations.length > 0 && (
                <span style={{ color: "#FCA5A5", marginLeft: 8 }}>
                  Orphan citations: [{summary.citation_audit.orphan_citations.join(", ")}]
                </span>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Claim-by-Claim Inline Cards */}
      {claims.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: "#94A3B8" }}>
            CLAIM-BY-CLAIM VERIFICATION ({claims.length})
          </div>
          {claims.map((c) => {
            const st = VERDICT_STYLES[c.verdict];
            const isOpen = selectedClaimId === c.claim_id;
            return (
              <div
                key={c.claim_id}
                onClick={() => setSelectedClaimId(isOpen ? null : c.claim_id)}
                style={{
                  background: st.bg,
                  border: "1px solid " + st.border,
                  borderRadius: 10,
                  padding: 10,
                  cursor: "pointer",
                  transition: "transform 0.15s ease",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span style={{ fontSize: 11, fontWeight: 800, color: st.badge }}>
                    {st.icon} #{c.index} {c.verdict.replace("_", " ")} · {c.category.toUpperCase()} ·{" "}
                    {Math.round(c.confidence * 100)}% conf
                  </span>
                  <span style={{ fontSize: 11, color: "#94A3B8" }}>
                    {isOpen ? "Hide Evidence ▲" : "Inspect Evidence ▼"}
                  </span>
                </div>
                <div style={{ fontSize: 13, color: "#F8FAFC", marginTop: 4 }}>{c.text}</div>
                <div style={{ fontSize: 12, color: "#CBD5E1", marginTop: 4 }}>{c.explanation}</div>

                {isOpen && (
                  <div
                    style={{
                      marginTop: 8,
                      paddingTop: 8,
                      borderTop: "1px solid rgba(255,255,255,0.1)",
                      fontSize: 12,
                      display: "flex",
                      flexDirection: "column",
                      gap: 4,
                    }}
                  >
                    {c.evidence_snippet && (
                      <div style={{ color: "#7DD3FC" }}>
                        <strong>Matched Source #{c.source_index}:</strong> “{c.evidence_snippet}”
                      </div>
                    )}
                    {c.suggested_fix && (
                      <div style={{ color: "#86EFAC" }}>
                        <strong>Recommended Fix:</strong> {c.suggested_fix}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Grounded Auto-Rewritten Answer */}
      {rewrittenText && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(34, 197, 94, 0.35)",
            borderRadius: 12,
            padding: 14,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <span style={{ fontSize: 12.5, fontWeight: 700, color: "#4ADE80" }}>
              ✨ Grounded Hallucination-Free Rewrite
            </span>
            <button
              type="button"
              onClick={copyRewritten}
              style={{
                background: "rgba(34, 197, 94, 0.16)",
                border: "1px solid rgba(34, 197, 94, 0.35)",
                color: "#86EFAC",
                borderRadius: 8,
                padding: "4px 10px",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              Copy Grounded Text
            </button>
          </div>
          {React.createElement(Markdown, {
            content: rewrittenText,
            isStreaming: isChecking,
            onToast,
          })}
        </div>
      )}
    </div>
  );
};
