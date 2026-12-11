"use client";

import React, { useRef, useState } from "react";
import { Markdown } from "./Markdown";

type ResearchDepth = "quick" | "deep" | "exhaustive";

interface CitationItem {
  id: number;
  title: string;
  url: string;
  domain: string;
  score: number;
  word_count: number;
  quote_span: string;
}

interface TimelineStep {
  id: string;
  label: string;
  detail?: string;
}

export interface DeepResearchPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const DeepResearchPanel: React.FC<DeepResearchPanelProps> = ({
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [query, setQuery] = useState("");
  const [depth, setDepth] = useState<ResearchDepth>("deep");
  const [isRunning, setIsRunning] = useState(false);
  const [subQueries, setSubQueries] = useState<string[]>([]);
  const [steps, setSteps] = useState<TimelineStep[]>([]);
  const [citations, setCitations] = useState<CitationItem[]>([]);
  const [report, setReport] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const pushStep = (label: string, detail?: string) => {
    setSteps((prev) => [
      ...prev,
      { id: String(Date.now()) + "-" + prev.length, label, detail },
    ]);
  };

  const stopResearch = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsRunning(false);
      if (typeof window !== "undefined") {
        setTimeout(() => {
          const el = document.querySelector("[data-lumo-research-report]");
          const txt = el?.textContent?.trim();
          if (txt && txt.length > 40) {
            window.dispatchEvent(new CustomEvent("lumo:chat-result", {
              detail: { userText: `Deep Research: ${query}`, assistantText: `### Deep Research Report\n\n${txt}`, toast: "Research posted to chat" }
            }));
          }
        }, 120);
      }
    pushStep("Research stopped by user");
  };

  const startResearch = async () => {
    const trimmed = query.trim();
    if (trimmed.length < 3 || isRunning) return;

    setIsRunning(true);
    setErrorMsg(null);
    setReport("");
    setSubQueries([]);
    setSteps([{ id: "init", label: "Initializing LUMO Deep Research (" + depth + " mode)..." }]);
    setCitations([]);
    setLatencyMs(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/research", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          query: trimmed,
          depth,
          model_slug: modelSlug,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errJson = await res.json().catch(() => ({}));
        setErrorMsg(
          errJson?.detail || errJson?.error || "Deep Research failed (HTTP " + res.status + ")."
        );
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

            if (currentEvent === "research_plan") {
              const qs = Array.isArray(payload.sub_queries) ? payload.sub_queries : [];
              setSubQueries(qs);
              pushStep("Research plan created", qs.length + " targeted sub-queries");
            } else if (currentEvent === "search_wave") {
              pushStep("Executing search wave " + payload.wave, "Querying self-hosted SearXNG");
            } else if (currentEvent === "source_reading") {
              pushStep(
                "Reading & scoring sources",
                String(payload.candidate_count || 0) + " unique pages found"
              );
            } else if (currentEvent === "gap_analysis") {
              pushStep("Gap analysis triggered (Wave 2)", payload.reason);
            } else if (currentEvent === "citation") {
              setCitations((prev) => [...prev, payload as CitationItem]);
            } else if (currentEvent === "synthesis_started") {
              pushStep(
                "Synthesizing cited report",
                "Cross-verifying " + String(payload.sources_used || 0) + " sources"
              );
            } else if (currentEvent === "token") {
              if (typeof payload.delta === "string") {
                setReport((prev) => prev + payload.delta);
              }
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Deep Research error.");
            } else if (currentEvent === "done") {
              setLatencyMs(typeof payload.total_latency_ms === "number" ? payload.total_latency_ms : null);
              pushStep(
                "Report complete",
                String(payload.sources_count || 0) + " verified sources"
              );
            }
          } catch {
            // Ignore malformed SSE chunk
          }
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsRunning(false);
      abortRef.current = null;
    }
  };

  const copyReport = async () => {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(report);
      if (onToast) onToast("Research report copied to clipboard!");
    } catch {
      if (onToast) onToast("Failed to copy report.");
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
            LUMO Deep Research Mode
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Multi-wave autonomous web search, SSRF-safe reading, and cited synthesis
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

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {(["quick", "deep", "exhaustive"] as ResearchDepth[]).map((mode) => {
          const active = depth === mode;
          const label =
            mode === "quick"
              ? "Quick (6 sources)"
              : mode === "deep"
              ? "Deep (12 sources)"
              : "Exhaustive (20 sources)";
          return (
            <button
              key={mode}
              type="button"
              disabled={isRunning}
              onClick={() => setDepth(mode)}
              style={{
                padding: "6px 12px",
                borderRadius: 999,
                fontSize: 12.5,
                fontWeight: 600,
                cursor: isRunning ? "not-allowed" : "pointer",
                background: active ? "#F97316" : "rgba(255,255,255,0.06)",
                color: active ? "#0B1120" : "#CBD5E1",
                border: active
                  ? "1px solid #F97316"
                  : "1px solid rgba(255,255,255,0.12)",
              }}
            >
              {label}
            </button>
          );
        })}
      </div>

      <div style={{ display: "flex", gap: 8 }}>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !isRunning) startResearch();
          }}
          placeholder="Enter a complex topic to research deeply..."
          style={{
            flex: 1,
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: "10px 12px",
            color: "#F8FAFC",
            fontSize: 14,
            outline: "none",
          }}
        />
        {isRunning ? (
          <button
            type="button"
            onClick={stopResearch}
            style={{
              background: "#EF4444",
              color: "#FFF",
              border: "none",
              borderRadius: 10,
              padding: "10px 16px",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            onClick={startResearch}
            style={{
              background: "#F97316",
              color: "#0B1120",
              border: "none",
              borderRadius: 10,
              padding: "10px 16px",
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            Research
          </button>
        )}
      </div>

      {errorMsg && (
        <div
          style={{
            background: "rgba(239, 68, 68, 0.12)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            borderRadius: 10,
            padding: "10px 12px",
            color: "#FCA5A5",
            fontSize: 13.5,
          }}
        >
          {errorMsg}
        </div>
      )}

      {steps.length > 0 && (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px solid rgba(255,255,255,0.08)",
            borderRadius: 10,
            padding: 12,
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          <div style={{ fontSize: 12, fontWeight: 700, color: "#94A3B8", textTransform: "uppercase" }}>
            Live Research Trace
          </div>
          {steps.map((s) => (
            <div key={s.id} style={{ fontSize: 13, color: "#E2E8F0" }}>
              <span style={{ color: "#F97316", marginRight: 6 }}>●</span>
              <strong>{s.label}</strong>
              {s.detail ? <span style={{ color: "#94A3B8" }}> — {s.detail}</span> : null}
            </div>
          ))}
          {subQueries.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 4 }}>
              {subQueries.map((sq, i) => (
                <span
                  key={i}
                  style={{
                    fontSize: 11.5,
                    background: "rgba(249, 115, 22, 0.12)",
                    border: "1px solid rgba(249, 115, 22, 0.25)",
                    color: "#FDBA74",
                    borderRadius: 6,
                    padding: "2px 8px",
                  }}
                >
                  {sq}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {citations.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: "#94A3B8", textTransform: "uppercase" }}>
            Verified Sources ({citations.length})
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(210px, 1fr))",
              gap: 8,
            }}
          >
            {citations.map((c) => (
              <a
                key={c.id}
                href={c.url}
                target="_blank"
                rel="noopener noreferrer"
                style={{
                  background: "rgba(255,255,255,0.04)",
                  border: "1px solid rgba(255,255,255,0.1)",
                  borderRadius: 10,
                  padding: "8px 10px",
                  textDecoration: "none",
                  color: "#E2E8F0",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                <div style={{ fontSize: 12.5, fontWeight: 600, color: "#F97316" }}>
                  [{c.id}] {c.domain}
                </div>
                <div style={{ fontSize: 12.5, color: "#F8FAFC" }}>{c.title}</div>
                <div style={{ fontSize: 11, color: "#94A3B8" }}>
                  Score: {Math.round(c.score * 100)}% · {c.word_count} words
                </div>
              </a>
            ))}
          </div>
        </div>
      )}

      {report && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 12,
            padding: 16,
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 10,
            }}
          >
            <span style={{ fontSize: 12, color: "#94A3B8" }}>
              {latencyMs ? "Completed in " + (latencyMs / 1000).toFixed(1) + "s" : "Streaming report..."}
            </span>
            <button
              type="button"
              onClick={copyReport}
              style={{
                background: "rgba(249, 115, 22, 0.15)",
                border: "1px solid rgba(249, 115, 22, 0.35)",
                color: "#FDBA74",
                borderRadius: 8,
                padding: "4px 10px",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              Copy Markdown
            </button>
          </div>
          {React.createElement(Markdown, {
            content: report,
            isStreaming: isRunning,
            onToast,
          })}
        </div>
      )}
    </div>
  );
};
