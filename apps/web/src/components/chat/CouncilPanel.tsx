"use client";

import React, { useRef, useState } from "react";
import { Markdown } from "./Markdown";

type CouncilPreset = "code" | "architecture" | "strategy";

interface AgentCardState {
  id: string;
  name: string;
  badge: string;
  status: "waiting" | "thinking" | "done";
  content: string;
  latencyMs?: number;
}

export interface CouncilPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const CouncilPanel: React.FC<CouncilPanelProps> = ({
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [prompt, setPrompt] = useState("");
  const [preset, setPreset] = useState<CouncilPreset>("code");
  const [isRunning, setIsRunning] = useState(false);
  const [agents, setAgents] = useState<AgentCardState[]>([]);
  const [expandedAgentId, setExpandedAgentId] = useState<string | null>(null);
  const [verdict, setVerdict] = useState("");
  const [isSynthesizing, setIsSynthesizing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [totalLatencyMs, setTotalLatencyMs] = useState<number | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const stopCouncil = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsRunning(false);
    setIsSynthesizing(false);
  };

  const runCouncil = async () => {
    const trimmed = prompt.trim();
    if (trimmed.length < 3 || isRunning) return;

    setIsRunning(true);
    setIsSynthesizing(false);
    setErrorMsg(null);
    setAgents([]);
    setExpandedAgentId(null);
    setVerdict("");
    setTotalLatencyMs(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/council", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({ prompt: trimmed, preset, model_slug: modelSlug }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errJson = await res.json().catch(() => ({}));
        setErrorMsg(
          errJson?.detail || errJson?.error || "Council failed (HTTP " + res.status + ")."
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

            if (currentEvent === "council_started") {
              const list = Array.isArray(payload.agents) ? payload.agents : [];
              setAgents(
                list.map((a: { id: string; name: string; badge: string }) => ({
                  id: a.id,
                  name: a.name,
                  badge: a.badge,
                  status: "waiting",
                  content: "",
                }))
              );
            } else if (currentEvent === "agent_start") {
              setAgents((prev) =>
                prev.map((a) =>
                  a.id === payload.agent_id ? { ...a, status: "thinking" } : a
                )
              );
            } else if (currentEvent === "agent_output") {
              setAgents((prev) =>
                prev.map((a) =>
                  a.id === payload.agent_id
                    ? {
                        ...a,
                        status: "done",
                        content: String(payload.content || ""),
                        latencyMs: payload.latency_ms,
                      }
                    : a
                )
              );
            } else if (currentEvent === "synthesis_started") {
              setIsSynthesizing(true);
            } else if (currentEvent === "token") {
              if (typeof payload.delta === "string") {
                setVerdict((prev) => prev + payload.delta);
              }
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Council error.");
            } else if (currentEvent === "done") {
              setIsSynthesizing(false);
              setTotalLatencyMs(
                typeof payload.total_latency_ms === "number" ? payload.total_latency_ms : null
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
      setIsSynthesizing(false);
      abortRef.current = null;
    }
  };

  const copyVerdict = async () => {
    if (!verdict) return;
    try {
      await navigator.clipboard.writeText(verdict);
      if (onToast) onToast("Council verdict copied!");
    } catch {
      if (onToast) onToast("Failed to copy verdict.");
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
            LUMO Multi-Agent Council (Debate Mode)
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            3 specialized AI agents draft, critique, and audit before delivering the final verdict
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
        {(["code", "architecture", "strategy"] as CouncilPreset[]).map((p) => {
          const active = preset === p;
          const label =
            p === "code"
              ? "Code & Security"
              : p === "architecture"
              ? "Architecture & SRE"
              : "Strategic Debate";
          return (
            <button
              key={p}
              type="button"
              disabled={isRunning}
              onClick={() => setPreset(p)}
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
        <textarea
          rows={2}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Paste code, architecture problem, or complex question for the Council..."
          style={{
            flex: 1,
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: "10px 12px",
            color: "#F8FAFC",
            fontSize: 14,
            outline: "none",
            resize: "vertical",
          }}
        />
        {isRunning ? (
          <button
            type="button"
            onClick={stopCouncil}
            style={{
              background: "#EF4444",
              color: "#FFF",
              border: "none",
              borderRadius: 10,
              padding: "10px 16px",
              fontWeight: 600,
              cursor: "pointer",
              alignSelf: "flex-start",
            }}
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            onClick={runCouncil}
            style={{
              background: "#F97316",
              color: "#0B1120",
              border: "none",
              borderRadius: 10,
              padding: "10px 16px",
              fontWeight: 700,
              cursor: "pointer",
              alignSelf: "flex-start",
            }}
          >
            Convene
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

      {agents.length > 0 && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
            gap: 10,
          }}
        >
          {agents.map((a) => {
            const isExpanded = expandedAgentId === a.id;
            const statusColor =
              a.status === "done"
                ? "#22C55E"
                : a.status === "thinking"
                ? "#F97316"
                : "#64748B";
            return (
              <div
                key={a.id}
                style={{
                  background: "rgba(255,255,255,0.03)",
                  border: "1px solid rgba(255,255,255,0.1)",
                  borderRadius: 12,
                  padding: 12,
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: 11, fontWeight: 700, color: "#F97316" }}>{a.badge}</span>
                  <span style={{ fontSize: 11, color: statusColor, fontWeight: 600 }}>
                    {a.status === "thinking"
                      ? "Analyzing..."
                      : a.status === "done"
                      ? "Done" + (a.latencyMs ? " (" + (a.latencyMs / 1000).toFixed(1) + "s)" : "")
                      : "Queued"}
                  </span>
                </div>
                <div style={{ fontSize: 13.5, fontWeight: 600 }}>{a.name}</div>
                {a.content && (
                  <button
                    type="button"
                    onClick={() => setExpandedAgentId(isExpanded ? null : a.id)}
                    style={{
                      background: "rgba(255,255,255,0.06)",
                      border: "1px solid rgba(255,255,255,0.12)",
                      color: "#CBD5E1",
                      borderRadius: 6,
                      padding: "4px 8px",
                      fontSize: 11.5,
                      cursor: "pointer",
                      alignSelf: "flex-start",
                    }}
                  >
                    {isExpanded ? "Hide Notes" : "Inspect Notes"}
                  </button>
                )}
                {isExpanded && a.content && (
                  <div
                    style={{
                      marginTop: 6,
                      paddingTop: 6,
                      borderTop: "1px solid rgba(255,255,255,0.08)",
                      maxHeight: 260,
                      overflowY: "auto",
                      fontSize: 12.5,
                    }}
                  >
                    {React.createElement(Markdown, { content: a.content, onToast })}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {(isSynthesizing || verdict) && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(249, 115, 22, 0.3)",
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
            <span style={{ fontSize: 12.5, fontWeight: 700, color: "#F97316" }}>
              Council Chair Final Verdict
              {totalLatencyMs ? " (" + (totalLatencyMs / 1000).toFixed(1) + "s)" : ""}
            </span>
            {verdict && (
              <button
                type="button"
                onClick={copyVerdict}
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
                Copy Verdict
              </button>
            )}
          </div>
          {React.createElement(Markdown, {
            content: verdict || "_Synthesizing final hardened response..._",
            isStreaming: isSynthesizing,
            onToast,
          })}
        </div>
      )}
    
      {verdict && (<button type="button" onClick={() => window.dispatchEvent(new CustomEvent("lumo:chat-result", { detail: { userText: "AI Council Verdict", assistantText: `### AI Council Verdict\n\n${verdict}`, toast: "AI Council Verdict sent to chat" } }))} style={{ marginTop: 10, padding: "8px 14px", borderRadius: 10, border: "1px solid var(--lumo-primary)", background: "var(--lumo-primary)", color: "#fff", fontSize: 12.5, fontWeight: 600, cursor: "pointer" }}>Send to Main Chat →</button>)}
    </div>
  );
};
