"use client";

import React, { useRef, useState } from "react";
import { Markdown } from "./Markdown";

type BrowserMode = "extract" | "audit" | "action_plan";

interface BrowserStep {
  id: string;
  label: string;
  detail?: string;
}

export interface BrowserAgentPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const BrowserAgentPanel: React.FC<BrowserAgentPanelProps> = ({
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [url, setUrl] = useState("https://");
  const [goal, setGoal] = useState("");
  const [mode, setMode] = useState<BrowserMode>("extract");
  const [allowActions, setAllowActions] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [steps, setSteps] = useState<BrowserStep[]>([]);
  const [screenshotUrl, setScreenshotUrl] = useState<string | null>(null);
  const [output, setOutput] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const pushStep = (label: string, detail?: string) => {
    setSteps((prev) => [
      ...prev,
      { id: String(Date.now()) + "-" + prev.length, label, detail },
    ]);
  };

  const stopAgent = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsRunning(false);
    pushStep("Browser Agent stopped by user");
  };

  const runAgent = async () => {
    const cleanUrl = url.trim();
    const cleanGoal = goal.trim();
    if (!cleanUrl.startsWith("http") || cleanGoal.length < 3 || isRunning) return;

    setIsRunning(true);
    setErrorMsg(null);
    setOutput("");
    setScreenshotUrl(null);
    setLatencyMs(null);
    setSteps([{ id: "init", label: "Validating URL against SSRF guard..." }]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/browser", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          url: cleanUrl,
          goal: cleanGoal,
          mode,
          model_slug: modelSlug,
          allow_actions: allowActions,
          capture_screenshot: true,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errJson = await res.json().catch(() => ({}));
        setErrorMsg(errJson?.detail || errJson?.error || "Browser Agent failed (HTTP " + res.status + ").");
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

            if (currentEvent === "browser_started") {
              pushStep("Browser session started", "Engine: " + String(payload.engine || "auto"));
            } else if (currentEvent === "navigating") {
              pushStep("Navigating to webpage", String(payload.url || cleanUrl));
            } else if (currentEvent === "dom_extracted") {
              pushStep(
                "DOM extracted: " + String(payload.title || "Page"),
                String(payload.chars_extracted || 0) + " chars · " + String(payload.interactive_count || 0) + " interactive elements"
              );
            } else if (currentEvent === "screenshot") {
              if (typeof payload.data_url === "string") {
                setScreenshotUrl(payload.data_url);
                pushStep("Viewport screenshot captured");
              }
            } else if (currentEvent === "analysis_started") {
              pushStep("Running AI analysis", "Prompt-injection isolated");
            } else if (currentEvent === "token") {
              if (typeof payload.delta === "string") {
                setOutput((prev) => prev + payload.delta);
              }
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Browser Agent error.");
            } else if (currentEvent === "done") {
              setLatencyMs(typeof payload.total_latency_ms === "number" ? payload.total_latency_ms : null);
              pushStep("Browser task complete");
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
            LUMO Browser Automation Agent
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            SSRF-hardened headless browsing, DOM extraction, live screenshots & action planning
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

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
        {(["extract", "audit", "action_plan"] as BrowserMode[]).map((m) => {
          const active = mode === m;
          const label =
            m === "extract"
              ? "Extract Data"
              : m === "audit"
              ? "Audit & Compare"
              : "Action Plan";
          return (
            <button
              key={m}
              type="button"
              disabled={isRunning}
              onClick={() => setMode(m)}
              style={{
                padding: "6px 12px",
                borderRadius: 999,
                fontSize: 12.5,
                fontWeight: 600,
                cursor: isRunning ? "not-allowed" : "pointer",
                background: active ? "#F97316" : "rgba(255,255,255,0.06)",
                color: active ? "#0B1120" : "#CBD5E1",
                border: active ? "1px solid #F97316" : "1px solid rgba(255,255,255,0.12)",
              }}
            >
              {label}
            </button>
          );
        })}

        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "#CBD5E1", marginLeft: "auto" }}>
          <input
            type="checkbox"
            checked={allowActions}
            onChange={(e) => setAllowActions(e.target.checked)}
            disabled={isRunning}
          />
          Approve Interactive Actions
        </label>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        <input
          type="url"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="https://example.com"
          style={{
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: "9px 12px",
            color: "#F8FAFC",
            fontSize: 13.5,
          }}
        />
        <div style={{ display: "flex", gap: 8 }}>
          <input
            type="text"
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !isRunning) runAgent();
            }}
            placeholder="What should LUMO extract, audit, or plan on this page?"
            style={{
              flex: 1,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 10,
              padding: "9px 12px",
              color: "#F8FAFC",
              fontSize: 13.5,
            }}
          />
          {isRunning ? (
            <button
              type="button"
              onClick={stopAgent}
              style={{
                background: "#EF4444",
                color: "#FFF",
                border: "none",
                borderRadius: 10,
                padding: "9px 16px",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={runAgent}
              style={{
                background: "#F97316",
                color: "#0B1120",
                border: "none",
                borderRadius: 10,
                padding: "9px 16px",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              Browse
            </button>
          )}
        </div>
      </div>

      {errorMsg && (
        <div
          style={{
            background: "rgba(239, 68, 68, 0.12)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            borderRadius: 10,
            padding: "10px 12px",
            color: "#FCA5A5",
            fontSize: 13,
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
            gap: 5,
          }}
        >
          {steps.map((s) => (
            <div key={s.id} style={{ fontSize: 12.5, color: "#E2E8F0" }}>
              <span style={{ color: "#F97316", marginRight: 6 }}>●</span>
              <strong>{s.label}</strong>
              {s.detail ? <span style={{ color: "#94A3B8" }}> — {s.detail}</span> : null}
            </div>
          ))}
        </div>
      )}

      {screenshotUrl && (
        <div style={{ borderRadius: 12, overflow: "hidden", border: "1px solid rgba(255,255,255,0.12)" }}>
          <img
            src={screenshotUrl}
            alt="Captured webpage viewport"
            style={{ width: "100%", maxHeight: 360, objectFit: "cover", display: "block" }}
          />
        </div>
      )}

      {output && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 12,
            padding: 16,
          }}
        >
          <div style={{ fontSize: 12, color: "#94A3B8", marginBottom: 8 }}>
            {latencyMs ? "Completed in " + (latencyMs / 1000).toFixed(1) + "s" : "Streaming analysis..."}
          </div>
          {React.createElement(Markdown, {
            content: output,
            isStreaming: isRunning,
            onToast,
          })}
        </div>
      )}
    
      {output && (<button type="button" onClick={() => window.dispatchEvent(new CustomEvent("lumo:chat-result", { detail: { userText: "Browser Agent Report", assistantText: `### Browser Agent Report\n\n${output}`, toast: "Browser Agent Report sent to chat" } }))} style={{ marginTop: 10, padding: "8px 14px", borderRadius: 10, border: "1px solid var(--lumo-primary)", background: "var(--lumo-primary)", color: "#fff", fontSize: 12.5, fontWeight: 600, cursor: "pointer" }}>Send to Main Chat →</button>)}
    </div>
  );
};
