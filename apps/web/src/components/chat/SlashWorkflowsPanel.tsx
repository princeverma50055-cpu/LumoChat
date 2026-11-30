"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Markdown } from "./Markdown";

interface WorkflowItem {
  command: string;
  slug: string;
  title: string;
  description: string;
  category: string;
  builtin: boolean;
  step_count: number;
  usage_count: number;
}

export interface SlashWorkflowsPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const SlashWorkflowsPanel: React.FC<SlashWorkflowsPanelProps> = ({
  modelSlug = "lumo-pro",
  onClose,
  onToast,
}) => {
  const [workflows, setWorkflows] = useState<WorkflowItem[]>([]);
  const [rawInput, setRawInput] = useState("/audit --lang=python def query(u): return f'SELECT * FROM users WHERE id={u}'");
  const [previewJson, setPreviewJson] = useState<string | null>(null);
  const [output, setOutput] = useState("");
  const [stepStatus, setStepStatus] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [showBuilder, setShowBuilder] = useState(false);

  // Builder fields
  const [cmdName, setCmdName] = useState("");
  const [cmdTitle, setCmdTitle] = useState("");
  const [cmdDesc, setCmdDesc] = useState("");
  const [cmdSystem, setCmdSystem] = useState("");
  const [cmdTemplate, setCmdTemplate] = useState("Task: {{input}}\nTone: {{tone|concise}}");
  const [cmdStep2, setCmdStep2] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const loadWorkflows = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/workflows");
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setWorkflows(Array.isArray(data.workflows) ? data.workflows : []);
      }
    } catch {}
  }, []);

  useEffect(() => {
    loadWorkflows();
  }, [loadWorkflows]);

  const previewCommand = async () => {
    setErrorMsg(null);
    setPreviewJson(null);
    const res = await fetch("/api/lumo/workflows", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "parse", raw_input: rawInput }),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      setPreviewJson(JSON.stringify(data, null, 2));
    } else {
      setErrorMsg(data?.detail || "Could not parse slash command.");
    }
  };

  const runCommand = async () => {
    if (!rawInput.trim().startsWith("/") || isRunning) return;
    setIsRunning(true);
    setErrorMsg(null);
    setOutput("");
    setStepStatus("Starting workflow...");

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/workflows", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          action: "run",
          raw_input: rawInput.trim(),
          model_slug: modelSlug,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(errData?.detail || "Workflow execution failed.");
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
            if (currentEvent === "step_started") {
              setStepStatus(
                "Step " + String(payload.step) + "/" + String(payload.total_steps) + ": " + String(payload.name)
              );
            } else if (currentEvent === "token" && typeof payload.delta === "string") {
              setOutput((prev) => prev + payload.delta);
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Workflow error.");
            } else if (currentEvent === "done") {
              setStepStatus("Completed (" + String(payload.total_latency_ms || 0) + "ms)");
            }
          } catch {}
        }
      }
      await loadWorkflows();
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsRunning(false);
      abortRef.current = null;
    }
  };

  const createCustomWorkflow = async () => {
    setErrorMsg(null);
    const res = await fetch("/api/lumo/workflows", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "create",
        command: cmdName.trim(),
        title: cmdTitle.trim() || cmdName.trim(),
        description: cmdDesc.trim(),
        system_prompt: cmdSystem.trim(),
        user_template: cmdTemplate.trim() || "{{input}}",
        second_step_prompt: cmdStep2.trim() || null,
        default_model: modelSlug,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorMsg(data?.detail || "Could not create workflow.");
    } else {
      setCmdName("");
      setCmdTitle("");
      setCmdDesc("");
      setCmdSystem("");
      setCmdStep2("");
      setShowBuilder(false);
      await loadWorkflows();
      if (onToast) onToast("Custom /slash workflow created!");
    }
  };

  const deleteCustom = async (slug: string) => {
    await fetch("/api/lumo/workflows?command=" + encodeURIComponent(slug), { method: "DELETE" });
    await loadWorkflows();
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
            LUMO Custom /Slash Workflows
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            1-click multi-step prompt pipelines · Typed variables (--flag=val) · Built-in & custom shortcuts
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            type="button"
            onClick={() => setShowBuilder((v) => !v)}
            style={{
              background: "rgba(249, 115, 22, 0.16)",
              border: "1px solid rgba(249, 115, 22, 0.35)",
              color: "#FDBA74",
              borderRadius: 8,
              padding: "6px 10px",
              cursor: "pointer",
              fontSize: 12,
              fontWeight: 600,
            }}
          >
            {showBuilder ? "Hide Builder" : "+ New /Command"}
          </button>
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
      </div>

      {/* Quick Command Palette */}
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
        {workflows.map((wf) => (
          <div
            key={wf.slug}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 5,
              background: "rgba(255,255,255,0.05)",
              border: "1px solid rgba(255,255,255,0.12)",
              borderRadius: 999,
              padding: "4px 10px",
              fontSize: 12,
            }}
          >
            <button
              type="button"
              onClick={() => setRawInput(wf.command + " ")}
              style={{ background: "none", border: "none", color: "#FDBA74", fontWeight: 700, cursor: "pointer" }}
              title={wf.description}
            >
              {wf.command}
            </button>
            <span style={{ color: "#94A3B8", fontSize: 11 }}>({wf.step_count}s)</span>
            {!wf.builtin && (
              <button
                type="button"
                onClick={() => deleteCustom(wf.slug)}
                style={{ background: "none", border: "none", color: "#FCA5A5", cursor: "pointer", fontSize: 11 }}
              >
                ✕
              </button>
            )}
          </div>
        ))}
      </div>

      {/* Custom Workflow Builder */}
      {showBuilder && (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px solid rgba(249, 115, 22, 0.3)",
            borderRadius: 12,
            padding: 12,
            display: "flex",
            flexDirection: "column",
            gap: 8,
          }}
        >
          <div style={{ fontSize: 12, fontWeight: 700, color: "#F97316" }}>CREATE CUSTOM /SLASH WORKFLOW</div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <input
              type="text"
              value={cmdName}
              onChange={(e) => setCmdName(e.target.value)}
              placeholder="/my-cmd"
              style={{ flex: 1, minWidth: 120, background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
            />
            <input
              type="text"
              value={cmdTitle}
              onChange={(e) => setCmdTitle(e.target.value)}
              placeholder="Workflow Title"
              style={{ flex: 2, minWidth: 160, background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
            />
          </div>
          <input
            type="text"
            value={cmdDesc}
            onChange={(e) => setCmdDesc(e.target.value)}
            placeholder="Short description..."
            style={{ background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
          />
          <textarea
            rows={2}
            value={cmdSystem}
            onChange={(e) => setCmdSystem(e.target.value)}
            placeholder="Step 1 System Prompt (e.g. You are a senior code reviewer...)"
            style={{ background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: 8, color: "#F8FAFC", fontSize: 12.5 }}
          />
          <textarea
            rows={2}
            value={cmdTemplate}
            onChange={(e) => setCmdTemplate(e.target.value)}
            placeholder="User Template with {{input}} and optional {{flag|default}}"
            style={{ background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: 8, color: "#F8FAFC", fontSize: 12.5, fontFamily: "monospace" }}
          />
          <input
            type="text"
            value={cmdStep2}
            onChange={(e) => setCmdStep2(e.target.value)}
            placeholder="Optional Step 2 Refinement System Prompt (chains via {{prev_output}})"
            style={{ background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
          />
          <button
            type="button"
            onClick={createCustomWorkflow}
            style={{ alignSelf: "flex-start", background: "#F97316", color: "#0B1120", border: "none", borderRadius: 8, padding: "7px 14px", fontWeight: 700, cursor: "pointer", fontSize: 12.5 }}
          >
            Save Workflow
          </button>
        </div>
      )}

      {/* Command Runner */}
      <textarea
        rows={3}
        value={rawInput}
        onChange={(e) => setRawInput(e.target.value)}
        placeholder="Type /audit, /fix-ts, /hinglish-post --platform=LinkedIn ..."
        style={{
          background: "#111827",
          border: "1px solid rgba(255,255,255,0.14)",
          borderRadius: 10,
          padding: 10,
          color: "#F8FAFC",
          fontFamily: "monospace",
          fontSize: 13,
        }}
      />

      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
        <button
          type="button"
          onClick={previewCommand}
          style={{
            background: "rgba(255,255,255,0.08)",
            border: "1px solid rgba(255,255,255,0.14)",
            color: "#F8FAFC",
            borderRadius: 8,
            padding: "8px 14px",
            fontWeight: 600,
            cursor: "pointer",
            fontSize: 12.5,
          }}
        >
          Dry-Run Preview
        </button>
        <button
          type="button"
          onClick={
            isRunning
              ? () => {
                  abortRef.current?.abort();
                  setIsRunning(false);
                }
              : runCommand
          }
          style={{
            background: isRunning ? "#EF4444" : "#F97316",
            color: isRunning ? "#FFF" : "#0B1120",
            border: "none",
            borderRadius: 8,
            padding: "8px 16px",
            fontWeight: 700,
            cursor: "pointer",
            fontSize: 13,
          }}
        >
          {isRunning ? "Stop" : "Run /Workflow"}
        </button>
        {stepStatus && <span style={{ fontSize: 12, color: "#94A3B8" }}>{stepStatus}</span>}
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

      {previewJson && (
        <pre
          style={{
            background: "#020617",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 10,
            padding: 10,
            fontSize: 11.5,
            color: "#A7F3D0",
            overflowX: "auto",
            maxHeight: 220,
          }}
        >
          {previewJson}
        </pre>
      )}

      {output && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 12,
            padding: 14,
          }}
        >
          {React.createElement(Markdown, { content: output, isStreaming: isRunning, onToast })}
        </div>
      )}
    </div>
  );
};
