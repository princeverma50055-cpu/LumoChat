"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Markdown } from "./Markdown";

type AgentMode = "chat" | "deep_research" | "council";

interface ScheduledTaskItem {
  id: string;
  name: string;
  prompt: string;
  mode: AgentMode;
  interval_minutes: number;
  model_slug: string;
  enabled: boolean;
  last_run_at: string | null;
  next_run_at: string | null;
  run_count: number;
  is_running: boolean;
  last_status: string;
  last_output: string;
  last_error: string | null;
}

export interface SchedulerPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const SchedulerPanel: React.FC<SchedulerPanelProps> = ({
  modelSlug = "lumo-pro",
  onClose,
  onToast,
}) => {
  const [tasks, setTasks] = useState<ScheduledTaskItem[]>([]);
  const [workerRunning, setWorkerRunning] = useState(false);
  const [name, setName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [mode, setMode] = useState<AgentMode>("chat");
  const [intervalMinutes, setIntervalMinutes] = useState(60);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadTasks = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/scheduler", { method: "GET" });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setWorkerRunning(Boolean(data.worker_running));
        setTasks(Array.isArray(data.tasks) ? data.tasks : []);
        setErrorMsg(null);
      } else {
        setErrorMsg(data?.detail || "Failed to load scheduled agents.");
      }
    } catch (err) {
      setErrorMsg((err as Error)?.message || "Scheduler unreachable.");
    }
  }, []);

  useEffect(() => {
    loadTasks();
  }, [loadTasks]);

  const createTask = async () => {
    if (name.trim().length < 2 || prompt.trim().length < 3) return;
    setBusyId("create");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/scheduler", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "create",
          name: name.trim(),
          prompt: prompt.trim(),
          mode,
          interval_minutes: intervalMinutes,
          model_slug: modelSlug,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setErrorMsg(data?.detail || "Could not create scheduled agent.");
      } else {
        setName("");
        setPrompt("");
        await loadTasks();
        if (onToast) onToast("Scheduled background agent created!");
      }
    } finally {
      setBusyId(null);
    }
  };

  const runNow = async (taskId: string) => {
    setBusyId(taskId);
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/scheduler", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "run", task_id: taskId }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setErrorMsg(data?.detail || "Failed to execute agent.");
      } else {
        setExpandedId(taskId);
        await loadTasks();
      }
    } finally {
      setBusyId(null);
    }
  };

  const toggleTask = async (taskId: string) => {
    setBusyId(taskId);
    try {
      await fetch("/api/lumo/scheduler", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task_id: taskId }),
      });
      await loadTasks();
    } finally {
      setBusyId(null);
    }
  };

  const deleteTask = async (taskId: string) => {
    setBusyId(taskId);
    try {
      await fetch("/api/lumo/scheduler?task_id=" + encodeURIComponent(taskId), {
        method: "DELETE",
      });
      await loadTasks();
    } finally {
      setBusyId(null);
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
            LUMO Scheduled Background Agents
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Worker Status: {workerRunning ? "ACTIVE" : "STANDBY"} · Autonomous recurring AI workflows
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            type="button"
            onClick={loadTasks}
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
            Refresh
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

      <div
        style={{
          background: "rgba(255,255,255,0.03)",
          border: "1px solid rgba(255,255,255,0.08)",
          borderRadius: 12,
          padding: 12,
          display: "flex",
          flexDirection: "column",
          gap: 10,
        }}
      >
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Agent Name (e.g. Daily Tech Briefing)"
            style={{
              flex: 1,
              minWidth: 200,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 13.5,
            }}
          />
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as AgentMode)}
            style={{
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 13,
            }}
          >
            <option value="chat">Direct Chat Agent</option>
            <option value="deep_research">Deep Research Agent</option>
            <option value="council">AI Council Agent</option>
          </select>
          <select
            value={intervalMinutes}
            onChange={(e) => setIntervalMinutes(Number(e.target.value))}
            style={{
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 13,
            }}
          >
            <option value={15}>Every 15 mins</option>
            <option value={60}>Every 1 hour</option>
            <option value={360}>Every 6 hours</option>
            <option value={1440}>Every 24 hours</option>
          </select>
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Recurring instructions (e.g. Summarize top AI open-source releases today)..."
            style={{
              flex: 1,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 13.5,
            }}
          />
          <button
            type="button"
            disabled={busyId === "create"}
            onClick={createTask}
            style={{
              background: "#F97316",
              color: "#0B1120",
              border: "none",
              borderRadius: 8,
              padding: "8px 14px",
              fontWeight: 700,
              cursor: "pointer",
              fontSize: 13,
            }}
          >
            {busyId === "create" ? "Saving..." : "+ Schedule"}
          </button>
        </div>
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

      {tasks.length === 0 ? (
        <div style={{ fontSize: 13, color: "#94A3B8", textAlign: "center", padding: 16 }}>
          No scheduled background agents yet. Create your first autonomous task above.
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {tasks.map((t) => {
            const isExpanded = expandedId === t.id;
            return (
              <div
                key={t.id}
                style={{
                  background: "rgba(255,255,255,0.03)",
                  border: "1px solid rgba(255,255,255,0.1)",
                  borderRadius: 12,
                  padding: 12,
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 14 }}>
                      {t.name}{" "}
                      <span style={{ fontSize: 11, color: "#F97316", marginLeft: 6 }}>
                        [{t.mode.toUpperCase()} · {t.interval_minutes}m]
                      </span>
                    </div>
                    <div style={{ fontSize: 12, color: "#94A3B8" }}>
                      Status: <strong>{t.last_status}</strong> · Runs: {t.run_count} ·{" "}
                      {t.enabled ? "Active" : "Paused"}
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      disabled={busyId === t.id || t.is_running}
                      onClick={() => runNow(t.id)}
                      style={{
                        background: "#F97316",
                        color: "#0B1120",
                        border: "none",
                        borderRadius: 6,
                        padding: "5px 10px",
                        fontWeight: 700,
                        fontSize: 12,
                        cursor: "pointer",
                      }}
                    >
                      {busyId === t.id ? "Running..." : "Run Now"}
                    </button>
                    <button
                      type="button"
                      onClick={() => toggleTask(t.id)}
                      style={{
                        background: "rgba(255,255,255,0.07)",
                        color: "#E2E8F0",
                        border: "1px solid rgba(255,255,255,0.12)",
                        borderRadius: 6,
                        padding: "5px 10px",
                        fontSize: 12,
                        cursor: "pointer",
                      }}
                    >
                      {t.enabled ? "Pause" : "Resume"}
                    </button>
                    <button
                      type="button"
                      onClick={() => setExpandedId(isExpanded ? null : t.id)}
                      style={{
                        background: "rgba(255,255,255,0.07)",
                        color: "#E2E8F0",
                        border: "1px solid rgba(255,255,255,0.12)",
                        borderRadius: 6,
                        padding: "5px 10px",
                        fontSize: 12,
                        cursor: "pointer",
                      }}
                    >
                      {isExpanded ? "Hide Output" : "View Output"}
                    </button>
                    <button
                      type="button"
                      onClick={() => deleteTask(t.id)}
                      style={{
                        background: "rgba(239, 68, 68, 0.15)",
                        color: "#FCA5A5",
                        border: "1px solid rgba(239, 68, 68, 0.3)",
                        borderRadius: 6,
                        padding: "5px 10px",
                        fontSize: 12,
                        cursor: "pointer",
                      }}
                    >
                      Delete
                    </button>
                  </div>
                </div>

                {t.last_error && (
                  <div style={{ fontSize: 12.5, color: "#FCA5A5" }}>
                    Last Error: {t.last_error}
                  </div>
                )}

                {isExpanded && t.last_output && (
                  <div
                    style={{
                      background: "#0F172A",
                      border: "1px solid rgba(255,255,255,0.08)",
                      borderRadius: 10,
                      padding: 12,
                      maxHeight: 280,
                      overflowY: "auto",
                    }}
                  >
                    {React.createElement(Markdown, { content: t.last_output, onToast })}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
