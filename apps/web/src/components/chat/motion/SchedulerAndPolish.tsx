"use client";

import React, { memo, useEffect, useState } from "react";
import { readStoredReducedMotion, writeStoredReducedMotion } from "./motionPrefs";

export interface ScheduledTaskItem {
  task_id: string;
  conversation_id: string;
  title: string;
  prompt: string;
  schedule_ist_label: string;
  status: "active" | "paused";
  next_run_ist: string;
  last_run_ist?: string | null;
  run_count: number;
  last_summary?: string;
}

/**
 * In-chat persistent IST Schedule Cards (survives page refresh & Render restarts).
 */
export const ScheduledTasksCard: React.FC<{
  tasks: ScheduledTaskItem[];
  onToggleStatus: (taskId: string, nextStatus: "active" | "paused") => void;
  onDelete: (taskId: string) => void;
  onRanNow?: (taskId: string, summary: string) => void;
}> = memo(({ tasks, onToggleStatus, onDelete, onRanNow }) => {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<Record<string, string>>({});

  if (!tasks || tasks.length === 0) return null;

  const handleToggle = async (t: ScheduledTaskItem) => {
    const next = t.status === "active" ? "paused" : "active";
    setBusyId(t.task_id);
    try {
      const res = await fetch(`/api/lumo/ist-scheduler?task_id=${encodeURIComponent(t.task_id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: next }),
      });
      if (res.ok) onToggleStatus(t.task_id, next);
    } finally {
      setBusyId(null);
    }
  };

  const handleRunNow = async (t: ScheduledTaskItem) => {
    setBusyId(t.task_id);
    try {
      const res = await fetch(
        `/api/lumo/ist-scheduler?action=run_now&task_id=${encodeURIComponent(t.task_id)}`,
        { method: "POST" }
      );
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        const msg = `Ran just now · Next: ${data?.executed?.[0]?.next_run_ist || t.next_run_ist}`;
        setFeedback((prev) => ({ ...prev, [t.task_id]: msg }));
        onRanNow?.(t.task_id, msg);
      }
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (taskId: string) => {
    setBusyId(taskId);
    try {
      const res = await fetch(`/api/lumo/ist-scheduler?task_id=${encodeURIComponent(taskId)}`, {
        method: "DELETE",
      });
      if (res.ok) onDelete(taskId);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 7, marginTop: 8 }}>
      {tasks.map((t) => (
        <div key={t.task_id} className="lumo-confirm-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <strong style={{ fontSize: 12.5, color: "#f8fafc" }}>⏰ {t.title}</strong>
            <span className="lumo-confirm-status" data-act-status={t.status === "active" ? "executed" : "cancelled"}>
              {t.status}
            </span>
          </div>
          <div style={{ fontSize: 11.5, color: "#93c5fd", marginTop: 4 }}>
            {t.schedule_ist_label} · Next run: <strong>{t.next_run_ist}</strong>
          </div>
          {(feedback[t.task_id] || t.last_summary) ? (
            <div style={{ fontSize: 11.5, color: "#a7f3d0", marginTop: 4 }}>
              {feedback[t.task_id] || t.last_summary}
            </div>
          ) : null}
          <div style={{ display: "flex", gap: 6, marginTop: 8, flexWrap: "wrap" }}>
            <button
              type="button"
              disabled={busyId === t.task_id}
              onClick={() => void handleRunNow(t)}
              className="lumo-btn-confirm"
            >
              Run now
            </button>
            <button
              type="button"
              disabled={busyId === t.task_id}
              onClick={() => void handleToggle(t)}
              className="lumo-btn-cancel"
            >
              {t.status === "active" ? "Pause" : "Resume"}
            </button>
            <button
              type="button"
              disabled={busyId === t.task_id}
              onClick={() => void handleDelete(t.task_id)}
              className="lumo-btn-cancel"
              style={{ color: "#fecaca", borderColor: "rgba(248,113,113,0.35)" }}
            >
              Delete
            </button>
          </div>
        </div>
      ))}
    </div>
  );
});

ScheduledTasksCard.displayName = "ScheduledTasksCard";

/**
 * Compact Reduced-Motion toggle synced with `[data-reduced-motion="true"]` (80ms fade only).
 */
export const ReducedMotionToggle: React.FC = memo(() => {
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    setReduced(readStoredReducedMotion());
  }, []);

  const toggle = () => {
    const next = !reduced;
    setReduced(next);
    writeStoredReducedMotion(next);
  };

  return (
    <button
      type="button"
      onClick={toggle}
      aria-pressed={reduced}
      title="Toggle reduced motion (80ms opacity fades only, zero loops)"
      style={{
        padding: "4px 9px",
        borderRadius: 999,
        fontSize: 11,
        fontWeight: 600,
        border: "1px solid rgba(148, 163, 184, 0.28)",
        background: reduced ? "rgba(59, 130, 246, 0.24)" : "rgba(15, 23, 42, 0.72)",
        color: reduced ? "#bfdbfe" : "#94a3b8",
        cursor: "pointer",
      }}
    >
      {reduced ? "Motion: Reduced" : "Motion: 60fps"}
    </button>
  );
});

ReducedMotionToggle.displayName = "ReducedMotionToggle";

/**
 * Crisp Hinglish + English quick-start chips for empty chats.
 */
export const HinglishQuickPrompts: React.FC<{
  visible: boolean;
  onSelect: (prompt: string) => void;
}> = memo(({ visible, onSelect }) => {
  if (!visible) return null;

  const chips = [
    { icon: "⏰", label: "Subah 9 baje IST brief", prompt: "Har subah 9 baje IST mujhe India AI & tech startup ka crisp brief bhejna." },
    { icon: "🧠", label: "Hinglish memory set karo", prompt: "Yaad rakhna mujhe concise Hinglish aur TypeScript code pasand hai, bullet walls mat banana." },
    { icon: "🐙", label: "GitHub PR card test", prompt: "Open a GitHub PR for our LumoChat Milestone 6 scheduler upgrade." },
    { icon: "🌐", label: "Live URL research", prompt: "https://nextjs.org ko padh kar simple Hinglish mein key highlights batao." },
  ];

  return (
    <div
      style={{
        maxWidth: 780,
        margin: "0 auto 10px",
        padding: "0 12px",
        display: "flex",
        flexWrap: "wrap",
        gap: 6,
      }}
      aria-label="Hinglish quick actions"
    >
      {chips.map((c) => (
        <button
          key={c.label}
          type="button"
          onClick={() => onSelect(c.prompt)}
          className="lumo-connector-chip"
          style={{ fontSize: 11.5 }}
        >
          <span>{c.icon}</span>
          <span>{c.label}</span>
        </button>
      ))}
    </div>
  );
});

HinglishQuickPrompts.displayName = "HinglishQuickPrompts";
