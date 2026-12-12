"use client";

import React, { memo, useEffect, useState } from "react";

export interface ToolTraceItem {
  id: string;
  tool: string;
  label?: string;
  status: "running" | "done" | "error" | "not_configured";
  summary: string;
  duration_ms?: number;
  input?: Record<string, unknown>;
  output?: Record<string, unknown>;
}

const TOOL_ICONS: Record<string, string> = {
  web_search: "🔎",
  browse_page: "🌐",
  see_image: "👁️",
  run_code: "⚡",
  recall_memory: "🧠",
  save_memory: "💾",
  connector_action: "🔌",
  check_claims: "✓",
};

export interface ToolTraceListProps {
  items: ToolTraceItem[];
  answerStarted: boolean;
}

/**
 * Compact inline agent tool trace inside the chat bubble.
 * Expands to show real input/output and auto-collapses once the final answer begins streaming.
 */
export const ToolTraceList: React.FC<ToolTraceListProps> = memo(({ items, answerStarted }) => {
  const [collapsedAll, setCollapsedAll] = useState(false);
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (answerStarted && items.length > 0) {
      setCollapsedAll(true);
      setExpandedIds({});
    }
  }, [answerStarted, items.length]);

  if (!items || items.length === 0) return null;

  if (collapsedAll) {
    const doneCount = items.filter((i) => i.status === "done").length;
    return (
      <div style={{ margin: "4px 0 8px" }}>
        <button
          type="button"
          onClick={() => setCollapsedAll(false)}
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 6,
            padding: "4px 10px",
            borderRadius: 999,
            background: "rgba(15, 23, 42, 0.72)",
            border: "1px solid rgba(148, 163, 184, 0.22)",
            color: "#cbd5e1",
            fontSize: 11.5,
            cursor: "pointer",
          }}
        >
          <span>🛠️</span>
          <span>
            Used {items.length} {items.length === 1 ? "tool" : "tools"}
            {doneCount < items.length ? ` (${doneCount} ok)` : ""}
          </span>
          <span style={{ opacity: 0.7 }}>▾</span>
        </button>
      </div>
    );
  }

  return (
    <div className="lumo-tool-trace-wrap" aria-label="Agent tool execution trace">
      {items.map((item) => {
        const isOpen = Boolean(expandedIds[item.id]);
        const icon = TOOL_ICONS[item.tool] || "🛠️";
        const statusColor =
          item.status === "done"
            ? "#34d399"
            : item.status === "error"
              ? "#f87171"
              : item.status === "not_configured"
                ? "#fbbf24"
                : "#60a5fa";

        return (
          <div key={item.id} className="lumo-tool-trace-row">
            <button
              type="button"
              className="lumo-tool-trace-btn"
              onClick={() =>
                setExpandedIds((prev) => ({ ...prev, [item.id]: !prev[item.id] }))
              }
              aria-expanded={isOpen}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 7, minWidth: 0 }}>
                <span aria-hidden="true">{icon}</span>
                <strong style={{ whiteSpace: "nowrap", color: "#f8fafc" }}>
                  {item.label || item.tool}
                </strong>
                <span
                  style={{
                    color: "#94a3b8",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  {item.summary}
                </span>
              </span>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 7, flexShrink: 0 }}>
                {typeof item.duration_ms === "number" && item.duration_ms > 0 ? (
                  <span style={{ fontSize: 11, color: "#94a3b8" }}>
                    {item.duration_ms < 1000
                      ? `${Math.round(item.duration_ms)}ms`
                      : `${(item.duration_ms / 1000).toFixed(1)}s`}
                  </span>
                ) : null}
                <span
                  style={{
                    width: 7,
                    height: 7,
                    borderRadius: "50%",
                    background: statusColor,
                  }}
                  title={item.status}
                />
              </span>
            </button>

            {isOpen ? (
              <div
                style={{
                  padding: "8px 10px",
                  borderTop: "1px solid rgba(148, 163, 184, 0.14)",
                  fontSize: 11.5,
                  color: "#cbd5e1",
                  background: "rgba(2, 6, 23, 0.55)",
                  fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
                  overflowX: "auto",
                }}
              >
                {item.input ? (
                  <div style={{ marginBottom: 6 }}>
                    <div style={{ color: "#94a3b8", marginBottom: 2 }}>Input:</div>
                    <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
                      {JSON.stringify(item.input, null, 2)}
                    </pre>
                  </div>
                ) : null}
                {item.output ? (
                  <div>
                    <div style={{ color: "#94a3b8", marginBottom: 2 }}>Output:</div>
                    <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
                      {JSON.stringify(item.output, null, 2)}
                    </pre>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        );
      })}
    </div>
  );
});

ToolTraceList.displayName = "ToolTraceList";
