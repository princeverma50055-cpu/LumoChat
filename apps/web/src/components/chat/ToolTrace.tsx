"use client";

import React, { useState } from "react";

export interface ToolTraceStep {
  id: string;
  tool: string;
  status: "running" | "done" | "error";
  summary?: string;
  latencyMs?: number;
}

export const ToolTrace: React.FC<{ steps?: ToolTraceStep[] }> = ({ steps }) => {
  const [expanded, setExpanded] = useState(false);

  if (!steps || steps.length === 0) return null;

  const isRunning = steps.some((s) => s.status === "running");

  return (
    <div
      style={{
        margin: "6px 0 10px",
        borderRadius: 10,
        border: "1px solid rgba(249, 115, 22, 0.28)",
        background: "rgba(249, 115, 22, 0.06)",
        overflow: "hidden",
        fontSize: 12.5,
      }}
    >
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        style={{
          width: "100%",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "7px 12px",
          background: "transparent",
          border: "none",
          color: "#fdba74",
          fontWeight: 600,
          cursor: "pointer",
        }}
      >
        <span>
          {isRunning ? "⚙ Running tools…" : "✓ Used " + steps.length + " tool(s)"}
        </span>
        <span>{expanded ? "▴" : "▾"}</span>
      </button>

      {expanded && (
        <div
          style={{
            padding: "6px 12px 10px",
            borderTop: "1px solid rgba(249, 115, 22, 0.18)",
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          {steps.map((step) => (
            <div
              key={step.id}
              style={{
                display: "flex",
                justifyContent: "space-between",
                gap: 8,
                color: "#e2e8f0",
              }}
            >
              <span>
                <strong style={{ color: "#F97316" }}>{step.tool}</strong>
                {step.summary ? " — " + step.summary : ""}
              </span>
              <span style={{ color: "#94a3b8", fontSize: 11.5 }}>
                {step.status === "running"
                  ? "running"
                  : step.status === "error"
                  ? "failed"
                  : step.latencyMs
                  ? step.latencyMs + " ms"
                  : "done"}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
