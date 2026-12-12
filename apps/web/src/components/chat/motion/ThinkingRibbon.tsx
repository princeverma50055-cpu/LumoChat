"use client";

import React, { memo } from "react";

export type PipelineStageId = "firewall" | "memory" | "route" | "search" | "model";
export type PipelineStageStatus = "idle" | "active" | "done" | "offline";

export interface PipelineStageState {
  status: PipelineStageStatus;
  detail?: string;
  latencyMs?: number;
}

export type ThinkingRibbonState = Record<PipelineStageId, PipelineStageState>;

export const INITIAL_RIBBON_STATE: ThinkingRibbonState = {
  firewall: { status: "idle" },
  memory: { status: "idle" },
  route: { status: "idle" },
  search: { status: "idle" },
  model: { status: "idle" },
};

const STAGE_META: Array<{ id: PipelineStageId; label: string }> = [
  { id: "firewall", label: "Firewall" },
  { id: "memory", label: "Memory" },
  { id: "route", label: "Route" },
  { id: "search", label: "Search" },
  { id: "model", label: "Model" },
];

export interface ThinkingRibbonProps {
  stages: ThinkingRibbonState;
  routingReason?: string | null;
  visible?: boolean;
}

/**
 * Replaces plain "Thinking..." text with a live 5-stage SSE rail:
 * Firewall -> Memory -> Route -> Search -> Model.
 * Completed stages stay lit; "why this model" appears ONLY when router switched models.
 */
export const ThinkingRibbon: React.FC<ThinkingRibbonProps> = memo(
  ({ stages, routingReason, visible = true }) => {
    if (!visible) return null;

    return (
      <div style={{ marginBottom: 8 }}>
        <div
          className="lumo-thinking-ribbon"
          role="status"
          aria-live="polite"
          aria-label="LUMO reasoning pipeline status"
        >
          {STAGE_META.map((stage, idx) => {
            const st = stages[stage.id] || { status: "idle" as const };
            return (
              <React.Fragment key="{stage.id}">
                <span
                  className="lumo-ribbon-stage"
                  data-status={st.status}
                  title={st.detail || stage.label}
                >
                  <span className="lumo-ribbon-dot" aria-hidden="true" />
                  <span>{stage.label}</span>
                  {st.status === "done" && typeof st.latencyMs === "number" && st.latencyMs > 0 ? (
                    <span style={{ opacity: 0.72, fontSize: 10 }}>
                      {st.latencyMs < 1000
                        ? `${Math.round(st.latencyMs)}ms`
                        : `${(st.latencyMs / 1000).toFixed(1)}s`}
                    </span>
                  ) : null}
                  {st.status === "offline" ? (
                    <span style={{ fontSize: 10, opacity: 0.9 }}>offline</span>
                  ) : null}
                </span>
                {idx < STAGE_META.length - 1 ? (
                  <span style={{ color: "rgba(148, 163, 184, 0.35)", fontSize: 11 }} aria-hidden="true">
                    →
                  </span>
                ) : null}
              </React.Fragment>
            );
          })}
        </div>

        {routingReason ? (
          <div
            style={{
              fontSize: 11.5,
              color: "rgba(147, 197, 253, 0.85)",
              marginTop: -4,
              marginBottom: 4,
              paddingLeft: 4,
            }}
          >
            {routingReason}
          </div>
        ) : null}
      </div>
    );
  }
);

ThinkingRibbon.displayName = "ThinkingRibbon";
