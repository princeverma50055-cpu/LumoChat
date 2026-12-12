"use client";

import React, { memo } from "react";

export const ContinuationSeam: React.FC<{ partNumber: number }> = memo(({ partNumber }) => (
  <div className="lumo-continuation-seam" role="separator" aria-label={`Part ${partNumber}`}>
    <span className="lumo-continuation-line" />
    <span className="lumo-continuation-pill">Part {partNumber}</span>
    <span className="lumo-continuation-line" />
  </div>
));

ContinuationSeam.displayName = "ContinuationSeam";

export interface SocketRecoveryBarProps {
  state: "reconnecting" | "dropped";
  onContinue: () => void;
  disabled?: boolean;
}

/**
 * Shown on mid-stream socket drops WITHOUT clearing text already rendered on screen.
 */
export const SocketRecoveryBar: React.FC<SocketRecoveryBarProps> = memo(
  ({ state, onContinue, disabled = false }) => (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 10,
        marginTop: 12,
        padding: "8px 12px",
        borderRadius: 12,
        background: "rgba(30, 41, 59, 0.85)",
        border: "1px solid rgba(251, 191, 36, 0.38)",
        fontSize: 12.5,
        color: "#fde68a",
      }}
      role="alert"
    >
      <span>
        {state === "reconnecting"
          ? "Reconnecting… Your text above is preserved."
          : "Connection paused. Your partial answer is saved."}
      </span>
      <button
        type="button"
        onClick={onContinue}
        disabled={disabled}
        style={{
          padding: "5px 12px",
          borderRadius: 8,
          border: "1px solid rgba(96, 165, 250, 0.55)",
          background: "rgba(37, 99, 235, 0.28)",
          color: "#eff6ff",
          fontWeight: 700,
          fontSize: 12,
          cursor: disabled ? "not-allowed" : "pointer",
          whiteSpace: "nowrap",
        }}
      >
        Continue
      </button>
    </div>
  )
);

SocketRecoveryBar.displayName = "SocketRecoveryBar";
