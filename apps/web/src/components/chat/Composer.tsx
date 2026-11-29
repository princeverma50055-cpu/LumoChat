"use client";

import React from "react";

export interface ComposerProps {
  value: string;
  onChange: (next: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  onToggleAttachments: () => void;
  isStreaming: boolean;
  disabled?: boolean;
  placeholder?: string;
}

export const Composer: React.FC<ComposerProps> = ({
  value,
  onChange,
  onSubmit,
  onStop,
  onToggleAttachments,
  isStreaming,
  disabled = false,
  placeholder = "Ask LUMO... (English / Hinglish / हिंदी)",
}) => {
  const canSend = Boolean(value.trim()) && !disabled;

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (canSend && !isStreaming) onSubmit();
      }}
      style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        padding: "6px 10px",
        borderRadius: 28,
        background: "var(--lumo-bg-surface, #111827)",
        border: "1px solid rgba(249, 115, 22, 0.35)",
      }}
    >
      <button
        type="button"
        aria-label="Attach files"
        onClick={onToggleAttachments}
        style={{
          width: 38,
          height: 38,
          borderRadius: "50%",
          border: "none",
          background: "transparent",
          color: "#cbd5e1",
          fontSize: 20,
          cursor: "pointer",
          flexShrink: 0,
        }}
      >
        +
      </button>

      <textarea
        id="lumo-composer-input"
        rows={1}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            if (canSend && !isStreaming) onSubmit();
          }
        }}
        placeholder={placeholder}
        style={{
          flex: 1,
          border: "none",
          background: "transparent",
          color: "var(--lumo-text-primary, #f8fafc)",
          fontSize: 15.5,
          padding: "8px 4px",
          resize: "none",
          outline: "none",
          maxHeight: 140,
        }}
      />

      {isStreaming ? (
        <button
          type="button"
          aria-label="Stop generation"
          onClick={onStop}
          style={{
            width: 40,
            height: 40,
            borderRadius: "50%",
            border: "none",
            background: "#ef4444",
            color: "#ffffff",
            fontWeight: 700,
            cursor: "pointer",
            flexShrink: 0,
          }}
        >
          ■
        </button>
      ) : (
        <button
          type="submit"
          aria-label="Send message"
          disabled={!canSend}
          style={{
            width: 40,
            height: 40,
            borderRadius: "50%",
            border: "none",
            background: canSend ? "#F97316" : "rgba(249, 115, 22, 0.35)",
            color: "#ffffff",
            fontWeight: 700,
            cursor: canSend ? "pointer" : "not-allowed",
            flexShrink: 0,
          }}
        >
          ➤
        </button>
      )}
    </form>
  );
};
