"use client";

import React, { useState } from "react";
import { Markdown } from "./Markdown";
import { SourcesList, type CitationItem } from "./SourcesList";
import { ToolTrace, type ToolTraceStep } from "./ToolTrace";

export interface BubbleMessage {
  id: string;
  role: "user" | "assistant" | "system" | "tool";
  content: string;
  modelName?: string;
  createdAt?: string;
  citations?: CitationItem[];
  toolSteps?: ToolTraceStep[];
}

export interface MessageBubbleProps {
  message: BubbleMessage;
  isStreaming?: boolean;
  onCopy: (text: string) => void;
  onRetry?: () => void;
  onEdit?: (id: string, newText: string) => void;
  onFeedback?: (id: string, rating: "helpful" | "not_helpful") => void;
  feedback?: "helpful" | "not_helpful";
  onToast?: (msg: string) => void;
}

export const MessageBubble: React.FC<MessageBubbleProps> = React.memo(
  ({
    message,
    isStreaming = false,
    onCopy,
    onRetry,
    onEdit,
    onFeedback,
    feedback,
    onToast,
  }) => {
    const [editing, setEditing] = useState(false);
    const [draft, setDraft] = useState(message.content);
    const isUser = message.role === "user";

    return (
      <article
        aria-live={isStreaming ? "polite" : undefined}
        style={{
          alignSelf: isUser ? "flex-end" : "stretch",
          maxWidth: isUser ? "86%" : "100%",
          padding: isUser ? "11px 16px" : "12px 4px",
          borderRadius: isUser ? "18px 18px 4px 18px" : 12,
          background: isUser ? "rgba(249, 115, 22, 0.14)" : "transparent",
          border: isUser ? "1px solid rgba(249, 115, 22, 0.35)" : "none",
        }}
      >
        {!isUser && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              marginBottom: 4,
            }}
          >
            <span style={{ fontSize: 12.5, fontWeight: 700, color: "#F97316" }}>
              ✦ {message.modelName || "LUMO AI"}
            </span>
          </div>
        )}

        {!isUser && <ToolTrace steps={message.toolSteps} />}

        {editing ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <textarea
              rows={3}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              style={{
                width: "100%",
                padding: 10,
                borderRadius: 10,
                background: "#0f172a",
                color: "#f8fafc",
                border: "1px solid #F97316",
                fontSize: 14,
              }}
            />
            <div style={{ display: "flex", gap: 8 }}>
              <button
                type="button"
                onClick={() => {
                  const trimmed = draft.trim();
                  setEditing(false);
                  if (trimmed && onEdit) onEdit(message.id, trimmed);
                }}
                style={primaryBtnStyle}
              >
                Save &amp; Resend
              </button>
              <button
                type="button"
                onClick={() => setEditing(false)}
                style={ghostBtnStyle}
              >
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <Markdown content={message.content} isStreaming={isStreaming} onToast={onToast} />
        )}

        {!isUser && <SourcesList citations={message.citations} />}

        {isUser && !editing && onEdit && (
          <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
            <button
              type="button"
              onClick={() => {
                setDraft(message.content);
                setEditing(true);
              }}
              style={ghostBtnStyle}
            >
              ✏️ Edit
            </button>
          </div>
        )}

        {!isUser && !isStreaming && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
            <button type="button" onClick={() => onCopy(message.content)} style={ghostBtnStyle}>
              📋 Copy
            </button>
            {onRetry && (
              <button type="button" onClick={onRetry} style={ghostBtnStyle}>
                🔄 Retry
              </button>
            )}
            {onFeedback && (
              <>
                <button
                  type="button"
                  onClick={() => onFeedback(message.id, "helpful")}
                  style={{
                    ...ghostBtnStyle,
                    color: feedback === "helpful" ? "#F97316" : "#94a3b8",
                  }}
                >
                  👍
                </button>
                <button
                  type="button"
                  onClick={() => onFeedback(message.id, "not_helpful")}
                  style={{
                    ...ghostBtnStyle,
                    color: feedback === "not_helpful" ? "#ef4444" : "#94a3b8",
                  }}
                >
                  👎
                </button>
              </>
            )}
          </div>
        )}
      </article>
    );
  }
);

MessageBubble.displayName = "MessageBubble";

const primaryBtnStyle: React.CSSProperties = {
  background: "#F97316",
  color: "#ffffff",
  border: "none",
  borderRadius: 8,
  padding: "6px 12px",
  fontSize: 12.5,
  fontWeight: 600,
  cursor: "pointer",
};

const ghostBtnStyle: React.CSSProperties = {
  background: "transparent",
  border: "1px solid rgba(255,255,255,0.12)",
  borderRadius: 8,
  padding: "4px 8px",
  fontSize: 12,
  color: "#94a3b8",
  cursor: "pointer",
};
