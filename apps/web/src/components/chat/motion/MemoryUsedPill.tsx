"use client";

import React, { memo, useState } from "react";

export interface RecalledMemoryItem {
  memory_id: string;
  category: string;
  content: string;
  pinned: boolean;
  score?: number;
  updated_at?: string;
}

export interface MemoryTurnNotice {
  memory_enabled?: boolean;
  saved_count?: number;
  forgotten_count?: number;
  rejected_pii?: boolean;
  backend?: string;
}

export interface MemoryUsedPillProps {
  memories: RecalledMemoryItem[];
  notice?: MemoryTurnNotice | null;
  onDeleteMemory?: (memoryId: string) => void;
  onTogglePin?: (memoryId: string, nextPinned: boolean) => void;
  onToggleConsent?: (nextEnabled: boolean) => void;
}

/**
 * Quiet in-bubble memory transparency line:
 * "Used 2 memories." -> Tap to inspect exact items, Pin/Unpin, or Delete wrong memories on the spot.
 */
export const MemoryUsedPill: React.FC<MemoryUsedPillProps> = memo(
  ({ memories, notice, onDeleteMemory, onTogglePin, onToggleConsent }) => {
    const [open, setOpen] = useState(false);
    const [busyId, setBusyId] = useState<string | null>(null);
    const [consentEnabled, setConsentEnabled] = useState<boolean>(
      notice?.memory_enabled ?? true
    );

    const hasRecalled = Array.isArray(memories) && memories.length > 0;
    const forgottenCount = notice?.forgotten_count || 0;
    const savedCount = notice?.saved_count || 0;
    const rejectedPii = Boolean(notice?.rejected_pii);

    if (!hasRecalled && forgottenCount === 0 && savedCount === 0 && !rejectedPii) {
      return null;
    }

    const handleDelete = async (memoryId: string) => {
      setBusyId(memoryId);
      try {
        const res = await fetch(`/api/lumo/memory?id=${encodeURIComponent(memoryId)}`, {
          method: "DELETE",
        });
        if (res.ok) {
          onDeleteMemory?.(memoryId);
        }
      } finally {
        setBusyId(null);
      }
    };

    const handlePin = async (memoryId: string, nextPinned: boolean) => {
      setBusyId(memoryId);
      try {
        const res = await fetch("/api/lumo/memory", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ memory_id: memoryId, pinned: nextPinned }),
        });
        if (res.ok) {
          onTogglePin?.(memoryId, nextPinned);
        }
      } finally {
        setBusyId(null);
      }
    };

    const handleConsent = async () => {
      const next = !consentEnabled;
      setConsentEnabled(next);
      try {
        await fetch("/api/lumo/memory?action=consent", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ memory_enabled: next }),
        });
        onToggleConsent?.(next);
      } catch {
        setConsentEnabled(!next);
      }
    };

    return (
      <div style={{ marginTop: 6 }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
          {hasRecalled ? (
            <button
              type="button"
              className="lumo-memory-pill"
              onClick={() => setOpen((v) => !v)}
              aria-expanded={open}
            >
              <span aria-hidden="true">🧠</span>
              <span>
                Used {memories.length} {memories.length === 1 ? "memory" : "memories"}.
              </span>
              <span style={{ opacity: 0.7 }}>{open ? "▴" : "▾"}</span>
            </button>
          ) : null}

          {forgottenCount > 0 ? (
            <span className="lumo-memory-badge" data-kind="forgot">
              🧹 Forgot {forgottenCount} {forgottenCount === 1 ? "memory" : "memories"}
            </span>
          ) : null}

          {savedCount > 0 ? (
            <span className="lumo-memory-badge" data-kind="saved">
              ✓ Remembered {savedCount} {savedCount === 1 ? "note" : "notes"}
            </span>
          ) : null}

          {rejectedPii ? (
            <span className="lumo-memory-badge" data-kind="blocked">
              🔒 Private ID/secret not saved to memory
            </span>
          ) : null}
        </div>

        {open && hasRecalled ? (
          <div className="lumo-memory-drawer">
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                marginBottom: 8,
                paddingBottom: 6,
                borderBottom: "1px solid rgba(148, 163, 184, 0.16)",
              }}
            >
              <span style={{ fontWeight: 700, color: "#e2e8f0", fontSize: 11.5 }}>
                Recalled from Postgres Memory
              </span>
              <button
                type="button"
                onClick={handleConsent}
                style={{
                  fontSize: 11,
                  padding: "2px 8px",
                  borderRadius: 999,
                  border: "1px solid rgba(148, 163, 184, 0.3)",
                  background: consentEnabled ? "rgba(16, 185, 129, 0.16)" : "rgba(148, 163, 184, 0.15)",
                  color: consentEnabled ? "#a7f3d0" : "#cbd5e1",
                  cursor: "pointer",
                }}
              >
                Memory: {consentEnabled ? "On" : "Paused"}
              </button>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {memories.map((m) => (
                <div
                  key={m.memory_id}
                  style={{
                    display: "flex",
                    alignItems: "flex-start",
                    justifyContent: "space-between",
                    gap: 8,
                    padding: "6px 8px",
                    borderRadius: 9,
                    background: "rgba(2, 6, 23, 0.48)",
                    border: "1px solid rgba(148, 163, 184, 0.14)",
                  }}
                >
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <span
                      style={{
                        display: "inline-block",
                        fontSize: 10,
                        textTransform: "uppercase",
                        letterSpacing: "0.04em",
                        color: "#93c5fd",
                        marginRight: 6,
                      }}
                    >
                      {m.category}
                    </span>
                    <span style={{ fontSize: 12, color: "#e2e8f0", lineHeight: 1.4 }}>
                      {m.content}
                    </span>
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                    <button
                      type="button"
                      disabled={busyId === m.memory_id}
                      onClick={() => void handlePin(m.memory_id, !m.pinned)}
                      title={m.pinned ? "Unpin memory" : "Pin memory"}
                      style={{
                        padding: "2px 6px",
                        borderRadius: 7,
                        border: "1px solid rgba(148, 163, 184, 0.24)",
                        background: m.pinned ? "rgba(59, 130, 246, 0.28)" : "transparent",
                        color: m.pinned ? "#bfdbfe" : "#94a3b8",
                        fontSize: 11,
                        cursor: "pointer",
                      }}
                    >
                      {m.pinned ? "📌" : "Pin"}
                    </button>
                    <button
                      type="button"
                      disabled={busyId === m.memory_id}
                      onClick={() => void handleDelete(m.memory_id)}
                      title="Delete this memory permanently"
                      style={{
                        padding: "2px 6px",
                        borderRadius: 7,
                        border: "1px solid rgba(248, 113, 113, 0.34)",
                        background: "rgba(127, 29, 29, 0.32)",
                        color: "#fecaca",
                        fontSize: 11,
                        cursor: "pointer",
                      }}
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : null}
      </div>
    );
  }
);

MemoryUsedPill.displayName = "MemoryUsedPill";
