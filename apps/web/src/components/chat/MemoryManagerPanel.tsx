"use client";

import React, { useCallback, useEffect, useState } from "react";

type MemoryCategory = "preference" | "project" | "fact" | "instruction" | "style";

interface MemoryItem {
  id: string;
  content: string;
  category: MemoryCategory;
  importance: number;
  pinned: boolean;
  source: string;
  access_count: number;
  relevance_score?: number;
}

export interface MemoryManagerPanelProps {
  userId?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const MemoryManagerPanel: React.FC<MemoryManagerPanelProps> = ({
  userId = "default",
  onClose,
  onToast,
}) => {
  const [items, setItems] = useState<MemoryItem[]>([]);
  const [content, setContent] = useState("");
  const [category, setCategory] = useState<MemoryCategory>("preference");
  const [pinned, setPinned] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [extractText, setExtractText] = useState("");
  const [promptBlock, setPromptBlock] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadMemories = useCallback(async (q?: string) => {
    try {
      const params = new URLSearchParams({ user_id: userId });
      if (q && q.trim()) params.set("q", q.trim());
      const res = await fetch("/api/lumo/memory?" + params.toString(), { method: "GET" });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setItems(Array.isArray(data.items) ? data.items : []);
        setErrorMsg(null);
      } else {
        setErrorMsg(data?.detail || "Failed to load memories.");
      }
    } catch (err) {
      setErrorMsg((err as Error)?.message || "Memory service unreachable.");
    }
  }, [userId]);

  useEffect(() => {
    loadMemories();
  }, [loadMemories]);

  const addMemory = async () => {
    if (content.trim().length < 3) return;
    setBusy("add");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/memory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "create",
          user_id: userId,
          content: content.trim(),
          category,
          importance: pinned ? 0.95 : 0.75,
          pinned,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setErrorMsg(data?.detail || "Could not save memory.");
      } else {
        setContent("");
        setPinned(false);
        await loadMemories(searchQuery);
        if (onToast) onToast("Long-term memory saved!");
      }
    } finally {
      setBusy(null);
    }
  };

  const runAutoExtract = async () => {
    if (extractText.trim().length < 6) return;
    setBusy("extract");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/memory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "extract",
          user_id: userId,
          text: extractText.trim(),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setExtractText("");
        await loadMemories(searchQuery);
        if (onToast) onToast("Extracted " + String(data.saved_count || 0) + " memory item(s)!");
      } else {
        setErrorMsg(data?.detail || "Auto-extract failed.");
      }
    } finally {
      setBusy(null);
    }
  };

  const testRecall = async () => {
    if (!searchQuery.trim()) {
      setPromptBlock("");
      await loadMemories();
      return;
    }
    setBusy("recall");
    try {
      const res = await fetch("/api/lumo/memory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "recall",
          user_id: userId,
          query: searchQuery.trim(),
          top_k: 6,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setItems(Array.isArray(data.items) ? data.items : []);
        setPromptBlock(String(data.prompt_block || ""));
      }
    } finally {
      setBusy(null);
    }
  };

  const togglePin = async (item: MemoryItem) => {
    setBusy(item.id);
    try {
      await fetch("/api/lumo/memory", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: userId,
          memory_id: item.id,
          pinned: !item.pinned,
        }),
      });
      await loadMemories(searchQuery);
    } finally {
      setBusy(null);
    }
  };

  const deleteItem = async (id: string) => {
    setBusy(id);
    try {
      await fetch(
        "/api/lumo/memory?memory_id=" + encodeURIComponent(id) + "&user_id=" + encodeURIComponent(userId),
        { method: "DELETE" }
      );
      await loadMemories(searchQuery);
    } finally {
      setBusy(null);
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
            LUMO Cross-Chat Long-Term Memory Manager
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Hybrid semantic recall · Auto-deduplication · Pinned facts injected across every chat
          </div>
        </div>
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

      {/* Add New Memory */}
      <div
        style={{
          background: "rgba(255,255,255,0.03)",
          border: "1px solid rgba(255,255,255,0.08)",
          borderRadius: 12,
          padding: 12,
          display: "flex",
          flexDirection: "column",
          gap: 8,
        }}
      >
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <input
            type="text"
            value={content}
            onChange={(e) => setContent(e.target.value)}
            placeholder="Add a durable memory (e.g. Always give complete copy-paste files, no ZIPs)..."
            style={{
              flex: 1,
              minWidth: 220,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 13,
            }}
          />
          <select
            value={category}
            onChange={(e) => setCategory(e.target.value as MemoryCategory)}
            style={{
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 12.5,
            }}
          >
            <option value="preference">Preference</option>
            <option value="project">Project</option>
            <option value="fact">Fact</option>
            <option value="instruction">Instruction</option>
            <option value="style">Style</option>
          </select>
          <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 12, color: "#CBD5E1" }}>
            <input type="checkbox" checked={pinned} onChange={(e) => setPinned(e.target.checked)} />
            Pin
          </label>
          <button
            type="button"
            disabled={busy === "add"}
            onClick={addMemory}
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
            {busy === "add" ? "Saving..." : "+ Save"}
          </button>
        </div>

        {/* Auto-Extract Bar */}
        <div style={{ display: "flex", gap: 8 }}>
          <input
            type="text"
            value={extractText}
            onChange={(e) => setExtractText(e.target.value)}
            placeholder="Paste any message to auto-extract durable memories..."
            style={{
              flex: 1,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.12)",
              borderRadius: 8,
              padding: "7px 10px",
              color: "#F8FAFC",
              fontSize: 12.5,
            }}
          />
          <button
            type="button"
            disabled={busy === "extract"}
            onClick={runAutoExtract}
            style={{
              background: "rgba(249, 115, 22, 0.16)",
              border: "1px solid rgba(249, 115, 22, 0.35)",
              color: "#FDBA74",
              borderRadius: 8,
              padding: "7px 12px",
              fontWeight: 600,
              cursor: "pointer",
              fontSize: 12.5,
            }}
          >
            {busy === "extract" ? "Extracting..." : "Auto-Extract"}
          </button>
        </div>
      </div>

      {/* Semantic Recall Search */}
      <div style={{ display: "flex", gap: 8 }}>
        <input
          type="search"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") testRecall();
          }}
          placeholder="Test semantic recall (e.g. What tech stack do I use?)..."
          style={{
            flex: 1,
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 8,
            padding: "8px 10px",
            color: "#F8FAFC",
            fontSize: 13,
          }}
        />
        <button
          type="button"
          onClick={testRecall}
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
          Recall
        </button>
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

      {promptBlock && (
        <pre
          style={{
            background: "#020617",
            border: "1px solid rgba(249, 115, 22, 0.25)",
            borderRadius: 10,
            padding: 10,
            fontSize: 11.5,
            color: "#FDBA74",
            overflowX: "auto",
          }}
        >
          {promptBlock}
        </pre>
      )}

      {items.length === 0 ? (
        <div style={{ fontSize: 13, color: "#94A3B8", textAlign: "center", padding: 14 }}>
          No long-term memories stored yet. Add your first preference or project fact above.
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {items.map((m) => (
            <div
              key={m.id}
              style={{
                background: "rgba(255,255,255,0.03)",
                border: m.pinned
                  ? "1px solid rgba(249, 115, 22, 0.45)"
                  : "1px solid rgba(255,255,255,0.09)",
                borderRadius: 10,
                padding: 10,
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 10,
                flexWrap: "wrap",
              }}
            >
              <div style={{ flex: 1, minWidth: 200 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: "#F97316" }}>
                  {m.category.toUpperCase()}
                  {m.pinned ? " · PINNED" : ""}
                  {typeof m.relevance_score === "number"
                    ? " · Match " + Math.round(m.relevance_score * 100) + "%"
                    : ""}
                </div>
                <div style={{ fontSize: 13.5, color: "#F8FAFC", marginTop: 2 }}>{m.content}</div>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  onClick={() => togglePin(m)}
                  style={{
                    background: "rgba(255,255,255,0.07)",
                    border: "1px solid rgba(255,255,255,0.12)",
                    color: "#E2E8F0",
                    borderRadius: 6,
                    padding: "4px 9px",
                    fontSize: 11.5,
                    cursor: "pointer",
                  }}
                >
                  {m.pinned ? "Unpin" : "Pin"}
                </button>
                <button
                  type="button"
                  onClick={() => deleteItem(m.id)}
                  style={{
                    background: "rgba(239, 68, 68, 0.15)",
                    border: "1px solid rgba(239, 68, 68, 0.3)",
                    color: "#FCA5A5",
                    borderRadius: 6,
                    padding: "4px 9px",
                    fontSize: 11.5,
                    cursor: "pointer",
                  }}
                >
                  Delete
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
