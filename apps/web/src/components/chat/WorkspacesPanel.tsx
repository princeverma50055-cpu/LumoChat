"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Markdown } from "./Markdown";

interface WorkspaceDocItem {
  id: string;
  filename: string;
  doc_type: string;
  char_count: number;
  chunk_count: number;
}

interface WorkspaceItem {
  id: string;
  name: string;
  description: string;
  system_instructions: string;
  document_count: number;
  chunk_count: number;
  documents: WorkspaceDocItem[];
}

interface RetrievedChunk {
  chunk_id: string;
  filename: string;
  chunk_index: number;
  score: number;
  text: string;
}

export interface WorkspacesPanelProps {
  userId?: string;
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const WorkspacesPanel: React.FC<WorkspacesPanelProps> = ({
  userId = "default",
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [workspaces, setWorkspaces] = useState<WorkspaceItem[]>([]);
  const [activeWsId, setActiveWsId] = useState<string | null>(null);
  const [wsName, setWsName] = useState("");
  const [wsInstructions, setWsInstructions] = useState("");
  const [docFilename, setDocFilename] = useState("");
  const [docContent, setDocContent] = useState("");
  const [question, setQuestion] = useState("");
  const [chunks, setChunks] = useState<RetrievedChunk[]>([]);
  const [answer, setAnswer] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const loadWorkspaces = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/workspaces?user_id=" + encodeURIComponent(userId));
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        const list: WorkspaceItem[] = Array.isArray(data.workspaces) ? data.workspaces : [];
        setWorkspaces(list);
        if (!activeWsId && list.length > 0) setActiveWsId(list[0].id);
        setErrorMsg(null);
      } else {
        setErrorMsg(data?.detail || "Failed to load workspaces.");
      }
    } catch (err) {
      setErrorMsg((err as Error)?.message || "Workspaces unreachable.");
    }
  }, [userId, activeWsId]);

  useEffect(() => {
    loadWorkspaces();
  }, [loadWorkspaces]);

  const activeWs = workspaces.find((w) => w.id === activeWsId) || null;

  const createWorkspace = async () => {
    if (wsName.trim().length < 2) return;
    setBusy("create");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/workspaces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "create",
          user_id: userId,
          name: wsName.trim(),
          system_instructions: wsInstructions.trim(),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setErrorMsg(data?.detail || "Could not create workspace.");
      } else {
        setWsName("");
        setWsInstructions("");
        if (data?.workspace?.id) setActiveWsId(data.workspace.id);
        await loadWorkspaces();
        if (onToast) onToast("Project Workspace created!");
      }
    } finally {
      setBusy(null);
    }
  };

  const handleFilePick = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setDocFilename(file.name);
    setDocContent(text.slice(0, 180000));
  };

  const uploadDoc = async () => {
    if (!activeWs || !docFilename.trim() || !docContent.trim()) return;
    setBusy("upload");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/workspaces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "add_doc",
          workspace_id: activeWs.id,
          filename: docFilename.trim(),
          content: docContent,
          doc_type: docFilename.split(".").pop() || "text",
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setErrorMsg(data?.detail || "Document upload failed.");
      } else {
        setDocFilename("");
        setDocContent("");
        await loadWorkspaces();
        if (onToast) onToast("Document chunked & indexed in RAG folder!");
      }
    } finally {
      setBusy(null);
    }
  };

  const removeDoc = async (docId: string) => {
    if (!activeWs) return;
    await fetch(
      "/api/lumo/workspaces?workspace_id=" +
        encodeURIComponent(activeWs.id) +
        "&doc_id=" +
        encodeURIComponent(docId),
      { method: "DELETE" }
    );
    await loadWorkspaces();
  };

  const askWorkspace = async () => {
    if (!activeWs || question.trim().length < 2 || isStreaming) return;
    setIsStreaming(true);
    setErrorMsg(null);
    setChunks([]);
    setAnswer("");

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/workspaces", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          action: "ask",
          workspace_id: activeWs.id,
          question: question.trim(),
          model_slug: modelSlug,
          top_k: 6,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(errData?.detail || "Workspace Q&A failed.");
        setIsStreaming(false);
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let currentEvent = "message";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (line.startsWith("event:")) {
            currentEvent = line.slice(6).trim();
            continue;
          }
          if (!line.startsWith("data:")) continue;
          const payloadStr = line.slice(5).trim();
          if (!payloadStr || payloadStr === "[DONE]") continue;
          try {
            const payload = JSON.parse(payloadStr);
            if (currentEvent === "retrieved_chunks" && Array.isArray(payload.chunks)) {
              setChunks(payload.chunks);
            } else if (currentEvent === "token" && typeof payload.delta === "string") {
              setAnswer((prev) => prev + payload.delta);
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Workspace RAG error.");
            }
          } catch {}
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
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
            LUMO Project Workspaces (RAG Folders)
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Isolated project folders · Overlapping chunk indexer · Grounded cited RAG Q&A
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

      {/* Create Workspace */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        <input
          type="text"
          value={wsName}
          onChange={(e) => setWsName(e.target.value)}
          placeholder="New Workspace Name (e.g. LUMO Core Docs)"
          style={{
            flex: 1,
            minWidth: 180,
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 8,
            padding: "8px 10px",
            color: "#F8FAFC",
            fontSize: 13,
          }}
        />
        <input
          type="text"
          value={wsInstructions}
          onChange={(e) => setWsInstructions(e.target.value)}
          placeholder="Optional custom instructions for this folder..."
          style={{
            flex: 2,
            minWidth: 200,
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
          disabled={busy === "create"}
          onClick={createWorkspace}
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
          + New Folder
        </button>
      </div>

      {/* Workspace Tabs */}
      {workspaces.length > 0 && (
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {workspaces.map((w) => (
            <button
              key={w.id}
              type="button"
              onClick={() => setActiveWsId(w.id)}
              style={{
                padding: "6px 12px",
                borderRadius: 999,
                fontSize: 12.5,
                fontWeight: 600,
                cursor: "pointer",
                background: activeWsId === w.id ? "#F97316" : "rgba(255,255,255,0.06)",
                color: activeWsId === w.id ? "#0B1120" : "#CBD5E1",
                border: "1px solid rgba(255,255,255,0.12)",
              }}
            >
              📁 {w.name} ({w.document_count} docs · {w.chunk_count} chunks)
            </button>
          ))}
        </div>
      )}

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

      {activeWs && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Upload Document to Active Workspace */}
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
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <input
                type="file"
                accept=".txt,.md,.py,.ts,.tsx,.js,.json,.csv,.sql"
                onChange={handleFilePick}
                style={{ fontSize: 12, color: "#CBD5E1" }}
              />
              <input
                type="text"
                value={docFilename}
                onChange={(e) => setDocFilename(e.target.value)}
                placeholder="Filename (e.g. architecture.md)"
                style={{
                  flex: 1,
                  minWidth: 160,
                  background: "#111827",
                  border: "1px solid rgba(255,255,255,0.14)",
                  borderRadius: 8,
                  padding: "6px 10px",
                  color: "#F8FAFC",
                  fontSize: 12.5,
                }}
              />
              <button
                type="button"
                disabled={busy === "upload"}
                onClick={uploadDoc}
                style={{
                  background: "rgba(249, 115, 22, 0.18)",
                  border: "1px solid rgba(249, 115, 22, 0.4)",
                  color: "#FDBA74",
                  borderRadius: 8,
                  padding: "6px 12px",
                  fontWeight: 700,
                  cursor: "pointer",
                  fontSize: 12.5,
                }}
              >
                {busy === "upload" ? "Indexing..." : "Index Document"}
              </button>
            </div>
            <textarea
              rows={3}
              value={docContent}
              onChange={(e) => setDocContent(e.target.value)}
              placeholder="Paste code, docs, or notes here (or pick a file above)..."
              style={{
                background: "#111827",
                border: "1px solid rgba(255,255,255,0.12)",
                borderRadius: 8,
                padding: 8,
                color: "#F8FAFC",
                fontSize: 12.5,
                fontFamily: "monospace",
              }}
            />
            {activeWs.documents.length > 0 && (
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {activeWs.documents.map((d) => (
                  <span
                    key={d.id}
                    style={{
                      background: "rgba(255,255,255,0.06)",
                      border: "1px solid rgba(255,255,255,0.12)",
                      borderRadius: 6,
                      padding: "3px 8px",
                      fontSize: 11.5,
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 6,
                    }}
                  >
                    📄 {d.filename} ({d.chunk_count} chunks)
                    <button
                      type="button"
                      onClick={() => removeDoc(d.id)}
                      style={{
                        background: "none",
                        border: "none",
                        color: "#FCA5A5",
                        cursor: "pointer",
                        fontSize: 11,
                      }}
                    >
                      ✕
                    </button>
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Ask Workspace AI */}
          <div style={{ display: "flex", gap: 8 }}>
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !isStreaming) askWorkspace();
              }}
              placeholder={"Ask anything inside '" + activeWs.name + "'..."}
              style={{
                flex: 1,
                background: "#111827",
                border: "1px solid rgba(255,255,255,0.14)",
                borderRadius: 10,
                padding: "9px 12px",
                color: "#F8FAFC",
                fontSize: 13.5,
              }}
            />
            <button
              type="button"
              onClick={
                isStreaming
                  ? () => {
                      abortRef.current?.abort();
                      setIsStreaming(false);
                    }
                  : askWorkspace
              }
              style={{
                background: isStreaming ? "#EF4444" : "#F97316",
                color: isStreaming ? "#FFF" : "#0B1120",
                border: "none",
                borderRadius: 10,
                padding: "9px 16px",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              {isStreaming ? "Stop" : "Ask Folder"}
            </button>
          </div>

          {chunks.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ fontSize: 11.5, fontWeight: 700, color: "#94A3B8" }}>
                RETRIEVED WORKSPACE CHUNKS ({chunks.length})
              </div>
              {chunks.slice(0, 4).map((c) => (
                <div
                  key={c.chunk_id}
                  style={{
                    background: "rgba(255,255,255,0.03)",
                    border: "1px solid rgba(255,255,255,0.08)",
                    borderRadius: 8,
                    padding: 8,
                    fontSize: 12,
                  }}
                >
                  <div style={{ color: "#F97316", fontWeight: 600 }}>
                    {c.filename}#chunk-{c.chunk_index} · Match {Math.round(c.score * 100)}%
                  </div>
                  <div style={{ color: "#CBD5E1", marginTop: 3 }}>
                    {c.text.slice(0, 220)}...
                  </div>
                </div>
              ))}
            </div>
          )}

          {answer && (
            <div
              style={{
                background: "#0F172A",
                border: "1px solid rgba(255,255,255,0.1)",
                borderRadius: 12,
                padding: 14,
              }}
            >
              {React.createElement(Markdown, { content: answer, isStreaming, onToast })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
