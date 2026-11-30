"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Markdown } from "./Markdown";

interface SiblingInfo {
  index: number;
  total: number;
  sibling_ids: string[];
}

interface BranchNodeItem {
  id: string;
  parent_id: string | null;
  role: "system" | "user" | "assistant";
  content: string;
  model_slug: string;
  branch_label: string;
  children_ids: string[];
  sibling_info?: SiblingInfo;
}

interface TreeSummary {
  id: string;
  title: string;
  active_leaf_id: string;
  node_count: number;
  branch_count: number;
}

interface LeafSummary {
  leaf_id: string;
  branch_label: string;
  preview: string;
  role: string;
}

interface TreeViewPayload {
  tree: TreeSummary;
  active_path: BranchNodeItem[];
  all_nodes: BranchNodeItem[];
  leaves: LeafSummary[];
  mermaid: string;
}

export interface ChatBranchingPanelProps {
  userId?: string;
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const ChatBranchingPanel: React.FC<ChatBranchingPanelProps> = ({
  userId = "default",
  modelSlug = "lumo-pro",
  onClose,
  onToast,
}) => {
  const [trees, setTrees] = useState<TreeSummary[]>([]);
  const [activeView, setActiveView] = useState<TreeViewPayload | null>(null);
  const [newTitle, setNewTitle] = useState("");
  const [messageInput, setMessageInput] = useState("");
  const [forkTargetId, setForkTargetId] = useState<string | null>(null);
  const [streamingText, setStreamingText] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [compareLeafA, setCompareLeafA] = useState("");
  const [compareLeafB, setCompareLeafB] = useState("");
  const [compareResult, setCompareResult] = useState<{
    branch_a_messages: BranchNodeItem[];
    branch_b_messages: BranchNodeItem[];
  } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const loadTreeView = useCallback(async (treeId: string) => {
    const res = await fetch("/api/lumo/branches?tree_id=" + encodeURIComponent(treeId));
    const data = await res.json().catch(() => null);
    if (res.ok && data?.tree) {
      setActiveView(data as TreeViewPayload);
      if (Array.isArray(data.leaves) && data.leaves.length >= 2) {
        setCompareLeafA((prev) => prev || data.leaves[0].leaf_id);
        setCompareLeafB((prev) => prev || data.leaves[1].leaf_id);
      }
    }
  }, []);

  const loadTrees = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/branches?user_id=" + encodeURIComponent(userId));
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        const list: TreeSummary[] = Array.isArray(data.trees) ? data.trees : [];
        setTrees(list);
        if (!activeView && list.length > 0) {
          await loadTreeView(list[0].id);
        }
      }
    } catch (err) {
      setErrorMsg((err as Error)?.message || "Branching service unreachable.");
    }
  }, [userId, activeView, loadTreeView]);

  useEffect(() => {
    loadTrees();
  }, [loadTrees]);

  const createTree = async () => {
    setErrorMsg(null);
    const res = await fetch("/api/lumo/branches", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "create",
        user_id: userId,
        title: newTitle.trim() || "Branched Chat " + (trees.length + 1),
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok && data?.view) {
      setNewTitle("");
      setActiveView(data.view);
      setCompareResult(null);
      await loadTrees();
      if (onToast) onToast("New conversation tree created!");
    } else {
      setErrorMsg(data?.detail || "Could not create conversation tree.");
    }
  };

  const switchBranch = async (targetNodeId: string) => {
    if (!activeView) return;
    const res = await fetch("/api/lumo/branches", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "switch",
        tree_id: activeView.tree.id,
        target_node_id: targetNodeId,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok && data?.view) {
      setActiveView(data.view);
    }
  };

  const sendMessage = async () => {
    if (!activeView || !messageInput.trim() || isStreaming) return;
    setIsStreaming(true);
    setErrorMsg(null);
    setStreamingText("");

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/branches", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          action: "stream",
          tree_id: activeView.tree.id,
          parent_node_id: activeView.tree.active_leaf_id,
          content: messageInput.trim(),
          model_slug: modelSlug,
          fork_of_node_id: forkTargetId,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(errData?.detail || "Branch stream failed.");
        setIsStreaming(false);
        return;
      }

      setMessageInput("");
      setForkTargetId(null);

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
            if (currentEvent === "token" && typeof payload.delta === "string") {
              setStreamingText((prev) => prev + payload.delta);
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Branch error.");
            }
          } catch {}
        }
      }
      await loadTreeView(activeView.tree.id);
      await loadTrees();
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsStreaming(false);
      setStreamingText("");
      abortRef.current = null;
    }
  };

  const runCompare = async () => {
    if (!activeView || !compareLeafA || !compareLeafB) return;
    const res = await fetch("/api/lumo/branches", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "compare",
        tree_id: activeView.tree.id,
        leaf_a_id: compareLeafA,
        leaf_b_id: compareLeafB,
      }),
    });
    const data = await res.json().catch(() => null);
    if (res.ok && data) {
      setCompareResult({
        branch_a_messages: data.branch_a_messages || [],
        branch_b_messages: data.branch_b_messages || [],
      });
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
            LUMO Chat Branching (Tree View & Parallel Timelines)
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Fork any message without deleting history · Navigate sibling branches · Compare timelines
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

      {/* Create / Select Tree */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        <input
          type="text"
          value={newTitle}
          onChange={(e) => setNewTitle(e.target.value)}
          placeholder="New Conversation Tree Title..."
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
        <button
          type="button"
          onClick={createTree}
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
          + New Tree
        </button>
      </div>

      {trees.length > 0 && (
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {trees.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => loadTreeView(t.id)}
              style={{
                padding: "5px 10px",
                borderRadius: 999,
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
                background: activeView?.tree.id === t.id ? "#F97316" : "rgba(255,255,255,0.06)",
                color: activeView?.tree.id === t.id ? "#0B1120" : "#CBD5E1",
                border: "1px solid rgba(255,255,255,0.12)",
              }}
            >
              🌳 {t.title} ({t.branch_count} branches · {t.node_count} nodes)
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

      {activeView && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Active Linear Thread with Sibling Branch Switchers */}
          <div
            style={{
              background: "#0F172A",
              border: "1px solid rgba(255,255,255,0.1)",
              borderRadius: 12,
              padding: 12,
              display: "flex",
              flexDirection: "column",
              gap: 10,
              maxHeight: 360,
              overflowY: "auto",
            }}
          >
            {activeView.active_path
              .filter((n) => n.role !== "system")
              .map((node) => {
                const sib = node.sibling_info;
                const hasSiblings = sib && sib.total > 1;
                return (
                  <div
                    key={node.id}
                    style={{
                      background:
                        node.role === "user"
                          ? "rgba(249, 115, 22, 0.1)"
                          : "rgba(255,255,255,0.04)",
                      border: "1px solid rgba(255,255,255,0.1)",
                      borderRadius: 10,
                      padding: 10,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        marginBottom: 6,
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <span style={{ fontSize: 11, fontWeight: 700, color: "#F97316" }}>
                        {node.role.toUpperCase()} · [{node.branch_label}]
                      </span>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        {hasSiblings && sib && (
                          <span style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11 }}>
                            <button
                              type="button"
                              disabled={sib.index === 0}
                              onClick={() => switchBranch(sib.sibling_ids[sib.index - 1])}
                              style={{ cursor: "pointer", padding: "1px 6px", borderRadius: 4 }}
                            >
                              ◀
                            </button>
                            <span>
                              {sib.index + 1} / {sib.total}
                            </span>
                            <button
                              type="button"
                              disabled={sib.index >= sib.total - 1}
                              onClick={() => switchBranch(sib.sibling_ids[sib.index + 1])}
                              style={{ cursor: "pointer", padding: "1px 6px", borderRadius: 4 }}
                            >
                              ▶
                            </button>
                          </span>
                        )}
                        {node.role === "user" && (
                          <button
                            type="button"
                            onClick={() => {
                              setForkTargetId(node.id);
                              setMessageInput(node.content);
                            }}
                            style={{
                              background: "rgba(249, 115, 22, 0.16)",
                              border: "1px solid rgba(249, 115, 22, 0.35)",
                              color: "#FDBA74",
                              borderRadius: 6,
                              padding: "2px 8px",
                              fontSize: 11,
                              cursor: "pointer",
                            }}
                          >
                            Fork & Edit
                          </button>
                        )}
                      </div>
                    </div>
                    {React.createElement(Markdown, { content: node.content, onToast })}
                  </div>
                );
              })}

            {streamingText && (
              <div
                style={{
                  background: "rgba(255,255,255,0.04)",
                  border: "1px solid rgba(249, 115, 22, 0.3)",
                  borderRadius: 10,
                  padding: 10,
                }}
              >
                {React.createElement(Markdown, {
                  content: streamingText,
                  isStreaming: true,
                  onToast,
                })}
              </div>
            )}
          </div>

          {/* Composer */}
          {forkTargetId && (
            <div style={{ fontSize: 12, color: "#FDBA74", display: "flex", justifyContent: "space-between" }}>
              <span>Forking from node {forkTargetId} (original branch will be preserved)</span>
              <button
                type="button"
                onClick={() => {
                  setForkTargetId(null);
                  setMessageInput("");
                }}
                style={{ background: "none", border: "none", color: "#FCA5A5", cursor: "pointer" }}
              >
                Cancel Fork
              </button>
            </div>
          )}
          <div style={{ display: "flex", gap: 8 }}>
            <input
              type="text"
              value={messageInput}
              onChange={(e) => setMessageInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !isStreaming) sendMessage();
              }}
              placeholder={forkTargetId ? "Edit prompt to create a new parallel branch..." : "Send message on active branch..."}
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
                  : sendMessage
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
              {isStreaming ? "Stop" : forkTargetId ? "Create Fork" : "Send"}
            </button>
          </div>

          {/* Side-by-Side Branch Diff Comparator */}
          {activeView.leaves.length >= 2 && (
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
              <div style={{ fontSize: 12, fontWeight: 700, color: "#94A3B8" }}>
                COMPARE PARALLEL BRANCHES (LCA DIFF)
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <select
                  value={compareLeafA}
                  onChange={(e) => setCompareLeafA(e.target.value)}
                  style={{ background: "#111827", color: "#F8FAFC", borderRadius: 6, padding: "6px 8px", fontSize: 12 }}
                >
                  {activeView.leaves.map((l) => (
                    <option key={l.leaf_id} value={l.leaf_id}>
                      Branch A: {l.branch_label} ({l.preview.slice(0, 28)})
                    </option>
                  ))}
                </select>
                <select
                  value={compareLeafB}
                  onChange={(e) => setCompareLeafB(e.target.value)}
                  style={{ background: "#111827", color: "#F8FAFC", borderRadius: 6, padding: "6px 8px", fontSize: 12 }}
                >
                  {activeView.leaves.map((l) => (
                    <option key={l.leaf_id} value={l.leaf_id}>
                      Branch B: {l.branch_label} ({l.preview.slice(0, 28)})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={runCompare}
                  style={{
                    background: "rgba(249, 115, 22, 0.16)",
                    border: "1px solid rgba(249, 115, 22, 0.35)",
                    color: "#FDBA74",
                    borderRadius: 6,
                    padding: "6px 12px",
                    fontSize: 12,
                    fontWeight: 600,
                    cursor: "pointer",
                  }}
                >
                  Compare
                </button>
              </div>
              {compareResult && (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, fontSize: 12 }}>
                  <div style={{ background: "#0F172A", padding: 8, borderRadius: 8 }}>
                    <strong style={{ color: "#F97316" }}>Branch A Divergence</strong>
                    {compareResult.branch_a_messages.map((m) => (
                      <div key={m.id} style={{ marginTop: 4 }}>
                        <strong>{m.role}:</strong> {m.content}
                      </div>
                    ))}
                  </div>
                  <div style={{ background: "#0F172A", padding: 8, borderRadius: 8 }}>
                    <strong style={{ color: "#38BDF8" }}>Branch B Divergence</strong>
                    {compareResult.branch_b_messages.map((m) => (
                      <div key={m.id} style={{ marginTop: 4 }}>
                        <strong>{m.role}:</strong> {m.content}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
