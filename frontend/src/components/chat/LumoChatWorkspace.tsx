"use client";

import React, { useState, useEffect, useCallback } from "react";
import { lumoFetch } from "@lumo/api-client";
import { ChatMessageNode, useLumoChat } from "../../hooks/useLumoChat";
import { BranchSelector } from "./BranchSelector";

interface ConversationSummary {
  id: string;
  title: string;
  model_slug: string;
  is_pinned: boolean;
  is_archived: boolean;
  updated_at: string;
}

interface LumoChatWorkspaceProps {
  conversationId?: string;
  initialTitle?: string;
  initialMessages?: ChatMessageNode[];
}

export const LumoChatWorkspace: React.FC<LumoChatWorkspaceProps> = ({
  conversationId: propConversationId,
  initialTitle = "New Chat",
  initialMessages = [],
}) => {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string>(
    propConversationId || "00000000-0000-0000-0000-000000000101"
  );
  const [title, setTitle] = useState(initialTitle);
  const [modelSlug, setModelSlug] = useState("lumo-7b-instruct");
  const [inputPrompt, setInputPrompt] = useState("");
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [shareSlug, setShareSlug] = useState<string | null>(null);

  const {
    activeBranch,
    setMessageTree,
    setActiveLeafId,
    streamingContent,
    isStreaming,
    error,
    sendMessage,
    editAndBranch,
    getSiblings,
    selectBranchNode,
    stopGeneration,
  } = useLumoChat({
    conversationId: activeConvId,
    initialMessages,
    onTitleUpdated: setTitle,
  });

  const loadConversations = useCallback(async () => {
    try {
      const res = await lumoFetch("/api/v1/chat/conversations");
      if (res.ok) {
        const list: ConversationSummary[] = await res.json();
        setConversations(list);
        if (list.length > 0 && !propConversationId) {
          if (list[0]) { setActiveConvId(list[0].id); setTitle(list[0].title); }
        }
      }
    } catch {
      // Offline / unauthenticated fallback
    }
  }, [propConversationId]);

  useEffect(() => {
    void loadConversations();
  }, [loadConversations]);

  const handleCreateConversation = async () => {
    const res = await lumoFetch("/api/v1/chat/conversations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "New Chat", model_slug: modelSlug }),
    });
    if (res.ok) {
      const created: ConversationSummary = await res.json();
      setConversations((prev) => [created, ...prev]);
      setActiveConvId(created.id);
      setTitle(created.title);
      setMessageTree([]);
      setActiveLeafId(null);
      setShareSlug(null);
    }
  };

  const handleSelectConversation = async (conv: ConversationSummary) => {
    setActiveConvId(conv.id);
    setTitle(conv.title);
    setModelSlug(conv.model_slug);
    setShareSlug(null);
    const res = await lumoFetch(`/api/v1/chat/conversations/${conv.id}`);
    if (res.ok) {
      const thread = await res.json();
      const msgs: ChatMessageNode[] = thread.active_branch_messages || [];
      setMessageTree(msgs);
      setActiveLeafId(msgs.length > 0 ? (msgs[msgs.length - 1]?.id ?? null) : null);
    }
  };

  const handleShareConversation = async () => {
    const res = await lumoFetch(`/api/v1/chat/conversations/${activeConvId}/share`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ expires_in_hours: 168 }),
    });
    if (res.ok) {
      const shared = await res.json();
      setShareSlug(shared.share_slug);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputPrompt.trim() || isStreaming) return;
    const text = inputPrompt;
    setInputPrompt("");
    await sendMessage(text, modelSlug);
  };

  const handleConfirmEditBranch = async (msgId: string) => {
    if (!editDraft.trim() || isStreaming) return;
    setEditingMsgId(null);
    await editAndBranch(msgId, editDraft);
  };

  return (
    <div className="grid h-screen grid-cols-12 bg-zinc-950 text-zinc-100">
      {/* Sidebar: Conversations */}
      <aside className="col-span-3 flex flex-col border-r border-zinc-800 p-4">
        <div className="mb-4 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            Conversations
          </span>
          <button
            type="button"
            onClick={() => void handleCreateConversation()}
            className="rounded-lg bg-indigo-600 px-3 py-1 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            + New Chat
          </button>
        </div>
        <ul className="flex-1 space-y-1.5 overflow-y-auto">
          {conversations.map((c) => (
            <li key={c.id}>
              <button
                type="button"
                onClick={() => void handleSelectConversation(c)}
                className={`w-full truncate rounded-lg px-3 py-2 text-left text-xs ${
                  activeConvId === c.id
                    ? "bg-indigo-600/20 font-semibold text-indigo-300"
                    : "text-zinc-400 hover:bg-zinc-900"
                }`}
              >
                {c.title}
              </button>
            </li>
          ))}
        </ul>
      </aside>

      {/* Main Chat Area */}
      <div className="col-span-9 flex flex-col">
        {/* Header Bar */}
        <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-3.5">
          <div>
            <h1 className="text-base font-semibold tracking-tight text-white">{title}</h1>
            <p className="text-xs text-zinc-400">LUMO Self-Hosted AI Workspace</p>
          </div>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => void handleShareConversation()}
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800"
            >
              Share Link
            </button>
            <select
              value={modelSlug}
              onChange={(e) => setModelSlug(e.target.value)}
              className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 focus:outline-none"
            >
              <option value="lumo-7b-instruct">LUMO 7B Instruct (32k)</option>
              <option value="lumo-coder-14b">LUMO Coder 14B (64k)</option>
              <option value="lumo-vision-7b">LUMO Vision 7B</option>
              <option value="lumo-local-llama3">LUMO Local Llama 3 (Fallback)</option>
            </select>
          </div>
        </header>

        {shareSlug && (
          <div className="border-b border-emerald-900 bg-emerald-950/30 px-6 py-2 text-xs text-emerald-300">
            Shared conversation slug created: <code>/share/{shareSlug}</code>
          </div>
        )}

        {/* Message Stream Viewport */}
        <main className="flex-1 space-y-6 overflow-y-auto px-6 py-6">
          {activeBranch.map((msg) => {
            const siblings = getSiblings(msg);
            const isEditing = editingMsgId === msg.id;

            return (
              <div
                key={msg.id}
                className={`mx-auto max-w-3xl rounded-xl border p-4 ${
                  msg.role === "user"
                    ? "border-zinc-800 bg-zinc-900/60"
                    : "border-indigo-950/60 bg-zinc-900/30"
                }`}
              >
                <div className="mb-2 flex items-center justify-between text-xs text-zinc-400">
                  <span className="font-medium uppercase tracking-wider text-zinc-300">
                    {msg.role === "user" ? "You" : "LUMO"}
                  </span>
                  <div className="flex items-center gap-3">
                    <BranchSelector
                      currentMessage={msg}
                      siblings={siblings}
                      onSelectBranch={selectBranchNode}
                    />
                    {msg.role === "user" && !isEditing && (
                      <button
                        type="button"
                        onClick={() => {
                          setEditingMsgId(msg.id);
                          setEditDraft(msg.content);
                        }}
                        className="text-zinc-400 hover:text-white"
                      >
                        Edit &amp; Branch
                      </button>
                    )}
                    {msg.latency_ms && (
                      <span className="font-mono text-[11px] text-zinc-500">
                        {msg.token_count} tok &middot; {msg.latency_ms}ms
                      </span>
                    )}
                  </div>
                </div>

                {isEditing ? (
                  <div className="space-y-2">
                    <textarea
                      value={editDraft}
                      onChange={(e) => setEditDraft(e.target.value)}
                      rows={3}
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 p-2.5 text-sm text-white"
                    />
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => void handleConfirmEditBranch(msg.id)}
                        className="rounded-md bg-indigo-600 px-3 py-1 text-xs font-medium text-white hover:bg-indigo-500"
                      >
                        Save &amp; Fork Branch
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingMsgId(null)}
                        className="rounded-md border border-zinc-700 px-3 py-1 text-xs text-zinc-300"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="whitespace-pre-wrap text-sm leading-relaxed text-zinc-200">
                    {msg.content}
                  </div>
                )}
              </div>
            );
          })}

          {isStreaming && (
            <div className="mx-auto max-w-3xl rounded-xl border border-indigo-900/50 bg-zinc-900/40 p-4">
              <div className="mb-1 text-xs font-medium uppercase tracking-wider text-indigo-400">
                LUMO (Streaming...)
              </div>
              <div className="whitespace-pre-wrap text-sm leading-relaxed text-zinc-100">
                {streamingContent || "Thinking..."}
              </div>
            </div>
          )}

          {error && (
            <div className="mx-auto max-w-3xl rounded-lg border border-red-900 bg-red-950/40 p-3 text-xs text-red-300">
              {error}
            </div>
          )}
        </main>

        {/* Composer Footer */}
        <footer className="border-t border-zinc-800 p-4">
          <form onSubmit={handleSubmit} className="mx-auto flex max-w-3xl items-center gap-3">
            <input
              type="text"
              value={inputPrompt}
              onChange={(e) => setInputPrompt(e.target.value)}
              placeholder="Message LUMO..."
              className="flex-1 rounded-xl border border-zinc-800 bg-zinc-900 px-4 py-3 text-sm text-white placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
            />
            {isStreaming ? (
              <button
                type="button"
                onClick={stopGeneration}
                className="rounded-xl bg-red-600 px-4 py-3 text-xs font-semibold text-white hover:bg-red-500"
              >
                Stop
              </button>
            ) : (
              <button
                type="submit"
                className="rounded-xl bg-indigo-600 px-5 py-3 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                Send
              </button>
            )}
          </form>
        </footer>
      </div>
    </div>
  );
};
