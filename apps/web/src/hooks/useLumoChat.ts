import { useState, useCallback, useRef } from "react";

export interface ChatAttachment {
  id: string; name: string; type: "image" | "file"; mimeType: string;
  sizeBytes: number; dataUrl?: string; textContent?: string;
}

export interface ChatMessageNode {
  id: string; conversation_id: string; parent_message_id: string | null;
  role: "system" | "user" | "assistant" | "tool"; content: string; token_count: number;
  latency_ms?: number | null; created_at: string; attachments?: ChatAttachment[];
  metadata?: Record<string, unknown>;
}

interface UseLumoChatOptions {
  conversationId: string; initialMessages?: ChatMessageNode[]; onTitleUpdated?: (newTitle: string) => void;
}

export function useLumoChat({ conversationId, initialMessages = [], onTitleUpdated }: UseLumoChatOptions) {
  const [messageTree, setMessageTree] = useState<ChatMessageNode[]>(initialMessages);
  const [activeLeafId, setActiveLeafId] = useState<string | null>(
    initialMessages.length ? (initialMessages[initialMessages.length - 1]?.id ?? null) : null
  );
  const [streamingContent, setStreamingContent] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submittedFeedbackIds, setSubmittedFeedbackIds] = useState<Record<string, "helpful" | "not_helpful">>({});
  const abortRef = useRef<AbortController | null>(null);

  const resolveActiveBranch = useCallback((): ChatMessageNode[] => {
    if (!messageTree.length) return [];
    const byId = new Map(messageTree.map((m) => [m.id, m]));
    let cur = activeLeafId ? byId.get(activeLeafId) : messageTree[messageTree.length - 1];
    const chain: ChatMessageNode[] = [], seen = new Set<string>();
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id); chain.push(cur);
      cur = cur.parent_message_id ? byId.get(cur.parent_message_id) : undefined;
    }
    return chain.reverse();
  }, [messageTree, activeLeafId]);

  const getSiblings = useCallback((n: ChatMessageNode) => messageTree.filter((m) => m.parent_message_id === n.parent_message_id), [messageTree]);
  const selectBranchNode = useCallback((id: string) => setActiveLeafId(id), []);

  const sendMessage = useCallback(
    async (content: string, modelSlug = "lumo-pro", thinkingLevel = "fast", attachments: ChatAttachment[] = [], webSearch = false) => {
      const text = content.trim() || (attachments.length ? `Analyze attached ${attachments.map((a) => a.name).join(", ")}` : "");
      if (!text && !attachments.length) return;
      setIsStreaming(true); setStreamingContent(""); setError(null);
      const hist = resolveActiveBranch();
      const uId = `user-${Date.now()}`, tok = (s: string) => Math.max(1, Math.ceil(s.length / 4));
      setMessageTree((p) => [...p, { id: uId, conversation_id: conversationId, parent_message_id: activeLeafId, role: "user", content: text, token_count: tok(text), created_at: new Date().toISOString(), attachments }]);
      setActiveLeafId(uId);
      const ctrl = new AbortController(); abortRef.current = ctrl;
      const t0 = Date.now();
      try {
        const res = await fetch("/api/lumo", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: text, model_slug: modelSlug, thinking_level: thinkingLevel, history: hist.slice(-12).map((m) => ({ role: m.role, content: m.content })), attachments, web_search: webSearch }),
          signal: ctrl.signal,
        });
        const d = await res.json().catch(() => ({}));
        if (!res.ok || !d?.content) {
          setError(d?.detail || `[${d?.status || "MODEL NOT CONFIGURED"}] Model '${modelSlug}' is not configured.`);
          return;
        }
        const reply = String(d.content), aId = `assistant-${Date.now()}`;
        setMessageTree((p) => [...p, { id: aId, conversation_id: conversationId, parent_message_id: uId, role: "assistant", content: reply, token_count: tok(reply), latency_ms: Date.now() - t0, created_at: new Date().toISOString() }]);
        setActiveLeafId(aId);
        if (onTitleUpdated) onTitleUpdated(text.slice(0, 36));
      } catch (e) {
        if ((e as Error)?.name !== "AbortError") setError("MODEL NOT CONFIGURED — Self-hosted AI inference endpoint is unreachable.");
      } finally {
        setIsStreaming(false); setStreamingContent("");
      }
    },
    [conversationId, activeLeafId, onTitleUpdated, resolveActiveBranch]
  );

  const regenerateLastResponse = useCallback(async (m = "lumo-pro", th = "fast") => {
    const u = [...resolveActiveBranch()].reverse().find((x) => x.role === "user");
    if (u) await sendMessage(u.content, m, th, u.attachments || []);
  }, [resolveActiveBranch, sendMessage]);
  const continueGeneration = useCallback(async (m = "lumo-argon-ultra", th = "high") => { await sendMessage("continue", m, th); }, [sendMessage]);
  const submitFeedback = useCallback((id: string, rating: "helpful" | "not_helpful"): boolean => {
    if (submittedFeedbackIds[id]) return false;
    setSubmittedFeedbackIds((p) => ({ ...p, [id]: rating }));
    return true;
  }, [submittedFeedbackIds]);
  const editAndBranch = useCallback(async (_id: string, t: string) => { await sendMessage(t); }, [sendMessage]);
  const stopGeneration = useCallback(() => { abortRef.current?.abort(); setIsStreaming(false); }, []);

  return { activeBranch: resolveActiveBranch(), messageTree, setMessageTree, setActiveLeafId, streamingContent, isStreaming, error, submittedFeedbackIds, sendMessage, regenerateLastResponse, continueGeneration, submitFeedback, editAndBranch, getSiblings, selectBranchNode, stopGeneration };
}
