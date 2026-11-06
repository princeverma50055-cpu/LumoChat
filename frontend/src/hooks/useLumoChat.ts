import { useState, useCallback, useRef } from "react";
import { lumoFetch } from "@lumo/api-client";

export interface ChatMessageNode {
  id: string;
  conversation_id: string;
  parent_message_id: string | null;
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  token_count: number;
  latency_ms?: number | null;
  created_at: string;
  metadata?: Record<string, unknown>;
}

interface UseLumoChatOptions {
  conversationId: string;
  initialMessages?: ChatMessageNode[];
  onTitleUpdated?: (newTitle: string) => void;
}

export function useLumoChat({ conversationId, initialMessages = [], onTitleUpdated }: UseLumoChatOptions) {
  const [messageTree, setMessageTree] = useState<ChatMessageNode[]>(initialMessages);
  const [activeLeafId, setActiveLeafId] = useState<string | null>(
    initialMessages.length > 0 ? (initialMessages[initialMessages.length - 1]?.id ?? null) : null
  );
  const [streamingContent, setStreamingContent] = useState<string>("");
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const resolveActiveBranch = useCallback((): ChatMessageNode[] => {
    if (messageTree.length === 0) return [];
    const byId = new Map(messageTree.map((m) => [m.id, m]));
    let cur = activeLeafId ? byId.get(activeLeafId) : messageTree[messageTree.length - 1];
    const chain: ChatMessageNode[] = [];
    const seen = new Set<string>();
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      chain.push(cur);
      cur = cur.parent_message_id ? byId.get(cur.parent_message_id) : undefined;
    }
    return chain.reverse();
  }, [messageTree, activeLeafId]);

  const getSiblings = useCallback(
    (node: ChatMessageNode) => messageTree.filter((m) => m.parent_message_id === node.parent_message_id),
    [messageTree]
  );

  const selectBranchNode = useCallback((id: string) => setActiveLeafId(id), []);

  const consumeSseStream = useCallback(
    async (response: Response, fallbackParentId: string | null, optimisticUserContent?: string) => {
      if (!response.ok || !response.body) {
        let errDetail = `AI SERVICE UNAVAILABLE (HTTP ${response.status})`;
        try {
          const errJson = await response.json();
          if (errJson?.detail) errDetail = String(errJson.detail);
          else if (errJson?.error?.message) errDetail = String(errJson.error.message);
        } catch {}
        throw new Error(errDetail);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let currentUserMsgId = fallbackParentId;
      let accumulated = "";
      const tempAssistantId = `stream-${Date.now()}`;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let eventType = "message";
          let dataStr = "";
          for (const line of lines) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          let payload: any;
          try {
            payload = JSON.parse(dataStr);
          } catch {
            continue;
          }

          if (eventType === "error") {
            throw new Error(payload?.error || "MODEL NOT CONFIGURED: Self-hosted inference failed.");
          } else if (eventType === "user_message" && optimisticUserContent) {
            currentUserMsgId = String(payload.message_id);
            const uNode: ChatMessageNode = {
              id: currentUserMsgId,
              conversation_id: conversationId,
              parent_message_id: payload.parent_id ?? fallbackParentId,
              role: "user",
              content: optimisticUserContent,
              token_count: Math.max(1, Math.ceil(optimisticUserContent.length / 4)),
              created_at: new Date().toISOString(),
            };
            const aPlaceholder: ChatMessageNode = {
              id: tempAssistantId,
              conversation_id: conversationId,
              parent_message_id: currentUserMsgId,
              role: "assistant",
              content: "",
              token_count: 0,
              created_at: new Date().toISOString(),
            };
            setMessageTree((prev) => [...prev, uNode, aPlaceholder]);
            setActiveLeafId(tempAssistantId);
          } else if (eventType === "token") {
            const delta = String(payload?.delta || "");
            accumulated += delta;
            setStreamingContent(accumulated);
            setMessageTree((prev) =>
              prev.map((m) => (m.id === tempAssistantId ? { ...m, content: accumulated } : m))
            );
          } else if (eventType === "assistant_message") {
            const finalId = String(payload.message_id || tempAssistantId);
            setMessageTree((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      id: finalId,
                      parent_message_id: payload.parent_id ?? currentUserMsgId,
                      content: accumulated,
                      token_count: Number(payload.token_count || 1),
                      latency_ms: Number(payload.latency_ms || 0),
                      metadata: payload.metadata || {},
                    }
                  : m
              )
            );
            setActiveLeafId(finalId);
            if (payload.conversation_title && onTitleUpdated) {
              onTitleUpdated(String(payload.conversation_title));
            }
          }
        }
      }
    },
    [conversationId, onTitleUpdated]
  );

  const sendMessage = useCallback(
    async (content: string, modelSlug: string = "lumo-7b-instruct", _thinkingLevel: string = "fast") => {
      if (!content.trim()) return;
      setIsStreaming(true);
      setStreamingContent("");
      setError(null);
      abortControllerRef.current = new AbortController();

      try {
        const res = await lumoFetch(`/api/v1/chat/conversations/${conversationId}/messages/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
          body: JSON.stringify({
            content: content.trim(),
            parent_message_id: activeLeafId,
            model_slug: modelSlug,
            temperature: 0.7,
            max_tokens: 2048,
          }),
          signal: abortControllerRef.current.signal,
        });
        await consumeSseStream(res, activeLeafId, content.trim());
      } catch (err: any) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "AI SERVICE UNAVAILABLE: Self-hosted inference backend is offline.");
        }
      } finally {
        setIsStreaming(false);
        setStreamingContent("");
      }
    },
    [conversationId, activeLeafId, consumeSseStream]
  );

  const editAndBranch = useCallback(
    async (originalMessageId: string, newContent: string) => {
      if (!newContent.trim()) return;
      setIsStreaming(true);
      setStreamingContent("");
      setError(null);
      abortControllerRef.current = new AbortController();

      try {
        const res = await lumoFetch(
          `/api/v1/chat/conversations/${conversationId}/messages/${originalMessageId}/branch`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
            body: JSON.stringify({ new_content: newContent.trim(), temperature: 0.7 }),
            signal: abortControllerRef.current.signal,
          }
        );
        await consumeSseStream(res, activeLeafId, newContent.trim());
      } catch (err: any) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "AI SERVICE UNAVAILABLE: Could not branch message.");
        }
      } finally {
        setIsStreaming(false);
        setStreamingContent("");
      }
    },
    [conversationId, activeLeafId, consumeSseStream]
  );

  const stopGeneration = useCallback(() => {
    abortControllerRef.current?.abort();
    setIsStreaming(false);
  }, []);

  return {
    activeBranch: resolveActiveBranch(),
    messageTree,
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
  };
}
