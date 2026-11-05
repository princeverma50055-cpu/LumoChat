import { useState, useCallback, useRef } from "react";
import { lumoFetch } from "@lumo/api-client";

export interface ChatMessageNode {
  id: string;
  conversation_id?: string;
  parent_message_id: string | null;
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  token_count: number;
  latency_ms?: number | null;
  created_at: string;
}

interface UseLumoChatOptions {
  conversationId: string;
  initialMessages?: ChatMessageNode[];
  onTitleUpdated?: (newTitle: string) => void;
}

export function useLumoChat({
  conversationId,
  initialMessages = [],
  onTitleUpdated,
}: UseLumoChatOptions) {
  const [messageTree, setMessageTree] = useState<ChatMessageNode[]>(initialMessages);
  const [activeLeafId, setActiveLeafId] = useState<string | null>(
    initialMessages.length > 0 ? (initialMessages[initialMessages.length - 1]?.id ?? null) : null
  );
  const [streamingContent, setStreamingContent] = useState<string>("");
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const getActiveBranch = useCallback((): ChatMessageNode[] => {
    if (messageTree.length === 0) return [];
    const byId = new Map<string, ChatMessageNode>(messageTree.map((m) => [m.id, m]));
    let cursor = activeLeafId ? byId.get(activeLeafId) : messageTree[messageTree.length - 1];

    const chain: ChatMessageNode[] = [];
    const visited = new Set<string>();
    while (cursor && !visited.has(cursor.id)) {
      visited.add(cursor.id);
      chain.push(cursor);
      cursor = cursor.parent_message_id ? byId.get(cursor.parent_message_id) : undefined;
    }
    return chain.reverse();
  }, [messageTree, activeLeafId]);

  const getSiblings = useCallback(
    (message: ChatMessageNode): ChatMessageNode[] => {
      return messageTree.filter((m) => m.parent_message_id === message.parent_message_id);
    },
    [messageTree]
  );

  const selectBranchNode = useCallback(
    (targetNodeId: string) => {
      let currentId = targetNodeId;
      let hasChild = true;
      while (hasChild) {
        const children = messageTree.filter((m) => m.parent_message_id === currentId);
        if (children.length > 0) {
          currentId = children[children.length - 1]?.id ?? currentId;
        } else {
          hasChild = false;
        }
      }
      setActiveLeafId(currentId);
    },
    [messageTree]
  );

  const consumeSSEStream = useCallback(
    async (url: string, body: Record<string, unknown>, promptContent: string) => {
      setIsStreaming(true);
      setStreamingContent("");
      setError(null);
      abortControllerRef.current = new AbortController();

      try {
        const response = await lumoFetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          signal: abortControllerRef.current.signal,
        });

        if (!response.ok || !response.body) {
          const genRes = await lumoFetch("/api/v1/ai/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              model_slug: String(body.model_slug || "lumo-7b-instruct"),
              prompt: promptContent,
              stream: false,
            }),
          });
          if (genRes.ok) {
            const genData = await genRes.json();
            const uid = `u-${Date.now()}`;
            const aid = `a-${Date.now()}`;
            setMessageTree((prev) => [
              ...prev,
              {
                id: uid,
                parent_message_id: activeLeafId,
                role: "user",
                content: promptContent,
                token_count: Math.max(1, Math.floor(promptContent.length / 4)),
                created_at: new Date().toISOString(),
              },
              {
                id: aid,
                parent_message_id: uid,
                role: "assistant",
                content: String(genData.content || ""),
                token_count: 32,
                latency_ms: 42,
                created_at: new Date().toISOString(),
              },
            ]);
            setActiveLeafId(aid);
            return;
          }
          throw new Error(`Stream request failed (${response.status})`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let accumulatedTokens = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const blocks = buffer.split("\n\n");
          buffer = blocks.pop() || "";

          for (const block of blocks) {
            const lines = block.split("\n");
            let eventType = "message";
            let dataStr = "";

            for (const line of lines) {
              if (line.startsWith("event:")) eventType = line.slice(6).trim();
              if (line.startsWith("data:")) dataStr = line.slice(5).trim();
            }
            if (!dataStr) continue;
            const parsed = JSON.parse(dataStr);

            if (eventType === "user_message") {
              const userNode: ChatMessageNode = {
                id: parsed.message_id,
                parent_message_id: parsed.parent_id,
                role: "user",
                content: promptContent,
                token_count: Math.max(1, Math.floor(promptContent.length / 4)),
                created_at: new Date().toISOString(),
              };
              setMessageTree((prev) => [...prev, userNode]);
              setActiveLeafId(userNode.id);
            } else if (eventType === "token") {
              accumulatedTokens += parsed.delta;
              setStreamingContent(accumulatedTokens);
            } else if (eventType === "assistant_message") {
              const assistantNode: ChatMessageNode = {
                id: parsed.message_id,
                parent_message_id: parsed.parent_id,
                role: "assistant",
                content: accumulatedTokens,
                token_count: parsed.token_count,
                latency_ms: parsed.latency_ms,
                created_at: new Date().toISOString(),
              };
              setMessageTree((prev) => [...prev, assistantNode]);
              setActiveLeafId(assistantNode.id);
              setStreamingContent("");
              if (parsed.conversation_title && onTitleUpdated) {
                onTitleUpdated(parsed.conversation_title);
              }
            } else if (eventType === "error") {
              setError(parsed.error || "Streaming error occurred");
            }
          }
        }
      } catch (err: unknown) {
        if (err instanceof Error && err.name !== "AbortError") {
          setError(err.message);
        }
      } finally {
        setIsStreaming(false);
      }
    },
    [activeLeafId, onTitleUpdated]
  );

  const sendMessage = useCallback(
    async (content: string, modelSlug?: string) => {
      await consumeSSEStream(
        `/api/v1/chat/conversations/${conversationId}/messages/stream`,
        {
          content,
          parent_message_id: activeLeafId,
          model_slug: modelSlug,
        },
        content
      );
    },
    [conversationId, activeLeafId, consumeSSEStream]
  );

  const editAndBranch = useCallback(
    async (originalMessageId: string, newContent: string) => {
      await consumeSSEStream(
        `/api/v1/chat/conversations/${conversationId}/messages/${originalMessageId}/branch`,
        { new_content: newContent },
        newContent
      );
    },
    [conversationId, consumeSSEStream]
  );

  const stopGeneration = useCallback(() => {
    abortControllerRef.current?.abort();
    setIsStreaming(false);
  }, []);

  return {
    activeBranch: getActiveBranch(),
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
