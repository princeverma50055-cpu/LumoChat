"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export type ResponseLengthMode = "short" | "balanced" | "detailed";

export interface ChatAttachment {
  id: string;
  name: string;
  type: "image" | "file";
  mimeType: string;
  sizeBytes: number;
  dataUrl?: string;
  textContent?: string;
}

export interface ChatMessageNode {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  parent_id: string | null;
  created_at: string;
  model_id?: string;
  token_count: number;
  latency_ms?: number;
  attachments?: ChatAttachment[];
}

export interface ChatProject {
  id: string;
  name: string;
  instructions?: string;
  createdAt: string;
}

export interface ChatConversationMeta {
  id: string;
  title: string;
  projectId: string | null;
  pinned: boolean;
  archived: boolean;
  updatedAt: string;
}

export interface SavedPromptItem {
  id: string;
  title: string;
  content: string;
  projectId: string | null;
  createdAt: string;
}

interface FailedRequestSnapshot {
  content: string;
  modelSlug: string;
  thinkingMode: string;
  attachments: ChatAttachment[];
  webSearch: boolean;
  responseLength: ResponseLengthMode;
}

interface StoredWorkspaceState {
  projects: ChatProject[];
  conversations: ChatConversationMeta[];
  nodesByConv: Record<string, ChatMessageNode[]>;
  activeLeafByConv: Record<string, string | null>;
  savedPrompts: SavedPromptItem[];
}

const STORAGE_KEY = "lumo_workspace_state_v2";

function makeId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil((text || "").length / 4));
}

function buildLengthHint(mode: ResponseLengthMode): string {
  if (mode === "short") return "Keep the answer concise and direct.";
  if (mode === "detailed") return "Provide a comprehensive, well-structured, deep explanation.";
  return "";
}

function formatAttachmentsContext(attachments: ChatAttachment[]): string {
  if (!attachments.length) return "";
  const parts: string[] = [];
  for (const att of attachments) {
    if (att.type === "file" && att.textContent) {
      parts.push(`[Attached File: ${att.name}]\n${att.textContent.slice(0, 6000)}`);
    } else if (att.type === "image") {
      parts.push(`[Attached Image: ${att.name} (${att.mimeType})]`);
    }
  }
  return parts.length ? `\n\n${parts.join("\n\n")}` : "";
}

function loadStoredState(defaultConvId: string, initialMessages?: ChatMessageNode[]): StoredWorkspaceState {
  const fallback: StoredWorkspaceState = {
    projects: [],
    conversations: [
      {
        id: defaultConvId,
        title: "New Chat",
        projectId: null,
        pinned: false,
        archived: false,
        updatedAt: new Date().toISOString(),
      },
    ],
    nodesByConv: {
      [defaultConvId]: initialMessages ? [...initialMessages] : [],
    },
    activeLeafByConv: {
      [defaultConvId]:
        initialMessages && initialMessages.length > 0
          ? initialMessages[initialMessages.length - 1].id
          : null,
    },
    savedPrompts: [],
  };

  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<StoredWorkspaceState>;
    const convs = Array.isArray(parsed.conversations) && parsed.conversations.length
      ? parsed.conversations
      : fallback.conversations;
    return {
      projects: Array.isArray(parsed.projects) ? parsed.projects : [],
      conversations: convs,
      nodesByConv: parsed.nodesByConv && typeof parsed.nodesByConv === "object"
        ? parsed.nodesByConv
        : fallback.nodesByConv,
      activeLeafByConv: parsed.activeLeafByConv && typeof parsed.activeLeafByConv === "object"
        ? parsed.activeLeafByConv
        : fallback.activeLeafByConv,
      savedPrompts: Array.isArray(parsed.savedPrompts) ? parsed.savedPrompts : [],
    };
  } catch {
    return fallback;
  }
}

export function useLumoChat(options?: {
  conversationId?: string;
  initialMessages?: ChatMessageNode[];
}) {
  const defaultConvId = options?.conversationId || "00000000-0000-0000-0000-000000000101";

  const [store, setStore] = useState<StoredWorkspaceState>(() =>
    loadStoredState(defaultConvId, options?.initialMessages)
  );
  const [activeConversationId, setActiveConversationId] = useState<string>(defaultConvId);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [streamingContent, setStreamingContent] = useState<string>("");
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [processingStage, setProcessingStage] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [lastFailedRequest, setLastFailedRequest] = useState<FailedRequestSnapshot | null>(null);
  const [submittedFeedbackIds, setSubmittedFeedbackIds] = useState<
    Record<string, "helpful" | "not_helpful">
  >({});

  const abortRef = useRef<AbortController | null>(null);

  // Persist workspace locally so refresh never loses chats/branches/projects
  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
    } catch {
      // Ignore quota errors on large base64 attachments
    }
  }, [store]);

  const currentNodes = useMemo(
    () => store.nodesByConv[activeConversationId] || [],
    [store.nodesByConv, activeConversationId]
  );

  const activeBranch = useMemo<ChatMessageNode[]>(() => {
    if (!currentNodes.length) return [];
    const byId = new Map(currentNodes.map((n) => [n.id, n]));
    let leafId = store.activeLeafByConv[activeConversationId];
    if (!leafId || !byId.has(leafId)) {
      leafId = currentNodes[currentNodes.length - 1].id;
    }
    const chain: ChatMessageNode[] = [];
    const visited = new Set<string>();
    let cursor: string | null | undefined = leafId;
    while (cursor && byId.has(cursor) && !visited.has(cursor)) {
      visited.add(cursor);
      const node = byId.get(cursor)!;
      chain.push(node);
      cursor = node.parent_id;
    }
    return chain.reverse();
  }, [currentNodes, store.activeLeafByConv, activeConversationId]);

  const stopGeneration = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setProcessingStage("");
  }, []);

  const streamAssistantReply = useCallback(
    async (
      convId: string,
      parentUserNode: ChatMessageNode,
      historyBeforeUser: ChatMessageNode[],
      modelSlug: string,
      thinkingMode: string,
      attachments: ChatAttachment[],
      webSearch: boolean,
      responseLength: ResponseLengthMode
    ): Promise<string | null> => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setIsStreaming(true);
      setStreamingContent("");
      setError(null);
      setProcessingStage("Running PII Shield, Memory & Auto-Router…");

      const t0 = performance.now();
      const lengthHint = buildLengthHint(responseLength);
      const attachmentText = formatAttachmentsContext(attachments);
      const activeProj = store.projects.find((p) => p.id === activeProjectId);
      const projectPrefix = activeProj?.instructions
        ? `[Project Instructions: ${activeProj.instructions}]\n\n`
        : "";
      const webHint = webSearch ? "[Web Search Requested] " : "";

      const composedPrompt =
        `${projectPrefix}${webHint}${parentUserNode.content}${attachmentText}` +
        (lengthHint ? `\n\n(${lengthHint})` : "");

      const historyPayload = historyBeforeUser.slice(-16).map((m) => ({
        role: m.role,
        content: m.content,
      }));

      let accumulated = "";
      let resolvedModel = modelSlug;

      try {
        const res = await fetch("/api/lumo/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream",
          },
          body: JSON.stringify({
            prompt: composedPrompt,
            history: historyPayload,
            model_slug: modelSlug,
            thinking_level: thinkingMode,
            auto_route: true,
            firewall_enabled: true,
            memory_enabled: true,
            auto_extract_memory: true,
          }),
          signal: controller.signal,
        });

        if (!res.ok) {
          const errJson = await res.json().catch(() => ({}));
          const detail =
            errJson?.detail ||
            errJson?.error ||
            `Request failed with HTTP ${res.status}. Configure GEMINI_API_KEY, GROQ_API_KEY, or LUMO_INFERENCE_BASE_URL on backend.`;
          setError(String(detail));
          setLastFailedRequest({
            content: parentUserNode.content,
            modelSlug,
            thinkingMode,
            attachments,
            webSearch,
            responseLength,
          });
          return null;
        }

        const contentType = res.headers.get("content-type") || "";
        if (contentType.includes("application/json")) {
          const json = await res.json().catch(() => ({}));
          accumulated = String(json?.content || json?.reply || json?.final_text || "");
          if (json?.error || json?.detail) {
            setError(String(json.detail || json.error));
            return null;
          }
        } else if (res.body) {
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
              const raw = line.slice(5).trim();
              if (!raw || raw === "[DONE]") continue;

              try {
                const parsed = JSON.parse(raw);

                if (currentEvent === "pipeline_firewall") {
                  if (parsed?.blocked) {
                    setError(String(parsed?.reason || "Prompt blocked by Zero-Trust PII Firewall."));
                    return null;
                  }
                  setProcessingStage("PII Shield cleared · Recalling memory…");
                } else if (currentEvent === "pipeline_memory") {
                  const cnt = Number(parsed?.recalled_count || 0);
                  setProcessingStage(
                    cnt > 0
                      ? `Recalled ${cnt} memories · Selecting optimal model…`
                      : "Selecting optimal model…"
                  );
                } else if (currentEvent === "pipeline_routing") {
                  if (parsed?.selected_model) resolvedModel = String(parsed.selected_model);
                  setProcessingStage(`Streaming via ${resolvedModel}…`);
                } else if (currentEvent === "error") {
                  const errMsg = String(parsed?.error || parsed?.detail || parsed?.code || "Model error");
                  setError(errMsg);
                  setLastFailedRequest({
                    content: parentUserNode.content,
                    modelSlug,
                    thinkingMode,
                    attachments,
                    webSearch,
                    responseLength,
                  });
                  return null;
                } else if (currentEvent === "pipeline_complete") {
                  if (parsed?.final_text && !accumulated) {
                    accumulated = String(parsed.final_text);
                    setStreamingContent(accumulated);
                  } else if (parsed?.rehydrated_text) {
                    accumulated = String(parsed.rehydrated_text);
                    setStreamingContent(accumulated);
                  }
                } else {
                  const delta =
                    parsed?.delta ??
                    parsed?.token ??
                    parsed?.content ??
                    parsed?.choices?.[0]?.delta?.content ??
                    "";
                  if (typeof delta === "string" && delta) {
                    accumulated += delta;
                    setStreamingContent(accumulated);
                  }
                }
              } catch {
                // Plain text SSE chunk fallback
                accumulated += raw;
                setStreamingContent(accumulated);
              }
            }
          }
        }

        const finalContent = accumulated.trim();
        if (!finalContent) {
          setError("No response tokens received. Verify your LLM API key on the backend.");
          return null;
        }

        const assistantNode: ChatMessageNode = {
          id: makeId("msg-ai"),
          role: "assistant",
          content: finalContent,
          parent_id: parentUserNode.id,
          created_at: new Date().toISOString(),
          model_id: resolvedModel,
          token_count: estimateTokens(finalContent),
          latency_ms: Math.round(performance.now() - t0),
        };

        setStore((prev) => ({
          ...prev,
          nodesByConv: {
            ...prev.nodesByConv,
            [convId]: [...(prev.nodesByConv[convId] || []), assistantNode],
          },
          activeLeafByConv: {
            ...prev.activeLeafByConv,
            [convId]: assistantNode.id,
          },
          conversations: prev.conversations.map((c) =>
            c.id === convId ? { ...c, updatedAt: new Date().toISOString() } : c
          ),
        }));

        setLastFailedRequest(null);
        return finalContent;
      } catch (err) {
        if ((err as Error)?.name === "AbortError") {
          if (accumulated.trim()) {
            const partialNode: ChatMessageNode = {
              id: makeId("msg-ai"),
              role: "assistant",
              content: accumulated.trim(),
              parent_id: parentUserNode.id,
              created_at: new Date().toISOString(),
              model_id: resolvedModel,
              token_count: estimateTokens(accumulated),
              latency_ms: Math.round(performance.now() - t0),
            };
            setStore((prev) => ({
              ...prev,
              nodesByConv: {
                ...prev.nodesByConv,
                [convId]: [...(prev.nodesByConv[convId] || []), partialNode],
              },
              activeLeafByConv: {
                ...prev.activeLeafByConv,
                [convId]: partialNode.id,
              },
            }));
          }
          return null;
        }
        setError((err as Error)?.message || "Connection to LUMO backend failed.");
        setLastFailedRequest({
          content: parentUserNode.content,
          modelSlug,
          thinkingMode,
          attachments,
          webSearch,
          responseLength,
        });
        return null;
      } finally {
        setIsStreaming(false);
        setStreamingContent("");
        setProcessingStage("");
        abortRef.current = null;
      }
    },
    [activeProjectId, store.projects]
  );

  const sendMessage = useCallback(
    async (
      content: string,
      modelSlug: string,
      thinkingMode: string,
      attachments: ChatAttachment[] = [],
      webSearch = false,
      responseLength: ResponseLengthMode = "balanced"
    ): Promise<string | null> => {
      const trimmed = content.trim();
      if (!trimmed && !attachments.length) return null;

      const parentId = activeBranch.length > 0 ? activeBranch[activeBranch.length - 1].id : null;
      const userNode: ChatMessageNode = {
        id: makeId("msg-usr"),
        role: "user",
        content: trimmed || `[Attached ${attachments.length} file(s)]`,
        parent_id: parentId,
        created_at: new Date().toISOString(),
        token_count: estimateTokens(trimmed),
        attachments: attachments.length ? attachments : undefined,
      };

      const convId = activeConversationId;
      const nextTitle = trimmed.slice(0, 46) || "New Chat";

      setStore((prev) => ({
        ...prev,
        nodesByConv: {
          ...prev.nodesByConv,
          [convId]: [...(prev.nodesByConv[convId] || []), userNode],
        },
        activeLeafByConv: {
          ...prev.activeLeafByConv,
          [convId]: userNode.id,
        },
        conversations: prev.conversations.map((c) =>
          c.id === convId
            ? {
                ...c,
                title: c.title === "New Chat" ? nextTitle : c.title,
                updatedAt: new Date().toISOString(),
              }
            : c
        ),
      }));

      return streamAssistantReply(
        convId,
        userNode,
        activeBranch,
        modelSlug,
        thinkingMode,
        attachments,
        webSearch,
        responseLength
      );
    },
    [activeBranch, activeConversationId, streamAssistantReply]
  );

  const regenerateLastResponse = useCallback(
    async (
      modelSlug: string,
      thinkingMode: string,
      responseLength: ResponseLengthMode = "balanced"
    ): Promise<string | null> => {
      const lastUserIdx = [...activeBranch].reverse().findIndex((m) => m.role === "user");
      if (lastUserIdx < 0) return null;
      const actualIdx = activeBranch.length - 1 - lastUserIdx;
      const userNode = activeBranch[actualIdx];
      const historyBefore = activeBranch.slice(0, actualIdx);
      return streamAssistantReply(
        activeConversationId,
        userNode,
        historyBefore,
        modelSlug,
        thinkingMode,
        userNode.attachments || [],
        false,
        responseLength
      );
    },
    [activeBranch, activeConversationId, streamAssistantReply]
  );

  const continueGeneration = useCallback(
    async (
      modelSlug: string,
      thinkingMode: string,
      responseLength: ResponseLengthMode = "balanced"
    ): Promise<string | null> => {
      return sendMessage(
        "Continue directly from where you stopped without repeating previous text.",
        modelSlug,
        thinkingMode,
        [],
        false,
        responseLength
      );
    },
    [sendMessage]
  );

  const retryLastFailed = useCallback(async (): Promise<string | null> => {
    if (!lastFailedRequest) return null;
    const req = lastFailedRequest;
    setLastFailedRequest(null);
    return sendMessage(
      req.content,
      req.modelSlug,
      req.thinkingMode,
      req.attachments,
      req.webSearch,
      req.responseLength
    );
  }, [lastFailedRequest, sendMessage]);

  const editAndBranch = useCallback(
    async (
      messageId: string,
      newContent: string,
      modelSlug: string,
      thinkingMode: string,
      responseLength: ResponseLengthMode = "balanced"
    ): Promise<string | null> => {
      const targetIdx = activeBranch.findIndex((m) => m.id === messageId);
      if (targetIdx < 0) return null;
      const original = activeBranch[targetIdx];
      const historyBefore = activeBranch.slice(0, targetIdx);

      const forkedUserNode: ChatMessageNode = {
        id: makeId("msg-usr"),
        role: "user",
        content: newContent,
        parent_id: original.parent_id,
        created_at: new Date().toISOString(),
        token_count: estimateTokens(newContent),
        attachments: original.attachments,
      };

      const convId = activeConversationId;
      setStore((prev) => ({
        ...prev,
        nodesByConv: {
          ...prev.nodesByConv,
          [convId]: [...(prev.nodesByConv[convId] || []), forkedUserNode],
        },
        activeLeafByConv: {
          ...prev.activeLeafByConv,
          [convId]: forkedUserNode.id,
        },
      }));

      return streamAssistantReply(
        convId,
        forkedUserNode,
        historyBefore,
        modelSlug,
        thinkingMode,
        original.attachments || [],
        false,
        responseLength
      );
    },
    [activeBranch, activeConversationId, streamAssistantReply]
  );

  const getSiblings = useCallback(
    (msg: ChatMessageNode): ChatMessageNode[] => {
      return currentNodes.filter(
        (n) => n.parent_id === msg.parent_id && n.role === msg.role
      );
    },
    [currentNodes]
  );

  const selectBranchNode = useCallback(
    (nodeId: string) => {
      // Walk down to the newest leaf descendant of `nodeId`
      let current = nodeId;
      for (let depth = 0; depth < 200; depth++) {
        const children = currentNodes.filter((n) => n.parent_id === current);
        if (!children.length) break;
        current = children[children.length - 1].id;
      }
      setStore((prev) => ({
        ...prev,
        activeLeafByConv: {
          ...prev.activeLeafByConv,
          [activeConversationId]: current,
        },
      }));
    },
    [currentNodes, activeConversationId]
  );

  const submitFeedback = useCallback((messageId: string, rating: "helpful" | "not_helpful") => {
    setSubmittedFeedbackIds((prev) => ({ ...prev, [messageId]: rating }));
  }, []);

  const createNewConversation = useCallback((projectId: string | null = null): string => {
    const id = makeId("conv");
    const meta: ChatConversationMeta = {
      id,
      title: "New Chat",
      projectId,
      pinned: false,
      archived: false,
      updatedAt: new Date().toISOString(),
    };
    setStore((prev) => ({
      ...prev,
      conversations: [meta, ...prev.conversations],
      nodesByConv: { ...prev.nodesByConv, [id]: [] },
      activeLeafByConv: { ...prev.activeLeafByConv, [id]: null },
    }));
    setActiveConversationId(id);
    setError(null);
    return id;
  }, []);

  const selectConversation = useCallback((id: string) => {
    setActiveConversationId(id);
    setError(null);
  }, []);

  const togglePinConversation = useCallback((id: string) => {
    setStore((prev) => ({
      ...prev,
      conversations: prev.conversations.map((c) =>
        c.id === id ? { ...c, pinned: !c.pinned } : c
      ),
    }));
  }, []);

  const toggleArchiveConversation = useCallback((id: string) => {
    setStore((prev) => ({
      ...prev,
      conversations: prev.conversations.map((c) =>
        c.id === id ? { ...c, archived: !c.archived } : c
      ),
    }));
  }, []);

  const createProject = useCallback(
    (name: string, instructions?: string): ChatProject | null => {
      const clean = name.trim();
      if (!clean) return null;
      const proj: ChatProject = {
        id: makeId("proj"),
        name: clean,
        instructions: instructions?.trim() || undefined,
        createdAt: new Date().toISOString(),
      };
      setStore((prev) => ({ ...prev, projects: [proj, ...prev.projects] }));
      return proj;
    },
    []
  );

  const renameProject = useCallback((id: string, newName: string) => {
    const clean = newName.trim();
    if (!clean) return;
    setStore((prev) => ({
      ...prev,
      projects: prev.projects.map((p) => (p.id === id ? { ...p, name: clean } : p)),
    }));
  }, []);

  const deleteProject = useCallback((id: string) => {
    setStore((prev) => ({
      ...prev,
      projects: prev.projects.filter((p) => p.id !== id),
      conversations: prev.conversations.map((c) =>
        c.projectId === id ? { ...c, projectId: null } : c
      ),
    }));
    setActiveProjectId((cur) => (cur === id ? null : cur));
  }, []);

  const savePrompt = useCallback(
    (title: string, content: string, projectId: string | null = null) => {
      const item: SavedPromptItem = {
        id: makeId("sp"),
        title: title.trim() || "Saved Prompt",
        content,
        projectId,
        createdAt: new Date().toISOString(),
      };
      setStore((prev) => ({ ...prev, savedPrompts: [item, ...prev.savedPrompts] }));
    },
    []
  );

  const saveResponse = useCallback(
    (title: string, content: string, _modelSlug: string, projectId: string | null = null) => {
      savePrompt(`[Saved Reply] ${title}`, content, projectId);
    },
    [savePrompt]
  );

  return {
    activeBranch,
    activeConversationId,
    streamingContent,
    isStreaming,
    processingStage,
    error,
    lastFailedRequest,
    submittedFeedbackIds,
    sendMessage,
    regenerateLastResponse,
    continueGeneration,
    retryLastFailed,
    submitFeedback,
    editAndBranch,
    getSiblings,
    selectBranchNode,
    stopGeneration,
    projects: store.projects,
    conversations: store.conversations,
    activeProjectId,
    setActiveProjectId,
    savedPrompts: store.savedPrompts,
    createNewConversation,
    selectConversation,
    togglePinConversation,
    toggleArchiveConversation,
    createProject,
    renameProject,
    deleteProject,
    savePrompt,
    saveResponse,
  };
}
