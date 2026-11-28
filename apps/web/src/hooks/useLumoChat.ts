"use client";

import { useState, useCallback, useRef, useEffect } from "react";

export type ResponseLengthMode = "short" | "balanced" | "detailed";

export interface ChatAttachment {
  id: string;
  name: string;
  type: "image" | "file";
  mimeType: string;
  sizeBytes: number;
  dataUrl?: string;
  textContent?: string;
  uploadProgress?: number;
  error?: string;
}

export interface ChatMessageNode {
  id: string;
  conversation_id: string;
  parent_message_id: string | null;
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  token_count: number;
  latency_ms?: number | null;
  created_at: string;
  attachments?: ChatAttachment[];
  model_id?: string;
  thinking_level?: string;
  metadata?: Record<string, unknown>;
}

export interface LumoProject {
  id: string;
  name: string;
  instructions: string;
  createdAt: string;
  updatedAt: string;
}

export interface LumoConversationSummary {
  id: string;
  title: string;
  projectId: string | null;
  pinned: boolean;
  archived: boolean;
  updatedAt: string;
  messages: ChatMessageNode[];
  activeLeafId: string | null;
}

export interface SavedPromptItem {
  id: string;
  title: string;
  content: string;
  projectId: string | null;
  createdAt: string;
}

export interface SavedResponseItem {
  id: string;
  title: string;
  content: string;
  modelId: string;
  projectId: string | null;
  createdAt: string;
}

interface UseLumoChatOptions {
  conversationId: string;
  initialMessages?: ChatMessageNode[];
  onTitleUpdated?: (newTitle: string) => void;
}

const STORAGE_KEYS = {
  PROJECTS: "lumo_projects_v2",
  CONVERSATIONS: "lumo_conversations_v2",
  SAVED_PROMPTS: "lumo_saved_prompts_v2",
  SAVED_RESPONSES: "lumo_saved_responses_v2",
};

function makeId(prefix: string): string {
  return prefix + "-" + Date.now() + "-" + Math.random().toString(36).slice(2, 6);
}

function safeReadStorage<T>(key: string, fallback: T): T {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function safeWriteStorage<T>(key: string, value: T): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota errors safely
  }
}

export function useLumoChat({
  conversationId,
  initialMessages,
  onTitleUpdated,
}: UseLumoChatOptions) {
  const initialMsgsRef = useRef<ChatMessageNode[]>(initialMessages ?? []);
  const hasHydratedRef = useRef(false);

  const [activeConversationId, setActiveConversationId] = useState<string>(conversationId);
  const [messageTree, setMessageTree] = useState<ChatMessageNode[]>(initialMsgsRef.current);
  const [activeLeafId, setActiveLeafId] = useState<string | null>(
    initialMsgsRef.current.length
      ? (initialMsgsRef.current[initialMsgsRef.current.length - 1]?.id ?? null)
      : null
  );

  const [streamingContent, setStreamingContent] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [processingStage, setProcessingStage] = useState<string>("Connecting to LUMO...");
  const [error, setError] = useState<string | null>(null);
  const [lastFailedRequest, setLastFailedRequest] = useState<{
    content: string;
    modelSlug: string;
    thinkingLevel: string;
    attachments: ChatAttachment[];
    webSearch: boolean;
    responseLength: ResponseLengthMode;
  } | null>(null);

  const [submittedFeedbackIds, setSubmittedFeedbackIds] = useState<
    Record<string, "helpful" | "not_helpful">
  >({});

  const [projects, setProjects] = useState<LumoProject[]>([]);
  const [conversations, setConversations] = useState<LumoConversationSummary[]>([]);
  const [savedPrompts, setSavedPrompts] = useState<SavedPromptItem[]>([]);
  const [savedResponses, setSavedResponses] = useState<SavedResponseItem[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [isLoadingWorkspace, setIsLoadingWorkspace] = useState(true);

  const abortRef = useRef<AbortController | null>(null);

  // Hydrate workspace ONCE on mount — prevents re-renders from wiping active messages
  useEffect(() => {
    if (hasHydratedRef.current) return;
    hasHydratedRef.current = true;

    const storedProjects = safeReadStorage<LumoProject[]>(STORAGE_KEYS.PROJECTS, []);
    const storedConvs = safeReadStorage<LumoConversationSummary[]>(STORAGE_KEYS.CONVERSATIONS, []);
    const storedPrompts = safeReadStorage<SavedPromptItem[]>(STORAGE_KEYS.SAVED_PROMPTS, []);
    const storedResponses = safeReadStorage<SavedResponseItem[]>(STORAGE_KEYS.SAVED_RESPONSES, []);

    setProjects(storedProjects);
    setSavedPrompts(storedPrompts);
    setSavedResponses(storedResponses);

    if (storedConvs.length > 0) {
      setConversations(storedConvs);
      const existing = storedConvs.find((c) => c.id === conversationId);
      if (existing && initialMsgsRef.current.length === 0) {
        setMessageTree(existing.messages);
        setActiveLeafId(existing.activeLeafId);
        setActiveProjectId(existing.projectId);
      }
    } else {
      const starter: LumoConversationSummary = {
        id: conversationId,
        title: "New Chat",
        projectId: null,
        pinned: false,
        archived: false,
        updatedAt: new Date().toISOString(),
        messages: initialMsgsRef.current,
        activeLeafId: initialMsgsRef.current.length
          ? (initialMsgsRef.current[initialMsgsRef.current.length - 1]?.id ?? null)
          : null,
      };
      setConversations([starter]);
      safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, [starter]);
    }
    setIsLoadingWorkspace(false);
  }, [conversationId]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  // Persist current conversation messages whenever tree updates
  useEffect(() => {
    if (isLoadingWorkspace) return;
    setConversations((prev) => {
      const now = new Date().toISOString();
      const idx = prev.findIndex((c) => c.id === activeConversationId);
      let updated: LumoConversationSummary[];
      if (idx >= 0) {
        updated = prev.map((c) =>
          c.id === activeConversationId
            ? { ...c, messages: messageTree, activeLeafId, updatedAt: now }
            : c
        );
      } else {
        updated = [
          {
            id: activeConversationId,
            title: "New Chat",
            projectId: activeProjectId,
            pinned: false,
            archived: false,
            updatedAt: now,
            messages: messageTree,
            activeLeafId,
          },
          ...prev,
        ];
      }
      safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, updated);
      return updated;
    });
  }, [messageTree, activeLeafId, activeConversationId, activeProjectId, isLoadingWorkspace]);

  const resolveActiveBranch = useCallback((): ChatMessageNode[] => {
    if (!messageTree.length) return [];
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
    (n: ChatMessageNode) =>
      messageTree.filter((m) => m.parent_message_id === n.parent_message_id),
    [messageTree]
  );

  const selectBranchNode = useCallback((id: string) => setActiveLeafId(id), []);

  const estimateTokens = (s: string) => Math.max(1, Math.ceil(s.length / 4));

  const sendMessage = useCallback(
    async (
      content: string,
      modelSlug = "lumo-pro",
      thinkingLevel = "balanced",
      attachments: ChatAttachment[] = [],
      webSearch = false,
      responseLength: ResponseLengthMode = "balanced",
      overrideParentId?: string | null
    ): Promise<string | null> => {
      const text =
        content.trim() ||
        (attachments.length
          ? "Analyze attached " + attachments.map((a) => a.name).join(", ")
          : "");
      if (!text && !attachments.length) return null;

      setIsStreaming(true);
      setStreamingContent("");
      setProcessingStage("Thinking...");
      setError(null);
      setLastFailedRequest(null);

      const hist = resolveActiveBranch();
      const parentForUser = overrideParentId !== undefined ? overrideParentId : activeLeafId;
      const uId = makeId("user");

      const userNode: ChatMessageNode = {
        id: uId,
        conversation_id: activeConversationId,
        parent_message_id: parentForUser,
        role: "user",
        content: text,
        token_count: estimateTokens(text),
        created_at: new Date().toISOString(),
        attachments,
        model_id: modelSlug,
        thinking_level: thinkingLevel,
      };

      setMessageTree((p) => [...p, userNode]);
      setActiveLeafId(uId);

      if (hist.length === 0) {
        const autoTitle = text.slice(0, 42) + (text.length > 42 ? "…" : "");
        setConversations((prev) => {
          const next = prev.map((c) =>
            c.id === activeConversationId ? { ...c, title: autoTitle } : c
          );
          safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next);
          return next;
        });
        if (onTitleUpdated) onTitleUpdated(autoTitle);
      }

      const activeProject = projects.find((p) => p.id === activeProjectId);
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const t0 = Date.now();

      try {
        setProcessingStage(webSearch ? "Searching web..." : "Generating response...");

        const res = await fetch("/api/lumo", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: text,
            model_slug: modelSlug,
            thinking_level: thinkingLevel,
            response_length: responseLength,
            project_instructions: activeProject?.instructions || undefined,
            history: hist.slice(-12).map((m) => ({ role: m.role, content: m.content })),
            attachments,
            web_search: webSearch,
            stream: false,
          }),
          signal: ctrl.signal,
        });

        const contentType = res.headers.get("content-type") || "";

        if (
          res.ok &&
          (contentType.includes("text/event-stream") || contentType.includes("text/plain"))
        ) {
          const reader = res.body?.getReader();
          if (!reader) throw new Error("Stream reader unavailable");
          const decoder = new TextDecoder();
          let accumulated = "";

          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            const chunk = decoder.decode(value, { stream: true });

            if (contentType.includes("text/event-stream")) {
              const lines = chunk.split("\n");
              for (const line of lines) {
                if (!line.startsWith("data:")) continue;
                const payload = line.slice(5).trim();
                if (!payload || payload === "[DONE]") continue;
                try {
                  const parsed = JSON.parse(payload);
                  const delta =
                    parsed?.choices?.[0]?.delta?.content ??
                    parsed?.delta ??
                    parsed?.content ??
                    "";
                  if (delta) {
                    accumulated += delta;
                    setStreamingContent(accumulated);
                  }
                } catch {
                  accumulated += payload;
                  setStreamingContent(accumulated);
                }
              }
            } else {
              accumulated += chunk;
              setStreamingContent(accumulated);
            }
          }

          if (!accumulated.trim()) {
            setError("Empty response received from LUMO.");
            setLastFailedRequest({
              content: text,
              modelSlug,
              thinkingLevel,
              attachments,
              webSearch,
              responseLength,
            });
            return null;
          }

          const aId = makeId("assistant");
          setMessageTree((p) => [
            ...p,
            {
              id: aId,
              conversation_id: activeConversationId,
              parent_message_id: uId,
              role: "assistant",
              content: accumulated,
              token_count: estimateTokens(accumulated),
              latency_ms: Date.now() - t0,
              created_at: new Date().toISOString(),
              model_id: modelSlug,
              thinking_level: thinkingLevel,
            },
          ]);
          setActiveLeafId(aId);
          return accumulated;
        }

        const d = await res.json().catch(() => ({}));
        if (!res.ok || !d?.content) {
          const statusLabel = d?.status ? String(d.status) : "MODEL_NOT_CONFIGURED";
          const fallbackMsg =
            "[" + statusLabel + "] Model '" + modelSlug + "' is not configured or unavailable.";
          setError(d?.detail || fallbackMsg);
          setLastFailedRequest({
            content: text,
            modelSlug,
            thinkingLevel,
            attachments,
            webSearch,
            responseLength,
          });
          return null;
        }

        const reply = String(d.content);
        const aId = makeId("assistant");
        setMessageTree((p) => [
          ...p,
          {
            id: aId,
            conversation_id: activeConversationId,
            parent_message_id: uId,
            role: "assistant",
            content: reply,
            token_count: estimateTokens(reply),
            latency_ms: Date.now() - t0,
            created_at: new Date().toISOString(),
            model_id: modelSlug,
            thinking_level: thinkingLevel,
            metadata: d?.metadata || undefined,
          },
        ]);
        setActiveLeafId(aId);
        return reply;
      } catch (e) {
        if ((e as Error)?.name !== "AbortError") {
          setError("AI_SERVICE_UNAVAILABLE — Unable to reach LUMO inference endpoint.");
          setLastFailedRequest({
            content: text,
            modelSlug,
            thinkingLevel,
            attachments,
            webSearch,
            responseLength,
          });
        }
        return null;
      } finally {
        setIsStreaming(false);
        setStreamingContent("");
        setProcessingStage("");
      }
    },
    [
      activeConversationId,
      activeLeafId,
      activeProjectId,
      onTitleUpdated,
      projects,
      resolveActiveBranch,
    ]
  );

  const regenerateLastResponse = useCallback(
    async (
      modelSlug = "lumo-pro",
      thinkingLevel = "balanced",
      responseLength: ResponseLengthMode = "balanced"
    ) => {
      const branch = resolveActiveBranch();
      const lastUser = [...branch].reverse().find((x) => x.role === "user");
      if (!lastUser) return;
      await sendMessage(
        lastUser.content,
        modelSlug,
        thinkingLevel,
        lastUser.attachments || [],
        false,
        responseLength,
        lastUser.parent_message_id
      );
    },
    [resolveActiveBranch, sendMessage]
  );

  const continueGeneration = useCallback(
    async (
      modelSlug = "lumo-pro",
      thinkingLevel = "balanced",
      responseLength: ResponseLengthMode = "balanced"
    ) => {
      await sendMessage(
        "Continue from where you left off without repeating previous content.",
        modelSlug,
        thinkingLevel,
        [],
        false,
        responseLength
      );
    },
    [sendMessage]
  );

  const retryLastFailed = useCallback(async () => {
    if (!lastFailedRequest) return;
    await sendMessage(
      lastFailedRequest.content,
      lastFailedRequest.modelSlug,
      lastFailedRequest.thinkingLevel,
      lastFailedRequest.attachments,
      lastFailedRequest.webSearch,
      lastFailedRequest.responseLength
    );
  }, [lastFailedRequest, sendMessage]);

  const editAndBranch = useCallback(
    async (
      targetUserMessageId: string,
      newText: string,
      modelSlug = "lumo-pro",
      thinkingLevel = "balanced",
      responseLength: ResponseLengthMode = "balanced"
    ) => {
      const target = messageTree.find((m) => m.id === targetUserMessageId);
      await sendMessage(
        newText,
        modelSlug,
        thinkingLevel,
        target?.attachments || [],
        false,
        responseLength,
        target?.parent_message_id ?? null
      );
    },
    [messageTree, sendMessage]
  );

  const submitFeedback = useCallback(
    (id: string, rating: "helpful" | "not_helpful"): boolean => {
      if (submittedFeedbackIds[id] === rating) return false;
      setSubmittedFeedbackIds((p) => ({ ...p, [id]: rating }));
      return true;
    },
    [submittedFeedbackIds]
  );

  const stopGeneration = useCallback(() => {
    abortRef.current?.abort();
    if (streamingContent.trim()) {
      const aId = makeId("assistant-partial");
      setMessageTree((p) => [
        ...p,
        {
          id: aId,
          conversation_id: activeConversationId,
          parent_message_id: activeLeafId,
          role: "assistant",
          content: streamingContent + "\n\n*(Generation stopped by user)*",
          token_count: estimateTokens(streamingContent),
          created_at: new Date().toISOString(),
        },
      ]);
      setActiveLeafId(aId);
    }
    setIsStreaming(false);
    setStreamingContent("");
  }, [streamingContent, activeConversationId, activeLeafId]);

  const createNewConversation = useCallback(
    (projectId: string | null = activeProjectId) => {
      const newId = makeId("conv");
      const entry: LumoConversationSummary = {
        id: newId,
        title: "New Chat",
        projectId,
        pinned: false,
        archived: false,
        updatedAt: new Date().toISOString(),
        messages: [],
        activeLeafId: null,
      };
      setConversations((prev) => {
        const next = [entry, ...prev];
        safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next);
        return next;
      });
      setActiveConversationId(newId);
      setActiveProjectId(projectId);
      setMessageTree([]);
      setActiveLeafId(null);
      setError(null);
      return newId;
    },
    [activeProjectId]
  );

  const selectConversation = useCallback(
    (convId: string) => {
      const target = conversations.find((c) => c.id === convId);
      if (!target) return;
      setActiveConversationId(target.id);
      setActiveProjectId(target.projectId);
      setMessageTree(target.messages);
      setActiveLeafId(target.activeLeafId);
      setError(null);
    },
    [conversations]
  );

  const togglePinConversation = useCallback((convId: string) => {
    setConversations((prev) => {
      const next = prev.map((c) => (c.id === convId ? { ...c, pinned: !c.pinned } : c));
      safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next);
      return next;
    });
  }, []);

  const toggleArchiveConversation = useCallback((convId: string) => {
    setConversations((prev) => {
      const next = prev.map((c) => (c.id === convId ? { ...c, archived: !c.archived } : c));
      safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next);
      return next;
    });
  }, []);

  const moveConversationToProject = useCallback((convId: string, projectId: string | null) => {
    setConversations((prev) => {
      const next = prev.map((c) => (c.id === convId ? { ...c, projectId } : c));
      safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next);
      return next;
    });
  }, []);

  const createProject = useCallback((name: string, instructions = "") => {
    const clean = name.trim();
    if (!clean) return null;
    const proj: LumoProject = {
      id: makeId("proj"),
      name: clean,
      instructions: instructions.trim(),
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    setProjects((prev) => {
      const next = [proj, ...prev];
      safeWriteStorage(STORAGE_KEYS.PROJECTS, next);
      return next;
    });
    return proj;
  }, []);

  const renameProject = useCallback(
    (projectId: string, newName: string, newInstructions?: string) => {
      setProjects((prev) => {
        const next = prev.map((p) =>
          p.id === projectId
            ? {
                ...p,
                name: newName.trim() || p.name,
                instructions: newInstructions !== undefined ? newInstructions : p.instructions,
                updatedAt: new Date().toISOString(),
              }
            : p
        );
        safeWriteStorage(STORAGE_KEYS.PROJECTS, next);
        return next;
      });
    },
    []
  );

  const deleteProject = useCallback(
    (projectId: string) => {
      setProjects((prev) => {
        const next = prev.filter((p) => p.id !== projectId);
        safeWriteStorage(STORAGE_KEYS.PROJECTS, next);
        return next;
      });
      setConversations((prev) => {
        const next = prev.map((c) =>
          c.projectId === projectId ? { ...c, projectId: null } : c
        );
        safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next);
        return next;
      });
      if (activeProjectId === projectId) setActiveProjectId(null);
    },
    [activeProjectId]
  );

  const savePrompt = useCallback((title: string, content: string, projectId: string | null) => {
    const item: SavedPromptItem = {
      id: makeId("prompt"),
      title: title.trim() || content.slice(0, 32),
      content,
      projectId,
      createdAt: new Date().toISOString(),
    };
    setSavedPrompts((prev) => {
      const next = [item, ...prev];
      safeWriteStorage(STORAGE_KEYS.SAVED_PROMPTS, next);
      return next;
    });
  }, []);

  const deleteSavedPrompt = useCallback((promptId: string) => {
    setSavedPrompts((prev) => {
      const next = prev.filter((p) => p.id !== promptId);
      safeWriteStorage(STORAGE_KEYS.SAVED_PROMPTS, next);
      return next;
    });
  }, []);

  const saveResponse = useCallback(
    (title: string, content: string, modelId: string, projectId: string | null) => {
      const item: SavedResponseItem = {
        id: makeId("resp"),
        title: title.trim() || content.slice(0, 40),
        content,
        modelId,
        projectId,
        createdAt: new Date().toISOString(),
      };
      setSavedResponses((prev) => {
        const next = [item, ...prev];
        safeWriteStorage(STORAGE_KEYS.SAVED_RESPONSES, next);
        return next;
      });
    },
    []
  );

  return {
    activeBranch: resolveActiveBranch(),
    activeConversationId,
    messageTree,
    setMessageTree,
    setActiveLeafId,
    streamingContent,
    isStreaming,
    processingStage,
    isLoadingWorkspace,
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
    projects,
    conversations,
    activeProjectId,
    setActiveProjectId,
    savedPrompts,
    savedResponses,
    createNewConversation,
    selectConversation,
    togglePinConversation,
    toggleArchiveConversation,
    moveConversationToProject,
    createProject,
    renameProject,
    deleteProject,
    savePrompt,
    deleteSavedPrompt,
    saveResponse,
  };
}
