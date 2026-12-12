"use client";

import { useState, useCallback, useRef, useEffect } from "react";
import {
  INITIAL_RIBBON_STATE,
  createActiveRibbonStart,
  reduceRibbonEvent,
  extractRoutingReasonLine,
  extractFirewallSummary,
  persistLedgerCheckpoint,
  type ThinkingRibbonState,
  type FirewallSummary,
  type ToolTraceItem,
  type CitationSource,
  type ClaimVerificationResult,
  type RecalledMemoryItem,
  type MemoryTurnNotice,
  type ConnectorActionProposal,
  type ScheduledTaskItem,
} from "@/components/chat/motion";
import { consumeSseStream } from "../lib/sse";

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
  reasoning_content?: string;
  continuation_count?: number;
  firewall_summary?: FirewallSummary;
  routing_reason?: string | null;
  finish_reason?: string;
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

const MAX_CLIENT_AUTO_CONTINUES = 6;

const IGNORED_META_EVENTS = new Set([
  "pipeline_firewall",
  "pipeline_memory",
  "pipeline_routing",
  "firewall",
  "memory",
  "router",
]);

function formatLumoModelLabel(slug: string): string {
  const s = (slug || "lumo-pro").trim().toLowerCase();
  if (s === "lumo-lite") return "LUMO Lite";
  if (s === "lumo-pro") return "LUMO Pro";
  if (s === "lumo-pro-ultra") return "LUMO Pro Ultra";
  if (s === "lumo-argon-ultra" || s === "lumo-max") return "LUMO Argon Ultra";
  return "LUMO";
}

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

function hasIncompleteEnding(text: string): boolean {
  const trimmed = (text || "").trimEnd();
  if (trimmed.length < 140) return false;
  if (hasUnclosedCodeFence(trimmed)) return true;
  return /[,;:\u2014\-]$/.test(trimmed);
}

function hasUnclosedCodeFence(text: string): boolean {
  const matches = text.match(/```/g);
  return Boolean(matches && matches.length % 2 === 1);
}

function stripDuplicateContinuationOverlap(existing: string, incoming: string): string {
  if (!existing || !incoming) return incoming;
  const tail = existing.slice(-160);
  const maxCheck = Math.min(tail.length, incoming.length, 160);
  for (let len = maxCheck; len >= 20; len--) {
    if (tail.endsWith(incoming.slice(0, len))) {
      return incoming.slice(len);
    }
  }
  return incoming;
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
  const [streamingReasoning, setStreamingReasoning] = useState("");
  const [continuationPart, setContinuationPart] = useState<number | null>(null);
  const [ribbonStages, setRibbonStages] = useState<ThinkingRibbonState>(INITIAL_RIBBON_STATE);
  const [activeRoutingReason, setActiveRoutingReason] = useState<string | null>(null);
  const [activeFirewallSummary, setActiveFirewallSummary] = useState<FirewallSummary | null>(null);
  const [socketDropState, setSocketDropState] = useState<"idle" | "reconnecting" | "dropped">("idle");
  const [toolTraces, setToolTraces] = useState<ToolTraceItem[]>([]);
  const [liveSources, setLiveSources] = useState<CitationSource[]>([]);
  const [claimVerification, setClaimVerification] = useState<ClaimVerificationResult | null>(null);
  const [visionError, setVisionError] = useState<string | null>(null);
  const [recalledMemories, setRecalledMemories] = useState<RecalledMemoryItem[]>([]);
  const [memoryNotice, setMemoryNotice] = useState<MemoryTurnNotice | null>(null);
  const [connectorProposals, setConnectorProposals] = useState<ConnectorActionProposal[]>([]);
  const [scheduledTasks, setScheduledTasks] = useState<ScheduledTaskItem[]>([]);

  useEffect(() => {
    if (!activeConversationId) return;
    let alive = true;
    fetch(`/api/lumo/ist-scheduler?mode=tasks&conversation_id=${encodeURIComponent(activeConversationId)}`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && Array.isArray(d?.tasks)) {
          setScheduledTasks(d.tasks as ScheduledTaskItem[]);
        }
      })
      .catch(() => {});
    return () => { alive = false; };
  }, [activeConversationId]);


  useEffect(() => {
    if (!activeConversationId) return;
    let alive = true;
    fetch(`/api/lumo/connectors?mode=actions&conversation_id=${encodeURIComponent(activeConversationId)}`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && Array.isArray(d?.actions)) {
          setConnectorProposals(d.actions as ConnectorActionProposal[]);
        }
      })
      .catch(() => {});
    return () => { alive = false; };
  }, [activeConversationId]);

  const [isStreaming, setIsStreaming] = useState(false);
  const [processingStage, setProcessingStage] = useState<string>("LUMO thinking…");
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
  const activeRequestIdRef = useRef<string | null>(null);

  // Live refs eliminate stale React closures during stopGeneration & async stream commits (H9)
  const streamingContentRef = useRef<string>("");
  const streamingReasoningRef = useRef<string>("");
  const activeLeafIdRef = useRef<string | null>(activeLeafId);
  const activeConversationIdRef = useRef<string>(activeConversationId);
  const activeUserNodeIdRef = useRef<string | null>(null);
  const stoppedByUserRef = useRef<boolean>(false);

  useEffect(() => {
    activeLeafIdRef.current = activeLeafId;
  }, [activeLeafId]);

  useEffect(() => {
    activeConversationIdRef.current = activeConversationId;
  }, [activeConversationId]);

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
        activeLeafIdRef.current = existing.activeLeafId;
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

  const selectBranchNode = useCallback((id: string) => {
    activeLeafIdRef.current = id;
    setActiveLeafId(id);
  }, []);

  const estimateTokens = (s: string) => Math.max(1, Math.ceil(s.length / 4));

  const sendMessage = useCallback(
    async (
      content: string,
      modelSlug = "lumo-pro",
      thinkingLevel = "standard",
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

      // Abort any previous in-flight generation cleanly
      abortRef.current?.abort();
      stoppedByUserRef.current = false;

      setIsStreaming(true);
      streamingContentRef.current = "";
      streamingReasoningRef.current = "";
      setStreamingContent("");
      setStreamingReasoning("");
      setContinuationPart(null);
      setProcessingStage(
        attachments.some((a) => a.type === "image" || a.dataUrl?.startsWith("data:image/"))
          ? "Inspecting image with LUMO Vision..."
          : webSearch
          ? "Searching live web..."
          : thinkingLevel === "fast"
          ? formatLumoModelLabel(modelSlug) + " replying…"
          : formatLumoModelLabel(modelSlug) + " thinking…"
      );
      setError(null);
      setLastFailedRequest(null);

      const hist = resolveActiveBranch();
      const parentForUser =
        overrideParentId !== undefined ? overrideParentId : activeLeafIdRef.current;
      const uId = makeId("user");
      const reqId = makeId("sse");
      activeRequestIdRef.current = reqId;
      activeUserNodeIdRef.current = uId;

      const userNode: ChatMessageNode = {
        id: uId,
        conversation_id: activeConversationIdRef.current,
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
      activeLeafIdRef.current = uId;
      setActiveLeafId(uId);

      if (hist.length === 0) {
        const autoTitle = text.slice(0, 42) + (text.length > 42 ? "…" : "");
        setConversations((prev) => {
          const next = prev.map((c) =>
            c.id === activeConversationIdRef.current ? { ...c, title: autoTitle } : c
          );
          setTimeout(() => safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next), 0);
          return next;
        });
        if (onTitleUpdated) onTitleUpdated(autoTitle);
      }

      const activeProject = projects.find((p) => p.id === activeProjectId);
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setRibbonStages(createActiveRibbonStart());
      setActiveRoutingReason(null);
      setActiveFirewallSummary(null);
      setSocketDropState("idle");
      setToolTraces([]);
      setLiveSources([]);
      setClaimVerification(null);
      setVisionError(null);
      setRecalledMemories([]);
      setMemoryNotice(null);
      const t0 = Date.now();

      let accumulated = "";
      let accumulatedReasoning = "";
      let continuationCount = 0;
      let finishReason = "stop";
      let finalTokenCount = 0;
      let collectedSources: unknown[] = [];
      let collectedMeta: Record<string, unknown> = {};
      let lastStreamError: string | null = null;

      const runSingleTurn = async (
        turnPrompt: string,
        turnHistory: Array<{ role: string; content: string }>,
        turnAttachments: ChatAttachment[],
        turnWebSearch: boolean,
        turnReqId: string,
        isContinuationRound: boolean
      ): Promise<{
        ok: boolean;
        newChars: number;
        completedCleanly: boolean;
        streamErrored: boolean;
        disconnectAfterTokens: boolean;
      }> => {
        let roundChunk = "";
        let roundDoneReceived = false;
        let roundStreamError: string | null = null;
        let roundNewChars = 0;
        let roundTimedOut = false;

        const turnCtrl = new AbortController();
        const forwardAbort = () => turnCtrl.abort();
        ctrl.signal.addEventListener("abort", forwardAbort, { once: true });

        try {
          const res = await fetch("/api/lumo", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Accept: "text/event-stream",
              "X-Correlation-ID": turnReqId,
            },
            body: JSON.stringify({
              prompt: turnPrompt,
              model_slug: modelSlug,
              thinking_level: thinkingLevel,
              response_length: responseLength,
              project_instructions: activeProject?.instructions || undefined,
              history: turnHistory,
              attachments: turnAttachments,
              web_search: turnWebSearch,
              stream: true,
            }),
            signal: turnCtrl.signal,
          });

          const serverReqId = res.headers.get("x-lumo-request-id");
          if (serverReqId) activeRequestIdRef.current = serverReqId;

          const contentType = res.headers.get("content-type") || "";

          if (res.ok && contentType.includes("text/event-stream") && res.body) {
            setProcessingStage(
              isContinuationRound
                ? "Continuing seamlessly (Part " + (continuationCount + 1) + ")..."
                : formatLumoModelLabel(modelSlug) + " replying…"
            );

            await consumeSseStream(
              res.body,
              ({ event, data }) => {
                if (IGNORED_META_EVENTS.has(event)) return;
                const payload = data.trim();
                if (!payload || payload === "[DONE]") {
                  roundDoneReceived = true;
                  return;
                }

                try {
                  const parsed = JSON.parse(payload);
                                  setRibbonStages((prev) => reduceRibbonEvent(prev, event, parsed as Record<string, unknown>));
                if (event === "pipeline_firewall" || event === "pipeline_complete") {
                  const fw = extractFirewallSummary(parsed as Record<string, unknown>);
                  if (fw) setActiveFirewallSummary(fw);
                }
                if (event === "pipeline_routing" || event === "pipeline_failover" || event === "pipeline_complete") {
                  const rr = extractRoutingReasonLine(parsed as Record<string, unknown>);
                  if (rr) setActiveRoutingReason(rr);
                }
                if (event === "error" && !ctrl.signal.aborted) {
                  setSocketDropState("dropped");
                }
                if (event === "tool_trace" && parsed && typeof parsed === "object") {
                  const item = parsed as unknown as ToolTraceItem;
                  if (item.id && item.tool) {
                    setToolTraces((prev) => {
                      const idx = prev.findIndex((x) => x.id === item.id);
                      if (idx >= 0) { const copy = [...prev]; copy[idx] = { ...copy[idx], ...item }; return copy; }
                      return [...prev, item];
                    });
                  }
                }
                if (event === "sources" && parsed && typeof parsed === "object") {
                  const rawList = (parsed as Record<string, unknown>).sources ?? (parsed as Record<string, unknown>).items;
                  if (Array.isArray(rawList)) {
                    setLiveSources(rawList.filter((x): x is CitationSource => Boolean(x && typeof x === 'object' && 'url' in x)));
                  }
                }
                if (event === "claim_verification" && parsed && typeof parsed === "object") {
                  setClaimVerification(parsed as unknown as ClaimVerificationResult);
                }
                if (event === "pipeline_memory" && parsed && typeof parsed === "object") {
                  const rec = parsed as Record<string, unknown>;
                  if (Array.isArray(rec.memories)) {
                    setRecalledMemories(
                      rec.memories.filter((m): m is RecalledMemoryItem => Boolean(m && typeof m === 'object' && 'memory_id' in m))
                    );
                  }
                  setMemoryNotice({
                    memory_enabled: typeof rec.memory_enabled === "boolean" ? rec.memory_enabled : true,
                    saved_count: Array.isArray(rec.saved_memories) ? rec.saved_memories.length : 0,
                    forgotten_count: Array.isArray(rec.forgotten_memories) ? rec.forgotten_memories.length : 0,
                    rejected_pii: Boolean(rec.rejected_pii),
                  });
                }
                if (event === "scheduled_task" && parsed && typeof parsed === "object") {
                  const t = parsed as unknown as ScheduledTaskItem;
                  if (t.task_id) {
                    setScheduledTasks((prev) => [t, ...prev.filter((x) => x.task_id !== t.task_id)]);
                  }
                }
                if (event === "connector_action" && parsed && typeof parsed === "object") {
                  const prop = parsed as unknown as ConnectorActionProposal;
                  if (prop.proposal_id) {
                    setConnectorProposals((prev) => [prop, ...prev.filter((x) => x.proposal_id !== prop.proposal_id)]);
                  }
                }
                if (event === "vision_error" && parsed && typeof parsed === "object") {
                  setVisionError(String((parsed as Record<string, unknown>).detail || "Image could not be analyzed by vision model."));
                }
                if (event === "done" || event === "pipeline_complete") {
                  setSocketDropState("idle");
                }
                if (event === "reasoning") {
                    const rDelta = String(parsed?.delta ?? "");
                    if (rDelta) {
                      accumulatedReasoning += rDelta;
                      streamingReasoningRef.current = accumulatedReasoning;
                      setStreamingReasoning(accumulatedReasoning);
                      setProcessingStage(formatLumoModelLabel(modelSlug) + " thinking…");
                    }
                  } else if (event === "continuation") {
                    const partNum = Number(parsed?.part || continuationCount + 2);
                    continuationCount = Math.max(continuationCount, partNum - 1);
                    setContinuationPart(partNum);
                    setProcessingStage(
                      "LUMO continuing seamlessly (Part " + partNum + ")..."
                    );
                  } else if (event === "sources") {
                    if (Array.isArray(parsed?.sources)) {
                      collectedSources = parsed.sources;
                    }
                  } else if (event === "done" || event === "pipeline_complete") {
                    roundDoneReceived = true;
                    if (typeof parsed?.continuation_count === "number") {
                      continuationCount = Math.max(
                        continuationCount,
                        parsed.continuation_count
                      );
                    }
                    if (typeof parsed?.finish_reason === "string" && parsed.finish_reason) {
                      finishReason = parsed.finish_reason;
                    }
                    if (
                      typeof parsed?.completion_tokens === "number" &&
                      parsed.completion_tokens > 0
                    ) {
                      finalTokenCount += parsed.completion_tokens;
                    } else if (
                      typeof parsed?.estimated_tokens === "number" &&
                      parsed.estimated_tokens > 0
                    ) {
                      finalTokenCount += parsed.estimated_tokens;
                    }
                    if (parsed?.upstream_model) {
                      collectedMeta.upstream_model = parsed.upstream_model;
                    }
                    if (typeof parsed?.cached === "boolean") {
                      collectedMeta.cached = parsed.cached;
                    }
                    // If server sent final_text without prior token events, recover it cleanly
                    if (
                      !roundChunk &&
                      !accumulated &&
                      typeof parsed?.final_text === "string" &&
                      parsed.final_text.trim()
                    ) {
                      roundChunk = parsed.final_text;
                      roundNewChars = roundChunk.length;
                      accumulated += roundChunk;
                      streamingContentRef.current = accumulated;
                      setStreamingContent(accumulated);
                    }
                  } else if (event === "error") {
                    roundStreamError = String(
                      parsed?.error || parsed?.detail || parsed?.message || "Upstream stream error."
                    );
                    lastStreamError = roundStreamError;
                  } else {
                    const delta =
                      parsed?.choices?.[0]?.delta?.content ??
                      parsed?.delta ??
                      parsed?.content ??
                      "";
                    if (typeof delta === "string" && delta) {
                      let cleanDelta = delta;
                      if (isContinuationRound && roundNewChars === 0) {
                        cleanDelta = stripDuplicateContinuationOverlap(accumulated, delta);
                      }
                      if (cleanDelta) {
                        roundChunk += cleanDelta;
                        roundNewChars += cleanDelta.length;
                        accumulated += cleanDelta;
                        streamingContentRef.current = accumulated;
                        setStreamingContent(accumulated);
                      }
                    }
                  }
                } catch {
                  if (event !== "reasoning") {
                    roundChunk += payload;
                    roundNewChars += payload.length;
                    accumulated += payload;
                    streamingContentRef.current = accumulated;
                    setStreamingContent(accumulated);
                  }
                }
              },
              {
                signal: turnCtrl.signal,
                firstEventTimeoutMs: 55_000,
                idleTimeoutMs: 22_000,
                onTimeout: () => {
                  roundTimedOut = true;
                  turnCtrl.abort();
                },
              }
            );

            return {
              ok: roundNewChars > 0 || (roundDoneReceived && !roundStreamError),
              newChars: roundNewChars,
              completedCleanly: roundDoneReceived && !roundStreamError,
              streamErrored: Boolean(roundStreamError),
              disconnectAfterTokens: (!roundDoneReceived || roundTimedOut) && (roundNewChars > 0 || accumulated.length > 0),
            };
          }

          if (res.ok && contentType.includes("text/plain") && res.body) {
            const plainText = await res.text();
            if (plainText) {
              const cleaned = isContinuationRound
                ? stripDuplicateContinuationOverlap(accumulated, plainText)
                : plainText;
              roundNewChars = cleaned.length;
              accumulated += cleaned;
              streamingContentRef.current = accumulated;
              setStreamingContent(accumulated);
            }
            return {
              ok: roundNewChars > 0,
              newChars: roundNewChars,
              completedCleanly: true,
              streamErrored: false,
              disconnectAfterTokens: false,
            };
          }

          const d = await res.json().catch(() => ({}));
          if (!res.ok || !d?.content) {
            const statusLabel = d?.status ? String(d.status) : "HTTP_" + res.status;
            lastStreamError =
              d?.detail ||
              d?.message ||
              "[" + statusLabel + "] Model '" + modelSlug + "' is unavailable.";
            return {
              ok: false,
              newChars: 0,
              completedCleanly: false,
              streamErrored: true,
              disconnectAfterTokens: false,
            };
          }

          const reply = String(d.content);
          const cleanedReply = isContinuationRound
            ? stripDuplicateContinuationOverlap(accumulated, reply)
            : reply;
          roundNewChars = cleanedReply.length;
          accumulated += cleanedReply;
          streamingContentRef.current = accumulated;
          setStreamingContent(accumulated);
          if (typeof d?.reasoning_content === "string" && d.reasoning_content.trim()) {
            accumulatedReasoning += d.reasoning_content;
            streamingReasoningRef.current = accumulatedReasoning;
            setStreamingReasoning(accumulatedReasoning);
          }
          if (d?.metrics?.finish_reason) finishReason = String(d.metrics.finish_reason);
          if (d?.metrics?.completion_tokens) finalTokenCount += Number(d.metrics.completion_tokens);
          if (d?.metadata && typeof d.metadata === "object") {
            collectedMeta = { ...collectedMeta, ...(d.metadata as Record<string, unknown>) };
          }
          return {
            ok: true,
            newChars: roundNewChars,
            completedCleanly: true,
            streamErrored: false,
            disconnectAfterTokens: false,
          };
        } catch (err) {
          if ((err as Error)?.name === "AbortError") {
            if (roundTimedOut && !ctrl.signal.aborted) {
              return {
                ok: roundNewChars > 0 || accumulated.length > 0,
                newChars: roundNewChars,
                completedCleanly: false,
                streamErrored: false,
                disconnectAfterTokens: roundNewChars > 0 || accumulated.length > 0,
              };
            }
            throw err;
          }
          lastStreamError =
            (err as Error)?.message || "Connection interrupted while streaming from LUMO.";
          return {
            ok: roundNewChars > 0,
            newChars: roundNewChars,
            completedCleanly: false,
            streamErrored: true,
            disconnectAfterTokens: roundNewChars > 0 || accumulated.length > 0,
          };
        }
      };

      try {
        const baseHistory = hist.slice(-14).map((m) => ({
          role: m.role,
          content: m.content,
        }));

        let result = await runSingleTurn(
          text,
          baseHistory,
          attachments,
          webSearch,
          reqId,
          false
        );

        // Seamless never-stop auto-continuation if serverless timed out mid-stream,
        // hit token `length`, or left a markdown code block unclosed.
        let clientContinues = 0;
        while (
          !ctrl.signal.aborted &&
          !stoppedByUserRef.current &&
          accumulated.trim().length > 0 &&
          clientContinues < MAX_CLIENT_AUTO_CONTINUES
        ) {
          const needsContinue =
            result.disconnectAfterTokens ||
            (!result.completedCleanly && result.newChars > 0) ||
            finishReason === "length" ||
            finishReason === "stalled" ||
            hasIncompleteEnding(accumulated);

          if (!needsContinue) break;

          clientContinues += 1;
          continuationCount += 1;
          setContinuationPart(continuationCount + 1);
          setProcessingStage(
            "Auto-continuing seamlessly (Part " + (continuationCount + 1) + ")..."
          );

          const tailSnippet = accumulated.slice(-1800);
          const contHistory = [
            ...baseHistory.slice(-8),
            { role: "user", content: text },
            { role: "assistant", content: tailSnippet },
          ];
          const contPrompt = hasUnclosedCodeFence(accumulated)
            ? "Continue the exact unfinished code block and remaining explanation from the very last character above. Do NOT repeat previous lines."
            : "Continue seamlessly from the exact last sentence above without repeating anything already written. Finish the response completely.";

          finishReason = "stop";
          result = await runSingleTurn(
            contPrompt,
            contHistory,
            [],
            false,
            makeId("sse-cont"),
            true
          );

          if (result.newChars < 12) {
            if (!result.completedCleanly) {
              finishReason = "truncated";
            }
            break;
          }
        }

        if (stoppedByUserRef.current) {
          return accumulated.trim() || null;
        }

        // Never discard streamed text on mid-stream disconnect: commit partial cleanly
        if (accumulated.trim().length > 0) {
          const finalReason =
            !result.completedCleanly && finishReason === "stop"
              ? "truncated"
              : finishReason;

          const aId = makeId("assistant");
          const metadataObj: Record<string, unknown> = {
            ...collectedMeta,
            ...(collectedSources.length ? { sources: collectedSources } : {}),
            ...(finalReason === "truncated" ? { partial_recovery: true } : {}),
          };

          setMessageTree((p) => [
            ...p,
            {
              id: aId,
              conversation_id: activeConversationIdRef.current,
              parent_message_id: uId,
              role: "assistant",
              content: accumulated,
              reasoning_content: accumulatedReasoning || undefined,
              continuation_count: continuationCount || undefined,
              finish_reason: finalReason,
              token_count: finalTokenCount || estimateTokens(accumulated),
              latency_ms: Date.now() - t0,
              created_at: new Date().toISOString(),
              model_id: modelSlug,
              thinking_level: thinkingLevel,
              metadata: Object.keys(metadataObj).length ? metadataObj : undefined,
            },
          ]);
          activeLeafIdRef.current = aId;
          setActiveLeafId(aId);
          return accumulated;
        }

        setError(
          lastStreamError ||
            "AI_SERVICE_UNAVAILABLE — Unable to reach LUMO inference endpoint."
        );
        setLastFailedRequest({
          content: text,
          modelSlug,
          thinkingLevel,
          attachments,
          webSearch,
          responseLength,
        });
        return null;
      } catch (e) {
        if ((e as Error)?.name !== "AbortError" && !stoppedByUserRef.current) {
          if (accumulated.trim().length > 0) {
            const aId = makeId("assistant");
            setMessageTree((p) => [
              ...p,
              {
                id: aId,
                conversation_id: activeConversationIdRef.current,
                parent_message_id: uId,
                role: "assistant",
                content: accumulated,
                reasoning_content: accumulatedReasoning || undefined,
                continuation_count: continuationCount || undefined,
                finish_reason: "truncated",
                token_count: finalTokenCount || estimateTokens(accumulated),
                latency_ms: Date.now() - t0,
                created_at: new Date().toISOString(),
                model_id: modelSlug,
                thinking_level: thinkingLevel,
                metadata: { partial_recovery: true },
              },
            ]);
            activeLeafIdRef.current = aId;
            setActiveLeafId(aId);
            return accumulated;
          }

          setError(
            lastStreamError ||
              "AI_SERVICE_UNAVAILABLE — Unable to reach LUMO inference endpoint."
          );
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
        activeRequestIdRef.current = null;
        activeUserNodeIdRef.current = null;
        streamingContentRef.current = "";
        streamingReasoningRef.current = "";
        setIsStreaming(false);
        setStreamingContent("");
        setStreamingReasoning("");
        setContinuationPart(null);
        setProcessingStage("");
      }
    },
    [activeProjectId, onTitleUpdated, projects, resolveActiveBranch]
  );

  const regenerateLastResponse = useCallback(
    async (
      modelSlug = "lumo-pro",
      thinkingLevel = "standard",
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
      thinkingLevel = "standard",
      responseLength: ResponseLengthMode = "balanced"
    ) => {
      await sendMessage(
        "Continue seamlessly from the exact last point without repeating previous paragraphs or code.",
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
      thinkingLevel = "standard",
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
    stoppedByUserRef.current = true;
    const reqId = activeRequestIdRef.current;
    abortRef.current?.abort();
    if (reqId) {
      fetch("/api/lumo?request_id=" + encodeURIComponent(reqId), {
        method: "DELETE",
      }).catch(() => {});
      activeRequestIdRef.current = null;
    }

    const partialText = streamingContentRef.current;
    const partialReasoning = streamingReasoningRef.current;
    const parentId = activeUserNodeIdRef.current || activeLeafIdRef.current;

    if (partialText.trim()) {
      const aId = makeId("assistant-partial");
      setMessageTree((p) => [
        ...p,
        {
          id: aId,
          conversation_id: activeConversationIdRef.current,
          parent_message_id: parentId,
          role: "assistant",
          content: partialText + "\n\n*(Generation stopped by user)*",
          reasoning_content: partialReasoning || undefined,
          finish_reason: "cancelled",
          token_count: estimateTokens(partialText),
          created_at: new Date().toISOString(),
        },
      ]);
      activeLeafIdRef.current = aId;
      setActiveLeafId(aId);
    }

    streamingContentRef.current = "";
    streamingReasoningRef.current = "";
    activeUserNodeIdRef.current = null;
    setIsStreaming(false);
    setStreamingContent("");
    setStreamingReasoning("");
    setContinuationPart(null);
  }, []);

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
        setTimeout(() => safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next), 0);
        return next;
      });
      activeConversationIdRef.current = newId;
      activeLeafIdRef.current = null;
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
      activeConversationIdRef.current = target.id;
      activeLeafIdRef.current = target.activeLeafId;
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
      setTimeout(() => safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next), 0);
      return next;
    });
  }, []);

  const toggleArchiveConversation = useCallback((convId: string) => {
    setConversations((prev) => {
      const next = prev.map((c) => (c.id === convId ? { ...c, archived: !c.archived } : c));
      setTimeout(() => safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next), 0);
      return next;
    });
  }, []);

  const moveConversationToProject = useCallback((convId: string, projectId: string | null) => {
    setConversations((prev) => {
      const next = prev.map((c) => (c.id === convId ? { ...c, projectId } : c));
      setTimeout(() => safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next), 0);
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
        setTimeout(() => safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, next), 0);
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

  const injectChatExchange = useCallback(
    (userText: string, assistantText: string, modelLabel: string = "lumo-pro") => {
      const nowIso = new Date().toISOString();
      const uid = makeId("user");
      const aid = makeId("asst");
      const parentId = activeLeafIdRef.current || null;

      const uNode: ChatMessageNode = {
        id: uid,
        conversation_id: activeConversationIdRef.current,
        parent_message_id: parentId,
        role: "user",
        content: userText,
        token_count: Math.max(1, Math.ceil(userText.length / 4)),
        created_at: nowIso,
        model_id: modelLabel,
      };
      const aNode: ChatMessageNode = {
        id: aid,
        conversation_id: activeConversationIdRef.current,
        parent_message_id: uid,
        role: "assistant",
        content: assistantText,
        token_count: Math.max(1, Math.ceil(assistantText.length / 4)),
        created_at: nowIso,
        model_id: modelLabel,
      };

      setMessageTree((prev) => {
        const nextTree = [...prev, uNode, aNode];
        setConversations((convs) => {
          const updated = convs.map((c) =>
            c.id === activeConversationIdRef.current
              ? {
                  ...c,
                  title: c.messages.length === 0 ? userText.slice(0, 42) : c.title,
                  updatedAt: nowIso,
                  messages: nextTree,
                }
              : c
          );
          setTimeout(() => safeWriteStorage(STORAGE_KEYS.CONVERSATIONS, updated), 0);
          return updated;
        });
        return nextTree;
      });
      activeLeafIdRef.current = aid;
      setActiveLeafId(aid);
    },
    []
  );

  return {
    activeBranch: resolveActiveBranch(),
    activeConversationId,
    messageTree,
    setMessageTree,
    injectChatExchange,
    setActiveLeafId: selectBranchNode,
    streamingContent,
    streamingReasoning,
    continuationPart,
    ribbonStages,
    activeRoutingReason,
    activeFirewallSummary,
    socketDropState,
    clearSocketDrop: () => setSocketDropState("idle"),
    persistLedgerCheckpoint,
    toolTraces,
    liveSources,
    claimVerification,
    visionError,
    recalledMemories,
    setRecalledMemories,
    memoryNotice,
    connectorProposals,
    setConnectorProposals,
    scheduledTasks,
    setScheduledTasks,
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
