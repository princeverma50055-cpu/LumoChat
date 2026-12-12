"use client";

import {
  INITIAL_RIBBON_STATE,
  type ThinkingRibbonState,
} from "./ThinkingRibbon";
import type { FirewallSummary } from "./PrivacyLockBadge";

export const PART_SEAM_TOKEN_PREFIX = "<!--LUMO_PART_SEAM:";

export function createActiveRibbonStart(): ThinkingRibbonState {
  return {
    firewall: { status: "active", detail: "Scanning Indian PII vault" },
    memory: { status: "idle" },
    route: { status: "idle" },
    search: { status: "idle" },
    model: { status: "idle" },
  };
}

export function extractRoutingReasonLine(parsed: Record<string, unknown> | null | undefined): string | null {
  if (!parsed) return null;
  const direct = parsed.routing_reason_line;
  if (typeof direct === "string" && direct.trim()) return direct.trim();

  const switched = Boolean(parsed.switched || parsed.model_switched);
  const reqModel = String(parsed.requested_model || "").trim();
  const selModel = String(parsed.selected_model || parsed.model || parsed.model_id || "").trim();
  if (!switched && (!reqModel || !selModel || reqModel === selModel)) {
    return null;
  }

  const label = String(parsed.display_name || selModel || "LUMO").trim();
  const reason = String(parsed.routing_reason || parsed.reason || "this request needs deeper reasoning").trim();
  return `${label}, because ${reason.replace(/\.$/, "")}.`;
}

/**
 * Pure, allocation-light SSE event reducer for the 5-stage Thinking Ribbon.
 * Never resets completed stages when streaming tokens arrive.
 */
export function reduceRibbonEvent(
  prev: ThinkingRibbonState,
  eventName: string,
  parsed: Record<string, unknown> | null | undefined
): ThinkingRibbonState {
  const lat = typeof parsed?.latency_ms === "number" ? parsed.latency_ms : undefined;

  if (eventName === "pipeline_firewall") {
    const count = typeof parsed?.redacted_count === "number" ? parsed.redacted_count : 0;
    return {
      ...prev,
      firewall: {
        status: "done",
        latencyMs: lat,
        detail: count > 0 ? `${count} private item(s) vaulted` : "Clean prompt",
      },
      memory: prev.memory.status === "idle" ? { status: "active" } : prev.memory,
    };
  }

  if (eventName === "pipeline_memory") {
    const memCount = Number(parsed?.count || parsed?.memories_used || 0);
    return {
      ...prev,
      firewall: prev.firewall.status === "done" ? prev.firewall : { status: "done" },
      memory: {
        status: "done",
        latencyMs: lat,
        detail: memCount > 0 ? `Used ${memCount} memories` : "Memory checked",
      },
      route: prev.route.status === "idle" ? { status: "active" } : prev.route,
    };
  }

  if (eventName === "pipeline_routing" || eventName === "pipeline_failover") {
    const modelLabel = String(parsed?.display_name || parsed?.selected_model || parsed?.model || "Model");
    return {
      ...prev,
      firewall: prev.firewall.status === "done" ? prev.firewall : { status: "done" },
      memory: prev.memory.status === "done" ? prev.memory : { status: "done" },
      route: {
        status: "done",
        latencyMs: lat,
        detail: `Routed to ${modelLabel}`,
      },
      search: prev.search.status === "idle" ? { status: "active" } : prev.search,
    };
  }

  if (eventName === "sources") {
    const isOffline = Boolean(parsed?.offline || parsed?.web_search_offline);
    const list = Array.isArray(parsed?.sources)
      ? parsed.sources
      : Array.isArray(parsed?.items)
        ? parsed.items
        : [];
    return {
      ...prev,
      firewall: prev.firewall.status === "done" ? prev.firewall : { status: "done" },
      memory: prev.memory.status === "done" ? prev.memory : { status: "done" },
      route: prev.route.status === "done" ? prev.route : { status: "done" },
      search: isOffline
        ? { status: "offline", detail: "Web search offline" }
        : { status: "done", latencyMs: lat, detail: `${list.length} sources` },
      model: prev.model.status === "idle" ? { status: "active" } : prev.model,
    };
  }

  if (eventName === "token" || eventName === "delta" || eventName === "chunk" || eventName === "reasoning") {
    if (prev.model.status === "active") return prev;
    return {
      ...prev,
      firewall: prev.firewall.status === "done" ? prev.firewall : { status: "done" },
      memory: prev.memory.status === "done" ? prev.memory : { status: "done" },
      route: prev.route.status === "done" ? prev.route : { status: "done" },
      search: prev.search.status === "idle" || prev.search.status === "active"
        ? { status: "done", detail: "Direct answer" }
        : prev.search,
      model: { status: "active", detail: "Streaming tokens" },
    };
  }

  if (eventName === "continuation") {
    const part = Number(parsed?.part || 2);
    return {
      ...prev,
      model: { status: "active", detail: `Continuing Part ${part}` },
    };
  }

  if (eventName === "done" || eventName === "pipeline_complete") {
    return {
      firewall: prev.firewall.status === "done" ? prev.firewall : { status: "done" },
      memory: prev.memory.status === "done" ? prev.memory : { status: "done" },
      route: prev.route.status === "done" ? prev.route : { status: "done" },
      search: prev.search.status === "offline" ? prev.search : { status: "done", detail: prev.search.detail },
      model: { status: "done", latencyMs: lat, detail: "Complete" },
    };
  }

  return prev;
}

export function extractFirewallSummary(parsed: Record<string, unknown> | null | undefined): FirewallSummary | null {
  if (!parsed) return null;
  const src = (typeof parsed.firewall === "object" && parsed.firewall !== null
    ? parsed.firewall
    : parsed) as Record<string, unknown>;
  const count = Number(src.redacted_count || 0);
  if (!Number.isFinite(count) || count <= 0) return null;
  const rawCats = Array.isArray(src.categories) ? src.categories : [];
  return {
    redacted_count: count,
    categories: rawCats
      .filter((c): c is Record<string, unknown> => typeof c === "object" && c !== null)
      .map((c) => ({
        code: String(c.code || "PII"),
        label: String(c.label || c.code || "Private item"),
        count: Number(c.count || 1),
      })),
    vault_ephemeral: true,
    latency_ms: typeof src.latency_ms === "number" ? src.latency_ms : undefined,
  };
}

export interface LedgerEntryRecord {
  message_id: string;
  conversation_id: string;
  role: "user" | "assistant";
  content: string;
  status: "streaming" | "partial" | "complete" | "aborted";
  model_id: string;
  finish_reason: string;
  continuation_count: number;
  routing_reason?: string | null;
  firewall_summary?: FirewallSummary;
  sources?: Array<Record<string, unknown>>;
  updated_at?: string;
}

export async function persistLedgerCheckpoint(payload: Partial<LedgerEntryRecord> & {
  message_id: string;
  conversation_id: string;
  content: string;
}): Promise<void> {
  try {
    await fetch("/api/lumo/ledger", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      keepalive: true,
      body: JSON.stringify({
        role: "assistant",
        status: "partial",
        model_id: "",
        finish_reason: "",
        continuation_count: 0,
        sources: [],
        firewall_summary: {},
        ...payload,
      }),
    });
  } catch {
    // non-fatal network backup
  }
}

export async function fetchConversationLedger(conversationId: string): Promise<LedgerEntryRecord[]> {
  if (!conversationId) return [];
  try {
    const res = await fetch(`/api/lumo/ledger?conversation_id=${encodeURIComponent(conversationId)}`, {
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    if (!res.ok) return [];
    const data = await res.json().catch(() => ({}));
    return Array.isArray(data?.entries) ? (data.entries as LedgerEntryRecord[]) : [];
  } catch {
    return [];
  }
}

export { INITIAL_RIBBON_STATE };
