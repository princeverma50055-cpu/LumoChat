"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { LUMO_BRAND, LUMO_OFFICIAL_MODELS } from "@lumo/types";
import { useAuth } from "@/context/AuthContext";
import { useSystemHealth } from "@/hooks/useSystemHealth";
import { Markdown } from "@/components/chat/Markdown";
import { MemoryManagerPanel } from "@/components/chat/MemoryManagerPanel";
import { HybridRouterPanel } from "@/components/chat/HybridRouterPanel";
import { PromptFirewallPanel } from "@/components/chat/PromptFirewallPanel";

interface FirewallTelemetry {
  enabled: boolean;
  decision: string;
  risk_score: number;
  vault_token_count: number;
  sanitized_preview?: string;
  findings?: Array<{ rule: string; severity: string; placeholder?: string | null }>;
}

interface MemoryTelemetry {
  enabled: boolean;
  recalled_count: number;
  recalled_items?: Array<{ id: string; category: string; content: string; pinned: boolean }>;
}

interface RoutingTelemetry {
  auto_routed: boolean;
  policy: string;
  complexity_score?: number;
  complexity_tier?: string;
  intent_domain?: string;
  selected_model: string;
  thinking_mode: string;
  cache_hit?: boolean;
  est_cost_savings_pct?: number;
  failover_triggered?: boolean;
  reasons?: string[];
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  firewall?: FirewallTelemetry;
  memory?: MemoryTelemetry;
  routing?: RoutingTelemetry;
  tokensRestored?: number;
  latencyMs?: number;
}

export default function UnifiedChatPage() {
  const { user } = useAuth();
  const { health } = useSystemHealth();

  // Pipeline Controls
  const [autoRoute, setAutoRoute] = useState(true);
  const [selectedModel, setSelectedModel] = useState("lumo-pro");
  const [thinkingMode, setThinkingMode] = useState("standard");
  const [routingPolicy, setRoutingPolicy] = useState("balanced");

  const [firewallEnabled, setFirewallEnabled] = useState(true);
  const [firewallPolicy, setFirewallPolicy] = useState("dpdp_india");
  const [memoryEnabled, setMemoryEnabled] = useState(true);

  // Active Inspector Drawers
  const [activeDrawer, setActiveDrawer] = useState<"none" | "memory" | "router" | "firewall">("none");

  // Conversation State
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingContent, setStreamingContent] = useState("");
  const [liveFirewall, setLiveFirewall] = useState<FirewallTelemetry | null>(null);
  const [liveMemory, setLiveMemory] = useState<MemoryTelemetry | null>(null);
  const [liveRouting, setLiveRouting] = useState<RoutingTelemetry | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const initialSentRef = useRef(false);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    setTimeout(() => setToastMsg((prev) => (prev === msg ? null : prev)), 3200);
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingContent]);

  const sendMessage = useCallback(
    async (overridePrompt?: string) => {
      const promptText = (overridePrompt ?? input).trim();
      if (!promptText || isStreaming) return;

      setErrorBanner(null);
      setIsStreaming(true);
      setStreamingContent("");
      setLiveFirewall(null);
      setLiveMemory(null);
      setLiveRouting(null);
      if (!overridePrompt) setInput("");

      const userMsg: ChatMessage = {
        id: "u-" + Date.now(),
        role: "user",
        content: promptText,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };
      const nextHistory = [...messages, userMsg];
      setMessages(nextHistory);

      const controller = new AbortController();
      abortRef.current = controller;

      let fwSnap: FirewallTelemetry | undefined;
      let memSnap: MemoryTelemetry | undefined;
      let routeSnap: RoutingTelemetry | undefined;
      let accumulated = "";

      try {
        const res = await fetch("/api/lumo/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
          body: JSON.stringify({
            prompt: promptText,
            history: nextHistory.slice(-14).map((m) => ({ role: m.role, content: m.content })),
            user_id: user?.id || "default",
            model_slug: autoRoute ? "auto" : selectedModel,
            thinking_level: autoRoute ? null : thinkingMode,
            auto_route: autoRoute,
            routing_policy: routingPolicy,
            firewall_enabled: firewallEnabled,
            firewall_policy: firewallPolicy,
            rehydrate_pii: true,
            memory_enabled: memoryEnabled,
            auto_extract_memory: memoryEnabled,
            memory_top_k: 6,
          }),
          signal: controller.signal,
        });

        if (!res.ok || !res.body) {
          const errJson = await res.json().catch(() => ({}));
          setErrorBanner(
            errJson?.detail || errJson?.error || "Chat request failed (HTTP " + res.status + ")."
          );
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

              if (currentEvent === "pipeline_firewall") {
                fwSnap = payload as FirewallTelemetry;
                setLiveFirewall(fwSnap);
                setMessages((prev) =>
                  prev.map((m) => (m.id === userMsg.id ? { ...m, firewall: fwSnap } : m))
                );
              } else if (currentEvent === "pipeline_memory") {
                memSnap = payload as MemoryTelemetry;
                setLiveMemory(memSnap);
              } else if (currentEvent === "pipeline_routing") {
                routeSnap = payload as RoutingTelemetry;
                setLiveRouting(routeSnap);
              } else if (currentEvent === "token" && typeof payload.delta === "string") {
                accumulated += payload.delta;
                setStreamingContent(accumulated);
              } else if (currentEvent === "pipeline_complete") {
                const finalText =
                  typeof payload.final_text === "string" && payload.final_text
                    ? payload.final_text
                    : accumulated;
                const assistantMsg: ChatMessage = {
                  id: "a-" + Date.now(),
                  role: "assistant",
                  content: finalText,
                  timestamp: new Date().toLocaleTimeString([], {
                    hour: "2-digit",
                    minute: "2-digit",
                  }),
                  firewall: fwSnap,
                  memory: memSnap,
                  routing: routeSnap,
                  tokensRestored: Number(payload.tokens_restored || 0),
                  latencyMs:
                    typeof payload.total_latency_ms === "number"
                      ? payload.total_latency_ms
                      : undefined,
                };
                setMessages((prev) => [...prev, assistantMsg]);
                setStreamingContent("");
                accumulated = "";
              } else if (currentEvent === "error") {
                setErrorBanner(payload.error || payload.code || "Pipeline error.");
              }
            } catch {}
          }
        }
      } catch (err) {
        if ((err as Error)?.name !== "AbortError") {
          setErrorBanner((err as Error)?.message || "Stream connection interrupted.");
        }
      } finally {
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [
      input,
      isStreaming,
      messages,
      user?.id,
      autoRoute,
      selectedModel,
      thinkingMode,
      routingPolicy,
      firewallEnabled,
      firewallPolicy,
      memoryEnabled,
    ]
  );

  // Pick up initial prompt from Landing Page if launched from there
  useEffect(() => {
    if (typeof window === "undefined" || initialSentRef.current) return;
    const savedModel = window.localStorage.getItem("lumo_selected_model");
    if (savedModel) setSelectedModel(savedModel);
    const savedThinking = window.localStorage.getItem("lumo_selected_thinking");
    if (savedThinking) setThinkingMode(savedThinking);

    const initialPrompt = window.sessionStorage.getItem("lumo_initial_prompt");
    if (initialPrompt && initialPrompt.trim()) {
      initialSentRef.current = true;
      window.sessionStorage.removeItem("lumo_initial_prompt");
      sendMessage(initialPrompt);
    }
  }, [sendMessage]);

  const isOnline = health.apiReachable && health.overallStatus === "OPERATIONAL";

  return (
    <div className="lumo-bg-obsidian min-h-screen p-3">
      <div className="mx-auto flex max-w-5xl flex-col gap-3">
        {/* Top Bar */}
        <header className="lumo-card-charcoal flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-3">
            <Link href="/" className="lumo-pill-dark">
              ← Hub
            </Link>
            <div>
              <h1 className="text-sm font-bold text-white">
                ✦ {LUMO_BRAND.productName} Unified Intelligence Chat
              </h1>
              <div className="text-xs text-zinc-400">
                PII Firewall → Cross-Chat Memory → Hybrid Auto-Router Pipeline
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="lumo-pill-dark text-xs">
              {isOnline ? "🟢 READY" : "🟠 MODEL NOT CONFIGURED"}
            </span>
            <button
              type="button"
              onClick={() => {
                setMessages([]);
                setStreamingContent("");
                setErrorBanner(null);
                showToast("New chat session started");
              }}
              className="lumo-btn-orange"
            >
              ＋ New Chat
            </button>
          </div>
        </header>

        {/* Live 3-Stage Pipeline Control Strip */}
        <section className="lumo-card-charcoal flex flex-wrap items-center justify-between gap-2 text-xs">
          {/* Stage 1: PII Firewall Toggle */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setFirewallEnabled((v) => !v)}
              className={firewallEnabled ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🔐 PII Firewall: {firewallEnabled ? "ON" : "OFF"}
            </button>
            {firewallEnabled && (
              <select
                value={firewallPolicy}
                onChange={(e) => setFirewallPolicy(e.target.value)}
                className="rounded-lg bg-zinc-900 px-2 py-1 text-xs text-white"
              >
                <option value="dpdp_india">DPDP India + Vault</option>
                <option value="enterprise_strict">Enterprise Strict</option>
                <option value="developer_safe">Dev Secrets Only</option>
                <option value="audit_only">Audit Only</option>
              </select>
            )}
            <button
              type="button"
              onClick={() =>
                setActiveDrawer((d) => (d === "firewall" ? "none" : "firewall"))
              }
              className="lumo-pill-dark"
            >
              Inspect Vault
            </button>
          </div>

          {/* Stage 2: Long-Term Memory Toggle */}
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setMemoryEnabled((v) => !v)}
              className={memoryEnabled ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🧠 Memory: {memoryEnabled ? "ON" : "OFF"}
            </button>
            <button
              type="button"
              onClick={() =>
                setActiveDrawer((d) => (d === "memory" ? "none" : "memory"))
              }
              className="lumo-pill-dark"
            >
              Manage
            </button>
          </div>

          {/* Stage 3: Hybrid Auto-Router Toggle */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setAutoRoute((v) => !v)}
              className={autoRoute ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🧭 {autoRoute ? "Auto-Router: ON" : "Manual Model"}
            </button>
            {autoRoute ? (
              <select
                value={routingPolicy}
                onChange={(e) => setRoutingPolicy(e.target.value)}
                className="rounded-lg bg-zinc-900 px-2 py-1 text-xs text-white"
              >
                <option value="balanced">Balanced</option>
                <option value="speed_first">Speed First</option>
                <option value="quality_first">Quality First</option>
                <option value="cost_saver">Cost Saver</option>
                <option value="cascade">Cascade</option>
              </select>
            ) : (
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="rounded-lg bg-zinc-900 px-2 py-1 text-xs text-white"
              >
                {LUMO_OFFICIAL_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.displayName}
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              onClick={() =>
                setActiveDrawer((d) => (d === "router" ? "none" : "router"))
              }
              className="lumo-pill-dark"
            >
              Telemetry
            </button>
          </div>
        </section>

        {/* Expandable Inspector Drawers */}
        {activeDrawer === "firewall" && (
          <PromptFirewallPanel
            modelSlug={selectedModel}
            onClose={() => setActiveDrawer("none")}
            onToast={showToast}
          />
        )}
        {activeDrawer === "memory" && (
          <MemoryManagerPanel
            userId={user?.id || "default"}
            onClose={() => setActiveDrawer("none")}
            onToast={showToast}
          />
        )}
        {activeDrawer === "router" && (
          <HybridRouterPanel
            onSelectModel={(slug) => {
              setSelectedModel(slug);
              setAutoRoute(false);
            }}
            onClose={() => setActiveDrawer("none")}
            onToast={showToast}
          />
        )}

        {/* Live Telemetry Pill Bar during/after turn */}
        {(liveFirewall || liveMemory || liveRouting) && (
          <div className="lumo-card-charcoal flex flex-wrap items-center gap-2 text-xs">
            {liveFirewall && (
              <span className="lumo-pill-dark">
                🔐 Firewall: <strong>{liveFirewall.decision}</strong> (Risk{" "}
                {liveFirewall.risk_score}/100 · {liveFirewall.vault_token_count} PII vaulted)
              </span>
            )}
            {liveMemory && (
              <span className="lumo-pill-dark">
                🧠 Memory: <strong>{liveMemory.recalled_count}</strong> recalled
              </span>
            )}
            {liveRouting && (
              <span className="lumo-pill-dark">
                🧭 Routed: <strong>{liveRouting.selected_model}</strong> (
                {liveRouting.thinking_mode.toUpperCase()}
                {typeof liveRouting.complexity_score === "number"
                  ? ` · Complexity ${liveRouting.complexity_score}/100`
                  : ""}
                {liveRouting.cache_hit ? " · CACHE HIT" : ""})
              </span>
            )}
          </div>
        )}

        {errorBanner && (
          <div
            style={{
              background: "rgba(239, 68, 68, 0.14)",
              border: "1px solid rgba(239, 68, 68, 0.45)",
              borderRadius: 12,
              padding: "10px 14px",
              color: "#FCA5A5",
              fontSize: 13,
            }}
          >
            {errorBanner}
          </div>
        )}

        {/* Conversation Thread */}
        <main className="lumo-card-charcoal flex min-h-[380px] flex-col gap-3">
          {messages.length === 0 && !streamingContent ? (
            <div className="my-auto space-y-3 py-8 text-center">
              <div className="text-base font-semibold text-white">
                Every message passes through LUMO&apos;s 3-Stage Intelligence Pipeline
              </div>
              <div className="mx-auto max-w-xl text-xs text-zinc-400">
                1. PII &amp; Secret Redaction Vault · 2. Semantic Cross-Chat Memory Recall · 3.
                Complexity-Aware Auto-Routing &amp; Failover
              </div>
              <div className="flex flex-wrap justify-center gap-2 pt-2">
                {[
                  "Remember that my stack is Next.js 15, FastAPI, and Neon pgvector.",
                  "Send payment receipt to prince@projectxhub.in for UPI prince@oksbi.",
                  "Design a distributed RAG microservice architecture with trade-offs.",
                ].map((sample) => (
                  <button
                    key={sample}
                    type="button"
                    onClick={() => sendMessage(sample)}
                    className="lumo-card-item text-xs"
                  >
                    {sample}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => (
              <div
                key={m.id}
                style={{
                  background:
                    m.role === "user"
                      ? "rgba(249, 115, 22, 0.10)"
                      : "rgba(15, 23, 42, 0.85)",
                  border: "1px solid rgba(255,255,255,0.09)",
                  borderRadius: 12,
                  padding: 12,
                }}
              >
                <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-bold text-orange-400">
                    {m.role === "user"
                      ? user?.profile?.display_name || "YOU"
                      : `LUMO (${m.routing?.selected_model || selectedModel})`}
                  </span>
                  <div className="flex flex-wrap items-center gap-2 text-zinc-400">
                    {m.role === "user" && m.firewall && (
                      <span>
                        🔐 {m.firewall.decision} ({m.firewall.vault_token_count} vaulted)
                      </span>
                    )}
                    {m.role === "assistant" && m.memory && m.memory.recalled_count > 0 && (
                      <span>🧠 {m.memory.recalled_count} memories</span>
                    )}
                    {m.role === "assistant" && (m.tokensRestored || 0) > 0 && (
                      <span className="text-emerald-400">
                        🔓 {m.tokensRestored} PII restored locally
                      </span>
                    )}
                    {m.latencyMs && <span>{(m.latencyMs / 1000).toFixed(2)}s</span>}
                    <span>{m.timestamp}</span>
                  </div>
                </div>
                {React.createElement(Markdown, {
                  content: m.content,
                  onToast: showToast,
                })}
              </div>
            ))
          )}

          {streamingContent && (
            <div
              style={{
                background: "rgba(15, 23, 42, 0.85)",
                border: "1px solid rgba(249, 115, 22, 0.35)",
                borderRadius: 12,
                padding: 12,
              }}
            >
              <div className="mb-1 text-xs font-bold text-orange-400">
                LUMO ({liveRouting?.selected_model || selectedModel}) · Streaming...
              </div>
              {React.createElement(Markdown, {
                content: streamingContent,
                isStreaming: true,
                onToast: showToast,
              })}
            </div>
          )}
          <div ref={bottomRef} />
        </main>

        {/* Composer */}
        <footer className="lumo-card-charcoal flex gap-2">
          <textarea
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                if (!isStreaming) sendMessage();
              }
            }}
            placeholder="Message LUMO (protected by PII Firewall, Long-Term Memory & Auto-Router)..."
            className="flex-1 rounded-xl bg-zinc-900 p-3 text-sm text-white"
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={() => {
                abortRef.current?.abort();
                setIsStreaming(false);
              }}
              style={{
                background: "#EF4444",
                color: "#FFF",
                borderRadius: 12,
                padding: "0 18px",
                fontWeight: 700,
              }}
            >
              Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={() => sendMessage()}
              className="lumo-btn-orange px-5 font-bold"
            >
              Send
            </button>
          )}
        </footer>

        {toastMsg && (
          <div className="fixed bottom-4 right-4 rounded-xl border border-orange-500/40 bg-zinc-900 px-4 py-2 text-xs text-white shadow-lg">
            {toastMsg}
          </div>
        )}
      </div>
    </div>
  );
}
