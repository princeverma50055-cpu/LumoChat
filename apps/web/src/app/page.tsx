"use client";
import React, { useState, useEffect } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { LUMO_BRAND, LUMO_MODULES, LUMO_OFFICIAL_MODELS } from "@lumo/types";
import { useAuth } from "@/context/AuthContext";
import { useSystemHealth } from "@/hooks/useSystemHealth";
import { DeepResearchPanel } from "@/components/chat/DeepResearchPanel";
import { CouncilPanel } from "@/components/chat/CouncilPanel";
import { SchedulerPanel } from "@/components/chat/SchedulerPanel";
import { BrowserAgentPanel } from "@/components/chat/BrowserAgentPanel";
import { McpHubPanel } from "@/components/chat/McpHubPanel";
import { MemoryManagerPanel } from "@/components/chat/MemoryManagerPanel";

const PROMPTS = [
  "25% of 480 + (256 * 16) kitna hota hai?",
  "Search projectxhub.in and collect details.",
  "Write 10k lines story about a poor farmer.",
  "Design a production FastAPI + PostgreSQL architecture.",
];

export default function LandingPage() {
  const router = useRouter();
  const { user } = useAuth();
  const { health } = useSystemHealth();
  const [selectedModel, setSelectedModel] = useState("lumo-pro");
  const [thinkingMode, setThinkingMode] = useState("fast");
  const [searchQuery, setSearchQuery] = useState("");
  const [showDeepResearch, setShowDeepResearch] = useState(false);
  const [showCouncil, setShowCouncil] = useState(false);
  const [showScheduler, setShowScheduler] = useState(false);
  const [showBrowserAgent, setShowBrowserAgent] = useState(false);
  const [showMcpHub, setShowMcpHub] = useState(false);
  const [showMemory, setShowMemory] = useState(false);
  const [recentChats, setRecentChats] = useState([
    { id: "conv-1", title: "LUMO Architecture & Self-Hosted Setup", updatedAt: "Recent" },
  ]);

  useEffect(() => {
    if (typeof window !== "undefined") {
      const sm = window.localStorage.getItem("lumo_selected_model");
      if (sm && LUMO_OFFICIAL_MODELS.some((m) => m.id === sm)) setSelectedModel(sm);
      const rc = window.localStorage.getItem("lumo_saved_chats_v3");
      if (rc) {
        try {
          const p = JSON.parse(rc);
          if (Array.isArray(p) && p.length) setRecentChats(p.slice(0, 4));
        } catch {}
      }
    }
  }, []);

  const active = LUMO_OFFICIAL_MODELS.find((m) => m.id === selectedModel) || LUMO_OFFICIAL_MODELS[1];
  const isOnline = health.apiReachable && health.overallStatus === "OPERATIONAL";
  const statusLabel = isOnline ? "READY" : "MODEL NOT CONFIGURED";

  const selectModel = (id: string, modes: readonly string[]) => {
    setSelectedModel(id);
    if (!modes.includes(thinkingMode)) setThinkingMode(modes[0] || "fast");
    if (typeof window !== "undefined") window.localStorage.setItem("lumo_selected_model", id);
  };

  const launchPrompt = (txt: string) => {
    if (typeof window !== "undefined") {
      window.localStorage.setItem("lumo_selected_model", selectedModel);
      window.localStorage.setItem("lumo_selected_thinking", thinkingMode);
      window.sessionStorage.setItem("lumo_initial_prompt", txt);
    }
    router.push("/chat");
  };

  const mods = LUMO_MODULES.filter((m) =>
    (m.name + " " + m.description).toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <div className="lumo-bg-obsidian p-3">
      <div className="mx-auto max-w-5xl space-y-3">
        <header className="lumo-card-charcoal flex flex-wrap items-center justify-between gap-2">
          <div>
            <h1 className="text-base font-semibold text-white">
              ✦ {LUMO_BRAND.productName} — {LUMO_BRAND.tagline}
            </h1>
            <div className="text-xs text-zinc-300">
              {LUMO_BRAND.parentOrganization} • {LUMO_BRAND.founderAndOwner}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Link href="/chat" className="lumo-btn-orange">
              ＋ New Chat
            </Link>
            <button
              type="button"
              onClick={() => setShowDeepResearch((prev) => !prev)}
              className={showDeepResearch ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🔬 Deep Research
            </button>
            <button
              type="button"
              onClick={() => setShowCouncil((prev) => !prev)}
              className={showCouncil ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              ⚖️ AI Council
            </button>
            <button
              type="button"
              onClick={() => setShowScheduler((prev) => !prev)}
              className={showScheduler ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              ⏰ Auto Agents
            </button>
            <button
              type="button"
              onClick={() => setShowBrowserAgent((prev) => !prev)}
              className={showBrowserAgent ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🌐 Browser Agent
            </button>
            <button
              type="button"
              onClick={() => setShowMcpHub((prev) => !prev)}
              className={showMcpHub ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🔌 MCP Hub
            </button>
            <button
              type="button"
              onClick={() => setShowMemory((prev) => !prev)}
              className={showMemory ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🧠 Memory
            </button>
            <Link href="/profile" className="lumo-pill-dark">
              {user ? user.profile.display_name : "Profile"}
            </Link>
            <Link href="/settings" className="lumo-pill-dark">
              ⚙️ Settings
            </Link>
            <Link href="/terms" className="lumo-pill-dark">
              ❓ Help
            </Link>
          </div>
        </header>

        {showDeepResearch
          ? React.createElement(DeepResearchPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowDeepResearch(false),
            })
          : null}

        {showCouncil
          ? React.createElement(CouncilPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowCouncil(false),
            })
          : null}

        {showScheduler
          ? React.createElement(SchedulerPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowScheduler(false),
            })
          : null}

        {showBrowserAgent
          ? React.createElement(BrowserAgentPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowBrowserAgent(false),
            })
          : null}

        {showMcpHub
          ? React.createElement(McpHubPanel, {
              onClose: () => setShowMcpHub(false),
            })
          : null}

        {showMemory
          ? React.createElement(MemoryManagerPanel, {
              userId: user?.id || "default",
              onClose: () => setShowMemory(false),
            })
          : null}

        <div
          data-testid="lumo-honest-status-banner"
          className="lumo-card-charcoal flex flex-wrap items-center justify-between gap-2 text-xs"
        >
          <span>
            <strong>Runtime Status:</strong> {statusLabel} —{" "}
            {isOnline
              ? "Self-hosted inference connected"
              : "Self-hosted llama.cpp / vLLM server not configured"}
          </span>
          <span className="lumo-pill-dark">
            Active: {active.displayName} • Thinking: {thinkingMode.toUpperCase()}
          </span>
        </div>

        <section className="lumo-card-charcoal space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-white">
              FOUR OFFICIAL LUMO MODEL PROFILES
            </span>
            <div className="flex gap-2">
              {(["fast", "standard", "high"] as const).map((m) => {
                const ok = (active.allowedThinkingModes as readonly string[]).includes(m);
                return (
                  <button
                    key={m}
                    type="button"
                    disabled={!ok}
                    onClick={() => setThinkingMode(m)}
                    className={thinkingMode === m ? "lumo-btn-orange" : "lumo-pill-dark"}
                    style={{ opacity: ok ? 1 : 0.4 }}
                  >
                    {m.toUpperCase()}
                  </button>
                );
              })}
            </div>
          </div>
          <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
            {LUMO_OFFICIAL_MODELS.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => selectModel(m.id, m.allowedThinkingModes)}
                className={selectedModel === m.id ? "lumo-card-active" : "lumo-card-item"}
                style={{ textAlign: "left" }}
              >
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold">{m.displayName}</span>
                  <span className="lumo-pill-dark">{statusLabel}</span>
                </div>
                <div className="text-xs text-zinc-200">
                  {m.maxOutputTokens} Max Tokens • ~{m.targetLines} Lines ({m.checkpointMapping})
                </div>
              </button>
            ))}
          </div>
        </section>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <section className="lumo-card-charcoal space-y-2">
            <div className="text-xs font-semibold text-white">SUGGESTED PROMPTS</div>
            {PROMPTS.map((sp) => (
              <button
                key={sp}
                type="button"
                onClick={() => launchPrompt(sp)}
                className="lumo-card-item w-full text-xs"
                style={{ textAlign: "left" }}
              >
                {sp}
              </button>
            ))}
          </section>
          <section className="lumo-card-charcoal space-y-2">
            <div className="text-xs font-semibold text-white">SEARCH & RECENT CONVERSATIONS</div>
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="🔍 Filter modules or chats..."
              className="w-full rounded-lg p-2.5 text-xs"
            />
            {recentChats.map((c) => (
              <Link
                key={c.id}
                href="/chat"
                className="lumo-card-item flex items-center justify-between text-xs"
              >
                <span>💬 {c.title}</span>
                <span>{c.updatedAt}</span>
              </Link>
            ))}
          </section>
        </div>

        <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
          {mods.map((m) => (
            <Link
              key={m.id}
              href={m.id === "chat" ? "/chat" : m.route}
              className="lumo-card-item"
            >
              <div className="text-xs font-semibold text-white">{m.name}</div>
              <div className="text-xs text-zinc-400">{m.shortTitle}</div>
            </Link>
          ))}
        </div>
      </div>
    </div>
  );
}
