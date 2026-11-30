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
import { WorkspacesPanel } from "@/components/chat/WorkspacesPanel";
import { ChatBranchingPanel } from "@/components/chat/ChatBranchingPanel";
import { ContextCompressionPanel } from "@/components/chat/ContextCompressionPanel";
import { SlashWorkflowsPanel } from "@/components/chat/SlashWorkflowsPanel";
import { ArtifactsCanvasPanel } from "@/components/chat/ArtifactsCanvasPanel";
import { RepoAnalyzerPanel } from "@/components/chat/RepoAnalyzerPanel";
import { VoiceModePanel } from "@/components/chat/VoiceModePanel";
import { VisionDebuggerPanel } from "@/components/chat/VisionDebuggerPanel";
import { DataAnalystPanel } from "@/components/chat/DataAnalystPanel";
import { HybridRouterPanel } from "@/components/chat/HybridRouterPanel";
import { HallucinationCheckerPanel } from "@/components/chat/HallucinationCheckerPanel";
import { EvalArenaPanel } from "@/components/chat/EvalArenaPanel";
import { PromptFirewallPanel } from "@/components/chat/PromptFirewallPanel";
import { ModelHubPanel } from "@/components/chat/ModelHubPanel";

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
  const [showWorkspaces, setShowWorkspaces] = useState(false);
  const [showBranching, setShowBranching] = useState(false);
  const [showContext, setShowContext] = useState(false);
  const [showWorkflows, setShowWorkflows] = useState(false);
  const [showCanvas, setShowCanvas] = useState(false);
  const [showRepoAnalyzer, setShowRepoAnalyzer] = useState(false);
  const [showVoiceMode, setShowVoiceMode] = useState(false);
  const [showVisionDebug, setShowVisionDebug] = useState(false);
  const [showDataAnalyst, setShowDataAnalyst] = useState(false);
  const [showHybridRouter, setShowHybridRouter] = useState(false);
  const [showHallucination, setShowHallucination] = useState(false);
  const [showEvalArena, setShowEvalArena] = useState(false);
  const [showFirewall, setShowFirewall] = useState(false);
  const [showModelHub, setShowModelHub] = useState(false);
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
            <Link className="lumo-btn-orange" href="/chat">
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
            <button
              type="button"
              onClick={() => setShowWorkspaces((prev) => !prev)}
              className={showWorkspaces ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              📁 Workspaces
            </button>
            <button
              type="button"
              onClick={() => setShowBranching((prev) => !prev)}
              className={showBranching ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🌳 Branch Tree
            </button>
            <button
              type="button"
              onClick={() => setShowContext((prev) => !prev)}
              className={showContext ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🗜️ Context
            </button>
            <button
              type="button"
              onClick={() => setShowWorkflows((prev) => !prev)}
              className={showWorkflows ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              ⚡ /Workflows
            </button>
            <button
              type="button"
              onClick={() => setShowCanvas((prev) => !prev)}
              className={showCanvas ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🎨 Live Canvas
            </button>
            <button
              type="button"
              onClick={() => setShowRepoAnalyzer((prev) => !prev)}
              className={showRepoAnalyzer ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🔍 Repo Analyzer
            </button>
            <button
              type="button"
              onClick={() => setShowVoiceMode((prev) => !prev)}
              className={showVoiceMode ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🎙️ Voice Mode
            </button>
            <button
              type="button"
              onClick={() => setShowVisionDebug((prev) => !prev)}
              className={showVisionDebug ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              👁️ Vision Debug
            </button>
            <button
              type="button"
              onClick={() => setShowDataAnalyst((prev) => !prev)}
              className={showDataAnalyst ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              📊 Data Analyst
            </button>
            <button
              type="button"
              onClick={() => setShowHybridRouter((prev) => !prev)}
              className={showHybridRouter ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🧭 Auto-Router
            </button>
            <button
              type="button"
              onClick={() => setShowHallucination((prev) => !prev)}
              className={showHallucination ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🛡️ Fact Check
            </button>
            <button
              type="button"
              onClick={() => setShowEvalArena((prev) => !prev)}
              className={showEvalArena ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🏆 Eval Arena
            </button>
            <button
              type="button"
              onClick={() => setShowFirewall((prev) => !prev)}
              className={showFirewall ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🔐 PII Firewall
            </button>
            <button
              type="button"
              onClick={() => setShowModelHub((prev) => !prev)}
              className={showModelHub ? "lumo-btn-orange" : "lumo-pill-dark"}
            >
              🚀 Model Hub
            </button>
            <Link className="lumo-pill-dark" href="/profile">
              {user ? user.profile.display_name : "Profile"}
            </Link>
            <Link className="lumo-pill-dark" href="/settings">
              ⚙️ Settings
            </Link>
            <Link className="lumo-pill-dark" href="/terms">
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

        {showWorkspaces
          ? React.createElement(WorkspacesPanel, {
              userId: user?.id || "default",
              modelSlug: selectedModel,
              onClose: () => setShowWorkspaces(false),
            })
          : null}

        {showBranching
          ? React.createElement(ChatBranchingPanel, {
              userId: user?.id || "default",
              modelSlug: selectedModel,
              onClose: () => setShowBranching(false),
            })
          : null}

        {showContext
          ? React.createElement(ContextCompressionPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowContext(false),
            })
          : null}

        {showWorkflows
          ? React.createElement(SlashWorkflowsPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowWorkflows(false),
            })
          : null}

        {showCanvas
          ? React.createElement(ArtifactsCanvasPanel, {
              userId: user?.id || "default",
              modelSlug: selectedModel,
              onClose: () => setShowCanvas(false),
            })
          : null}

        {showRepoAnalyzer
          ? React.createElement(RepoAnalyzerPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowRepoAnalyzer(false),
            })
          : null}

        {showVoiceMode
          ? React.createElement(VoiceModePanel, {
              modelSlug: selectedModel,
              onClose: () => setShowVoiceMode(false),
            })
          : null}

        {showVisionDebug
          ? React.createElement(VisionDebuggerPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowVisionDebug(false),
            })
          : null}

        {showDataAnalyst
          ? React.createElement(DataAnalystPanel, {
              userId: user?.id || "default",
              modelSlug: selectedModel,
              onClose: () => setShowDataAnalyst(false),
            })
          : null}

        {showHybridRouter
          ? React.createElement(HybridRouterPanel, {
              onSelectModel: (slug: string) => {
                const found = LUMO_OFFICIAL_MODELS.find((m) => m.id === slug);
                if (found) selectModel(found.id, found.allowedThinkingModes);
              },
              onClose: () => setShowHybridRouter(false),
            })
          : null}

        {showHallucination
          ? React.createElement(HallucinationCheckerPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowHallucination(false),
            })
          : null}

        {showEvalArena
          ? React.createElement(EvalArenaPanel, {
              onClose: () => setShowEvalArena(false),
            })
          : null}

        {showFirewall
          ? React.createElement(PromptFirewallPanel, {
              modelSlug: selectedModel,
              onClose: () => setShowFirewall(false),
            })
          : null}

        {showModelHub
          ? React.createElement(ModelHubPanel, {
              onClose: () => setShowModelHub(false),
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
