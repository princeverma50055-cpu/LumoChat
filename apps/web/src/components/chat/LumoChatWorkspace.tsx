"use client";

import React, { useState, useEffect, useRef, useMemo, useCallback } from "react";
import {
  ThinkingRibbon,
  PrivacyLockBadge,
  SocketRecoveryBar,
  useReducedMotion,
  ToolTraceList,
  CitationChips,
  ClaimVerificationBar,
  MemoryUsedPill,
  ConnectorConnectRow,
  ConnectorConfirmCards,
  LivingOrb,
  VoiceSheet,
  useNeuralVoiceEngine,
  ScheduledTasksCard,
  ReducedMotionToggle,
  HinglishQuickPrompts,
} from "./motion";
import { useRouter } from "next/navigation";
import { LUMO_OFFICIAL_MODELS } from "@lumo/types";
import type { ThemeMode } from "@lumo/types";
import { useTheme } from "@/context/ThemeContext";
import { useAuth } from "@/context/AuthContext";
import {
  ChatAttachment,
  ChatMessageNode,
  ResponseLengthMode,
  useLumoChat,
} from "../../hooks/useLumoChat";
import {
  compressImageFileToDataUrl,
  LiveVoiceLang,
  LiveVoicePersonaId,
  useLumoLiveVoice,
} from "../../hooks/useLumoLiveVoice";
import { LumoProToolbar, enhanceRoughPrompt, exportChatAsMarkdown, type ResponseTone } from "./LumoProSuite";
import {
  IN_CHAT_TOOL_PLACEHOLDERS,
  isNaturalFileCreationPrompt,
  isNaturalImageGenerationPrompt,
  useLumoInChatTools,
} from "../../hooks/useLumoInChatTools";
import { BranchSelector } from "./BranchSelector";

// All 20 LUMO Studio Feature Panels
import { DeepResearchPanel } from "./DeepResearchPanel";
import { CouncilPanel } from "./CouncilPanel";
import { SchedulerPanel } from "./SchedulerPanel";
import { BrowserAgentPanel } from "./BrowserAgentPanel";
import { McpHubPanel } from "./McpHubPanel";
import { MemoryManagerPanel } from "./MemoryManagerPanel";
import { WorkspacesPanel } from "./WorkspacesPanel";
import { ChatBranchingPanel } from "./ChatBranchingPanel";
import { ContextCompressionPanel } from "./ContextCompressionPanel";
import { SlashWorkflowsPanel } from "./SlashWorkflowsPanel";
import { ArtifactsCanvasPanel } from "./ArtifactsCanvasPanel";
import { RepoAnalyzerPanel } from "./RepoAnalyzerPanel";
import { VoiceModePanel } from "./VoiceModePanel";
import { VisionDebuggerPanel } from "./VisionDebuggerPanel";
import { DataAnalystPanel } from "./DataAnalystPanel";
import { HybridRouterPanel } from "./HybridRouterPanel";
import { HallucinationCheckerPanel } from "./HallucinationCheckerPanel";
import { EvalArenaPanel } from "./EvalArenaPanel";
import { PromptFirewallPanel } from "./PromptFirewallPanel";
import { ModelHubPanel } from "./ModelHubPanel";

/* ============================================================================
   TYPES & CONSTANTS
   ============================================================================ */

type VoiceTypingStage = "idle" | "recording" | "preview";

type StudioToolId =
  | "deep_research"
  | "council"
  | "scheduler"
  | "browser_agent"
  | "mcp_hub"
  | "memory"
  | "workspaces"
  | "branching"
  | "context"
  | "workflows"
  | "canvas"
  | "repo_analyzer"
  | "voice_mode"
  | "vision_debug"
  | "data_analyst"
  | "hybrid_router"
  | "hallucination"
  | "eval_arena"
  | "firewall"
  | "model_hub"
  | "file_creator"
  | "image_gen";

type VisualTheme = "default" | "research" | "canvas" | "council" | "shield" | "data";

interface StudioToolMeta {
  id: StudioToolId;
  num: number;
  icon: string;
  label: string;
  shortDesc: string;
  category: "agents" | "memory" | "studio" | "trust";
}

interface AutoDetectedFeature {
  toolId: StudioToolId;
  icon: string;
  label: string;
  reason: string;
  visualTheme: VisualTheme;
}

interface InteractivePollOption {
  id: string;
  title: string;
  summary: string;
  recommended?: boolean;
}

interface InteractivePoll {
  question: string;
  options: InteractivePollOption[];
}

interface SmartFollowUpAction {
  id: string;
  icon: string;
  label: string;
  kind: "prompt" | "tool";
  prompt?: string;
  toolId?: StudioToolId;
}

interface InlineFactCheckResult {
  trustScore: number;
  grade: string;
  contradicted: number;
  totalClaims: number;
}

interface PipelineRunBadge {
  firewallDecision?: string;
  piiVaulted?: number;
  memoryRecalled?: number;
  routedModel?: string;
  complexityScore?: number;
  autoAppliedFeature?: string;
}

interface LumoModelCard {
  id: string;
  displayName: string;
  badge: string;
  description: string;
  contextWindow: string;
  maxOutputTokens: number;
  allowedThinkingModes: string[];
  available: boolean;
  primaryProvider: string;
  primaryModel: string;
  fallbackChain: string;
  strengths: string;
}

const CODE_FENCE = "\u0060\u0060\u0060";
const FENCE_SPLIT_RE = new RegExp(
  "(" + CODE_FENCE + "[\\s\\S]*?" + CODE_FENCE + "|" + CODE_FENCE + "[\\s\\S]*$)",
  "g"
);
const INLINE_MD_RE = new RegExp(
  "(\u0060[^\u0060]+\u0060|\\*\\*[^*]+\\*\\*|\\*[^*]+\\*|\\[[^\\]]+\\]\\(https?:\\/\\/[^)]+\\))",
  "g"
);
const INLINE_LINK_RE = new RegExp("^\\[([^\\]]+)\\]\\((https?:\\/\\/[^)]+)\\)$");

const STUDIO_TOOLS: StudioToolMeta[] = [
  // Group 1: Agents & Research (1-5)
  { id: "deep_research", num: 1, icon: "🔬", label: "Deep Research", shortDesc: "Multi-step web research with inline citations", category: "agents" },
  { id: "council", num: 2, icon: "⚖️", label: "AI Council", shortDesc: "Multi-agent expert debate & verdict synthesis", category: "agents" },
  { id: "scheduler", num: 3, icon: "⏰", label: "Auto Agents", shortDesc: "Cron-scheduled background research & alerts", category: "agents" },
  { id: "browser_agent", num: 4, icon: "🌐", label: "Browser Agent", shortDesc: "SSRF-safe headless browsing & screenshots", category: "agents" },
  { id: "mcp_hub", num: 5, icon: "🔌", label: "MCP Hub", shortDesc: "JSON-RPC 2.0 connectors for GitHub, SQL & APIs", category: "agents" },

  // Group 2: Memory & Chat Power (6-10)
  { id: "memory", num: 6, icon: "🧠", label: "Long-Term Memory", shortDesc: "Cross-chat semantic recall & pinned facts", category: "memory" },
  { id: "workspaces", num: 7, icon: "📁", label: "RAG Workspaces", shortDesc: "Project folders with chunked doc Q&A", category: "memory" },
  { id: "branching", num: 8, icon: "🌳", label: "Branch Tree", shortDesc: "Parallel chat forks, LCA diff & Mermaid tree", category: "memory" },
  { id: "context", num: 9, icon: "🗜️", label: "Context Compress", shortDesc: "Token budget optimizer & code-safe digest", category: "memory" },
  { id: "workflows", num: 10, icon: "⚡", label: "/Slash Workflows", shortDesc: "Reusable multi-step /command pipelines", category: "memory" },

  // Group 3: Code, Multimodal & Data (11-15)
  { id: "canvas", num: 11, icon: "🎨", label: "Live Canvas", shortDesc: "Sandboxed HTML/SVG/Mermaid/React preview", category: "studio" },
  { id: "repo_analyzer", num: 12, icon: "🔍", label: "Repo Analyzer", shortDesc: "GitHub tree indexer, bug scan & PR patches", category: "studio" },
  { id: "voice_mode", num: 13, icon: "🎙️", label: "Pro Voice Mode", shortDesc: "Realistic Hindi/Hinglish/EN neural voice studio", category: "studio" },
  { id: "vision_debug", num: 14, icon: "👁️", label: "Vision Debugger", shortDesc: "Ctrl+V error screenshot fixer & UI-to-code", category: "studio" },
  { id: "data_analyst", num: 15, icon: "📊", label: "Data Analyst", shortDesc: "CSV/Excel/JSON charts & Python sandbox", category: "studio" },

  // Group 4: Routing, Trust & Infra (16-20)
  { id: "hybrid_router", num: 16, icon: "🧭", label: "Auto-Router", shortDesc: "Complexity classifier, cache & circuit breaker", category: "trust" },
  { id: "hallucination", num: 17, icon: "🛡️", label: "Fact Checker", shortDesc: "Claim-by-claim NLI grounding & auto-rewrite", category: "trust" },
  { id: "eval_arena", num: 18, icon: "🏆", label: "Eval Arena", shortDesc: "Side-by-side LLM battle, Blind ELO & rubrics", category: "trust" },
  { id: "firewall", num: 19, icon: "🔐", label: "PII Firewall", shortDesc: "DPDP PII vault & prompt injection guard", category: "trust" },
  { id: "model_hub", num: 20, icon: "🚀", label: "Model Hub", shortDesc: "VRAM calculator & 1-click GPU cluster deploy", category: "trust" },
  { id: "file_creator", num: 21, icon: "📄", label: "Create Any File", shortDesc: "Research & generate downloadable PDF, DOCX, XLSX, PPTX, CSV, TXT, ZIP", category: "studio" },
  { id: "image_gen", num: 22, icon: "🖼️", label: "Image Studio", shortDesc: "Generate & edit HD images, logos, posters & thumbnails in chat", category: "studio" },
];

const STUDIO_CATEGORY_LABELS: Record<StudioToolMeta["category"], string> = {
  agents: "Agents & Research (1–5)",
  memory: "Memory & Chat Power (6–10)",
  studio: "Code, Multimodal & Data (11–15)",
  trust: "Routing, Trust & Infra (16–20)",
};

const QUICK_SLASH_COMMANDS = [
  { cmd: "/audit", hint: "Code & OWASP security audit" },
  { cmd: "/fix-ts", hint: "Next.js 15 & TypeScript error fix" },
  { cmd: "/hinglish-post", hint: "Viral Hinglish LinkedIn/X post" },
  { cmd: "/arch", hint: "Production system architecture" },
  { cmd: "/sql-opt", hint: "PostgreSQL + pgvector query optimizer" },
  { cmd: "/pitch", hint: "10-slide startup pitch blueprint" },
];

// Official 4-tier LUMO Neural Core profiles
const DEFAULT_LUMO_MODELS: LumoModelCard[] = [
  {
    id: "lumo-lite",
    displayName: "LUMO Lite",
    badge: "Fast • 4K tok",
    description: "Fast, concise responses for everyday questions, voice talk, and quick coding (up to 4K tokens).",
    contextWindow: "128K context",
    maxOutputTokens: 4096,
    allowedThinkingModes: ["fast", "standard"],
    available: true,
    primaryProvider: "LUMO Neural Core",
    primaryModel: "lumo-neural-v3",
    fallbackChain: "Up to 4,096 output tokens + auto-continuation",
    strengths: "Fast everyday Q&A, voice & quick snippets",
  },
  {
    id: "lumo-pro",
    displayName: "LUMO Pro",
    badge: "Balanced • 16K tok",
    description: "Advanced coding, debugging, vision analysis, and full-length answers (up to 16K tokens).",
    contextWindow: "128K context",
    maxOutputTokens: 16384,
    allowedThinkingModes: ["fast", "standard", "high"],
    available: true,
    primaryProvider: "LUMO Neural Core",
    primaryModel: "lumo-neural-v3",
    fallbackChain: "Up to 16,384 output tokens + seamless continuation",
    strengths: "Advanced coding, vision & explanations",
  },
  {
    id: "lumo-pro-ultra",
    displayName: "LUMO Pro Ultra",
    badge: "Deep • 32K tok",
    description: "Complex programming, deep reasoning, and large multi-file generation (up to 32K tokens).",
    contextWindow: "128K context",
    maxOutputTokens: 32768,
    allowedThinkingModes: ["standard", "high"],
    available: true,
    primaryProvider: "LUMO Neural Core",
    primaryModel: "lumo-neural-v3",
    fallbackChain: "Up to 32,768 output tokens + multi-part continuation",
    strengths: "Complex programming & deep reasoning",
  },
];

const EXT_MAP: Record<string, string> = {
  python: "py", py: "py", javascript: "js", js: "js", typescript: "ts", ts: "ts",
  tsx: "tsx", jsx: "jsx", html: "html", css: "css", json: "json", sql: "sql",
  bash: "sh", sh: "sh", java: "java", c: "c", cpp: "cpp", "c++": "cpp",
  go: "go", rust: "rs", php: "php", yaml: "yml", markdown: "md", md: "md",
  svg: "svg", mermaid: "mmd",
};

const CANVAS_PREVIEWABLE_LANGS = new Set(["html", "svg", "mermaid", "jsx", "tsx"]);
const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024;

/* ============================================================================
   AUTO-FEATURE DETECTOR, INTERACTIVE POLL BUILDER & SMART FOLLOW-UP ENGINE
   ============================================================================ */

function detectAutoFeature(
  text: string,
  attachments: ChatAttachment[]
): AutoDetectedFeature | null {
  const clean = (text || "").trim();
  const lower = clean.toLowerCase();

  if (attachments.some((a) => a.type === "image")) {
    return {
      toolId: "vision_debug",
      icon: "👁️",
      label: "Vision Debug",
      reason: "Image attached — Visual analysis & UI/error inspection ready",
      visualTheme: "canvas",
    };
  }
  if (
    attachments.some((a) => /\.(csv|tsv|xlsx|xls|json)$/i.test(a.name)) ||
    /\b(csv|dataset|chart|graph|revenue|excel|dataframe|plot|analyze data)\b/i.test(lower)
  ) {
    return {
      toolId: "data_analyst",
      icon: "📊",
      label: "Data Analyst",
      reason: "Tabular/chart intent detected — Python sandbox & visuals",
      visualTheme: "data",
    };
  }
  if (clean.startsWith("/")) {
    return {
      toolId: "workflows",
      icon: "⚡",
      label: "/Workflow",
      reason: "Slash workflow command detected",
      visualTheme: "default",
    };
  }
  if (lower.includes("github.com/")) {
    return {
      toolId: "repo_analyzer",
      icon: "🔍",
      label: "Repo Analyzer",
      reason: "GitHub repository URL detected — deep code audit ready",
      visualTheme: "research",
    };
  }
  if (
    /\b(in dono|dono me se|dono mein se|konsa sahi|kaun sa sahi|which is better|which one|compare|vs\.?|versus|option a|option b|choose between|pros and cons)\b/i.test(
      lower
    )
  ) {
    return {
      toolId: "council",
      icon: "⚖️",
      label: "Compare & Poll",
      reason: "Decision query — interactive option poll & AI Council enabled",
      visualTheme: "council",
    };
  }
  if (
    /\b(build ui|landing page|html|react component|dashboard|canvas|diagram|mermaid|svg|animation)\b/i.test(
      lower
    )
  ) {
    return {
      toolId: "canvas",
      icon: "🎨",
      label: "Live Canvas",
      reason: "Interactive UI/diagram request — Live Canvas preview ready",
      visualTheme: "canvas",
    };
  }
  if (
    /\b(deep research|latest news|search web|citations|market report|in-depth report|comprehensive research)\b/i.test(
      lower
    )
  ) {
    return {
      toolId: "deep_research",
      icon: "🔬",
      label: "Deep Research",
      reason: "Multi-source research intent — citation synthesis enabled",
      visualTheme: "research",
    };
  }
  if (/\b(aadhaar|pan card|upi|secret key|api key|password|redact|pii)\b/i.test(lower)) {
    return {
      toolId: "firewall",
      icon: "🔐",
      label: "PII Shield",
      reason: "Sensitive PII pattern detected — Zero-Trust Vault active",
      visualTheme: "shield",
    };
  }
  return null;
}

function buildInteractivePoll(
  userPrompt: string,
  assistantReply: string
): InteractivePoll | null {
  const combined = `${userPrompt}\n${assistantReply}`;
  const isDecisionPrompt =
    /\b(in dono|dono me se|dono mein se|konsa sahi|kaun sa sahi|which is better|which one|compare|vs\.?|versus|option [a1]|choose between|best approach|prefer)\b/i.test(
      userPrompt
    );
  if (!isDecisionPrompt) return null;

  const vsMatch = userPrompt.match(
    /([A-Za-z0-9.+#\- ]{2,34}?)\s+(?:vs\.?|versus|or|ya)\s+([A-Za-z0-9.+#\- ]{2,34})/i
  );

  const optionMatches = Array.from(
    assistantReply.matchAll(
      /(?:^|\n)\s*(?:\*\*)?(?:Option\s*[A-C1-3]|Approach\s*[1-3]|[1-3]\.)\s*[:\-)]?\s*([^\n*]{4,60})/gi
    )
  ).slice(0, 3);

  let options: InteractivePollOption[] = [];

  if (vsMatch) {
    const a = vsMatch[1].trim();
    const b = vsMatch[2].trim().replace(/[?.!,]+$/, "");
    const replyLower = assistantReply.toLowerCase();
    options = [
      {
        id: "opt-a",
        title: a,
        summary: `Proceed deeper with ${a} (implementation plan & code)`,
        recommended:
          replyLower.includes("recommend") && replyLower.indexOf(a.toLowerCase()) >= 0,
      },
      {
        id: "opt-b",
        title: b,
        summary: `Proceed deeper with ${b} (implementation plan & code)`,
      },
      {
        id: "opt-hybrid",
        title: `Hybrid (${a} + ${b})`,
        summary: "Combine the strengths of both approaches",
      },
    ];
  } else if (optionMatches.length >= 2) {
    options = optionMatches.map((m, idx) => ({
      id: `opt-${idx + 1}`,
      title: m[1].trim().replace(/\*+/g, ""),
      summary: `Choose Option ${idx + 1} and build next step`,
      recommended: idx === 0,
    }));
  } else if (combined.length > 20) {
    options = [
      {
        id: "opt-a",
        title: "Option A — Recommended Path",
        summary: "Go with the primary recommended answer and implement it",
        recommended: true,
      },
      {
        id: "opt-b",
        title: "Option B — Alternative Path",
        summary: "Explore the alternative option with trade-offs & code",
      },
    ];
  }

  if (options.length < 2) return null;
  return {
    question: "Kaunsa option lock karke aage proceed karna hai?",
    options,
  };
}

function buildSmartFollowUps(
  assistantReply: string,
  userPrompt: string
): SmartFollowUpAction[] {
  const actions: SmartFollowUpAction[] = [];
  const hasCode = assistantReply.includes(CODE_FENCE);
  const lower = (assistantReply + " " + userPrompt).toLowerCase();

  actions.push({
    id: "proceed",
    icon: "➡️",
    label: "Proceed Step-by-Step",
    kind: "prompt",
    prompt: "Aage proceed karo — next step ka complete actionable implementation do.",
  });

  if (hasCode) {
    actions.push({
      id: "canvas",
      icon: "🎨",
      label: "Open in Live Canvas",
      kind: "tool",
      toolId: "canvas",
    });
    actions.push({
      id: "audit",
      icon: "🔍",
      label: "Security & Bug Audit",
      kind: "prompt",
      prompt: "Is code ka production security, edge-cases aur performance audit karo.",
    });
  } else {
    actions.push({
      id: "code",
      icon: "💻",
      label: "Generate Production Code",
      kind: "prompt",
      prompt: "Is solution ka complete production-ready code bana kar do.",
    });
  }

  if (/\b(vs|compare|option|better|choice|decision)\b/i.test(lower)) {
    actions.push({
      id: "council",
      icon: "⚖️",
      label: "Debate in AI Council",
      kind: "tool",
      toolId: "council",
    });
  } else {
    actions.push({
      id: "factcheck",
      icon: "🛡️",
      label: "Verify Claims",
      kind: "tool",
      toolId: "hallucination",
    });
  }

  actions.push({
    id: "hinglish",
    icon: "✨",
    label: "Short Hinglish Summary",
    kind: "prompt",
    prompt: "Is poore answer ko 5 crisp Hinglish bullet points mein summarize karo.",
  });

  return actions.slice(0, 4);
}

/* ============================================================================
   ANIMATED NEURAL THINKING VISUALIZER (Stage-Aware & Context-Themed)
   ============================================================================ */

const THEME_ACCENTS: Record<VisualTheme, { primary: string; secondary: string; label: string }> = {
  default: { primary: "#3b82f6", secondary: "#818cf8", label: "Neural Synthesis" },
  research: { primary: "#06b6d4", secondary: "#38bdf8", label: "Deep Research Scan" },
  canvas: { primary: "#f97316", secondary: "#fbbf24", label: "Interactive Canvas" },
  council: { primary: "#a855f7", secondary: "#ec4899", label: "Multi-Agent Council" },
  shield: { primary: "#22c55e", secondary: "#10b981", label: "Zero-Trust Shield" },
  data: { primary: "#eab308", secondary: "#f97316", label: "Data & Analytics" },
};

const NeuralThinkingVisualizer: React.FC<{
  themeKey: VisualTheme;
  stageLabel: string;
  firewallEnabled: boolean;
  memoryEnabled: boolean;
  autoRouteEnabled: boolean;
  activeStageIndex: number;
  engineLabel?: string;
}> = ({
  themeKey,
  stageLabel,
  firewallEnabled,
  memoryEnabled,
  autoRouteEnabled,
  activeStageIndex,
  engineLabel,
}) => {
  const accent = THEME_ACCENTS[themeKey] || THEME_ACCENTS.default;
  const stages = [
    { icon: "🔐", label: "Shield", active: firewallEnabled },
    { icon: "🧠", label: "Memory", active: memoryEnabled },
    { icon: "🧭", label: "Router", active: autoRouteEnabled },
    { icon: "✦", label: accent.label, active: true },
  ];

  return (
    <div
      className="lumo-anim-msg-ai"
      style={{
        padding: "14px 16px",
        borderRadius: 16,
        background: "var(--lumo-bg-surface)",
        border: `1px solid ${accent.primary}44`,
        display: "flex",
        flexDirection: "column",
        gap: 10,
        boxShadow: `0 8px 26px ${accent.primary}18`,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
        {themeKey === "data" ? (
          <div style={{ display: "flex", alignItems: "flex-end", gap: 3, height: 28, width: 32 }}>
            {[0, 1, 2, 3].map((b) => (
              <div
                key={b}
                className="lumo-eq-bar"
                style={{
                  width: 5,
                  borderRadius: 3,
                  background: accent.primary,
                  animationDelay: `${b * 0.14}s`,
                }}
              />
            ))}
          </div>
        ) : (
          <div style={{ position: "relative", width: 34, height: 34, flexShrink: 0 }}>
            <svg width="34" height="34" viewBox="0 0 36 36">
              <circle
                cx="18"
                cy="18"
                r="15"
                fill="none"
                stroke={accent.primary}
                strokeWidth="2.4"
                strokeDasharray="28 18"
                className="lumo-orbit-cw"
              />
              <circle
                cx="18"
                cy="18"
                r="9.5"
                fill="none"
                stroke={accent.secondary}
                strokeWidth="2"
                strokeDasharray="16 14"
                className="lumo-orbit-ccw"
              />
              <circle cx="18" cy="18" r="3.5" fill={accent.primary} className="lumo-core-pulse" />
            </svg>
          </div>
        )}

        <div style={{ flex: 1 }}>
          <div style={{ fontSize: 13.5, fontWeight: 700, color: accent.primary }}>
            {stageLabel || "LUMO is thinking…"}
          </div>
          <div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 1 }}>
            {engineLabel || "LUMO Neural Core • Thinking & live streaming"}
          </div>
        </div>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {stages.map((st, idx) => {
          const isCurrent = idx === activeStageIndex;
          const isDone = idx < activeStageIndex;
          return (
            <span
              key={st.label}
              className={isCurrent ? "lumo-stage-shimmer" : undefined}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 4,
                padding: "3px 9px",
                borderRadius: 999,
                fontSize: 11,
                fontWeight: 600,
                opacity: st.active ? 1 : 0.4,
                background: isCurrent
                  ? `${accent.primary}22`
                  : isDone
                  ? "rgba(34, 197, 94, 0.14)"
                  : "var(--lumo-bg-elevated)",
                border: `1px solid ${
                  isCurrent
                    ? accent.primary
                    : isDone
                    ? "rgba(34, 197, 94, 0.45)"
                    : "var(--lumo-border-subtle)"
                }`,
                color: isCurrent
                  ? accent.primary
                  : isDone
                  ? "#4ade80"
                  : "var(--lumo-text-muted)",
                transition: "all 0.25s ease",
              }}
            >
              <span>{isDone ? "✓" : st.icon}</span>
              <span>{st.label}</span>
            </span>
          );
        })}
      </div>
    </div>
  );
};

/* ============================================================================
   SUB-COMPONENT: CODE BLOCK CARD (Copy, Download, Collapse, Fullscreen, Canvas)
   ============================================================================ */



interface LumoImagePayload {
  image_id?: string; filename: string; aspect_ratio?: string;
  size_kb?: number; download_url?: string; data_url: string; prompt?: string;
}

const ImageArtifactCard: React.FC<{ payloadJson: string; onToast: (msg: string) => void }> = ({ payloadJson, onToast }) => {
  let meta: LumoImagePayload | null = null;
  try { meta = JSON.parse(payloadJson) as LumoImagePayload; } catch { return null; }
  if (!meta?.data_url) return null;

  const downloadImage = async () => {
    try {
      const blob = await (await fetch(meta!.data_url)).blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = meta!.filename || "lumo-image.png";
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      onToast(`Downloading ${meta!.filename || "image.png"}`);
    } catch { if (meta?.download_url) window.open(meta.download_url, "_blank"); }
  };

  const openFull = async () => {
    try {
      const blob = await (await fetch(meta!.data_url)).blob();
      window.open(URL.createObjectURL(blob), "_blank", "noopener,noreferrer");
    } catch { window.open(meta!.data_url, "_blank", "noopener,noreferrer"); }
  };

  return (
    <div className="lumo-anim-msg-ai" style={{ margin: "8px 0 12px", borderRadius: 16, overflow: "hidden", background: "var(--lumo-bg-surface)", border: "1px solid var(--lumo-border-subtle)", boxShadow: "var(--lumo-shadow-md)", maxWidth: 520 }}>
      <img src={meta.data_url} alt={meta.prompt || "Generated image"} onClick={() => void openFull()} style={{ width: "100%", height: "auto", display: "block", cursor: "zoom-in", background: "#0b1120" }} />
      <div style={{ padding: "10px 12px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
        <div style={{ fontSize: 12, color: "var(--lumo-text-muted)" }}>
          <strong style={{ color: "var(--lumo-text-primary)" }}>🖼️ LUMO Image</strong>
          {meta.aspect_ratio ? ` · ${meta.aspect_ratio}` : ""}{typeof meta.size_kb === "number" ? ` · ${meta.size_kb} KB` : ""}
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button type="button" onClick={() => void openFull()} className="lumo-pill-dark" style={{ fontSize: 12, padding: "5px 10px" }}>👁️ Open</button>
          <button type="button" onClick={() => void downloadImage()} className="lumo-btn-orange" style={{ fontSize: 12, padding: "6px 12px", fontWeight: 700 }}>⬇️ Download</button>
        </div>
      </div>
    </div>
  );
};

interface LumoFilePayload {
  file_id?: string;
  filename: string;
  format: string;
  size_kb?: number;
  download_url?: string;
  data_url?: string | null;
  sources_count?: number;
}

const FILE_BADGE_MAP: Record<string, { icon: string; color: string }> = {
  pdf: { icon: "📕", color: "#ef4444" }, docx: { icon: "📘", color: "#2563eb" },
  xlsx: { icon: "📗", color: "#16a34a" }, pptx: { icon: "📙", color: "#ea580c" },
  csv: { icon: "📊", color: "#10b981" }, html: { icon: "🌐", color: "#06b6d4" },
  zip: { icon: "📦", color: "#a855f7" }, json: { icon: "🧾", color: "#eab308" },
};

const FileDownloadCard: React.FC<{ payloadJson: string; onToast: (msg: string) => void }> = ({ payloadJson, onToast }) => {
  let meta: LumoFilePayload | null = null;
  try { meta = JSON.parse(payloadJson) as LumoFilePayload; } catch { return null; }
  if (!meta?.filename) return null;
  const fmt = (meta.format || "file").toLowerCase();
  const badge = FILE_BADGE_MAP[fmt] || { icon: "📄", color: "#3b82f6" };

  const triggerDownload = async () => {
    try {
      if (meta?.data_url) {
        const blob = await (await fetch(meta.data_url)).blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url; a.download = meta.filename; document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        onToast(`Downloading ${meta.filename}`);
        return;
      }
      if (meta?.download_url) {
        const a = document.createElement("a");
        a.href = meta.download_url; a.download = meta.filename; document.body.appendChild(a); a.click(); a.remove();
        onToast(`Downloading ${meta.filename}`);
      }
    } catch { if (meta?.download_url) window.open(meta.download_url, "_blank"); }
  };

  const openPreview = async () => {
    try {
      if (meta?.data_url) {
        const blob = await (await fetch(meta.data_url)).blob();
        window.open(URL.createObjectURL(blob), "_blank", "noopener,noreferrer");
        return;
      }
      if (meta?.download_url) window.open(meta.download_url, "_blank", "noopener,noreferrer");
    } catch {}
  };

  const canPreview = fmt === "pdf" || fmt === "html" || fmt === "txt" || fmt === "json";
  return (
    <div className="lumo-anim-msg-ai" style={{ margin: "8px 0 12px", padding: "12px 14px", borderRadius: 14, background: "var(--lumo-bg-surface)", border: `1.5px solid ${badge.color}55`, boxShadow: `0 6px 20px ${badge.color}18`, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 11, minWidth: 0, flex: 1 }}>
        <div style={{ width: 42, height: 42, borderRadius: 11, background: `${badge.color}1a`, border: `1px solid ${badge.color}44`, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 21, flexShrink: 0 }}>{badge.icon}</div>
        <div style={{ minWidth: 0 }}>
          <div style={{ fontWeight: 700, fontSize: 13.5, color: "var(--lumo-text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{meta.filename}</div>
          <div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 2 }}>
            <strong style={{ color: badge.color }}>{fmt.toUpperCase()}</strong>
            {typeof meta.size_kb === "number" ? ` · ${meta.size_kb} KB` : ""}
            {meta.sources_count ? ` · ${meta.sources_count} web sources` : ""} · Ready to download
          </div>
        </div>
      </div>
      <div style={{ display: "flex", gap: 7, flexShrink: 0 }}>
        {canPreview && <button type="button" onClick={() => void openPreview()} className="lumo-pill-dark" style={{ fontSize: 12, padding: "6px 11px" }}>👁️ Open</button>}
        <button type="button" onClick={() => void triggerDownload()} className="lumo-btn-orange" style={{ fontSize: 12.5, padding: "7px 14px", fontWeight: 700 }}>⬇️ Download</button>
      </div>
    </div>
  );
};

const CodeBlockCard: React.FC<{
  lang: string;
  code: string;
  isStreaming?: boolean;
  onToast: (msg: string) => void;
  onOpenCanvas?: () => void;
}> = ({ lang, code, isStreaming = false, onToast, onOpenCanvas }) => {
  const [collapsed, setCollapsed] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [copied, setCopied] = useState(false);
  const lines = code.split("\n");
  const cleanLang = (lang || "text").toLowerCase();
  const ext = EXT_MAP[cleanLang] || "txt";
  const filename = `lumo_code.${ext}`;

  const copyCodeOnly = () => {
    navigator.clipboard?.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
    onToast(`Copied ${lines.length} lines of ${cleanLang.toUpperCase()}`);
  };

  const downloadCode = () => {
    const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
    onToast(`Downloaded ${filename}`);
  };

  return (
    <div
      className="lumo-code-box"
      style={
        fullscreen
          ? { position: "fixed", inset: 14, zIndex: 160, display: "flex", flexDirection: "column" }
          : undefined
      }
    >
      <div className="lumo-code-hdr">
        <span style={{ color: "#93c5fd", fontWeight: 600 }}>
          {cleanLang.toUpperCase()} • {filename} ({lines.length} lines)
          {isStreaming ? " • Generating…" : ""}
        </span>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {onOpenCanvas && CANVAS_PREVIEWABLE_LANGS.has(cleanLang) && (
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(code);
                onOpenCanvas();
                onToast("Code copied — previewing in Live Canvas");
              }}
              style={{
                background: "rgba(249, 115, 22, 0.2)",
                color: "#fdba74",
                border: "1px solid rgba(249, 115, 22, 0.45)",
                borderRadius: 6,
                padding: "3px 9px",
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              🎨 Canvas
            </button>
          )}
          <button
            type="button"
            onClick={copyCodeOnly}
            style={{
              background: copied ? "#16a34a" : "#2563eb",
              color: "#ffffff",
              border: "none",
              borderRadius: 6,
              padding: "3px 10px",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {copied ? "✓ Copied" : "Copy"}
          </button>
          <button type="button" onClick={downloadCode} style={codeHdrBtnStyle}>
            Download
          </button>
          <button
            type="button"
            onClick={() => setCollapsed((p) => !p)}
            style={codeHdrBtnStyle}
          >
            {collapsed ? "Expand" : "Collapse"}
          </button>
          <button
            type="button"
            onClick={() => setFullscreen((p) => !p)}
            style={codeHdrBtnStyle}
          >
            {fullscreen ? "Exit" : "Fullscreen"}
          </button>
        </div>
      </div>

      {!collapsed && (
        <pre
          style={{
            margin: 0,
            padding: "12px 14px",
            fontSize: 13.5,
            lineHeight: 1.6,
            overflowX: "auto",
            maxHeight: fullscreen ? "100%" : 460,
          }}
        >
          <code>
            {lines.map((ln, idx) => (
              <div key={idx} style={{ display: "flex", gap: 14 }}>
                <span
                  style={{
                    minWidth: 26,
                    color: "#64748b",
                    userSelect: "none",
                    textAlign: "right",
                    fontSize: 12,
                  }}
                >
                  {idx + 1}
                </span>
                <span style={{ whiteSpace: "pre" }}>{ln}</span>
              </div>
            ))}
          </code>
        </pre>
      )}
    </div>
  );
};

/* ============================================================================
   ADVANCED RESPONSE RENDERING ENGINE (Markdown, Tables, Lists, Callouts, Code)
   ============================================================================ */

function renderInlineMarkdown(text: string): React.ReactNode[] {
  const tokens = text.split(INLINE_MD_RE);
  return tokens.map((tok, idx) => {
    if (tok.startsWith("\u0060") && tok.endsWith("\u0060") && tok.length >= 2) {
      return (
        <code
          key={idx}
          style={{
            background: "var(--lumo-bg-elevated)",
            border: "1px solid var(--lumo-border-subtle)",
            borderRadius: 5,
            padding: "1px 5px",
            fontSize: 13,
          }}
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    if (tok.startsWith("**") && tok.endsWith("**") && tok.length >= 4) {
      return <strong key={idx}>{tok.slice(2, -2)}</strong>;
    }
    if (tok.startsWith("*") && tok.endsWith("*") && tok.length >= 2) {
      return <em key={idx}>{tok.slice(1, -1)}</em>;
    }
    const linkMatch = tok.match(INLINE_LINK_RE);
    if (linkMatch) {
      return (
        <a
          key={idx}
          href={linkMatch[2]}
          target="_blank"
          rel="noopener noreferrer"
          style={{ color: "var(--lumo-primary)", textDecoration: "underline" }}
        >
          {linkMatch[1]}
        </a>
      );
    }
    return <React.Fragment key={idx}>{tok}</React.Fragment>;
  });
}

function renderRichMarkdownBlock(text: string): React.ReactNode {
  const lines = text.split("\n");
  const elements: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (
      line.trim().startsWith("|") &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:\-]+\|[\s|:\-]+\s*$/.test(lines[i + 1])
    ) {
      const headers = line
        .trim()
        .replace(/^\||\|$/g, "")
        .split("|")
        .map((c) => c.trim());
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(
          lines[i]
            .trim()
            .replace(/^\||\|$/g, "")
            .split("|")
            .map((c) => c.trim())
        );
        i++;
      }
      elements.push(
        <div
          key={`tbl-${i}`}
          style={{
            width: "100%",
            overflowX: "auto",
            margin: "10px 0",
            border: "1px solid var(--lumo-border-subtle)",
            borderRadius: 10,
          }}
        >
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}>
            <thead>
              <tr>
                {headers.map((h, hi) => (
                  <th
                    key={hi}
                    style={{
                      padding: "8px 10px",
                      background: "var(--lumo-bg-elevated)",
                      borderBottom: "1px solid var(--lumo-border-subtle)",
                      textAlign: "left",
                    }}
                  >
                    {renderInlineMarkdown(h)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri}>
                  {r.map((c, ci) => (
                    <td
                      key={ci}
                      style={{
                        padding: "8px 10px",
                        borderBottom: "1px solid var(--lumo-border-subtle)",
                      }}
                    >
                      {renderInlineMarkdown(c)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    if (line.startsWith("### ")) {
      elements.push(
        <h3 key={`h3-${i}`} style={{ fontSize: 17, fontWeight: 700, margin: "12px 0 6px" }}>
          {renderInlineMarkdown(line.slice(4))}
        </h3>
      );
      i++;
      continue;
    }
    if (line.startsWith("## ")) {
      elements.push(
        <h2 key={`h2-${i}`} style={{ fontSize: 20, fontWeight: 700, margin: "14px 0 6px" }}>
          {renderInlineMarkdown(line.slice(3))}
        </h2>
      );
      i++;
      continue;
    }
    if (line.startsWith("# ")) {
      elements.push(
        <h1 key={`h1-${i}`} style={{ fontSize: 24, fontWeight: 800, margin: "14px 0 8px" }}>
          {renderInlineMarkdown(line.slice(2))}
        </h1>
      );
      i++;
      continue;
    }
    if (line.startsWith("> ")) {
      elements.push(
        <blockquote
          key={`bq-${i}`}
          style={{
            margin: "8px 0",
            padding: "8px 12px",
            borderLeft: "3px solid var(--lumo-primary)",
            background: "var(--lumo-primary-soft)",
            borderRadius: "0 8px 8px 0",
            fontSize: 14.5,
          }}
        >
          {renderInlineMarkdown(line.slice(2))}
        </blockquote>
      );
      i++;
      continue;
    }
    if (/^\s*[\-*•]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[\-*•]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[\-*•]\s+/, ""));
        i++;
      }
      elements.push(
        <ul key={`ul-${i}`} style={{ margin: "6px 0", paddingLeft: 20, lineHeight: 1.65 }}>
          {items.map((it, idx) => (
            <li key={idx} style={{ marginBottom: 4, fontSize: 15 }}>
              {renderInlineMarkdown(it)}
            </li>
          ))}
        </ul>
      );
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
        i++;
      }
      elements.push(
        <ol key={`ol-${i}`} style={{ margin: "6px 0", paddingLeft: 20, lineHeight: 1.65 }}>
          {items.map((it, idx) => (
            <li key={idx} style={{ marginBottom: 4, fontSize: 15 }}>
              {renderInlineMarkdown(it)}
            </li>
          ))}
        </ol>
      );
      continue;
    }
    if (!line.trim()) {
      i++;
      continue;
    }

    elements.push(
      <p key={`p-${i}`} style={{ margin: "6px 0", fontSize: 15.5, lineHeight: 1.68 }}>
        {renderInlineMarkdown(line)}
      </p>
    );
    i++;
  }
  return elements;
}

function renderFormattedMessage(
  text: string,
  onToast: (m: string) => void,
  isStreaming = false,
  onOpenCanvas?: () => void
): React.ReactNode {
  if (!text) return null;
  const parts = text.split(FENCE_SPLIT_RE);
  return parts.map((blk, i) => {
    if (blk.startsWith(CODE_FENCE)) {
      const isClosed = blk.endsWith(CODE_FENCE) && blk.length >= 6;
      const inner = isClosed ? blk.slice(3, -3) : blk.slice(3);
      const rawLines = inner.replace(/^\r?\n/, "").split("\n");
      const first = (rawLines[0] || "").trim();
      const hasLang = /^[a-zA-Z0-9_+-]+$/.test(first);
      const code = hasLang ? rawLines.slice(1).join("\n") : rawLines.join("\n");
      if (hasLang && first.toLowerCase() === "lumo-image") {
        return <ImageArtifactCard key={i} payloadJson={code} onToast={onToast} />;
      }
      if (hasLang && first.toLowerCase() === "lumo-file") {
        return <FileDownloadCard key={i} payloadJson={code} onToast={onToast} />;
      }
      return (
        <CodeBlockCard
          key={i}
          lang={hasLang ? first : "text"}
          code={code}
          isStreaming={isStreaming && !isClosed}
          onToast={onToast}
          onOpenCanvas={onOpenCanvas}
        />
      );
    }
    return <div key={i}>{renderRichMarkdownBlock(blk)}</div>;
  });
}

/* ============================================================================
   MAIN COMPONENT: SLEEK ANIMATED 20-FEATURE LUMO CHAT WORKSPACE
   ============================================================================ */

export const LumoChatWorkspace: React.FC<{
  conversationId?: string;
  initialTitle?: string;
  initialMessages?: ChatMessageNode[];
}> = ({
  conversationId = "00000000-0000-0000-0000-000000000101",
  initialMessages,
}) => {
  const router = useRouter();
  const { theme, setTheme } = useTheme();
  const { user } = useAuth();
  const activeUserId = user?.id || "default";

  const availableModels: LumoModelCard[] = useMemo(() => {
    const byId = new Map(DEFAULT_LUMO_MODELS.map((m) => [m.id, m]));
    if (Array.isArray(LUMO_OFFICIAL_MODELS)) {
      LUMO_OFFICIAL_MODELS.forEach((m: any) => {
        if (m?.id && !byId.has(m.id)) {
          byId.set(m.id, {
            id: m.id,
            displayName: m.displayName || m.id,
            badge: "Model",
            description: m.description || "Configured LUMO model",
            contextWindow: `${m.maxOutputTokens || 8192} tok`,
            maxOutputTokens: m.maxOutputTokens || 8192,
            allowedThinkingModes: m.allowedThinkingModes || ["fast", "balanced"],
            available: true,
            primaryProvider: "LUMO Neural Core",
            primaryModel: "lumo-neural-v3",
            fallbackChain: "LUMO Neural Core Engine",
            strengths: "LUMO Neural Core Engine",
          });
        }
      });
    }
    return Array.from(byId.values());
  }, []);

  // Top Bar & Model Controls
  const [modelSlug, setModelSlug] = useState("lumo-pro");
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [threeDotOpen, setThreeDotOpen] = useState(false);
  const [think, setThink] = useState("standard");
  const [responseLength, setResponseLength] = useState<ResponseLengthMode>("balanced");
  const [webSearch, setWebSearch] = useState(false);

  // Wired 3-Stage Auto-Intelligence Pipeline (Features #19, #6, #16)
  const [firewallEnabled, setFirewallEnabled] = useState(true);
  const [memoryEnabled, setMemoryEnabled] = useState(true);
  const [autoRouteEnabled, setAutoRouteEnabled] = useState(true);
  const [autoApplyEnabled, setAutoApplyEnabled] = useState(true);
  const [lastPipelineBadge, setLastPipelineBadge] = useState<PipelineRunBadge | null>(null);
  const [pipelinePhaseIdx, setPipelinePhaseIdx] = useState(0);
  const [activeVisualTheme, setActiveVisualTheme] = useState<VisualTheme>("default");
  const [composerFocused, setComposerFocused] = useState(false);

  // Active Composer Feature Pill & 20-Tool Studio Drawer
  const [pinnedFeature, setPinnedFeature] = useState<StudioToolId | null>(null);
  const [toolsDrawerOpen, setToolsDrawerOpen] = useState(false);
  const [toolsFilter, setToolsFilter] = useState("");
  const [activeStudioTool, setActiveStudioTool] = useState<StudioToolId | null>(null);

  // Interactive Poll Selections & Inline Fact Check (Feature #17)
  const [selectedPollChoice, setSelectedPollChoice] = useState<Record<string, string>>({});
  const [factCheckMap, setFactCheckMap] = useState<Record<string, InlineFactCheckResult>>({});
  const [checkingMsgId, setCheckingMsgId] = useState<string | null>(null);

  // Composer, Sidebar & Message Actions State
  const [input, setInput] = useState("");
  const [toast, setToast] = useState<string | null>(null);
  const [plusOpen, setPlusOpen] = useState(false);
  useReducedMotion();
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  const [newProjectInstructions, setNewProjectInstructions] = useState("");
  const [creatingProject, setCreatingProject] = useState(false);
  const [openMoreMenuId, setOpenMoreMenuId] = useState<string | null>(null);
  const [detailsModalMsg, setDetailsModalMsg] = useState<ChatMessageNode | null>(null);
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editingText, setEditingText] = useState("");
  const [showScrollBottom, setShowScrollBottom] = useState(false);

  // Voice Typing (3-Stage) State
  const [voiceStage, setVoiceStage] = useState<VoiceTypingStage>("idle");
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [waveformBars, setWaveformBars] = useState<number[]>(Array(20).fill(14));
  const [transcriptPreview, setTranscriptPreview] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);

  // Refs
  const endRef = useRef<HTMLDivElement | null>(null);
  const promptInputRef = useRef<HTMLTextAreaElement | null>(null);
  const imgInputRef = useRef<HTMLInputElement | null>(null);
  const camInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const recognitionRef = useRef<any>(null);

  const {
    activeBranch,
    activeConversationId,
    streamingContent,
    streamingReasoning,
    continuationPart,
    isStreaming,
    ribbonStages,
    activeRoutingReason,
    activeFirewallSummary,
    socketDropState,
    clearSocketDrop,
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
    processingStage,
    error,
    lastFailedRequest,
    submittedFeedbackIds,
    sendMessage,
    injectChatExchange,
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
    createNewConversation,
    selectConversation,
    togglePinConversation,
    toggleArchiveConversation,
    createProject,
    renameProject,
    deleteProject,
    savePrompt,
    saveResponse,
  } = useLumoChat({ conversationId, initialMessages });


  const neuralVoice = useNeuralVoiceEngine({
    isThinking: isStreaming,
    onFinalTranscript: (transcript) => {
      if (transcript.trim()) void sendMessage(transcript.trim());
    },
    onBargeIn: () => {
      stopGeneration();
    },
  });
  // Dedicated Neural Live Voice & Read-Aloud Hook
  const {
    voiceTalkOpen,
    setVoiceTalkOpen,
    voiceOrbState,
    voiceTalkCaption,
    voicePersona,
    setVoicePersona,
    voiceLang,
    setVoiceLang,
    speakingMsgId,
    liveBars,
    startLiveVoiceTurn,
    bargeInOrToggleOrb,
    closeVoiceTalk,
    speakMessage: speakText,
    stopSpeaking,
  } = useLumoLiveVoice({
    modelSlug,
    historyProvider: () =>
      activeBranch.slice(-8).map((m) => ({ role: m.role, content: m.content })),
    onTurnCompleted: (userText, assistantText) => {
      injectChatExchange(userText, assistantText, modelSlug);
    },
  });

  const [proTone, setProTone] = useState<ResponseTone>("balanced");
  const [pinnedVault, setPinnedVault] = useState<string[]>([]);
  const [vaultOpen, setVaultOpen] = useState(false);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 2400);
  }, []);

  const openStudioTool = useCallback((toolId: StudioToolId) => {
    setToolsDrawerOpen(false);
    setThreeDotOpen(false);
    setModelMenuOpen(false);
    setPlusOpen(false);
    setActiveStudioTool(toolId);
  }, []);

  const {
    isToolRunning,
    toolStage,
    toolContent,
    toolMeta,
    runToolInChat,
    stopToolExecution,
  } = useLumoInChatTools({
    modelSlug,
    userId: activeUserId,
    getHistory: () =>
      activeBranch.slice(-10).map((m) => ({ role: m.role, content: m.content })),
    getLastAssistantText: () => {
      const lastAsst = [...activeBranch].reverse().find((m) => m.role === "assistant");
      return lastAsst?.content || "";
    },
    onCommitExchange: (userText, assistantText, label) => {
      injectChatExchange(userText, assistantText, label || modelSlug);
    },
    onFallbackChat: async (promptText, opts) => {
      await sendMessage(
        promptText,
        opts?.modelSlug || modelSlug,
        opts?.thinkingLevel || think,
        opts?.attachments || [],
        Boolean(opts?.webSearch),
        responseLength
      );
    },
    onToast: showToast,
  });

  const activateInChatTool = useCallback(
    (toolId: StudioToolId) => {
      setToolsDrawerOpen(false);
      setThreeDotOpen(false);
      setModelMenuOpen(false);
      setPlusOpen(false);
      if (toolId === "voice_mode") {
        setVoiceTalkOpen(true);
        startLiveVoiceTurn();
        return;
      }
      const instant = new Set<StudioToolId>(["scheduler", "memory", "context", "hallucination", "branching", "model_hub"]);
      if (input.trim() || (toolId === "vision_debug" && attachments.some((a) => a.type === "image"))) {
        const txt = input.trim();
        const atts = [...attachments];
        setInput("");
        setAttachments([]);
        setPinnedFeature(toolId);
        void runToolInChat(toolId, txt, atts);
        return;
      }
      if (toolId === "vision_debug") {
        setPinnedFeature("vision_debug");
        showToast("👁️ Vision Debug active in chat — pick an image");
        imgInputRef.current?.click();
        return;
      }
      if (instant.has(toolId)) {
        setPinnedFeature(toolId);
        void runToolInChat(toolId, "", []);
        return;
      }
      setPinnedFeature(toolId);
      const meta = STUDIO_TOOLS.find((t) => t.id === toolId);
      if (meta) showToast(`${meta.icon} ${meta.label} active in chat`);
      setTimeout(() => promptInputRef.current?.focus(), 60);
    },
    [attachments, input, runToolInChat, setVoiceTalkOpen, showToast, startLiveVoiceTurn]
  );

  const autoDetected = useMemo(
    () => (autoApplyEnabled ? detectAutoFeature(input, attachments) : null),
    [autoApplyEnabled, input, attachments]
  );

  // Close overlays on Escape
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (activeStudioTool) setActiveStudioTool(null);
        else if (toolsDrawerOpen) setToolsDrawerOpen(false);
        else if (plusOpen) setPlusOpen(false);
        else if (threeDotOpen) setThreeDotOpen(false);
        else if (modelMenuOpen) setModelMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeStudioTool, toolsDrawerOpen, plusOpen, threeDotOpen, modelMenuOpen]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const rawSm = window.localStorage.getItem("lumo_selected_model");
    const sm = rawSm === "lumo-max" ? "lumo-pro-ultra" : rawSm;
    if (sm && availableModels.some((m) => m.id === sm)) setModelSlug(sm);
  }, [availableModels]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeBranch.length, streamingContent, isStreaming, toolContent, isToolRunning]);

  const cleanupAudio = useCallback(() => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    try {
      recognitionRef.current?.stop();
    } catch {
      // ignore
    }
    recognitionRef.current = null;
    mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
    mediaStreamRef.current = null;
    if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
      audioCtxRef.current.close().catch(() => {});
    }
    audioCtxRef.current = null;
  }, []);

  useEffect(() => {
    return () => {
      cleanupAudio();
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, [cleanupAudio]);

  const curModel =
    availableModels.find((m) => m.id === modelSlug) || availableModels[1] || availableModels[0];

  /* ---------------- INLINE FACT CHECKER (FEATURE #17) ---------------- */
  const runInlineFactCheck = async (msg: ChatMessageNode) => {
    if (checkingMsgId) return;
    setCheckingMsgId(msg.id);
    try {
      const res = await fetch("/api/lumo/hallucination", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "verify",
          response_text: msg.content,
          sources: [],
        }),
      });
      const data = await res.json().catch(() => null);
      if (res.ok && data?.summary) {
        const result: InlineFactCheckResult = {
          trustScore: Number(data.summary.trust_score ?? 0),
          grade: String(data.summary.grade || "CHECKED"),
          contradicted: Number(data.summary.counts?.CONTRADICTED ?? 0),
          totalClaims: Number(data.summary.total_claims ?? 0),
        };
        setFactCheckMap((prev) => ({ ...prev, [msg.id]: result }));
        showToast(`Fact Check: ${Math.round(result.trustScore)}% (${result.grade})`);
      } else {
        openStudioTool("hallucination");
      }
    } catch {
      openStudioTool("hallucination");
    } finally {
      setCheckingMsgId(null);
    }
  };

  // Unified Chat-First Bridge: any Studio panel action posts directly into main chat & closes modal
  useEffect(() => {
    if (typeof window === "undefined") return;
    const onStudioResult = (ev: Event) => {
      const detail = (ev as CustomEvent)?.detail;
      if (!detail?.assistantText) return;
      injectChatExchange(
        String(detail.userText || "Studio Operation"),
        String(detail.assistantText),
        String(detail.modelLabel || modelSlug)
      );
      setActiveStudioTool(null);
      if (detail.toast) showToast(String(detail.toast));
    };
    window.addEventListener("lumo:chat-result", onStudioResult as EventListener);
    return () => window.removeEventListener("lumo:chat-result", onStudioResult as EventListener);
  }, [injectChatExchange, modelSlug, showToast]);

  /* ---------------- 3-STAGE VOICE TYPING ---------------- */
  const startVoiceTyping = async () => {
    setVoiceError(null);
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setVoiceError("Microphone not supported in this browser.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 64;
      ctx.createMediaStreamSource(stream).connect(analyser);
      const arr = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        analyser.getByteFrequencyData(arr);
        const bars: number[] = [];
        for (let b = 0; b < 20; b++) {
          bars.push(
            Math.max(14, Math.min(100, Math.round(((arr[b % arr.length] || 0) / 255) * 100)))
          );
        }
        setWaveformBars(bars);
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();

      setRecordingSeconds(0);
      setVoiceStage("recording");
      timerRef.current = setInterval(() => setRecordingSeconds((s) => s + 1), 1000);

      const SpeechRec = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
      if (SpeechRec) {
        const rec = new SpeechRec();
        rec.continuous = true;
        rec.interimResults = true;
        rec.lang = "en-IN";
        rec.onresult = (event: any) => {
          let full = "";
          for (let i = 0; i < event.results.length; i++) full += event.results[i][0].transcript;
          setTranscriptPreview(full.trim());
        };
        rec.start();
        recognitionRef.current = rec;
      }
    } catch {
      setVoiceError("Microphone permission denied.");
      setVoiceStage("idle");
    }
  };

  const finishVoiceTyping = () => {
    cleanupAudio();
    setVoiceStage("preview");
  };

  const cancelVoiceTyping = () => {
    cleanupAudio();
    setVoiceStage("idle");
    setTranscriptPreview("");
    setRecordingSeconds(0);
  };

  /* ---------------- ATTACHMENT PICKER WITH CLIENT-SIDE IMAGE COMPRESSION ---------------- */
  const handleFilesPicked = async (
    files: FileList | File[] | null,
    forceType?: "image" | "file"
  ) => {
    if (!files || !files.length) return;
    setPlusOpen(false);
    const list = Array.isArray(files) ? files : Array.from(files);

    for (const f of list) {
      if (f.size > MAX_FILE_SIZE_BYTES) {
        showToast(`${f.name} exceeds 15 MB`);
        continue;
      }
      const isImg = forceType === "image" || f.type.startsWith("image/");
      if (isImg) {
        try {
          const { dataUrl, mimeType, sizeBytes } = await compressImageFileToDataUrl(f);
          setAttachments((p) => [
            ...p,
            {
              id: `att-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              name: f.name,
              type: "image",
              mimeType,
              sizeBytes,
              dataUrl,
            },
          ]);
        } catch {
          showToast(`Could not process image ${f.name}`);
        }
      } else {
        const reader = new FileReader();
        reader.onload = () => {
          const res = String(reader.result || "");
          setAttachments((p) => [
            ...p,
            {
              id: `att-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              name: f.name,
              type: "file",
              mimeType: f.type || "application/octet-stream",
              sizeBytes: f.size,
              textContent: res.slice(0, 14000),
            },
          ]);
        };
        reader.readAsText(f);
      }
    }
  };

  /* ---------------- WIRED 3-STAGE PRE-SEND PIPELINE + AUTO-APPLY ---------------- */
  const sendWithPipeline = async (overridePrompt?: string) => {
    const rawText = (overridePrompt ?? input).trim();
    const curAtts = overridePrompt ? [] : [...attachments];
    if ((!rawText && !curAtts.length) || isStreaming || isToolRunning) return;
    if (!overridePrompt && pinnedFeature) {
      const t = pinnedFeature;
      setInput(""); setAttachments([]); setPlusOpen(false);
      await runToolInChat(t, rawText, curAtts);
      return;
    }
    const hasImgAtt = curAtts.some((a) => a.type === "image" || a.dataUrl?.startsWith("data:image/"));
    if (rawText && isNaturalImageGenerationPrompt(rawText, hasImgAtt)) {
      if (!overridePrompt) { setInput(""); setAttachments([]); }
      setPlusOpen(false);
      await runToolInChat("image_gen", rawText, curAtts);
      return;
    }
    if (rawText && !curAtts.length) {
      if (isNaturalFileCreationPrompt(rawText)) {
        if (!overridePrompt) { setInput(""); setAttachments([]); }
        setPlusOpen(false);
        await runToolInChat("file_creator", rawText, []);
        return;
      }
      if (/^(?:deep\s+(?:re)?search|research\s+about)\b/i.test(rawText)) {
        if (!overridePrompt) { setInput(""); setAttachments([]); }
        setPlusOpen(false);
        await runToolInChat("deep_research", rawText.replace(/^(?:deep\s+(?:re)?search|research\s+about)\s*/i, ""), []);
        return;
      }
      if (/^(?:browse|open\s+website|scrape|visit)\s+https?:\/\//i.test(rawText)) {
        if (!overridePrompt) { setInput(""); setAttachments([]); }
        setPlusOpen(false);
        await runToolInChat("browser_agent", rawText, []);
        return;
      }
      if (/^(?:ai\s+council|council\s+debate)\b/i.test(rawText)) {
        if (!overridePrompt) { setInput(""); setAttachments([]); }
        setPlusOpen(false);
        await runToolInChat("council", rawText, []);
        return;
      }
    }

    let promptToSend = rawText;
    if (!overridePrompt) {
      setInput("");
      setAttachments([]);
    }
    setPlusOpen(false);

    const detected = autoApplyEnabled ? detectAutoFeature(promptToSend, curAtts) : null;
    setActiveVisualTheme(detected?.visualTheme || (pinnedFeature === "canvas" ? "canvas" : "default"));

    let effectiveModel = modelSlug;
    let effectiveThink = think;
    let effectiveWebSearch = webSearch;
    const badge: PipelineRunBadge = {};

    if (detected) {
      badge.autoAppliedFeature = `${detected.icon} ${detected.label}`;
      if (detected.toolId === "deep_research") {
        effectiveWebSearch = true;
        if (autoRouteEnabled) effectiveModel = "lumo-pro-ultra";
      } else if (detected.toolId === "vision_debug" && autoRouteEnabled) {
        effectiveModel = "lumo-pro";
      } else if (detected.toolId === "repo_analyzer" && autoRouteEnabled) {
        effectiveModel = "lumo-pro-ultra";
      }
    } else if (pinnedFeature) {
      const pinnedMeta = STUDIO_TOOLS.find((t) => t.id === pinnedFeature);
      if (pinnedMeta) badge.autoAppliedFeature = `${pinnedMeta.icon} ${pinnedMeta.label}`;
    }

    setPipelinePhaseIdx(0);
    // Backend /api/v1/chat-pipeline/stream runs Firewall & Memory natively in 1 round-trip.
    const _useBackendUnifiedPipeline = true;
    if (!_useBackendUnifiedPipeline && firewallEnabled && promptToSend) {
      try {
        const fwRes = await fetch("/api/lumo/firewall", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            action: "inspect",
            text: promptToSend,
            policy: "dpdp_india",
            record_audit: true,
          }),
        });
        const fwData = await fwRes.json().catch(() => null);
        if (fwRes.ok && fwData?.inspection) {
          badge.firewallDecision = fwData.inspection.decision;
          badge.piiVaulted = Number(fwData.inspection.vault_token_count || 0);
          if (fwData.inspection.blocked) {
            showToast("🔐 Blocked by Zero-Trust Prompt Firewall");
            setLastPipelineBadge(badge);
            if (!overridePrompt) setInput(promptToSend);
            return;
          }
          if (fwData.inspection.decision === "REDACT_AND_ALLOW" && fwData.inspection.sanitized_text) {
            promptToSend = fwData.inspection.sanitized_text;
            showToast(`🔐 Redacted ${badge.piiVaulted} sensitive PII item(s)`);
          }
        }
      } catch {
        // Non-blocking fallback
      }
    }

    setPipelinePhaseIdx(1);
    const parallelTasks: Promise<void>[] = [];

    if (!_useBackendUnifiedPipeline && memoryEnabled && promptToSend) {
      parallelTasks.push(
        (async () => {
          try {
            const memRes = await fetch("/api/lumo/memory", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                action: "recall",
                user_id: activeUserId,
                query: promptToSend,
                top_k: 5,
              }),
            });
            const memData = await memRes.json().catch(() => null);
            if (memRes.ok && typeof memData?.count === "number") {
              badge.memoryRecalled = memData.count;
            }
            if (promptToSend.length >= 16) {
              fetch("/api/lumo/memory", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  action: "extract",
                  user_id: activeUserId,
                  text: promptToSend,
                }),
              }).catch(() => {});
            }
          } catch {
            // Non-blocking fallback
          }
        })()
      );
    }

    if (!_useBackendUnifiedPipeline && autoRouteEnabled && promptToSend) {
      parallelTasks.push(
        (async () => {
          try {
            const rtRes = await fetch("/api/lumo/router", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                action: "decide",
                prompt: promptToSend,
                record_telemetry: true,
              }),
            });
            const rtData = await rtRes.json().catch(() => null);
            if (rtRes.ok && rtData?.decision) {
              const rawChosen = String(rtData.decision.selected_model || modelSlug);
              const chosen = rawChosen === "lumo-max" ? "lumo-pro-ultra" : rawChosen;
              effectiveModel = availableModels.some((m) => m.id === chosen) ? chosen : modelSlug;
              effectiveThink =
                rtData.decision.thinking_mode === "high"
                  ? "deep"
                  : rtData.decision.thinking_mode === "fast"
                  ? "fast"
                  : "balanced";
              badge.routedModel = effectiveModel;
              badge.complexityScore = rtData.decision.complexity_score;
            }
          } catch {
            // Non-blocking fallback
          }
        })()
      );
    }

    if (parallelTasks.length > 0) {
      setPipelinePhaseIdx(2);
      await Promise.all(parallelTasks);
    }

    if (autoRouteEnabled && promptToSend) {
      /* LUMO 0ms Smart Auto-Router */
      const lower = promptToSend.toLowerCase();
      if (
        /\b(longest|novel|full story|complete story|entire app|full codebase|multi-file|book|chapter|1000 lines|unlimited|argon)\b/.test(lower) ||
        promptToSend.length > 900
      ) {
        effectiveModel = "lumo-pro-ultra";
        effectiveThink = "deep";
      } else if (
        /\b(architect|system design|debug|refactor|algorithm|research|analyze|deep|long story|story|essay|guide)\b/.test(lower) ||
        promptToSend.length > 260
      ) {
        effectiveModel = "lumo-pro-ultra";
        effectiveThink = "deep";
      } else if (
        /\b(code|script|function|api|sql|react|python|typescript|fix|explain|compare|write)\b/.test(lower) ||
        promptToSend.length > 80
      ) {
        effectiveModel = "lumo-pro";
        effectiveThink = "balanced";
      } else {
        effectiveModel = "lumo-lite";
        effectiveThink = "fast";
      }
      badge.routedModel = effectiveModel;
    }

    setPipelinePhaseIdx(3);
    setLastPipelineBadge(badge);

    /* IN-CHAT NATURAL SCHEDULER */
    if (
      promptToSend &&
      /\b(schedule\s+karo|schedule\s+a\s+task|schedule\s+this|remind\s+me|har\s+roz\s+.*schedule|daily\s+reminder)\b/i.test(promptToSend)
    ) {
      try {
        const minMatch = promptToSend.match(/(\d+)\s*(?:min|minute|minutes|m\b)/i);
        const hrMatch = promptToSend.match(/(\d+)\s*(?:hr|hour|hours|ghante)/i);
        const intervalMins = hrMatch ? Number(hrMatch[1]) * 60 : minMatch ? Number(minMatch[1]) : 60;
        const sRes = await fetch("/api/lumo/scheduler", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            action: "create",
            name: promptToSend.slice(0, 48),
            prompt: promptToSend,
            interval_minutes: Math.max(5, Math.min(10080, intervalMins)),
            mode: "chat",
            model_slug: effectiveModel,
          }),
        });
        const sData = await sRes.json().catch(() => ({}));
        if (sRes.ok) {
          const taskId = sData?.task?.id || sData?.id || "active";
          injectChatExchange(
            promptToSend,
            `### Task Successfully Scheduled\n\nAapka task **LUMO Background Scheduler** mein save aur active kar diya gaya hai:\n\n` +
              `- **Task:** ${promptToSend}\n` +
              `- **Schedule Interval:** Every **${Math.max(5, Math.min(10080, intervalMins))} minutes**\n` +
              `- **Model:** \`${effectiveModel}\`\n` +
              `- **Task ID:** \`${taskId}\`\n\n` +
              `Ab yeh task background mein automatically chalta rahega. Aap kabhi bhi **Studio → Scheduler** se isko edit, run, ya pause kar sakte hain.`,
            effectiveModel
          );
          return;
        }
      } catch {
        // Fallback to standard chat stream
      }
    }

    await sendMessage(
      promptToSend,
      effectiveModel,
      effectiveThink,
      curAtts,
      effectiveWebSearch,
      responseLength
    );
  };

  const exportMarkdown = (msg: ChatMessageNode) => {
    const blob = new Blob([msg.content], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `lumo-response-${msg.id.slice(-6)}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Exported as Markdown");
  };

  const exportPDF = (msg: ChatMessageNode) => {
    const win = window.open("", "_blank", "width=800,height=600");
    if (!win) {
      showToast("Allow popups to export PDF");
      return;
    }
    const safeHtml = msg.content
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
    win.document.write(
      `<html><head><title>LUMO AI Export</title><style>body{font-family:Inter,sans-serif;padding:32px;line-height:1.6;color:#0f172a;}</style></head><body><h2>LUMO AI Response</h2><pre style="white-space:pre-wrap;font-family:inherit;">${safeHtml}</pre></body></html>`
    );
    win.document.close();
    win.print();
  };

  const shareAnswer = (content: string) => {
    if (typeof navigator !== "undefined" && (navigator as any).share) {
      (navigator as any).share({ title: "LUMO AI", text: content }).catch(() => {});
    } else {
      navigator.clipboard?.writeText(content);
      showToast("Copied response to share");
    }
  };

  const filteredConversations = useMemo(() => {
    return conversations
      .filter((c) => (showArchived ? c.archived : !c.archived))
      .filter((c) => (activeProjectId ? c.projectId === activeProjectId : true))
      .filter((c) =>
        searchQuery.trim() ? c.title.toLowerCase().includes(searchQuery.toLowerCase()) : true
      )
      .sort((a, b) => Number(b.pinned) - Number(a.pinned));
  }, [conversations, showArchived, activeProjectId, searchQuery]);

  const filteredSlashCommands = useMemo(() => {
    if (!input.startsWith("/") || input.includes("\n")) return [];
    const token = input.split(" ")[0].toLowerCase();
    return QUICK_SLASH_COMMANDS.filter((c) => c.cmd.startsWith(token));
  }, [input]);

  const filteredStudioTools = useMemo(() => {
    const q = toolsFilter.trim().toLowerCase();
    if (!q) return STUDIO_TOOLS;
    return STUDIO_TOOLS.filter(
      (t) =>
        t.label.toLowerCase().includes(q) ||
        t.shortDesc.toLowerCase().includes(q) ||
        String(t.num) === q
    );
  }, [toolsFilter]);

  const renderActiveStudioModal = () => {
    if (!activeStudioTool) return null;
    const onClose = () => setActiveStudioTool(null);

    let panelNode: React.ReactNode = null;
    switch (activeStudioTool) {
      case "deep_research":
        panelNode = <DeepResearchPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "council":
        panelNode = <CouncilPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "scheduler":
        panelNode = <SchedulerPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "browser_agent":
        panelNode = <BrowserAgentPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "mcp_hub":
        panelNode = <McpHubPanel onClose={onClose} />;
        break;
      case "memory":
        panelNode = <MemoryManagerPanel userId={activeUserId} onClose={onClose} />;
        break;
      case "workspaces":
        panelNode = <WorkspacesPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "branching":
        panelNode = <ChatBranchingPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "context":
        panelNode = <ContextCompressionPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "workflows":
        panelNode = <SlashWorkflowsPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "canvas":
        panelNode = <ArtifactsCanvasPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "repo_analyzer":
        panelNode = <RepoAnalyzerPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "voice_mode":
        panelNode = <VoiceModePanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "vision_debug":
        panelNode = <VisionDebuggerPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "data_analyst":
        panelNode = <DataAnalystPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "hybrid_router":
        panelNode = (
          <HybridRouterPanel
            onSelectModel={(slug) => {
              if (availableModels.some((m) => m.id === slug)) setModelSlug(slug);
              setAutoRouteEnabled(false);
            }}
            onClose={onClose}
          />
        );
        break;
      case "hallucination":
        panelNode = <HallucinationCheckerPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "eval_arena":
        panelNode = <EvalArenaPanel onClose={onClose} />;
        break;
      case "firewall":
        panelNode = <PromptFirewallPanel modelSlug={modelSlug} onClose={onClose} />;
        break;
      case "model_hub":
        panelNode = <ModelHubPanel onClose={onClose} />;
        break;
    }

    return (
      <div
        role="dialog"
        aria-modal="true"
        className="lumo-modal-backdrop"
        onClick={onClose}
        style={{
          position: "fixed",
          inset: 0,
          zIndex: 185,
          background: "rgba(2, 6, 23, 0.78)",
          backdropFilter: "blur(6px)",
          display: "flex",
          alignItems: "flex-start",
          justifyContent: "center",
          padding: "20px 12px",
          overflowY: "auto",
        }}
      >
        <div
          className="lumo-modal-card"
          onClick={(e) => e.stopPropagation()}
          style={{ width: "100%", maxWidth: 960, margin: "0 auto" }}
        >
          {panelNode}
        </div>
      </div>
    );
  };

  const hasTypedInput = Boolean(input.trim() || attachments.length > 0);
  const pinnedToolMeta = pinnedFeature
    ? STUDIO_TOOLS.find((t) => t.id === pinnedFeature) || null
    : null;

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100dvh",
        background: "var(--lumo-bg-canvas)",
        color: "var(--lumo-text-primary)",
        position: "relative",
        overflow: "hidden",
      }}
    >
      {/* HARDWARE-ACCELERATED ANIMATION KEYFRAMES */}
      <style>{`
        @keyframes lumoAuroraFlow {
          0% { background-position: 0% 50%; }
          50% { background-position: 100% 50%; }
          100% { background-position: 0% 50%; }
        }
        @keyframes lumoSlideUpSpring {
          0% { opacity: 0; transform: translateY(14px) scale(0.985); }
          100% { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes lumoSlideRightSpring {
          0% { opacity: 0; transform: translateX(14px) scale(0.98); }
          100% { opacity: 1; transform: translateX(0) scale(1); }
        }
        @keyframes lumoOrbitCW {
          from { transform: rotate(0deg); transform-origin: 18px 18px; }
          to { transform: rotate(360deg); transform-origin: 18px 18px; }
        }
        @keyframes lumoOrbitCCW {
          from { transform: rotate(360deg); transform-origin: 18px 18px; }
          to { transform: rotate(0deg); transform-origin: 18px 18px; }
        }
        @keyframes lumoCorePulse {
          0%, 100% { opacity: 0.7; transform: scale(0.85); transform-origin: 18px 18px; }
          50% { opacity: 1; transform: scale(1.2); transform-origin: 18px 18px; }
        }
        @keyframes lumoEqDance {
          0%, 100% { height: 28%; }
          50% { height: 96%; }
        }
        @keyframes lumoSonarRipple {
          0% { transform: scale(0.95); opacity: 0.55; }
          100% { transform: scale(1.75); opacity: 0; }
        }
        @keyframes lumoCaretBlink {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.15; }
        }
        @keyframes lumoDrawerSlide {
          from { opacity: 0; transform: translateX(24px); }
          to { opacity: 1; transform: translateX(0); }
        }
        @keyframes lumoFadeIn {
          from { opacity: 0; }
          to { opacity: 1; }
        }
        @keyframes lumoStageShimmer {
          0%, 100% { opacity: 0.75; }
          50% { opacity: 1; }
        }
        .lumo-aurora-bar {
          height: 2.5px;
          width: 100%;
          background: linear-gradient(90deg, #2563eb, #38bdf8, #a855f7, #f97316, #2563eb);
          background-size: 300% 100%;
          animation: lumoAuroraFlow 2.2s linear infinite;
        }
        .lumo-anim-msg-user {
          animation: lumoSlideRightSpring 0.28s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .lumo-anim-msg-ai {
          animation: lumoSlideUpSpring 0.34s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .lumo-orbit-cw {
          animation: lumoOrbitCW 1.8s linear infinite;
        }
        .lumo-orbit-ccw {
          animation: lumoOrbitCCW 2.4s linear infinite;
        }
        .lumo-core-pulse {
          animation: lumoCorePulse 1.4s ease-in-out infinite;
        }
        .lumo-eq-bar {
          animation: lumoEqDance 0.85s ease-in-out infinite;
        }
        .lumo-sonar-ring {
          animation: lumoSonarRipple 1.9s cubic-bezier(0.16, 1, 0.3, 1) infinite;
        }
        .lumo-stage-shimmer {
          animation: lumoStageShimmer 1.2s ease-in-out infinite;
        }
        .lumo-stream-caret {
          display: inline-block;
          width: 7px;
          height: 15px;
          margin-left: 4px;
          border-radius: 2px;
          background: var(--lumo-primary);
          vertical-align: middle;
          animation: lumoCaretBlink 0.9s ease-in-out infinite;
        }
        .lumo-drawer-anim {
          animation: lumoDrawerSlide 0.24s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .lumo-modal-backdrop {
          animation: lumoFadeIn 0.18s ease-out both;
        }
        .lumo-modal-card {
          animation: lumoSlideUpSpring 0.28s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .lumo-chip-hover {
          transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease;
        }
        .lumo-chip-hover:hover {
          transform: translateY(-1px);
          border-color: var(--lumo-primary) !important;
        }
        @media (prefers-reduced-motion: reduce) {
          .lumo-aurora-bar,
          .lumo-anim-msg-user,
          .lumo-anim-msg-ai,
          .lumo-orbit-cw,
          .lumo-orbit-ccw,
          .lumo-core-pulse,
          .lumo-eq-bar,
          .lumo-sonar-ring,
          .lumo-stage-shimmer,
          .lumo-stream-caret,
          .lumo-drawer-anim,
          .lumo-modal-backdrop,
          .lumo-modal-card {
            animation: none !important;
          }
        }
      `}</style>

      {/* TOP AURORA STREAMING INDICATOR */}
      {isStreaming && <div className="lumo-aurora-bar" />}

      {/* ==================== MINIMAL GEMINI-STYLE TOP BAR ==================== */}
      <header
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "10px 14px",
          background: "var(--lumo-bg-canvas)",
          zIndex: 25,
          gap: 8,
        }}
      >
        {/* Left: Sidebar Toggle + Clean Model Picker */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, position: "relative" }}>
          <button
            type="button"
            aria-label="Open chats and projects"
            onClick={() => setSidebarOpen(true)}
            style={topIconBtn}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round">
              <line x1="4" y1="8" x2="20" y2="8" />
              <line x1="4" y1="16" x2="20" y2="16" />
            </svg>
          </button>

          <button
            type="button"
            onClick={() => {
              setModelMenuOpen((o) => !o);
              setThreeDotOpen(false);
            }}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 5,
              padding: "6px 10px",
              borderRadius: 12,
              background: "transparent",
              border: "none",
              color: "var(--lumo-text-primary)",
              fontSize: "0.95rem",
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            <span>{curModel.displayName}</span>
            <span style={{ fontSize: "0.75rem", color: "var(--lumo-text-muted)" }}>▾</span>
          </button>

          {modelMenuOpen && (
            <div
              className="lumo-modal-card"
              style={{
                position: "absolute",
                top: "115%",
                left: 0,
                width: 325,
                maxWidth: "88vw",
                background: "var(--lumo-bg-surface)",
                border: "1px solid var(--lumo-border-subtle)",
                borderRadius: 16,
                boxShadow: "var(--lumo-shadow-lg)",
                padding: 8,
                zIndex: 70,
                display: "flex",
                flexDirection: "column",
                gap: 4,
              }}
            >
              <button
                type="button"
                onClick={() => {
                  setAutoRouteEnabled((v) => !v);
                  setModelMenuOpen(false);
                  showToast(!autoRouteEnabled ? "🧭 Smart Auto-Router ON" : "Manual model mode");
                }}
                style={{
                  textAlign: "left",
                  padding: "9px 10px",
                  borderRadius: 10,
                  border: autoRouteEnabled
                    ? "1px solid var(--lumo-primary)"
                    : "1px solid var(--lumo-border-subtle)",
                  background: autoRouteEnabled ? "var(--lumo-primary-soft)" : "transparent",
                  color: "var(--lumo-text-primary)",
                  cursor: "pointer",
                  marginBottom: 4,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong style={{ fontSize: 13.5 }}>Auto</strong>
                  <span style={{ fontSize: 11, color: "var(--lumo-primary)", fontWeight: 700 }}>
                    {autoRouteEnabled ? "ON" : "OFF"}
                  </span>
                </div>
                <div style={{ fontSize: 11, color: "var(--lumo-text-muted)", marginTop: 2 }}>
                  Best model for your prompt
                </div>
              </button>

              {availableModels.map((m) => {
                const tokenLabel =
                  m.id === "lumo-lite"
                    ? "4K tokens"
                    : m.id === "lumo-pro"
                    ? "16K tokens"
                    : m.id === "lumo-pro-ultra"
                    ? "32K tokens"
                    : "Unlimited tokens";
                const isSelected = !autoRouteEnabled && m.id === modelSlug;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      setModelSlug(m.id);
                      setAutoRouteEnabled(false);
                      setModelMenuOpen(false);
                      if (typeof window !== "undefined") {
                        window.localStorage.setItem("lumo_selected_model", m.id);
                      }
                      showToast(`Switched to ${m.displayName}`);
                    }}
                    style={{
                      textAlign: "left",
                      padding: "8px 10px",
                      borderRadius: 10,
                      border: isSelected
                        ? "1px solid var(--lumo-primary)"
                        : "1px solid transparent",
                      background: isSelected
                        ? "var(--lumo-primary-soft)"
                        : "transparent",
                      color: "var(--lumo-text-primary)",
                      cursor: "pointer",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong style={{ fontSize: 13.5 }}>{m.displayName}</strong>
                      {isSelected && (
                        <span style={{ fontSize: 11, color: "var(--lumo-primary)", fontWeight: 700 }}>
                          ✓
                        </span>
                      )}
                    </div>
                    <div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 2 }}>
                      {tokenLabel}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Right: New Chat Icon + Three-Dot Menu (Zero Clutter) */}
        <div style={{ display: "flex", alignItems: "center", gap: 6, position: "relative" }}>
          <button
            type="button"
            aria-label="New chat"
            title="New chat"
            onClick={() => {
              createNewConversation(activeProjectId);
              setLastPipelineBadge(null);
              showToast("New chat started");
            }}
            style={topIconBtn}
          >
            <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 20h9" />
              <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z" />
            </svg>
          </button>

          <button
            type="button"
            aria-label="Chat options and 20 tools"
            onClick={() => {
              setThreeDotOpen((o) => !o);
              setModelMenuOpen(false);
            }}
            style={topIconBtn}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
              <circle cx="5" cy="12" r="1.8" />
              <circle cx="12" cy="12" r="1.8" />
              <circle cx="19" cy="12" r="1.8" />
            </svg>
          </button>

          {threeDotOpen && (
            <div
              className="lumo-modal-card"
              style={{
                position: "absolute",
                top: "115%",
                right: 0,
                width: 270,
                background: "var(--lumo-bg-surface)",
                border: "1px solid var(--lumo-border-subtle)",
                borderRadius: 16,
                boxShadow: "var(--lumo-shadow-lg)",
                padding: 12,
                zIndex: 70,
                display: "flex",
                flexDirection: "column",
                gap: 6,
              }}
            >
              <button
                type="button"
                onClick={() => {
                  setThreeDotOpen(false);
                  setToolsDrawerOpen(true);
                }}
                style={{
                  ...menuActionStyle,
                  background: "var(--lumo-primary-soft)",
                  color: "var(--lumo-primary)",
                }}
              >
                ✨ Open All 20 Studio Tools
              </button>

              <button
                type="button"
                onClick={() => {
                  setThreeDotOpen(false);
                  setVoiceTalkOpen(true);
                  startLiveVoiceTurn();
                }}
                style={menuActionStyle}
              >
                🎙️ Live Voice Talk
              </button>

              <button
                type="button"
                onClick={() => {
                  setWebSearch((w) => !w);
                  showToast(!webSearch ? "Web Search ON" : "Web Search OFF");
                }}
                style={menuActionStyle}
              >
                🌐 Web Search: <strong>{webSearch ? "ON" : "OFF"}</strong>
              </button>

              <div
                style={{
                  borderTop: "1px solid var(--lumo-border-subtle)",
                  paddingTop: 8,
                  marginTop: 2,
                  display: "flex",
                  flexDirection: "column",
                  gap: 3,
                }}
              >
                <span style={{ fontSize: 10.5, fontWeight: 700, color: "var(--lumo-text-muted)", paddingLeft: 8 }}>
                  AUTO-INTELLIGENCE ENGINE
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setAutoApplyEnabled((v) => !v);
                    showToast(!autoApplyEnabled ? "⚡ Auto-Apply Features ON" : "Auto-Apply OFF");
                  }}
                  style={menuActionStyle}
                >
                  ⚡ Auto-Apply Tools: <strong>{autoApplyEnabled ? "ON" : "OFF"}</strong>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setFirewallEnabled((v) => !v);
                    showToast(!firewallEnabled ? "🔐 PII Firewall ON" : "PII Firewall OFF");
                  }}
                  style={menuActionStyle}
                >
                  🔐 PII Firewall: <strong>{firewallEnabled ? "ON" : "OFF"}</strong>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMemoryEnabled((v) => !v);
                    showToast(!memoryEnabled ? "🧠 Long-Term Memory ON" : "Memory OFF");
                  }}
                  style={menuActionStyle}
                >
                  🧠 Memory Recall: <strong>{memoryEnabled ? "ON" : "OFF"}</strong>
                </button>
                <button
                  type="button"
                  onClick={() => activateInChatTool("context")}
                  style={menuActionStyle}
                >
                  🗜️ Compress Context
                </button>
              </div>

              <div style={{ borderTop: "1px solid var(--lumo-border-subtle)", paddingTop: 8 }}>
                <label style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", fontWeight: 600 }}>
                  Thinking Mode
                </label>
                <select
                  value={think}
                  onChange={(e) => setThink(e.target.value)}
                  className="mt-1 w-full px-3 py-1.5 text-xs"
                >
                  {curModel.allowedThinkingModes.map((t) => (
                    <option key={t} value={t}>
                      {t.toUpperCase()}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", fontWeight: 600 }}>
                  Response Length
                </label>
                <select
                  value={responseLength}
                  onChange={(e) => setResponseLength(e.target.value as ResponseLengthMode)}
                  className="mt-1 w-full px-3 py-1.5 text-xs"
                >
                  <option value="short">Short</option>
                  <option value="balanced">Balanced</option>
                  <option value="detailed">Detailed</option>
                </select>
              </div>

              <div>
                <label style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", fontWeight: 600 }}>
                  Theme
                </label>
                <select
                  value={theme}
                  onChange={(e) => setTheme(e.target.value as ThemeMode)}
                  className="mt-1 w-full px-3 py-1.5 text-xs"
                >
                  <option value="system">System</option>
                  <option value="light">Light</option>
                  <option value="dark">Dark</option>
                </select>
              </div>

              <button
                type="button"
                onClick={() => {
                  setThreeDotOpen(false);
                  router.push("/");
                }}
                style={menuActionStyle}
              >
                🏠 Home Hub
              </button>
            </div>
          )}
        </div>
      </header>

      {/* TOAST */}
      {toast && (
        <div
          role="status"
          className="lumo-anim-msg-ai"
          style={{
            position: "fixed",
            top: 62,
            right: 16,
            zIndex: 210,
            background: "var(--lumo-primary)",
            color: "#ffffff",
            padding: "8px 14px",
            borderRadius: 12,
            fontSize: 12.5,
            fontWeight: 600,
            boxShadow: "var(--lumo-shadow-md)",
          }}
        >
          ✓ {toast}
        </div>
      )}

      {/* ==================== 20-FEATURE CATEGORIZED STUDIO DRAWER ==================== */}
      {toolsDrawerOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="LUMO 20-Feature Studio Dock"
          className="lumo-modal-backdrop"
          onClick={() => setToolsDrawerOpen(false)}
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 150,
            background: "var(--lumo-bg-overlay)",
            backdropFilter: "blur(5px)",
            display: "flex",
            justifyContent: "flex-end",
          }}
        >
          <aside
            className="lumo-drawer-anim"
            onClick={(e) => e.stopPropagation()}
            style={{
              width: 390,
              maxWidth: "92vw",
              height: "100dvh",
              background: "var(--lumo-bg-surface)",
              borderLeft: "1px solid var(--lumo-border-subtle)",
              padding: 16,
              display: "flex",
              flexDirection: "column",
              gap: 12,
              overflowY: "auto",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div>
                <strong style={{ fontSize: 15 }}>✨ LUMO Studio Tools (20)</strong>
                <div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)" }}>
                  Tap any tool to run it directly inside Chat
                </div>
              </div>
              <button
                type="button"
                onClick={() => setToolsDrawerOpen(false)}
                style={{
                  background: "none",
                  border: "none",
                  color: "var(--lumo-text-primary)",
                  fontSize: 17,
                  cursor: "pointer",
                }}
              >
                ✕
              </button>
            </div>

            <input
              type="search"
              value={toolsFilter}
              onChange={(e) => setToolsFilter(e.target.value)}
              placeholder="🔍 Search all 20 tools (canvas, repo, firewall...)"
              className="w-full px-3 py-2 text-xs"
            />

            {(["agents", "memory", "studio", "trust"] as const).map((cat) => {
              const items = filteredStudioTools.filter((t) => t.category === cat);
              if (items.length === 0) return null;
              return (
                <div key={cat} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div
                    style={{
                      fontSize: 11,
                      fontWeight: 700,
                      textTransform: "uppercase",
                      letterSpacing: "0.04em",
                      color: "var(--lumo-text-muted)",
                    }}
                  >
                    {STUDIO_CATEGORY_LABELS[cat]}
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                    {items.map((tool) => (
                      <button
                        key={tool.id}
                        type="button"
                        className="lumo-chip-hover"
                        onClick={() => activateInChatTool(tool.id)}
                        style={{
                          textAlign: "left",
                          padding: "9px 10px",
                          borderRadius: 11,
                          background: "var(--lumo-bg-elevated)",
                          border: "1px solid var(--lumo-border-subtle)",
                          color: "var(--lumo-text-primary)",
                          cursor: "pointer",
                          display: "flex",
                          flexDirection: "column",
                          gap: 3,
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                          <span style={{ fontSize: 12.5, fontWeight: 700 }}>
                            {tool.icon} {tool.label}
                          </span>
                          <span style={{ fontSize: 10, color: "var(--lumo-primary)", fontWeight: 700 }}>
                            #{tool.num}
                          </span>
                        </div>
                        <div style={{ fontSize: 11, color: "var(--lumo-text-muted)", lineHeight: 1.35 }}>
                          {tool.shortDesc}
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </aside>
        </div>
      )}

      {/* ACTIVE STUDIO TOOL MODAL OVERLAY */}
      {renderActiveStudioModal()}

      {/* PROJECTS & CONVERSATIONS SIDEBAR DRAWER */}
      {sidebarOpen && (
        <div
          className="lumo-modal-backdrop"
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 110,
            background: "var(--lumo-bg-overlay)",
            display: "flex",
          }}
          onClick={() => setSidebarOpen(false)}
        >
          <aside
            onClick={(e) => e.stopPropagation()}
            style={{
              width: 300,
              maxWidth: "85vw",
              height: "100dvh",
              background: "var(--lumo-bg-surface)",
              padding: 14,
              display: "flex",
              flexDirection: "column",
              gap: 10,
              overflowY: "auto",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <strong>Projects & Chats</strong>
              <button
                type="button"
                onClick={() => setSidebarOpen(false)}
                style={{
                  background: "none",
                  border: "none",
                  fontSize: 16,
                  cursor: "pointer",
                  color: "var(--lumo-text-primary)",
                }}
              >
                ✕
              </button>
            </div>

            <button
              type="button"
              onClick={() => {
                createNewConversation(activeProjectId);
                setSidebarOpen(false);
              }}
              className="lumo-btn-orange"
              style={{ width: "100%" }}
            >
              + New Chat
            </button>

            <button
              type="button"
              onClick={() => {
                setSidebarOpen(false);
                openStudioTool("workspaces");
              }}
              className="lumo-pill-dark"
              style={{ width: "100%", justifyContent: "center" }}
            >
              📁 Open RAG Workspaces (#7)
            </button>

            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search chats..."
              className="w-full px-3 py-2 text-xs"
            />

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
                PROJECTS
              </span>
              <button
                type="button"
                onClick={() => setCreatingProject((v) => !v)}
                style={{
                  background: "none",
                  border: "none",
                  color: "var(--lumo-primary)",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {creatingProject ? "Cancel" : "+ New"}
              </button>
            </div>

            {creatingProject && (
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <input
                  value={newProjectName}
                  onChange={(e) => setNewProjectName(e.target.value)}
                  placeholder="Project name"
                  className="w-full px-3 py-1.5 text-xs"
                />

            <LumoProToolbar
              tone={proTone}
              onToneChange={setProTone}
              onEnhancePrompt={() => setInput((prev: string) => enhanceRoughPrompt(prev))}
              onExportChat={() => exportChatAsMarkdown((activeBranch as any[]).map((m: any) => ({ role: m.role, content: String(m.content || "") })))}
              pinnedCount={pinnedVault.length}
              onOpenPins={() => setVaultOpen((v) => !v)}
            />
            {vaultOpen ? (
              <div style={{ marginBottom: 8, padding: 10, borderRadius: 12, background: "rgba(15,23,42,0.92)", border: "1px solid rgba(251,191,36,0.35)", fontSize: 12, color: "#e2e8f0" }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <strong>📌 Pinned Vault ({pinnedVault.length})</strong>
                  <button type="button" onClick={() => { const last = [...(activeBranch as any[])].reverse().find((m: any) => m.role === "assistant"); if (last?.content) setPinnedVault((p) => [String(last.content).slice(0, 280), ...p.slice(0, 9)]); }} style={{ background: "#2563eb", color: "#fff", border: "none", borderRadius: 6, padding: "2px 8px", fontSize: 11, cursor: "pointer" }}>+ Pin Last Reply</button>
                </div>
                {pinnedVault.length === 0 ? <div style={{ color: "#94a3b8" }}>Koi pinned message nahi hai. &ldquo;+ Pin Last Reply&rdquo; dabakar save karo.</div> : pinnedVault.map((item, i) => <div key={i} style={{ padding: "4px 0", borderTop: "1px solid rgba(148,163,184,0.15)" }}>{item}</div>)}
              </div>
            ) : null}
                <textarea
                  rows={2}
                  value={newProjectInstructions}
                  onChange={(e) => setNewProjectInstructions(e.target.value)}
                  placeholder="Project instructions (optional)"
                  className="w-full px-3 py-1.5 text-xs"
                />
                <button
                  type="button"
                  onClick={() => {
                    const p = createProject(newProjectName, newProjectInstructions);
                    if (p) {
                      setActiveProjectId(p.id);
                      setNewProjectName("");
                      setNewProjectInstructions("");
                      setCreatingProject(false);
                      showToast(`Project "${p.name}" created`);
                    }
                  }}
                  className="lumo-btn-orange"
                >
                  Create Project
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={() => setActiveProjectId(null)}
              style={{
                textAlign: "left",
                padding: "6px 8px",
                borderRadius: 8,
                border: "none",
                background: activeProjectId === null ? "var(--lumo-primary-soft)" : "transparent",
                color: activeProjectId === null ? "var(--lumo-primary)" : "var(--lumo-text-primary)",
                fontSize: 13,
                cursor: "pointer",
              }}
            >
              All Conversations
            </button>

            {projects.map((p) => (
              <div key={p.id} style={{ display: "flex", alignItems: "center", gap: 4 }}>
                <button
                  type="button"
                  onClick={() => setActiveProjectId(p.id)}
                  style={{
                    flex: 1,
                    textAlign: "left",
                    background: "none",
                    border: "none",
                    color: activeProjectId === p.id ? "var(--lumo-primary)" : "var(--lumo-text-primary)",
                    fontSize: 13,
                    cursor: "pointer",
                  }}
                >
                  📁 {p.name}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const r = window.prompt("Rename project:", p.name);
                    if (r) renameProject(p.id, r);
                  }}
                  style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}
                >
                  ✏️
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (window.confirm(`Delete project "${p.name}"?`)) deleteProject(p.id);
                  }}
                  style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}
                >
                  🗑️
                </button>
              </div>
            ))}

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 6 }}>
              <span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
                {showArchived ? "ARCHIVED" : "RECENT CHATS"}
              </span>
              <button
                type="button"
                onClick={() => setShowArchived((v) => !v)}
                style={{ background: "none", border: "none", color: "var(--lumo-primary)", fontSize: 11.5, cursor: "pointer" }}
              >
                {showArchived ? "Active" : "Archived"}
              </button>
            </div>

            {filteredConversations.map((c) => (
              <div key={c.id} style={{ display: "flex", alignItems: "center", gap: 4 }}>
                <button
                  type="button"
                  onClick={() => {
                    selectConversation(c.id);
                    setSidebarOpen(false);
                  }}
                  style={{
                    flex: 1,
                    textAlign: "left",
                    padding: "7px 8px",
                    borderRadius: 8,
                    border: "none",
                    background: c.id === activeConversationId ? "var(--lumo-primary-soft)" : "transparent",
                    color: "var(--lumo-text-primary)",
                    fontSize: 13,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                    cursor: "pointer",
                  }}
                >
                  {c.pinned ? "📌 " : "💬 "}
                  {c.title}
                </button>
                <button type="button" onClick={() => togglePinConversation(c.id)} style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}>
                  📌
                </button>
                <button type="button" onClick={() => toggleArchiveConversation(c.id)} style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}>
                  📦
                </button>
              </div>
            ))}

            {savedPrompts.length > 0 && (
              <div style={{ marginTop: 8 }}>
                <span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
                  SAVED PROMPTS
                </span>
                <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 4 }}>
                  {savedPrompts.slice(0, 5).map((sp) => (
                    <button
                      key={sp.id}
                      type="button"
                      onClick={() => {
                        setInput(sp.content);
                        setSidebarOpen(false);
                      }}
                      style={menuActionStyle}
                    >
                      ★ {sp.title}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </aside>
        </div>
      )}

      {/* ==================== CLEAN CHAT FEED ==================== */}
      <main
        onScroll={(e) => {
          const el = e.currentTarget;
          setShowScrollBottom(el.scrollHeight - el.scrollTop - el.clientHeight > 180);
        }}
        style={{ flex: 1, overflowY: "auto", padding: "8px 16px 24px" }}
      >
        <div style={{ maxWidth: 780, margin: "0 auto", display: "flex", flexDirection: "column", gap: 18 }}>
          {activeBranch.length === 0 && !isStreaming && !isToolRunning && (
            <div className="lumo-anim-msg-ai" style={{ marginTop: "14vh", textAlign: "center", padding: "20px 12px" }}>
              <div
                style={{
                  width: 50,
                  height: 50,
                  margin: "0 auto 14px",
                  borderRadius: 16,
                  background: "linear-gradient(135deg, #2563eb, #3b82f6)",
                  color: "#ffffff",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: 22,
                  boxShadow: "0 8px 26px var(--lumo-primary-glow)",
                }}
              >
                ✦
              </div>
              <h1 style={{ margin: 0, fontSize: "1.65rem", fontWeight: 800 }}>
                Hello, how can I help?
              </h1>
              <p style={{ color: "var(--lumo-text-muted)", fontSize: "0.9rem", marginTop: 6 }}>
                Ask anything, compare options, attach screenshots/files, or tap the voice wave for neural Live Talk.
              </p>
            </div>
          )}

          {activeBranch.map((msg, idx) => {
            const isUser = msg.role === "user";
            const isEditing = editingMsgId === msg.id;
            const isLastAssistant = !isUser && idx === activeBranch.length - 1;
            const prevUserMsg =
              !isUser && idx > 0 && activeBranch[idx - 1]?.role === "user"
                ? activeBranch[idx - 1].content
                : "";
            const inlineFact = factCheckMap[msg.id];
            const poll = !isUser ? buildInteractivePoll(prevUserMsg, msg.content) : null;
            const followUps =
              isLastAssistant && !isStreaming
                ? buildSmartFollowUps(msg.content, prevUserMsg)
                : [];
            const chosenPollId = selectedPollChoice[msg.id];
            const needsContinueBtn =
              isLastAssistant &&
              !isStreaming &&
              (msg.finish_reason === "truncated" ||
                msg.finish_reason === "length" ||
                msg.finish_reason === "continuation_limit");

            return (
              <article
                key={msg.id}
                className={isUser ? "lumo-anim-msg-user" : "lumo-anim-msg-ai"}
                style={{
                  alignSelf: isUser ? "flex-end" : "stretch",
                  maxWidth: isUser ? "86%" : "100%",
                  padding: isUser ? "11px 16px" : "8px 2px",
                  borderRadius: isUser ? "20px 20px 6px 20px" : 12,
                  background: isUser ? "var(--lumo-user-bubble)" : "transparent",
                  border: isUser ? "1px solid var(--lumo-user-border)" : "none",
                }}
              >
                {!isUser && (
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 4 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                      <span style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-primary)" }}>
                        ✦ {curModel.displayName}
                      </span>
                      {isLastAssistant && lastPipelineBadge?.autoAppliedFeature && (
                        <span
                          style={{
                            fontSize: 11,
                            padding: "2px 8px",
                            borderRadius: 999,
                            background: "var(--lumo-primary-soft)",
                            color: "var(--lumo-primary)",
                            fontWeight: 600,
                          }}
                        >
                          {lastPipelineBadge.autoAppliedFeature}
                        </span>
                      )}
                      {isLastAssistant && (lastPipelineBadge?.piiVaulted || 0) > 0 && (
                        <span
                          style={{
                            fontSize: 11,
                            padding: "2px 8px",
                            borderRadius: 999,
                            background: "rgba(34, 197, 94, 0.14)",
                            color: "#4ade80",
                            fontWeight: 600,
                          }}
                        >
                          🔐 {lastPipelineBadge?.piiVaulted} PII protected
                        </span>
                      )}
                    </div>
                    <BranchSelector
                      currentMessage={msg}
                      siblings={getSiblings(msg)}
                      onSelectBranch={selectBranchNode}
                    />
                  </div>
                )}

                {msg.attachments && msg.attachments.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
                    {msg.attachments.map((att) =>
                      att.type === "image" && att.dataUrl ? (
                        <img key={att.id} src={att.dataUrl} alt={att.name} style={{ maxHeight: 160, borderRadius: 10 }} />
                      ) : (
                        <span key={att.id} className="lumo-pill-dark">📄 {att.name}</span>
                      )
                    )}
                  </div>
                )}

                {isEditing ? (
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    <textarea
                      rows={3}
                      value={editingText}
                      onChange={(e) => setEditingText(e.target.value)}
                      className="w-full p-2.5 text-sm"
                    />
                    <div style={{ display: "flex", gap: 8 }}>
                      <button
                        type="button"
                        onClick={async () => {
                          const updated = editingText.trim();
                          setEditingMsgId(null);
                          if (updated) {
                            await editAndBranch(msg.id, updated, modelSlug, think, responseLength);
                          }
                        }}
                        className="lumo-btn-orange"
                      >
                        Save & Resend
                      </button>
                      <button type="button" onClick={() => setEditingMsgId(null)} className="lumo-pill-dark">
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <div>
                    {!isUser && msg.reasoning_content && (
                      <details
                        style={{
                          marginBottom: 10,
                          padding: "8px 12px",
                          borderRadius: 12,
                          background: "var(--lumo-bg-surface)",
                          border: "1px solid var(--lumo-border-subtle)",
                          fontSize: 12.5,
                        }}
                      >
                        <summary
                          style={{
                            cursor: "pointer",
                            fontWeight: 700,
                            color: "var(--lumo-text-muted)",
                            userSelect: "none",
                          }}
                        >
                          💭 Model Thinking ({Math.max(1, Math.ceil(msg.reasoning_content.length / 4))} tok)
                          {msg.continuation_count ? ` • ${msg.continuation_count + 1} parts` : ""}
                        </summary>
                        <pre
                          style={{
                            margin: "8px 0 0",
                            whiteSpace: "pre-wrap",
                            fontFamily: "inherit",
                            fontSize: 12.5,
                            lineHeight: 1.55,
                            color: "var(--lumo-text-muted)",
                            maxHeight: 260,
                            overflowY: "auto",
                          }}
                        >
                          {msg.reasoning_content}
                        </pre>
                      </details>
                    )}
                    {renderFormattedMessage(msg.content, showToast, false, () =>
                      openStudioTool("canvas")
                    )}
                    {needsContinueBtn && (
                      <div style={{ marginTop: 10 }}>
                        <button
                          type="button"
                          onClick={() => void continueGeneration(modelSlug, think, responseLength)}
                          className="lumo-btn-orange"
                          style={{ fontSize: 12.5, padding: "6px 14px" }}
                        >
                          ⏩ Continue Generating Seamlessly
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {/* INTERACTIVE IN-CHAT POLL / OPTION PICKER */}
                {!isUser && poll && (
                  <div
                    className="lumo-anim-msg-ai"
                    style={{
                      marginTop: 12,
                      padding: 12,
                      borderRadius: 14,
                      background: "var(--lumo-bg-surface)",
                      border: "1px solid var(--lumo-border-subtle)",
                      display: "flex",
                      flexDirection: "column",
                      gap: 8,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <span style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-text-primary)" }}>
                        ⚖️ {poll.question}
                      </span>
                      <button
                        type="button"
                        onClick={() => openStudioTool("council")}
                        style={{
                          background: "none",
                          border: "none",
                          color: "var(--lumo-primary)",
                          fontSize: 11.5,
                          fontWeight: 600,
                          cursor: "pointer",
                        }}
                      >
                        AI Council →
                      </button>
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                      {poll.options.map((opt) => {
                        const isPicked = chosenPollId === opt.id;
                        return (
                          <button
                            key={opt.id}
                            type="button"
                            className="lumo-chip-hover"
                            onClick={() => {
                              setSelectedPollChoice((prev) => ({ ...prev, [msg.id]: opt.id }));
                            }}
                            style={{
                              textAlign: "left",
                              padding: "9px 12px",
                              borderRadius: 10,
                              border: isPicked
                                ? "1.5px solid var(--lumo-primary)"
                                : "1px solid var(--lumo-border-subtle)",
                              background: isPicked
                                ? "var(--lumo-primary-soft)"
                                : "var(--lumo-bg-elevated)",
                              color: "var(--lumo-text-primary)",
                              cursor: "pointer",
                              display: "flex",
                              alignItems: "center",
                              justifyContent: "space-between",
                              gap: 10,
                            }}
                          >
                            <div>
                              <div style={{ fontSize: 13, fontWeight: 700 }}>
                                {isPicked ? "● " : "○ "}
                                {opt.title}
                              </div>
                              <div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 2 }}>
                                {opt.summary}
                              </div>
                            </div>
                            {opt.recommended && (
                              <span
                                style={{
                                  fontSize: 10.5,
                                  fontWeight: 700,
                                  padding: "2px 8px",
                                  borderRadius: 999,
                                  background: "rgba(34, 197, 94, 0.16)",
                                  color: "#4ade80",
                                  flexShrink: 0,
                                }}
                              >
                                Recommended
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                    {chosenPollId && (
                      <div style={{ display: "flex", justifyContent: "flex-end" }}>
                        <button
                          type="button"
                          onClick={() => {
                            const picked = poll.options.find((o) => o.id === chosenPollId);
                            if (picked) {
                              void sendWithPipeline(
                                `Main "${picked.title}" choose kar raha hoon. Ab iske saath aage proceed karo aur complete implementation step-by-step do.`
                              );
                            }
                          }}
                          className="lumo-btn-orange"
                          style={{ fontSize: 12.5, padding: "7px 14px" }}
                        >
                          Proceed with Selected Option →
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {/* INLINE FACT CHECK BADGE */}
                {!isUser && inlineFact && (
                  <div
                    className="lumo-anim-msg-ai"
                    style={{
                      marginTop: 8,
                      padding: "6px 10px",
                      borderRadius: 9,
                      fontSize: 12,
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 10,
                      background:
                        inlineFact.contradicted > 0
                          ? "rgba(239, 68, 68, 0.12)"
                          : "rgba(34, 197, 94, 0.12)",
                      border:
                        inlineFact.contradicted > 0
                          ? "1px solid rgba(239, 68, 68, 0.4)"
                          : "1px solid rgba(34, 197, 94, 0.35)",
                    }}
                  >
                    <span>
                      🛡️ Trust <strong>{Math.round(inlineFact.trustScore)}%</strong> · {inlineFact.grade} ({inlineFact.totalClaims} claims)
                    </span>
                    <button
                      type="button"
                      onClick={() => openStudioTool("hallucination")}
                      style={{
                        background: "none",
                        border: "none",
                        color: "var(--lumo-primary)",
                        fontWeight: 700,
                        cursor: "pointer",
                        fontSize: 11.5,
                      }}
                    >
                      Inspect →
                    </button>
                  </div>
                )}

                {isUser && !isEditing && (
                  <div style={{ display: "flex", gap: 10, marginTop: 6 }}>
                    <button
                      type="button"
                      onClick={() => {
                        setEditingMsgId(msg.id);
                        setEditingText(msg.content);
                      }}
                      style={{ background: "none", border: "none", color: "var(--lumo-text-muted)", fontSize: 11.5, cursor: "pointer" }}
                    >
                      ✏️ Edit
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        savePrompt(msg.content.slice(0, 32), msg.content, activeProjectId);
                        showToast("Prompt saved");
                      }}
                      style={{ background: "none", border: "none", color: "var(--lumo-text-muted)", fontSize: 11.5, cursor: "pointer" }}
                    >
                      ★ Save
                    </button>
                  </div>
                )}

                {/* CLEAN GEMINI-STYLE ICON-ONLY ACTION BAR (👍 👎 Share Copy ⋮ + 🔊 right) */}
                {!isUser && (
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      marginTop: 10,
                      position: "relative",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <button
                        type="button"
                        aria-label="Helpful"
                        title="Helpful"
                        onClick={() => {
                          submitFeedback(msg.id, "helpful");
                          showToast("Marked helpful");
                        }}
                        style={{
                          ...iconActionBtn,
                          color:
                            submittedFeedbackIds[msg.id] === "helpful"
                              ? "var(--lumo-primary)"
                              : "var(--lumo-text-muted)",
                        }}
                      >
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
                          <path d="M7 10v12" />
                          <path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2h0a3.13 3.13 0 0 1 3 3.88Z" />
                        </svg>
                      </button>

                      <button
                        type="button"
                        aria-label="Not helpful"
                        title="Not helpful"
                        onClick={() => {
                          submitFeedback(msg.id, "not_helpful");
                          showToast("Feedback recorded");
                        }}
                        style={{
                          ...iconActionBtn,
                          color:
                            submittedFeedbackIds[msg.id] === "not_helpful"
                              ? "var(--lumo-danger)"
                              : "var(--lumo-text-muted)",
                        }}
                      >
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
                          <path d="M17 14V2" />
                          <path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22h0a3.13 3.13 0 0 1-3-3.88Z" />
                        </svg>
                      </button>

                      <button
                        type="button"
                        aria-label="Share response"
                        title="Share"
                        onClick={() => shareAnswer(msg.content)}
                        style={iconActionBtn}
                      >
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
                          <circle cx="18" cy="5" r="3" />
                          <circle cx="6" cy="12" r="3" />
                          <circle cx="18" cy="19" r="3" />
                          <line x1="8.59" y1="13.51" x2="15.42" y2="17.49" />
                          <line x1="15.41" y1="6.51" x2="8.59" y2="10.49" />
                        </svg>
                      </button>

                      <button
                        type="button"
                        aria-label="Copy response"
                        title="Copy"
                        onClick={() => {
                          navigator.clipboard?.writeText(msg.content);
                          showToast("Copied");
                        }}
                        style={iconActionBtn}
                      >
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
                          <rect width="14" height="14" x="8" y="8" rx="2" ry="2" />
                          <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
                        </svg>
                      </button>

                      <button
                        type="button"
                        aria-label="More response actions"
                        title="More"
                        onClick={() =>
                          setOpenMoreMenuId((cur) => (cur === msg.id ? null : msg.id))
                        }
                        style={iconActionBtn}
                      >
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
                          <circle cx="5" cy="12" r="1.7" />
                          <circle cx="12" cy="12" r="1.7" />
                          <circle cx="19" cy="12" r="1.7" />
                        </svg>
                      </button>
                    </div>

                    {/* Right: Neural Read-Aloud Speaker Icon */}
                    <button
                      type="button"
                      aria-label={speakingMsgId === msg.id ? "Stop listening" : "Listen aloud"}
                      title={speakingMsgId === msg.id ? "Stop" : "Listen (Neural Voice)"}
                      onClick={() =>
                        speakingMsgId === msg.id ? stopSpeaking() : void speakText(msg.content, msg.id)
                      }
                      style={{
                        ...iconActionBtn,
                        color:
                          speakingMsgId === msg.id
                            ? "var(--lumo-primary)"
                            : "var(--lumo-text-muted)",
                      }}
                    >
                      {speakingMsgId === msg.id ? (
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor">
                          <rect x="6" y="6" width="12" height="12" rx="2" />
                        </svg>
                      ) : (
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
                          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                          <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                          <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
                        </svg>
                      )}
                    </button>

                    {openMoreMenuId === msg.id && (
                      <div
                        className="lumo-modal-card"
                        style={{
                          position: "absolute",
                          bottom: "115%",
                          left: 0,
                          width: 210,
                          background: "var(--lumo-bg-surface)",
                          border: "1px solid var(--lumo-border-subtle)",
                          borderRadius: 12,
                          boxShadow: "var(--lumo-shadow-md)",
                          padding: 6,
                          zIndex: 50,
                          display: "flex",
                          flexDirection: "column",
                          gap: 3,
                        }}
                      >
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            setOpenMoreMenuId(null);
                            void runInlineFactCheck(msg);
                          }}
                        >
                          🛡️ {checkingMsgId === msg.id ? "Checking…" : "Fact Check Claims"}
                        </button>
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            openStudioTool("canvas");
                            setOpenMoreMenuId(null);
                          }}
                        >
                          🎨 Open Live Canvas
                        </button>
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            openStudioTool("branching");
                            setOpenMoreMenuId(null);
                          }}
                        >
                          🌳 Open Branch Tree
                        </button>
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            void regenerateLastResponse(modelSlug, think, responseLength);
                            setOpenMoreMenuId(null);
                          }}
                        >
                          🔄 Regenerate
                        </button>
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            void continueGeneration(modelSlug, think, responseLength);
                            setOpenMoreMenuId(null);
                          }}
                        >
                          ⏩ Continue
                        </button>
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            saveResponse(msg.content.slice(0, 40), msg.content, modelSlug, activeProjectId);
                            setOpenMoreMenuId(null);
                            showToast("Saved");
                          }}
                        >
                          💾 Save to Project
                        </button>
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            exportMarkdown(msg);
                            setOpenMoreMenuId(null);
                          }}
                        >
                          ⬇ Export Markdown
                        </button>
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            exportPDF(msg);
                            setOpenMoreMenuId(null);
                          }}
                        >
                          🖨️ Export PDF
                        </button>
                        <button
                          type="button"
                          style={menuActionStyle}
                          onClick={() => {
                            setDetailsModalMsg(msg);
                            setOpenMoreMenuId(null);
                          }}
                        >
                          ℹ️ Response Details
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {/* CONTEXTUAL NEXT-STEP / PROCEED CHIPS (Only on Latest Reply) */}
                {followUps.length > 0 && (
                  <div
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      gap: 7,
                      marginTop: 12,
                    }}
                  >
                    {followUps.map((act, fi) => (
                      <button
                        key={act.id}
                        type="button"
                        className="lumo-chip-hover lumo-anim-msg-ai"
                        style={{
                          animationDelay: `${fi * 0.06}s`,
                          display: "inline-flex",
                          alignItems: "center",
                          gap: 6,
                          padding: "6px 12px",
                          borderRadius: 999,
                          background: "var(--lumo-bg-surface)",
                          border: "1px solid var(--lumo-border-subtle)",
                          color: "var(--lumo-text-primary)",
                          fontSize: 12,
                          fontWeight: 600,
                          cursor: "pointer",
                        }}
                        onClick={() => {
                          if (act.kind === "tool" && act.toolId) {
                            openStudioTool(act.toolId);
                          } else if (act.prompt) {
                            void sendWithPipeline(act.prompt);
                          }
                        }}
                      >
                        <span>{act.icon}</span>
                        <span>{act.label}</span>
                      </button>
                    ))}
                  </div>
                )}
              </article>
            );
          })}

          {isStreaming &&
            (streamingContent || streamingReasoning ? (
              <article className="lumo-anim-msg-ai" style={{ padding: "8px 2px" }}>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-primary)", marginBottom: 4 }}>
                  ✦ {curModel.displayName}
                  {continuationPart ? ` • Part ${continuationPart}` : ""}
                </div>
                {streamingReasoning && (
                  <details
                    open={!streamingContent}
                    style={{
                      marginBottom: 10,
                      padding: "8px 12px",
                      borderRadius: 12,
                      background: "var(--lumo-bg-surface)",
                      border: "1px solid var(--lumo-border-subtle)",
                      fontSize: 12.5,
                    }}
                  >
                    <summary
                      style={{
                        cursor: "pointer",
                        fontWeight: 700,
                        color: "var(--lumo-primary)",
                        userSelect: "none",
                      }}
                    >
                      💭 Thinking live…{continuationPart ? ` • Part ${continuationPart}` : ""}
                    </summary>
                    <pre
                      style={{
                        margin: "8px 0 0",
                        whiteSpace: "pre-wrap",
                        fontFamily: "inherit",
                        fontSize: 12.5,
                        lineHeight: 1.55,
                        color: "var(--lumo-text-muted)",
                        maxHeight: 220,
                        overflowY: "auto",
                      }}
                    >
                      {streamingReasoning}
                    </pre>
                  </details>
                )}
                <div>
                  {streamingContent &&
                    renderFormattedMessage(streamingContent, showToast, true, () =>
                      openStudioTool("canvas")
                    )}
                  <span className="lumo-stream-caret" />
                </div>
              </article>
            ) : (
              <NeuralThinkingVisualizer
                themeKey={activeVisualTheme}
                stageLabel={processingStage || `${curModel.displayName} thinking…`}
                firewallEnabled={firewallEnabled}
                memoryEnabled={memoryEnabled}
                autoRouteEnabled={autoRouteEnabled}
                activeStageIndex={pipelinePhaseIdx}
                engineLabel={`${curModel.displayName} • Thinking & live streaming`}
              />
            ))}

          {isToolRunning && (
            <article className="lumo-anim-msg-ai" style={{ padding: "8px 2px" }}>
              <div style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-primary)", marginBottom: 6, display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span>{toolMeta?.icon || "✦"} {toolMeta?.label || curModel.displayName}</span>
                {toolStage && <span style={{ fontSize: 11.5, fontWeight: 500, color: "var(--lumo-text-muted)" }}>• {toolStage}</span>}
              </div>
              {toolContent ? (
                <div>
                  {renderFormattedMessage(toolContent, showToast, true, () => openStudioTool("canvas"))}
                  <span className="lumo-stream-caret" />
                </div>
              ) : (
                <NeuralThinkingVisualizer
                  themeKey={activeVisualTheme}
                  stageLabel={toolStage || `${toolMeta?.label || curModel.displayName} running…`}
                  firewallEnabled={firewallEnabled}
                  memoryEnabled={memoryEnabled}
                  autoRouteEnabled={autoRouteEnabled}
                  activeStageIndex={3}
                  engineLabel={`${curModel.displayName} • Running directly in chat`}
                />
              )}
            </article>
          )}

          {error && (
            <div
              data-testid="workspace-honest-rejection"
              className="lumo-anim-msg-ai"
              style={{
                padding: "10px 14px",
                borderRadius: 12,
                background: "var(--lumo-danger-soft)",
                border: "1px solid var(--lumo-danger)",
                fontSize: 13,
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 8,
              }}
            >
              <span>⚠️ {error}</span>
              {lastFailedRequest && (
                <button type="button" onClick={() => void retryLastFailed()} className="lumo-btn-orange">
                  Retry
                </button>
              )}
            </div>
          )}
          <div ref={endRef} />
        </div>
      </main>

      {/* SCROLL TO BOTTOM BUTTON */}
      {showScrollBottom && (
        <button
          type="button"
          aria-label="Scroll to bottom"
          onClick={() => endRef.current?.scrollIntoView({ behavior: "smooth" })}
          style={{
            position: "absolute",
            bottom: 108,
            right: 20,
            zIndex: 30,
            width: 36,
            height: 36,
            borderRadius: "50%",
            background: "var(--lumo-bg-surface)",
            color: "var(--lumo-primary)",
            border: "1px solid var(--lumo-border-subtle)",
            boxShadow: "var(--lumo-shadow-md)",
            cursor: "pointer",
            fontWeight: 700,
          }}
        >
          ↓
        </button>
      )}

      {/* ==================== BOTTOM GEMINI-STYLE FLOATING COMPOSER ==================== */}
      <footer style={{ padding: "6px 12px 14px", background: "var(--lumo-bg-canvas)" }}>
        <input
          ref={imgInputRef}
          type="file"
          accept="image/*"
          multiple
          style={{ display: "none" }}
          onChange={(e) => {
            const files = e.target.files ? Array.from(e.target.files) : null;
            e.target.value = "";
            void handleFilesPicked(files, "image");
          }}
        />
        <input
          ref={camInputRef}
          type="file"
          accept="image/*"
          capture="environment"
          style={{ display: "none" }}
          onChange={(e) => {
            const files = e.target.files ? Array.from(e.target.files) : null;
            e.target.value = "";
            void handleFilesPicked(files, "image");
          }}
        />
        <input
          ref={fileInputRef}
          type="file"
          accept=".txt,.md,.json,.csv,.py,.js,.ts,.tsx,.html,.css,.sql,.pdf"
          multiple
          style={{ display: "none" }}
          onChange={(e) => {
            const files = e.target.files ? Array.from(e.target.files) : null;
            e.target.value = "";
            void handleFilesPicked(files, "file");
          }}
        />

        <div style={{ maxWidth: 780, margin: "0 auto", display: "flex", flexDirection: "column", gap: 8 }}>
          {voiceError && <div style={{ fontSize: 12, color: "var(--lumo-danger)" }}>⚠️ {voiceError}</div>}

          {/* /Slash Workflow Autocomplete Palette (Feature #10) */}
          {filteredSlashCommands.length > 0 && (
            <div
              className="lumo-modal-card"
              style={{
                padding: 8,
                borderRadius: 14,
                background: "var(--lumo-bg-surface)",
                border: "1px solid var(--lumo-primary)",
                boxShadow: "var(--lumo-shadow-md)",
                display: "flex",
                flexDirection: "column",
                gap: 4,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "2px 6px" }}>
                <span style={{ fontSize: 11, fontWeight: 700, color: "var(--lumo-primary)" }}>
                  ⚡ /SLASH WORKFLOWS
                </span>
                <button
                  type="button"
                  onClick={() => openStudioTool("workflows")}
                  style={{ background: "none", border: "none", color: "var(--lumo-text-muted)", fontSize: 11, cursor: "pointer" }}
                >
                  Open Studio →
                </button>
              </div>
              {filteredSlashCommands.map((sc) => (
                <button
                  key={sc.cmd}
                  type="button"
                  onClick={() => setInput(`${sc.cmd} `)}
                  style={{
                    ...menuActionStyle,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                  }}
                >
                  <strong style={{ color: "var(--lumo-primary)" }}>{sc.cmd}</strong>
                  <span style={{ fontSize: 11.5, color: "var(--lumo-text-muted)" }}>{sc.hint}</span>
                </button>
              ))}
            </div>
          )}

          {/* Voice Typing Stage 2: Live Waveform */}
          {voiceStage === "recording" && (
            <div
              className="lumo-anim-msg-ai"
              style={{
                padding: "10px 14px",
                borderRadius: 16,
                background: "var(--lumo-primary-soft)",
                border: "1px solid var(--lumo-primary)",
                display: "flex",
                flexDirection: "column",
                gap: 8,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 13, fontWeight: 700, color: "var(--lumo-primary)" }}>
                  🎙️ Listening… {String(Math.floor(recordingSeconds / 60)).padStart(2, "0")}:
                  {String(recordingSeconds % 60).padStart(2, "0")}
                </span>
                <div style={{ display: "flex", gap: 6 }}>
                  <button type="button" onClick={cancelVoiceTyping} className="lumo-pill-dark">Cancel</button>
                  <button type="button" onClick={finishVoiceTyping} className="lumo-btn-orange">Done</button>
                </div>
              </div>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 4, height: 32 }}>
                {waveformBars.map((h, i) => (
                  <div
                    key={i}
                    style={{
                      width: 4,
                      height: `${h}%`,
                      borderRadius: 4,
                      background: "var(--lumo-primary)",
                      transition: "height 0.08s linear",
                    }}
                  />
                ))}
              </div>
              {transcriptPreview && <div style={{ fontSize: 13 }}>“{transcriptPreview}”</div>}
            </div>
          )}

          {/* Voice Typing Stage 3: Editable Preview */}
          {voiceStage === "preview" && (
            <div
              className="lumo-anim-msg-ai"
              style={{
                padding: 10,
                borderRadius: 14,
                background: "var(--lumo-bg-surface)",
                border: "1px solid var(--lumo-primary)",
                display: "flex",
                flexDirection: "column",
                gap: 8,
              }}
            >
              <textarea
                rows={2}
                value={transcriptPreview}
                onChange={(e) => setTranscriptPreview(e.target.value)}
                placeholder="Edit recognized text..."
                className="w-full p-2 text-sm"
              />
              <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                <button type="button" onClick={cancelVoiceTyping} className="lumo-pill-dark">Clear</button>
                <button
                  type="button"
                  onClick={async () => {
                    const t = transcriptPreview.trim();
                    cancelVoiceTyping();
                    if (t) await sendWithPipeline(t);
                  }}
                  className="lumo-btn-orange"
                >
                  Send to LUMO
                </button>
              </div>
            </div>
          )}

          {/* + Attachment & Quick-Tool Popover */}
          {!isStreaming && (liveSources.length > 0 || claimVerification || recalledMemories.length > 0 || memoryNotice || connectorProposals.length > 0 || scheduledTasks.length > 0) && (
  <div style={{ maxWidth: 780, margin: "0 auto 8px", padding: "0 12px" }}>
    <CitationChips sources={liveSources} />
    <ClaimVerificationBar result={claimVerification} />
    <ScheduledTasksCard
      tasks={scheduledTasks}
      onToggleStatus={(id, st) =>
        setScheduledTasks((prev) => prev.map((x) => (x.task_id === id ? { ...x, status: st } : x)))
      }
      onDelete={(id) => setScheduledTasks((prev) => prev.filter((x) => x.task_id !== id))}
    />
    <ConnectorConfirmCards
      proposals={connectorProposals}
      onUpdated={(upd) =>
        setConnectorProposals((prev) => prev.map((x) => (x.proposal_id === upd.proposal_id ? upd : x)))
      }
    />
    <MemoryUsedPill
      memories={recalledMemories}
      notice={memoryNotice}
      onDeleteMemory={(id) => setRecalledMemories((prev) => prev.filter((x) => x.memory_id !== id))}
      onTogglePin={(id, pinned) =>
        setRecalledMemories((prev) => prev.map((x) => (x.memory_id === id ? { ...x, pinned } : x)))
      }
    />
  </div>
)}
{socketDropState !== "idle" && !isStreaming && (
  <div style={{ maxWidth: 780, margin: '0 auto 8px', padding: '0 12px' }}>
    <SocketRecoveryBar
      state={socketDropState}
      onContinue={() => {
        clearSocketDrop();
        void sendMessage("Continue seamlessly from the exact last sentence without repeating anything.");
      }}
    />
  </div>
)}
<div style={{ maxWidth: 780, margin: "0 auto 6px", padding: "0 12px", display: "flex", justifyContent: "flex-end", alignItems: "center", gap: 8 }}>
  <ReducedMotionToggle />
  <LivingOrb
    state={neuralVoice.orbState}
    amplitudeRef={neuralVoice.amplitudeRef}
    size={36}
    title="Open LUMO Live Neural Voice"
    onClick={() => {
      neuralVoice.unlockAudioOnTap();
      neuralVoice.setSheetOpen(true);
    }}
  />
</div>
<VoiceSheet
  open={neuralVoice.sheetOpen}
  orbState={neuralVoice.orbState}
  voiceId={neuralVoice.voiceId}
  onVoiceChange={neuralVoice.setVoiceId}
  liveCaption={neuralVoice.liveCaption}
  statusNotice={neuralVoice.statusNotice}
  voiceStatus={neuralVoice.voiceStatus}
  amplitudeRef={neuralVoice.amplitudeRef}
  barsRef={neuralVoice.barsRef}
  onStartListening={() => void neuralVoice.startListening()}
  onStopListening={neuralVoice.stopListeningAndSend}
  onStopSpeaking={neuralVoice.stopSpeakingImmediately}
  onClose={neuralVoice.closeVoiceSheet}
/>
<HinglishQuickPrompts
  visible={activeBranch.length === 0 && !isStreaming}
  onSelect={(txt) => void sendMessage(txt)}
/>
<ConnectorConnectRow visible={plusOpen} />
{plusOpen && (
            <div
              className="lumo-modal-card"
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: 7,
                padding: 10,
                borderRadius: 16,
                background: "var(--lumo-bg-surface)",
                border: "1px solid var(--lumo-border-subtle)",
                boxShadow: "var(--lumo-shadow-md)",
              }}
            >
              <button type="button" onClick={() => imgInputRef.current?.click()} className="lumo-pill-dark">🖼️ Image</button>
              <button type="button" onClick={() => camInputRef.current?.click()} className="lumo-pill-dark">📷 Camera</button>
              <button type="button" onClick={() => fileInputRef.current?.click()} className="lumo-pill-dark">📄 File / CSV</button>
              <button
                type="button"
                onClick={() => {
                  setPinnedFeature((p) => (p === "canvas" ? null : "canvas"));
                  setPlusOpen(false);
                }}
                className={pinnedFeature === "canvas" ? "lumo-btn-orange" : "lumo-pill-dark"}
              >
                🎨 Canvas
              </button>
              <button type="button" onClick={() => activateInChatTool("image_gen")} className="lumo-pill-dark">🖼️ Generate Image</button>
              <button type="button" onClick={() => activateInChatTool("file_creator")} className="lumo-pill-dark">📄 Create File</button>
              <button type="button" onClick={() => activateInChatTool("deep_research")} className="lumo-pill-dark">🔬 Deep Research</button>
              <button type="button" onClick={() => activateInChatTool("vision_debug")} className="lumo-pill-dark">👁️ Vision Debug</button>
              <button type="button" onClick={() => activateInChatTool("data_analyst")} className="lumo-pill-dark">📊 Data Analyst</button>
              <button
                type="button"
                onClick={() => {
                  setPlusOpen(false);
                  setToolsDrawerOpen(true);
                }}
                className="lumo-btn-orange"
              >
                ✨ All 20 Tools
              </button>
            </div>
          )}

          {/* ROUNDED GEMINI-STYLE MULTI-ROW COMPOSER CARD */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void sendWithPipeline();
            }}
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 6,
              padding: "10px 12px 8px",
              borderRadius: 26,
              background: "var(--lumo-bg-surface)",
              border: composerFocused
                ? "1px solid var(--lumo-primary)"
                : "1px solid var(--lumo-border-strong)",
              boxShadow: composerFocused
                ? "0 0 0 3px var(--lumo-primary-soft), var(--lumo-shadow-md)"
                : "var(--lumo-shadow-md)",
              transition: "border-color 0.2s ease, box-shadow 0.2s ease",
            }}
          >
            {/* Active Attachment Thumbnails + Pinned/Auto-Detected Feature Chip Row */}
            {(attachments.length > 0 || pinnedToolMeta || autoDetected) && (
              <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                {attachments.map((att) => (
                  <div
                    key={att.id}
                    style={{
                      position: "relative",
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 6,
                      padding: att.type === "image" ? 3 : "5px 10px",
                      borderRadius: 14,
                      background: "var(--lumo-bg-elevated)",
                      border: "1px solid var(--lumo-border-subtle)",
                    }}
                  >
                    {att.type === "image" && att.dataUrl ? (
                      <img
                        src={att.dataUrl}
                        alt={att.name}
                        style={{ width: 52, height: 38, objectFit: "cover", borderRadius: 10 }}
                      />
                    ) : (
                      <span style={{ fontSize: 12 }}>📄 {att.name.slice(0, 18)}</span>
                    )}
                    <button
                      type="button"
                      aria-label={`Remove ${att.name}`}
                      onClick={() => setAttachments((p) => p.filter((x) => x.id !== att.id))}
                      style={{
                        width: 19,
                        height: 19,
                        borderRadius: "50%",
                        border: "none",
                        background: "#ffffff",
                        color: "#0f172a",
                        fontSize: 11,
                        fontWeight: 800,
                        cursor: "pointer",
                        display: "inline-flex",
                        alignItems: "center",
                        justifyContent: "center",
                      }}
                    >
                      ✕
                    </button>
                  </div>
                ))}

                {pinnedToolMeta && (
                  <div
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 6,
                      padding: "5px 10px",
                      borderRadius: 999,
                      background: "var(--lumo-bg-elevated)",
                      border: "1px solid var(--lumo-border-subtle)",
                      fontSize: 12.5,
                      fontWeight: 600,
                    }}
                  >
                    <span>
                      {pinnedToolMeta.icon} {pinnedToolMeta.label}
                    </span>
                    <button
                      type="button"
                      onClick={() => setPinnedFeature(null)}
                      style={{
                        width: 18,
                        height: 18,
                        borderRadius: "50%",
                        border: "none",
                        background: "#ffffff",
                        color: "#0f172a",
                        fontSize: 11,
                        fontWeight: 800,
                        cursor: "pointer",
                      }}
                    >
                      ✕
                    </button>
                  </div>
                )}

                {autoDetected && (!pinnedToolMeta || pinnedToolMeta.id !== autoDetected.toolId) && (
                  <button
                    type="button"
                    onClick={() => activateInChatTool(autoDetected.toolId)}
                    title={autoDetected.reason}
                    className="lumo-anim-msg-ai"
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 5,
                      padding: "4px 10px",
                      borderRadius: 999,
                      background: "var(--lumo-primary-soft)",
                      border: "1px solid var(--lumo-primary)",
                      color: "var(--lumo-primary)",
                      fontSize: 11.5,
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    <span>⚡ Auto: {autoDetected.icon} {autoDetected.label}</span>
                  </button>
                )}
              </div>
            )}

            {/* Textarea */}
            <textarea
              id="lumo-workspace-prompt"
              ref={promptInputRef}
              rows={1}
              value={input}
              onFocus={() => setComposerFocused(true)}
              onBlur={() => setComposerFocused(false)}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendWithPipeline();
                }
              }}
              placeholder={pinnedFeature ? IN_CHAT_TOOL_PLACEHOLDERS[pinnedFeature] || "Ask LUMO..." : "Ask LUMO..."}
              style={{
                width: "100%",
                border: "none",
                background: "transparent",
                color: "var(--lumo-text-primary)",
                fontSize: 15.5,
                padding: "4px 6px",
                resize: "none",
                outline: "none",
                boxShadow: "none",
                maxHeight: 130,
              }}
            />

            {/* Bottom Controls Row: + Left | Mic + Up-Arrow Send / Live Voice Wave Right */}
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <button
                type="button"
                aria-label="Attach files or open tools"
                onClick={() => setPlusOpen((o) => !o)}
                style={{
                  ...composerIconBtn,
                  transform: plusOpen ? "rotate(45deg)" : "rotate(0deg)",
                  transition: "transform 0.2s cubic-bezier(0.22, 1, 0.36, 1)",
                }}
              >
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round">
                  <line x1="12" y1="5" x2="12" y2="19" />
                  <line x1="5" y1="12" x2="19" y2="12" />
                </svg>
              </button>

              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                {/* Voice Typing Mic Button */}
                <button
                  type="button"
                  aria-label="Voice typing"
                  title="Voice typing"
                  onClick={() =>
                    voiceStage === "recording" ? finishVoiceTyping() : void startVoiceTyping()
                  }
                  style={{
                    ...composerIconBtn,
                    color: voiceStage === "recording" ? "var(--lumo-danger)" : "var(--lumo-text-secondary)",
                  }}
                >
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
                    <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                    <line x1="12" x2="12" y1="19" y2="22" />
                  </svg>
                </button>

                {/* Rightmost Circular Action: Stop / Up-Arrow Send / Live Voice Talk Wave */}
                {isStreaming || isToolRunning ? (
                  <button
                    type="button"
                    aria-label="Stop generation"
                    onClick={isToolRunning ? stopToolExecution : stopGeneration}
                    style={{
                      width: 40,
                      height: 40,
                      borderRadius: "50%",
                      border: "none",
                      background: "var(--lumo-danger)",
                      color: "#ffffff",
                      display: "inline-flex",
                      alignItems: "center",
                      justifyContent: "center",
                      cursor: "pointer",
                      flexShrink: 0,
                    }}
                  >
                    <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor">
                      <rect width="12" height="12" x="2" y="2" rx="2" />
                    </svg>
                  </button>
                ) : hasTypedInput ? (
                  <button
                    type="submit"
                    data-testid="workspace-submit-btn"
                    aria-label="Send message"
                    style={{
                      width: 40,
                      height: 40,
                      borderRadius: "50%",
                      border: "none",
                      background: "var(--lumo-primary)",
                      color: "#ffffff",
                      display: "inline-flex",
                      alignItems: "center",
                      justifyContent: "center",
                      cursor: "pointer",
                      flexShrink: 0,
                    }}
                  >
                    <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
                      <line x1="12" y1="19" x2="12" y2="5" />
                      <polyline points="5 12 12 5 19 12" />
                    </svg>
                  </button>
                ) : (
                  <button
                    type="button"
                    aria-label="Start live voice talk"
                    title="Live Neural Voice Talk"
                    onClick={() => {
                      setVoiceTalkOpen(true);
                      startLiveVoiceTurn();
                    }}
                    style={{
                      width: 40,
                      height: 40,
                      borderRadius: "50%",
                      border: "none",
                      background: "var(--lumo-primary)",
                      color: "#ffffff",
                      display: "inline-flex",
                      alignItems: "center",
                      justifyContent: "center",
                      cursor: "pointer",
                      flexShrink: 0,
                    }}
                  >
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
                      <line x1="4" y1="10" x2="4" y2="14" />
                      <line x1="8" y1="7" x2="8" y2="17" />
                      <line x1="12" y1="4" x2="12" y2="20" />
                      <line x1="16" y1="7" x2="16" y2="17" />
                      <line x1="20" y1="10" x2="20" y2="14" />
                    </svg>
                  </button>
                )}
              </div>
            </div>
          </form>
        </div>
      </footer>

      {/* ==================== FULLSCREEN NEURAL LIVE VOICE TALK OVERLAY ==================== */}
      {voiceTalkOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="LUMO Live Voice Talk"
          className="lumo-modal-backdrop"
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 200,
            background: "var(--lumo-bg-canvas)",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "24px 20px 36px",
            gap: 14,
          }}
        >
          <div style={{ width: "100%", maxWidth: 460, display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 800, color: "var(--lumo-primary)" }}>✦ LUMO Live Neural Voice</span>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  onClick={() => {
                    closeVoiceTalk();
                    openStudioTool("voice_mode");
                  }}
                  className="lumo-pill-dark"
                  style={{ fontSize: 11.5 }}
                >
                  Pro Voice Studio (#13)
                </button>
                <button
                  type="button"
                  onClick={closeVoiceTalk}
                  style={{
                    width: 36,
                    height: 36,
                    borderRadius: "50%",
                    border: "1px solid var(--lumo-border-subtle)",
                    background: "var(--lumo-bg-surface)",
                    color: "var(--lumo-text-primary)",
                    fontSize: 16,
                    cursor: "pointer",
                  }}
                >
                  ✕
                </button>
              </div>
            </div>

            {/* Voice Persona & Language Controls */}
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "center" }}>
              <select
                value={voicePersona}
                onChange={(e) => setVoicePersona(e.target.value as LiveVoicePersonaId)}
                style={{
                  background: "var(--lumo-bg-surface)",
                  border: "1px solid var(--lumo-border-subtle)",
                  color: "var(--lumo-text-primary)",
                  borderRadius: 999,
                  padding: "6px 12px",
                  fontSize: 12,
                  fontWeight: 600,
                }}
              >
                <option value="kabir-hinglish">Kabir (Hinglish)</option>
                <option value="meera-hi">Meera (Hindi/Hinglish)</option>
                <option value="aria-en">Aria (Indian EN)</option>
                <option value="nova-pro">Nova (Tech)</option>
                <option value="atlas-calm">Atlas (Calm)</option>
              </select>
              <select
                value={voiceLang}
                onChange={(e) => setVoiceLang(e.target.value as LiveVoiceLang)}
                style={{
                  background: "var(--lumo-bg-surface)",
                  border: "1px solid var(--lumo-border-subtle)",
                  color: "var(--lumo-text-primary)",
                  borderRadius: 999,
                  padding: "6px 12px",
                  fontSize: 12,
                  fontWeight: 600,
                }}
              >
                <option value="hinglish">Hinglish</option>
                <option value="hi">Hindi</option>
                <option value="en">English</option>
                <option value="auto">Auto</option>
              </select>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 20, textAlign: "center", maxWidth: 380 }}>
            <div style={{ position: "relative", width: 170, height: 170, display: "flex", alignItems: "center", justifyContent: "center" }}>
              {(voiceOrbState === "listening" || voiceOrbState === "speaking") && (
                <>
                  <div
                    className="lumo-sonar-ring"
                    style={{
                      position: "absolute",
                      inset: 8,
                      borderRadius: "50%",
                      border: `2px solid ${voiceOrbState === "speaking" ? "#f97316" : "var(--lumo-primary)"}`,
                    }}
                  />
                  <div
                    className="lumo-sonar-ring"
                    style={{
                      position: "absolute",
                      inset: 8,
                      borderRadius: "50%",
                      border: `2px solid ${voiceOrbState === "speaking" ? "#f97316" : "var(--lumo-primary)"}`,
                      animationDelay: "0.75s",
                    }}
                  />
                </>
              )}
              <button
                type="button"
                aria-label={voiceOrbState === "speaking" ? "Interrupt and speak" : "Toggle live voice"}
                onClick={bargeInOrToggleOrb}
                style={{
                  position: "relative",
                  zIndex: 2,
                  width: 148,
                  height: 148,
                  borderRadius: "50%",
                  border: "none",
                  background:
                    voiceOrbState === "error"
                      ? "radial-gradient(circle, #ef4444, #991b1b)"
                      : voiceOrbState === "speaking"
                      ? "radial-gradient(circle at 35% 35%, #fb923c, #ea580c 65%, #9a3412)"
                      : "radial-gradient(circle at 35% 35%, #60a5fa, #2563eb 65%, #1e3a8a)",
                  boxShadow: "0 0 42px var(--lumo-primary-glow)",
                  color: "#ffffff",
                  fontSize: 42,
                  cursor: "pointer",
                  transition: "transform 0.2s ease, background 0.25s ease",
                  transform:
                    voiceOrbState === "listening" || voiceOrbState === "speaking"
                      ? "scale(1.06)"
                      : "scale(1)",
                }}
              >
                {voiceOrbState === "listening"
                  ? "🎙️"
                  : voiceOrbState === "speaking"
                  ? "🔊"
                  : voiceOrbState === "processing"
                  ? "✦"
                  : "●"}
              </button>
            </div>

            {(voiceOrbState === "listening" || voiceOrbState === "speaking") && (
              <div style={{ display: "flex", alignItems: "center", gap: 4, height: 28 }}>
                {liveBars.slice(0, 14).map((h, i) => (
                  <div
                    key={i}
                    style={{
                      width: 4,
                      height: `${
                        voiceOrbState === "speaking"
                          ? Math.max(24, Math.min(96, 40 + Math.round(Math.sin(i * 0.8) * 35)))
                          : h
                      }%`,
                      borderRadius: 4,
                      background: voiceOrbState === "speaking" ? "#f97316" : "var(--lumo-primary)",
                      transition: "height 0.08s linear",
                    }}
                  />
                ))}
              </div>
            )}

            <div style={{ fontSize: 13.5, fontWeight: 700, color: voiceOrbState === "speaking" ? "#f97316" : "var(--lumo-primary)", textTransform: "uppercase" }}>
              {voiceOrbState === "speaking" ? "SPEAKING · TAP ORB TO INTERRUPT" : voiceOrbState}
            </div>

            <p style={{ margin: 0, fontSize: 16, lineHeight: 1.55, color: "var(--lumo-text-primary)" }}>
              {voiceTalkCaption}
            </p>
          </div>

          <div style={{ display: "flex", gap: 14 }}>
            <button
              type="button"
              onClick={startLiveVoiceTurn}
              className="lumo-btn-orange"
              style={{ padding: "10px 22px", fontSize: 14 }}
            >
              🎙️ Speak
            </button>
            <button
              type="button"
              onClick={closeVoiceTalk}
              style={{
                padding: "10px 22px",
                borderRadius: 9999,
                border: "none",
                background: "var(--lumo-danger)",
                color: "#ffffff",
                fontWeight: 700,
                fontSize: 14,
                cursor: "pointer",
              }}
            >
              End Talk
            </button>
          </div>
        </div>
      )}

      {/* RESPONSE DETAILS MODAL */}
      {detailsModalMsg && (
        <div
          role="dialog"
          aria-modal="true"
          className="lumo-modal-backdrop"
          style={{
            position: "fixed",
            inset: 0,
            background: "var(--lumo-bg-overlay)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 170,
            padding: 16,
          }}
          onClick={() => setDetailsModalMsg(null)}
        >
          <div
            className="lumo-modal-card"
            onClick={(e) => e.stopPropagation()}
            style={{
              width: 420,
              maxWidth: "100%",
              background: "var(--lumo-bg-surface)",
              border: "1px solid var(--lumo-border-subtle)",
              borderRadius: 14,
              padding: 20,
              boxShadow: "var(--lumo-shadow-lg)",
            }}
          >
            <h3 style={{ margin: "0 0 12px", fontSize: 17 }}>Response Details</h3>
            <div style={{ fontSize: 13.5, display: "flex", flexDirection: "column", gap: 6 }}>
              <div><strong>Message ID:</strong> {detailsModalMsg.id}</div>
              <div><strong>LUMO Tier:</strong> {detailsModalMsg.model_id || modelSlug}</div>
              <div><strong>Engine:</strong> {curModel.displayName} · LUMO Neural Core</div>
              <div><strong>Tier Policy:</strong> {curModel.fallbackChain}</div>
              <div><strong>Tokens:</strong> {detailsModalMsg.token_count}</div>
              <div>
                <strong>Latency:</strong>{" "}
                {detailsModalMsg.latency_ms ? `${detailsModalMsg.latency_ms} ms` : "N/A"}
              </div>
              <div><strong>Time:</strong> {new Date(detailsModalMsg.created_at).toLocaleString()}</div>
            </div>
            <button
              type="button"
              onClick={() => setDetailsModalMsg(null)}
              className="lumo-btn-orange"
              style={{ marginTop: 16 }}
            >
              Close
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

const topIconBtn: React.CSSProperties = {
  width: 36,
  height: 36,
  borderRadius: "50%",
  background: "transparent",
  border: "none",
  color: "var(--lumo-text-primary)",
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  cursor: "pointer",
};

const iconActionBtn: React.CSSProperties = {
  width: 34,
  height: 34,
  borderRadius: "50%",
  background: "transparent",
  border: "none",
  color: "var(--lumo-text-muted)",
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  cursor: "pointer",
};

const codeHdrBtnStyle: React.CSSProperties = {
  background: "rgba(255,255,255,0.08)",
  color: "#e2e8f0",
  border: "1px solid rgba(255,255,255,0.14)",
  borderRadius: 6,
  padding: "3px 9px",
  fontSize: 12,
  cursor: "pointer",
};

const composerIconBtn: React.CSSProperties = {
  width: 38,
  height: 38,
  borderRadius: "50%",
  border: "none",
  background: "transparent",
  color: "var(--lumo-text-secondary)",
  fontSize: 20,
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  cursor: "pointer",
  flexShrink: 0,
};

const menuActionStyle: React.CSSProperties = {
  textAlign: "left",
  background: "transparent",
  border: "none",
  borderRadius: 8,
  padding: "8px 10px",
  color: "var(--lumo-text-primary)",
  fontSize: 13,
  fontWeight: 600,
  cursor: "pointer",
};
