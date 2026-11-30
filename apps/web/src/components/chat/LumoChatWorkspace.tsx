"use client";

import React, { useState, useEffect, useRef, useMemo, useCallback } from "react";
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
type VoiceOrbState = "idle" | "listening" | "processing" | "speaking" | "paused" | "error";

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
  | "model_hub";

interface StudioToolMeta {
  id: StudioToolId;
  num: number;
  icon: string;
  label: string;
  shortDesc: string;
  category: "agents" | "memory" | "studio" | "trust";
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
  costSavingsPct?: number;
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
}

const STUDIO_TOOLS: StudioToolMeta[] = [
  // Group 1: Autonomous Agents & Research (1–5)
  { id: "deep_research", num: 1, icon: "🔬", label: "Deep Research", shortDesc: "Multi-step web research with inline citations", category: "agents" },
  { id: "council", num: 2, icon: "⚖️", label: "AI Council", shortDesc: "Multi-agent expert debate & verdict synthesis", category: "agents" },
  { id: "scheduler", num: 3, icon: "⏰", label: "Auto Agents", shortDesc: "Cron-scheduled background research & alerts", category: "agents" },
  { id: "browser_agent", num: 4, icon: "🌐", label: "Browser Agent", shortDesc: "SSRF-safe headless browsing & screenshots", category: "agents" },
  { id: "mcp_hub", num: 5, icon: "🔌", label: "MCP Hub", shortDesc: "JSON-RPC 2.0 connectors for GitHub, SQL & APIs", category: "agents" },

  // Group 2: Memory & Chat Power Tools (6–10)
  { id: "memory", num: 6, icon: "🧠", label: "Long-Term Memory", shortDesc: "Cross-chat semantic recall & pinned facts", category: "memory" },
  { id: "workspaces", num: 7, icon: "📁", label: "RAG Workspaces", shortDesc: "Project folders with chunked doc Q&A", category: "memory" },
  { id: "branching", num: 8, icon: "🌳", label: "Branch Tree", shortDesc: "Parallel chat forks, LCA diff & Mermaid tree", category: "memory" },
  { id: "context", num: 9, icon: "🗜️", label: "Context Compress", shortDesc: "Token budget optimizer & code-safe digest", category: "memory" },
  { id: "workflows", num: 10, icon: "⚡", label: "/Slash Workflows", shortDesc: "Reusable multi-step /command pipelines", category: "memory" },

  // Group 3: Coding, Multimodal & Data (11–15)
  { id: "canvas", num: 11, icon: "🎨", label: "Live Canvas", shortDesc: "Sandboxed HTML/SVG/Mermaid/React preview", category: "studio" },
  { id: "repo_analyzer", num: 12, icon: "🔍", label: "Repo Analyzer", shortDesc: "GitHub tree indexer, bug scan & PR patches", category: "studio" },
  { id: "voice_mode", num: 13, icon: "🎙️", label: "Pro Voice Mode", shortDesc: "English/Hinglish Whisper+Kokoro voice studio", category: "studio" },
  { id: "vision_debug", num: 14, icon: "👁️", label: "Vision Debugger", shortDesc: "Ctrl+V error screenshot fixer & UI-to-code", category: "studio" },
  { id: "data_analyst", num: 15, icon: "📊", label: "Data Analyst", shortDesc: "CSV/Excel/JSON charts & Python sandbox", category: "studio" },

  // Group 4: Routing, Trust & Infrastructure (16–20)
  { id: "hybrid_router", num: 16, icon: "🧭", label: "Auto-Router", shortDesc: "Complexity classifier, cache & circuit breaker", category: "trust" },
  { id: "hallucination", num: 17, icon: "🛡️", label: "Fact Checker", shortDesc: "Claim-by-claim NLI grounding & auto-rewrite", category: "trust" },
  { id: "eval_arena", num: 18, icon: "🏆", label: "Eval Arena", shortDesc: "Side-by-side LLM battle, Blind ELO & rubrics", category: "trust" },
  { id: "firewall", num: 19, icon: "🔐", label: "PII Firewall", shortDesc: "DPDP Aadhaar/PAN/UPI vault & injection guard", category: "trust" },
  { id: "model_hub", num: 20, icon: "🚀", label: "Model Hub", shortDesc: "VRAM calculator & 1-click GPU cluster deploy", category: "trust" },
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

const DEFAULT_LUMO_MODELS: LumoModelCard[] = [
  {
    id: "lumo-lite",
    displayName: "LUMO Lite",
    badge: "Fast",
    description: "Low-latency responses for quick everyday questions and drafting.",
    contextWindow: "32K context",
    maxOutputTokens: 4096,
    allowedThinkingModes: ["fast", "balanced"],
    available: true,
  },
  {
    id: "lumo-pro",
    displayName: "LUMO Pro",
    badge: "Balanced",
    description: "Balanced reasoning, coding, analysis, and multimodal understanding.",
    contextWindow: "64K context",
    maxOutputTokens: 8192,
    allowedThinkingModes: ["fast", "balanced", "deep"],
    available: true,
  },
  {
    id: "lumo-pro-ultra",
    displayName: "LUMO Pro Ultra",
    badge: "Deep",
    description: "Extended multi-step reasoning, architecture design, and long documents.",
    contextWindow: "128K context",
    maxOutputTokens: 16384,
    allowedThinkingModes: ["balanced", "deep", "high"],
    available: true,
  },
  {
    id: "lumo-argon-ultra",
    displayName: "Argon Ultra",
    badge: "Flagship",
    description: "Maximum-precision synthesis for complex research and software engineering.",
    contextWindow: "128K context",
    maxOutputTokens: 32768,
    allowedThinkingModes: ["deep", "high"],
    available: true,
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
   SUB-COMPONENT: CODE BLOCK CARD (Copy, Download, Collapse, Fullscreen, Canvas)
============================================================================ */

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
  const filename = `lumo_code.${ext}`;  const copyCodeOnly = () => { navigator.clipboard?.writeText(code); setCopied(true); setTimeout(() => setCopied(false), 1800); onToast(`Copied ${lines.length} lines of ${cleanLang.toUpperCase()}`); };  const downloadCode = () => { const blob = new Blob([code], { type: "text/plain;charset=utf-8" }); const url = URL.createObjectURL(blob); const a = document.createElement("a"); a.href = url; a.download = filename; a.click(); URL.revokeObjectURL(url); onToast(`Downloaded ${filename}`);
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
                onToast("Code copied — paste or preview in Live Canvas!");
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
  const tokens = text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g);
  return tokens.map((tok, idx) => {
    if (tok.startsWith("`") && tok.endsWith("`")) {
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
    if (tok.startsWith("**") && tok.endsWith("**")) {
      return <strong key={idx}>{tok.slice(2, -2)}</strong>;
    }
    if (tok.startsWith("*") && tok.endsWith("*")) {
      return <em key={idx}>{tok.slice(1, -1)}</em>;
    }
    const linkMatch = tok.match(/^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/);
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
      /^\s*\|?[\s:-]+\|[\s|:-]+\s*$/.test(lines[i + 1])
    ) {
      const headers = line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(lines[i].trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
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
    if (/^\s*[-*•]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*•]\s+/, ""));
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
  const parts = text.split(/(```[\s\S]*?```|```[\s\S]*$)/g);
  return parts.map((blk, i) => {
    if (blk.startsWith("```")) {
      const isClosed = blk.endsWith("```") && blk.length >= 6;
      const inner = isClosed ? blk.slice(3, -3) : blk.slice(3);
      const rawLines = inner.replace(/^\r?\n/, "").split("\n");
      const first = (rawLines[0] || "").trim();
      const hasLang = /^[a-zA-Z0-9_+-]+$/.test(first);
      const code = hasLang ? rawLines.slice(1).join("\n") : rawLines.join("\n");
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
   MAIN COMPONENT: LUMO CHAT WORKSPACE (ALL 20 FEATURES CLEANLY WIRED)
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
  const [think, setThink] = useState("balanced");
  const [responseLength, setResponseLength] = useState<ResponseLengthMode>("balanced");
  const [webSearch, setWebSearch] = useState(false);

  // Wired 3-Stage Live Pipeline Toggles (Features #19, #6, #16)
  const [firewallEnabled, setFirewallEnabled] = useState(true);
  const [memoryEnabled, setMemoryEnabled] = useState(true);
  const [autoRouteEnabled, setAutoRouteEnabled] = useState(true);
  const [lastPipelineBadge, setLastPipelineBadge] = useState<PipelineRunBadge | null>(null);

  // 20-Feature Studio Dock Drawer & Active Tool Modal
  const [toolsDrawerOpen, setToolsDrawerOpen] = useState(false);
  const [toolsFilter, setToolsFilter] = useState("");
  const [activeStudioTool, setActiveStudioTool] = useState<StudioToolId | null>(null);

  // Inline Fact Check State (Feature #17)
  const [factCheckMap, setFactCheckMap] = useState<Record<string, InlineFactCheckResult>>({});
  const [checkingMsgId, setCheckingMsgId] = useState<string | null>(null);

  // Composer, Sidebar & Toolbar State
  const [input, setInput] = useState("");
  const [toast, setToast] = useState<string | null>(null);
  const [plusOpen, setPlusOpen] = useState(false);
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

  // Voice Typing (3-Stage) & Live Voice Talk State
  const [voiceStage, setVoiceStage] = useState<VoiceTypingStage>("idle");
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [waveformBars, setWaveformBars] = useState<number[]>(Array(20).fill(14));
  const [transcriptPreview, setTranscriptPreview] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const [voiceTalkOpen, setVoiceTalkOpen] = useState(false);
  const [voiceOrbState, setVoiceOrbState] = useState<VoiceOrbState>("idle");
  const [voiceTalkCaption, setVoiceTalkCaption] = useState("Tap the orb to start talking with LUMO");
  const [speakingMsgId, setSpeakingMsgId] = useState<string | null>(null);
  const [ttsRate] = useState(1.0);

  // Refs
  const endRef = useRef<HTMLDivElement | null>(null);
  const imgInputRef = useRef<HTMLInputElement | null>(null);
  const camInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const recognitionRef = useRef<any>(null);
  const voiceTalkActiveRef = useRef<boolean>(false);

  const {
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

  // Close active Studio modal on Escape key
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (activeStudioTool) setActiveStudioTool(null);
        else if (toolsDrawerOpen) setToolsDrawerOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeStudioTool, toolsDrawerOpen]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const sm = window.localStorage.getItem("lumo_selected_model");
    if (sm && availableModels.some((m) => m.id === sm)) setModelSlug(sm);
  }, [availableModels]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeBranch.length, streamingContent, isStreaming]);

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
      voiceTalkActiveRef.current = false;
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

  /* ---------------- SPEAK TEXT ALOUD (TTS) ---------------- */
  const speakText = useCallback(
    (text: string, msgId?: string, onDone?: () => void) => {
      if (typeof window === "undefined" || !("speechSynthesis" in window)) {
        onDone?.();
        return;
      }
      window.speechSynthesis.cancel();
      const clean = text
        .replace(/```[\s\S]*?```/g, " Code block omitted. ")
        .replace(/[#*_`>]/g, "")
        .slice(0, 2000);
      const utter = new SpeechSynthesisUtterance(clean);
      utter.rate = ttsRate;
      utter.onstart = () => {
        if (msgId) setSpeakingMsgId(msgId);
        setVoiceOrbState("speaking");
      };
      utter.onend = () => {
        setSpeakingMsgId(null);
        setVoiceOrbState("idle");
        onDone?.();
      };
      utter.onerror = () => {
        setSpeakingMsgId(null);
        setVoiceOrbState("idle");
        onDone?.();
      };
      window.speechSynthesis.speak(utter);
    },
    [ttsRate]
  );

  const stopSpeaking = useCallback(() => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingMsgId(null);
    setVoiceOrbState("idle");
  }, []);

  /* ---------------- HANDS-FREE LIVE VOICE TALK ---------------- */
  const startLiveVoiceTurn = useCallback(async () => {
    setVoiceError(null);
    const SpeechRec =
      typeof window !== "undefined" &&
      ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition);

    if (!SpeechRec) {
      setVoiceOrbState("error");
      setVoiceTalkCaption("Speech recognition is not supported in this browser. Try Chrome.");
      return;
    }

    stopSpeaking();
    cleanupAudio();
    voiceTalkActiveRef.current = true;
    setVoiceOrbState("listening");
    setVoiceTalkCaption("Listening… speak now");

    try {
      if (navigator.mediaDevices?.getUserMedia) {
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
      }
    } catch {
      // Proceed with SpeechRecognition even if waveform fails
    }

    const rec = new SpeechRec();
    rec.continuous = false;
    rec.interimResults = true;
    rec.lang = "en-IN";
    let finalSpoken = "";

    rec.onresult = (event: any) => {
      let interim = "";
      for (let i = 0; i < event.results.length; i++) {
        const t = event.results[i][0].transcript;
        if (event.results[i].isFinal) finalSpoken += t + " ";
        else interim += t;
      }
      const display = (finalSpoken + interim).trim();
      if (display) setVoiceTalkCaption(`“${display}”`);
    };

    rec.onerror = () => {
      cleanupAudio();
      setVoiceOrbState("idle");
      setVoiceTalkCaption("Tap the orb to speak again");
    };

    rec.onend = async () => {
      cleanupAudio();
      const spoken = finalSpoken.trim();
      if (!spoken || !voiceTalkActiveRef.current) {
        setVoiceOrbState("idle");
        setVoiceTalkCaption("Tap the orb to speak");
        return;
      }
      setVoiceOrbState("processing");
      setVoiceTalkCaption("LUMO is thinking…");
      const reply = await sendMessage(spoken, modelSlug, think, [], webSearch, "short");
      if (reply && voiceTalkActiveRef.current) {
        const shortCap = reply.replace(/[#*_`]/g, "").slice(0, 140);
        setVoiceTalkCaption(reply.length > 140 ? `${shortCap}…` : shortCap);
        speakText(reply, undefined, () => {
          if (voiceTalkActiveRef.current) {
            void startLiveVoiceTurn();
          }
        });
      } else {
        setVoiceOrbState("idle");
        setVoiceTalkCaption("Tap the orb to speak");
      }
    };

    recognitionRef.current = rec;
    rec.start();
  }, [cleanupAudio, modelSlug, sendMessage, speakText, stopSpeaking, think, webSearch]);

  const closeVoiceTalk = () => {
    voiceTalkActiveRef.current = false;
    cleanupAudio();
    stopSpeaking();
    setVoiceTalkOpen(false);
    setVoiceOrbState("idle");
  };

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

  const handleFilesPicked = (files: FileList | null, forceType?: "image" | "file") => {
    if (!files || !files.length) return;
    Array.from(files).forEach((f) => {
      if (f.size > MAX_FILE_SIZE_BYTES) {
        showToast(`${f.name} exceeds 15 MB`);
        return;
      }
      const isImg = forceType === "image" || f.type.startsWith("image/");
      const reader = new FileReader();
      reader.onload = () => {
        const res = String(reader.result || "");
        setAttachments((p) => [
          ...p,
          {
            id: `att-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            name: f.name,
            type: isImg ? "image" : "file",
            mimeType: f.type || "application/octet-stream",
            sizeBytes: f.size,
            dataUrl: isImg ? res : undefined,
            textContent: !isImg ? res.slice(0, 8000) : undefined,
          },
        ]);
      };
      if (isImg) reader.readAsDataURL(f);
      else reader.readAsText(f);
    });
    setPlusOpen(false);
  };

  /* ---------------- WIRED 3-STAGE PRE-SEND PIPELINE (Features #19, #6, #16) ---------------- */
  const handleSend = async () => {
    if ((!input.trim() && !attachments.length) || isStreaming) return;
    let promptToSend = input.trim();
    const curAtts = [...attachments];
    setInput("");
    setAttachments([]);
    setPlusOpen(false);

    let effectiveModel = modelSlug;
    let effectiveThink = think;
    const badge: PipelineRunBadge = {};

    // Stage 1: Feature #19 — Zero-Trust PII Firewall & Injection Guard
    if (firewallEnabled && promptToSend) {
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
            showToast("🔐 Blocked by Zero-Trust Prompt Firewall!");
            setLastPipelineBadge(badge);
            setInput(promptToSend);
            return;
          }
          if (fwData.inspection.decision === "REDACT_AND_ALLOW" && fwData.inspection.sanitized_text) {
            promptToSend = fwData.inspection.sanitized_text;
            showToast(`🔐 Redacted ${badge.piiVaulted} sensitive PII item(s)`);
          }
        }
      } catch {
        // Non-blocking fallback if firewall endpoint is unreachable
      }
    }

    // Stage 2 & Stage 3 in parallel: Feature #6 (Long-Term Memory) + Feature #16 (Hybrid Auto-Router)
    const parallelTasks: Promise<void>[] = [];

    if (memoryEnabled && promptToSend) {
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
            // Background auto-extract durable preferences/facts (fire & forget)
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
          } catch {}
        })()
      );
    }

    if (autoRouteEnabled && promptToSend) {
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
              const chosen = String(rtData.decision.selected_model || modelSlug);
              const mappedModel = availableModels.some((m) => m.id === chosen)
                ? chosen
                : chosen === "lumo-max"
                ? "lumo-argon-ultra"
                : modelSlug;
              effectiveModel = mappedModel;
              effectiveThink =
                rtData.decision.thinking_mode === "high"
                  ? "deep"
                  : rtData.decision.thinking_mode === "fast"
                  ? "fast"
                  : "balanced";
              badge.routedModel = mappedModel;
              badge.complexityScore = rtData.decision.complexity_score;
              badge.costSavingsPct = rtData.decision.est_cost_savings_pct;
            }
          } catch {}
        })()
      );
    }

    if (parallelTasks.length > 0) {
      await Promise.all(parallelTasks);
      setLastPipelineBadge(badge);
    }

    await sendMessage(
      promptToSend,
      effectiveModel,
      effectiveThink,
      curAtts,
      webSearch,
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
    const safeHtml = msg.content.replace(/</g, "&lt;").replace(/>/g, "&gt;");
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
        panelNode = <DeepResearchPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "council":
        panelNode = <CouncilPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "scheduler":
        panelNode = <SchedulerPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "browser_agent":
        panelNode = <BrowserAgentPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "mcp_hub":
        panelNode = <McpHubPanel onClose={onClose} onToast={showToast} />;
        break;
      case "memory":
        panelNode = <MemoryManagerPanel userId={activeUserId} onClose={onClose} onToast={showToast} />;
        break;
      case "workspaces":
        panelNode = <WorkspacesPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "branching":
        panelNode = <ChatBranchingPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "context":
        panelNode = <ContextCompressionPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "workflows":
        panelNode = <SlashWorkflowsPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "canvas":
        panelNode = <ArtifactsCanvasPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "repo_analyzer":
        panelNode = <RepoAnalyzerPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "voice_mode":
        panelNode = <VoiceModePanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "vision_debug":
        panelNode = <VisionDebuggerPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "data_analyst":
        panelNode = <DataAnalystPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "hybrid_router":
        panelNode = (
          <HybridRouterPanel
            onSelectModel={(slug) => {
              if (availableModels.some((m) => m.id === slug)) setModelSlug(slug);
              setAutoRouteEnabled(false);
            }}
            onClose={onClose}
            onToast={showToast}
          />
        );
        break;
      case "hallucination":
        panelNode = <HallucinationCheckerPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "eval_arena":
        panelNode = <EvalArenaPanel onClose={onClose} onToast={showToast} />;
        break;
      case "firewall":
        panelNode = <PromptFirewallPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
        break;
      case "model_hub":
        panelNode = <ModelHubPanel onClose={onClose} onToast={showToast} />;
        break;
    }

    return (
      <div
        role="dialog"
        aria-modal="true"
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
          padding: "24px 12px",
          overflowY: "auto",
        }}
      >
        <div
          onClick={(e) => e.stopPropagation()}
          style={{ width: "100%", maxWidth: 960, margin: "0 auto" }}
        >
          {panelNode}
        </div>
      </div>
    );
  };

  const hasTypedInput = Boolean(input.trim() || attachments.length > 0);

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "calc(100dvh - 54px)",
        background: "var(--lumo-bg-canvas)",
        color: "var(--lumo-text-primary)",
        position: "relative",
        overflow: "hidden",
      }}
    >
      {/* ==================== CLEAN SINGLE-ROW TOP BAR (Model + Compact Tools Pill + ⋮ Menu) ==================== */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "8px 14px",
          background: "var(--lumo-bg-canvas)",
          zIndex: 25,
          gap: 8,
        }}
      >
        {/* Left: Compact Model / Auto-Router Selector */}
        <div style={{ position: "relative", display: "flex", alignItems: "center", gap: 6 }}>
          <button
            type="button"
            onClick={() => {
              setModelMenuOpen((o) => !o);
              setThreeDotOpen(false);
            }}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              padding: "6px 12px",
              borderRadius: 9999,
              background: "var(--lumo-bg-surface)",
              border: "1px solid var(--lumo-border-subtle)",
              color: "var(--lumo-text-primary)",
              fontSize: "0.84rem",
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            <span>{autoRouteEnabled ? `🧭 Auto (${curModel.displayName})` : curModel.displayName}</span>
            <span style={{ fontSize: "0.72rem", color: "var(--lumo-primary)" }}>▾</span>
          </button>

          {modelMenuOpen && (
            <div
              style={{
                position: "absolute",
                top: "115%",
                left: 0,
                width: 295,
                background: "var(--lumo-bg-surface)",
                border: "1px solid var(--lumo-border-subtle)",
                borderRadius: 14,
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
                  <strong style={{ fontSize: 13 }}>🧭 Smart Hybrid Auto-Router</strong>
                  <span style={{ fontSize: 11, color: "var(--lumo-primary)", fontWeight: 700 }}>
                    {autoRouteEnabled ? "ACTIVE" : "OFF"}
                  </span>
                </div>
                <div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 2 }}>
                  Automatically picks best tier + semantic cache + failover
                </div>
              </button>

              {availableModels.map((m) => (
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
                    padding: "9px 10px",
                    borderRadius: 10,
                    border:
                      !autoRouteEnabled && m.id === modelSlug
                        ? "1px solid var(--lumo-primary)"
                        : "1px solid transparent",
                    background:
                      !autoRouteEnabled && m.id === modelSlug
                        ? "var(--lumo-primary-soft)"
                        : "transparent",
                    color: "var(--lumo-text-primary)",
                    cursor: "pointer",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <strong style={{ fontSize: 13.5 }}>{m.displayName}</strong>
                    <span style={{ fontSize: 11, color: "var(--lumo-primary)", fontWeight: 600 }}>
                      {m.badge}
                    </span>
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 2 }}>
                    {m.description}
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Right: Single Compact Tools (20) Launcher + Three-Dot (⋮) Menu */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, position: "relative" }}>
          <button
            type="button"
            onClick={() => {
              setToolsDrawerOpen(true);
              setModelMenuOpen(false);
              setThreeDotOpen(false);
            }}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              padding: "6px 12px",
              borderRadius: 9999,
              background: "var(--lumo-bg-surface)",
              border: "1px solid var(--lumo-border-subtle)",
              color: "var(--lumo-text-primary)",
              fontSize: "0.8rem",
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            <span>✨ Tools</span>
            <span
              style={{
                fontSize: "0.7rem",
                padding: "1px 6px",
                borderRadius: 999,
                background: "var(--lumo-primary-soft)",
                color: "var(--lumo-primary)",
              }}
            >
              20
            </span>
          </button>

          <button
            type="button"
            aria-label="Chat options"
            onClick={() => {
              setThreeDotOpen((o) => !o);
              setModelMenuOpen(false);
            }}
            style={{
              width: 36,
              height: 36,
              borderRadius: "50%",
              background: "var(--lumo-bg-surface)",
              border: "1px solid var(--lumo-border-subtle)",
              color: "var(--lumo-text-primary)",
              fontSize: 18,
              fontWeight: 700,
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              cursor: "pointer",
            }}
          >
            ⋮
          </button>

          {threeDotOpen && (
            <div
              style={{
                position: "absolute",
                top: "115%",
                right: 0,
                width: 270,
                background: "var(--lumo-bg-surface)",
                border: "1px solid var(--lumo-border-subtle)",
                borderRadius: 14,
                boxShadow: "var(--lumo-shadow-lg)",
                padding: 12,
                zIndex: 70,
                display: "flex",
                flexDirection: "column",
                gap: 8,
              }}
            >
              <button
                type="button"
                onClick={() => {
                  setSidebarOpen(true);
                  setThreeDotOpen(false);
                }}
                style={menuActionStyle}
              >
                📁 Projects &amp; History
              </button>

              <button
                type="button"
                onClick={() => {
                  setThreeDotOpen(false);
                  setVoiceTalkOpen(true);
                  void startLiveVoiceTurn();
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
                🌐 Web Search: {webSearch ? "ON" : "OFF"}
              </button>

              {/* Wired Live Pipeline Switches (Features #19, #6, #16, #9) */}
              <div
                style={{
                  borderTop: "1px solid var(--lumo-border-subtle)",
                  paddingTop: 8,
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                <span style={{ fontSize: 10.5, fontWeight: 700, color: "var(--lumo-text-muted)", paddingLeft: 6 }}>
                  ACTIVE CHAT PIPELINE
                </span>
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
                  🧠 Long-Term Memory: <strong>{memoryEnabled ? "ON" : "OFF"}</strong>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setAutoRouteEnabled((v) => !v);
                    showToast(!autoRouteEnabled ? "🧭 Auto-Router ON" : "Auto-Router OFF");
                  }}
                  style={menuActionStyle}
                >
                  🧭 Smart Auto-Router: <strong>{autoRouteEnabled ? "ON" : "OFF"}</strong>
                </button>
                <button
                  type="button"
                  onClick={() => openStudioTool("context")}
                  style={menuActionStyle}
                >
                  🗜️ Compress Context Window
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
      </div>

      {/* SUBTLE LIVE PIPELINE TELEMETRY BAR (Only visible when pipeline ran) */}
      {lastPipelineBadge && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "center",
            gap: 8,
            padding: "4px 14px",
            fontSize: 11.5,
            color: "var(--lumo-text-muted)",
          }}
        >
          {lastPipelineBadge.firewallDecision && (
            <button
              type="button"
              onClick={() => openStudioTool("firewall")}
              style={telemetryChipBtn}
            >
              🔐 {lastPipelineBadge.firewallDecision}
              {lastPipelineBadge.piiVaulted ? ` (${lastPipelineBadge.piiVaulted} PII vaulted)` : ""}
            </button>
          )}
          {typeof lastPipelineBadge.memoryRecalled === "number" && (
            <button
              type="button"
              onClick={() => openStudioTool("memory")}
              style={telemetryChipBtn}
            >
              🧠 {lastPipelineBadge.memoryRecalled} memories recalled
            </button>
          )}
          {lastPipelineBadge.routedModel && (
            <button
              type="button"
              onClick={() => openStudioTool("hybrid_router")}
              style={telemetryChipBtn}
            >
              🧭 Routed → {lastPipelineBadge.routedModel}
              {typeof lastPipelineBadge.complexityScore === "number"
                ? ` (${lastPipelineBadge.complexityScore}/100)`
                : ""}
            </button>
          )}
        </div>
      )}

      {/* TOAST */}
      {toast && (
        <div
          role="status"
          style={{
            position: "fixed",
            top: 66,
            right: 16,
            zIndex: 210,
            background: "var(--lumo-primary)",
            color: "#ffffff",
            padding: "8px 14px",
            borderRadius: 10,
            fontSize: 12.5,
            fontWeight: 600,
          }}
        >
          ✓ {toast}
        </div>
      )}

      {/* ==================== 20-FEATURE CATEGORIZED STUDIO TOOLS DRAWER ==================== */}
      {toolsDrawerOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="LUMO 20-Feature Studio Dock"
          onClick={() => setToolsDrawerOpen(false)}
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 150,
            background: "var(--lumo-bg-overlay)",
            backdropFilter: "blur(4px)",
            display: "flex",
            justifyContent: "flex-end",
          }}
        >
          <aside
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
                  Launch any agent or studio without leaving your chat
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
              placeholder="🔍 Search all 20 tools (e.g. canvas, repo, firewall)..."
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
                        onClick={() => openStudioTool(tool.id)}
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
              <strong>Projects &amp; Chats</strong>
              <button
                type="button"
                onClick={() => setSidebarOpen(false)}
                style={{ background: "none", border: "none", fontSize: 16, cursor: "pointer" }}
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
        style={{ flex: 1, overflowY: "auto", padding: "12px 16px 24px" }}
      >
        <div style={{ maxWidth: 780, margin: "0 auto", display: "flex", flexDirection: "column", gap: 16 }}>
          {activeBranch.length === 0 && !isStreaming && (
            <div style={{ marginTop: "11vh", textAlign: "center", padding: "24px 12px" }}>
              <div
                style={{
                  width: 48,
                  height: 48,
                  margin: "0 auto 14px",
                  borderRadius: 14,
                  background: "linear-gradient(135deg, #2563eb, #3b82f6)",
                  color: "#ffffff",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: 22,
                  boxShadow: "0 6px 20px var(--lumo-primary-glow)",
                }}
              >
                ✦
              </div>
              <h1 style={{ margin: 0, fontSize: "1.65rem", fontWeight: 800 }}>
                Hello, how can I help?
              </h1>
              <p style={{ color: "var(--lumo-text-muted)", fontSize: "0.92rem", marginTop: 6 }}>
                Protected by PII Firewall, Long-Term Memory &amp; Smart Auto-Router. Type <code>/</code> for workflows or open Tools.
              </p>

              {/* Minimal 4 Quick-Launch Chips */}
              <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "center", gap: 8, marginTop: 18 }}>
                <button type="button" onClick={() => openStudioTool("deep_research")} className="lumo-pill-dark">
                  🔬 Deep Research
                </button>
                <button type="button" onClick={() => openStudioTool("canvas")} className="lumo-pill-dark">
                  🎨 Live Canvas
                </button>
                <button type="button" onClick={() => openStudioTool("vision_debug")} className="lumo-pill-dark">
                  👁️ Vision Debug
                </button>
                <button type="button" onClick={() => openStudioTool("data_analyst")} className="lumo-pill-dark">
                  📊 Data Analyst
                </button>
                <button type="button" onClick={() => setToolsDrawerOpen(true)} className="lumo-pill-dark">
                  ✨ All 20 Tools
                </button>
              </div>
            </div>
          )}

          {activeBranch.map((msg) => {
            const isUser = msg.role === "user";
            const isEditing = editingMsgId === msg.id;
            const inlineFact = factCheckMap[msg.id];

            return (
              <article
                key={msg.id}
                style={{
                  alignSelf: isUser ? "flex-end" : "stretch",
                  maxWidth: isUser ? "86%" : "100%",
                  padding: isUser ? "11px 16px" : "12px 4px",
                  borderRadius: isUser ? "18px 18px 4px 18px" : 12,
                  background: isUser ? "var(--lumo-user-bubble)" : "transparent",
                  border: isUser ? "1px solid var(--lumo-user-border)" : "none",
                }}
              >
                {!isUser && (
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 4 }}>
                    <span style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-primary)" }}>
                      ✦ {curModel.displayName}
                    </span>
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
                        Save &amp; Resend
                      </button>
                      <button type="button" onClick={() => setEditingMsgId(null)} className="lumo-pill-dark">
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <div>
                    {renderFormattedMessage(msg.content, showToast, false, () =>
                      openStudioTool("canvas")
                    )}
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

                {/* Inline Fact Check Result Badge (Feature #17) */}
                {!isUser && inlineFact && (
                  <div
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

                {!isUser && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10, position: "relative" }}>
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard?.writeText(msg.content);
                        showToast("Copied");
                      }}
                      style={miniActionBtn}
                    >
                      📋 Copy
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        speakingMsgId === msg.id ? stopSpeaking() : speakText(msg.content, msg.id)
                      }
                      style={miniActionBtn}
                    >
                      {speakingMsgId === msg.id ? "■ Stop" : "🔊 Listen"}
                    </button>
                    <button
                      type="button"
                      disabled={checkingMsgId === msg.id}
                      onClick={() => void runInlineFactCheck(msg)}
                      style={miniActionBtn}
                    >
                      {checkingMsgId === msg.id ? "Checking…" : "🛡️ Fact Check"}
                    </button>
                    <button
                      type="button"
                      onClick={() => void regenerateLastResponse(modelSlug, think, responseLength)}
                      style={miniActionBtn}
                    >
                      🔄 Retry
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        submitFeedback(msg.id, "helpful");
                        showToast("Marked helpful");
                      }}
                      style={{
                        ...miniActionBtn,
                        color:
                          submittedFeedbackIds[msg.id] === "helpful"
                            ? "var(--lumo-primary)"
                            : "var(--lumo-text-muted)",
                      }}
                    >
                      👍
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        submitFeedback(msg.id, "not_helpful");
                        showToast("Feedback recorded");
                      }}
                      style={{
                        ...miniActionBtn,
                        color:
                          submittedFeedbackIds[msg.id] === "not_helpful"
                            ? "var(--lumo-danger)"
                            : "var(--lumo-text-muted)",
                      }}
                    >
                      👎
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setOpenMoreMenuId((cur) => (cur === msg.id ? null : msg.id))
                      }
                      style={miniActionBtn}
                    >
                      ⋮
                    </button>

                    {openMoreMenuId === msg.id && (
                      <div
                        style={{
                          position: "absolute",
                          bottom: "115%",
                          left: 0,
                          width: 205,
                          background: "var(--lumo-bg-surface)",
                          border: "1px solid var(--lumo-border-subtle)",
                          borderRadius: 10,
                          boxShadow: "var(--lumo-shadow-md)",
                          padding: 6,
                          zIndex: 50,
                          display: "flex",
                          flexDirection: "column",
                          gap: 4,
                        }}
                      >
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
                            shareAnswer(msg.content);
                            setOpenMoreMenuId(null);
                          }}
                        >
                          🔗 Share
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
              </article>
            );
          })}

          {isStreaming &&
            (streamingContent ? (
              <article style={{ padding: "12px 4px" }}>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-primary)", marginBottom: 4 }}>
                  ✦ {curModel.displayName}
                </div>
                <div>
                  {renderFormattedMessage(streamingContent, showToast, true, () =>
                    openStudioTool("canvas")
                  )}
                </div>
              </article>
            ) : (
              <div className="lumo-v3-ring-box">
                <div className="lumo-v3-spinner" />
                <div>
                  <div style={{ fontSize: 13.5, fontWeight: 700 }}>LUMO is thinking…</div>
                  <div style={{ fontSize: 12, color: "var(--lumo-text-muted)" }}>
                    {processingStage || "Generating response"}
                  </div>
                </div>
              </div>
            ))}

          {error && (
            <div
              data-testid="workspace-honest-rejection"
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
            bottom: 92,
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

      {/* ==================== BOTTOM GEMINI-STYLE PILL COMPOSER ==================== */}
      <footer style={{ padding: "8px 12px 14px", background: "var(--lumo-bg-canvas)" }}>
        <input ref={imgInputRef} type="file" accept="image/*" multiple style={{ display: "none" }} onChange={(e) => handleFilesPicked(e.target.files, "image")} />
        <input ref={camInputRef} type="file" accept="image/*" capture="environment" style={{ display: "none" }} onChange={(e) => handleFilesPicked(e.target.files, "image")} />
        <input ref={fileInputRef} type="file" accept=".txt,.md,.json,.csv,.py,.js,.ts,.tsx,.html,.css,.sql,.pdf" multiple style={{ display: "none" }} onChange={(e) => handleFilesPicked(e.target.files, "file")} />

        <div style={{ maxWidth: 780, margin: "0 auto", display: "flex", flexDirection: "column", gap: 8 }}>
          {voiceError && <div style={{ fontSize: 12, color: "var(--lumo-danger)" }}>⚠️ {voiceError}</div>}

          {/* /Slash Workflow Autocomplete Palette (Feature #10) */}
          {filteredSlashCommands.length > 0 && (
            <div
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
                  <div key={i} style={{ width: 4, height: `${h}%`, borderRadius: 4, background: "var(--lumo-primary)" }} />
                ))}
              </div>
              {transcriptPreview && <div style={{ fontSize: 13 }}>“{transcriptPreview}”</div>}
            </div>
          )}

          {/* Voice Typing Stage 3: Editable Preview */}
          {voiceStage === "preview" && (
            <div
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
                    if (t) await sendMessage(t, modelSlug, think, attachments, webSearch, responseLength);
                  }}
                  className="lumo-btn-orange"
                >
                  Send to LUMO
                </button>
              </div>
            </div>
          )}

          {/* Attached Files */}
          {attachments.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {attachments.map((att) => (
                <div key={att.id} className="lumo-pill-dark" style={{ gap: 6 }}>
                  <span>{att.type === "image" ? "🖼️" : "📄"} {att.name.slice(0, 18)}</span>
                  <button
                    type="button"
                    onClick={() => setAttachments((p) => p.filter((x) => x.id !== att.id))}
                    style={{ background: "none", border: "none", color: "var(--lumo-danger)", cursor: "pointer", fontWeight: 700 }}
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Attachment & Quick-Tool Popover */}
          {plusOpen && (
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: 8,
                padding: 10,
                borderRadius: 14,
                background: "var(--lumo-bg-surface)",
                border: "1px solid var(--lumo-border-subtle)",
                boxShadow: "var(--lumo-shadow-md)",
              }}
            >
              <button type="button" onClick={() => imgInputRef.current?.click()} className="lumo-pill-dark">🖼️ Image</button>
              <button type="button" onClick={() => camInputRef.current?.click()} className="lumo-pill-dark">📷 Camera</button>
              <button type="button" onClick={() => fileInputRef.current?.click()} className="lumo-pill-dark">📄 PDF / File</button>
              <button
                type="button"
                onClick={() => {
                  setWebSearch((w) => !w);
                  setPlusOpen(false);
                }}
                className={webSearch ? "lumo-btn-orange" : "lumo-pill-dark"}
              >
                🌐 Search {webSearch ? "ON" : "OFF"}
              </button>
              <button type="button" onClick={() => openStudioTool("vision_debug")} className="lumo-pill-dark">
                👁️ Vision Debug
              </button>
              <button type="button" onClick={() => openStudioTool("data_analyst")} className="lumo-pill-dark">
                📊 Data Analyst
              </button>
              <button type="button" onClick={() => openStudioTool("deep_research")} className="lumo-pill-dark">
                🔬 Deep Research
              </button>
              <button type="button" onClick={() => openStudioTool("workflows")} className="lumo-pill-dark">
                ⚡ /Workflows
              </button>
            </div>
          )}

          {/* SLEEK ROUNDED COMPOSER BAR (Icon-Only Send Logo — Zero Text) */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSend();
            }}
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              padding: "6px 8px",
              borderRadius: 28,
              background: "var(--lumo-bg-surface)",
              border: "1px solid var(--lumo-border-strong)",
              boxShadow: "var(--lumo-shadow-md)",
            }}
          >
            <button
              type="button"
              aria-label="Attach files or open tools"
              onClick={() => setPlusOpen((o) => !o)}
              style={composerIconBtn}
            >
              {plusOpen ? "✕" : "+"}
            </button>

            <textarea
              id="lumo-workspace-prompt"
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
              placeholder="Ask LUMO or type / for workflows..."
              style={{
                flex: 1,
                border: "none",
                background: "transparent",
                color: "var(--lumo-text-primary)",
                fontSize: 15.5,
                padding: "8px 6px",
                resize: "none",
                outline: "none",
                boxShadow: "none",
                maxHeight: 120,
              }}
            />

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

            {/* Rightmost Circular Action: Stop / Icon-Only Send Logo / Live Voice Talk Wave */}
            {isStreaming ? (
              <button
                type="button"
                aria-label="Stop generation"
                onClick={stopGeneration}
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
                <svg width="19" height="19" viewBox="0 0 24 24" fill="currentColor">
                  <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
                </svg>
              </button>
            ) : (
              <button
                type="button"
                aria-label="Start live voice talk"
                title="Live Voice Talk"
                onClick={() => {
                  setVoiceTalkOpen(true);
                  void startLiveVoiceTurn();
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
          </form>
        </div>
      </footer>

      {/* ==================== FULLSCREEN LIVE VOICE TALK OVERLAY ==================== */}
      {voiceTalkOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="LUMO Live Voice Talk"
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 200,
            background: "var(--lumo-bg-canvas)",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "28px 20px 40px",
          }}
        >
          <div style={{ width: "100%", maxWidth: 460, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontWeight: 800, color: "var(--lumo-primary)" }}>✦ LUMO Live Voice</span>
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

          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 22, textAlign: "center", maxWidth: 360 }}>
            <button
              type="button"
              onClick={() =>
                voiceOrbState === "speaking"
                  ? stopSpeaking()
                  : voiceOrbState === "listening"
                  ? cleanupAudio()
                  : void startLiveVoiceTurn()
              }
              style={{
                width: 148,
                height: 148,
                borderRadius: "50%",
                border: "none",
                background:
                  voiceOrbState === "error"
                    ? "radial-gradient(circle, #ef4444, #991b1b)"
                    : "radial-gradient(circle at 35% 35%, #60a5fa, #2563eb 65%, #1e3a8a)",
                boxShadow: "0 0 42px var(--lumo-primary-glow)",
                color: "#ffffff",
                fontSize: 42,
                cursor: "pointer",
                transition: "transform 0.2s ease",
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

            <div style={{ fontSize: 14, fontWeight: 700, color: "var(--lumo-primary)", textTransform: "uppercase" }}>
              {voiceOrbState}
            </div>

            <p style={{ margin: 0, fontSize: 16, lineHeight: 1.55, color: "var(--lumo-text-primary)" }}>
              {voiceTalkCaption}
            </p>
          </div>

          <div style={{ display: "flex", gap: 14 }}>
            <button
              type="button"
              onClick={() => void startLiveVoiceTurn()}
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
            onClick={(e) => e.stopPropagation()}
            style={{
              width: 400,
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
              <div><strong>Model:</strong> {detailsModalMsg.model_id || modelSlug}</div>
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

const miniActionBtn: React.CSSProperties = {
  background: "transparent",
  border: "1px solid var(--lumo-border-subtle)",
  borderRadius: 8,
  padding: "4px 8px",
  fontSize: 12,
  color: "var(--lumo-text-muted)",
  cursor: "pointer",
};

const telemetryChipBtn: React.CSSProperties = {
  background: "var(--lumo-bg-surface)",
  border: "1px solid var(--lumo-border-subtle)",
  borderRadius: 999,
  padding: "3px 10px",
  fontSize: 11.5,
  color: "var(--lumo-text-secondary)",
  cursor: "pointer",
};
