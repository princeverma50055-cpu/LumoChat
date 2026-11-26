"use client";

import React, { useState, useEffect, useRef, useMemo, useCallback } from "react";
import { useRouter } from "next/navigation";
import { LUMO_OFFICIAL_MODELS } from "@lumo/types";
import {
  ChatAttachment,
  ChatMessageNode,
  ResponseLengthMode,
  useLumoChat,
} from "../../hooks/useLumoChat";
import { BranchSelector } from "./BranchSelector";

/* ============================================================================
   TYPES & CONSTANTS
============================================================================ */

type ThemePreference = "light" | "dark" | "system";
type VoiceTypingStage = "idle" | "recording" | "preview";
type VoiceOrbState = "idle" | "listening" | "processing" | "speaking" | "paused" | "error";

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
    badge: "Recommended",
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
};

const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024; // 15 MB

/* ============================================================================
   SCOPED STYLES & KEYFRAME ANIMATIONS (Light + Dark + Reduced Motion)
============================================================================ */

const LUMO_WORKSPACE_STYLES = `
.lumo-ws-root {
  --lumo-bg: #f8fafc;
  --lumo-surface: #ffffff;
  --lumo-surface-2: #f1f5f9;
  --lumo-border: #e2e8f0;
  --lumo-text: #0f172a;
  --lumo-text-muted: #475569;
  --lumo-primary: #2563eb;
  --lumo-primary-hover: #1d4ed8;
  --lumo-primary-soft: rgba(37, 99, 235, 0.10);
  --lumo-primary-glow: rgba(37, 99, 235, 0.28);
  --lumo-user-bubble: #eff6ff;
  --lumo-user-border: #bfdbfe;
  --lumo-code-bg: #0f172a;
  --lumo-code-hdr: #1e293b;
  --lumo-code-text: #e2e8f0;
  --lumo-danger: #dc2626;
  --lumo-success: #16a34a;
  --lumo-shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: var(--lumo-bg);
  color: var(--lumo-text);
  transition: background-color 0.22s ease, color 0.22s ease;
}

.lumo-ws-root[data-lumo-theme="dark"] {
  --lumo-bg: #0b1120;
  --lumo-surface: #111827;
  --lumo-surface-2: #1e293b;
  --lumo-border: #26334d;
  --lumo-text: #f8fafc;
  --lumo-text-muted: #94a3b8;
  --lumo-primary: #3b82f6;
  --lumo-primary-hover: #60a5fa;
  --lumo-primary-soft: rgba(59, 130, 246, 0.16);
  --lumo-primary-glow: rgba(59, 130, 246, 0.38);
  --lumo-user-bubble: #172554;
  --lumo-user-border: #1e40af;
  --lumo-code-bg: #070d19;
  --lumo-code-hdr: #111c33;
  --lumo-code-text: #e2e8f0;
  --lumo-danger: #f87171;
  --lumo-success: #4ade80;
  --lumo-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
}

.lumo-mono {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

@keyframes lumoFadeSlideIn {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

@keyframes lumoCursorBlink {
  0%, 49% { opacity: 1; }
  50%, 100% { opacity: 0; }
}

@keyframes lumoSparkPulse {
  0%, 100% { transform: scale(0.92); box-shadow: 0 0 0 0 var(--lumo-primary-glow); }
  50% { transform: scale(1.06); box-shadow: 0 0 0 10px rgba(37, 99, 235, 0); }
}

@keyframes lumoOrbit {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

@keyframes lumoShimmer {
  0% { background-position: -200% 0; }
  100% { background-position: 200% 0; }
}

@keyframes lumoMicBreathe {
  0%, 100% { box-shadow: 0 0 0 0 var(--lumo-primary-glow); }
  50% { box-shadow: 0 0 0 7px rgba(37, 99, 235, 0); }
}

@keyframes lumoRingExpand {
  0% { transform: scale(0.9); opacity: 0.7; }
  100% { transform: scale(1.65); opacity: 0; }
}

.lumo-msg-enter {
  animation: lumoFadeSlideIn 0.24s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}

.lumo-stream-cursor {
  display: inline-block;
  width: 8px;
  height: 16px;
  margin-left: 3px;
  vertical-align: text-bottom;
  border-radius: 2px;
  background: var(--lumo-primary);
  animation: lumoCursorBlink 0.9s infinite;
}

.lumo-skeleton-bar {
  border-radius: 8px;
  background: linear-gradient(90deg, var(--lumo-surface-2) 25%, var(--lumo-border) 50%, var(--lumo-surface-2) 75%);
  background-size: 200% 100%;
  animation: lumoShimmer 1.4s infinite linear;
}

.lumo-mic-idle {
  animation: lumoMicBreathe 2.6s ease-in-out infinite;
}

.lumo-thinking-spark {
  animation: lumoSparkPulse 1.8s ease-in-out infinite;
}

.lumo-thinking-orbit {
  animation: lumoOrbit 3.2s linear infinite;
}

.lumo-table-wrap {
  width: 100%;
  overflow-x: auto;
  margin: 12px 0;
  border: 1px solid var(--lumo-border);
  border-radius: 10px;
}

.lumo-table-wrap table {
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
}

.lumo-table-wrap th,
.lumo-table-wrap td {
  padding: 9px 12px;
  border-bottom: 1px solid var(--lumo-border);
  text-align: left;
}

.lumo-table-wrap th {
  background: var(--lumo-surface-2);
  font-weight: 600;
}

@media (prefers-reduced-motion: reduce) {
  .lumo-msg-enter,
  .lumo-stream-cursor,
  .lumo-skeleton-bar,
  .lumo-mic-idle,
  .lumo-thinking-spark,
  .lumo-thinking-orbit {
    animation: none !important;
    transition: none !important;
  }
}
`;

/* ============================================================================
   SUB-COMPONENT: CODE BLOCK CARD (Streaming-Safe + Copy + Download + Fullscreen)
============================================================================ */

const CodeBlockCard: React.FC<{
  lang: string;
  code: string;
  isStreaming?: boolean;
  onToast: (msg: string) => void;
}> = ({ lang, code, isStreaming = false, onToast }) => {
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
      style={{
        background: "var(--lumo-code-bg)",
        border: "1px solid var(--lumo-border)",
        borderRadius: 12,
        margin: "12px 0",
        overflow: "hidden",
        ...(fullscreen
          ? { position: "fixed", inset: 16, zIndex: 140, display: "flex", flexDirection: "column" }
          : {}),
      }}
    >
      <div
        style={{
          background: "var(--lumo-code-hdr)",
          padding: "8px 12px",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          borderBottom: "1px solid rgba(148,163,184,0.18)",
        }}
      >
        <div className="lumo-mono" style={{ fontSize: 12, color: "#93c5fd", fontWeight: 600 }}>
          {cleanLang.toUpperCase()} • {filename} • {lines.length} lines
          {isStreaming && (
            <span style={{ marginLeft: 8, color: "#60a5fa", fontWeight: 500 }}>● Generating…</span>
          )}
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          <button
            type="button"
            onClick={copyCodeOnly}
            style={{
              background: copied ? "#16a34a" : "#2563eb",
              color: "#ffffff",
              border: "none",
              borderRadius: 7,
              padding: "4px 10px",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {copied ? "✓ Copied" : "Copy"}
          </button>
          <button
            type="button"
            onClick={downloadCode}
            style={{
              background: "rgba(255,255,255,0.08)",
              color: "#e2e8f0",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 7,
              padding: "4px 10px",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            Download
          </button>
          <button
            type="button"
            onClick={() => setCollapsed((p) => !p)}
            style={{
              background: "rgba(255,255,255,0.08)",
              color: "#e2e8f0",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 7,
              padding: "4px 10px",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            {collapsed ? "Expand" : "Collapse"}
          </button>
          <button
            type="button"
            onClick={() => setFullscreen((p) => !p)}
            style={{
              background: "rgba(255,255,255,0.08)",
              color: "#e2e8f0",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 7,
              padding: "4px 10px",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            {fullscreen ? "Exit" : "Fullscreen"}
          </button>
        </div>
      </div>

      {!collapsed && (
        <pre
          className="lumo-mono"
          style={{
            margin: 0,
            padding: "12px 14px",
            fontSize: 13.5,
            lineHeight: 1.6,
            color: "var(--lumo-code-text)",
            overflowX: "auto",
            maxHeight: fullscreen ? "100%" : 460,
          }}
        >
          <code>
            {lines.map((ln, idx) => (
              <div key={idx} style={{ display: "flex", gap: 14 }}>
                <span
                  style={{
                    minWidth: 28,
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
   ADVANCED RESPONSE RENDERING ENGINE (Markdown, Tables, Math, Callouts, Code)
============================================================================ */

function renderInlineMarkdown(text: string): React.ReactNode[] {
  const tokens = text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g);
  return tokens.map((tok, idx) => {
    if (tok.startsWith("`") && tok.endsWith("`")) {
      return (
        <code
          key={idx}
          className="lumo-mono"
          style={{
            background: "var(--lumo-surface-2)",
            border: "1px solid var(--lumo-border)",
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

function renderRichMarkdownBlock(
  text: string,
  onToast: (msg: string) => void
): React.ReactNode {
  const lines = text.split("\n");
  const elements: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Table detection
    if (
      line.trim().startsWith("|") &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]+\s*$/.test(lines[i + 1])
    ) {
      const headerCells = line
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
        <div key={`tbl-${i}`} className="lumo-table-wrap">
          <table>
            <thead>
              <tr>
                {headerCells.map((h, hi) => (
                  <th key={hi}>{renderInlineMarkdown(h)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri}>
                  {r.map((c, ci) => (
                    <td key={ci}>{renderInlineMarkdown(c)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Headings (Responsive typography: 24px / 20px / 17px)
    if (line.startsWith("### ")) {
      elements.push(
        <h3 key={`h3-${i}`} style={{ fontSize: 17, fontWeight: 700, margin: "14px 0 6px" }}>
          {renderInlineMarkdown(line.slice(4))}
        </h3>
      );
      i++;
      continue;
    }
    if (line.startsWith("## ")) {
      const headingText = line.slice(3);
      elements.push(
        <div
          key={`h2-${i}`}
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            margin: "18px 0 8px",
          }}
        >
          <h2 style={{ fontSize: 20, fontWeight: 700, margin: 0 }}>
            {renderInlineMarkdown(headingText)}
          </h2>
          <button
            type="button"
            title="Copy section heading"
            onClick={() => {
              navigator.clipboard?.writeText(headingText);
              onToast("Copied section title");
            }}
            style={{
              background: "transparent",
              border: "none",
              color: "var(--lumo-text-muted)",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            Copy
          </button>
        </div>
      );
      i++;
      continue;
    }
    if (line.startsWith("# ")) {
      elements.push(
        <h1 key={`h1-${i}`} style={{ fontSize: 25, fontWeight: 800, margin: "16px 0 10px" }}>
          {renderInlineMarkdown(line.slice(2))}
        </h1>
      );
      i++;
      continue;
    }

    // Blockquote / Notice
    if (line.startsWith("> ")) {
      elements.push(
        <blockquote
          key={`bq-${i}`}
          style={{
            margin: "10px 0",
            padding: "8px 14px",
            borderLeft: "3px solid var(--lumo-primary)",
            background: "var(--lumo-primary-soft)",
            borderRadius: "0 8px 8px 0",
            fontSize: 15,
          }}
        >
          {renderInlineMarkdown(line.slice(2))}
        </blockquote>
      );
      i++;
      continue;
    }

    // Bullet list
    if (/^\s*[-*•]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*•]\s+/, ""));
        i++;
      }
      elements.push(
        <ul key={`ul-${i}`} style={{ margin: "8px 0", paddingLeft: 22, lineHeight: 1.7 }}>
          {items.map((it, idx) => (
            <li key={idx} style={{ marginBottom: 4, fontSize: 15.5 }}>
              {renderInlineMarkdown(it)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    // Numbered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
        i++;
      }
      elements.push(
        <ol key={`ol-${i}`} style={{ margin: "8px 0", paddingLeft: 22, lineHeight: 1.7 }}>
          {items.map((it, idx) => (
            <li key={idx} style={{ marginBottom: 4, fontSize: 15.5 }}>
              {renderInlineMarkdown(it)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    // Empty line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Standard paragraph
    elements.push(
      <p key={`p-${i}`} style={{ margin: "6px 0", fontSize: 15.5, lineHeight: 1.7 }}>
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
  isStreaming = false
): React.ReactNode {
  if (!text) return null;
  // Support both closed and currently-streaming unclosed code fences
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
        />
      );
    }
    return <div key={i}>{renderRichMarkdownBlock(blk, onToast)}</div>;
  });
}

/* ============================================================================
   SUB-COMPONENT: LUMO THINKING INDICATOR
============================================================================ */

const LumoThinkingIndicator: React.FC<{ stage: string }> = ({ stage }) => (
  <div
    className="lumo-msg-enter"
    style={{
      display: "flex",
      alignItems: "center",
      gap: 12,
      padding: "14px 16px",
      borderRadius: 14,
      background: "var(--lumo-surface)",
      border: "1px solid var(--lumo-border)",
      boxShadow: "var(--lumo-shadow)",
    }}
  >
    <div style={{ position: "relative", width: 28, height: 28, flexShrink: 0 }}>
      <div
        className="lumo-thinking-orbit"
        style={{
          position: "absolute",
          inset: 0,
          borderRadius: "50%",
          border: "2px solid transparent",
          borderTopColor: "var(--lumo-primary)",
          borderRightColor: "var(--lumo-primary-glow)",
        }}
      />
      <div
        className="lumo-thinking-spark"
        style={{
          position: "absolute",
          inset: 6,
          borderRadius: "50%",
          background: "var(--lumo-primary)",
        }}
      />
    </div>
    <div>
      <div style={{ fontSize: 13.5, fontWeight: 600, color: "var(--lumo-text)" }}>
        LUMO is thinking…
      </div>
      <div style={{ fontSize: 12, color: "var(--lumo-text-muted)" }}>
        {stage || "Processing your request"}
      </div>
    </div>
  </div>
);

/* ============================================================================
   MAIN COMPONENT: LUMO CHAT WORKSPACE
============================================================================ */

export const LumoChatWorkspace: React.FC<{
  conversationId?: string;
  initialTitle?: string;
  initialMessages?: ChatMessageNode[];
}> = ({
  conversationId = "00000000-0000-0000-0000-000000000101",
  initialMessages = [],
}) => {
  const router = useRouter();

  // Merge @lumo/types models with the 4 official Lumo identities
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

  // Theme State (Light / Dark / System with zero-flash persistence)
  const [themePref, setThemePref] = useState<ThemePreference>("system");
  const [resolvedTheme, setResolvedTheme] = useState<"light" | "dark">("light");

  // Model & Composer State
  const [modelSlug, setModelSlug] = useState("lumo-pro");
  const [isSwitchingModel, setIsSwitchingModel] = useState(false);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [think, setThink] = useState("balanced");
  const [responseLength, setResponseLength] = useState<ResponseLengthMode>("balanced");
  const [input, setInput] = useState("");
  const [toast, setToast] = useState<string | null>(null);
  const [plusOpen, setPlusOpen] = useState(false);
  const [webSearch, setWebSearch] = useState(false);
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);

  // Sidebar & Projects State
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  const [newProjectInstructions, setNewProjectInstructions] = useState("");
  const [creatingProject, setCreatingProject] = useState(false);

  // Message Action Toolbar State
  const [openMoreMenuId, setOpenMoreMenuId] = useState<string | null>(null);
  const [detailsModalMsg, setDetailsModalMsg] = useState<ChatMessageNode | null>(null);
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editingText, setEditingText] = useState("");
  const [showScrollBottom, setShowScrollBottom] = useState(false);

  // Three-Stage Voice Typing State (Idle -> Recording -> Preview)
  const [voiceStage, setVoiceStage] = useState<VoiceTypingStage>("idle");
  const [voicePaused, setVoicePaused] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [waveformBars, setWaveformBars] = useState<number[]>(Array(20).fill(12));
  const [transcriptPreview, setTranscriptPreview] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);

  // Voice Conversation Mode (Orb) + TTS Playback State
  const [voiceOrbOpen, setVoiceOrbOpen] = useState(false);
  const [voiceOrbState, setVoiceOrbState] = useState<VoiceOrbState>("idle");
  const [speakingMsgId, setSpeakingMsgId] = useState<string | null>(null);
  const [ttsPaused, setTtsPaused] = useState(false);
  const [ttsRate, setTtsRate] = useState(1.0);
  const [ttsVoices, setTtsVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState("");

  // Refs
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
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
    createNewConversation,
    selectConversation,
    togglePinConversation,
    toggleArchiveConversation,
    moveConversationToProject,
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

  /* ---------------- THEME RESOLUTION (Light / Dark / System) ---------------- */
  useEffect(() => {
    if (typeof window === "undefined") return;
    const saved = window.localStorage.getItem("lumo_theme_pref") as ThemePreference | null;
    if (saved === "light" || saved === "dark" || saved === "system") {
      setThemePref(saved);
    }
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    window.localStorage.setItem("lumo_theme_pref", themePref);
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      const next = themePref === "system" ? (mq.matches ? "dark" : "light") : themePref;
      setResolvedTheme(next);
    };
    apply();
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, [themePref]);

  /* ---------------- LOAD TTS VOICES ---------------- */
  useEffect(() => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    const loadVoices = () => {
      const list = window.speechSynthesis.getVoices();
      setTtsVoices(list);
      if (list.length > 0 && !selectedVoiceURI) {
        setSelectedVoiceURI(list[0].voiceURI);
      }
    };
    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
    return () => {
      window.speechSynthesis.cancel();
    };
  }, [selectedVoiceURI]);

  /* ---------------- INITIAL PROMPT & MODEL PERSISTENCE ---------------- */
  useEffect(() => {
    if (typeof window === "undefined") return;
    const sm = window.localStorage.getItem("lumo_selected_model");
    if (sm && availableModels.some((m) => m.id === sm)) setModelSlug(sm);
    const initP = window.sessionStorage.getItem("lumo_initial_prompt");
    if (initP) {
      window.sessionStorage.removeItem("lumo_initial_prompt");
      void sendMessage(initP, sm || "lumo-pro", think, [], false, responseLength);
    }
  }, [availableModels, sendMessage, think, responseLength]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeBranch.length, streamingContent, isStreaming]);

  /* ---------------- VOICE CLEANUP ON UNMOUNT ---------------- */
  const cleanupAudioCapture = useCallback(() => {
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
      cleanupAudioCapture();
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, [cleanupAudioCapture]);

  /* ---------------- THREE-STAGE VOICE TYPING ---------------- */
  const startVoiceRecording = async () => {
    setVoiceError(null);
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setVoiceError("Microphone access is not supported in this browser.");
      setVoiceOrbState("error");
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
      const source = ctx.createMediaStreamSource(stream);
      source.connect(analyser);

      const dataArray = new Uint8Array(analyser.frequencyBinCount);
      const updateWaveform = () => {
        analyser.getByteFrequencyData(dataArray);
        const bars: number[] = [];
        for (let b = 0; b < 20; b++) {
          const val = dataArray[b % dataArray.length] || 0;
          bars.push(Math.max(10, Math.min(100, Math.round((val / 255) * 100))));
        }
        setWaveformBars(bars);
        rafRef.current = requestAnimationFrame(updateWaveform);
      };
      updateWaveform();

      setRecordingSeconds(0);
      setVoicePaused(false);
      setVoiceStage("recording");
      setVoiceOrbState("listening");

      timerRef.current = setInterval(() => {
        setRecordingSeconds((s) => s + 1);
      }, 1000);

      // Start Web Speech API live transcription if supported by browser
      const SpeechRec =
        (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
      if (SpeechRec) {
        const rec = new SpeechRec();
        rec.continuous = true;
        rec.interimResults = true;
        rec.lang = "en-US";
        rec.onresult = (event: any) => {
          let full = "";
          for (let i = 0; i < event.results.length; i++) {
            full += event.results[i][0].transcript;
          }
          setTranscriptPreview(full.trim());
        };
        rec.onerror = (ev: any) => {
          if (ev?.error && ev.error !== "no-speech") {
            setVoiceError(`Speech recognition error: ${ev.error}`);
          }
        };
        rec.start();
        recognitionRef.current = rec;
      }
    } catch (err) {
      setVoiceError(
        (err as Error)?.name === "NotAllowedError"
          ? "Microphone permission denied. Please allow microphone access."
          : "Unable to access microphone."
      );
      setVoiceStage("idle");
      setVoiceOrbState("error");
    }
  };

  const pauseOrResumeRecording = () => {
    if (!mediaStreamRef.current) return;
    const nextPaused = !voicePaused;
    mediaStreamRef.current.getAudioTracks().forEach((t) => {
      t.enabled = !nextPaused;
    });
    setVoicePaused(nextPaused);
    setVoiceOrbState(nextPaused ? "paused" : "listening");
  };

  const finishVoiceRecording = () => {
    cleanupAudioCapture();
    setVoiceStage("preview");
    setVoiceOrbState("idle");
  };

  const cancelVoiceRecording = () => {
    cleanupAudioCapture();
    setVoiceStage("idle");
    setTranscriptPreview("");
    setRecordingSeconds(0);
    setVoiceOrbState("idle");
  };

  const submitVoiceTranscript = async () => {
    const text = transcriptPreview.trim();
    if (!text) return;
    setTranscriptPreview("");
    setVoiceStage("idle");
    setVoiceOrbState("processing");
    await sendMessage(text, modelSlug, think, attachments, webSearch, responseLength);
    setVoiceOrbState("idle");
  };

  /* ---------------- AI VOICE PLAYBACK (TTS) ---------------- */
  const speakMessage = (msgId: string, content: string) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      showToast("Speech playback is not supported in this browser.");
      return;
    }
    window.speechSynthesis.cancel();
    const cleanText = content.replace(/```[\s\S]*?```/g, " Code block omitted. ").slice(0, 2500);
    const utter = new SpeechSynthesisUtterance(cleanText);
    utter.rate = ttsRate;
    const chosenVoice = ttsVoices.find((v) => v.voiceURI === selectedVoiceURI);
    if (chosenVoice) utter.voice = chosenVoice;

    utter.onstart = () => {
      setSpeakingMsgId(msgId);
      setTtsPaused(false);
      setVoiceOrbState("speaking");
    };
    utter.onend = () => {
      setSpeakingMsgId(null);
      setTtsPaused(false);
      setVoiceOrbState("idle");
    };
    utter.onerror = () => {
      setSpeakingMsgId(null);
      setTtsPaused(false);
      setVoiceOrbState("error");
      showToast("Audio playback error.");
    };

    window.speechSynthesis.speak(utter);
  };

  const togglePauseTTS = () => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    if (ttsPaused) {
      window.speechSynthesis.resume();
      setTtsPaused(false);
      setVoiceOrbState("speaking");
    } else {
      window.speechSynthesis.pause();
      setTtsPaused(true);
      setVoiceOrbState("paused");
    }
  };

  const stopTTS = () => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    setSpeakingMsgId(null);
    setTtsPaused(false);
    setVoiceOrbState("idle");
  };

  /* ---------------- MODEL SWITCHING ---------------- */
  const handleModelSwitch = (nextModelId: string) => {
    setIsSwitchingModel(true);
    setModelSlug(nextModelId);
    setModelMenuOpen(false);
    if (typeof window !== "undefined") {
      window.localStorage.setItem("lumo_selected_model", nextModelId);
    }
    setTimeout(() => {
      setIsSwitchingModel(false);
      const found = availableModels.find((m) => m.id === nextModelId);
      showToast(`Switched to ${found?.displayName || nextModelId}`);
    }, 220);
  };

  const curModel =
    availableModels.find((m) => m.id === modelSlug) || availableModels[1] || availableModels[0];

  /* ---------------- MULTIMODAL FILE UPLOADS ---------------- */
  const handleFilesPicked = (files: FileList | null, forceType?: "image" | "file") => {
    if (!files || !files.length) return;
    let added = 0;

    Array.from(files).forEach((f) => {
      if (f.size > MAX_FILE_SIZE_BYTES) {
        showToast(`Skipped ${f.name}: exceeds 15 MB limit`);
        return;
      }
      added++;
      const isImg = forceType === "image" || f.type.startsWith("image/");
      const tempId = `att-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

      setAttachments((p) => [
        ...p,
        {
          id: tempId,
          name: f.name,
          type: isImg ? "image" : "file",
          mimeType: f.type || "application/octet-stream",
          sizeBytes: f.size,
          uploadProgress: 35,
        },
      ]);

      const reader = new FileReader();
      reader.onload = () => {
        const res = String(reader.result || "");
        setAttachments((p) =>
          p.map((item) =>
            item.id === tempId
              ? {
                  ...item,
                  dataUrl: isImg ? res : undefined,
                  textContent: !isImg ? res.slice(0, 8000) : undefined,
                  uploadProgress: 100,
                }
              : item
          )
        );
      };
      reader.onerror = () => {
        setAttachments((p) =>
          p.map((item) =>
            item.id === tempId ? { ...item, error: "Failed to read file", uploadProgress: 0 } : item
          )
        );
      };
      if (isImg) reader.readAsDataURL(f);
      else reader.readAsText(f);
    });

    setPlusOpen(false);
    if (added > 0) showToast(`Attached ${added} file(s)`);
  };

  /* ---------------- SEND & EXPORT HELPERS ---------------- */
  const handleSend = async () => {
    if ((!input.trim() && !attachments.length) || isStreaming) return;
    const text = input.trim();
    const curAtts = [...attachments];
    setInput("");
    setAttachments([]);
    setPlusOpen(false);
    await sendMessage(text, modelSlug, think, curAtts, webSearch, responseLength);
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
      showToast("Popup blocked — allow popups to export PDF");
      return;
    }
    win.document.write(
      `<html><head><title>LUMO AI Export</title><style>body{font-family:Inter,sans-serif;padding:32px;line-height:1.6;color:#0f172a;}pre{background:#f1f5f9;padding:12px;border-radius:8px;overflow:auto;}</style></head><body><h2>LUMO AI Response</h2><pre style="white-space:pre-wrap;font-family:inherit;background:none;padding:0;">${msg.content
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")}</pre></body></html>`
    );
    win.document.close();
    win.print();
  };

  const shareAnswer = (content: string) => {
    if (typeof navigator !== "undefined" && (navigator as any).share) {
      (navigator as any).share({ title: "LUMO AI", text: content }).catch(() => {});
    } else {
      navigator.clipboard?.writeText(content);
      showToast("Response copied to clipboard for sharing");
    }
  };

  const filteredConversations = useMemo(() => {
    return conversations
      .filter((c) => (showArchived ? c.archived : !c.archived))
      .filter((c) => (activeProjectId ? c.projectId === activeProjectId : true))
      .filter((c) =>
        searchQuery.trim()
          ? c.title.toLowerCase().includes(searchQuery.toLowerCase())
          : true
      )
      .sort((a, b) => Number(b.pinned) - Number(a.pinned));
  }, [conversations, showArchived, activeProjectId, searchQuery]);

  const formatDuration = (sec: number) =>
    `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;

  /* ============================================================================
     RENDER
  ============================================================================ */

  return (
    <div
      className="lumo-ws-root"
      data-lumo-theme={resolvedTheme}
      style={{ display: "flex", height: "calc(100dvh - 64px)", position: "relative", overflow: "hidden" }}
    >
      <style>{LUMO_WORKSPACE_STYLES}</style>

      {/* ==================== PROJECTS & CONVERSATIONS SIDEBAR ==================== */}
      {sidebarOpen && (
        <aside
          aria-label="Projects and chat history"
          style={{
            width: 300,
            maxWidth: "84vw",
            background: "var(--lumo-surface)",
            borderRight: "1px solid var(--lumo-border)",
            display: "flex",
            flexDirection: "column",
            padding: 14,
            gap: 12,
            overflowY: "auto",
            zIndex: 40,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <strong style={{ fontSize: 15 }}>Workspaces & Chats</strong>
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              style={{
                background: "transparent",
                border: "none",
                color: "var(--lumo-text-muted)",
                cursor: "pointer",
                fontSize: 16,
              }}
            >
              ✕
            </button>
          </div>

          <button
            type="button"
            onClick={() => {
              createNewConversation(activeProjectId);
              showToast("Started new conversation");
            }}
            style={{
              background: "var(--lumo-primary)",
              color: "#ffffff",
              border: "none",
              borderRadius: 10,
              padding: "9px 12px",
              fontWeight: 600,
              fontSize: 13.5,
              cursor: "pointer",
            }}
          >
            + New Chat
          </button>

          <input
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search conversations..."
            style={{
              background: "var(--lumo-surface-2)",
              color: "var(--lumo-text)",
              border: "1px solid var(--lumo-border)",
              borderRadius: 9,
              padding: "8px 10px",
              fontSize: 13,
            }}
          />

          {/* Projects Section */}
          <div>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: 6,
              }}
            >
              <span style={{ fontSize: 12, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
                PROJECTS
              </span>
              <button
                type="button"
                onClick={() => setCreatingProject((v) => !v)}
                style={{
                  background: "transparent",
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
              <div
                style={{
                  padding: 10,
                  borderRadius: 10,
                  background: "var(--lumo-surface-2)",
                  border: "1px solid var(--lumo-border)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                  marginBottom: 8,
                }}
              >
                <input
                  value={newProjectName}
                  onChange={(e) => setNewProjectName(e.target.value)}
                  placeholder="Project name"
                  style={{
                    padding: "6px 8px",
                    borderRadius: 7,
                    border: "1px solid var(--lumo-border)",
                    background: "var(--lumo-surface)",
                    color: "var(--lumo-text)",
                    fontSize: 13,
                  }}
                />
                <textarea
                  rows={2}
                  value={newProjectInstructions}
                  onChange={(e) => setNewProjectInstructions(e.target.value)}
                  placeholder="Project instructions (optional)"
                  style={{
                    padding: "6px 8px",
                    borderRadius: 7,
                    border: "1px solid var(--lumo-border)",
                    background: "var(--lumo-surface)",
                    color: "var(--lumo-text)",
                    fontSize: 12,
                  }}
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
                  style={{
                    background: "var(--lumo-primary)",
                    color: "#fff",
                    border: "none",
                    borderRadius: 7,
                    padding: "6px 10px",
                    fontSize: 12,
                    fontWeight: 600,
                    cursor: "pointer",
                  }}
                >
                  Create Project
                </button>
              </div>
            )}

            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <button
                type="button"
                onClick={() => setActiveProjectId(null)}
                style={{
                  textAlign: "left",
                  padding: "7px 10px",
                  borderRadius: 8,
                  border: "none",
                  background: activeProjectId === null ? "var(--lumo-primary-soft)" : "transparent",
                  color: activeProjectId === null ? "var(--lumo-primary)" : "var(--lumo-text)",
                  fontSize: 13,
                  fontWeight: activeProjectId === null ? 600 : 400,
                  cursor: "pointer",
                }}
              >
                All Conversations
              </button>
              {projects.map((proj) => (
                <div
                  key={proj.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    padding: "6px 8px",
                    borderRadius: 8,
                    background:
                      activeProjectId === proj.id ? "var(--lumo-primary-soft)" : "transparent",
                  }}
                >
                  <button
                    type="button"
                    onClick={() => setActiveProjectId(proj.id)}
                    style={{
                      flex: 1,
                      textAlign: "left",
                      background: "transparent",
                      border: "none",
                      color: activeProjectId === proj.id ? "var(--lumo-primary)" : "var(--lumo-text)",
                      fontSize: 13,
                      fontWeight: activeProjectId === proj.id ? 600 : 400,
                      cursor: "pointer",
                    }}
                  >
                    📁 {proj.name}
                  </button>
                  <button
                    type="button"
                    title="Rename project"
                    onClick={() => {
                      const renamed = window.prompt("Rename project:", proj.name);
                      if (renamed) renameProject(proj.id, renamed);
                    }}
                    style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}
                  >
                    ✏️
                  </button>
                  <button
                    type="button"
                    title="Delete project"
                    onClick={() => {
                      if (window.confirm(`Delete project "${proj.name}"? Conversations will be kept.`)) {
                        deleteProject(proj.id);
                        showToast("Project deleted");
                      }
                    }}
                    style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}
                  >
                    🗑️
                  </button>
                </div>
              ))}
            </div>
          </div>

          {/* Conversations List */}
          <div style={{ flex: 1 }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: 6,
              }}
            >
              <span style={{ fontSize: 12, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
                {showArchived ? "ARCHIVED CHATS" : "RECENT CHATS"}
              </span>
              <button
                type="button"
                onClick={() => setShowArchived((v) => !v)}
                style={{
                  background: "none",
                  border: "none",
                  color: "var(--lumo-primary)",
                  fontSize: 12,
                  cursor: "pointer",
                }}
              >
                {showArchived ? "Active" : "Archived"}
              </button>
            </div>

            {isLoadingWorkspace ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div className="lumo-skeleton-bar" style={{ height: 32 }} />
                <div className="lumo-skeleton-bar" style={{ height: 32 }} />
                <div className="lumo-skeleton-bar" style={{ height: 32 }} />
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {filteredConversations.map((c) => (
                  <div
                    key={c.id}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 4,
                      padding: "6px 8px",
                      borderRadius: 8,
                      background:
                        c.id === activeConversationId ? "var(--lumo-primary-soft)" : "transparent",
                    }}
                  >
                    <button
                      type="button"
                      onClick={() => selectConversation(c.id)}
                      style={{
                        flex: 1,
                        textAlign: "left",
                        background: "none",
                        border: "none",
                        color: "var(--lumo-text)",
                        fontSize: 13,
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                        cursor: "pointer",
                      }}
                    >
                      {c.pinned ? "📌 " : ""}
                      {c.title}
                    </button>
                    <button
                      type="button"
                      title={c.pinned ? "Unpin" : "Pin"}
                      onClick={() => togglePinConversation(c.id)}
                      style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}
                    >
                      📌
                    </button>
                    <button
                      type="button"
                      title={c.archived ? "Unarchive" : "Archive"}
                      onClick={() => toggleArchiveConversation(c.id)}
                      style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}
                    >
                      📦
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Saved Prompts Quick List */}
          {savedPrompts.length > 0 && (
            <div>
              <span style={{ fontSize: 12, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
                SAVED PROMPTS
              </span>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 6 }}>
                {savedPrompts.slice(0, 5).map((sp) => (
                  <button
                    key={sp.id}
                    type="button"
                    onClick={() => {
                      setInput(sp.content);
                      setSidebarOpen(false);
                    }}
                    style={{
                      textAlign: "left",
                      padding: "6px 8px",
                      borderRadius: 7,
                      border: "1px solid var(--lumo-border)",
                      background: "var(--lumo-surface-2)",
                      color: "var(--lumo-text)",
                      fontSize: 12,
                      cursor: "pointer",
                    }}
                  >
                    ★ {sp.title}
                  </button>
                ))}
              </div>
            </div>
          )}
        </aside>
      )}

      {/* ==================== MAIN CHAT COLUMN ==================== */}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", minWidth: 0 }}>
        {/* TOP HEADER BAR */}
        <header
          style={{
            background: "var(--lumo-surface)",
            borderBottom: "1px solid var(--lumo-border)",
            padding: "10px 16px",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            zIndex: 20,
          }}
        >
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
            <button
              type="button"
              aria-label="Toggle workspaces sidebar"
              onClick={() => setSidebarOpen((o) => !o)}
              style={{
                background: "var(--lumo-surface-2)",
                color: "var(--lumo-text)",
                border: "1px solid var(--lumo-border)",
                borderRadius: 9,
                padding: "6px 10px",
                fontSize: 13,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              ☰ Workspaces
            </button>

            {/* Advanced 4-Model Selector */}
            <div style={{ position: "relative" }}>
              <button
                type="button"
                onClick={() => setModelMenuOpen((o) => !o)}
                style={{
                  background: "var(--lumo-primary-soft)",
                  color: "var(--lumo-primary)",
                  border: "1px solid var(--lumo-primary)",
                  borderRadius: 10,
                  padding: "6px 12px",
                  fontSize: 13,
                  fontWeight: 700,
                  cursor: "pointer",
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                }}
              >
                <span>{isSwitchingModel ? "Switching…" : curModel.displayName}</span>
                <span style={{ fontSize: 11, opacity: 0.85 }}>({curModel.badge}) ▾</span>
              </button>

              {modelMenuOpen && (
                <div
                  style={{
                    position: "absolute",
                    top: "110%",
                    left: 0,
                    width: 310,
                    background: "var(--lumo-surface)",
                    border: "1px solid var(--lumo-border)",
                    borderRadius: 12,
                    boxShadow: "var(--lumo-shadow)",
                    padding: 8,
                    zIndex: 60,
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                  }}
                >
                  {availableModels.map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => handleModelSwitch(m.id)}
                      style={{
                        textAlign: "left",
                        padding: "9px 10px",
                        borderRadius: 9,
                        border:
                          m.id === modelSlug
                            ? "1px solid var(--lumo-primary)"
                            : "1px solid transparent",
                        background:
                          m.id === modelSlug ? "var(--lumo-primary-soft)" : "transparent",
                        color: "var(--lumo-text)",
                        cursor: "pointer",
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                        }}
                      >
                        <strong style={{ fontSize: 13.5 }}>{m.displayName}</strong>
                        <span
                          style={{
                            fontSize: 11,
                            color: "var(--lumo-primary)",
                            fontWeight: 600,
                          }}
                        >
                          {m.contextWindow}
                        </span>
                      </div>
                      <div style={{ fontSize: 12, color: "var(--lumo-text-muted)", marginTop: 2 }}>
                        {m.description}
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Thinking Mode */}
            <select
              aria-label="Thinking depth"
              value={think}
              onChange={(e) => setThink(e.target.value)}
              style={{
                background: "var(--lumo-surface-2)",
                color: "var(--lumo-text)",
                border: "1px solid var(--lumo-border)",
                borderRadius: 9,
                padding: "6px 10px",
                fontSize: 12.5,
              }}
            >
              {curModel.allowedThinkingModes.map((t) => (
                <option key={t} value={t}>
                  Mode: {t.toUpperCase()}
                </option>
              ))}
            </select>

            {/* Adaptive Response Length */}
            <select
              aria-label="Response length"
              value={responseLength}
              onChange={(e) => setResponseLength(e.target.value as ResponseLengthMode)}
              style={{
                background: "var(--lumo-surface-2)",
                color: "var(--lumo-text)",
                border: "1px solid var(--lumo-border)",
                borderRadius: 9,
                padding: "6px 10px",
                fontSize: 12.5,
              }}
            >
              <option value="short">Length: Short</option>
              <option value="balanced">Length: Balanced</option>
              <option value="detailed">Length: Detailed</option>
            </select>

            {webSearch && (
              <button
                type="button"
                onClick={() => setWebSearch(false)}
                style={{
                  background: "var(--lumo-primary)",
                  color: "#fff",
                  border: "none",
                  borderRadius: 9,
                  padding: "5px 10px",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                🌐 Web Search ON ✕
              </button>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {/* Voice Conversation Orb Toggle */}
            <button
              type="button"
              onClick={() => setVoiceOrbOpen((v) => !v)}
              style={{
                background: voiceOrbOpen ? "var(--lumo-primary)" : "var(--lumo-surface-2)",
                color: voiceOrbOpen ? "#ffffff" : "var(--lumo-text)",
                border: "1px solid var(--lumo-border)",
                borderRadius: 9,
                padding: "6px 10px",
                fontSize: 12.5,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              🎙️ Voice Mode
            </button>

            {/* Light / Dark / System Theme Switcher */}
            <select
              aria-label="Theme mode"
              value={themePref}
              onChange={(e) => setThemePref(e.target.value as ThemePreference)}
              style={{
                background: "var(--lumo-surface-2)",
                color: "var(--lumo-text)",
                border: "1px solid var(--lumo-border)",
                borderRadius: 9,
                padding: "6px 10px",
                fontSize: 12.5,
              }}
            >
              <option value="system">Theme: System</option>
              <option value="light">Theme: Light</option>
              <option value="dark">Theme: Dark</option>
            </select>

            <button
              type="button"
              onClick={() => router.push("/")}
              style={{
                background: "var(--lumo-surface-2)",
                color: "var(--lumo-text)",
                border: "1px solid var(--lumo-border)",
                borderRadius: 9,
                padding: "6px 10px",
                fontSize: 12.5,
                cursor: "pointer",
              }}
            >
              Home
            </button>
          </div>
        </header>

        {/* TOAST NOTIFICATION */}
        {toast && (
          <div
            role="status"
            style={{
              position: "fixed",
              top: 72,
              right: 18,
              zIndex: 130,
              background: "var(--lumo-primary)",
              color: "#ffffff",
              padding: "9px 14px",
              borderRadius: 10,
              fontSize: 13,
              fontWeight: 600,
              boxShadow: "var(--lumo-shadow)",
            }}
          >
            ✓ {toast}
          </div>
        )}

        {/* VOICE CONVERSATION MODE ORB MODAL */}
        {voiceOrbOpen && (
          <div
            style={{
              background: "var(--lumo-surface)",
              borderBottom: "1px solid var(--lumo-border)",
              padding: "18px 16px",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: 12,
            }}
          >
            <div
              className={
                voiceOrbState === "listening" || voiceOrbState === "speaking"
                  ? "lumo-thinking-spark"
                  : ""
              }
              style={{
                width: 84,
                height: 84,
                borderRadius: "50%",
                background:
                  voiceOrbState === "error"
                    ? "radial-gradient(circle, #ef4444, #991b1b)"
                    : "radial-gradient(circle at 35% 35%, #60a5fa, #2563eb 65%, #1e3a8a)",
                boxShadow: "0 0 28px var(--lumo-primary-glow)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "#fff",
                fontSize: 28,
              }}
            >
              {voiceOrbState === "listening"
                ? "🎙️"
                : voiceOrbState === "speaking"
                ? "🔊"
                : voiceOrbState === "processing"
                ? "✦"
                : "●"}
            </div>
            <div style={{ fontSize: 13.5, fontWeight: 600 }}>
              LUMO Voice Orb — Status: {voiceOrbState.toUpperCase()}
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              {voiceStage !== "recording" ? (
                <button
                  type="button"
                  onClick={() => void startVoiceRecording()}
                  style={{
                    background: "var(--lumo-primary)",
                    color: "#fff",
                    border: "none",
                    borderRadius: 9,
                    padding: "7px 14px",
                    fontSize: 13,
                    fontWeight: 600,
                    cursor: "pointer",
                  }}
                >
                  Start Listening
                </button>
              ) : (
                <button
                  type="button"
                  onClick={finishVoiceRecording}
                  style={{
                    background: "var(--lumo-danger)",
                    color: "#fff",
                    border: "none",
                    borderRadius: 9,
                    padding: "7px 14px",
                    fontSize: 13,
                    fontWeight: 600,
                    cursor: "pointer",
                  }}
                >
                  Stop & Preview
                </button>
              )}
              {speakingMsgId && (
                <button
                  type="button"
                  onClick={stopTTS}
                  style={{
                    background: "var(--lumo-surface-2)",
                    color: "var(--lumo-text)",
                    border: "1px solid var(--lumo-border)",
                    borderRadius: 9,
                    padding: "7px 14px",
                    fontSize: 13,
                    cursor: "pointer",
                  }}
                >
                  Stop Speaking
                </button>
              )}
            </div>
          </div>
        )}

        {/* ==================== MESSAGES STREAM AREA ==================== */}
        <main
          ref={scrollContainerRef}
          onScroll={(e) => {
            const el = e.currentTarget;
            setShowScrollBottom(el.scrollHeight - el.scrollTop - el.clientHeight > 180);
          }}
          style={{ flex: 1, overflowY: "auto", padding: "20px 16px" }}
        >
          <div style={{ maxWidth: 820, margin: "0 auto", display: "flex", flexDirection: "column", gap: 16 }}>
            {activeBranch.length === 0 && !isStreaming && (
              <div
                style={{
                  textAlign: "center",
                  padding: "48px 16px",
                  borderRadius: 16,
                  background: "var(--lumo-surface)",
                  border: "1px solid var(--lumo-border)",
                }}
              >
                <div style={{ fontSize: 28, fontWeight: 800, color: "var(--lumo-primary)" }}>
                  LUMO AI
                </div>
                <p style={{ color: "var(--lumo-text-muted)", fontSize: 15, marginTop: 6 }}>
                  Independent, self-hosted intelligence. Ask anything, upload documents, or tap the microphone to speak.
                </p>
              </div>
            )}

            {activeBranch.map((msg) => {
              const isUser = msg.role === "user";
              const isEditing = editingMsgId === msg.id;

              return (
                <article
                  key={msg.id}
                  className="lumo-msg-enter"
                  style={{
                    padding: "16px 18px",
                    borderRadius: 16,
                    background: isUser ? "var(--lumo-user-bubble)" : "var(--lumo-surface)",
                    border: `1px solid ${isUser ? "var(--lumo-user-border)" : "var(--lumo-border)"}`,
                    boxShadow: "var(--lumo-shadow)",
                  }}
                >
                  {/* Message Header */}
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      marginBottom: 8,
                      fontSize: 12.5,
                      color: "var(--lumo-text-muted)",
                    }}
                  >
                    <span style={{ fontWeight: 700, color: isUser ? "var(--lumo-primary)" : "var(--lumo-text)" }}>
                      {isUser ? "You" : `${curModel.displayName} • ${(msg.thinking_level || think).toUpperCase()}`}
                    </span>
                    <BranchSelector
                      currentMessage={msg}
                      siblings={getSiblings(msg)}
                      onSelectBranch={selectBranchNode}
                    />
                  </div>

                  {/* Attachments Preview */}
                  {msg.attachments && msg.attachments.length > 0 && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                      {msg.attachments.map((att) =>
                        att.type === "image" && att.dataUrl ? (
                          <img
                            key={att.id}
                            src={att.dataUrl}
                            alt={att.name}
                            style={{
                              maxHeight: 180,
                              borderRadius: 10,
                              border: "1px solid var(--lumo-border)",
                            }}
                          />
                        ) : (
                          <span
                            key={att.id}
                            style={{
                              background: "var(--lumo-surface-2)",
                              border: "1px solid var(--lumo-border)",
                              borderRadius: 8,
                              padding: "4px 10px",
                              fontSize: 12.5,
                            }}
                          >
                            📄 {att.name}
                          </span>
                        )
                      )}
                    </div>
                  )}

                  {/* Message Body or Inline Edit */}
                  {isEditing ? (
                    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                      <textarea
                        rows={3}
                        value={editingText}
                        onChange={(e) => setEditingText(e.target.value)}
                        style={{
                          width: "100%",
                          padding: 10,
                          borderRadius: 10,
                          border: "1px solid var(--lumo-primary)",
                          background: "var(--lumo-surface)",
                          color: "var(--lumo-text)",
                          fontSize: 14,
                        }}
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
                          style={{
                            background: "var(--lumo-primary)",
                            color: "#fff",
                            border: "none",
                            borderRadius: 8,
                            padding: "6px 12px",
                            fontSize: 12.5,
                            fontWeight: 600,
                            cursor: "pointer",
                          }}
                        >
                          Save & Resend
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingMsgId(null)}
                          style={{
                            background: "var(--lumo-surface-2)",
                            color: "var(--lumo-text)",
                            border: "1px solid var(--lumo-border)",
                            borderRadius: 8,
                            padding: "6px 12px",
                            fontSize: 12.5,
                            cursor: "pointer",
                          }}
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div>{renderFormattedMessage(msg.content, showToast, false)}</div>
                  )}

                  {/* User Prompt Quick Edit / Save */}
                  {isUser && !isEditing && (
                    <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingMsgId(msg.id);
                          setEditingText(msg.content);
                        }}
                        style={{
                          background: "transparent",
                          border: "none",
                          color: "var(--lumo-text-muted)",
                          fontSize: 12,
                          cursor: "pointer",
                        }}
                      >
                        ✏️ Edit & Resend
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          savePrompt(msg.content.slice(0, 32), msg.content, activeProjectId);
                          showToast("Prompt saved to workspace");
                        }}
                        style={{
                          background: "transparent",
                          border: "none",
                          color: "var(--lumo-text-muted)",
                          fontSize: 12,
                          cursor: "pointer",
                        }}
                      >
                        ★ Save Prompt
                      </button>
                    </div>
                  )}

                  {/* ADVANCED MESSAGE ACTION TOOLBAR (Assistant Completed Responses) */}
                  {!isUser && (
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        alignItems: "center",
                        gap: 6,
                        marginTop: 12,
                        paddingTop: 10,
                        borderTop: "1px solid var(--lumo-border)",
                        position: "relative",
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          navigator.clipboard?.writeText(msg.content);
                          showToast("Copied response");
                        }}
                        style={toolbarBtnStyle}
                      >
                        📋 Copy
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          submitFeedback(msg.id, "helpful");
                          showToast("Marked helpful");
                        }}
                        style={{
                          ...toolbarBtnStyle,
                          color:
                            submittedFeedbackIds[msg.id] === "helpful"
                              ? "var(--lumo-primary)"
                              : "var(--lumo-text-muted)",
                        }}
                      >
                        👍 Like
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          submitFeedback(msg.id, "not_helpful");
                          showToast("Feedback recorded");
                        }}
                        style={{
                          ...toolbarBtnStyle,
                          color:
                            submittedFeedbackIds[msg.id] === "not_helpful"
                              ? "var(--lumo-danger)"
                              : "var(--lumo-text-muted)",
                        }}
                      >
                        👎 Dislike
                      </button>

                      {/* Read Aloud / Audio Playback Controls */}
                      {speakingMsgId === msg.id ? (
                        <>
                          <button type="button" onClick={togglePauseTTS} style={toolbarBtnStyle}>
                            {ttsPaused ? "▶ Resume" : "⏸ Pause"}
                          </button>
                          <button type="button" onClick={stopTTS} style={toolbarBtnStyle}>
                            ■ Stop Audio
                          </button>
                          <select
                            aria-label="Playback speed"
                            value={ttsRate}
                            onChange={(e) => setTtsRate(Number(e.target.value))}
                            style={{ ...toolbarBtnStyle, padding: "4px 6px" }}
                          >
                            <option value={0.75}>0.75x</option>
                            <option value={1}>1x</option>
                            <option value={1.25}>1.25x</option>
                            <option value={1.5}>1.5x</option>
                          </select>
                        </>
                      ) : (
                        <button
                          type="button"
                          onClick={() => speakMessage(msg.id, msg.content)}
                          style={toolbarBtnStyle}
                        >
                          🔊 Read Aloud
                        </button>
                      )}

                      <button
                        type="button"
                        onClick={() => void regenerateLastResponse(modelSlug, think, responseLength)}
                        style={toolbarBtnStyle}
                      >
                        🔄 Regenerate
                      </button>
                      <button
                        type="button"
                        onClick={() => void continueGeneration(modelSlug, think, responseLength)}
                        style={toolbarBtnStyle}
                      >
                        ⏩ Continue
                      </button>
                      <button
                        type="button"
                        onClick={() => shareAnswer(msg.content)}
                        style={toolbarBtnStyle}
                      >
                        🔗 Share
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          saveResponse(
                            msg.content.slice(0, 40),
                            msg.content,
                            msg.model_id || modelSlug,
                            activeProjectId
                          );
                          showToast("Saved response");
                        }}
                        style={toolbarBtnStyle}
                      >
                        💾 Save
                      </button>

                      {/* More Menu */}
                      <div style={{ position: "relative" }}>
                        <button
                          type="button"
                          onClick={() =>
                            setOpenMoreMenuId((cur) => (cur === msg.id ? null : msg.id))
                          }
                          style={toolbarBtnStyle}
                        >
                          ⋯ More
                        </button>

                        {openMoreMenuId === msg.id && (
                          <div
                            style={{
                              position: "absolute",
                              bottom: "115%",
                              right: 0,
                              width: 210,
                              background: "var(--lumo-surface)",
                              border: "1px solid var(--lumo-border)",
                              borderRadius: 10,
                              boxShadow: "var(--lumo-shadow)",
                              padding: 6,
                              zIndex: 50,
                              display: "flex",
                              flexDirection: "column",
                              gap: 4,
                            }}
                          >
                            <button
                              type="button"
                              style={menuItemStyle}
                              onClick={() => {
                                saveResponse(
                                  msg.content.slice(0, 40),
                                  msg.content,
                                  msg.model_id || modelSlug,
                                  activeProjectId
                                );
                                setOpenMoreMenuId(null);
                                showToast("Saved to current project");
                              }}
                            >
                              📁 Save to Project
                            </button>
                            <button
                              type="button"
                              style={menuItemStyle}
                              onClick={() => {
                                exportMarkdown(msg);
                                setOpenMoreMenuId(null);
                              }}
                            >
                              ⬇ Export as Markdown
                            </button>
                            <button
                              type="button"
                              style={menuItemStyle}
                              onClick={() => {
                                exportPDF(msg);
                                setOpenMoreMenuId(null);
                              }}
                            >
                              🖨️ Export as PDF
                            </button>
                            <button
                              type="button"
                              style={menuItemStyle}
                              onClick={() => {
                                setDetailsModalMsg(msg);
                                setOpenMoreMenuId(null);
                              }}
                            >
                              ℹ️ View Response Details
                            </button>
                            <button
                              type="button"
                              style={{ ...menuItemStyle, color: "var(--lumo-danger)" }}
                              onClick={() => {
                                submitFeedback(msg.id, "not_helpful");
                                setOpenMoreMenuId(null);
                                showToast("Response reported for review");
                              }}
                            >
                              🚩 Report Response
                            </button>
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </article>
              );
            })}

            {/* LIVE STREAMING RESPONSE OR THINKING INDICATOR */}
            {isStreaming &&
              (streamingContent ? (
                <article
                  className="lumo-msg-enter"
                  style={{
                    padding: "16px 18px",
                    borderRadius: 16,
                    background: "var(--lumo-surface)",
                    border: "1px solid var(--lumo-primary)",
                    boxShadow: "var(--lumo-shadow)",
                  }}
                >
                  <div style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-primary)", marginBottom: 8 }}>
                    {curModel.displayName} • Streaming…
                  </div>
                  <div>
                    {renderFormattedMessage(streamingContent, showToast, true)}
                    <span className="lumo-stream-cursor" aria-hidden="true" />
                  </div>
                </article>
              ) : (
                <LumoThinkingIndicator stage={processingStage} />
              ))}

            {/* ERROR & RETRY STATE */}
            {error && (
              <div
                data-testid="workspace-honest-rejection"
                style={{
                  padding: "12px 16px",
                  borderRadius: 12,
                  background: "rgba(220, 38, 38, 0.10)",
                  border: "1px solid var(--lumo-danger)",
                  color: "var(--lumo-text)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  fontSize: 13.5,
                }}
              >
                <span>⚠️ {error}</span>
                {lastFailedRequest && (
                  <button
                    type="button"
                    onClick={() => void retryLastFailed()}
                    style={{
                      background: "var(--lumo-primary)",
                      color: "#fff",
                      border: "none",
                      borderRadius: 8,
                      padding: "6px 12px",
                      fontSize: 12.5,
                      fontWeight: 600,
                      cursor: "pointer",
                    }}
                  >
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
            aria-label="Scroll to latest message"
            onClick={() => endRef.current?.scrollIntoView({ behavior: "smooth" })}
            style={{
              position: "absolute",
              bottom: 118,
              right: 26,
              zIndex: 30,
              background: "var(--lumo-surface)",
              color: "var(--lumo-primary)",
              border: "1px solid var(--lumo-border)",
              borderRadius: "50%",
              width: 38,
              height: 38,
              boxShadow: "var(--lumo-shadow)",
              cursor: "pointer",
              fontWeight: 700,
            }}
          >
            ↓
          </button>
        )}

        {/* ==================== COMPOSER & THREE-STAGE VOICE TYPING ==================== */}
        <footer
          style={{
            background: "var(--lumo-surface)",
            borderTop: "1px solid var(--lumo-border)",
            padding: "12px 16px",
          }}
        >
          <input
            ref={imgInputRef}
            type="file"
            accept="image/*"
            multiple
            style={{ display: "none" }}
            onChange={(e) => handleFilesPicked(e.target.files, "image")}
          />
          <input
            ref={camInputRef}
            type="file"
            accept="image/*"
            capture="environment"
            style={{ display: "none" }}
            onChange={(e) => handleFilesPicked(e.target.files, "image")}
          />
          <input
            ref={fileInputRef}
            type="file"
            accept=".txt,.md,.json,.csv,.py,.js,.ts,.tsx,.html,.css,.sql,.pdf"
            multiple
            style={{ display: "none" }}
            onChange={(e) => handleFilesPicked(e.target.files, "file")}
          />

          <div style={{ maxWidth: 820, margin: "0 auto", display: "flex", flexDirection: "column", gap: 10 }}>
            {/* Voice Error */}
            {voiceError && (
              <div style={{ fontSize: 12.5, color: "var(--lumo-danger)" }}>⚠️ {voiceError}</div>
            )}

            {/* VOICE STAGE 2: RECORDING PANEL (Real Audio Waveform) */}
            {voiceStage === "recording" && (
              <div
                style={{
                  padding: "12px 16px",
                  borderRadius: 14,
                  background: "var(--lumo-primary-soft)",
                  border: "1px solid var(--lumo-primary)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <span style={{ fontSize: 13.5, fontWeight: 700, color: "var(--lumo-primary)" }}>
                    {voicePaused ? "⏸ Recording Paused" : "🎙️ Listening…"} •{" "}
                    {formatDuration(recordingSeconds)}
                  </span>
                  <div style={{ display: "flex", gap: 8 }}>
                    <button type="button" onClick={pauseOrResumeRecording} style={toolbarBtnStyle}>
                      {voicePaused ? "Resume" : "Pause"}
                    </button>
                    <button type="button" onClick={cancelVoiceRecording} style={toolbarBtnStyle}>
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={finishVoiceRecording}
                      style={{
                        background: "var(--lumo-primary)",
                        color: "#fff",
                        border: "none",
                        borderRadius: 8,
                        padding: "5px 12px",
                        fontSize: 12.5,
                        fontWeight: 600,
                        cursor: "pointer",
                      }}
                    >
                      Finish
                    </button>
                  </div>
                </div>

                {/* Live Audio-Reactive Waveform */}
                <div
                  aria-label="Live microphone waveform"
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: 4,
                    height: 38,
                  }}
                >
                  {waveformBars.map((h, idx) => (
                    <div
                      key={idx}
                      style={{
                        width: 4,
                        height: `${Math.max(15, h)}%`,
                        borderRadius: 4,
                        background: "var(--lumo-primary)",
                        transition: "height 80ms linear",
                      }}
                    />
                  ))}
                </div>

                {transcriptPreview && (
                  <div style={{ fontSize: 13, color: "var(--lumo-text)", fontStyle: "italic" }}>
                    “{transcriptPreview}”
                  </div>
                )}
              </div>
            )}

            {/* VOICE STAGE 3: TRANSCRIPTION PREVIEW (Editable) */}
            {voiceStage === "preview" && (
              <div
                style={{
                  padding: "12px 14px",
                  borderRadius: 14,
                  background: "var(--lumo-surface-2)",
                  border: "1px solid var(--lumo-primary)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                }}
              >
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-primary)" }}>
                  Transcription Preview (Editable)
                </div>
                <textarea
                  rows={2}
                  value={transcriptPreview}
                  onChange={(e) => setTranscriptPreview(e.target.value)}
                  placeholder="Edit recognized speech before sending..."
                  style={{
                    width: "100%",
                    padding: 9,
                    borderRadius: 9,
                    border: "1px solid var(--lumo-border)",
                    background: "var(--lumo-surface)",
                    color: "var(--lumo-text)",
                    fontSize: 14,
                  }}
                />
                <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                  <button type="button" onClick={cancelVoiceRecording} style={toolbarBtnStyle}>
                    Clear
                  </button>
                  <button
                    type="button"
                    onClick={() => void startVoiceRecording()}
                    style={toolbarBtnStyle}
                  >
                    Retry
                  </button>
                  <button
                    type="button"
                    onClick={() => void submitVoiceTranscript()}
                    style={{
                      background: "var(--lumo-primary)",
                      color: "#fff",
                      border: "none",
                      borderRadius: 8,
                      padding: "6px 14px",
                      fontSize: 13,
                      fontWeight: 600,
                      cursor: "pointer",
                    }}
                  >
                    Send to Lumo
                  </button>
                </div>
              </div>
            )}

            {/* ATTACHMENTS BAR */}
            {attachments.length > 0 && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                {attachments.map((att) => (
                  <div
                    key={att.id}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 8,
                      padding: "5px 10px",
                      borderRadius: 9,
                      background: "var(--lumo-surface-2)",
                      border: "1px solid var(--lumo-border)",
                      fontSize: 12.5,
                    }}
                  >
                    {att.type === "image" && att.dataUrl ? (
                      <img
                        src={att.dataUrl}
                        alt={att.name}
                        style={{ width: 24, height: 24, objectFit: "cover", borderRadius: 5 }}
                      />
                    ) : (
                      <span>📄</span>
                    )}
                    <span>{att.name.slice(0, 22)}</span>
                    {att.uploadProgress !== undefined && att.uploadProgress < 100 && (
                      <span style={{ fontSize: 11, color: "var(--lumo-primary)" }}>
                        {att.uploadProgress}%
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={() => setAttachments((p) => p.filter((x) => x.id !== att.id))}
                      style={{
                        background: "none",
                        border: "none",
                        color: "var(--lumo-danger)",
                        fontWeight: 700,
                        cursor: "pointer",
                      }}
                    >
                      ✕
                    </button>
                  </div>
                ))}
              </div>
            )}

            {/* ATTACHMENT & TOOLS POPOVER */}
            {plusOpen && (
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  gap: 8,
                  padding: 10,
                  borderRadius: 12,
                  background: "var(--lumo-surface-2)",
                  border: "1px solid var(--lumo-border)",
                }}
              >
                <button
                  type="button"
                  onClick={() => imgInputRef.current?.click()}
                  style={toolbarBtnStyle}
                >
                  🖼️ Upload Image
                </button>
                <button
                  type="button"
                  onClick={() => camInputRef.current?.click()}
                  style={toolbarBtnStyle}
                >
                  📷 Camera
                </button>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  style={toolbarBtnStyle}
                >
                  📄 Attach PDF / Document / Code
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setWebSearch((w) => !w);
                    setPlusOpen(false);
                  }}
                  style={{
                    ...toolbarBtnStyle,
                    background: webSearch ? "var(--lumo-primary)" : "var(--lumo-surface)",
                    color: webSearch ? "#fff" : "var(--lumo-text)",
                  }}
                >
                  🌐 {webSearch ? "Web Search: ON" : "Enable Web Search"}
                </button>
              </div>
            )}

            {/* COMPOSER FORM */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void handleSend();
              }}
              style={{ display: "flex", alignItems: "flex-end", gap: 8 }}
            >
              <button
                type="button"
                aria-label="Attach image, file, or tools"
                onClick={() => setPlusOpen((o) => !o)}
                style={{
                  width: 42,
                  height: 42,
                  borderRadius: 12,
                  border: "1px solid var(--lumo-border)",
                  background: "var(--lumo-surface-2)",
                  color: "var(--lumo-text)",
                  fontSize: 20,
                  cursor: "pointer",
                  flexShrink: 0,
                }}
              >
                {plusOpen ? "✕" : "+"}
              </button>

              <textarea
                id="lumo-workspace-prompt"
                rows={2}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleSend();
                  }
                }}
                placeholder={`Message ${curModel.displayName}…`}
                style={{
                  flex: 1,
                  borderRadius: 12,
                  padding: "10px 14px",
                  fontSize: 15,
                  background: "var(--lumo-surface-2)",
                  color: "var(--lumo-text)",
                  border: "1px solid var(--lumo-border)",
                  resize: "none",
                  outline: "none",
                }}
              />

              {/* VOICE STAGE 1: IDLE MICROPHONE BUTTON */}
              <button
                type="button"
                title="Tap to speak"
                aria-label="Tap to speak"
                className={voiceStage === "idle" ? "lumo-mic-idle" : ""}
                onClick={() =>
                  voiceStage === "recording"
                    ? finishVoiceRecording()
                    : void startVoiceRecording()
                }
                style={{
                  width: 42,
                  height: 42,
                  borderRadius: "50%",
                  border: "1px solid var(--lumo-primary)",
                  background:
                    voiceStage === "recording" ? "var(--lumo-danger)" : "var(--lumo-primary-soft)",
                  color: voiceStage === "recording" ? "#ffffff" : "var(--lumo-primary)",
                  fontSize: 18,
                  cursor: "pointer",
                  flexShrink: 0,
                }}
              >
                🎙️
              </button>

              {isStreaming ? (
                <button
                  type="button"
                  onClick={stopGeneration}
                  style={{
                    height: 42,
                    padding: "0 16px",
                    borderRadius: 12,
                    border: "none",
                    background: "var(--lumo-danger)",
                    color: "#ffffff",
                    fontWeight: 700,
                    fontSize: 13.5,
                    cursor: "pointer",
                    flexShrink: 0,
                  }}
                >
                  ■ Stop
                </button>
              ) : (
                <button
                  type="submit"
                  data-testid="workspace-submit-btn"
                  disabled={!input.trim() && !attachments.length}
                  style={{
                    height: 42,
                    padding: "0 18px",
                    borderRadius: 12,
                    border: "none",
                    background:
                      !input.trim() && !attachments.length
                        ? "var(--lumo-border)"
                        : "var(--lumo-primary)",
                    color: "#ffffff",
                    fontWeight: 700,
                    fontSize: 13.5,
                    cursor: !input.trim() && !attachments.length ? "not-allowed" : "pointer",
                    flexShrink: 0,
                  }}
                >
                  Send ➤
                </button>
              )}
            </form>
          </div>
        </footer>
      </div>

      {/* RESPONSE DETAILS MODAL */}
      {detailsModalMsg && (
        <div
          role="dialog"
          aria-modal="true"
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(15, 23, 42, 0.55)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 150,
            padding: 16,
          }}
          onClick={() => setDetailsModalMsg(null)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: 420,
              maxWidth: "100%",
              background: "var(--lumo-surface)",
              border: "1px solid var(--lumo-border)",
              borderRadius: 14,
              padding: 20,
              boxShadow: "var(--lumo-shadow)",
            }}
          >
            <h3 style={{ margin: "0 0 12px", fontSize: 17 }}>Response Details</h3>
            <div style={{ fontSize: 13.5, display: "flex", flexDirection: "column", gap: 6 }}>
              <div><strong>Message ID:</strong> {detailsModalMsg.id}</div>
              <div><strong>Model:</strong> {detailsModalMsg.model_id || modelSlug}</div>
              <div><strong>Estimated Tokens:</strong> {detailsModalMsg.token_count}</div>
              <div>
                <strong>Latency:</strong>{" "}
                {detailsModalMsg.latency_ms ? `${detailsModalMsg.latency_ms} ms` : "N/A"}
              </div>
              <div><strong>Timestamp:</strong> {new Date(detailsModalMsg.created_at).toLocaleString()}</div>
            </div>
            <button
              type="button"
              onClick={() => setDetailsModalMsg(null)}
              style={{
                marginTop: 16,
                background: "var(--lumo-primary)",
                color: "#fff",
                border: "none",
                borderRadius: 8,
                padding: "7px 14px",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              Close
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

const toolbarBtnStyle: React.CSSProperties = {
  background: "var(--lumo-surface-2)",
  color: "var(--lumo-text-muted)",
  border: "1px solid var(--lumo-border)",
  borderRadius: 8,
  padding: "5px 10px",
  fontSize: 12,
  fontWeight: 600,
  cursor: "pointer",
};

const menuItemStyle: React.CSSProperties = {
  textAlign: "left",
  background: "transparent",
  color: "var(--lumo-text)",
  border: "none",
  borderRadius: 7,
  padding: "7px 10px",
  fontSize: 12.5,
  cursor: "pointer",
};
