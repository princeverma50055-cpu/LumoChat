"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { consumeSseStream } from "../lib/sse";
import type { ChatAttachment } from "./useLumoChat";

export type InChatToolId =
  | "deep_research" | "council" | "scheduler" | "browser_agent" | "mcp_hub"
  | "memory" | "workspaces" | "branching" | "context" | "workflows"
  | "canvas" | "repo_analyzer" | "voice_mode" | "vision_debug" | "data_analyst"
  | "hybrid_router" | "hallucination" | "eval_arena" | "firewall" | "model_hub" | "file_creator" | "image_gen";

export interface InChatToolMeta {
  id: InChatToolId;
  icon: string;
  label: string;
}

export const IN_CHAT_TOOL_PLACEHOLDERS: Record<InChatToolId, string> = {
  deep_research: "🔬 Deep Research: Enter any topic to search live web & cite in chat...",
  council: "⚖️ AI Council: Ask a decision/comparison for multi-expert verdict in chat...",
  scheduler: "⏰ Scheduler: e.g. 'Daily AI news every 60 min' or leave blank to list tasks...",
  browser_agent: "🌐 Browser Agent: Enter URL + goal (e.g. https://glowbazaar.vercel.app details)...",
  mcp_hub: "🔌 MCP Hub: Ask to list MCP tools or run a server integration in chat...",
  memory: "🧠 Memory: Type a fact to remember, a query to recall, or blank to view...",
  workspaces: "📁 RAG Workspaces: Ask a question across your workspace docs in chat...",
  branching: "🌳 Branch Tree: Explore or compare conversation branches in chat...",
  context: "🗜️ Context Compress: Compress & optimize current chat context in chat...",
  workflows: "⚡ /Slash Workflow: Type /audit, /fix-ts, /arch, /hinglish-post + details...",
  canvas: "🎨 Live Canvas: Describe HTML, SVG, React, or Mermaid diagram to build in chat...",
  repo_analyzer: "🔍 Repo Analyzer: Paste a GitHub repo URL + what to audit or fix...",
  voice_mode: "🎙️ Live Voice Talk active...",
  vision_debug: "👁️ Vision Debugger: Attach a screenshot/photo and ask what to fix...",
  data_analyst: "📊 Data Analyst: Attach CSV/JSON or paste data + ask for charts/metrics...",
  hybrid_router: "🧭 Auto-Router: Enter a prompt to inspect complexity & auto-route in chat...",
  hallucination: "🛡️ Fact Checker: Paste text to verify (or blank to check last reply)...",
  eval_arena: "🏆 Eval Arena: Enter a prompt to compare two LUMO perspectives in chat...",
  firewall: "🔐 PII Firewall: Enter text to scan & redact sensitive PII in chat...",
  model_hub: "🚀 Model Hub: Check LUMO model capacities or deployment sizing in chat...",
  file_creator: "📄 Create File: Ask for any PDF, Word, Excel, PPT, CSV, TXT, HTML, JSON, or ZIP...",
  image_gen: "🖼️ Generate Image: Describe any photo, logo, poster, thumbnail, or attach a photo to edit...",
};

const TOOL_LABELS: Record<InChatToolId, { icon: string; label: string }> = {
  deep_research: { icon: "🔬", label: "Deep Research" },
  council: { icon: "⚖️", label: "AI Council" },
  scheduler: { icon: "⏰", label: "Auto Scheduler" },
  browser_agent: { icon: "🌐", label: "Browser Agent" },
  mcp_hub: { icon: "🔌", label: "MCP Hub" },
  memory: { icon: "🧠", label: "Long-Term Memory" },
  workspaces: { icon: "📁", label: "RAG Workspaces" },
  branching: { icon: "🌳", label: "Branch Tree" },
  context: { icon: "🗜️", label: "Context Compress" },
  workflows: { icon: "⚡", label: "/Slash Workflow" },
  canvas: { icon: "🎨", label: "Live Canvas" },
  repo_analyzer: { icon: "🔍", label: "Repo Analyzer" },
  voice_mode: { icon: "🎙️", label: "Live Voice" },
  vision_debug: { icon: "👁️", label: "Vision Debugger" },
  data_analyst: { icon: "📊", label: "Data Analyst" },
  hybrid_router: { icon: "🧭", label: "Auto-Router" },
  hallucination: { icon: "🛡️", label: "Fact Checker" },
  eval_arena: { icon: "🏆", label: "Eval Arena" },
  firewall: { icon: "🔐", label: "PII Firewall" },
  model_hub: { icon: "🚀", label: "Model Hub" },
  file_creator: { icon: "📄", label: "File Creator" },
  image_gen: { icon: "🖼️", label: "Image Studio" },
};


export function detectRequestedFileFormat(prompt: string): string | null {
  const q = (prompt || "").toLowerCase();
  if (/\b(pdf)\b/.test(q)) return "pdf";
  if (/\b(docx|word\s+doc(?:ument)?|word\s+file|ms\s+word)\b/.test(q)) return "docx";
  if (/\b(xlsx|excel(?:\s+sheet|\s+file)?|spreadsheet)\b/.test(q)) return "xlsx";
  if (/\b(pptx|powerpoint|ppt\b|presentation\s+file|slides\s+file)\b/.test(q)) return "pptx";
  if (/\b(csv)\b/.test(q)) return "csv";
  if (/\b(zip(?:\s+file|\s+archive)?)\b/.test(q)) return "zip";
  if (/\b(html\s+file|webpage\s+file|\.html)\b/.test(q)) return "html";
  if (/\b(json\s+file|\.json)\b/.test(q)) return "json";
  if (/\b(markdown\s+file|md\s+file|\.md|readme)\b/.test(q)) return "md";
  if (/\b(txt|text\s+file|\.txt|notepad)\b/.test(q)) return "txt";
  if (/\b(python\s+file|\.py\b)\b/.test(q)) return "py";
  if (/\b(sql\s+file|\.sql\b)\b/.test(q)) return "sql";
  return null;
}

export function isNaturalFileCreationPrompt(prompt: string): boolean {
  const q = (prompt || "").trim().toLowerCase();
  if (!q || /^(what\s+is|how\s+does|why\s+does|explain\s+what|difference\s+between)\b/.test(q)) return false;
  const fmt = detectRequestedFileFormat(q);
  if (!fmt) return false;
  const hasIntent =
    /\b(create|generate|make|build|write|research|export|download|downloadable|prepare|compile|convert|save|format|report|give|send|want|need|mujhe|banao|bana|bna|bnado|do|dedo|de\s+do|dijiye|chahiye|file|sheet|slides|complete|full)\b/i.test(q);
  return hasIntent;
}


export function isNaturalImageGenerationPrompt(prompt: string, hasImageAttachment = false): boolean {
  const q = (prompt || "").trim().toLowerCase();
  if (!q || /^(what\s+is|how\s+does|why\s+does|explain|see\s+and\s+tell|read\s+this)\b/.test(q)) return false;
  if (isNaturalFileCreationPrompt(q)) return false;
  if (hasImageAttachment) {
    return /\b(edit|change\s+background|remove\s+background|replace|restyle|transform|convert\s+to|make\s+it|add\s+a|background\s+(?:hatao|badlo|change)|cartoon|anime|ghibli|cinematic|upscale|enhance)\b/i.test(q);
  }
  const hasNoun = /\b(image|images|photo|photos|picture|pictures|pic|pics|logo|poster|thumbnail|wallpaper|illustration|artwork|drawing|sketch|portrait|avatar|banner|infographic|tasveer|tasvir|chitra)\b/i.test(q);
  const hasVerb = /\b(generate|create|make|draw|design|render|paint|produce|show\s+me|give\s+me|banao|bana\s*do|bana\s*kar|bana\s*ke|bnado|bna|dikhao|chahiye|de\s*do|dedo)\b/i.test(q);
  return hasNoun && hasVerb;
}

const URL_EXTRACT_RE =
  /(https?:\/\/[^\s"'<>]+|\b(?:[a-z0-9-]+\.)+(?:app|in|com|org|io|ai|dev|net)(?:\/[^\s"'<>]*)?)/i;

interface UseLumoInChatToolsOptions {
  modelSlug: string;
  userId: string;
  getHistory: () => Array<{ role: string; content: string }>;
  getLastAssistantText: () => string;
  onCommitExchange: (userText: string, assistantText: string, modelLabel?: string) => void;
  onFallbackChat: (
    promptText: string,
    opts?: {
      modelSlug?: string;
      thinkingLevel?: string;
      attachments?: ChatAttachment[];
      webSearch?: boolean;
    }
  ) => Promise<void>;
  onToast: (msg: string) => void;
}

export function useLumoInChatTools({
  modelSlug,
  userId,
  getHistory,
  getLastAssistantText,
  onCommitExchange,
  onFallbackChat,
  onToast,
}: UseLumoInChatToolsOptions) {
  const [isToolRunning, setIsToolRunning] = useState(false);
  const [toolStage, setToolStage] = useState("");
  const [toolContent, setToolContent] = useState("");
  const [toolMeta, setToolMeta] = useState<InChatToolMeta | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const contentRef = useRef("");
  const promptRef = useRef("");

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const stopToolExecution = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    if (contentRef.current.trim()) {
      onCommitExchange(
        promptRef.current || "LUMO Tool",
        contentRef.current + "\n\n*(Stopped by user)*",
        modelSlug
      );
    }
    contentRef.current = "";
    setIsToolRunning(false);
    setToolContent("");
    setToolStage("");
    setToolMeta(null);
  }, [modelSlug, onCommitExchange]);

  const runToolInChat = useCallback(
    async (
      toolId: InChatToolId,
      rawPrompt: string,
      attachments: ChatAttachment[] = []
    ): Promise<void> => {
      const cleanPrompt = (rawPrompt || "").trim();
      const info = TOOL_LABELS[toolId] || { icon: "✦", label: "LUMO Tool" };
      const displayUserPrompt = cleanPrompt
        ? `${info.icon} [${info.label}] ${cleanPrompt}`
        : `${info.icon} [${info.label}]`;

      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      contentRef.current = "";
      promptRef.current = displayUserPrompt;

      setIsToolRunning(true);
      setToolMeta({ id: toolId, icon: info.icon, label: info.label });
      setToolContent("");
      setToolStage(`Starting ${info.label}…`);

      const appendStream = (chunk: string) => {
        if (!chunk) return;
        contentRef.current += chunk;
        setToolContent(contentRef.current);
      };

      const commitFinal = (finalMarkdown: string, userLabel = displayUserPrompt) => {
        const cleanOut = finalMarkdown.trim();
        if (cleanOut) onCommitExchange(userLabel, cleanOut, modelSlug);
      };

      try {
        if (toolId === "image_gen") {
          const refImg = attachments.find((a) => a.type === "image" || a.dataUrl?.startsWith("data:image/"));
          setToolStage(refImg ? "Editing image with LUMO Image Studio…" : "Generating HD image with LUMO Image Studio…");
          const res = await fetch("/api/lumo/images", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "application/json" },
            body: JSON.stringify({ prompt: cleanPrompt || "A modern minimalist futuristic illustration", reference_image_data_url: refImg?.dataUrl || null }),
            signal: ctrl.signal,
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok || !data?.data_url) throw new Error(data?.detail || `Image generation failed (HTTP ${res.status})`);
          const imgFence = "```lumo-image\n" + JSON.stringify(data) + "\n```\n\n";
          commitFinal(imgFence + (data.caption || `Generated **${data.filename || "image.png"}**.`));
          onToast(`🖼️ Image ready (${data.aspect_ratio || "1:1"})`);
          return;
        }

        if (toolId === "file_creator") {
          const fmt = detectRequestedFileFormat(cleanPrompt) || "pdf";
          setToolStage(`Preparing ${fmt.toUpperCase()} generator…`);
          let fileCardData: Record<string, unknown> | null = null;
          let srcList: Array<{ title: string; url: string }> = [];
          let streamErr = "";
          const res = await fetch("/api/lumo/files", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
            body: JSON.stringify({ prompt: cleanPrompt || "Create a summary document.", format: fmt, model_slug: modelSlug, history: getHistory().slice(-6) }),
            signal: ctrl.signal,
          });
          if (!res.ok || !res.body) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData?.detail || `File generation failed (HTTP ${res.status})`);
          }
          await consumeSseStream(res.body, ({ event, data }) => {
            const str = data.trim();
            if (!str || str === "[DONE]") return;
            try {
              const p = JSON.parse(str);
              if (event === "stage" && p.stage) setToolStage(String(p.stage));
              else if (event === "sources" && Array.isArray(p.sources)) {
                srcList = p.sources.map((s: any) => ({ title: String(s.title || "Source"), url: String(s.url || "") }));
                setToolStage(`Found ${srcList.length} live source(s) · Writing ${fmt.toUpperCase()}…`);
              } else if (event === "token" && typeof p.delta === "string") appendStream(p.delta);
              else if (event === "file_ready") fileCardData = p;
              else if (event === "error") streamErr = String(p.error || p.code || "File error");
            } catch {}
          }, { signal: ctrl.signal, firstEventTimeoutMs: 55_000, idleTimeoutMs: 22_000 });
          if (!fileCardData && contentRef.current.trim().length > 40) {
            setToolStage(`Finalizing downloadable ${fmt.toUpperCase()} file…`);
            try {
              const compRes = await fetch("/api/lumo/files", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  action: "compile",
                  title: cleanPrompt.slice(0, 72) || `LUMO ${fmt.toUpperCase()} Report`,
                  content: contentRef.current.trim(),
                  format: fmt,
                  sources: srcList,
                }),
              });
              const compData = await compRes.json().catch(() => null);
              if (compRes.ok && compData?.filename) fileCardData = compData;
            } catch {}
          }
          if (!fileCardData && streamErr) throw new Error(streamErr);
          const cardFence = fileCardData ? "```lumo-file\n" + JSON.stringify(fileCardData) + "\n```\n\n" : "";
          const srcSection = srcList.length > 0 && !contentRef.current.includes(srcList[0].url)
            ? "\n\n### Verified Sources\n" + srcList.map((s, i) => `${i + 1}. [${s.title}](${s.url})`).join("\n")
            : "";
          commitFinal(cardFence + contentRef.current.trim() + srcSection);
          onToast(`📄 ${String((fileCardData as any)?.filename || fmt.toUpperCase())} ready to download`);
          return;
        }

        if (toolId === "deep_research") {
          const query = cleanPrompt || "Latest AI breakthroughs";
          const citations: Array<{ id: number; title: string; url: string }> = [];
          let streamErr = "";
          setToolStage("Planning research queries & scanning live web…");
          const res = await fetch("/api/lumo/research", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
            body: JSON.stringify({ query, depth: "deep", model_slug: modelSlug }),
            signal: ctrl.signal,
          });
          if (!res.ok || !res.body) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData?.detail || `Deep Research failed (HTTP ${res.status})`);
          }
          await consumeSseStream(
            res.body,
            ({ event, data }) => {
              const str = data.trim();
              if (!str || str === "[DONE]") return;
              try {
                const p = JSON.parse(str);
                if (event === "research_plan") setToolStage("Executing live web research…");
                else if (event === "search_wave") setToolStage(`Scanning web sources (Wave ${p.wave || 1})…`);
                else if (event === "source_reading") setToolStage(`Reading ${p.candidate_count || 0} web sources…`);
                else if (event === "citation" && p.url) {
                  citations.push({
                    id: Number(p.id || citations.length + 1),
                    title: String(p.title || p.domain || "Source"),
                    url: String(p.url),
                  });
                  setToolStage(`Verified ${citations.length} source(s)…`);
                } else if (event === "synthesis_started") setToolStage("Writing cited report…");
                else if (event === "token" && typeof p.delta === "string") appendStream(p.delta);
                else if (event === "error") streamErr = String(p.error || p.code || "Deep Research error");
              } catch {}
            },
            { signal: ctrl.signal, firstEventTimeoutMs: 55_000, idleTimeoutMs: 22_000 }
          );
          if (!contentRef.current.trim() && streamErr) throw new Error(streamErr);
          let finalDoc = contentRef.current.trim();
          if (citations.length > 0 && !finalDoc.includes(citations[0].url)) {
            finalDoc +=
              "\n\n### Verified Sources\n" +
              citations.map((c) => `${c.id}. [${c.title}](${c.url})`).join("\n");
          }
          commitFinal(finalDoc);
          return;
        }

        if (toolId === "browser_agent") {
          const urlMatch = cleanPrompt.match(URL_EXTRACT_RE);
          if (!urlMatch) {
            commitFinal("Please include a URL to browse, e.g.:\n`https://glowbazaar.vercel.app/ Find all details`");
            return;
          }
          const rawUrl = urlMatch[1];
          const targetUrl = /^https?:\/\//i.test(rawUrl) ? rawUrl : `https://${rawUrl}`;
          const goal = cleanPrompt.replace(rawUrl, "").trim() || "Extract all key details and links of this webpage.";
          let pageHeader = "";
          let screenshotMd = "";
          let streamErr = "";
          setToolStage(`Navigating to ${targetUrl}…`);
          const res = await fetch("/api/lumo/browser", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
            body: JSON.stringify({ url: targetUrl, goal, mode: "extract", model_slug: modelSlug, capture_screenshot: true }),
            signal: ctrl.signal,
          });
          if (!res.ok || !res.body) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData?.detail || `Browser Agent failed (HTTP ${res.status})`);
          }
          await consumeSseStream(
            res.body,
            ({ event, data }) => {
              const str = data.trim();
              if (!str || str === "[DONE]") return;
              try {
                const p = JSON.parse(str);
                if (event === "dom_extracted") {
                  pageHeader = `**Page:** [${p.title || targetUrl}](${p.final_url || targetUrl}) · *${p.chars_extracted || 0} chars*\n\n`;
                  setToolStage(`Analyzing ${p.title || "page"}…`);
                } else if (event === "screenshot" && typeof p.data_url === "string") {
                  screenshotMd = `![Webpage Screenshot](${p.data_url})\n\n`;
                } else if (event === "token" && typeof p.delta === "string") appendStream(p.delta);
                else if (event === "error") streamErr = String(p.error || p.code || "Browser failed");
              } catch {}
            },
            { signal: ctrl.signal, firstEventTimeoutMs: 55_000, idleTimeoutMs: 22_000 }
          );
          if (!contentRef.current.trim() && streamErr) throw new Error(streamErr);
          commitFinal(pageHeader + screenshotMd + contentRef.current.trim());
          return;
        }

        if (toolId === "scheduler") {
          const wantsList = !cleanPrompt || /^(list|show|view|status|all|my\s+tasks?|my\s+schedules?)$/i.test(cleanPrompt);
          if (wantsList) {
            setToolStage("Loading scheduled tasks…");
            const res = await fetch("/api/lumo/scheduler", { signal: ctrl.signal });
            const data = await res.json().catch(() => ({}));
            const tasks = Array.isArray(data?.tasks) ? data.tasks : [];
            if (!tasks.length) {
              commitFinal("### ⏰ Scheduled Tasks\n\nAbhi koi active task nahi hai. Naya schedule banane ke liye likho:\n`Daily AI news summary every 60 minutes`");
            } else {
              const rows = tasks.map((t: any, i: number) => `${i + 1}. **${t.name || "Task"}** — Every **${t.interval_minutes || 60} min** · \`${t.enabled === false ? "Paused" : "Active"}\``).join("\n");
              commitFinal(`### ⏰ Active Scheduled Tasks (${tasks.length})\n\n${rows}`);
            }
            return;
          }
          setToolStage("Scheduling background task…");
          const minM = cleanPrompt.match(/(\d+)\s*(?:min|minute|minutes|m\b)/i);
          const hrM = cleanPrompt.match(/(\d+)\s*(?:hr|hour|hours|ghante)/i);
          const dailyM = /\b(daily|har\s+roz|everyday|rozana)\b/i.test(cleanPrompt);
          const mins = hrM ? Number(hrM[1]) * 60 : minM ? Number(minM[1]) : dailyM ? 1440 : 60;
          const res = await fetch("/api/lumo/scheduler", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "create", name: cleanPrompt.slice(0, 52), prompt: cleanPrompt, interval_minutes: Math.max(5, Math.min(10080, mins)), mode: "chat", model_slug: modelSlug }),
            signal: ctrl.signal,
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data?.detail || `Scheduler failed (HTTP ${res.status})`);
          commitFinal(`### ⏰ Task Scheduled\n\n- **Task:** ${cleanPrompt}\n- **Interval:** Every **${Math.max(5, Math.min(10080, mins))} minutes**\n- **Model:** \`${modelSlug}\`\n- **ID:** \`${data?.task?.id || data?.id || "active"}\``);
          return;
        }

        if (toolId === "council") {
          setToolStage("Convening LUMO AI Council…");
          const res = await fetch("/api/lumo/council", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
            body: JSON.stringify({ prompt: cleanPrompt || "Compare options and give a clear verdict.", preset: "architects", model_slug: modelSlug }),
            signal: ctrl.signal,
          });
          if (res.ok && res.body && (res.headers.get("content-type") || "").includes("text/event-stream")) {
            let active = "";
            await consumeSseStream(
              res.body,
              ({ event, data }) => {
                const str = data.trim();
                if (!str || str === "[DONE]") return;
                try {
                  const p = JSON.parse(str);
                  if (event === "member_started" || event === "agent_started") {
                    const name = String(p.name || p.role || "Expert");
                    if (name !== active) { active = name; setToolStage(`Council: ${name}…`); appendStream(`\n\n### ⚖️ ${name}\n`); }
                  } else if (event === "verdict_started" || event === "synthesis_started") {
                    setToolStage("Synthesizing final verdict…");
                    appendStream("\n\n### 🏆 Final Council Verdict\n");
                  } else if (event === "token" && typeof p.delta === "string") appendStream(p.delta);
                  else if (typeof p.content === "string" && event !== "done") appendStream(p.content);
                } catch {}
              },
              ctrl.signal
            );
            if (contentRef.current.trim()) { commitFinal(contentRef.current.trim()); return; }
          }
          setIsToolRunning(false); setToolMeta(null);
          await onFallbackChat(`Run a 3-Expert AI Council debate followed by a Final Verdict on:\n\n${cleanPrompt}`, { modelSlug: "lumo-pro-ultra", thinkingLevel: "high" });
          return;
        }

        if (toolId === "vision_debug") {
          const imgAtt = attachments.find((a) => a.type === "image" || a.dataUrl?.startsWith("data:image/"));
          if (!imgAtt?.dataUrl) {
            commitFinal("### 👁️ Vision Debugger\n\nAttach a screenshot/photo using **+** and ask your question directly in chat.");
            return;
          }
          setToolStage("Inspecting screenshot with LUMO Vision…");
          let metaLine = "";
          let streamErr = "";
          const res = await fetch("/api/lumo/vision", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
            body: JSON.stringify({ image_data_url: imgAtt.dataUrl, prompt: cleanPrompt || "Analyze this screenshot and fix any errors.", mode: "error_fix", model_slug: modelSlug }),
            signal: ctrl.signal,
          });
          if (!res.ok || !res.body) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData?.detail || `Vision failed (HTTP ${res.status})`);
          }
          await consumeSseStream(
            res.body,
            ({ event, data }) => {
              const str = data.trim();
              if (!str || str === "[DONE]") return;
              try {
                const p = JSON.parse(str);
                if (event === "image_inspected") { metaLine = `*Screenshot: ${p.width}×${p.height}px (${p.size_kb} KB)*\n\n`; setToolStage("Diagnosing image…"); }
                else if (event === "token" && typeof p.delta === "string") appendStream(p.delta);
                else if (event === "error") streamErr = String(p.error || p.code || "Vision error");
              } catch {}
            },
            { signal: ctrl.signal, firstEventTimeoutMs: 55_000, idleTimeoutMs: 22_000 }
          );
          if (!contentRef.current.trim() && streamErr) throw new Error(streamErr);
          commitFinal(metaLine + contentRef.current.trim());
          return;
        }

        if (toolId === "hallucination") {
          const target = cleanPrompt || getLastAssistantText();
          if (!target) { commitFinal("Paste text or ask a question first so Fact Checker can verify claims."); return; }
          setToolStage("Verifying claims…");
          const res = await fetch("/api/lumo/hallucination", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "verify", response_text: target.slice(0, 8000), sources: [] }),
            signal: ctrl.signal,
          });
          const data = await res.json().catch(() => ({}));
          if (res.ok && data?.summary) {
            const claims = Array.isArray(data.claims) ? data.claims.slice(0, 8) : [];
            const list = claims.map((c: any, i: number) => `${i + 1}. **[${c.verdict || "CHECKED"}]** ${c.claim || c.text || ""}`).join("\n");
            commitFinal(`### 🛡️ Fact Check Report\n\n- **Trust Score:** ${Math.round(Number(data.summary.trust_score ?? 0))}% (${data.summary.grade || "CHECKED"})\n\n${list || "Checked claims look consistent."}`);
            return;
          }
        }

        if (toolId === "firewall") {
          const target = cleanPrompt || getLastAssistantText();
          if (!target) { commitFinal("Enter text to inspect for PII or prompt injection."); return; }
          setToolStage("Scanning with PII Firewall…");
          const res = await fetch("/api/lumo/firewall", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "inspect", text: target, policy: "dpdp_india", record_audit: true }),
            signal: ctrl.signal,
          });
          const data = await res.json().catch(() => ({}));
          const ins = data?.inspection || data;
          if (res.ok && ins) {
            commitFinal(`### 🔐 PII Firewall Scan\n\n- **Decision:** \`${ins.decision || "ALLOW"}\`\n- **Risk:** ${ins.risk_score ?? 0}/100 · **Redacted:** ${ins.vault_token_count ?? 0}\n\n> ${String(ins.sanitized_text || target).slice(0, 1200)}`);
            return;
          }
        }

        if (toolId === "memory") {
          setToolStage("Accessing Long-Term Memory…");
          if (/^(remember|save|note|yaad\s+rakh)/i.test(cleanPrompt)) {
            await fetch("/api/lumo/memory", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ action: "extract", user_id: userId, text: cleanPrompt }),
              signal: ctrl.signal,
            });
            commitFinal(`### 🧠 Memory Saved\n\nSaved to cross-chat memory: *"${cleanPrompt}"*`);
            return;
          }
          const res = await fetch("/api/lumo/memory", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "recall", user_id: userId, query: cleanPrompt || "user preferences projects", top_k: 8 }),
            signal: ctrl.signal,
          });
          const data = await res.json().catch(() => ({}));
          const items = Array.isArray(data?.items) ? data.items : Array.isArray(data?.recalled) ? data.recalled : [];
          commitFinal(
            items.length
              ? `### 🧠 Recalled Memories (${items.length})\n\n` + items.map((m: any, i: number) => `${i + 1}. **[${String(m.category || "FACT").toUpperCase()}]** ${m.content}`).join("\n")
              : "### 🧠 Long-Term Memory\n\nKoi saved memory nahi mili. Save karne ke liye likho: `Remember that I prefer Hinglish explanations.`"
          );
          return;
        }

        if (toolId === "context") {
          setToolStage("Compressing chat context…");
          const hist = getHistory();
          const res = await fetch("/api/lumo/context", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "compress", messages: hist, model_slug: modelSlug }),
            signal: ctrl.signal,
          });
          const data = await res.json().catch(() => ({}));
          if (res.ok && (data?.compressed_summary || data?.summary)) {
            commitFinal(`### 🗜️ Context Compression Digest\n\n${String(data.compressed_summary || data.summary)}`);
            return;
          }
          const chars = hist.reduce((a, m) => a + m.content.length, 0);
          commitFinal(`### 🗜️ Context Health\n\n- **Messages:** ${hist.length}\n- **Estimated tokens:** ~${Math.ceil(chars / 4)} / 131,072`);
          return;
        }

        if (toolId === "repo_analyzer") {
          const gh = cleanPrompt.match(/https?:\/\/github\.com\/[^\s]+/i);
          if (gh) {
            setToolStage(`Indexing ${gh[0]}…`);
            const res = await fetch("/api/lumo/repo", {
              method: "POST", headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
              body: JSON.stringify({ action: "analyze", repo_url: gh[0], query: cleanPrompt.replace(gh[0], "").trim() || "Audit architecture and bugs.", model_slug: modelSlug }),
              signal: ctrl.signal,
            });
            if (res.ok && res.body && (res.headers.get("content-type") || "").includes("text/event-stream")) {
              await consumeSseStream(res.body, ({ event, data }) => {
                const str = data.trim();
                if (!str || str === "[DONE]") return;
                try { const p = JSON.parse(str); if (event === "token" && typeof p.delta === "string") appendStream(p.delta); } catch {}
              }, { signal: ctrl.signal, firstEventTimeoutMs: 55_000, idleTimeoutMs: 22_000 });
              if (contentRef.current.trim()) { commitFinal(contentRef.current.trim()); return; }
            }
          }
        }

        if (toolId === "hybrid_router" && cleanPrompt) {
          setToolStage("Selecting optimal LUMO tier…");
          const res = await fetch("/api/lumo/router", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "decide", prompt: cleanPrompt, record_telemetry: true }),
            signal: ctrl.signal,
          });
          const data = await res.json().catch(() => ({}));
          const dec = data?.decision;
          setIsToolRunning(false); setToolMeta(null);
          if (dec?.selected_model) {
            onToast(`🧭 Routed to ${dec.selected_model}`);
            await onFallbackChat(cleanPrompt, {
              modelSlug: dec.selected_model === "lumo-max" ? "lumo-argon-ultra" : dec.selected_model,
              thinkingLevel: dec.thinking_mode || "standard",
              attachments,
            });
            return;
          }
        }

        const directives: Partial<Record<InChatToolId, string>> = {
          canvas: "Generate a complete self-contained interactive HTML/CSS/JS, React, SVG, or Mermaid artifact in one fenced code block:\n\n",
          workflows: "Execute this /Slash Workflow step-by-step with production deliverables:\n\n",
          data_analyst: "Act as a Senior Data Analyst. Analyze this data/file with exact metrics, Markdown tables, and Python chart code:\n\n",
          eval_arena: "Give **Response A (Fast & Practical)**, **Response B (Deep & Architectural)**, and a **Score Table** for:\n\n",
          mcp_hub: "Explain and structure the MCP JSON-RPC 2.0 tool workflow for:\n\n",
          workspaces: "Answer using structured Workspace documentation format:\n\n",
          branching: "Summarize the current conversation and propose 2 parallel exploration branches for:\n\n",
          model_hub: "Provide LUMO tier recommendations and deployment sizing for:\n\n",
          repo_analyzer: "Perform a senior repository architecture, security, and bug audit for:\n\n",
        };
        setIsToolRunning(false); setToolMeta(null); setToolStage("");
        await onFallbackChat((directives[toolId] || "") + (cleanPrompt || `Show capabilities for ${info.label}.`), {
          modelSlug,
          attachments,
        });
      } catch (err) {
        if ((err as Error)?.name !== "AbortError") {
          commitFinal(`### ⚠️ ${info.label} Error\n\n${(err as Error)?.message || "Tool failed."}`);
        }
      } finally {
        abortRef.current = null;
        contentRef.current = "";
        setIsToolRunning(false);
        setToolContent("");
        setToolStage("");
        setToolMeta(null);
      }
    },
    [getHistory, getLastAssistantText, modelSlug, onCommitExchange, onFallbackChat, onToast, userId]
  );

  return { isToolRunning, toolStage, toolContent, toolMeta, runToolInChat, stopToolExecution };
}
