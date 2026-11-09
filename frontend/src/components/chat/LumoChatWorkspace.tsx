"use client";
import React, { useState, useEffect, useRef } from "react";
import { useRouter } from "next/navigation";
import { LUMO_OFFICIAL_MODELS } from "@lumo/types";
import { ChatMessageNode, useLumoChat } from "../../hooks/useLumoChat";
import { BranchSelector } from "./BranchSelector";

const EXT_MAP: Record<string, string> = {
  python: "py", py: "py", javascript: "js", js: "js", typescript: "ts", ts: "ts",
  tsx: "tsx", jsx: "jsx", html: "html", css: "css", json: "json", sql: "sql",
  bash: "sh", sh: "sh", java: "java", c: "c", cpp: "cpp", "c++": "cpp",
  go: "go", rust: "rs", php: "php", yaml: "yml", markdown: "md", md: "md",
};

const CodeBlockCard: React.FC<{ lang: string; code: string; onToast: (msg: string) => void }> = ({ lang, code, onToast }) => {
  const [collapsed, setCollapsed] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const lines = code.split("\n");
  const cleanLang = (lang || "text").toLowerCase();
  const ext = EXT_MAP[cleanLang] || "txt";
  const filename = `lumo_snippet.${ext}`;

  const copyCodeOnly = () => {
    navigator.clipboard?.writeText(code);
    onToast(`Copied ${lines.length} lines of ${cleanLang.toUpperCase()} code!`);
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
    <div className="lumo-code-box" style={fullscreen ? { position: "fixed", inset: 12, zIndex: 120, display: "flex", flexDirection: "column" } : undefined}>
      <div className="lumo-code-hdr">
        <span style={{ color: "#FDBA74", fontWeight: 800, fontFamily: "monospace" }}>
          💻 {cleanLang.toUpperCase()} • {filename} ({lines.length} Lines)
        </span>
        <div className="flex flex-wrap gap-2">
          <button type="button" onClick={copyCodeOnly} className="lumo-btn-orange">📋 Copy Code</button>
          <button type="button" onClick={downloadCode} className="lumo-pill-dark">⬇ Download</button>
          <button type="button" onClick={() => setCollapsed((p) => !p)} className="lumo-pill-dark">{collapsed ? "➕ Expand" : "➖ Collapse"}</button>
          <button type="button" onClick={() => setFullscreen((p) => !p)} className="lumo-pill-dark">{fullscreen ? "✕ Exit Full" : "⛶ Fullscreen"}</button>
        </div>
      </div>
      {!collapsed && (
        <pre style={{ margin: 0, padding: 10, fontSize: 12, lineHeight: 1.55, color: "#FED7AA", overflowX: "auto", maxHeight: fullscreen ? "100%" : 420 }}>
          <code>
            {lines.map((ln, idx) => (
              <div key={idx} style={{ display: "flex", gap: 10 }}>
                <span style={{ minWidth: 32, color: "#71717A", userSelect: "none", textAlign: "right" }}>{idx + 1}</span>
                <span style={{ whiteSpace: "pre" }}>{ln}</span>
              </div>
            ))}
          </code>
        </pre>
      )}
    </div>
  );
};

function renderFormattedMessage(text: string, onToast: (m: string) => void): React.ReactNode {
  if (!text) return null;
  return text.split(/(```[\s\S]*?```)/g).map((blk, i) => {
    if (blk.startsWith("```") && blk.endsWith("```")) {
      const rawLines = blk.slice(3, -3).replace(/^\r?\n/, "").split("\n");
      const first = (rawLines[0] || "").trim();
      const hasLang = /^[a-zA-Z0-9_+-]+$/.test(first);
      const code = hasLang ? rawLines.slice(1).join("\n") : rawLines.join("\n");
      return <CodeBlockCard key={i} lang={hasLang ? first : "text"} code={code} onToast={onToast} />;
    }
    return <div key={i} className="whitespace-pre-wrap text-sm leading-relaxed text-white">{blk}</div>;
  });
}

export const LumoChatWorkspace: React.FC<{ conversationId?: string; initialTitle?: string; initialMessages?: ChatMessageNode[] }> = ({
  conversationId = "00000000-0000-0000-0000-000000000101",
  initialMessages = [],
}) => {
  const router = useRouter();
  const [modelSlug, setModelSlug] = useState("lumo-pro");
  const [think, setThink] = useState("fast");
  const [input, setInput] = useState("");
  const [toast, setToast] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const { activeBranch, isStreaming, error, submittedFeedbackIds, sendMessage, regenerateLastResponse, continueGeneration, submitFeedback, getSiblings, selectBranchNode, stopGeneration } =
    useLumoChat({ conversationId, initialMessages });

  const showToast = (msg: string) => { setToast(msg); setTimeout(() => setToast(null), 2200); };

  useEffect(() => {
    if (typeof window !== "undefined") {
      const sm = window.localStorage.getItem("lumo_selected_model");
      if (sm && LUMO_OFFICIAL_MODELS.some((m) => m.id === sm)) setModelSlug(sm);
      const initP = window.sessionStorage.getItem("lumo_initial_prompt");
      if (initP) {
        window.sessionStorage.removeItem("lumo_initial_prompt");
        void sendMessage(initP, sm || "lumo-pro", think);
      }
    }
  }, [sendMessage, think]);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [activeBranch.length, isStreaming]);

  const cur = LUMO_OFFICIAL_MODELS.find((m) => m.id === modelSlug) || LUMO_OFFICIAL_MODELS[1];

  const handleSend = async () => {
    if (!input.trim() || isStreaming) return;
    const text = input.trim();
    setInput("");
    await sendMessage(text, modelSlug, think);
  };

  const shareAns = (c: string) => {
    if (typeof navigator !== "undefined" && (navigator as any).share) (navigator as any).share({ title: "LUMO AI", text: c }).catch(() => {});
    else { navigator.clipboard?.writeText(c); showToast("Share text copied!"); }
  };

  const speakAns = (c: string) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) { showToast("TTS unavailable"); return; }
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(c.slice(0, 600)));
    showToast("Reading aloud...");
  };

  return (
    <div className="lumo-bg-obsidian flex flex-col" style={{ height: "calc(100dvh - 64px)" }}>
      <div className="lumo-card-charcoal flex flex-wrap items-center justify-between gap-2" style={{ borderRadius: 0 }}>
        <div className="flex flex-wrap items-center gap-2">
          <select value={modelSlug} onChange={(e) => setModelSlug(e.target.value)} className="lumo-pill-dark">
            {LUMO_OFFICIAL_MODELS.map((m) => <option key={m.id} value={m.id}>{m.displayName} ({m.maxOutputTokens} tok)</option>)}
          </select>
          <select value={think} onChange={(e) => setThink(e.target.value)} className="lumo-pill-dark">
            {cur.allowedThinkingModes.map((t) => <option key={t} value={t}>Thinking: {t.toUpperCase()}</option>)}
          </select>
        </div>
        <button type="button" onClick={() => router.push("/")} className="lumo-pill-dark">🏠 Home</button>
      </div>
      {toast && <div className="lumo-btn-orange p-2.5 text-xs" style={{ position: "fixed", top: 68, right: 16, zIndex: 100 }}>✓ {toast}</div>}
      <main className="flex-1 p-3" style={{ overflowY: "auto" }}>
        <div className="mx-auto max-w-3xl space-y-3">
          {activeBranch.map((msg) => (
            <div key={msg.id} className={msg.role === "user" ? "lumo-card-active" : "lumo-card-charcoal"}>
              <div className="flex items-center justify-between text-xs text-zinc-400">
                <span>{msg.role === "user" ? "You" : `${cur.displayName} • ${think.toUpperCase()}`}</span>
                <BranchSelector currentMessage={msg} siblings={getSiblings(msg)} onSelectBranch={selectBranchNode} />
              </div>
              <div className="py-1.5">{renderFormattedMessage(msg.content, showToast)}</div>
              {msg.role === "assistant" && (
                <div className="flex flex-wrap gap-2 border-t py-1.5">
                  <button type="button" onClick={() => { navigator.clipboard?.writeText(msg.content); showToast("Copied answer!"); }} className="lumo-pill-dark">📋 Copy Answer</button>
                  <button type="button" onClick={() => shareAns(msg.content)} className="lumo-pill-dark">🔗 Share</button>
                  <button type="button" onClick={() => void regenerateLastResponse(modelSlug, think)} className="lumo-pill-dark">🔄 Regenerate</button>
                  <button type="button" onClick={() => void continueGeneration(modelSlug, think)} className="lumo-pill-dark">⏩ Continue</button>
                  <button type="button" disabled={Boolean(submittedFeedbackIds[msg.id])} onClick={() => { if (submitFeedback(msg.id, "helpful")) showToast("Marked Helpful"); }} className="lumo-pill-dark">👍 Helpful</button>
                  <button type="button" disabled={Boolean(submittedFeedbackIds[msg.id])} onClick={() => { if (submitFeedback(msg.id, "not_helpful")) showToast("Feedback recorded"); }} className="lumo-pill-dark">👎 Not Helpful</button>
                  <button type="button" onClick={() => speakAns(msg.content)} className="lumo-pill-dark">🔊 Read Aloud</button>
                </div>
              )}
            </div>
          ))}
          {error && <div data-testid="workspace-honest-rejection" className="lumo-card-active text-xs text-white">⚠️ {error}</div>}
          <div ref={endRef} />
        </div>
      </main>
      <footer className="lumo-card-charcoal" style={{ borderRadius: 0 }}>
        <form onSubmit={(e) => { e.preventDefault(); void handleSend(); }} className="mx-auto flex max-w-3xl items-center gap-2">
          <textarea id="lumo-workspace-prompt" rows={2} value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void handleSend(); } }} placeholder={`Ask ${cur.displayName}... (Enter to send, Shift+Enter for newline)`} className="flex-1 rounded-lg p-2.5 text-sm" />
          {isStreaming ? <button type="button" onClick={stopGeneration} className="lumo-btn-orange">■ Stop</button> : <button type="submit" data-testid="workspace-submit-btn" className="lumo-btn-orange">➤ Send</button>}
        </form>
      </footer>
    </div>
  );
};

export default LumoChatWorkspace;
