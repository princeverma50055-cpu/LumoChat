"use client";
import React, { useState, useRef } from "react";
import Link from "next/link";
import { lumoFetch } from "@lumo/api-client";
import { ChatMessageNode, useLumoChat } from "../../hooks/useLumoChat";
import { BranchSelector } from "./BranchSelector";

interface LumoChatWorkspaceProps {
  conversationId?: string;
  initialTitle?: string;
  initialMessages?: ChatMessageNode[];
}

const MODULES = [
  { id: "chat", label: "💬 Chat", href: "/chat" },
  { id: "search", label: "🔍 Search", href: "/workspace?module=search" },
  { id: "code", label: "💻 Code", href: "/workspace?module=code" },
  { id: "vision", label: "👁️ Vision", href: "/workspace?module=vision" },
  { id: "voice", label: "🎙️ Voice", href: "/workspace?module=voice" },
  { id: "library", label: "📚 Library", href: "/workspace?module=library" },
  { id: "agents", label: "🤖 Agents", href: "/workspace?module=agents" },
];

const STARTERS = [
  "What's your name and what modules do you have?",
  "2 Plus 2 aur (256 * 16) + 1024 kitna hota hai?",
  "Write a Python function for binary search",
  "Explain artificial intelligence in simple words",
];

function formatText(text: string): React.ReactNode {
  if (!text) return null;
  return text.split(/(```[\s\S]*?```)/g).map((blk, i) => {
    if (blk.startsWith("```") && blk.endsWith("```")) {
      const lines = blk.slice(3, -3).trim().split("\n");
      const code = /^[a-zA-Z0-9_+-]+$/.test(lines[0] || "") ? lines.slice(1).join("\n") : lines.join("\n");
      return (
        <div key={i} className="mt-2 mb-2 rounded-lg border border-zinc-700 bg-zinc-950 p-3 overflow-x-auto">
          <pre className="text-xs font-mono text-emerald-300"><code>{code}</code></pre>
        </div>
      );
    }
    return (
      <div key={i} className="space-y-1.5">
        {blk.split("\n").map((ln, j) => {
          const clean = ln.trim().replace(/^#{1,3}\s+/, "");
          if (!clean) return <div key={j} style={{ height: 4 }} />;
          return (
            <div key={j} className="leading-relaxed">
              {clean.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((p, k) => {
                if (p.startsWith("**") && p.endsWith("**")) return <strong key={k} className="font-bold text-white">{p.slice(2, -2)}</strong>;
                if (p.startsWith("`") && p.endsWith("`")) return <code key={k} className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-xs text-indigo-300">{p.slice(1, -1)}</code>;
                return <span key={k}>{p}</span>;
              })}
            </div>
          );
        })}
      </div>
    );
  });
}

export const LumoChatWorkspace: React.FC<LumoChatWorkspaceProps> = ({
  conversationId = "00000000-0000-0000-0000-000000000101",
  initialTitle = "LUMO AI Chat",
  initialMessages = [],
}) => {
  const [title, setTitle] = useState(initialTitle);
  const [modelSlug, setModelSlug] = useState("lumo-7b-instruct");
  const [inputPrompt, setInputPrompt] = useState("");
  const [showPlus, setShowPlus] = useState(false);
  const [isRec, setIsRec] = useState(false);
  const [attached, setAttached] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const { activeBranch, setMessageTree, setActiveLeafId, streamingContent, isStreaming, error, sendMessage, getSiblings, selectBranchNode, stopGeneration } =
    useLumoChat({ conversationId, initialMessages, onTitleUpdated: setTitle });

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const msg = attached ? `${inputPrompt.trim()}\n[Attached: ${attached}]`.trim() : inputPrompt.trim();
    if (!msg || isStreaming) return;
    setInputPrompt(""); setAttached(null); setShowPlus(false);
    await sendMessage(msg, modelSlug);
  };

  const onFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setShowPlus(false);
    if (f.type.startsWith("image/")) {
      const r = new FileReader();
      r.onload = async () => {
        setAttached(`Image: ${f.name}`);
        try {
          const res = await lumoFetch("/api/v1/vision/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image_base64: String(r.result || ""), prompt: "Analyze", run_ocr: true }) });
          if (res.ok) { const d = await res.json(); setAttached(`${f.name}: ${d.caption || ""} ${d.ocr_text || ""}`); }
        } catch {}
      };
      r.readAsDataURL(f);
    } else {
      setAttached(`${f.name}: ${(await f.text()).slice(0, 600)}`);
    }
  };

  const onMic = () => {
    const SR = typeof window !== "undefined" ? (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition : null;
    if (!SR) { setAttached("Voice ready: use keyboard microphone"); return; }
    try {
      const rec = new SR();
      rec.lang = "en-IN";
      setIsRec(true);
      rec.onresult = (ev: any) => { const t = ev.results?.[0]?.[0]?.transcript || ""; if (t) setInputPrompt((p) => (p ? `${p} ${t}` : t)); setIsRec(false); };
      rec.onerror = () => setIsRec(false);
      rec.onend = () => setIsRec(false);
      rec.start();
    } catch { setIsRec(false); }
  };

  return (
    <div className="flex flex-col min-h-[78vh] w-full rounded-xl border border-zinc-800 bg-zinc-950 text-zinc-100 overflow-hidden">
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-900 px-3 py-2.5">
        <div className="flex items-center gap-1.5 overflow-x-auto">
          {MODULES.map((m) => (
            <Link key={m.id} href={m.href} className={`rounded-full px-3 py-1 text-xs font-semibold ${m.id === "chat" ? "bg-indigo-600 text-white" : "bg-zinc-800 text-zinc-300"}`}>
              {m.label}
            </Link>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <select value={modelSlug} onChange={(e) => setModelSlug(e.target.value)} className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200">
            <option value="lumo-7b-instruct">LUMO 7B Fast</option>
            <option value="lumo-coder-14b">LUMO Coder 14B</option>
          </select>
          <button type="button" onClick={() => { setMessageTree([]); setActiveLeafId(null); setTitle("New Chat"); }} className="rounded-lg bg-indigo-600 px-3 py-1 text-xs font-semibold text-white">
            + New
          </button>
        </div>
      </header>

      <main className="flex-1 space-y-3 overflow-y-auto p-4">
        {activeBranch.length === 0 && !isStreaming && (
          <div className="mx-auto max-w-3xl rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5">
            <h2 className="mb-1 text-lg font-bold text-white">✦ Hello, I&apos;m LUMO AI</h2>
            <p className="mb-4 text-xs text-zinc-400">Tap any card below, or use <strong>＋</strong> for uploads/modules and <strong>🎙️</strong> for voice input ({title}):</p>
            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
              {STARTERS.map((s) => (
                <button key={s} type="button" onClick={() => void sendMessage(s, modelSlug)} className="rounded-xl border border-zinc-800 bg-zinc-900 p-3 text-left text-xs text-zinc-200 hover:border-indigo-500">
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {activeBranch.map((msg) => (
          <div key={msg.id} className={`mx-auto max-w-3xl rounded-2xl border p-4 ${msg.role === "user" ? "border-indigo-500 bg-indigo-600/20" : "border-zinc-800 bg-zinc-900/60"}`}>
            <div className="mb-1.5 flex items-center justify-between text-xs text-zinc-400">
              <span className="font-bold text-white">{msg.role === "user" ? "You" : "✦ LUMO AI"}</span>
              <BranchSelector currentMessage={msg} siblings={getSiblings(msg)} onSelectBranch={selectBranchNode} />
            </div>
            <div className="text-sm text-zinc-100">{formatText(msg.content)}</div>
          </div>
        ))}

        {isStreaming && (
          <div className="mx-auto max-w-3xl rounded-2xl border border-indigo-500 bg-zinc-900/60 p-4">
            <div className="mb-1 text-xs font-semibold text-indigo-400">✦ LUMO AI (Generating...)</div>
            <div className="text-sm text-zinc-100">{streamingContent ? formatText(streamingContent) : "Thinking..."}</div>
          </div>
        )}
        {error && <div className="mx-auto max-w-3xl rounded-lg border border-red-900 bg-red-950/40 p-3 text-xs text-red-300">{error}</div>}
      </main>

      <footer className="border-t border-zinc-800 bg-zinc-900 p-3">
        <div className="mx-auto max-w-3xl">
          {attached && (
            <div className="mb-2 flex items-center justify-between rounded-lg border border-indigo-500 bg-indigo-600/20 px-3 py-1 text-xs text-indigo-300">
              <span className="truncate">📎 {attached}</span>
              <button type="button" onClick={() => setAttached(null)} className="font-bold text-white">✕</button>
            </div>
          )}
          {showPlus && (
            <div className="mb-2.5 grid grid-cols-2 gap-2 rounded-xl border border-zinc-700 bg-zinc-950 p-2.5 md:grid-cols-4">
              <button type="button" onClick={() => fileRef.current?.click()} className="rounded-lg border border-zinc-800 bg-zinc-900 p-2.5 text-left text-xs font-semibold text-white">🖼️ Upload Image/File</button>
              <Link href="/workspace?module=search" className="rounded-lg border border-zinc-800 bg-zinc-900 p-2.5 text-left text-xs font-semibold text-white">🔍 Web Search</Link>
              <Link href="/workspace?module=code" className="rounded-lg border border-zinc-800 bg-zinc-900 p-2.5 text-left text-xs font-semibold text-white">💻 Code Sandbox</Link>
              <Link href="/workspace?module=voice" className="rounded-lg border border-zinc-800 bg-zinc-900 p-2.5 text-left text-xs font-semibold text-white">🎙️ Voice Studio</Link>
            </div>
          )}
          <input ref={fileRef} type="file" accept="image/*,.txt,.md,.py,.js,.json,.csv" onChange={onFile} className="hidden" />
          <form onSubmit={onSubmit} className="flex items-center gap-2">
            <button type="button" onClick={() => setShowPlus((p) => !p)} className="rounded-full border border-zinc-700 bg-zinc-800 px-3.5 py-2.5 text-sm font-bold text-white">＋</button>
            <input type="text" value={inputPrompt} onChange={(e) => setInputPrompt(e.target.value)} placeholder="Ask LUMO anything..." className="flex-1 rounded-full border border-zinc-700 bg-zinc-950 px-4 py-2.5 text-sm text-white" />
            <button type="button" onClick={onMic} className={`rounded-full border border-zinc-700 px-3.5 py-2.5 text-sm ${isRec ? "bg-red-600 text-white" : "bg-zinc-800 text-white"}`}>🎙️</button>
            {isStreaming ? (
              <button type="button" onClick={stopGeneration} className="rounded-full bg-red-600 px-4 py-2.5 text-xs font-bold text-white">Stop</button>
            ) : (
              <button type="submit" className="rounded-full bg-indigo-600 px-4 py-2.5 text-xs font-bold text-white">Send ➤</button>
            )}
          </form>
        </div>
      </footer>
    </div>
  );
};

export default LumoChatWorkspace;
