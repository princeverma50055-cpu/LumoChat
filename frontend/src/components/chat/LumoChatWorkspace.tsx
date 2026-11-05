"use client";
import React, { useState, useEffect, useRef } from "react";
import Link from "next/link";
import { lumoFetch } from "@lumo/api-client";
import { ChatMessageNode, useLumoChat } from "../../hooks/useLumoChat";
import { BranchSelector } from "./BranchSelector";

interface LumoChatWorkspaceProps {
  conversationId?: string;
  initialTitle?: string;
  initialMessages?: ChatMessageNode[];
}

const ONBOARD_KEY = "lumo_user_onboard_v3";

const TOP_MODULES = [
  { id: "chat", label: "💬 Chat", href: "/chat" },
  { id: "search", label: "🔍 Search", href: "/workspace?module=search" },
  { id: "code", label: "💻 Code", href: "/workspace?module=code" },
  { id: "vision", label: "👁️ Vision", href: "/workspace?module=vision" },
  { id: "voice", label: "🎙️ Voice", href: "/workspace?module=voice" },
  { id: "library", label: "📚 Library", href: "/workspace?module=library" },
  { id: "memory", label: "🧠 Memory", href: "/workspace?module=memory" },
  { id: "agents", label: "🤖 Agents", href: "/workspace?module=agents" },
  { id: "research", label: "🔬 Research", href: "/workspace?module=research" },
  { id: "api", label: "🔑 API", href: "/workspace?module=api" },
];

const SUB_MODES = [
  { id: "chat", label: "⚡ Instant Chat", prefix: "" },
  { id: "task", label: "🎯 Deep Task", prefix: "[MODE:DEEP_TASK] " },
  { id: "web", label: "🌐 Website Search", prefix: "[MODE:WEB_SEARCH] " },
  { id: "code", label: "💻 Pro Code Architect", prefix: "[MODE:CODE_ARCHITECT] " },
];

const STARTERS = [
  { title: "🔥 1,000 Lines Python Code (Ultra)", prompt: "Mujhe 1000 lines python code likho ek complete E-Commerce Backend System ke liye" },
  { title: "🌐 Website Deep Search", prompt: "projectxhub.in website aur LUMO AI platform ke bare me pura detailed explain karo" },
  { title: "🧮 Instant Math & Logic", prompt: "2 Plus 2 aur (256 * 16) + 1024 kitna hota hai" },
  { title: "🗣️ English 20-Line Guide", prompt: "Explain Artificial Intelligence and Quantum Computing in 20 lines in English" },
];

function isHindiOrHinglish(text: string): boolean {
  if (/[\u0900-\u097F]/.test(text)) return true;
  const low = ` ${text.toLowerCase()} `;
  return [" kya ", " kaise ", " mujhe ", " batao ", " likho ", " karo ", " hai ", " aur ", " kitna ", " aapka ", " bare "].some((m) => low.includes(m));
}

function formatRich(text: string): React.ReactNode {
  if (!text) return null;
  return text.split(/(```[\s\S]*?```)/g).map((blk, i) => {
    if (blk.startsWith("```") && blk.endsWith("```")) {
      const lines = blk.slice(3, -3).trim().split("\n");
      const hasLang = /^[a-zA-Z0-9_+-]+$/.test(lines[0] || "");
      const code = hasLang ? lines.slice(1).join("\n") : lines.join("\n");
      const cnt = code.split("\n").length;
      return (
        <div key={i} className="mt-2 mb-2 rounded-xl border border-zinc-700 bg-zinc-950 overflow-hidden">
          <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs font-mono text-emerald-400">
            <span>{hasLang ? lines[0]?.toUpperCase() : "CODE"} • {cnt} lines</span>
            <button type="button" onClick={() => navigator.clipboard?.writeText(code)} className="rounded bg-zinc-800 px-2 py-0.5 text-xs text-white">⧉ Copy ({cnt} lines)</button>
          </div>
          <pre className="p-3 text-xs font-mono text-emerald-300 overflow-x-auto" style={{ maxHeight: 420 }}><code>{code}</code></pre>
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
                if (p.startsWith("`") && p.endsWith("`")) return <code key={k} className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-xs text-emerald-300">{p.slice(1, -1)}</code>;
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
  initialTitle = "LUMO AI Studio",
  initialMessages = [],
}) => {
  const [title, setTitle] = useState(initialTitle);
  const [modelSlug, setModelSlug] = useState("lumo-ultra-405b");
  const [subMode, setSubMode] = useState("chat");
  const [inputPrompt, setInputPrompt] = useState("");
  const [showPlus, setShowPlus] = useState(false);
  const [isRec, setIsRec] = useState(false);
  const [attached, setAttached] = useState<string | null>(null);
  const [imgPreview, setImgPreview] = useState<string | null>(null);
  const [stage, setStage] = useState(1);
  const [lastHi, setLastHi] = useState(true);
  const [profile, setProfile] = useState<{ name: string; age: string } | null>(null);
  const [showModal, setShowModal] = useState(false);
  const [tName, setTName] = useState("");
  const [tAge, setTAge] = useState("21");
  const fileRef = useRef<HTMLInputElement | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const { activeBranch, setMessageTree, setActiveLeafId, streamingContent, isStreaming, error, sendMessage, getSiblings, selectBranchNode, stopGeneration } =
    useLumoChat({ conversationId, initialMessages, onTitleUpdated: setTitle });

  useEffect(() => {
    if (typeof window !== "undefined") {
      const raw = window.localStorage.getItem(ONBOARD_KEY);
      if (raw) { try { const p = JSON.parse(raw); if (p?.name) { setProfile(p); return; } } catch {} }
      setShowModal(true);
    }
  }, []);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [activeBranch.length, streamingContent, isStreaming]);

  useEffect(() => {
    if (!isStreaming) return;
    setStage(1);
    const t1 = setTimeout(() => setStage(2), 450);
    const t2 = setTimeout(() => setStage(3), 950);
    return () => { clearTimeout(t1); clearTimeout(t2); };
  }, [isStreaming]);

  const handleImage = (f: File) => {
    const r = new FileReader();
    r.onload = async () => {
      const url = String(r.result || "");
      setImgPreview(url); setAttached(`Image: ${f.name}`);
      try {
        const res = await lumoFetch("/api/v1/vision/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image_base64: url, prompt: "Analyze", run_ocr: true }) });
        if (res.ok) { const d = await res.json(); setAttached(`${f.name}: ${d.caption || ""} ${d.ocr_text || ""}`); }
      } catch {}
    };
    r.readAsDataURL(f);
  };

  const sendNow = async (txt: string) => {
    if (!txt.trim() && !attached) return;
    setLastHi(isHindiOrHinglish(txt));
    const pref = SUB_MODES.find((m) => m.id === subMode)?.prefix || "";
    const full = attached ? `${pref}${txt.trim()}\n[Attached: ${attached}]` : `${pref}${txt.trim()}`;
    if (typeof window !== "undefined" && txt.trim()) { try { const prev = JSON.parse(window.localStorage.getItem("lumo_saved_chats_v3") || "[]"); const item = { id: `c-${Date.now()}`, title: txt.trim().slice(0, 38), updatedAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) }; window.localStorage.setItem("lumo_saved_chats_v3", JSON.stringify([item, ...prev].slice(0, 20))); } catch {} } setInputPrompt(""); setAttached(null); setImgPreview(null); setShowPlus(false);
    await sendMessage(full, modelSlug);
  };

  const stepLabel = lastHi
    ? stage === 1 ? "🔄 Aapka information dekha jaa raha hai..." : stage === 2 ? "🧠 Information dekh liya gaya — deep analysis chal raha hai..." : "✨ High-level model se aapki bhasha me detailed jawab ban raha hai..."
    : stage === 1 ? "🔄 Reviewing your information and prompt context..." : stage === 2 ? "🧠 Information analyzed — structuring deep solution..." : "✨ Synthesizing complete response in your language...";

  return (
    <div className="lumo-v3-shell">
      <header className="lumo-v3-row1">
        <div className="lumo-v3-scroll-strip">
          {TOP_MODULES.map((m) => (
            <Link key={m.id} href={m.href} className={`lumo-v3-mod-pill ${m.id === "chat" ? "lumo-v3-mod-pill-active" : ""}`}>{m.label}</Link>
          ))}
        </div>
        <button type="button" onClick={() => { setMessageTree([]); setActiveLeafId(null); setTitle("New Chat"); }} className="lumo-v3-btn-teal" style={{ padding: "5px 12px", fontSize: "0.75rem" }}>＋ New</button>
      </header>

      <div className="lumo-v3-row2">
        <div className="lumo-v3-scroll-strip">
          {SUB_MODES.map((sm) => (
            <button key={sm.id} type="button" onClick={() => setSubMode(sm.id)} className={`lumo-v3-task-pill ${subMode === sm.id ? "lumo-v3-task-pill-active" : ""}`}>{sm.label}</button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          {profile && (
            <button type="button" onClick={() => { setTName(profile.name); setTAge(profile.age); setShowModal(true); }} className="lumo-v3-task-pill">👤 {profile.name} ({profile.age}y)</button>
          )}
          <select value={modelSlug} onChange={(e) => setModelSlug(e.target.value)} className="lumo-v3-model-select">
            <option value="lumo-7b-instruct">⚡ LUMO 7B Fast</option>
            <option value="lumo-70b-pro">🧠 LUMO 70B Pro</option>
            <option value="lumo-ultra-405b">🔥 LUMO Ultra 405B (1000+ Lines)</option>
          </select>
        </div>
      </div>

      {showModal && (
        <div className="border-b border-zinc-800 bg-zinc-900 p-3">
          <form onSubmit={(e) => { e.preventDefault(); const p = { name: tName.trim() || "Explorer", age: tAge.trim() || "21" }; setProfile(p); setShowModal(false); window.localStorage.setItem(ONBOARD_KEY, JSON.stringify(p)); }} className="mx-auto max-w-3xl flex flex-wrap items-center gap-2">
            <span className="text-xs font-bold text-emerald-400">✦ Personalize LUMO (Your Name &amp; Age):</span>
            <input type="text" required value={tName} onChange={(e) => setTName(e.target.value)} placeholder="Your Name" className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white" />
            <input type="number" min={10} max={100} required value={tAge} onChange={(e) => setTAge(e.target.value)} placeholder="Age" className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white" style={{ width: 70 }} />
            <button type="submit" className="lumo-v3-btn-teal" style={{ padding: "5px 12px", fontSize: "0.75rem" }}>Save</button>
          </form>
        </div>
      )}

      <main className="flex-1 space-y-4 overflow-y-auto p-4">
        {activeBranch.length === 0 && !isStreaming && (
          <div className="mx-auto max-w-3xl rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
            <h2 className="text-lg font-bold text-white">✦ Welcome {profile?.name || "Explorer"}! ({title})</h2>
            <p className="mt-1 mb-4 text-xs text-zinc-400">Model: <strong className="text-emerald-400">{modelSlug}</strong> • Mode: <strong>{subMode.toUpperCase()}</strong>. Ask in any language or request up to 1,000 lines of code:</p>
            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
              {STARTERS.map((c) => (
                <button key={c.title} type="button" onClick={() => void sendNow(c.prompt)} className="rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-left hover:border-indigo-500">
                  <div className="text-xs font-bold text-emerald-400">{c.title}</div>
                  <div className="mt-1 text-xs text-zinc-300">{c.prompt}</div>
                </button>
              ))}
            </div>
          </div>
        )}

        {activeBranch.map((msg) => {
          const isU = msg.role === "user";
          const clean = msg.content.replace(/^\[MODE:[A-Z_]+\]\s*/, "");
          return (
            <div key={msg.id} className="mx-auto max-w-3xl">
              <div className={isU ? "lumo-v3-msg-user" : "lumo-v3-msg-ai"}>
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className="font-bold text-white">{isU ? `👤 ${profile?.name || "You"}` : `✦ LUMO AI (${modelSlug})`}</span>
                  <BranchSelector currentMessage={msg} siblings={getSiblings(msg)} onSelectBranch={selectBranchNode} />
                </div>
                <div className="text-sm">{formatRich(clean)}</div>
              </div>
            </div>
          );
        })}

        {isStreaming && (
          <div className="mx-auto max-w-3xl">
            <div className="lumo-v3-ring-box">
              <div className="lumo-v3-spinner" />
              <div>
                <div className="text-xs font-bold text-emerald-300">{stepLabel}</div>
                <div className="text-[11px] text-zinc-400">Active Engine: {modelSlug.toUpperCase()} • Step {stage}/3</div>
              </div>
            </div>
            {streamingContent && <div className="lumo-v3-msg-ai"><div className="text-sm">{formatRich(streamingContent)}</div></div>}
          </div>
        )}
        {error && <div className="mx-auto max-w-3xl rounded-lg border border-red-900 bg-red-950/40 p-3 text-xs text-red-300">{error}</div>}
        <div ref={endRef} />
      </main>

      <footer className="lumo-v3-composer">
        <div className="mx-auto max-w-3xl">
          {(attached || imgPreview) && (
            <div className="mb-2 flex items-center justify-between rounded-xl border border-indigo-500 bg-zinc-900 px-3 py-1.5 text-xs text-emerald-300">
              <div className="flex items-center gap-2 truncate">
                {imgPreview && <img src={imgPreview} alt="preview" style={{ width: 28, height: 28, borderRadius: 4, objectFit: "cover" }} />}
                <span className="truncate">📎 {attached}</span>
              </div>
              <button type="button" onClick={() => { setAttached(null); setImgPreview(null); }} className="font-bold text-white">✕</button>
            </div>
          )}
          {showPlus && (
            <div className="mb-2.5 grid grid-cols-2 gap-2 rounded-xl border border-zinc-700 bg-zinc-950 p-2.5 md:grid-cols-4">
              <button type="button" onClick={() => fileRef.current?.click()} className="rounded-lg border border-zinc-800 bg-zinc-900 p-2.5 text-left text-xs font-semibold text-white">🖼️ Upload / Paste Image</button>
              <button type="button" onClick={() => { setSubMode("web"); setShowPlus(false); }} className="rounded-lg border border-zinc-800 bg-zinc-900 p-2.5 text-left text-xs font-semibold text-emerald-300">🌐 Website Search</button>
              <button type="button" onClick={() => { setSubMode("code"); setModelSlug("lumo-ultra-405b"); setShowPlus(false); }} className="rounded-lg border border-zinc-800 bg-zinc-900 p-2.5 text-left text-xs font-semibold text-indigo-300">💻 1000-Line Code Mode</button>
              <Link href="/workspace?module=voice" className="rounded-lg border border-zinc-800 bg-zinc-900 p-2.5 text-left text-xs font-semibold text-white">🎙️ Voice Studio</Link>
            </div>
          )}
          <input ref={fileRef} type="file" accept="image/*,.txt,.md,.py,.js,.json,.csv" onChange={(e) => { const f = e.target.files?.[0]; if (f) { setShowPlus(false); handleImage(f); } }} className="hidden" />
          <form onSubmit={(e) => { e.preventDefault(); if (!isStreaming) void sendNow(inputPrompt); }} className="lumo-v3-composer-bar">
            <button type="button" onClick={() => setShowPlus((p) => !p)} className="lumo-v3-mod-pill" style={{ padding: "7px 12px", fontWeight: 800 }}>＋</button>
            <input
              type="text"
              value={inputPrompt}
              onChange={(e) => setInputPrompt(e.target.value)}
              onPaste={(e) => { const items = e.clipboardData?.items; if (!items) return; for (let i = 0; i < items.length; i++) { if (items[i]?.type.startsWith("image/")) { const f = items[i]?.getAsFile(); if (f) { e.preventDefault(); handleImage(f); break; } } } }}
              placeholder="Ask in your language, paste image, or ask for 1000 lines of code..."
              className="flex-1 bg-transparent px-2 py-2 text-sm text-white"
              style={{ border: "none", background: "transparent" }}
            />
            <button type="button" onClick={() => { const SR = typeof window !== "undefined" ? (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition : null; if (!SR) { setAttached("Use keyboard mic"); return; } try { const r = new SR(); r.lang = "en-IN"; setIsRec(true); r.onresult = (ev: any) => { const t = ev.results?.[0]?.[0]?.transcript || ""; if (t) setInputPrompt((p) => (p ? `${p} ${t}` : t)); setIsRec(false); }; r.onerror = () => setIsRec(false); r.onend = () => setIsRec(false); r.start(); } catch { setIsRec(false); } }} className="lumo-v3-mod-pill" style={{ background: isRec ? "#dc2626" : "#131c2e" }}>🎙️</button>
            {isStreaming ? (
              <button type="button" onClick={stopGeneration} className="rounded-full bg-red-600 px-4 py-2 text-xs font-bold text-white">Stop ■</button>
            ) : (
              <button type="submit" className="lumo-v3-btn-teal">Send ➤</button>
            )}
          </form>
        </div>
      </footer>
    </div>
  );
};

export default LumoChatWorkspace;
