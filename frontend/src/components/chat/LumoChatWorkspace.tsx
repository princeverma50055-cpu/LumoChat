"use client";
import React, { useState, useEffect, useRef } from "react";
import { useRouter } from "next/navigation";
import { ChatMessageNode, useLumoChat } from "../../hooks/useLumoChat";
import { BranchSelector } from "./BranchSelector";

interface LumoChatWorkspaceProps {
  conversationId?: string;
  initialTitle?: string;
  initialMessages?: ChatMessageNode[];
}

const ONBOARD_KEY = "lumo_user_onboard_v3";

const LUMO_MODELS = [
  { id: "lumo-lite", name: "⚡ LUMO Lite", badge: "Fast", desc: "Lightweight & instant everyday replies" },
  { id: "lumo-pro", name: "✦ LUMO Pro", badge: "Balanced", desc: "Smart reasoning, web search & clean code" },
  { id: "lumo-pro-ultra", name: "🚀 LUMO Pro Ultra", badge: "Deep", desc: "Multi-module code & analytical synthesis" },
  { id: "lumo-argon-ultra", name: "🔥 LUMO Argon Ultra", badge: "MAX POWER", desc: "Flagship System-2 Brain • 1,000+ lines & deep research" },
];

const THINKING_LEVELS = [
  { id: "fast", label: "⚡ Fast" },
  { id: "standard", label: "🧠 Standard" },
  { id: "high", label: "🔥 High Thinking" },
];

const STUDIO_MODULES = [
  { id: "chat", label: "💬 Chat Studio", href: "/chat" },
  { id: "search", label: "🌐 Website Search", href: "/workspace?module=search" },
  { id: "code", label: "💻 Code Sandbox", href: "/workspace?module=code" },
  { id: "vision", label: "👁️ Vision & OCR", href: "/workspace?module=vision" },
  { id: "voice", label: "🎙️ Voice Studio", href: "/workspace?module=voice" },
  { id: "library", label: "📚 RAG Library", href: "/workspace?module=library" },
  { id: "memory", label: "🧠 Memory Graph", href: "/workspace?module=memory" },
  { id: "agents", label: "🤖 AI Agents", href: "/workspace?module=agents" },
  { id: "research", label: "🔬 Research Lab", href: "/workspace?module=research" },
  { id: "api", label: "🔑 Developer API", href: "/workspace?module=api" },
];

const CHIPS = [
  "Write 1000 lines of Python code for an E-Commerce backend",
  "Which country is most popular in the world?",
  "Explain Quantum Computing in 10 simple lines",
  "25% of 480 + (256 * 16) kitna hota hai?",
];

function renderOrange(text: string): React.ReactNode {
  if (!text) return null;
  return text.split(/(```[\s\S]*?```)/g).map((blk, i) => {
    if (blk.startsWith("```") && blk.endsWith("```")) {
      const lines = blk.slice(3, -3).trim().split("\n");
      const hasLang = /^[a-zA-Z0-9_+-]+$/.test(lines[0] || "");
      const code = hasLang ? lines.slice(1).join("\n") : lines.join("\n");
      const cnt = code.split("\n").length;
      return (
        <div key={i} style={{ margin: "10px 0", borderRadius: 12, border: "1px solid rgba(251, 146, 60, 0.4)", background: "#080605", overflow: "hidden" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "6px 12px", background: "#1C1410", borderBottom: "1px solid rgba(251, 146, 60, 0.3)", fontSize: "0.75rem", color: "#FDBA74", fontFamily: "monospace" }}>
            <span>{hasLang ? lines[0]?.toUpperCase() : "CODE"} • {cnt} lines</span>
            <button type="button" onClick={() => navigator.clipboard?.writeText(code)} style={{ background: "#F97316", color: "#FFFFFF", border: "none", borderRadius: 6, padding: "2px 9px", fontSize: "0.72rem", fontWeight: 700 }}>⧉ Copy ({cnt} lines)</button>
          </div>
          <pre style={{ margin: 0, padding: 12, fontSize: "0.8rem", lineHeight: 1.55, color: "#FED7AA", overflowX: "auto", maxHeight: 420 }}><code>{code}</code></pre>
        </div>
      );
    }
    return (
      <div key={i} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        {blk.split("\n").map((ln, j) => {
          const trim = ln.trim();
          if (!trim) return <div key={j} style={{ height: 4 }} />;
          const isH = /^#{1,3}\s+/.test(trim);
          const clean = trim.replace(/^#{1,3}\s+/, "");
          return (
            <div key={j} style={{ fontSize: isH ? "1.02rem" : "0.95rem", fontWeight: isH ? 800 : 400, color: isH ? "#FB923C" : "#FFFFFF", lineHeight: 1.65 }}>
              export const LumoChatWorkspace: React.FC<LumoChatWorkspaceProps> = ({
  conversationId = "00000000-0000-0000-0000-000000000101",
  initialMessages = [],
}) => {
  const router = useRouter();
  const [modelSlug, setModelSlug] = useState("lumo-argon-ultra");
  const [thinkingLevel, setThinkingLevel] = useState("high");
  const [showSheet, setShowSheet] = useState(false);
  const [modSearch, setModSearch] = useState("");
  const [inputPrompt, setInputPrompt] = useState("");
  const [showPlus, setShowPlus] = useState(false);
  const [isRec, setIsRec] = useState(false);
  const [attached, setAttached] = useState<string | null>(null);
  const [imgPreview, setImgPreview] = useState<string | null>(null);
  const [profile, setProfile] = useState<{ name: string; age: string } | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const { activeBranch, setMessageTree, setActiveLeafId, isStreaming, sendMessage, getSiblings, selectBranchNode, stopGeneration } =
    useLumoChat({ conversationId, initialMessages });

  useEffect(() => {
    if (typeof window === "undefined") return;
    const sync = () => { try { const r = window.localStorage.getItem(ONBOARD_KEY); if (r) { const p = JSON.parse(r); if (p?.name) setProfile(p); } } catch {} };
    sync();
    const onNew = () => { setMessageTree([]); setActiveLeafId(null); };
    const onToggle = () => setShowSheet((p) => !p);
    window.addEventListener("lumo-settings-updated", sync);
    window.addEventListener("lumo-new-chat", onNew);
    window.addEventListener("lumo-toggle-model-sheet", onToggle);
    return () => {
      window.removeEventListener("lumo-settings-updated", sync);
      window.removeEventListener("lumo-new-chat", onNew);
      window.removeEventListener("lumo-toggle-model-sheet", onToggle);
    };
  }, [setMessageTree, setActiveLeafId]);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [activeBranch.length, isStreaming]);

  const handleImage = (f: File) => {
    const r = new FileReader();
    r.onload = () => { setImgPreview(String(r.result || "")); setAttached(`Image: ${f.name}`); };
    r.readAsDataURL(f);
  };

  const sendNow = async (txt: string) => {
    if (!txt.trim() && !attached) return;
    const full = attached ? `${txt.trim()}\n[Attached: ${attached}]` : txt.trim();
    if (typeof window !== "undefined" && txt.trim()) {
      try {
        const prev = JSON.parse(window.localStorage.getItem("lumo_saved_chats_v3") || "[]");
        const item = { id: `c-${Date.now()}`, title: txt.trim().slice(0, 38), updatedAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) };
        window.localStorage.setItem("lumo_saved_chats_v3", JSON.stringify([item, ...prev].slice(0, 20)));
      } catch {}
    }
    setInputPrompt(""); setAttached(null); setImgPreview(null); setShowPlus(false); setShowSheet(false);
    await sendMessage(full, modelSlug);
  };

  const activeModel = LUMO_MODELS.find((m) => m.id === modelSlug) || LUMO_MODELS[3]!;
  const filteredMods = STUDIO_MODULES.filter((m) => m.label.toLowerCase().includes(modSearch.toLowerCase()));

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "calc(100dvh - 86px)", width: "100%", maxWidth: "100vw", overflow: "hidden", background: "radial-gradient(circle at 50% 0%, rgba(249, 115, 22, 0.14), transparent 55%), #0E0A08", color: "#FFFFFF", fontFamily: '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif', position: "relative" }}>
      {/* SINGLE ACTIVE MODEL + THINKING PILL BAR */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "6px 12px", background: "rgba(24, 18, 14, 0.9)", borderBottom: "1px solid rgba(251, 146, 60, 0.22)", flexShrink: 0 }}>
        <button type="button" onClick={() => setShowSheet((p) => !p)} style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "5px 12px", borderRadius: 9999, background: "linear-gradient(135deg, #EA580C, #F97316)", color: "#FFFFFF", border: "1px solid #FDBA74", fontSize: "0.75rem", fontWeight: 800 }}>
          <span>{activeModel.name}</span>
          <span>• Thinking: {thinkingLevel.toUpperCase()} ▾</span>
        </button>
        <span style={{ fontSize: "0.72rem", color: "#FDBA74", fontWeight: 600 }}>🌐 Auto Web Search</span>
      </div>

      {/* GEMINI DOUBLE-SHEET POPOVER */}
      {showSheet && (
        <div style={{ position: "absolute", top: 44, left: 10, right: 10, maxWidth: 460, zIndex: 90, background: "#18120E", border: "1px solid #FB923C", borderRadius: 18, padding: 14, boxShadow: "0 18px 40px rgba(0,0,0,0.85)" }}>
          <div style={{ marginBottom: 10 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
              <span style={{ fontSize: "0.74rem", fontWeight: 800, color: "#FDBA74", textTransform: "uppercase" }}>1. Select LUMO Model</span>
              <button type="button" onClick={() => setShowSheet(false)} style={{ background: "transparent", border: "none", color: "#FFFFFF", fontWeight: 800 }}>✕</button>
            </div>
            <div style={{ display: "grid", gap: 6 }}>
              {LUMO_MODELS.map((m) => {
                const sel = m.id === modelSlug;
                return (
                  <button key={m.id} type="button" onClick={() => setModelSlug(m.id)} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "8px 12px", borderRadius: 12, background: sel ? "rgba(249,115,22,0.28)" : "#120D0A", border: sel ? "1px solid #F97316" : "1px solid rgba(251,146,60,0.18)", color: "#FFFFFF", textAlign: "left" }}>
                    <div>
                      <div style={{ fontSize: "0.82rem", fontWeight: 800 }}>{m.name}</div>
                      <div style={{ fontSize: "0.7rem", color: "#FED7AA" }}>{m.desc}</div>
                    </div>
                    <span style={{ padding: "2px 8px", borderRadius: 9999, background: sel ? "#F97316" : "#261C16", color: "#FFFFFF", fontSize: "0.66rem", fontWeight: 800 }}>{m.badge}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div style={{ marginBottom: 10, paddingTop: 8, borderTop: "1px solid rgba(251,146,60,0.2)" }}>
            <div style={{ fontSize: "0.72rem", fontWeight: 800, color: "#FDBA74", marginBottom: 6, textTransform: "uppercase" }}>2. Thinking Depth</div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 6 }}>
              {THINKING_LEVELS.map((tl) => (
                <button key={tl.id} type="button" onClick={() => setThinkingLevel(tl.id)} style={{ padding: "7px 8px", borderRadius: 10, background: tl.id === thinkingLevel ? "linear-gradient(135deg, #F97316, #FB923C)" : "#120D0A", border: "1px solid rgba(251,146,60,0.35)", color: "#FFFFFF", fontSize: "0.74rem", fontWeight: 800 }}>{tl.label}</button>
              ))}
            </div>
          </div>

          <div style={{ paddingTop: 8, borderTop: "1px solid rgba(251,146,60,0.2)" }}>
            <div style={{ fontSize: "0.72rem", fontWeight: 800, color: "#FDBA74", marginBottom: 6, textTransform: "uppercase" }}>3. Search Module</div>
            <input type="text" value={modSearch} onChange={(e) => setModSearch(e.target.value)} placeholder="🔍 Search module (Search, Code, Vision...)" style={{ width: "100%", padding: "7px 10px", borderRadius: 10, background: "#0E0A08", border: "1px solid rgba(251,146,60,0.35)", color: "#FFFFFF", fontSize: "0.78rem", marginBottom: 8 }} />
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, maxHeight: 100, overflowY: "auto" }}>
              {filteredMods.map((mod) => (
                <button key={mod.id} type="button" onClick={() => { setShowSheet(false); if (mod.id !== "chat") router.push(mod.href); }} style={{ padding: "5px 10px", borderRadius: 9999, background: mod.id === "chat" ? "#F97316" : "#261C16", color: "#FFFFFF", border: "1px solid rgba(251,146,60,0.3)", fontSize: "0.73rem", fontWeight: 700 }}>{mod.label}</button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* CHAT STREAM */}
      <main style={{ flex: 1, overflowY: "auto", overflowX: "hidden", padding: "16px 12px" }}>
        <div style={{ maxWidth: 740, margin: "0 auto", display: "flex", flexDirection: "column", gap: 18 }}>
          {activeBranch.length === 0 && !isStreaming && (
            <div style={{ padding: "24px 8px", textAlign: "center" }}>
              <div style={{ width: 50, height: 50, margin: "0 auto 12px", borderRadius: 16, background: "linear-gradient(135deg, #F97316, #FB923C)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1.5rem", color: "#FFFFFF", boxShadow: "0 8px 24px rgba(249, 115, 22, 0.4)" }}>✦</div>
              <h1 style={{ margin: 0, fontSize: "1.5rem", fontWeight: 800, color: "#FFFFFF" }}>Hello{profile?.name ? `, ${profile.name}` : ""}!</h1>
              <p style={{ margin: "6px auto 20px", fontSize: "0.88rem", color: "#FED7AA", maxWidth: 400 }}>Active: <strong>{activeModel.name}</strong> ({thinkingLevel.toUpperCase()} Thinking). How can I help you today?</p>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8, textAlign: "left" }}>
                {CHIPS.map((q) => (
                  <button key={q} type="button" onClick={() => void sendNow(q)} style={{ padding: "12px 14px", borderRadius: 14, background: "#18120E", border: "1px solid rgba(251, 146, 60, 0.32)", color: "#FFFFFF", fontSize: "0.82rem", textAlign: "left" }}>{q}</button>
                ))}
              </div>
            </div>
          )}

          {activeBranch.map((msg) => {
            const isU = msg.role === "user";
            const clean = msg.content.replace(/^\[MODE:[A-Z_:]+\]\s*/, "");
            if (isU) {
              return (
                <div key={msg.id} style={{ display: "flex", justifyContent: "flex-end" }}>
                  <div style={{ maxWidth: "85%", padding: "10px 16px", borderRadius: "20px 20px 4px 20px", background: "linear-gradient(135deg, #EA580C, #F97316)", color: "#FFFFFF", fontSize: "0.94rem", fontWeight: 500, lineHeight: 1.55, wordBreak: "break-word" }}>{clean}</div>
                </div>
              );
            }
            return (
              <div key={msg.id} style={{ display: "flex", flexDirection: "column", gap: 6, padding: "12px 14px", borderRadius: 16, background: "#16110D", border: "1px solid rgba(251, 146, 60, 0.25)" }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <span style={{ fontSize: "0.78rem", fontWeight: 800, color: "#FB923C" }}>{activeModel.name} • Thinking: {thinkingLevel.toUpperCase()}</span>
                  <BranchSelector currentMessage={msg} siblings={getSiblings(msg)} onSelectBranch={selectBranchNode} />
                </div>
                <div style={{ color: "#FFFFFF", fontSize: "0.94rem", lineHeight: 1.65, wordBreak: "break-word" }}>{renderOrange(clean)}</div>
              </div>
            );
          })}

          {isStreaming && (
            <div style={{ display: "flex", alignItems: "center", gap: 12, padding: "12px 16px", borderRadius: 14, background: "rgba(249, 115, 22, 0.14)", border: "1px solid #FB923C" }}>
              <div className="lumo-v3-spinner" style={{ borderColor: "rgba(251, 146, 60, 0.25)", borderTopColor: "#F97316", borderRightColor: "#FDBA74" }} />
              <div style={{ fontSize: "0.84rem", fontWeight: 700, color: "#FDBA74" }}>{activeModel.name} ({thinkingLevel.toUpperCase()} Thinking) is analyzing...</div>
            </div>
          )}
          <div ref={endRef} />
        </div>
      </main>

      {/* COMPOSER BAR */}
      <footer style={{ padding: "8px 10px 12px", background: "#120D0A", borderTop: "1px solid rgba(251, 146, 60, 0.25)", flexShrink: 0 }}>
        <div style={{ maxWidth: 740, margin: "0 auto" }}>
          {(attached || imgPreview) && (
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, marginBottom: 8, padding: "6px 12px", borderRadius: 10, background: "#1C1410", border: "1px solid #F97316", fontSize: "0.78rem", color: "#FDBA74" }}>
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>📎 {attached}</span>
              <button type="button" onClick={() => { setAttached(null); setImgPreview(null); }} style={{ background: "transparent", border: "none", color: "#FFFFFF" }}>✕</button>
            </div>
          )}
          {showPlus && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: 8, marginBottom: 10, padding: 10, borderRadius: 14, background: "#18120E", border: "1px solid #FB923C" }}>
              <button type="button" onClick={() => fileRef.current?.click()} style={{ padding: 10, borderRadius: 10, background: "#261C16", border: "none", color: "#FFFFFF", fontSize: "0.78rem", fontWeight: 700, textAlign: "left" }}>🖼️ Upload / Paste Image</button>
              <button type="button" onClick={() => { setModelSlug("lumo-argon-ultra"); setThinkingLevel("high"); setShowPlus(false); }} style={{ padding: 10, borderRadius: 10, background: "linear-gradient(135deg, #F97316, #FB923C)", border: "none", color: "#FFFFFF", fontSize: "0.78rem", fontWeight: 800, textAlign: "left" }}>🔥 Argon Ultra (1000+ Lines)</button>
            </div>
          )}
          <input ref={fileRef} type="file" accept="image/*,.txt,.md,.py,.js,.json,.csv" onChange={(e) => { const f = e.target.files?.[0]; if (f) { setShowPlus(false); handleImage(f); } }} style={{ display: "none" }} />
          <form onSubmit={(e) => { e.preventDefault(); if (!isStreaming) void sendNow(inputPrompt); }} style={{ display: "flex", alignItems: "center", gap: 6, width: "100%", padding: "4px 6px", borderRadius: 9999, background: "#1C1410", border: "1px solid #FB923C" }}>
            <button type="button" onClick={() => setShowPlus((p) => !p)} style={{ width: 34, height: 34, borderRadius: "50%", background: "#261C16", color: "#FDBA74", border: "none", fontSize: "1.05rem", fontWeight: 800, flexShrink: 0 }}>＋</button>
            <input type="text" value={inputPrompt} onChange={(e) => setInputPrompt(e.target.value)} onPaste={(e) => { const items = e.clipboardData?.items; if (!items) return; for (let i = 0; i < items.length; i++) { if (items[i]?.type.startsWith("image/")) { const f = items[i]?.getAsFile(); if (f) { e.preventDefault(); handleImage(f); break; } } } }} placeholder={`Ask ${activeModel.name}...`} style={{ flex: 1, minWidth: 0, width: "100%", background: "transparent", border: "none", color: "#FFFFFF", fontSize: "0.93rem", padding: "6px 4px", outline: "none" }} />
            <button type="button" onClick={() => { const SR = typeof window !== "undefined" ? (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition : null; if (!SR) return; try { const r = new SR(); r.lang = "en-IN"; setIsRec(true); r.onresult = (ev: any) => { const t = ev.results?.[0]?.[0]?.transcript || ""; if (t) setInputPrompt((p) => (p ? `${p} ${t}` : t)); setIsRec(false); }; r.onerror = () => setIsRec(false); r.onend = () => setIsRec(false); r.start(); } catch { setIsRec(false); } }} style={{ width: 34, height: 34, borderRadius: "50%", background: isRec ? "#DC2626" : "#261C16", color: "#FFFFFF", border: "none", fontSize: "0.9rem", flexShrink: 0 }}>🎙️</button>
            {isStreaming ? (
              <button type="button" onClick={stopGeneration} style={{ width: 36, height: 36, borderRadius: "50%", background: "#DC2626", color: "#FFFFFF", border: "none", fontSize: "0.8rem", fontWeight: 800, flexShrink: 0 }}>■</button>
            ) : (
              <button type="submit" style={{ width: 36, height: 36, borderRadius: "50%", background: "linear-gradient(135deg, #F97316, #FB923C)", color: "#FFFFFF", border: "none", fontSize: "0.92rem", fontWeight: 800, flexShrink: 0 }}>➤</button>
            )}
          </form>
        </div>
      </footer>
    </div>
  );
};

export default LumoChatWorkspace;
