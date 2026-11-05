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

const MODULE_OPTIONS = [
  { id: "chat", label: "💬 Chat Studio", href: "/chat" },
  { id: "search", label: "🔍 Web Search", href: "/workspace?module=search" },
  { id: "code", label: "💻 Code Sandbox", href: "/workspace?module=code" },
  { id: "vision", label: "👁️ Vision & OCR", href: "/workspace?module=vision" },
  { id: "voice", label: "🎙️ Voice Studio", href: "/workspace?module=voice" },
  { id: "library", label: "📚 RAG Library", href: "/workspace?module=library" },
  { id: "memory", label: "🧠 Memory Graph", href: "/workspace?module=memory" },
  { id: "agents", label: "🤖 AI Agents", href: "/workspace?module=agents" },
  { id: "research", label: "🔬 Research Lab", href: "/workspace?module=research" },
  { id: "api", label: "🔑 Developer API", href: "/workspace?module=api" },
];

const MODEL_OPTIONS = [
  { id: "lumo-70b-pro", label: "✦ LUMO Pro" },
  { id: "lumo-ultra-405b", label: "🔥 LUMO Ultra (1000+ Lines)" },
  { id: "lumo-7b-instruct", label: "⚡ LUMO Fast" },
  { id: "web-search", label: "🌐 Web Search Mode" },
  { id: "deep-task", label: "🎯 Deep Task Mode" },
];

const CHIPS = [
  "Write 1000 lines of Python code for an E-Commerce backend",
  "Which country is most popular in the world?",
  "Explain Quantum Computing in 10 simple lines",
  "25% of 480 + (256 * 16) kitna hota hai?",
];

function renderClean(text: string): React.ReactNode {
  if (!text) return null;
  return text.split(/(```[\s\S]*?```)/g).map((blk, i) => {
    if (blk.startsWith("```") && blk.endsWith("```")) {
      const lines = blk.slice(3, -3).trim().split("\n");
      const hasLang = /^[a-zA-Z0-9_+-]+$/.test(lines[0] || "");
      const code = hasLang ? lines.slice(1).join("\n") : lines.join("\n");
      const cnt = code.split("\n").length;
      return (
        <div key={i} style={{ margin: "10px 0", borderRadius: 12, border: "1px solid #1e293b", background: "#050811", overflow: "hidden" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "6px 12px", background: "#0f172a", borderBottom: "1px solid #1e293b", fontSize: "0.74rem", color: "#5eead4", fontFamily: "monospace" }}>
            <span>{hasLang ? lines[0]?.toUpperCase() : "CODE"} • {cnt} lines</span>
            <button type="button" onClick={() => navigator.clipboard?.writeText(code)} style={{ background: "#1e293b", color: "#fff", border: "none", borderRadius: 6, padding: "2px 8px", fontSize: "0.72rem" }}>⧉ Copy ({cnt} lines)</button>
          </div>
          <pre style={{ margin: 0, padding: 12, fontSize: "0.8rem", lineHeight: 1.55, color: "#6ee7b7", overflowX: "auto", maxHeight: 420 }}><code>{code}</code></pre>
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
            <div key={j} style={{ fontSize: isH ? "1rem" : "0.94rem", fontWeight: isH ? 700 : 400, color: isH ? "#5eead4" : "#e2e8f0", lineHeight: 1.65 }}>
              {clean.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((p, k) => {
                if (p.startsWith("**") && p.endsWith("**")) return <strong key={k} style={{ fontWeight: 700, color: "#fff" }}>{p.slice(2, -2)}</strong>;
                if (p.startsWith("`") && p.endsWith("`")) return <code key={k} style={{ background: "rgba(20,184,166,0.15)", color: "#5eead4", padding: "1px 6px", borderRadius: 5, fontSize: "0.84rem", fontFamily: "monospace" }}>{p.slice(1, -1)}</code>;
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
  initialMessages = [],
}) => {
  const router = useRouter();
  const [modelSlug, setModelSlug] = useState("lumo-70b-pro");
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
    window.addEventListener("lumo-settings-updated", sync);
    window.addEventListener("lumo-new-chat", onNew);
    return () => { window.removeEventListener("lumo-settings-updated", sync); window.removeEventListener("lumo-new-chat", onNew); };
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
    setInputPrompt(""); setAttached(null); setImgPreview(null); setShowPlus(false);
    await sendMessage(full, modelSlug);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "calc(100dvh - 55px)", width: "100%", maxWidth: "100vw", overflow: "hidden", background: "#090d16", color: "#f1f5f9", fontFamily: '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif' }}>
      {/* SINGLE CLEAN TOGGLE ROW */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, padding: "8px 10px", background: "#0d1320", borderBottom: "1px solid #1e293b", flexShrink: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6, flex: 1, minWidth: 0 }}>
          <select
            aria-label="Switch Module"
            value="chat"
            onChange={(e) => { const t = MODULE_OPTIONS.find((m) => m.id === e.target.value); if (t && t.id !== "chat") router.push(t.href); }}
            style={{ padding: "6px 8px", borderRadius: 9999, fontSize: "0.76rem", fontWeight: 600, background: "#131c2e", color: "#5eead4", border: "1px solid #0d9488", maxWidth: 132 }}
          >
            {MODULE_OPTIONS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>

          <select
            aria-label="Select Model"
            value={modelSlug}
            onChange={(e) => setModelSlug(e.target.value)}
            style={{ padding: "6px 8px", borderRadius: 9999, fontSize: "0.76rem", fontWeight: 600, background: "#131c2e", color: "#e2e8f0", border: "1px solid #334155", flex: 1, maxWidth: 170 }}
          >
            {MODEL_OPTIONS.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
          </select>
        </div>

        <button
          type="button"
          onClick={() => { setMessageTree([]); setActiveLeafId(null); }}
          style={{ padding: "6px 12px", borderRadius: 9999, fontSize: "0.75rem", fontWeight: 700, background: "linear-gradient(135deg, #0d9488, #059669)", color: "#fff", border: "none", flexShrink: 0 }}
        >
          ＋ New
        </button>
      </div>

      {/* CHAT STREAM */}
      <main style={{ flex: 1, overflowY: "auto", overflowX: "hidden", padding: "16px 12px" }}>
        <div style={{ maxWidth: 740, margin: "0 auto", display: "flex", flexDirection: "column", gap: 18 }}>
          {activeBranch.length === 0 && !isStreaming && (
            <div style={{ padding: "28px 8px", textAlign: "center" }}>
              <div style={{ width: 46, height: 46, margin: "0 auto 12px", borderRadius: 15, background: "linear-gradient(135deg, #0d9488, #0284c7)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1.35rem", color: "#fff" }}>✦</div>
              <h1 style={{ margin: 0, fontSize: "1.45rem", fontWeight: 700, color: "#f8fafc" }}>Hello{profile?.name ? `, ${profile.name}` : ""}!</h1>
              <p style={{ margin: "6px auto 20px", fontSize: "0.88rem", color: "#94a3b8", maxWidth: 380 }}>How can I help you today?</p>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8, textAlign: "left" }}>
                {CHIPS.map((q) => (
                  <button key={q} type="button" onClick={() => void sendNow(q)} style={{ padding: "11px 14px", borderRadius: 14, background: "#111827", border: "1px solid #1e293b", color: "#cbd5e1", fontSize: "0.82rem", textAlign: "left" }}>{q}</button>
                ))}
              </div>
            </div>
          )}

          {activeBranch.map((msg) => {
            const isU = msg.role === "user";
            const clean = msg.content.replace(/^\[MODE:[A-Z_]+\]\s*/, "");
            if (isU) {
              return (
                <div key={msg.id} style={{ display: "flex", justifyContent: "flex-end" }}>
                  <div style={{ maxWidth: "84%", padding: "10px 16px", borderRadius: "20px 20px 4px 20px", background: "#1e293b", color: "#f8fafc", fontSize: "0.94rem", lineHeight: 1.55, wordBreak: "break-word" }}>{clean}</div>
                </div>
              );
            }
            return (
              <div key={msg.id} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <span style={{ fontSize: "0.78rem", fontWeight: 700, color: "#5eead4" }}>✦ LUMO</span>
                  <BranchSelector currentMessage={msg} siblings={getSiblings(msg)} onSelectBranch={selectBranchNode} />
                </div>
                <div style={{ color: "#e2e8f0", fontSize: "0.94rem", lineHeight: 1.65, wordBreak: "break-word" }}>{renderClean(clean)}</div>
              </div>
            );
          })}

          {isStreaming && (
            <div className="lumo-v3-ring-box">
              <div className="lumo-v3-spinner" />
              <div style={{ fontSize: "0.84rem", fontWeight: 600, color: "#5eead4" }}>Thinking &amp; analyzing your request...</div>
            </div>
          )}
          <div ref={endRef} />
        </div>
      </main>

      {/* FITTED MOBILE COMPOSER BAR */}
      <footer style={{ padding: "8px 10px 12px", background: "#090d16", borderTop: "1px solid #1e293b", flexShrink: 0 }}>
        <div style={{ maxWidth: 740, margin: "0 auto" }}>
          {(attached || imgPreview) && (
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, marginBottom: 8, padding: "6px 12px", borderRadius: 10, background: "#111827", border: "1px solid #0d9488", fontSize: "0.78rem", color: "#5eead4" }}>
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>📎 {attached}</span>
              <button type="button" onClick={() => { setAttached(null); setImgPreview(null); }} style={{ background: "transparent", border: "none", color: "#fff" }}>✕</button>
            </div>
          )}
          {showPlus && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: 8, marginBottom: 10, padding: 10, borderRadius: 14, background: "#111827", border: "1px solid #1e293b" }}>
              <button type="button" onClick={() => fileRef.current?.click()} style={{ padding: 10, borderRadius: 10, background: "#1e293b", border: "none", color: "#fff", fontSize: "0.78rem", fontWeight: 600, textAlign: "left" }}>🖼️ Upload / Paste Image</button>
              <button type="button" onClick={() => { setModelSlug("lumo-ultra-405b"); setShowPlus(false); }} style={{ padding: 10, borderRadius: 10, background: "#1e293b", border: "none", color: "#5eead4", fontSize: "0.78rem", fontWeight: 600, textAlign: "left" }}>🔥 1000-Line Ultra Mode</button>
            </div>
          )}
          <input ref={fileRef} type="file" accept="image/*,.txt,.md,.py,.js,.json,.csv" onChange={(e) => { const f = e.target.files?.[0]; if (f) { setShowPlus(false); handleImage(f); } }} style={{ display: "none" }} />
          <form onSubmit={(e) => { e.preventDefault(); if (!isStreaming) void sendNow(inputPrompt); }} style={{ display: "flex", alignItems: "center", gap: 6, width: "100%", padding: "4px 6px", borderRadius: 9999, background: "#131c2e", border: "1px solid #26354d" }}>
            <button type="button" onClick={() => setShowPlus((p) => !p)} style={{ width: 34, height: 34, borderRadius: "50%", background: "#1e293b", color: "#fff", border: "none", fontSize: "1.05rem", fontWeight: 700, flexShrink: 0 }}>＋</button>
            <input
              type="text"
              value={inputPrompt}
              onChange={(e) => setInputPrompt(e.target.value)}
              onPaste={(e) => { const items = e.clipboardData?.items; if (!items) return; for (let i = 0; i < items.length; i++) { if (items[i]?.type.startsWith("image/")) { const f = items[i]?.getAsFile(); if (f) { e.preventDefault(); handleImage(f); break; } } } }}
              placeholder="Ask LUMO..."
              style={{ flex: 1, minWidth: 0, width: "100%", background: "transparent", border: "none", color: "#fff", fontSize: "0.92rem", padding: "6px 4px", outline: "none" }}
            />
            <button type="button" onClick={() => { const SR = typeof window !== "undefined" ? (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition : null; if (!SR) return; try { const r = new SR(); r.lang = "en-IN"; setIsRec(true); r.onresult = (ev: any) => { const t = ev.results?.[0]?.[0]?.transcript || ""; if (t) setInputPrompt((p) => (p ? `${p} ${t}` : t)); setIsRec(false); }; r.onerror = () => setIsRec(false); r.onend = () => setIsRec(false); r.start(); } catch { setIsRec(false); } }} style={{ width: 34, height: 34, borderRadius: "50%", background: isRec ? "#dc2626" : "#1e293b", color: "#fff", border: "none", fontSize: "0.9rem", flexShrink: 0 }}>🎙️</button>
            {isStreaming ? (
              <button type="button" onClick={stopGeneration} style={{ width: 36, height: 36, borderRadius: "50%", background: "#dc2626", color: "#fff", border: "none", fontSize: "0.8rem", fontWeight: 700, flexShrink: 0 }}>■</button>
            ) : (
              <button type="submit" style={{ width: 36, height: 36, borderRadius: "50%", background: "linear-gradient(135deg, #0d9488, #059669)", color: "#fff", border: "none", fontSize: "0.9rem", fontWeight: 700, flexShrink: 0 }}>➤</button>
            )}
          </form>
        </div>
      </footer>
    </div>
  );
};

export default LumoChatWorkspace;
