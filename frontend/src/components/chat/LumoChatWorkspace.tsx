"use client";
import React, { useState, useEffect, useRef } from "react";
import { useRouter } from "next/navigation";
import { ChatMessageNode, useLumoChat } from "../../hooks/useLumoChat";
import { BranchSelector } from "./BranchSelector";

const MODELS = [
  { id: "lumo-lite", name: "⚡ LUMO Lite", badge: "Fast • 512 Tokens", desc: "Quick concise replies (Limited: 512 Tokens)" },
  { id: "lumo-pro", name: "✦ LUMO Pro", badge: "Balanced • 4K Tokens", desc: "Detailed reasoning, stories & code (4,096 Tokens)" },
  { id: "lumo-pro-ultra", name: "🚀 LUMO Pro Ultra", badge: "Deep • 16K Tokens", desc: "Deep architecture & long stories (16,384 Tokens)" },
  { id: "lumo-argon-ultra", name: "🔥 LUMO Argon Ultra", badge: "MAX POWER • ∞ UNLIMITED TOKENS", desc: "Most Powerful Brain • Unlimited Tokens (4k–14k+ lines)" },
];
const THINKS = ["fast", "standard", "high"];
const MODS = [
  ["chat", "💬 Chat", "/chat"],
  ["search", "🌐 Web Search", "/workspace?module=search"],
  ["code", "💻 Code Sandbox", "/workspace?module=code"],
  ["vision", "👁️ Vision OCR", "/workspace?module=vision"],
  ["voice", "🎙️ Voice Studio", "/workspace?module=voice"],
  ["library", "📚 Library", "/workspace?module=library"],
  ["memory", "🧠 Memory", "/workspace?module=memory"],
  ["agents", "🤖 Agents", "/workspace?module=agents"],
  ["research", "🔬 Research", "/workspace?module=research"],
  ["api", "🔑 API", "/workspace?module=api"],
];
const CHIPS = [
  "Write 1000 lines of Python code for an E-Commerce backend",
  "Which country is most popular in the world?",
  "Explain Quantum Computing in 10 simple lines",
  "25% of 480 + (256 * 16) kitna hota hai?",
];

function renderCodeAndText(text: string): React.ReactNode {
  if (!text) return null;
  return text.split(/(```[\s\S]*?```)/g).map((blk, i) => {
    if (blk.startsWith("```") && blk.endsWith("```")) {
      const lines = blk.slice(3, -3).trim().split("\n");
      const f = (lines[0] || "").trim();
      const hasL = /^[a-zA-Z0-9_+-]+$/.test(f);
      const code = hasL ? lines.slice(1).join("\n") : lines.join("\n");
      const cnt = code.split("\n").length;
      return (
        <div key={i} style={{ margin: "10px 0", borderRadius: 12, border: "1px solid #FB923C", background: "#080604", overflow: "hidden" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "6px 12px", background: "#1C130E", borderBottom: "1px solid rgba(251,146,60,0.35)", fontSize: 12 }}>
            <span style={{ color: "#FDBA74", fontWeight: 800, fontFamily: "monospace" }}>💻 {hasL ? f.toUpperCase() : "CODE"} • {cnt} Lines</span>
            <button type="button" onClick={() => { navigator.clipboard?.writeText(code); window.alert("✓ Copied " + cnt + " lines of code!"); }} style={{ background: "#F97316", color: "#FFF", border: "none", borderRadius: 8, padding: "4px 10px", fontSize: 11, fontWeight: 800, cursor: "pointer" }}>📋 Copy Code ({cnt})</button>
          </div>
          <pre style={{ margin: 0, padding: 12, fontSize: 12, lineHeight: 1.55, color: "#FED7AA", overflowX: "auto", maxHeight: 420 }}><code>{code}</code></pre>
        </div>
      );
    }
    return <div key={i} className="whitespace-pre-wrap text-sm leading-relaxed text-white">{blk.replace(/\*\*/g, "")}</div>;
  });
}

export const LumoChatWorkspace: React.FC<{ conversationId?: string; initialTitle?: string; initialMessages?: ChatMessageNode[] }> = ({
  conversationId = "00000000-0000-0000-0000-000000000101",
  initialMessages = [],
}) => {
  const router = useRouter();
  const [modelSlug, setModelSlug] = useState("lumo-lite");
  const [think, setThink] = useState("fast");
  const [sheet, setSheet] = useState(false);
  const [qMod, setQMod] = useState("");
  const [input, setInput] = useState("");
  const [plus, setPlus] = useState(false);
  const [attached, setAttached] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const { activeBranch, setMessageTree, setActiveLeafId, isStreaming, sendMessage, getSiblings, selectBranchNode, stopGeneration } =
    useLumoChat({ conversationId, initialMessages });

  useEffect(() => {
    const onNew = () => { setMessageTree([]); setActiveLeafId(null); };
    const onToggle = () => setSheet((p) => !p);
    window.addEventListener("lumo-new-chat", onNew);
    window.addEventListener("lumo-toggle-model-sheet", onToggle);
    return () => { window.removeEventListener("lumo-new-chat", onNew); window.removeEventListener("lumo-toggle-model-sheet", onToggle); };
  }, [setMessageTree, setActiveLeafId]);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [activeBranch.length, isStreaming]);

  const sendNow = async (txt: string) => {
    if (!txt.trim() && !attached) return;
    const full = attached ? `${txt.trim()}\n[Attached: ${attached}]` : txt.trim();
    setInput(""); setAttached(null); setPlus(false); setSheet(false);
    await sendMessage(full, modelSlug, think);
  };

  const cur = MODELS.find((m) => m.id === modelSlug) || MODELS[3]!;
  const mods = MODS.filter((m) => m[1]!.toLowerCase().includes(qMod.toLowerCase()));

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "calc(100dvh - 86px)", width: "100%", background: "#0E0A08", color: "#FFF", position: "relative" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "6px 12px", background: "#150F0B", borderBottom: "1px solid #FB923C" }}>
        <button type="button" onClick={() => setSheet((p) => !p)} style={{ padding: "5px 12px", borderRadius: 999, background: "#F97316", color: "#FFF", border: "1px solid #FDBA74", fontSize: 12, fontWeight: 800 }}>
          {cur.name} • Thinking: {think.toUpperCase()} ▾
        </button>
        <span style={{ fontSize: 11, color: "#FDBA74", fontWeight: 700 }}>🌐 Auto Web Search</span>
      </div>

      {sheet && (
        <div style={{ position: "absolute", top: 42, left: 10, right: 10, maxWidth: 420, zIndex: 90, background: "#18110D", border: "1px solid #FB923C", borderRadius: 16, padding: 12 }}>
          <div className="flex justify-between mb-2">
            <span style={{ fontSize: 11, fontWeight: 800, color: "#FDBA74" }}>1. SELECT LUMO MODEL</span>
            <button type="button" onClick={() => setSheet(false)} className="text-white font-bold">✕</button>
          </div>
          <div className="space-y-1.5 mb-2.5">
            {MODELS.map((m) => (
              <button key={m.id} type="button" onClick={() => setModelSlug(m.id)} style={{ width: "100%", display: "flex", justifyContent: "space-between", alignItems: "center", padding: "7px 10px", borderRadius: 10, background: m.id === modelSlug ? "#EA580C" : "#110C09", border: "1px solid #FB923C", color: "#FFF", textAlign: "left" }}>
                <div>
                  <div style={{ fontSize: 13, fontWeight: 800 }}>{m.name}</div>
                  <div style={{ fontSize: 11, color: "#FED7AA" }}>{m.desc}</div>
                </div>
                <span style={{ padding: "2px 7px", borderRadius: 999, background: "#F97316", fontSize: 10, fontWeight: 800 }}>{m.badge}</span>
              </button>
            ))}
          </div>
          <div style={{ fontSize: 11, fontWeight: 800, color: "#FDBA74", marginBottom: 4 }}>2. THINKING DEPTH</div>
          <div className="grid grid-cols-3 gap-1.5 mb-2.5">
            {THINKS.map((t) => (
              <button key={t} type="button" onClick={() => setThink(t)} style={{ padding: 6, borderRadius: 8, background: t === think ? "#F97316" : "#110C09", border: "1px solid #FB923C", color: "#FFF", fontSize: 12, fontWeight: 800 }}>{t.toUpperCase()}</button>
            ))}
          </div>
          <div style={{ fontSize: 11, fontWeight: 800, color: "#FDBA74", marginBottom: 4 }}>3. SEARCH MODULE</div>
          <input type="text" value={qMod} onChange={(e) => setQMod(e.target.value)} placeholder="🔍 Search module..." style={{ width: "100%", padding: "6px 10px", borderRadius: 8, background: "#0E0A08", border: "1px solid #FB923C", color: "#FFF", fontSize: 12, marginBottom: 6 }} />
          <div className="flex flex-wrap gap-1.5">
            {mods.map((m) => (
              <button key={m[0]} type="button" onClick={() => { setSheet(false); if (m[0] !== "chat") router.push(m[2]!); }} style={{ padding: "4px 9px", borderRadius: 999, background: "#261B14", border: "1px solid #FB923C", color: "#FFF", fontSize: 11, fontWeight: 700 }}>{m[1]}</button>
            ))}
          </div>
        </div>
      )}

      <main style={{ flex: 1, overflowY: "auto", padding: 12 }}>
        <div style={{ maxWidth: 720, margin: "0 auto", display: "flex", flexDirection: "column", gap: 12 }}>
          {activeBranch.length === 0 && !isStreaming && (
            <div style={{ padding: "20px 6px", textAlign: "center" }}>
              <div style={{ width: 46, height: 46, margin: "0 auto 10px", borderRadius: 14, background: "#F97316", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 22, color: "#FFF" }}>✦</div>
              <h1 style={{ margin: 0, fontSize: 22, fontWeight: 800, color: "#FFF" }}>Hello! Welcome to LUMO</h1>
              <p style={{ margin: "4px auto 16px", fontSize: 13, color: "#FED7AA" }}>{cur.name} • Thinking: {think.toUpperCase()}</p>
              <div className="grid grid-cols-1 gap-2 md:grid-cols-2 text-left">
                {CHIPS.map((c) => (
                  <button key={c} type="button" onClick={() => void sendNow(c)} style={{ padding: 11, borderRadius: 12, background: "#18110D", border: "1px solid #FB923C", color: "#FFF", fontSize: 13, textAlign: "left" }}>{c}</button>
                ))}
              </div>
            </div>
          )}

          {activeBranch.map((msg) => (
            <div key={msg.id} className={msg.role === "user" ? "flex justify-end" : ""} onContextMenu={(e) => { e.preventDefault(); const act = window.prompt("Message Action: Type 1 to Edit, 2 to Reply, 3 to Copy, 4 to Share:", "1"); if (act === "1") setInput(msg.content); else if (act === "2") setInput("Replying to: " + msg.content.slice(0, 60) + " — "); else if (act === "3") navigator.clipboard?.writeText(msg.content); else if (act === "4" && (navigator as any).share) (navigator as any).share({ text: msg.content }).catch(()=>{}); }}>
              <div style={{ maxWidth: msg.role === "user" ? "85%" : "100%", padding: "11px 14px", borderRadius: 16, background: msg.role === "user" ? "#F97316" : "#16100C", border: "1px solid #FB923C", color: "#FFF" }}>
                {msg.role !== "user" && (
                  <div className="flex items-center justify-between mb-1">
                    <span style={{ fontSize: 11, fontWeight: 800, color: "#FDBA74" }}>{cur.name} • {think.toUpperCase()}</span>
                    <BranchSelector currentMessage={msg} siblings={getSiblings(msg)} onSelectBranch={selectBranchNode} />
                  </div>
                )}
                <div className="whitespace-pre-wrap text-sm leading-relaxed text-white">{msg.content.replace(/\*\*/g, "")}{isStreaming && msg.role !== "user" && msg.id === activeBranch[activeBranch.length - 1]?.id && <span style={{ display: "inline-block", marginLeft: 8, padding: "2px 8px", borderRadius: 999, background: "#F97316", color: "#FFF", fontSize: 11, fontWeight: 800 }}>✦ Writing... █</span>}</div>
              </div>
            </div>
          ))}

          {isStreaming && (
            <div style={{ display: "flex", alignItems: "center", gap: 10, padding: 12, borderRadius: 12, background: "#1C1410", border: "1px solid #FB923C" }}>
              <div className="lumo-v3-spinner" />
              <span style={{ fontSize: 13, fontWeight: 700, color: "#FDBA74" }}>{cur.name} ({think.toUpperCase()} Thinking) is analyzing...</span>
            </div>
          )}
          <div ref={endRef} />
        </div>
      </main>

      <footer style={{ padding: "8px 10px 12px", background: "#120D0A", borderTop: "1px solid #FB923C" }}>
        <div style={{ maxWidth: 720, margin: "0 auto" }}>
          {attached && (
            <div className="flex justify-between mb-2 px-3 py-1 rounded bg-zinc-900 border border-amber-500 text-xs text-amber-300">
              <span>📎 {attached}</span>
              <button type="button" onClick={() => setAttached(null)} className="text-white">✕</button>
            </div>
          )}
          {plus && (
            <div className="grid grid-cols-2 gap-2 mb-2 p-2 rounded-xl border border-amber-500 bg-zinc-900">
              <button type="button" onClick={() => fileRef.current?.click()} style={{ padding: 8, borderRadius: 8, background: "#261B14", color: "#FFF", border: "none", fontSize: 12, fontWeight: 700 }}>🖼️ Upload / Paste Image</button>
              <button type="button" onClick={() => { setModelSlug("lumo-argon-ultra"); setThink("high"); setPlus(false); }} style={{ padding: 8, borderRadius: 8, background: "#F97316", color: "#FFF", border: "none", fontSize: 12, fontWeight: 800 }}>🔥 Argon Ultra (1000+ Lines)</button>
            </div>
          )}
          <input ref={fileRef} type="file" accept="image/*,.txt,.md,.py,.js,.json,.csv" onChange={(e) => { const f = e.target.files?.[0]; if (f) { setPlus(false); setAttached(`Image: ${f.name}`); } }} className="hidden" />
          <form onSubmit={(e) => { e.preventDefault(); if (!isStreaming) void sendNow(input); }} style={{ display: "flex", alignItems: "center", gap: 6, padding: "4px 6px", borderRadius: 999, background: "#1C1410", border: "1px solid #FB923C" }}>
            <button type="button" onClick={() => setPlus((p) => !p)} style={{ width: 34, height: 34, borderRadius: "50%", background: "#261B14", color: "#FDBA74", border: "none", fontWeight: 800 }}>＋</button>
            <input type="text" value={input} onChange={(e) => setInput(e.target.value)} placeholder={`Ask ${cur.name}...`} style={{ flex: 1, minWidth: 0, width: "100%", background: "transparent", border: "none", color: "#FFF", fontSize: 14, padding: "6px 4px", outline: "none" }} />
            <button type="button" title="Voice Mic" onClick={()=>{const S=(window as any).SpeechRecognition||(window as any).webkitSpeechRecognition;if(!S){window.alert("Use Chrome for Voice Mic");return;}const r=new S();r.lang="en-IN";r.onresult=(e:any)=>{const t=e?.results?.[0]?.[0]?.transcript||"";if(t)setInput(p=>p?p+" "+t:t);};r.start();}} style={{width:34,height:34,borderRadius:"50%",background:"#261B14",color:"#FB923C",border:"1px solid #FB923C",fontSize:14}}>🎙️</button>
            {isStreaming ? (
              <button type="button" onClick={stopGeneration} style={{ width: 36, height: 36, borderRadius: "50%", background: "#DC2626", color: "#FFF", border: "none", fontWeight: 800 }}>■</button>
            ) : (
              <button type="submit" style={{ width: 36, height: 36, borderRadius: "50%", background: "#F97316", color: "#FFF", border: "none", fontWeight: 800 }}>➤</button>
            )}
          </form>
        </div>
      </footer>
    </div>
  );
};

export default LumoChatWorkspace;
