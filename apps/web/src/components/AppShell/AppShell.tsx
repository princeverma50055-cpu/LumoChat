"use client";
import React, { useState, useEffect } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useAuth } from "@/context/AuthContext";
import { useTheme } from "@/context/ThemeContext";
import styles from "./AppShell.module.css";

const ONBOARD_KEY = "lumo_user_onboard_v3";
const CHAT_HISTORY_KEY = "lumo_saved_chats_v3";
const SETTINGS_KEY = "lumo_app_settings_v3";

const ALL_STUDIOS = [
  { label: "💬 LUMO Chat Studio", href: "/chat" },
  { label: "🔍 LUMO Search (Live Web)", href: "/workspace?module=search" },
  { label: "💻 LUMO Code Sandbox", href: "/workspace?module=code" },
  { label: "👁️ LUMO Vision & OCR", href: "/workspace?module=vision" },
  { label: "🎙️ LUMO Voice & Speech", href: "/workspace?module=voice" },
  { label: "📚 LUMO RAG Library", href: "/workspace?module=library" },
  { label: "🧠 LUMO Memory & Graph", href: "/workspace?module=memory" },
  { label: "🤖 LUMO ReAct Agents", href: "/workspace?module=agents" },
  { label: "🔬 Model Research Lab", href: "/workspace?module=research" },
  { label: "🔑 Developer API (/v1/*)", href: "/workspace?module=api" },
  { label: "💳 Billing & Plans", href: "/workspace?module=billing" },
  { label: "🛡️ Admin Console", href: "/workspace?module=admin" },
];

export const AppShell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const pathname = usePathname();
  const router = useRouter();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [showDownload, setShowDownload] = useState(true);
  const [deferredPrompt, setDeferredPrompt] = useState<any>(null);
  const { user, logout } = useAuth();
  const { theme, setTheme } = useTheme();

  const [savedChats, setSavedChats] = useState([{ id: "conv-1", title: "Active LUMO Session", updatedAt: "Now" }]);
  const [userName, setUserName] = useState("Explorer");
  const [userAge, setUserAge] = useState("21");
  const [defaultModel, setDefaultModel] = useState("lumo-argon-ultra");
  const [toast, setToast] = useState<string | null>(null);

  const isImmersive = pathname?.startsWith("/chat") || pathname?.startsWith("/workspace");

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onBefore = (e: Event) => { e.preventDefault(); setDeferredPrompt(e); };
    window.addEventListener("beforeinstallprompt", onBefore);
    return () => window.removeEventListener("beforeinstallprompt", onBefore);
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      const ob = window.localStorage.getItem(ONBOARD_KEY);
      if (ob) { const p = JSON.parse(ob); if (p.name) setUserName(p.name); if (p.age) setUserAge(p.age); }
      const ch = window.localStorage.getItem(CHAT_HISTORY_KEY);
      if (ch) { const cp = JSON.parse(ch); if (Array.isArray(cp) && cp.length > 0) setSavedChats(cp); }
    } catch {}
  }, [sidebarOpen, pathname]);

  const handleDownloadApp = async () => {
    if (deferredPrompt) {
      deferredPrompt.prompt();
      await deferredPrompt.userChoice;
      setDeferredPrompt(null);
      setShowDownload(false);
      return;
    }
    if (typeof window !== "undefined") {
      const appUrl = window.location.origin + "/chat";
      const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LUMO AI App</title><meta http-equiv="refresh" content="0;url=${appUrl}"></head><body style="background:#0E0A08;color:#fff;font-family:sans-serif;display:flex;align-items:center;justify-content:center;height:100vh;margin:0"><a href="${appUrl}" style="color:#FB923C;font-weight:bold;font-size:18px">Launching LUMO AI App...</a></body></html>`;
      const blob = new Blob([html], { type: "text/html" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "LUMO-AI-App.html";
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }
  };

  const startNewChat = () => {
    const entry = { id: `chat-${Date.now()}`, title: `Chat ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`, updatedAt: "Now" };
    const next = [entry, ...savedChats.slice(0, 14)];
    setSavedChats(next);
    if (typeof window !== "undefined") {
      window.localStorage.setItem(CHAT_HISTORY_KEY, JSON.stringify(next));
      window.dispatchEvent(new CustomEvent("lumo-new-chat", { detail: entry }));
    }
    setSidebarOpen(false);
    router.push("/chat");
  };

  return (
    <div className={styles.shellWrapper} style={{ background: "#0E0A08", color: "#FFFFFF" }}>
      {showDownload && (
        <div style={{ background: "linear-gradient(90deg, #EA580C, #F97316, #FB923C)", color: "#FFFFFF", padding: "6px 12px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, fontSize: "0.75rem", fontWeight: 700, zIndex: 110 }}>
          <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>📲 Download LUMO AI App on your phone</span>
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
            <button type="button" onClick={() => void handleDownloadApp()} style={{ background: "#FFFFFF", color: "#EA580C", border: "none", borderRadius: 9999, padding: "3px 10px", fontSize: "0.72rem", fontWeight: 800 }}>⬇ Download</button>
            <button type="button" onClick={() => setShowDownload(false)} style={{ background: "rgba(0,0,0,0.22)", color: "#FFFFFF", border: "none", borderRadius: "50%", width: 22, height: 22, fontSize: "0.7rem" }}>✕</button>
          </div>
        </div>
      )}

      <header style={{ position: "sticky", top: 0, zIndex: 100, width: "100%", background: "#120D0A", borderBottom: "1px solid rgba(251, 146, 60, 0.25)" }}>
        <div style={{ maxWidth: 1280, width: "100%", margin: "0 auto", padding: "8px 12px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
            <button type="button" onClick={() => { setSidebarOpen((p) => !p); setSettingsOpen(false); }} style={{ display: "inline-flex", flexDirection: "column", justifyContent: "center", gap: 4, width: 36, height: 36, padding: 8, borderRadius: 10, border: "1px solid rgba(251, 146, 60, 0.45)", background: "rgba(249, 115, 22, 0.16)", flexShrink: 0 }}>
              <span style={{ width: "100%", height: 2, background: "#FDBA74" }} />
              <span style={{ width: "100%", height: 2, background: "#FDBA74" }} />
              <span style={{ width: "100%", height: 2, background: "#FDBA74" }} />
            </button>
            <Link href="/chat" style={{ display: "inline-flex", alignItems: "center", gap: 6, fontWeight: 900, fontSize: "1.05rem", color: "#FFFFFF", flexShrink: 0 }}>
              <span style={{ width: 26, height: 26, borderRadius: 8, background: "linear-gradient(135deg, #F97316, #FB923C)", display: "inline-flex", alignItems: "center", justifyContent: "center", fontSize: "0.85rem", color: "#FFFFFF" }}>✦</span>
              <span>LUMO</span>
            </Link>
            <button type="button" onClick={() => { if (!pathname?.startsWith("/chat")) router.push("/chat"); if (typeof window !== "undefined") window.dispatchEvent(new Event("lumo-toggle-model-sheet")); }} style={{ display: "inline-flex", alignItems: "center", gap: 5, padding: "5px 11px", borderRadius: 9999, background: "rgba(249, 115, 22, 0.18)", border: "1px solid #FB923C", color: "#FFFFFF", fontSize: "0.74rem", fontWeight: 700, whiteSpace: "nowrap" }}>
              🔥 Models &amp; Modules ▾
            </button>
          </div>
          <button type="button" onClick={startNewChat} style={{ padding: "6px 12px", borderRadius: 9999, background: "linear-gradient(135deg, #F97316, #FB923C)", color: "#FFFFFF", border: "none", fontSize: "0.75rem", fontWeight: 800, flexShrink: 0 }}>＋ New</button>
        </div>
      </header>

      {sidebarOpen && (
        <div style={{ position: "fixed", inset: 0, zIndex: 999, display: "flex", background: "rgba(0,0,0,0.75)" }} onClick={() => setSidebarOpen(false)}>
          <aside style={{ width: 320, maxWidth: "88vw", height: "100dvh", background: "#120D0A", borderRight: "1px solid rgba(251, 146, 60, 0.3)", display: "flex", flexDirection: "column", justifyContent: "space-between" }} onClick={(e) => e.stopPropagation()}>
            <div style={{ padding: "12px 14px", borderBottom: "1px solid rgba(251, 146, 60, 0.25)", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span style={{ fontWeight: 800, color: "#FB923C" }}>✦ LUMO • {userName} ({userAge}y)</span>
              <button type="button" onClick={() => setSidebarOpen(false)} style={{ background: "#261C16", border: "none", color: "#FFFFFF", borderRadius: 6, padding: "3px 8px" }}>✕</button>
            </div>
            <div style={{ flex: 1, overflowY: "auto", padding: "12px 14px" }}>
              {!settingsOpen ? (
                <div className="space-y-4">
                  <button type="button" onClick={startNewChat} style={{ width: "100%", padding: "9px 14px", borderRadius: 9999, background: "linear-gradient(135deg, #F97316, #FB923C)", color: "#FFFFFF", border: "none", fontWeight: 800, fontSize: "0.82rem" }}>＋ Start New Chat</button>
                  <div>
                    <div style={{ fontSize: "0.72rem", fontWeight: 800, color: "#FDBA74", marginBottom: 6, textTransform: "uppercase" }}>🕒 Recent Chat History ({savedChats.length})</div>
                    <div className="space-y-1.5">
                      {savedChats.map((c) => (
                        <button key={c.id} type="button" onClick={() => { setSidebarOpen(false); router.push("/chat"); }} style={{ width: "100%", padding: "8px 10px", borderRadius: 10, background: "#1C1410", border: "1px solid rgba(251, 146, 60, 0.22)", color: "#FFFFFF", fontSize: "0.78rem", display: "flex", alignItems: "center", justifyContent: "space-between", textAlign: "left" }}>
                          <span className="truncate">💬 {c.title}</span>
                          <span style={{ fontSize: "0.66rem", color: "#FDBA74" }}>{c.updatedAt}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: "0.72rem", fontWeight: 800, color: "#FDBA74", marginBottom: 6, textTransform: "uppercase" }}>🚀 All LUMO Studios</div>
                    <div className="space-y-1">
                      {ALL_STUDIOS.map((s) => (
                        <Link key={s.href} href={s.href} onClick={() => setSidebarOpen(false)} style={{ display: "block", padding: "7px 10px", borderRadius: 8, fontSize: "0.8rem", color: "#FFFFFF" }}>{s.label}</Link>
                      ))}
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 pt-2" style={{ borderTop: "1px solid rgba(251,146,60,0.2)" }}>
                    <Link href="/profile" onClick={() => setSidebarOpen(false)} style={{ padding: "6px 10px", borderRadius: 8, background: "#1C1410", color: "#FDBA74", fontSize: "0.75rem", fontWeight: 700 }}>👤 My Profile</Link>
                    <Link href="/settings" onClick={() => setSidebarOpen(false)} style={{ padding: "6px 10px", borderRadius: 8, background: "#1C1410", color: "#FDBA74", fontSize: "0.75rem", fontWeight: 700 }}>⚙️ Full Settings</Link>
                    <Link href="/login" onClick={() => setSidebarOpen(false)} style={{ padding: "6px 10px", borderRadius: 8, background: "#1C1410", color: "#FFFFFF", fontSize: "0.75rem", fontWeight: 700 }}>🔐 Sign In</Link>
                    <Link href="/register" onClick={() => setSidebarOpen(false)} style={{ padding: "6px 10px", borderRadius: 8, background: "#1C1410", color: "#FFFFFF", fontSize: "0.75rem", fontWeight: 700 }}>✨ Register</Link>
                  </div>
                </div>
              ) : (
                <form onSubmit={(e) => { e.preventDefault(); window.localStorage.setItem(ONBOARD_KEY, JSON.stringify({ name: userName.trim() || "Explorer", age: userAge.trim() || "21" })); window.localStorage.setItem(SETTINGS_KEY, JSON.stringify({ defaultModel })); window.dispatchEvent(new Event("lumo-settings-updated")); setToast("✓ Saved!"); setTimeout(() => setToast(null), 2000); }} className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span style={{ fontSize: "0.9rem", fontWeight: 800, color: "#FB923C" }}>⚙️ All LUMO Settings</span>
                    <button type="button" onClick={() => setSettingsOpen(false)} style={{ padding: "4px 10px", borderRadius: 8, background: "#261C16", color: "#FDBA74", border: "none", fontSize: "0.74rem" }}>← Back</button>
                  </div>
                  {toast && <div style={{ padding: "6px 10px", borderRadius: 8, background: "rgba(249,115,22,0.2)", color: "#FDBA74", fontSize: "0.76rem" }}>{toast}</div>}
                  <div><label className="text-xs text-zinc-300">Your Name</label><input type="text" value={userName} onChange={(e) => setUserName(e.target.value)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white" /></div>
                  <div><label className="text-xs text-zinc-300">Your Age</label><input type="number" value={userAge} onChange={(e) => setUserAge(e.target.value)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white" /></div>
                  <div>
                    <label className="text-xs text-zinc-300">Default Model</label>
                    <select value={defaultModel} onChange={(e) => setDefaultModel(e.target.value)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white">
                      <option value="lumo-argon-ultra">🔥 LUMO Argon Ultra</option>
                      <option value="lumo-pro-ultra">🚀 LUMO Pro Ultra</option>
                      <option value="lumo-pro">✦ LUMO Pro</option>
                      <option value="lumo-lite">⚡ LUMO Lite</option>
                    </select>
                  </div>
                  <button type="submit" style={{ width: "100%", padding: "9px 14px", borderRadius: 9999, background: "linear-gradient(135deg, #F97316, #FB923C)", color: "#FFFFFF", border: "none", fontWeight: 800, fontSize: "0.8rem" }}>💾 Save Settings</button>
                </form>
              )}
            </div>
            <div style={{ padding: "12px 14px", borderTop: "1px solid rgba(251, 146, 60, 0.25)", background: "#0B0806", display: "flex", alignItems: "center", gap: 8 }}>
              <button type="button" onClick={() => setSettingsOpen((p) => !p)} style={{ flex: 1, padding: "9px 12px", borderRadius: 10, background: "linear-gradient(135deg, #F97316, #FB923C)", color: "#FFFFFF", border: "none", fontWeight: 800, fontSize: "0.8rem" }}>
                ⚙️ {settingsOpen ? "Back to History" : "Settings & Profile"}
              </button>
              {user && <button type="button" onClick={() => { void logout(); setSidebarOpen(false); }} style={{ padding: "9px 12px", borderRadius: 10, background: "#7F1D1D", color: "#FFFFFF", border: "none", fontSize: "0.75rem", fontWeight: 700 }}>Logout</button>}
            </div>
          </aside>
        </div>
      )}

      <main id="lumo-main-content" className={isImmersive ? styles.mainContentImmersive : styles.mainContent}>{children}</main>
    </div>
  );
};
