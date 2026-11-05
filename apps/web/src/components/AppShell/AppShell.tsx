"use client";
import React, { useState, useEffect } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { Badge } from "@lumo/ui";
import { BrandLogo } from "@/components/BrandLogo/BrandLogo";
import { useSystemHealth } from "@/hooks/useSystemHealth";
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
  { label: "🔬 Model Research Lab (GQA/DPO)", href: "/workspace?module=research" },
  { label: "🔑 Developer API Portal (/v1/*)", href: "/workspace?module=api" },
  { label: "💳 Billing & Razorpay Plans", href: "/workspace?module=billing" },
  { label: "🛡️ Admin Operations Console", href: "/workspace?module=admin" },
];

export const AppShell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const pathname = usePathname();
  const router = useRouter();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const { health } = useSystemHealth();
  const { user, logout } = useAuth();
  const { theme, setTheme } = useTheme();

  const [savedChats, setSavedChats] = useState([{ id: "conv-1", title: "Active LUMO AI Chat", updatedAt: "Now" }]);
  const [userName, setUserName] = useState("Explorer");
  const [userAge, setUserAge] = useState("21");
  const [defaultModel, setDefaultModel] = useState("lumo-ultra-405b");
  const [replyLang, setReplyLang] = useState("Auto-Detect");
  const [memoryOptIn, setMemoryOptIn] = useState(true);
  const [citationsOptIn, setCitationsOptIn] = useState(true);
  const [customPrompt, setCustomPrompt] = useState("");
  const [toast, setToast] = useState<string | null>(null);

  const isImmersive = pathname?.startsWith("/chat") || pathname?.startsWith("/workspace");

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      const ob = window.localStorage.getItem(ONBOARD_KEY);
      if (ob) { const p = JSON.parse(ob); if (p.name) setUserName(p.name); if (p.age) setUserAge(p.age); }
      const st = window.localStorage.getItem(SETTINGS_KEY);
      if (st) {
        const sp = JSON.parse(st);
        if (sp.defaultModel) setDefaultModel(sp.defaultModel);
        if (sp.replyLang) setReplyLang(sp.replyLang);
        if (typeof sp.memoryOptIn === "boolean") setMemoryOptIn(sp.memoryOptIn);
        if (typeof sp.citationsOptIn === "boolean") setCitationsOptIn(sp.citationsOptIn);
        if (sp.customSystemPrompt) setCustomPrompt(sp.customSystemPrompt);
      }
      const ch = window.localStorage.getItem(CHAT_HISTORY_KEY);
      if (ch) { const cp = JSON.parse(ch); if (Array.isArray(cp) && cp.length > 0) setSavedChats(cp); }
    } catch {}
  }, [sidebarOpen, pathname]);

  const saveAllSettings = (e: React.FormEvent) => {
    e.preventDefault();
    if (typeof window !== "undefined") {
      window.localStorage.setItem(ONBOARD_KEY, JSON.stringify({ name: userName.trim() || "Explorer", age: userAge.trim() || "21" }));
      window.localStorage.setItem(SETTINGS_KEY, JSON.stringify({ defaultModel, replyLang, memoryOptIn, citationsOptIn, customSystemPrompt: customPrompt }));
      window.dispatchEvent(new Event("lumo-settings-updated"));
    }
    setToast("✓ Settings Saved!");
    setTimeout(() => setToast(null), 2000);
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
    <div className={styles.shellWrapper}>
      <header className={styles.header}>
        <div className={styles.headerInner}>
          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <button
              type="button"
              onClick={() => { setSidebarOpen((p) => !p); setSettingsOpen(false); }}
              aria-label="Open History and Settings Menu"
              style={{ display: "inline-flex", flexDirection: "column", justifyContent: "center", gap: "4px", width: 38, height: 38, padding: 8, borderRadius: 10, border: "1px solid #14b8a6", background: "rgba(13,148,136,0.18)" }}
            >
              <span style={{ width: "100%", height: 2, background: "#5eead4" }} />
              <span style={{ width: "100%", height: 2, background: "#5eead4" }} />
              <span style={{ width: "100%", height: 2, background: "#5eead4" }} />
            </button>
            <BrandLogo showTagline={false} size="sm" />
          </div>

          <nav className={styles.desktopNav}>
            <Link href="/" className={styles.navLink}>Overview</Link>
            <Link href="/chat" className={styles.navLink}>💬 Chat</Link>
            <Link href="/workspace?module=search" className={styles.navLink}>🔍 Search</Link>
            <Link href="/workspace?module=code" className={styles.navLink}>💻 Code</Link>
            <Link href="/workspace?module=vision" className={styles.navLink}>👁️ Vision</Link>
            <Link href="/workspace?module=research" className={styles.navLink}>🔬 Research</Link>
            <Link href="/workspace?module=billing" className={styles.navLink}>💳 Billing</Link>
            <Link href="/workspace?module=admin" className={styles.navLink}>🛡️ Admin</Link>
          </nav>

          <div className={styles.actionsCluster}>
            <span className={styles.desktopOnlyBadge}>
              <Badge tone={health.overallStatus === "OPERATIONAL" ? "success" : "warning"}>{health.overallStatus}</Badge>
            </span>
            <button type="button" onClick={() => { setSidebarOpen(true); setSettingsOpen(true); }} className="lumo-v3-mod-pill">⚙️ Settings</button>
            <Link href="/chat" className={styles.mobileChatQuickBtn}>💬 Chat</Link>
          </div>
        </div>
      </header>

      {sidebarOpen && (
        <div style={{ position: "fixed", inset: 0, zIndex: 999, display: "flex", background: "rgba(2,6,23,0.75)" }} onClick={() => setSidebarOpen(false)}>
          <aside style={{ width: 320, maxWidth: "88vw", height: "100dvh", background: "#090d16", borderRight: "1px solid #1e293b", display: "flex", flexDirection: "column", justifyContent: "space-between" }} onClick={(e) => e.stopPropagation()}>
            <div style={{ padding: "12px 14px", borderBottom: "1px solid #1e293b", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span style={{ fontWeight: 800, color: "#14b8a6" }}>✦ LUMO AI • {userName} ({userAge}y)</span>
              <button type="button" onClick={() => setSidebarOpen(false)} style={{ background: "#1e293b", border: "none", color: "#fff", borderRadius: 6, padding: "3px 8px" }}>✕</button>
            </div>

            <div style={{ flex: 1, overflowY: "auto", padding: "12px 14px" }}>
              {!settingsOpen ? (
                <div className="space-y-4">
                  <button type="button" onClick={startNewChat} className="lumo-v3-btn-teal" style={{ width: "100%" }}>＋ Start New Chat</button>

                  <div>
                    <div className="text-xs font-bold uppercase text-zinc-400 mb-2">🕒 Recent Chat History ({savedChats.length})</div>
                    <div className="space-y-1.5">
                      {savedChats.map((c) => (
                        <button key={c.id} type="button" onClick={() => { setSidebarOpen(false); router.push("/chat"); }} className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-left text-xs text-zinc-200 flex items-center justify-between">
                          <span className="truncate">💬 {c.title}</span>
                          <span className="text-[10px] text-zinc-500">{c.updatedAt}</span>
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="text-xs font-bold uppercase text-zinc-400 mb-2">🚀 All 12 Repo Studios &amp; Pages</div>
                    <div className="space-y-1">
                      {ALL_STUDIOS.map((s) => (
                        <Link key={s.href} href={s.href} onClick={() => setSidebarOpen(false)} className="block rounded-lg px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-900">
                          {s.label}
                        </Link>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-1.5 pt-2 border-t border-zinc-800">
                    <Link href="/profile" onClick={() => setSidebarOpen(false)} className="lumo-v3-task-pill">👤 My Profile</Link>
                    <Link href="/settings" onClick={() => setSidebarOpen(false)} className="lumo-v3-task-pill">⚙️ Full Settings</Link>
                    <Link href="/login" onClick={() => setSidebarOpen(false)} className="lumo-v3-task-pill">🔐 Sign In</Link>
                    <Link href="/register" onClick={() => setSidebarOpen(false)} className="lumo-v3-task-pill">✨ Register</Link>
                  </div>
                </div>
              ) : (
                <form onSubmit={saveAllSettings} className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-bold text-emerald-400">⚙️ Complete Settings</span>
                    <button type="button" onClick={() => setSettingsOpen(false)} className="lumo-v3-task-pill lumo-v3-task-pill-active">← History</button>
                  </div>
                  {toast && <div className="rounded border border-emerald-800 bg-emerald-950/40 p-2 text-xs text-emerald-300">{toast}</div>}
                  <div>
                    <label className="text-xs text-zinc-400">Your Name</label>
                    <input type="text" value={userName} onChange={(e) => setUserName(e.target.value)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white" />
                  </div>
                  <div>
                    <label className="text-xs text-zinc-400">Your Age</label>
                    <input type="number" value={userAge} onChange={(e) => setUserAge(e.target.value)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white" />
                  </div>
                  <div>
                    <label className="text-xs text-zinc-400">Default Model Tier</label>
                    <select value={defaultModel} onChange={(e) => setDefaultModel(e.target.value)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white">
                      <option value="lumo-ultra-405b">🔥 LUMO Ultra 405B (1000+ Lines)</option>
                      <option value="lumo-70b-pro">🧠 LUMO 70B Pro</option>
                      <option value="lumo-7b-instruct">⚡ LUMO 7B Fast</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-xs text-zinc-400">Reply Language</label>
                    <select value={replyLang} onChange={(e) => setReplyLang(e.target.value)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white">
                      <option value="Auto-Detect">Auto-Detect (User Language)</option>
                      <option value="Hindi / Hinglish">Hindi / Hinglish</option>
                      <option value="English">English</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-xs text-zinc-400">Theme</label>
                    <select value={theme} onChange={(e) => setTheme(e.target.value as any)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-white">
                      <option value="dark">Dark Obsidian-Teal</option>
                      <option value="light">Light Mode</option>
                      <option value="system">System</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-xs text-zinc-400">Custom System Instructions</label>
                    <textarea rows={2} value={customPrompt} onChange={(e) => setCustomPrompt(e.target.value)} className="mt-1 w-full rounded-lg border border-zinc-700 bg-zinc-950 p-2 text-xs text-white" />
                  </div>
                  <label className="flex items-center gap-2 text-xs text-zinc-300">
                    <input type="checkbox" checked={memoryOptIn} onChange={(e) => setMemoryOptIn(e.target.checked)} /> Enable LUMO MEMORY
                  </label>
                  <label className="flex items-center gap-2 text-xs text-zinc-300">
                    <input type="checkbox" checked={citationsOptIn} onChange={(e) => setCitationsOptIn(e.target.checked)} /> Enable Search Citations
                  </label>
                  <button type="submit" className="lumo-v3-btn-teal" style={{ width: "100%" }}>💾 Save All Settings</button>
                  <div className="flex gap-2 pt-2">
                    <Link href="/settings" onClick={() => setSidebarOpen(false)} className="lumo-v3-mod-pill">⚙️ Full Settings Page</Link>
                    <Link href="/profile" onClick={() => setSidebarOpen(false)} className="lumo-v3-mod-pill">👤 Profile Page</Link>
                  </div>
                </form>
              )}
            </div>

            <div style={{ padding: "12px 14px", borderTop: "1px solid #1e293b", background: "#060911", display: "flex", alignItems: "center", gap: 8 }}>
              <button
                type="button"
                onClick={() => setSettingsOpen((p) => !p)}
                className="lumo-v3-btn-teal"
                style={{ flex: 1 }}
              >
                ⚙️ {settingsOpen ? "Back to Chat History" : "Open All Settings"}
              </button>
              {user && (
                <button type="button" onClick={() => { void logout(); setSidebarOpen(false); }} className="rounded-lg bg-red-600 px-3 py-2 text-xs font-bold text-white">Logout</button>
              )}
            </div>
          </aside>
        </div>
      )}

      <main id="lumo-main-content" className={isImmersive ? styles.mainContentImmersive : styles.mainContent}>
        {children}
      </main>
    </div>
  );
};
