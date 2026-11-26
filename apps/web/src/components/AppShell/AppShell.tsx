"use client";

import React, { useState, useEffect, useMemo, useCallback } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import type { ThemeMode } from "@lumo/types";
import { useAuth } from "@/context/AuthContext";
import { useTheme } from "@/context/ThemeContext";
import styles from "./AppShell.module.css";

const ONBOARD_KEY = "lumo_user_onboard_v3";
const CHAT_HISTORY_KEY = "lumo_saved_chats_v3";
const SETTINGS_KEY = "lumo_app_settings_v3";
const PWA_DISMISS_KEY = "lumo_pwa_banner_dismissed_v1";

interface SavedChatItem {
  id: string;
  title: string;
  updatedAt: string;
}

const ALL_STUDIOS = [
  { label: "LUMO Chat Studio", icon: "💬", href: "/chat", moduleKey: "chat" },
  { label: "LUMO Search (Live Web)", icon: "🔍", href: "/workspace?module=search", moduleKey: "search" },
  { label: "LUMO Code Sandbox", icon: "💻", href: "/workspace?module=code", moduleKey: "code" },
  { label: "LUMO Vision & OCR", icon: "👁️", href: "/workspace?module=vision", moduleKey: "vision" },
  { label: "LUMO Voice & Speech", icon: "🎙️", href: "/workspace?module=voice", moduleKey: "voice" },
  { label: "LUMO RAG Library", icon: "📚", href: "/workspace?module=library", moduleKey: "library" },
  { label: "LUMO Memory & Graph", icon: "🧠", href: "/workspace?module=memory", moduleKey: "memory" },
  { label: "LUMO ReAct Agents", icon: "🤖", href: "/workspace?module=agents", moduleKey: "agents" },
  { label: "Model Research Lab", icon: "🔬", href: "/workspace?module=research", moduleKey: "research" },
  { label: "Developer API (/v1/*)", icon: "🔑", href: "/workspace?module=api", moduleKey: "api" },
  { label: "Billing & Plans", icon: "💳", href: "/workspace?module=billing", moduleKey: "billing" },
  { label: "Admin Console", icon: "🛡️", href: "/workspace?module=admin", moduleKey: "admin" },
];

export const AppShell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const pathname = usePathname();
  const router = useRouter();
  const [activeModule, setActiveModule] = useState("");

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [showDownload, setShowDownload] = useState(false);
  const [deferredPrompt, setDeferredPrompt] = useState<any>(null);
  const [drawerSearch, setDrawerSearch] = useState("");

  const { user, logout } = useAuth();
  const { theme, resolvedTheme, setTheme, cycleTheme } = useTheme();

  const [savedChats, setSavedChats] = useState<SavedChatItem[]>([
    { id: "conv-1", title: "Active LUMO Session", updatedAt: "Now" },
  ]);
  const [userName, setUserName] = useState("Explorer");
  const [userAge, setUserAge] = useState("21");
  const [defaultModel, setDefaultModel] = useState("lumo-pro");
  const [toast, setToast] = useState<string | null>(null);

  const isImmersive = pathname?.startsWith("/chat") || pathname?.startsWith("/workspace");

  // Safely resolve display name from LumoUser without assuming a single field name
  const resolvedUserRecord = user as Record<string, unknown> | null;
  const authDisplayName =
    (typeof resolvedUserRecord?.display_name === "string" && resolvedUserRecord.display_name) ||
    (typeof resolvedUserRecord?.full_name === "string" && resolvedUserRecord.full_name) ||
    (typeof resolvedUserRecord?.name === "string" && resolvedUserRecord.name) ||
    (typeof resolvedUserRecord?.email === "string" &&
      resolvedUserRecord.email.split("@")[0]) ||
    "";
  const displayUserName = authDisplayName || userName;

  // Read ?module= query param safely on client without requiring a Suspense boundary
  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    setActiveModule(params.get("module") || "");
  }, [pathname, sidebarOpen]);

  // Capture PWA install prompt & restore banner visibility preference
  useEffect(() => {
    if (typeof window === "undefined") return;
    const dismissed = window.sessionStorage.getItem(PWA_DISMISS_KEY) === "1";
    const isStandalone =
      window.matchMedia?.("(display-mode: standalone)").matches ||
      (window.navigator as any).standalone === true;
    if (!dismissed && !isStandalone) {
      setShowDownload(true);
    }

    const onBefore = (e: Event) => {
      e.preventDefault();
      setDeferredPrompt(e);
    };
    window.addEventListener("beforeinstallprompt", onBefore);
    return () => window.removeEventListener("beforeinstallprompt", onBefore);
  }, []);

  // Hydrate saved user onboarding, chat history & default model
  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      const ob = window.localStorage.getItem(ONBOARD_KEY);
      if (ob) {
        const p = JSON.parse(ob);
        if (p.name) setUserName(p.name);
        if (p.age) setUserAge(p.age);
      }
      const ch = window.localStorage.getItem(CHAT_HISTORY_KEY);
      if (ch) {
        const cp = JSON.parse(ch);
        if (Array.isArray(cp) && cp.length > 0) setSavedChats(cp);
      }
      const st = window.localStorage.getItem(SETTINGS_KEY);
      if (st) {
        const sp = JSON.parse(st);
        if (sp.defaultModel) setDefaultModel(sp.defaultModel);
      }
    } catch {
      // ignore malformed storage
    }
  }, [sidebarOpen, pathname]);

  // Escape key closes drawer cleanly for keyboard accessibility
  useEffect(() => {
    if (!sidebarOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSidebarOpen(false);
        setSettingsOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [sidebarOpen]);

  const handleDismissDownload = () => {
    setShowDownload(false);
    if (typeof window !== "undefined") {
      window.sessionStorage.setItem(PWA_DISMISS_KEY, "1");
    }
  };

  const handleDownloadApp = async () => {
    let e = deferredPrompt || (window as any).__lumoDeferredPrompt;
    if (!e) {
      for (let i = 0; i < 6; i++) {
        await new Promise((r) => setTimeout(r, 120));
        e = (window as any).__lumoDeferredPrompt;
        if (e) break;
      }
    }
    if (e) {
      try {
        await e.prompt();
        return;
      } catch {
        // fallback alert below
      }
    }
    if (window.location.hostname.includes("-projects.vercel.app")) {
      window.location.href = "https://lumochat-theta.vercel.app/chat";
      return;
    }
    window.alert(
      "Install LUMO AI: Open your browser menu (⋮) and choose 'Add to Home screen' or 'Install app'."
    );
  };

  const startNewChat = useCallback(() => {
    const entry: SavedChatItem = {
      id: `chat-${Date.now()}`,
      title: `Chat ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`,
      updatedAt: "Now",
    };
    const next = [entry, ...savedChats.slice(0, 19)];
    setSavedChats(next);
    if (typeof window !== "undefined") {
      window.localStorage.setItem(CHAT_HISTORY_KEY, JSON.stringify(next));
      window.dispatchEvent(new CustomEvent("lumo-new-chat", { detail: entry }));
    }
    setSidebarOpen(false);
    router.push("/chat");
  }, [savedChats, router]);

  const filteredChats = useMemo(() => {
    const q = drawerSearch.trim().toLowerCase();
    if (!q) return savedChats;
    return savedChats.filter((c) => c.title.toLowerCase().includes(q));
  }, [savedChats, drawerSearch]);

  const filteredStudios = useMemo(() => {
    const q = drawerSearch.trim().toLowerCase();
    if (!q) return ALL_STUDIOS;
    return ALL_STUDIOS.filter((s) => s.label.toLowerCase().includes(q));
  }, [drawerSearch]);

  const themeIcon = theme === "system" ? "💻" : resolvedTheme === "dark" ? "🌙" : "☀️";
  const themeLabel =
    theme === "system" ? "System" : resolvedTheme === "dark" ? "Dark" : "Light";

  return (
    <div
      className={styles.shellWrapper}
      style={{
        background: "var(--lumo-bg-canvas)",
        color: "var(--lumo-text-primary)",
        minHeight: "100dvh",
      }}
    >
      {/* Keyboard Skip Link */}
      <a href="#lumo-main-content" className="lumo-skip-link">
        Skip to main content
      </a>

      {/* PWA Install Top Banner (LUMO Blue Identity) */}
      {showDownload && (
        <div
          style={{
            background: "linear-gradient(90deg, #1d4ed8, #2563eb, #3b82f6)",
            color: "#ffffff",
            padding: "6px 14px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            fontSize: "0.78rem",
            fontWeight: 600,
            zIndex: 110,
          }}
        >
          <span className="truncate">📲 Install LUMO AI as an app for faster access</span>
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
            <button
              type="button"
              onClick={() => void handleDownloadApp()}
              style={{
                background: "#ffffff",
                color: "#1d4ed8",
                border: "none",
                borderRadius: 9999,
                padding: "3px 11px",
                fontSize: "0.74rem",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              Install
            </button>
            <button
              type="button"
              aria-label="Dismiss install banner"
              onClick={handleDismissDownload}
              style={{
                background: "rgba(255,255,255,0.18)",
                color: "#ffffff",
                border: "none",
                borderRadius: "50%",
                width: 22,
                height: 22,
                fontSize: "0.72rem",
                cursor: "pointer",
              }}
            >
              ✕
            </button>
          </div>
        </div>
      )}

      {/* STICKY TOP NAVIGATION HEADER */}
      <header
        style={{
          position: "sticky",
          top: 0,
          zIndex: 100,
          width: "100%",
          background: "var(--lumo-bg-surface)",
          borderBottom: "1px solid var(--lumo-border-subtle)",
          boxShadow: "var(--lumo-shadow-sm)",
        }}
      >
        <div
          style={{
            maxWidth: 1320,
            width: "100%",
            margin: "0 auto",
            padding: "8px 14px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
          }}
        >
          {/* Left: Drawer Toggle + Brand + Models Trigger */}
          <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0 }}>
            <button
              type="button"
              aria-label="Open navigation menu"
              aria-expanded={sidebarOpen}
              onClick={() => {
                setSidebarOpen((p) => !p);
                setSettingsOpen(false);
              }}
              style={{
                display: "inline-flex",
                flexDirection: "column",
                justifyContent: "center",
                gap: 4,
                width: 36,
                height: 36,
                padding: 8,
                borderRadius: 10,
                border: "1px solid var(--lumo-border-strong)",
                background: "var(--lumo-bg-elevated)",
                cursor: "pointer",
                flexShrink: 0,
              }}
            >
              <span style={{ width: "100%", height: 2, background: "var(--lumo-text-primary)", borderRadius: 2 }} />
              <span style={{ width: "100%", height: 2, background: "var(--lumo-text-primary)", borderRadius: 2 }} />
              <span style={{ width: "100%", height: 2, background: "var(--lumo-text-primary)", borderRadius: 2 }} />
            </button>

            <Link
              href="/chat"
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                fontWeight: 800,
                fontSize: "1.05rem",
                color: "var(--lumo-text-primary)",
                letterSpacing: "-0.02em",
                flexShrink: 0,
              }}
            >
              <span
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: 8,
                  background: "linear-gradient(135deg, #2563eb, #3b82f6)",
                  display: "inline-flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: "0.9rem",
                  color: "#ffffff",
                  boxShadow: "0 2px 8px var(--lumo-primary-glow)",
                }}
              >
                ✦
              </span>
              <span>LUMO AI</span>
            </Link>

            <button
              type="button"
              onClick={() => {
                if (!pathname?.startsWith("/chat")) router.push("/chat");
                if (typeof window !== "undefined") {
                  window.dispatchEvent(new Event("lumo-toggle-model-sheet"));
                }
              }}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 5,
                padding: "5px 12px",
                borderRadius: 9999,
                background: "var(--lumo-primary-soft)",
                border: "1px solid var(--lumo-primary-border)",
                color: "var(--lumo-primary)",
                fontSize: "0.78rem",
                fontWeight: 700,
                whiteSpace: "nowrap",
                cursor: "pointer",
              }}
            >
              Models &amp; Studios ▾
            </button>
          </div>

          {/* Right: Theme Switcher + New Chat */}
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
            <button
              type="button"
              onClick={cycleTheme}
              title={`Theme: ${themeLabel} (click to switch Light / Dark / System)`}
              aria-label={`Switch theme, current mode is ${themeLabel}`}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 5,
                padding: "6px 11px",
                borderRadius: 9999,
                background: "var(--lumo-bg-elevated)",
                color: "var(--lumo-text-secondary)",
                border: "1px solid var(--lumo-border-subtle)",
                fontSize: "0.76rem",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              <span>{themeIcon}</span>
              <span>{themeLabel}</span>
            </button>

            <button
              type="button"
              onClick={startNewChat}
              style={{
                padding: "6px 14px",
                borderRadius: 9999,
                background: "var(--lumo-primary)",
                color: "#ffffff",
                border: "none",
                fontSize: "0.78rem",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              ＋ New Chat
            </button>
          </div>
        </div>
      </header>

      {/* SLIDE-OVER NAVIGATION & SETTINGS DRAWER */}
      {sidebarOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="LUMO navigation drawer"
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 999,
            display: "flex",
            background: "var(--lumo-bg-overlay)",
            backdropFilter: "blur(3px)",
          }}
          onClick={() => setSidebarOpen(false)}
        >
          <aside
            style={{
              width: 326,
              maxWidth: "88vw",
              height: "100dvh",
              background: "var(--lumo-bg-surface)",
              borderRight: "1px solid var(--lumo-border-subtle)",
              boxShadow: "var(--lumo-shadow-lg)",
              display: "flex",
              flexDirection: "column",
              justifyContent: "space-between",
            }}
            onClick={(e) => e.stopPropagation()}
          >
            {/* Drawer Header */}
            <div
              style={{
                padding: "13px 16px",
                borderBottom: "1px solid var(--lumo-border-subtle)",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                <span style={{ color: "var(--lumo-primary)", fontWeight: 800 }}>✦ LUMO</span>
                <span
                  className="truncate"
                  style={{ fontSize: "0.8rem", color: "var(--lumo-text-muted)", fontWeight: 600 }}
                >
                  • {displayUserName}
                </span>
              </div>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setSidebarOpen(false)}
                style={{
                  background: "var(--lumo-bg-elevated)",
                  border: "1px solid var(--lumo-border-subtle)",
                  color: "var(--lumo-text-primary)",
                  borderRadius: 8,
                  padding: "4px 9px",
                  cursor: "pointer",
                }}
              >
                ✕
              </button>
            </div>

            {/* Drawer Body */}
            <div style={{ flex: 1, overflowY: "auto", padding: "14px 16px" }}>
              {!settingsOpen ? (
                <div className="space-y-4">
                  <button
                    type="button"
                    onClick={startNewChat}
                    style={{
                      width: "100%",
                      padding: "10px 14px",
                      borderRadius: 10,
                      background: "var(--lumo-primary)",
                      color: "#ffffff",
                      border: "none",
                      fontWeight: 700,
                      fontSize: "0.85rem",
                      cursor: "pointer",
                    }}
                  >
                    ＋ Start New Chat
                  </button>

                  <input
                    type="search"
                    value={drawerSearch}
                    onChange={(e) => setDrawerSearch(e.target.value)}
                    placeholder="Search chats or studios..."
                    style={{
                      width: "100%",
                      padding: "8px 11px",
                      fontSize: "0.82rem",
                      background: "var(--lumo-bg-elevated)",
                    }}
                  />

                  {/* Recent Chat History */}
                  <div>
                    <div
                      style={{
                        fontSize: "0.72rem",
                        fontWeight: 700,
                        color: "var(--lumo-text-muted)",
                        marginBottom: 6,
                        letterSpacing: "0.04em",
                        textTransform: "uppercase",
                      }}
                    >
                      Recent Chats ({filteredChats.length})
                    </div>
                    <div className="space-y-1.5">
                      {filteredChats.map((c) => (
                        <button
                          key={c.id}
                          type="button"
                          onClick={() => {
                            setSidebarOpen(false);
                            router.push("/chat");
                          }}
                          style={{
                            width: "100%",
                            padding: "8px 10px",
                            borderRadius: 10,
                            background: "var(--lumo-bg-elevated)",
                            border: "1px solid var(--lumo-border-subtle)",
                            color: "var(--lumo-text-primary)",
                            fontSize: "0.8rem",
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            textAlign: "left",
                            cursor: "pointer",
                          }}
                        >
                          <span className="truncate">💬 {c.title}</span>
                          <span
                            style={{
                              fontSize: "0.7rem",
                              color: "var(--lumo-text-muted)",
                              marginLeft: 8,
                              flexShrink: 0,
                            }}
                          >
                            {c.updatedAt}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* All 12 LUMO Studios */}
                  <div>
                    <div
                      style={{
                        fontSize: "0.72rem",
                        fontWeight: 700,
                        color: "var(--lumo-text-muted)",
                        marginBottom: 6,
                        letterSpacing: "0.04em",
                        textTransform: "uppercase",
                      }}
                    >
                      LUMO Studios
                    </div>
                    <div className="space-y-1">
                      {filteredStudios.map((s) => {
                        const isActive =
                          (s.moduleKey === "chat" && pathname?.startsWith("/chat")) ||
                          (pathname?.startsWith("/workspace") && activeModule === s.moduleKey);
                        return (
                          <Link
                            key={s.href}
                            href={s.href}
                            aria-current={isActive ? "page" : undefined}
                            onClick={() => setSidebarOpen(false)}
                            style={{
                              display: "flex",
                              alignItems: "center",
                              gap: 8,
                              padding: "8px 10px",
                              borderRadius: 9,
                              fontSize: "0.82rem",
                              fontWeight: isActive ? 700 : 500,
                              background: isActive ? "var(--lumo-primary-soft)" : "transparent",
                              color: isActive ? "var(--lumo-primary)" : "var(--lumo-text-primary)",
                            }}
                          >
                            <span>{s.icon}</span>
                            <span>{s.label}</span>
                          </Link>
                        );
                      })}
                    </div>
                  </div>

                  {/* Account Links */}
                  <div
                    className="grid grid-cols-2 gap-2 pt-2"
                    style={{ borderTop: "1px solid var(--lumo-border-subtle)" }}
                  >
                    <Link
                      href="/profile"
                      onClick={() => setSidebarOpen(false)}
                      style={accountLinkStyle}
                    >
                      👤 Profile
                    </Link>
                    <Link
                      href="/settings"
                      onClick={() => setSidebarOpen(false)}
                      style={accountLinkStyle}
                    >
                      ⚙️ Settings
                    </Link>
                    <Link
                      href="/login"
                      onClick={() => setSidebarOpen(false)}
                      style={accountLinkStyle}
                    >
                      🔐 Sign In
                    </Link>
                    <Link
                      href="/register"
                      onClick={() => setSidebarOpen(false)}
                      style={accountLinkStyle}
                    >
                      ✨ Register
                    </Link>
                  </div>
                </div>
              ) : (
                /* Quick Settings & Theme Panel */
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    window.localStorage.setItem(
                      ONBOARD_KEY,
                      JSON.stringify({
                        name: userName.trim() || "Explorer",
                        age: userAge.trim() || "21",
                      })
                    );
                    window.localStorage.setItem(SETTINGS_KEY, JSON.stringify({ defaultModel }));
                    window.localStorage.setItem("lumo_selected_model", defaultModel);
                    window.dispatchEvent(new Event("lumo-settings-updated"));
                    setToast("Settings saved");
                    setTimeout(() => setToast(null), 2000);
                  }}
                  className="space-y-4"
                >
                  <div className="flex items-center justify-between">
                    <span style={{ fontSize: "0.92rem", fontWeight: 700, color: "var(--lumo-primary)" }}>
                      Quick Settings
                    </span>
                    <button
                      type="button"
                      onClick={() => setSettingsOpen(false)}
                      style={{
                        padding: "4px 10px",
                        borderRadius: 8,
                        background: "var(--lumo-bg-elevated)",
                        color: "var(--lumo-text-secondary)",
                        border: "1px solid var(--lumo-border-subtle)",
                        fontSize: "0.76rem",
                        cursor: "pointer",
                      }}
                    >
                      ← Back
                    </button>
                  </div>

                  {toast && (
                    <div
                      style={{
                        padding: "8px 10px",
                        borderRadius: 8,
                        background: "var(--lumo-success-soft)",
                        color: "var(--lumo-success)",
                        fontSize: "0.8rem",
                        fontWeight: 600,
                      }}
                    >
                      ✓ {toast}
                    </div>
                  )}

                  {/* 3-Way Appearance Control */}
                  <div>
                    <label style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--lumo-text-secondary)" }}>
                      Appearance
                    </label>
                    <div className="grid grid-cols-3 gap-2 mt-1">
                      {(["light", "dark", "system"] as ThemeMode[]).map((mode) => {
                        const active = theme === mode;
                        return (
                          <button
                            key={mode}
                            type="button"
                            onClick={() => setTheme(mode)}
                            style={{
                              padding: "7px 6px",
                              borderRadius: 8,
                              border: `1px solid ${active ? "var(--lumo-primary)" : "var(--lumo-border-subtle)"}`,
                              background: active ? "var(--lumo-primary-soft)" : "var(--lumo-bg-elevated)",
                              color: active ? "var(--lumo-primary)" : "var(--lumo-text-secondary)",
                              fontSize: "0.76rem",
                              fontWeight: 700,
                              textTransform: "capitalize",
                              cursor: "pointer",
                            }}
                          >
                            {mode === "light" ? "☀️ " : mode === "dark" ? "🌙 " : "💻 "}
                            {mode}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div>
                    <label style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--lumo-text-secondary)" }}>
                      Display Name
                    </label>
                    <input
                      type="text"
                      value={userName}
                      onChange={(e) => setUserName(e.target.value)}
                      className="mt-1 w-full px-3 py-2 text-sm"
                    />
                  </div>

                  <div>
                    <label style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--lumo-text-secondary)" }}>
                      Default Model
                    </label>
                    <select
                      value={defaultModel}
                      onChange={(e) => setDefaultModel(e.target.value)}
                      className="mt-1 w-full px-3 py-2 text-sm"
                    >
                      <option value="lumo-lite">LUMO Lite (Fast)</option>
                      <option value="lumo-pro">LUMO Pro (Recommended)</option>
                      <option value="lumo-pro-ultra">LUMO Pro Ultra (Deep)</option>
                      <option value="lumo-argon-ultra">Argon Ultra (Flagship)</option>
                    </select>
                  </div>

                  <button
                    type="submit"
                    style={{
                      width: "100%",
                      padding: "9px 14px",
                      borderRadius: 10,
                      background: "var(--lumo-primary)",
                      color: "#ffffff",
                      border: "none",
                      fontWeight: 700,
                      fontSize: "0.84rem",
                      cursor: "pointer",
                    }}
                  >
                    Save Preferences
                  </button>
                </form>
              )}
            </div>

            {/* Drawer Footer */}
            <div
              style={{
                padding: "12px 16px",
                borderTop: "1px solid var(--lumo-border-subtle)",
                background: "var(--lumo-bg-canvas)",
                display: "flex",
                alignItems: "center",
                gap: 8,
              }}
            >
              <button
                type="button"
                onClick={() => setSettingsOpen((p) => !p)}
                style={{
                  flex: 1,
                  padding: "9px 12px",
                  borderRadius: 10,
                  background: "var(--lumo-primary-soft)",
                  color: "var(--lumo-primary)",
                  border: "1px solid var(--lumo-primary-border)",
                  fontWeight: 700,
                  fontSize: "0.8rem",
                  cursor: "pointer",
                }}
              >
                ⚙️ {settingsOpen ? "Back to Navigation" : "Quick Settings"}
              </button>
              {user && (
                <button
                  type="button"
                  onClick={() => {
                    void logout();
                    setSidebarOpen(false);
                  }}
                  style={{
                    padding: "9px 12px",
                    borderRadius: 10,
                    background: "var(--lumo-danger-soft)",
                    color: "var(--lumo-danger)",
                    border: "1px solid var(--lumo-danger)",
                    fontSize: "0.78rem",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  Logout
                </button>
              )}
            </div>
          </aside>
        </div>
      )}

      {/* MAIN CONTENT VIEWPORT */}
      <main
        id="lumo-main-content"
        className={isImmersive ? styles.mainContentImmersive : styles.mainContent}
      >
        {children}
      </main>
    </div>
  );
};

const accountLinkStyle: React.CSSProperties = {
  padding: "7px 10px",
  borderRadius: 8,
  background: "var(--lumo-bg-elevated)",
  border: "1px solid var(--lumo-border-subtle)",
  color: "var(--lumo-text-secondary)",
  fontSize: "0.78rem",
  fontWeight: 600,
  textAlign: "center",
};
