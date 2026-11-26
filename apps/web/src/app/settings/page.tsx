"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import type { ThemeMode } from "@lumo/types";
import { Button, Card } from "@lumo/ui";
import { useAuth } from "@/context/AuthContext";
import { useTheme } from "@/context/ThemeContext";
import styles from "../profile/profile.module.css";

const ONBOARD_KEY = "lumo_user_onboard_v3";
const SETTINGS_KEY = "lumo_app_settings_v3";

type ResponseLengthPref = "short" | "balanced" | "detailed";

export default function SettingsPage() {
  const { user, apiClient, setUserDirect } = useAuth();
  const { theme, setTheme } = useTheme();

  const [userName, setUserName] = useState("Explorer");
  const [userAge, setUserAge] = useState("21");
  const [themePref, setThemePref] = useState<ThemeMode>(theme);
  const [preferredLanguage, setPreferredLanguage] = useState("Auto-Detect");
  const [defaultModelId, setDefaultModelId] = useState("lumo-pro");
  const [responseLength, setResponseLength] = useState<ResponseLengthPref>("balanced");
  const [voiceSpeed, setVoiceSpeed] = useState<number>(1.0);
  const [memoryEnabled, setMemoryEnabled] = useState(true);
  const [citationsEnabled, setCitationsEnabled] = useState(true);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [customSystemPrompt, setCustomSystemPrompt] = useState("");
  const [exportedJson, setExportedJson] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  useEffect(() => {
    setThemePref(theme);
  }, [theme]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      const ob = window.localStorage.getItem(ONBOARD_KEY);
      if (ob) {
        const p = JSON.parse(ob);
        if (p.name) setUserName(p.name);
        if (p.age) setUserAge(p.age);
      }
      const st = window.localStorage.getItem(SETTINGS_KEY);
      if (st) {
        const sp = JSON.parse(st);
        if (sp.defaultModel) setDefaultModelId(sp.defaultModel);
        if (sp.replyLang) setPreferredLanguage(sp.replyLang);
        if (sp.responseLength) setResponseLength(sp.responseLength);
        if (typeof sp.voiceSpeed === "number") setVoiceSpeed(sp.voiceSpeed);
        if (typeof sp.memoryOptIn === "boolean") setMemoryEnabled(sp.memoryOptIn);
        if (typeof sp.citationsOptIn === "boolean") setCitationsEnabled(sp.citationsOptIn);
        if (typeof sp.reducedMotion === "boolean") setReducedMotion(sp.reducedMotion);
        if (sp.customSystemPrompt) setCustomSystemPrompt(sp.customSystemPrompt);
      }
    } catch {
      // Ignore malformed storage
    }
  }, [user]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (typeof window !== "undefined") {
      window.localStorage.setItem(
        ONBOARD_KEY,
        JSON.stringify({ name: userName.trim() || "Explorer", age: userAge.trim() || "21" })
      );
      window.localStorage.setItem(
        SETTINGS_KEY,
        JSON.stringify({
          defaultModel: defaultModelId,
          replyLang: preferredLanguage,
          responseLength,
          voiceSpeed,
          memoryOptIn: memoryEnabled,
          citationsOptIn: citationsEnabled,
          reducedMotion,
          customSystemPrompt,
        })
      );
      window.localStorage.setItem("lumo_selected_model", defaultModelId);
      window.dispatchEvent(new Event("lumo-settings-updated"));
    }

    setTheme(themePref);

    if (user) {
      try {
        const up = await (apiClient as any).updatePreferences({
          theme: themePref,
          preferred_language: preferredLanguage,
          default_model_id: defaultModelId,
          memory_enabled: memoryEnabled,
          search_citations_enabled: citationsEnabled,
          reduced_motion: reducedMotion,
        });
        if (up) setUserDirect(up);
      } catch {
        // Local preferences already persisted cleanly
      }
    }

    setStatusNotice("✓ All LUMO Settings & Preferences saved!");
    setTimeout(() => setStatusNotice(null), 2800);
  };

  const handleExportJson = () => {
    const payload = JSON.stringify(
      {
        platform: "LUMO AI",
        owner: "ProjectX Hub | Prince Verma",
        exported_at: new Date().toISOString(),
        preferences: {
          userName,
          userAge,
          theme: themePref,
          defaultModelId,
          preferredLanguage,
          responseLength,
          voiceSpeed,
          memoryEnabled,
          citationsEnabled,
          reducedMotion,
        },
      },
      null,
      2
    );
    setExportedJson(payload);
  };

  const handleDownloadJson = () => {
    if (!exportedJson) return;
    const blob = new Blob([exportedJson], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "lumo-ai-preferences.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className={styles.pageGrid}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 style={{ margin: 0, fontSize: "1.35rem", fontWeight: 800, color: "var(--lumo-primary)" }}>
          ⚙️ LUMO Settings &amp; Control Center
        </h1>
        <div className="flex gap-2">
          <Link href="/chat" className="lumo-btn-orange">
            💬 Back to Chat
          </Link>
          <Link href="/profile" className="lumo-pill-dark">
            👤 My Profile
          </Link>
        </div>
      </div>

      {statusNotice && (
        <div
          role="status"
          style={{
            padding: "10px 14px",
            borderRadius: 10,
            background: "var(--lumo-success-soft)",
            border: "1px solid var(--lumo-success)",
            color: "var(--lumo-success)",
            fontSize: "0.85rem",
            fontWeight: 600,
          }}
        >
          {statusNotice}
        </div>
      )}

      <Card padding="lg">
        <h2 className={styles.sectionTitle}>Appearance, AI Model &amp; Personalization</h2>
        <form onSubmit={handleSave} className={styles.formGrid}>
          <div className={styles.fieldRow}>
            <label className={styles.label}>Display Name</label>
            <input
              type="text"
              value={userName}
              onChange={(e) => setUserName(e.target.value)}
              className={styles.input}
            />
          </div>

          <div className={styles.fieldRow}>
            <label className={styles.label}>Age</label>
            <input
              type="number"
              value={userAge}
              onChange={(e) => setUserAge(e.target.value)}
              className={styles.input}
            />
          </div>

          <div className={styles.fieldRow}>
            <label className={styles.label}>Theme Preference</label>
            <div className="grid grid-cols-3 gap-2">
              {(["light", "dark", "system"] as ThemeMode[]).map((mode) => {
                const active = themePref === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => {
                      setThemePref(mode);
                      setTheme(mode);
                    }}
                    style={{
                      padding: "8px 10px",
                      borderRadius: 9,
                      border: `1px solid ${active ? "var(--lumo-primary)" : "var(--lumo-border-subtle)"}`,
                      background: active ? "var(--lumo-primary-soft)" : "var(--lumo-bg-elevated)",
                      color: active ? "var(--lumo-primary)" : "var(--lumo-text-secondary)",
                      fontWeight: 700,
                      fontSize: "0.82rem",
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

          <div className={styles.fieldRow}>
            <label className={styles.label}>Default LUMO Model</label>
            <select
              value={defaultModelId}
              onChange={(e) => setDefaultModelId(e.target.value)}
              className={styles.select}
            >
              <option value="lumo-lite">⚡ LUMO Lite — Fast everyday responses (32K)</option>
              <option value="lumo-pro">✦ LUMO Pro — Balanced reasoning &amp; coding (64K)</option>
              <option value="lumo-pro-ultra">🚀 LUMO Pro Ultra — Deep architecture &amp; analysis (128K)</option>
              <option value="lumo-argon-ultra">🔥 Argon Ultra — Flagship maximum precision (128K)</option>
            </select>
          </div>

          <div className={styles.fieldRow}>
            <label className={styles.label}>Adaptive Response Length</label>
            <select
              value={responseLength}
              onChange={(e) => setResponseLength(e.target.value as ResponseLengthPref)}
              className={styles.select}
            >
              <option value="short">Short — Concise, direct answers</option>
              <option value="balanced">Balanced — Default proportional depth</option>
              <option value="detailed">Detailed — Structured headings &amp; examples</option>
            </select>
          </div>

          <div className={styles.fieldRow}>
            <label className={styles.label}>Response Language</label>
            <select
              value={preferredLanguage}
              onChange={(e) => setPreferredLanguage(e.target.value)}
              className={styles.select}
            >
              <option value="Auto-Detect">Auto-Detect (Match prompt language)</option>
              <option value="en">English</option>
              <option value="hi-Latn">Hindi / Hinglish</option>
            </select>
          </div>

          <div className={styles.fieldRow}>
            <label className={styles.label}>Voice Playback Speed</label>
            <select
              value={voiceSpeed}
              onChange={(e) => setVoiceSpeed(Number(e.target.value))}
              className={styles.select}
            >
              <option value={0.75}>0.75x (Slower)</option>
              <option value={1.0}>1.0x (Normal)</option>
              <option value={1.25}>1.25x (Fast)</option>
              <option value={1.5}>1.5x (Very Fast)</option>
            </select>
          </div>

          <div className={styles.fieldRow}>
            <label className={styles.label}>Custom System Instructions</label>
            <textarea
              rows={3}
              value={customSystemPrompt}
              onChange={(e) => setCustomSystemPrompt(e.target.value)}
              placeholder="Optional instructions applied across your LUMO conversations..."
              className={styles.textarea}
            />
          </div>

          <label className={styles.checkboxRow}>
            <input
              type="checkbox"
              checked={memoryEnabled}
              onChange={(e) => setMemoryEnabled(e.target.checked)}
            />
            Enable LUMO Memory (opt-in persistent preferences)
          </label>

          <label className={styles.checkboxRow}>
            <input
              type="checkbox"
              checked={citationsEnabled}
              onChange={(e) => setCitationsEnabled(e.target.checked)}
            />
            Enable Search &amp; Knowledge Citations
          </label>

          <label className={styles.checkboxRow}>
            <input
              type="checkbox"
              checked={reducedMotion}
              onChange={(e) => setReducedMotion(e.target.checked)}
            />
            Prefer Reduced Motion (Accessibility)
          </label>

          <Button type="submit" variant="primary">
            Save All Settings
          </Button>
        </form>
      </Card>

      <Card padding="lg">
        <h2 className={styles.sectionTitle}>Export My LUMO Data (JSON)</h2>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" onClick={handleExportJson}>
            Generate JSON Export
          </Button>
          {exportedJson && (
            <Button variant="primary" onClick={handleDownloadJson}>
              Download JSON File
            </Button>
          )}
        </div>
        {exportedJson && (
          <pre
            style={{
              marginTop: 12,
              padding: 12,
              borderRadius: 10,
              background: "var(--lumo-code-bg)",
              color: "var(--lumo-code-text)",
              fontSize: "0.78rem",
              overflowX: "auto",
            }}
          >
            {exportedJson}
          </pre>
        )}
      </Card>
    </div>
  );
}
