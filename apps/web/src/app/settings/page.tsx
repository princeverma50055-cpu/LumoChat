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

export default function SettingsPage() {
  const { user, apiClient, setUserDirect } = useAuth();
  const { setTheme } = useTheme();
  const [userName, setUserName] = useState("Explorer");
  const [userAge, setUserAge] = useState("21");
  const [themePref, setThemePref] = useState<ThemeMode>("dark");
  const [preferredLanguage, setPreferredLanguage] = useState("Auto-Detect");
  const [defaultModelId, setDefaultModelId] = useState("lumo-ultra-405b");
  const [memoryEnabled, setMemoryEnabled] = useState(true);
  const [citationsEnabled, setCitationsEnabled] = useState(true);
  const [customSystemPrompt, setCustomSystemPrompt] = useState("");
  const [exportedJson, setExportedJson] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  useEffect(() => {
    if (typeof window !== "undefined") {
      try {
        const ob = window.localStorage.getItem(ONBOARD_KEY);
        if (ob) { const p = JSON.parse(ob); if (p.name) setUserName(p.name); if (p.age) setUserAge(p.age); }
        const st = window.localStorage.getItem(SETTINGS_KEY);
        if (st) {
          const sp = JSON.parse(st);
          if (sp.defaultModel) setDefaultModelId(sp.defaultModel);
          if (sp.replyLang) setPreferredLanguage(sp.replyLang);
          if (typeof sp.memoryOptIn === "boolean") setMemoryEnabled(sp.memoryOptIn);
          if (typeof sp.citationsOptIn === "boolean") setCitationsEnabled(sp.citationsOptIn);
          if (sp.customSystemPrompt) setCustomSystemPrompt(sp.customSystemPrompt);
        }
      } catch {}
    }
  }, [user]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (typeof window !== "undefined") {
      window.localStorage.setItem(ONBOARD_KEY, JSON.stringify({ name: userName.trim() || "Explorer", age: userAge.trim() || "21" }));
      window.localStorage.setItem(SETTINGS_KEY, JSON.stringify({ defaultModel: defaultModelId, replyLang: preferredLanguage, memoryOptIn: memoryEnabled, citationsOptIn: citationsEnabled, customSystemPrompt }));
      window.dispatchEvent(new Event("lumo-settings-updated"));
    }
    setTheme(themePref);
    if (user) {
      try {
        const up = await (apiClient as any).updatePreferences({ theme: themePref, preferred_language: preferredLanguage, default_model_id: defaultModelId, memory_enabled: memoryEnabled, search_citations_enabled: citationsEnabled, reduced_motion: false });
        if (up) setUserDirect(up);
      } catch {}
    }
    setStatusNotice("✓ All LUMO Settings & Preferences saved!");
  };

  return (
    <div className={styles.pageGrid}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-lg font-bold text-emerald-400">⚙️ LUMO Complete Settings &amp; Control Center</h1>
        <div className="flex gap-2">
          <Link href="/chat" className="lumo-v3-btn-teal">💬 Back to Chat</Link>
          <Link href="/profile" className="lumo-v3-mod-pill">👤 My Profile</Link>
        </div>
      </div>
      {statusNotice && <div className={styles.noticeBanner}>{statusNotice}</div>}
      <Card padding="lg">
        <h2 className={styles.sectionTitle}>Personalization, Language &amp; Default AI Model</h2>
        <form onSubmit={handleSave} className={styles.formGrid}>
          <div className={styles.fieldRow}>
            <label className={styles.label}>Your Name</label>
            <input type="text" value={userName} onChange={(e) => setUserName(e.target.value)} className={styles.input} />
          </div>
          <div className={styles.fieldRow}>
            <label className={styles.label}>Your Age (Umar)</label>
            <input type="number" value={userAge} onChange={(e) => setUserAge(e.target.value)} className={styles.input} />
          </div>
          <div className={styles.fieldRow}>
            <label className={styles.label}>Theme</label>
            <select value={themePref} onChange={(e) => setThemePref(e.target.value as ThemeMode)} className={styles.select}>
              <option value="dark">Dark Obsidian-Teal</option>
              <option value="light">Light Mode</option>
              <option value="system">System</option>
            </select>
          </div>
          <div className={styles.fieldRow}>
            <label className={styles.label}>Response Language</label>
            <select value={preferredLanguage} onChange={(e) => setPreferredLanguage(e.target.value)} className={styles.select}>
              <option value="Auto-Detect">Auto-Detect (Same as prompt)</option>
              <option value="hi-Latn">Hindi / Hinglish</option>
              <option value="en">English</option>
            </select>
          </div>
          <div className={styles.fieldRow}>
            <label className={styles.label}>Default AI Model Tier</label>
            <select value={defaultModelId} onChange={(e) => setDefaultModelId(e.target.value)} className={styles.select}>
              <option value="lumo-ultra-405b">🔥 LUMO Ultra 405B (1000+ Lines Pro)</option>
              <option value="lumo-70b-pro">🧠 LUMO 70B Pro</option>
              <option value="lumo-7b-instruct">⚡ LUMO 7B Fast</option>
            </select>
          </div>
          <div className={styles.fieldRow}>
            <label className={styles.label}>Custom System Prompt</label>
            <textarea rows={2} value={customSystemPrompt} onChange={(e) => setCustomSystemPrompt(e.target.value)} className={styles.textarea} />
          </div>
          <label className={styles.checkboxRow}><input type="checkbox" checked={memoryEnabled} onChange={(e) => setMemoryEnabled(e.target.checked)} /> Enable LUMO MEMORY</label>
          <label className={styles.checkboxRow}><input type="checkbox" checked={citationsEnabled} onChange={(e) => setCitationsEnabled(e.target.checked)} /> Enable Search Citations</label>
          <Button type="submit" variant="primary">Save All Settings</Button>
        </form>
      </Card>
      <Card padding="lg">
        <h2 className={styles.sectionTitle}>Export My LUMO Data (JSON)</h2>
        <Button variant="outline" onClick={() => setExportedJson(JSON.stringify({ platform: "LUMO AI", owner: "ProjectX Hub | Prince Verma", user: { userName, userAge, defaultModelId, preferredLanguage } }, null, 2))}>Generate JSON Export</Button>
        {exportedJson && <pre className="mt-3 rounded bg-zinc-900 p-3 text-xs text-emerald-300 overflow-x-auto">{exportedJson}</pre>}
      </Card>
    </div>
  );
}
