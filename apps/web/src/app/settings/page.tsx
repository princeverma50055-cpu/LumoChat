"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import type { ThemeMode } from "@lumo/types";
import { Button, Card } from "@lumo/ui";
import { useAuth } from "@/context/AuthContext";
import { useTheme } from "@/context/ThemeContext";
import styles from "../profile/profile.module.css";

export default function SettingsPage() {
  const router = useRouter();
  const { user, apiClient, setUserDirect } = useAuth();
  const { setTheme } = useTheme();

  const [themePref, setThemePref] = useState<ThemeMode>("dark");
  const [preferredLanguage, setPreferredLanguage] = useState("en");
  const [defaultModelId, setDefaultModelId] = useState("lumo-7b-instruct");
  const [memoryEnabled, setMemoryEnabled] = useState(false);
  const [citationsEnabled, setCitationsEnabled] = useState(true);
  const [reducedMotion, setReducedMotion] = useState(false);

  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");

  const [deletePassword, setDeletePassword] = useState("");
  const [deleteConfirmPhrase, setDeleteConfirmPhrase] = useState("");
  const [exportedJson, setExportedJson] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  useEffect(() => {
    if (user) {
      setThemePref(user.preferences.theme);
      setPreferredLanguage(user.preferences.preferred_language || "en");
      setDefaultModelId(user.preferences.default_model_id || "lumo-7b-instruct");
      setMemoryEnabled(user.preferences.memory_enabled);
      setCitationsEnabled(user.preferences.search_citations_enabled);
      setReducedMotion(user.preferences.reduced_motion);
    }
  }, [user]);

  if (!user) {
    return (
      <Card padding="lg" style={{ maxWidth: "540px", margin: "3rem auto" }}>
        <h1>Authentication Required</h1>
        <p>Sign in to configure LUMO preferences, export data, or manage security.</p>
        <Link href="/login">
          <Button variant="primary">Sign In</Button>
        </Link>
      </Card>
    );
  }

  const handleSavePreferences = async (e: React.FormEvent) => {
    e.preventDefault();
    const updated = await apiClient.updatePreferences({
      theme: themePref,
      preferred_language: preferredLanguage,
      default_model_id: defaultModelId,
      memory_enabled: memoryEnabled,
      search_citations_enabled: citationsEnabled,
      reduced_motion: reducedMotion,
    });
    setTheme(themePref);
    setUserDirect(updated);
    setStatusNotice("Preferences persisted to account.");
  };

  const handleChangePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await apiClient.changePassword(currentPassword, newPassword);
      setCurrentPassword("");
      setNewPassword("");
      setStatusNotice("Password updated and other device sessions revoked.");
    } catch (err) {
      setStatusNotice(
        err instanceof Error ? err.message : "Password change failed."
      );
    }
  };

  const handleExportData = async () => {
    const dump = await apiClient.exportMyData();
    setExportedJson(JSON.stringify(dump, null, 2));
  };

  const handleDeleteAccount = async (e: React.FormEvent) => {
    e.preventDefault();
    if (deleteConfirmPhrase !== "DELETE MY LUMO ACCOUNT") {
      setStatusNotice("Exact confirmation phrase required.");
      return;
    }
    try {
      await apiClient.deleteMyAccount(
        deletePassword,
        "DELETE MY LUMO ACCOUNT"
      );
      setUserDirect(null);
      router.push("/");
    } catch (err) {
      setStatusNotice(
        err instanceof Error ? err.message : "Account deletion failed."
      );
    }
  };

  return (
    <div className={styles.pageGrid}>
      {statusNotice && (
        <div role="status" className={styles.noticeBanner}>
          {statusNotice}
        </div>
      )}

      <Card padding="lg">
        <h1 className={styles.sectionTitle}>Workspace &amp; AI Preferences</h1>
        <form onSubmit={handleSavePreferences} className={styles.formGrid}>
          <div className={styles.fieldRow}>
            <label htmlFor="pref-theme" className={styles.label}>
              Interface Theme
            </label>
            <select
              id="pref-theme"
              value={themePref}
              onChange={(e) => setThemePref(e.target.value as ThemeMode)}
              className={styles.select}
            >
              <option value="dark">Dark (Default)</option>
              <option value="light">Light</option>
              <option value="system">System</option>
            </select>
          </div>

          <div className={styles.fieldRow}>
            <label htmlFor="pref-lang" className={styles.label}>
              Preferred Language
            </label>
            <select
              id="pref-lang"
              value={preferredLanguage}
              onChange={(e) => setPreferredLanguage(e.target.value)}
              className={styles.select}
            >
              <option value="en">English (en)</option>
              <option value="hi">Hindi (hi)</option>
              <option value="hi-Latn">Hinglish (hi-Latn)</option>
            </select>
          </div>

          <div className={styles.fieldRow}>
            <label htmlFor="pref-model" className={styles.label}>
              Default Self-Hosted Model
            </label>
            <select
              id="pref-model"
              value={defaultModelId}
              onChange={(e) => setDefaultModelId(e.target.value)}
              className={styles.select}
            >
              <option value="lumo-7b-instruct">LUMO 7B Instruct (32k)</option>
              <option value="lumo-coder-14b">LUMO Coder 14B (64k)</option>
              <option value="lumo-vision-7b">LUMO Vision 7B</option>
              <option value="lumo-local-llama3">LUMO Local Llama 3 8B</option>
            </select>
          </div>

          <label className={styles.checkboxRow}>
            <input
              type="checkbox"
              checked={memoryEnabled}
              onChange={(e) => setMemoryEnabled(e.target.checked)}
            />
            Enable user-approved LUMO MEMORY (Opt-in long-term context)
          </label>

          <label className={styles.checkboxRow}>
            <input
              type="checkbox"
              checked={citationsEnabled}
              onChange={(e) => setCitationsEnabled(e.target.checked)}
            />
            Always display verifiable citations in LUMO SEARCH
          </label>

          <label className={styles.checkboxRow}>
            <input
              type="checkbox"
              checked={reducedMotion}
              onChange={(e) => setReducedMotion(e.target.checked)}
            />
            Reduced motion mode
          </label>

          <Button type="submit" variant="primary">
            Save Preferences
          </Button>
        </form>
      </Card>

      <Card padding="lg">
        <h2 className={styles.sectionTitle}>Change Password</h2>
        <form onSubmit={handleChangePassword} className={styles.formGrid}>
          <div className={styles.fieldRow}>
            <label htmlFor="cur-pwd" className={styles.label}>
              Current Password
            </label>
            <input
              id="cur-pwd"
              type="password"
              required
              value={currentPassword}
              onChange={(e) => setCurrentPassword(e.target.value)}
              className={styles.input}
            />
          </div>
          <div className={styles.fieldRow}>
            <label htmlFor="new-pwd" className={styles.label}>
              New Strong Password
            </label>
            <input
              id="new-pwd"
              type="password"
              required
              minLength={10}
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              className={styles.input}
            />
          </div>
          <Button type="submit" variant="secondary">
            Update Password
          </Button>
        </form>
      </Card>

      <Card padding="lg">
        <h2 className={styles.sectionTitle}>Data Portability &amp; Export</h2>
        <p className={styles.sectionDesc}>
          Download a complete JSON archive of your LUMO profile, preferences, active
          sessions, and security audit trail.
        </p>
        <Button variant="outline" onClick={() => void handleExportData()}>
          Generate JSON Data Export
        </Button>
        {exportedJson && (
          <pre
            style={{
              marginTop: "1rem",
              padding: "1rem",
              borderRadius: "8px",
              background: "var(--lumo-bg-surface-2)",
              overflowX: "auto",
              fontSize: "0.75rem",
            }}
          >
            {exportedJson}
          </pre>
        )}
      </Card>

      <Card padding="lg">
        <h2 className={styles.sectionTitle}>Permanent Account Deletion</h2>
        <p className={styles.sectionDesc}>
          Permanently deletes your user record, profile, preferences, and sessions.
        </p>
        <form onSubmit={handleDeleteAccount} className={styles.formGrid}>
          <div className={styles.fieldRow}>
            <label htmlFor="del-pwd" className={styles.label}>
              Confirm Password
            </label>
            <input
              id="del-pwd"
              type="password"
              required
              value={deletePassword}
              onChange={(e) => setDeletePassword(e.target.value)}
              className={styles.input}
            />
          </div>
          <div className={styles.fieldRow}>
            <label htmlFor="del-phrase" className={styles.label}>
              Type <code>DELETE MY LUMO ACCOUNT</code> to confirm
            </label>
            <input
              id="del-phrase"
              type="text"
              required
              value={deleteConfirmPhrase}
              onChange={(e) => setDeleteConfirmPhrase(e.target.value)}
              className={styles.input}
            />
          </div>
          <Button type="submit" variant="danger">
            Permanently Delete My LUMO Account
          </Button>
        </form>
      </Card>
    </div>
  );
}
