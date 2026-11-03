"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import type { SessionRecord } from "@lumo/types";
import { Badge, Button, Card } from "@lumo/ui";
import { useAuth } from "@/context/AuthContext";
import styles from "./profile.module.css";

export default function ProfilePage() {
  const { user, apiClient, setUserDirect } = useAuth();

  const [displayName, setDisplayName] = useState("");
  const [organization, setOrganization] = useState("");
  const [avatarUrl, setAvatarUrl] = useState("");
  const [bio, setBio] = useState("");
  const [timezone, setTimezone] = useState("Asia/Kolkata");
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);

  const loadSessions = useCallback(async () => {
    try {
      const list = await apiClient.listMySessions();
      setSessions(list);
    } catch {
      // Handled when unauthenticated
    }
  }, [apiClient]);

  useEffect(() => {
    if (user) {
      setDisplayName(user.profile.display_name);
      setOrganization(user.profile.organization || "");
      setAvatarUrl(user.profile.avatar_url || "");
      setBio(user.profile.bio || "");
      setTimezone(user.profile.timezone || "Asia/Kolkata");
      void loadSessions();
    }
  }, [user, loadSessions]);

  if (!user) {
    return (
      <Card padding="lg" style={{ maxWidth: "540px", margin: "3rem auto" }}>
        <h1>Authentication Required</h1>
        <p>Please sign in to view and manage your LUMO profile and active sessions.</p>
        <Link href="/login">
          <Button variant="primary">Go to Sign In</Button>
        </Link>
      </Card>
    );
  }

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSaving(true);
    setStatusMessage(null);
    try {
      const updated = await apiClient.updateProfile({
        display_name: displayName,
        organization,
        bio,
        timezone,
      });
      setUserDirect(updated);
      setStatusMessage("Profile updated in PostgreSQL.");
    } catch (err) {
      setStatusMessage(
        err instanceof Error ? err.message : "Failed to update profile."
      );
    } finally {
      setIsSaving(false);
    }
  };

  const handleRevokeSession = async (sessionId: string) => {
    await apiClient.revokeSession(sessionId);
    await loadSessions();
  };

  return (
    <div className={styles.pageGrid}>
      <Card padding="lg">
        <h1 className={styles.sectionTitle}>LUMO Profile Management</h1>
        <p className={styles.sectionDesc}>
          Account UUID: <code>{user.id}</code> | Role:{" "}
          <Badge tone="brand">{user.role}</Badge> | Email Verified:{" "}
          <Badge tone={user.email_verified ? "success" : "warning"}>
            {user.email_verified ? "VERIFIED" : "PENDING"}
          </Badge>
        </p>

        {statusMessage && (
          <div role="status" className={styles.noticeBanner}>
            {statusMessage}
          </div>
        )}

        <form onSubmit={handleSaveProfile} className={styles.formGrid}>
          <div className={styles.fieldRow}>
            <label htmlFor="prof-name" className={styles.label}>
              Display Name
            </label>
            <input
              id="prof-name"
              type="text"
              required
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              className={styles.input}
            />
          </div>

          <div className={styles.fieldRow}>
            <label htmlFor="prof-org" className={styles.label}>
              Organization
            </label>
            <input
              id="prof-org"
              type="text"
              value={organization}
              onChange={(e) => setOrganization(e.target.value)}
              className={styles.input}
            />
          </div>

          <div className={styles.fieldRow}>
            <label htmlFor="prof-avatar" className={styles.label}>
              Avatar URL (Optional)
            </label>
            <input
              id="prof-avatar"
              type="url"
              value={avatarUrl}
              onChange={(e) => setAvatarUrl(e.target.value)}
              placeholder="https://projectxhub.in/avatar.png"
              className={styles.input}
            />
          </div>

          <div className={styles.fieldRow}>
            <label htmlFor="prof-tz" className={styles.label}>
              Timezone
            </label>
            <input
              id="prof-tz"
              type="text"
              value={timezone}
              onChange={(e) => setTimezone(e.target.value)}
              className={styles.input}
            />
          </div>

          <div className={styles.fieldRow}>
            <label htmlFor="prof-bio" className={styles.label}>
              Bio
            </label>
            <textarea
              id="prof-bio"
              rows={3}
              value={bio}
              onChange={(e) => setBio(e.target.value)}
              className={styles.textarea}
            />
          </div>

          <Button type="submit" variant="primary" isLoading={isSaving}>
            Save Profile Changes
          </Button>
        </form>
      </Card>

      <Card padding="lg">
        <h2 className={styles.sectionTitle}>Active Device Sessions</h2>
        <p className={styles.sectionDesc}>
          Strictly isolated to your account. Revoke any unrecognized device immediately.
        </p>
        <div className={styles.sessionList}>
          {sessions.map((sess) => (
            <div key={sess.id} className={styles.sessionItem}>
              <div>
                <strong>{sess.device_label}</strong>{" "}
                {sess.is_current && <Badge tone="success">Current Session</Badge>}
                <div className={styles.sessionMeta}>
                  IP: {sess.ip_address || "Local"} | Last Active:{" "}
                  {new Date(sess.last_active_at).toLocaleString()}
                </div>
              </div>
              {!sess.is_current && (
                <Button
                  variant="danger"
                  size="sm"
                  onClick={() => void handleRevokeSession(sess.id)}
                >
                  Revoke Session
                </Button>
              )}
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
