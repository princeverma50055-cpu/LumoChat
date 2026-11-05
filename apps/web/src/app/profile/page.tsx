"use client";
import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Badge, Button, Card } from "@lumo/ui";
import { useAuth } from "@/context/AuthContext";
import styles from "./profile.module.css";

const ONBOARD_KEY = "lumo_user_onboard_v3";

export default function ProfilePage() {
  const { user, apiClient, setUserDirect } = useAuth();
  const [displayName, setDisplayName] = useState("Prince Verma");
  const [age, setAge] = useState("21");
  const [organization, setOrganization] = useState("ProjectX Hub");
  const [bio, setBio] = useState("LUMO AI Workspace Member");
  const [timezone, setTimezone] = useState("Asia/Kolkata");
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    if (typeof window !== "undefined") {
      try {
        const ob = window.localStorage.getItem(ONBOARD_KEY);
        if (ob) { const p = JSON.parse(ob); if (p.name) setDisplayName(p.name); if (p.age) setAge(p.age); }
      } catch {}
    }
    if (user?.profile?.display_name) setDisplayName(user.profile.display_name);
  }, [user]);

  const saveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (typeof window !== "undefined") {
      window.localStorage.setItem(ONBOARD_KEY, JSON.stringify({ name: displayName.trim() || "Explorer", age: age.trim() || "21" }));
      window.dispatchEvent(new Event("lumo-settings-updated"));
    }
    if (user) {
      try {
        const up = await (apiClient as any).updateProfile({ display_name: displayName, organization, bio, timezone });
        if (up) setUserDirect(up);
      } catch {}
    }
    setNotice("✓ Profile saved successfully!");
  };

  return (
    <div className={styles.pageGrid}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-lg font-bold text-emerald-400">👤 LUMO Profile &amp; Active Sessions</h1>
        <div className="flex gap-2">
          <Link href="/chat" className="lumo-v3-btn-teal">💬 Back to Chat</Link>
          <Link href="/settings" className="lumo-v3-mod-pill">⚙️ Settings</Link>
        </div>
      </div>
      {notice && <div className={styles.noticeBanner}>{notice}</div>}
      <Card padding="lg">
        <p className={styles.sectionDesc}>Status: <Badge tone="success">ACTIVE</Badge> | Organization: <Badge tone="brand">{organization}</Badge> | Age: <strong>{age} yrs</strong></p>
        <form onSubmit={saveProfile} className={styles.formGrid}>
          <div className={styles.fieldRow}><label className={styles.label}>Display Name</label><input type="text" required value={displayName} onChange={(e) => setDisplayName(e.target.value)} className={styles.input} /></div>
          <div className={styles.fieldRow}><label className={styles.label}>Age</label><input type="number" required value={age} onChange={(e) => setAge(e.target.value)} className={styles.input} /></div>
          <div className={styles.fieldRow}><label className={styles.label}>Organization</label><input type="text" value={organization} onChange={(e) => setOrganization(e.target.value)} className={styles.input} /></div>
          <div className={styles.fieldRow}><label className={styles.label}>Timezone</label><input type="text" value={timezone} onChange={(e) => setTimezone(e.target.value)} className={styles.input} /></div>
          <div className={styles.fieldRow}><label className={styles.label}>Bio</label><textarea rows={2} value={bio} onChange={(e) => setBio(e.target.value)} className={styles.textarea} /></div>
          <Button type="submit" variant="primary">Save Profile</Button>
        </form>
      </Card>
    </div>
  );
}
