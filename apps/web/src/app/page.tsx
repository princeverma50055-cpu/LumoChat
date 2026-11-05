"use client";
import React, { useState, useEffect } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { LUMO_BRAND, LUMO_MODULES } from "@lumo/types";
import { useAuth } from "@/context/AuthContext";

const ONBOARD_KEY = "lumo_user_onboard_v3";

export default function LandingPage() {
  const router = useRouter();
  const { user, register, login } = useAuth();
  const [step, setStep] = useState<"welcome" | "account" | "profile">("welcome");
  const [authMode, setAuthMode] = useState<"register" | "login">("register");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [age, setAge] = useState("21");
  const [authError, setAuthError] = useState<string | null>(null);
  const [isBusy, setIsBusy] = useState(false);

  useEffect(() => {
    if (typeof window !== "undefined") {
      const raw = window.localStorage.getItem(ONBOARD_KEY);
      if (raw) { try { const p = JSON.parse(raw); if (p.name) setFullName(p.name); } catch {} }
    }
  }, []);

  const handleAccountSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null); setIsBusy(true);
    try {
      if (authMode === "register") {
        await register({ email, password, display_name: fullName.trim() || email.split("@")[0] || "Explorer", organization: "ProjectX Hub" });
      } else {
        await login({ email, password, device_label: "LUMO Web" });
      }
      setStep("profile");
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Authentication failed.");
    } finally { setIsBusy(false); }
  };

  const handleProfileSave = (e: React.FormEvent) => {
    e.preventDefault();
    if (typeof window !== "undefined") {
      window.localStorage.setItem(ONBOARD_KEY, JSON.stringify({ name: fullName.trim() || "Explorer", age: age.trim() || "21" }));
    }
    router.push("/chat");
  };

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 p-4">
      <div className="mx-auto max-w-5xl space-y-6">
        <section className="lumo-v3-shell p-6" style={{ minHeight: "auto" }}>
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <span className="lumo-v3-mod-pill lumo-v3-mod-pill-active">✦ {LUMO_BRAND.productName} AI Flagship</span>
            <span className="lumo-v3-task-pill lumo-v3-task-pill-active">{LUMO_BRAND.parentOrganization} • {LUMO_BRAND.founderAndOwner}</span>
          </div>

          {step === "welcome" && (
            <div className="space-y-4 py-3">
              <h1 className="text-xl font-bold text-white" style={{ fontSize: "1.85rem" }}>Welcome to LUMO AI — Intelligence Without Limits</h1>
              <p className="text-sm text-zinc-300 leading-relaxed">
                LUMO AI me aap apni bhasha (Hindi, Hinglish, English) me <strong>Instant Chat</strong>, <strong>1,000+ Line Code Generation</strong>, <strong>Website Search</strong>, <strong>Image Paste &amp; OCR</strong> aur <strong>Voice Studio</strong> use kar sakte hain.
              </p>
              <div className="flex flex-wrap items-center gap-3 pt-2">
                <button type="button" onClick={() => setStep(user ? "profile" : "account")} className="lumo-v3-btn-teal">
                  ✦ Start LUMO AI (Create Account &amp; Setup) →
                </button>
                <Link href="/chat" className="lumo-v3-mod-pill">⚡ Open Chat Studio Directly</Link>
              </div>
            </div>
          )}

          {step === "account" && (
            <div className="mx-auto max-w-3xl rounded-2xl border border-zinc-800 bg-zinc-900/80 p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-bold text-white">{authMode === "register" ? "Step 1: Create Your LUMO Account" : "Step 1: Sign In"}</h2>
                <button type="button" onClick={() => setStep("profile")} className="lumo-v3-task-pill lumo-v3-task-pill-active">Skip to Name &amp; Age →</button>
              </div>
              {authError && <div className="rounded border border-red-900 bg-red-950/40 p-2 text-xs text-red-300">{authError}</div>}
              <form onSubmit={handleAccountSubmit} className="space-y-3">
                {authMode === "register" && (
                  <input type="text" required value={fullName} onChange={(e) => setFullName(e.target.value)} placeholder="Your Full Name" className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-white" />
                )}
                <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Email Address" className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-white" />
                <input type="password" required minLength={8} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password (8+ chars)" className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-white" />
                <div className="flex flex-wrap gap-2">
                  <button type="submit" disabled={isBusy} className="lumo-v3-btn-teal">{isBusy ? "Please wait..." : authMode === "register" ? "Create Account & Next →" : "Sign In & Next →"}</button>
                  <button type="button" onClick={() => setAuthMode(authMode === "register" ? "login" : "register")} className="lumo-v3-mod-pill">{authMode === "register" ? "Have an account? Sign In" : "Create New Account"}</button>
                </div>
              </form>
            </div>
          )}

          {step === "profile" && (
            <form onSubmit={handleProfileSave} className="mx-auto max-w-3xl rounded-2xl border border-zinc-800 bg-zinc-900/80 p-5 space-y-3">
              <h2 className="text-base font-bold text-white">Step 2: Tell LUMO Your Name &amp; Age</h2>
              <input type="text" required value={fullName} onChange={(e) => setFullName(e.target.value)} placeholder="What should LUMO call you? (Your Name)" className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-white" />
              <input type="number" min={10} max={100} required value={age} onChange={(e) => setAge(e.target.value)} placeholder="Your Age (e.g. 21)" className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-white" />
              <button type="submit" className="lumo-v3-btn-teal">🚀 Launch Full LUMO Chat Studio →</button>
            </form>
          )}
        </section>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {LUMO_MODULES.map((m) => (
            <Link key={m.id} href={m.id === "chat" ? "/chat" : m.route} className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
              <div className="text-sm font-bold text-emerald-400">{m.name}</div>
              <p className="mt-1 text-xs text-zinc-400">{m.description}</p>
            </Link>
          ))}
        </div>
      </div>
    </div>
  );
}
