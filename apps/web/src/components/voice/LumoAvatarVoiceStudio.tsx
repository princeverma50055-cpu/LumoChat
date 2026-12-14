"use client";

import React, { useState } from "react";
import {
  AVATAR_PROFILES,
  LumoLivingAvatar,
  getAvatarProfile,
  type AvatarId,
} from "./LumoLivingAvatars";
import type {
  DetectedEmotion,
  LiveVoiceLang,
  LiveVoiceOrbState,
  LiveVoiceTurn,
} from "../../hooks/useLumoLiveVoice";

interface LumoAvatarVoiceStudioProps {
  isOpen: boolean;
  orbState: LiveVoiceOrbState;
  selectedAvatar: AvatarId;
  onSelectAvatar: (id: AvatarId) => void;
  voiceLang: LiveVoiceLang;
  onChangeLang: (lang: LiveVoiceLang) => void;
  voiceSpeed: number;
  onChangeSpeed: (speed: number) => void;
  handsFree: boolean;
  onToggleHandsFree: (v: boolean) => void;
  detectedEmotion: DetectedEmotion;
  caption: string;
  interimTranscript: string;
  currentReplyText: string;
  activeWordIndex: number;
  lipSyncLevel: number;
  energyLevel: number;
  liveBars: number[];
  latencyMs: number | null;
  voiceError: string | null;
  turns: LiveVoiceTurn[];
  onTapAvatar: () => void;
  onSendTyped: (text: string) => void;
  onClearTurns: () => void;
  onClose: () => void;
}

const QUICK_STARTERS = [
  "Mera din kaise better banau?",
  "Mujhe ek mast story sunao",
  "AI kya hota hai simple samjhao",
  "Coding mein motivation do",
];

export function LumoAvatarVoiceStudio({
  isOpen,
  orbState,
  selectedAvatar,
  onSelectAvatar,
  voiceLang,
  onChangeLang,
  voiceSpeed,
  onChangeSpeed,
  handsFree,
  onToggleHandsFree,
  detectedEmotion,
  caption,
  interimTranscript,
  currentReplyText,
  activeWordIndex,
  lipSyncLevel,
  energyLevel,
  liveBars,
  latencyMs,
  voiceError,
  turns,
  onTapAvatar,
  onSendTyped,
  onClearTurns,
  onClose,
}: LumoAvatarVoiceStudioProps) {
  const [typedInput, setTypedInput] = useState("");
  const [showHistory, setShowHistory] = useState(false);

  if (!isOpen) return null;

  const profile = getAvatarProfile(selectedAvatar);
  const replyWords = currentReplyText ? currentReplyText.split(/\s+/) : [];

  const statusText =
    orbState === "listening"
      ? `LISTENING • ${profile.name} sun raha hai`
      : orbState === "processing"
      ? `THINKING • ${profile.name} jawab bana raha hai…`
      : orbState === "speaking"
      ? `SPEAKING • Tap ${profile.name} to interrupt`
      : orbState === "error"
      ? "TAP AVATAR TO RETRY"
      : `READY • Tap ${profile.name} to talk`;

  const statusColor =
    orbState === "listening"
      ? "#22d3ee"
      : orbState === "speaking"
      ? "#34d399"
      : orbState === "processing"
      ? "#c084fc"
      : orbState === "error"
      ? "#f87171"
      : "#93c5fd";

  const handleSubmitTyped = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = typedInput.trim();
    if (!cleaned) return;
    setTypedInput("");
    onSendTyped(cleaned);
  };

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 120,
        background:
          "radial-gradient(circle at 50% 18%, rgba(30, 58, 138, 0.42) 0%, rgba(2, 6, 23, 0.97) 64%)",
        backdropFilter: "blur(20px)",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        color: "#f8fafc",
        overflowY: "auto",
        padding: "14px 16px 20px",
      }}
    >
      {/* ==================== TOP HEADER + 5 AVATAR SWITCHER ==================== */}
      <div style={{ maxWidth: 560, width: "100%", margin: "0 auto" }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            marginBottom: 12,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span
              style={{
                display: "inline-flex",
                alignItems: "center",
                justifyContent: "center",
                width: 28,
                height: 28,
                borderRadius: 10,
                background: `linear-gradient(135deg, ${profile.accentFrom}, ${profile.accentTo})`,
                fontSize: 15,
              }}
            >
              {profile.badgeEmoji}
            </span>
            <div>
              <div style={{ fontSize: 15, fontWeight: 800, letterSpacing: "0.01em" }}>
                LUMO Living Voice
              </div>
              <div style={{ fontSize: 11, color: "#94a3b8" }}>
                {profile.name} ({profile.title}) • Mood: {detectedEmotion}
                {latencyMs ? ` • ⚡${latencyMs}ms` : ""}
              </div>
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <button
              type="button"
              onClick={() => setShowHistory((v) => !v)}
              style={{
                padding: "6px 10px",
                borderRadius: 999,
                border: "1px solid rgba(148,163,184,0.28)",
                background: showHistory ? "rgba(59,130,246,0.28)" : "rgba(15,23,42,0.7)",
                color: "#e2e8f0",
                fontSize: 11.5,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              Transcript ({turns.length})
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close Live Voice"
              style={{
                width: 32,
                height: 32,
                borderRadius: "50%",
                border: "1px solid rgba(248,113,113,0.4)",
                background: "rgba(239,68,68,0.18)",
                color: "#fecaca",
                fontSize: 15,
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              ✕
            </button>
          </div>
        </div>

        {/* 5 Interactive Avatar Selector Pills */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(5, minmax(0, 1fr))",
            gap: 8,
            padding: "8px",
            borderRadius: 18,
            background: "rgba(15, 23, 42, 0.72)",
            border: "1px solid rgba(148, 163, 184, 0.18)",
          }}
        >
          {AVATAR_PROFILES.map((av) => {
            const active = av.id === selectedAvatar;
            return (
              <button
                key={av.id}
                type="button"
                onClick={() => onSelectAvatar(av.id)}
                style={{
                  display: "flex",
                  flexDirection: "column",
                  alignItems: "center",
                  gap: 4,
                  padding: "6px 4px",
                  borderRadius: 14,
                  border: active
                    ? `1.5px solid ${av.accentFrom}`
                    : "1px solid transparent",
                  background: active ? "rgba(30, 41, 59, 0.92)" : "transparent",
                  boxShadow: active ? `0 0 18px ${av.glowRgba}` : "none",
                  cursor: "pointer",
                  transition: "all 180ms ease",
                }}
              >
                <LumoLivingAvatar
                  avatarId={av.id}
                  state={active ? orbState : "idle"}
                  lipSyncLevel={active ? lipSyncLevel : 0}
                  size={44}
                  uid={`mini-${av.id}`}
                  interactive={false}
                />
                <span
                  style={{
                    fontSize: 10.5,
                    fontWeight: active ? 700 : 500,
                    color: active ? "#f8fafc" : "#94a3b8",
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    maxWidth: "100%",
                  }}
                >
                  {av.name}
                </span>
              </button>
            );
          })}
        </div>

        {/* Language, Speed & Hands-Free Mini Bar */}
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            marginTop: 10,
          }}
        >
          <div style={{ display: "flex", gap: 6 }}>
            {(["hinglish", "hi", "en"] as LiveVoiceLang[]).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => onChangeLang(l)}
                style={{
                  padding: "4px 10px",
                  borderRadius: 999,
                  border:
                    voiceLang === l
                      ? "1px solid #38bdf8"
                      : "1px solid rgba(148,163,184,0.24)",
                  background: voiceLang === l ? "rgba(14,165,233,0.22)" : "rgba(15,23,42,0.65)",
                  color: voiceLang === l ? "#e0f2fe" : "#94a3b8",
                  fontSize: 11,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {l === "hinglish" ? "Hinglish" : l === "hi" ? "हिंदी" : "English"}
              </button>
            ))}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <label style={{ fontSize: 11, color: "#cbd5e1", display: "flex", alignItems: "center", gap: 4 }}>
              <span>{voiceSpeed.toFixed(2)}x</span>
              <input
                type="range"
                min={0.85}
                max={1.25}
                step={0.05}
                value={voiceSpeed}
                onChange={(e) => onChangeSpeed(parseFloat(e.target.value))}
                style={{ width: 64, accentColor: "#38bdf8" }}
              />
            </label>
            <button
              type="button"
              onClick={() => onToggleHandsFree(!handsFree)}
              style={{
                padding: "4px 10px",
                borderRadius: 999,
                border: handsFree
                  ? "1px solid rgba(52,211,153,0.5)"
                  : "1px solid rgba(148,163,184,0.25)",
                background: handsFree ? "rgba(16,185,129,0.2)" : "rgba(15,23,42,0.7)",
                color: handsFree ? "#a7f3d0" : "#94a3b8",
                fontSize: 11,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              Auto-Loop: {handsFree ? "ON" : "OFF"}
            </button>
          </div>
        </div>
      </div>

      {/* ==================== CENTER LIVING AVATAR HERO STAGE ==================== */}
      <div
        style={{
          flex: 1,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          gap: 14,
          padding: "14px 0",
          maxWidth: 560,
          width: "100%",
          margin: "0 auto",
        }}
      >
        <LumoLivingAvatar
          avatarId={selectedAvatar}
          state={orbState}
          emotion={detectedEmotion}
          lipSyncLevel={lipSyncLevel}
          energyLevel={energyLevel}
          size={214}
          uid="hero-stage"
          onTap={onTapAvatar}
        />

        {/* Reactive Audio Spectrum Bars */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            gap: 4,
            height: 36,
          }}
        >
          {liveBars.map((h, i) => (
            <span
              key={i}
              style={{
                width: 4,
                height: `${Math.max(18, h)}%`,
                borderRadius: 999,
                background:
                  orbState === "speaking"
                    ? "linear-gradient(180deg, #34d399, #38bdf8)"
                    : orbState === "listening"
                    ? "linear-gradient(180deg, #22d3ee, #6366f1)"
                    : "rgba(148, 163, 184, 0.35)",
                transition: "height 80ms ease-out",
              }}
            />
          ))}
        </div>

        {/* Status Pill */}
        <div
          style={{
            fontSize: 12,
            fontWeight: 700,
            letterSpacing: "0.06em",
            color: statusColor,
            textTransform: "uppercase",
          }}
        >
          {statusText}
        </div>

        {/* Live Synchronized Subtitle / Karaoke Card */}
        <div
          style={{
            width: "100%",
            minHeight: 84,
            padding: "14px 16px",
            borderRadius: 18,
            background: "rgba(15, 23, 42, 0.84)",
            border: "1px solid rgba(148, 163, 184, 0.22)",
            boxShadow: "0 10px 30px rgba(2, 6, 23, 0.45)",
            textAlign: "center",
          }}
        >
          {interimTranscript ? (
            <div style={{ fontSize: 15, color: "#67e8f9", fontWeight: 500, lineHeight: 1.5 }}>
              <span style={{ fontSize: 11, color: "#94a3b8", display: "block", marginBottom: 4 }}>
                YOU ARE SAYING
              </span>
              &ldquo;{interimTranscript}&rdquo;
            </div>
          ) : replyWords.length > 0 ? (
            <div style={{ fontSize: 15, lineHeight: 1.6, color: "#e2e8f0" }}>
              <span
                style={{
                  fontSize: 11,
                  color: profile.accentFrom,
                  fontWeight: 700,
                  display: "block",
                  marginBottom: 4,
                }}
              >
                {profile.badgeEmoji} {profile.name.toUpperCase()} SAYS
              </span>
              {replyWords.map((word, idx) => {
                const isActiveWord = orbState === "speaking" && idx === activeWordIndex;
                return (
                  <span
                    key={idx}
                    style={{
                      color: isActiveWord ? "#ffffff" : "#cbd5e1",
                      background: isActiveWord ? "rgba(56, 189, 248, 0.28)" : "transparent",
                      borderRadius: 5,
                      padding: isActiveWord ? "1px 4px" : "0 2px",
                      fontWeight: isActiveWord ? 700 : 400,
                      transition: "all 90ms ease",
                    }}
                  >
                    {word}{" "}
                  </span>
                );
              })}
            </div>
          ) : (
            <div style={{ fontSize: 14, color: "#94a3b8", lineHeight: 1.5 }}>
              {caption}
              <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 4 }}>
                {profile.tagline}
              </div>
            </div>
          )}

          {voiceError && (
            <div style={{ marginTop: 8, fontSize: 12, color: "#fca5a5" }}>{voiceError}</div>
          )}
        </div>

        {/* Expandable Transcript Drawer */}
        {showHistory && (
          <div
            style={{
              width: "100%",
              maxHeight: 150,
              overflowY: "auto",
              padding: 12,
              borderRadius: 14,
              background: "rgba(2, 6, 23, 0.85)",
              border: "1px solid rgba(148, 163, 184, 0.2)",
              fontSize: 12.5,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
              <strong style={{ color: "#cbd5e1" }}>Live Conversation</strong>
              {turns.length > 0 && (
                <button
                  type="button"
                  onClick={onClearTurns}
                  style={{
                    background: "transparent",
                    border: "none",
                    color: "#f87171",
                    fontSize: 11,
                    cursor: "pointer",
                  }}
                >
                  Clear
                </button>
              )}
            </div>
            {turns.length === 0 ? (
              <div style={{ color: "#64748b" }}>Abhi koi baat nahi hui — bolna shuru karo!</div>
            ) : (
              turns.map((t) => (
                <div key={t.id} style={{ marginBottom: 6, lineHeight: 1.4 }}>
                  <strong style={{ color: t.role === "user" ? "#67e8f9" : "#6ee7b7" }}>
                    {t.role === "user" ? "You: " : `${profile.name}: `}
                  </strong>
                  <span style={{ color: "#e2e8f0" }}>{t.text}</span>
                </div>
              ))
            )}
          </div>
        )}
      </div>

      {/* ==================== BOTTOM CONTROLS & QUICK TYPE BAR ==================== */}
      <div style={{ maxWidth: 560, width: "100%", margin: "0 auto", display: "flex", flexDirection: "column", gap: 10 }}>
        {/* 1-Tap Quick Voice Prompts */}
        <div style={{ display: "flex", gap: 6, overflowX: "auto", paddingBottom: 2 }}>
          {QUICK_STARTERS.map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => onSendTyped(q)}
              style={{
                flexShrink: 0,
                padding: "6px 11px",
                borderRadius: 999,
                border: "1px solid rgba(148,163,184,0.22)",
                background: "rgba(30,41,59,0.7)",
                color: "#cbd5e1",
                fontSize: 11.5,
                cursor: "pointer",
              }}
            >
              ✨ {q}
            </button>
          ))}
        </div>

        {/* Type-to-Speak Fallback Bar */}
        <form onSubmit={handleSubmitTyped} style={{ display: "flex", gap: 8 }}>
          <input
            type="text"
            value={typedInput}
            onChange={(e) => setTypedInput(e.target.value)}
            placeholder={`Type karke ${profile.name} se baat karo…`}
            style={{
              flex: 1,
              padding: "10px 14px",
              borderRadius: 999,
              border: "1px solid rgba(148,163,184,0.28)",
              background: "rgba(15,23,42,0.85)",
              color: "#f8fafc",
              fontSize: 13.5,
              outline: "none",
            }}
          />
          <button
            type="submit"
            style={{
              padding: "10px 16px",
              borderRadius: 999,
              border: "none",
              background: `linear-gradient(135deg, ${profile.accentFrom}, ${profile.accentTo})`,
              color: "#020617",
              fontWeight: 800,
              fontSize: 13,
              cursor: "pointer",
            }}
          >
            Ask
          </button>
        </form>

        {/* Primary Speak / Interrupt + End Talk Dock */}
        <div style={{ display: "flex", gap: 10 }}>
          <button
            type="button"
            onClick={onTapAvatar}
            style={{
              flex: 1,
              padding: "13px 16px",
              borderRadius: 999,
              border: "none",
              background:
                orbState === "speaking"
                  ? "linear-gradient(135deg, #10b981, #06b6d4)"
                  : orbState === "listening"
                  ? "linear-gradient(135deg, #2563eb, #4f46e5)"
                  : `linear-gradient(135deg, ${profile.accentFrom}, ${profile.accentTo})`,
              color: "#ffffff",
              fontSize: 14.5,
              fontWeight: 800,
              cursor: "pointer",
              boxShadow: `0 8px 24px ${profile.glowRgba}`,
            }}
          >
            {orbState === "speaking"
              ? "✋ Interrupt & Speak"
              : orbState === "listening"
              ? "⏸ Pause Listening"
              : `${profile.badgeEmoji} Tap to Speak`}
          </button>

          <button
            type="button"
            onClick={onClose}
            style={{
              padding: "13px 20px",
              borderRadius: 999,
              border: "1px solid rgba(248,113,113,0.45)",
              background: "rgba(239,68,68,0.22)",
              color: "#fecaca",
              fontSize: 14,
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            End Talk
          </button>
        </div>
      </div>
    </div>
  );
}
