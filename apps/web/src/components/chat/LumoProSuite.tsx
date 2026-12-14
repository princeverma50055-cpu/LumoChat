"use client";

import React, { useState } from "react";
import type { LiveVoiceOrbState as VoiceState, LiveVoiceTurn as VoiceTurn } from "@/hooks/useLumoLiveVoice";

export type ResponseTone = "balanced" | "concise" | "expert" | "hinglish";

export const TONE_INSTRUCTIONS: Record<ResponseTone, string> = {
  balanced: "",
  concise: "Answer crisply in 3-4 short bullet points. Zero fluff.",
  expert: "Respond as a principal engineer / domain expert with deep edge-cases and production-ready detail.",
  hinglish: "Respond in friendly, natural Hinglish like a smart Indian tech buddy.",
};

export function enhanceRoughPrompt(raw: string): string {
  const s = raw.trim();
  if (!s) return s;
  if (/image|photo|pic|draw|generate|create.*(baby|logo|poster|art)/i.test(s)) {
    return `${s} — ultra-realistic lighting, crisp 4K detail, natural composition, soft bokeh background, cinematic color grading.`;
  }
  if (/code|fix|bug|function|api|react|next|python/i.test(s)) {
    return `${s}\n\nProvide complete, production-ready, copy-pasteable code with error handling and brief explanation.`;
  }
  return `${s}\n\nGive a clear, structured, actionable answer with concrete examples.`;
}

export function getSmartFollowUps(lastAssistantText: string): string[] {
  const t = lastAssistantText.toLowerCase();
  if (/(```|function |const |import |def )/.test(t)) {
    return [
      "Add error handling & edge cases",
      "Explain this code in simple Hinglish",
      "Write unit tests for this",
    ];
  }
  return [
    "Isko aur simple Hinglish mein samjhao",
    "Iske next 3 practical steps batao",
    "Ek crisp summary table bana do",
  ];
}

export function exportChatAsMarkdown(
  messages: Array<{ role: string; content: string }>,
  title = "LumoChat-Export"
) {
  const md = [
    `# ${title}`,
    `_Exported on ${new Date().toLocaleString()}_`,
    "",
    ...messages.map((m) => `### ${m.role === "user" ? "You" : "LUMO AI"}\n\n${m.content}\n`),
  ].join("\n");
  const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${title.toLowerCase().replace(/\s+/g, "-")}-${Date.now()}.md`;
  a.click();
  URL.revokeObjectURL(url);
}

interface LiveVoiceModalProps {
  isOpen: boolean;
  state: VoiceState;
  interimText: string;
  lastReply: string;
  detectedEmotion: string;
  errorMsg: string | null;
  continuousMode: boolean;
  micLevel: number;
  turns: VoiceTurn[];
  onToggleContinuous: (next: boolean) => void;
  onTapOrb: () => void;
  onStopSpeaking: () => void;
  onClose: () => void;
}

export function LumoLiveVoiceModal({
  isOpen,
  state,
  interimText,
  lastReply,
  detectedEmotion,
  errorMsg,
  continuousMode,
  micLevel,
  turns,
  onToggleContinuous,
  onTapOrb,
  onStopSpeaking,
  onClose,
}: LiveVoiceModalProps) {
  if (!isOpen) return null;

  const scale = state === "listening" ? 1 + micLevel * 0.35 : state === "speaking" ? 1.12 : 1;
  const orbColor =
    state === "listening"
      ? "radial-gradient(circle, #60a5fa 0%, #2563eb 55%, #1e1b4b 100%)"
      : state === "speaking"
      ? "radial-gradient(circle, #34d399 0%, #059669 55%, #064e3b 100%)"
      : state === "processing"
      ? "radial-gradient(circle, #c084fc 0%, #7c3aed 55%, #2e1065 100%)"
      : "radial-gradient(circle, #818cf8 0%, #4338ca 60%, #0f172a 100%)";

  const statusLabel =
    state === "listening"
      ? "Sun raha hoon... Bolo"
      : state === "processing"
      ? "Samajh kar jawab bana raha hoon..."
      : state === "speaking"
      ? "Bol raha hoon (Barge-in ke liye tap karo)"
      : state === "error"
      ? "Retry karne ke liye Orb tap karo"
      : "Baat karne ke liye Orb tap karo";

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 90,
        background: "rgba(3, 7, 18, 0.92)",
        backdropFilter: "blur(16px)",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        padding: "20px 18px 28px",
        color: "#f8fafc",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div>
          <div style={{ fontSize: 16, fontWeight: 700 }}>LUMO Live Voice Pro</div>
          <div style={{ fontSize: 12, color: "#93c5fd" }}>Mood detected: {detectedEmotion}</div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <button
            type="button"
            onClick={() => onToggleContinuous(!continuousMode)}
            style={{
              padding: "6px 12px",
              borderRadius: 999,
              border: "1px solid rgba(148,163,184,0.3)",
              background: continuousMode ? "rgba(37,99,235,0.28)" : "rgba(15,23,42,0.8)",
              color: "#e2e8f0",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            Hands-Free: {continuousMode ? "ON" : "OFF"}
          </button>
          <button
            type="button"
            onClick={onClose}
            style={{
              padding: "6px 12px",
              borderRadius: 999,
              border: "1px solid rgba(248,113,113,0.4)",
              background: "rgba(239,68,68,0.18)",
              color: "#fecaca",
              fontSize: 12,
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            Close
          </button>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 18 }}>
        <button
          type="button"
          onClick={state === "speaking" ? onStopSpeaking : onTapOrb}
          aria-label="LUMO Live Voice Orb"
          style={{
            width: 152,
            height: 152,
            borderRadius: "50%",
            border: "2px solid rgba(191,219,254,0.45)",
            background: orbColor,
            boxShadow: "0 0 48px rgba(59,130,246,0.45)",
            transform: `scale(${scale})`,
            transition: "transform 140ms ease, background 260ms ease",
            cursor: "pointer",
          }}
        />
        <div style={{ fontSize: 14, fontWeight: 600, color: "#cbd5e1" }}>{statusLabel}</div>
        {interimText ? (
          <div style={{ fontSize: 15, color: "#93c5fd", textAlign: "center", maxWidth: 460 }}>
            &ldquo;{interimText}&rdquo;
          </div>
        ) : null}
        {lastReply && !interimText ? (
          <div
            style={{
              fontSize: 14,
              color: "#e2e8f0",
              textAlign: "center",
              maxWidth: 520,
              lineHeight: 1.5,
              padding: "10px 14px",
              borderRadius: 14,
              background: "rgba(15,23,42,0.75)",
              border: "1px solid rgba(148,163,184,0.2)",
            }}
          >
            {lastReply}
          </div>
        ) : null}
        {errorMsg ? <div style={{ fontSize: 13, color: "#fca5a5", textAlign: "center" }}>{errorMsg}</div> : null}
      </div>

      <div style={{ maxHeight: 120, overflowY: "auto", fontSize: 12, color: "#94a3b8", textAlign: "center" }}>
        {turns.slice(-2).map((t) => (
          <div key={t.id} style={{ marginTop: 4 }}>
            <b style={{ color: t.role === "user" ? "#93c5fd" : "#6ee7b7" }}>
              {t.role === "user" ? "You:" : "LUMO:"}
            </b>{" "}
            {t.text}
          </div>
        ))}
      </div>
    </div>
  );
}

interface ProToolbarProps {
  tone: ResponseTone;
  onToneChange: (t: ResponseTone) => void;
  onEnhancePrompt: () => void;
  onExportChat: () => void;
  pinnedCount: number;
  onOpenPins: () => void;
}

export function LumoProToolbar({
  tone,
  onToneChange,
  onEnhancePrompt,
  onExportChat,
  pinnedCount,
  onOpenPins,
}: ProToolbarProps) {
  const [showTones, setShowTones] = useState(false);

  return (
    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6, marginBottom: 8 }}>
      <button
        type="button"
        onClick={onEnhancePrompt}
        style={{
          padding: "4px 10px",
          borderRadius: 999,
          border: "1px solid rgba(129,140,248,0.4)",
          background: "rgba(79,70,229,0.2)",
          color: "#c7d2fe",
          fontSize: 11.5,
          fontWeight: 600,
          cursor: "pointer",
        }}
      >
        ✨ Enhance Prompt
      </button>

      <button
        type="button"
        onClick={() => setShowTones((v) => !v)}
        style={{
          padding: "4px 10px",
          borderRadius: 999,
          border: "1px solid rgba(148,163,184,0.28)",
          background: "rgba(15,23,42,0.7)",
          color: "#cbd5e1",
          fontSize: 11.5,
          fontWeight: 600,
          cursor: "pointer",
        }}
      >
        Tone: {tone}
      </button>

      <button
        type="button"
        onClick={onOpenPins}
        style={{
          padding: "4px 10px",
          borderRadius: 999,
          border: "1px solid rgba(251,191,36,0.35)",
          background: "rgba(245,158,11,0.14)",
          color: "#fde68a",
          fontSize: 11.5,
          fontWeight: 600,
          cursor: "pointer",
        }}
      >
        📌 Vault ({pinnedCount})
      </button>

      <button
        type="button"
        onClick={onExportChat}
        style={{
          padding: "4px 10px",
          borderRadius: 999,
          border: "1px solid rgba(52,211,153,0.35)",
          background: "rgba(16,185,129,0.14)",
          color: "#a7f3d0",
          fontSize: 11.5,
          fontWeight: 600,
          cursor: "pointer",
        }}
      >
        ⬇ Export .md
      </button>

      {showTones ? (
        <div style={{ display: "flex", gap: 4, width: "100%", marginTop: 4 }}>
          {(["balanced", "concise", "expert", "hinglish"] as ResponseTone[]).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => {
                onToneChange(t);
                setShowTones(false);
              }}
              style={{
                padding: "3px 9px",
                borderRadius: 8,
                border: "1px solid rgba(148,163,184,0.25)",
                background: tone === t ? "#2563eb" : "rgba(15,23,42,0.85)",
                color: "#f8fafc",
                fontSize: 11,
                cursor: "pointer",
              }}
            >
              {t}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}
