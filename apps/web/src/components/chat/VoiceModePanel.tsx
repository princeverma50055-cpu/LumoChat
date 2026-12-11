"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { consumeSseStream } from "../../lib/sse";
import { Markdown } from "./Markdown";

type VoiceLang = "hinglish" | "en" | "hi" | "auto";
type VoiceState = "idle" | "listening" | "thinking" | "speaking";

interface VoiceTurnItem {
  id: string;
  role: "user" | "assistant";
  text: string;
}

export interface VoiceModePanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

const SILENT_WAV_DATA_URL =
  "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";

const PERSONA_OPTIONS = [
  { id: "kabir-hinglish", label: "Kabir (Natural Hinglish + Indian EN)" },
  { id: "meera-hi", label: "Meera (Realistic Hindi + Hinglish)" },
  { id: "aria-en", label: "Aria (Expressive Indian English)" },
  { id: "nova-pro", label: "Nova (Technical Co-Pilot)" },
  { id: "atlas-calm", label: "Atlas (Deep Story & Briefing)" },
];

export const VoiceModePanel: React.FC<VoiceModePanelProps> = ({
  modelSlug = "lumo-pro",
  onClose,
  onToast,
}) => {
  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [personaId, setPersonaId] = useState("kabir-hinglish");
  const [language, setLanguage] = useState<VoiceLang>("hinglish");
  const [speechRate, setSpeechRate] = useState(1.0);
  const [handsFreeLoop, setHandsFreeLoop] = useState(true);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [manualInput, setManualInput] = useState("");
  const [turns, setTurns] = useState<VoiceTurnItem[]>([]);
  const [streamingReply, setStreamingReply] = useState("");
  const [bars, setBars] = useState<number[]>(() => Array(28).fill(14));
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const recognitionRef = useRef<any>(null);
  const abortRef = useRef<AbortController | null>(null);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const audioQueueRef = useRef<Array<{ url?: string; text?: string }>>([]);
  const isPlayingAudioRef = useRef(false);
  const streamDoneRef = useRef(true);
  const restartTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const handsFreeRef = useRef(handsFreeLoop);
  const sessionActiveRef = useRef(false);
  const turnsRef = useRef<VoiceTurnItem[]>(turns);

  useEffect(() => {
    handsFreeRef.current = handsFreeLoop;
  }, [handsFreeLoop]);

  useEffect(() => {
    turnsRef.current = turns;
  }, [turns]);

  const clearRestartTimer = useCallback(() => {
    if (restartTimerRef.current) {
      clearTimeout(restartTimerRef.current);
      restartTimerRef.current = null;
    }
  }, []);

  const unlockAudioElement = useCallback(() => {
    if (typeof window === "undefined") return;
    try {
      if (!audioPlayerRef.current) {
        audioPlayerRef.current = new Audio();
      }
      const el = audioPlayerRef.current;
      el.src = SILENT_WAV_DATA_URL;
      el.volume = 0.01;
      void el.play().then(() => {
        el.pause();
        el.volume = 1.0;
      }).catch(() => {
        el.volume = 1.0;
      });
    } catch {
      // Non-fatal
    }
  }, []);

  const stopVisualizer = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
      audioCtxRef.current.close().catch(() => {});
    }
    audioCtxRef.current = null;
    setBars(Array(28).fill(14));
  }, []);

  const stopAllAudio = useCallback(() => {
    audioQueueRef.current = [];
    isPlayingAudioRef.current = false;
    if (audioPlayerRef.current) {
      try {
        audioPlayerRef.current.onended = null;
        audioPlayerRef.current.onerror = null;
        audioPlayerRef.current.pause();
        audioPlayerRef.current.currentTime = 0;
      } catch {
        // Ignore
      }
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }, []);

  const startListeningRef = useRef<() => void>(() => {});

  const scheduleRelistenIfNeeded = useCallback(() => {
    clearRestartTimer();
    if (sessionActiveRef.current && handsFreeRef.current) {
      restartTimerRef.current = setTimeout(() => {
        if (sessionActiveRef.current) startListeningRef.current();
      }, 380);
    } else {
      setVoiceState("idle");
    }
  }, [clearRestartTimer]);

  const speakBrowserSentence = useCallback(
    (text: string, onEnd: () => void) => {
      if (typeof window === "undefined" || !("speechSynthesis" in window) || !text.trim()) {
        onEnd();
        return;
      }
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        onEnd();
      };
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = language === "en" ? "en-IN" : language === "hi" ? "hi-IN" : "en-IN";
      utter.rate = speechRate;
      utter.onend = done;
      utter.onerror = done;
      setTimeout(() => {
        try {
          window.speechSynthesis.resume?.();
          window.speechSynthesis.speak(utter);
        } catch {
          done();
        }
      }, 50);
    },
    [language, speechRate]
  );

  const drainAudioQueue = useCallback(() => {
    if (isPlayingAudioRef.current) return;
    const nextItem = audioQueueRef.current.shift();
    if (!nextItem) {
      if (streamDoneRef.current) {
        scheduleRelistenIfNeeded();
      }
      return;
    }

    isPlayingAudioRef.current = true;
    setVoiceState("speaking");

    const onChunkDone = () => {
      isPlayingAudioRef.current = false;
      drainAudioQueue();
    };

    if (nextItem.url) {
      if (!audioPlayerRef.current) {
        audioPlayerRef.current = new Audio();
      }
      const player = audioPlayerRef.current;
      player.onended = onChunkDone;
      player.onerror = () => {
        if (nextItem.text) {
          speakBrowserSentence(nextItem.text, onChunkDone);
        } else {
          onChunkDone();
        }
      };
      player.src = nextItem.url;
      player.volume = 1.0;
      player.play().catch(() => {
        if (nextItem.text) {
          speakBrowserSentence(nextItem.text, onChunkDone);
        } else {
          onChunkDone();
        }
      });
    } else if (nextItem.text) {
      speakBrowserSentence(nextItem.text, onChunkDone);
    } else {
      onChunkDone();
    }
  }, [scheduleRelistenIfNeeded, speakBrowserSentence]);

  const bargeInInterrupt = useCallback(
    (reopenMic = false) => {
      clearRestartTimer();
      abortRef.current?.abort();
      stopAllAudio();
      if (recognitionRef.current) {
        try {
          recognitionRef.current.onend = null;
          recognitionRef.current.onerror = null;
          recognitionRef.current.stop();
        } catch {
          // Ignore
        }
        recognitionRef.current = null;
      }
      stopVisualizer();
      if (reopenMic) {
        sessionActiveRef.current = true;
        restartTimerRef.current = setTimeout(() => startListeningRef.current(), 180);
      } else {
        sessionActiveRef.current = false;
        setVoiceState("idle");
      }
    },
    [clearRestartTimer, stopAllAudio, stopVisualizer]
  );

  useEffect(() => {
    return () => {
      sessionActiveRef.current = false;
      clearRestartTimer();
      abortRef.current?.abort();
      stopAllAudio();
      stopVisualizer();
    };
  }, [clearRestartTimer, stopAllAudio, stopVisualizer]);

  const sendVoiceTurn = useCallback(
    async (spokenPrompt: string) => {
      const clean = spokenPrompt.trim();
      if (!clean) {
        scheduleRelistenIfNeeded();
        return;
      }

      setErrorMsg(null);
      setVoiceState("thinking");
      setStreamingReply("");
      stopAllAudio();
      streamDoneRef.current = false;

      const userTurn: VoiceTurnItem = {
        id: "u-" + Date.now(),
        role: "user",
        text: clean,
      };
      const updatedHistory = [...turnsRef.current, userTurn];
      setTurns(updatedHistory);
      turnsRef.current = updatedHistory;

      const controller = new AbortController();
      abortRef.current = controller;
      let finalFullText = "";

      try {
        const res = await fetch("/api/lumo/voice", {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
          body: JSON.stringify({
            action: "turn",
            transcript: clean,
            history: updatedHistory.slice(-8).map((t) => ({ role: t.role, content: t.text })),
            persona_id: personaId,
            language,
            model_slug: modelSlug,
            speed: speechRate,
          }),
          signal: controller.signal,
        });

        if (!res.ok || !res.body) {
          const errData = await res.json().catch(() => ({}));
          setErrorMsg(errData?.detail || "Voice turn failed (HTTP " + res.status + ").");
          streamDoneRef.current = true;
          setVoiceState("idle");
          return;
        }

        await consumeSseStream(
          res.body,
          ({ event, data }) => {
            const payloadStr = data.trim();
            if (!payloadStr || payloadStr === "[DONE]") return;
            try {
              const payload = JSON.parse(payloadStr);
              if (event === "token" && typeof payload.delta === "string") {
                finalFullText += payload.delta;
                setStreamingReply(finalFullText);
              } else if (event === "speech_chunk") {
                const audioUrl =
                  typeof payload.audio_data_url === "string" && payload.audio_data_url
                    ? payload.audio_data_url
                    : undefined;
                const spokenText =
                  typeof payload.spoken_text === "string" ? payload.spoken_text : undefined;
                if (audioUrl || spokenText) {
                  audioQueueRef.current.push({ url: audioUrl, text: spokenText });
                  drainAudioQueue();
                }
              } else if (event === "error") {
                setErrorMsg(payload.error || payload.code || "Voice AI error.");
              } else if (event === "done") {
                const replyText = String(payload.full_text || finalFullText).trim();
                if (replyText) {
                  setTurns((prev) => {
                    const next = [
                      ...prev,
                      { id: "a-" + Date.now(), role: "assistant" as const, text: replyText },
                    ];
                    turnsRef.current = next;
                    return next;
                  });
                }
                setStreamingReply("");
              }
            } catch {
              // Ignore malformed frames
            }
          },
          controller.signal
        );
      } catch (err) {
        if ((err as Error)?.name !== "AbortError") {
          setErrorMsg((err as Error)?.message || "Voice connection interrupted.");
        }
      } finally {
        abortRef.current = null;
        streamDoneRef.current = true;
        if (!isPlayingAudioRef.current && audioQueueRef.current.length === 0) {
          scheduleRelistenIfNeeded();
        }
      }
    },
    [
      personaId,
      language,
      modelSlug,
      speechRate,
      stopAllAudio,
      drainAudioQueue,
      scheduleRelistenIfNeeded,
    ]
  );

  const startListening = useCallback(() => {
    clearRestartTimer();
    setErrorMsg(null);
    setLiveTranscript("");
    stopAllAudio();
    unlockAudioElement();
    sessionActiveRef.current = true;
    setVoiceState("listening");

    // Synthetic wave animation avoids Android Chrome getUserMedia + SpeechRecognition mic conflict
    let tickPhase = 0;
    const animateBars = () => {
      if (!sessionActiveRef.current) return;
      tickPhase += 0.22;
      const nextBars: number[] = [];
      for (let i = 0; i < 28; i++) {
        nextBars.push(Math.round(16 + Math.abs(Math.sin(tickPhase + i * 0.35)) * 46));
      }
      setBars(nextBars);
      rafRef.current = requestAnimationFrame(animateBars);
    };
    animateBars();

    const SpeechRec =
      typeof window !== "undefined"
        ? (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
        : null;

    if (!SpeechRec) {
      setErrorMsg(
        "Browser SpeechRecognition unavailable — type below or use Chrome for live mic."
      );
      stopVisualizer();
      sessionActiveRef.current = false;
      setVoiceState("idle");
      return;
    }

    const rec = new SpeechRec();
    recognitionRef.current = rec;
    rec.lang = language === "hi" ? "hi-IN" : language === "en" ? "en-US" : "en-IN";
    rec.interimResults = true;
    rec.continuous = false;

    let capturedFinal = "";
    let capturedInterim = "";
    let settled = false;

    rec.onresult = (event: any) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const piece = event.results[i][0]?.transcript || "";
        if (event.results[i].isFinal) capturedFinal += piece + " ";
        else interim += piece;
      }
      if (interim.trim()) capturedInterim = interim.trim();
      setLiveTranscript((capturedFinal + interim).trim());
    };

    rec.onerror = (ev: any) => {
      const errCode = String(ev?.error || "unknown");
      if (errCode === "not-allowed" || errCode === "service-not-allowed") {
        settled = true;
        sessionActiveRef.current = false;
        stopVisualizer();
        setVoiceState("idle");
        setErrorMsg("Microphone permission denied. Please allow mic access in browser settings.");
      }
      // Let onend handle single clean restart for no-speech / aborted (no double-start)
    };

    rec.onend = () => {
      if (settled) return;
      settled = true;
      recognitionRef.current = null;
      stopVisualizer();
      const spoken = (capturedFinal.trim() || capturedInterim.trim()).trim();
      setLiveTranscript("");

      if (!sessionActiveRef.current) {
        setVoiceState("idle");
        return;
      }
      if (spoken) {
        void sendVoiceTurn(spoken);
      } else {
        scheduleRelistenIfNeeded();
      }
    };

    try {
      rec.start();
    } catch {
      settled = true;
      stopVisualizer();
      setVoiceState("idle");
    }
  }, [
    clearRestartTimer,
    language,
    scheduleRelistenIfNeeded,
    sendVoiceTurn,
    stopAllAudio,
    stopVisualizer,
    unlockAudioElement,
  ]);

  useEffect(() => {
    startListeningRef.current = startListening;
  }, [startListening]);

  const orbColor =
    voiceState === "listening"
      ? "#22C55E"
      : voiceState === "thinking"
      ? "#38BDF8"
      : voiceState === "speaking"
      ? "#F97316"
      : "#64748B";

  return (
    <div
      style={{
        background: "radial-gradient(circle at 50% 0%, #172038 0%, #070b14 75%)",
        border: "1px solid rgba(249, 115, 22, 0.42)",
        borderRadius: 18,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        boxShadow: "0 20px 55px rgba(0, 0, 0, 0.55)",
      }}
    >
      <style>{`
        @keyframes lumoVoiceOrbPulse {
          0%, 100% { transform: scale(1); box-shadow: 0 0 24px rgba(249, 115, 22, 0.45); }
          50% { transform: scale(1.08); box-shadow: 0 0 44px rgba(249, 115, 22, 0.85); }
        }
      `}</style>

      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div>
          <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316" }}>
            🎙️ LUMO Real-Time Neural Voice (Hindi + Hinglish + English)
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Studio-grade neural voices · Sentence streaming · Instant barge-in interrupt
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          {turns.length > 0 && (
            <button
              type="button"
              onClick={() => {
                const lastUser = [...turns].reverse().find((t) => t.role === "user")?.text || "Voice Session";
                const transcriptSummary = turns
                  .map((t) => `**${t.role === "user" ? "You" : "LUMO"}:** ${t.text}`)
                  .join("\n\n");
                window.dispatchEvent(
                  new CustomEvent("lumo:chat-result", {
                    detail: {
                      userText: `🎙️ Voice: ${lastUser}`,
                      assistantText: transcriptSummary,
                      modelLabel: modelSlug,
                      toast: "Voice transcript sent to Main Chat",
                    },
                  })
                );
              }}
              style={{
                background: "rgba(37, 99, 235, 0.25)",
                border: "1px solid rgba(59, 130, 246, 0.5)",
                color: "#93C5FD",
                borderRadius: 8,
                padding: "6px 10px",
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              Send to Chat
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              setTurns([]);
              turnsRef.current = [];
              setStreamingReply("");
              if (onToast) onToast("Voice conversation cleared");
            }}
            style={{
              background: "rgba(255,255,255,0.06)",
              border: "1px solid rgba(255,255,255,0.12)",
              color: "#CBD5E1",
              borderRadius: 8,
              padding: "6px 10px",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            Clear
          </button>
          {onClose && (
            <button
              type="button"
              onClick={() => {
                bargeInInterrupt(false);
                onClose();
              }}
              style={{
                background: "rgba(255,255,255,0.06)",
                border: "1px solid rgba(255,255,255,0.12)",
                color: "#E2E8F0",
                borderRadius: 8,
                padding: "6px 10px",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              Close
            </button>
          )}
        </div>
      </div>

      {/* Persona, Language & Speed Controls */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
        <select
          value={personaId}
          onChange={(e) => setPersonaId(e.target.value)}
          style={{
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 8,
            padding: "6px 10px",
            color: "#F8FAFC",
            fontSize: 12.5,
          }}
        >
          {PERSONA_OPTIONS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.label}
            </option>
          ))}
        </select>

        <select
          value={language}
          onChange={(e) => setLanguage(e.target.value as VoiceLang)}
          style={{
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 8,
            padding: "6px 10px",
            color: "#F8FAFC",
            fontSize: 12.5,
          }}
        >
          <option value="hinglish">Hinglish (EN + HI)</option>
          <option value="hi">Hindi (Neural)</option>
          <option value="en">English (IN/US)</option>
          <option value="auto">Auto Detect</option>
        </select>

        <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", alignItems: "center", gap: 5 }}>
          Speed: {speechRate.toFixed(2)}x
          <input
            type="range"
            min={0.8}
            max={1.3}
            step={0.05}
            value={speechRate}
            onChange={(e) => setSpeechRate(Number(e.target.value))}
          />
        </label>

        <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", alignItems: "center", gap: 5, marginLeft: "auto" }}>
          <input
            type="checkbox"
            checked={handsFreeLoop}
            onChange={(e) => setHandsFreeLoop(e.target.checked)}
          />
          Hands-Free Loop
        </label>
      </div>

      {/* Animated Voice Orb + Live 28-Bar Waveform */}
      <div
        style={{
          background: "rgba(15, 23, 42, 0.72)",
          border: "1px solid rgba(255,255,255,0.08)",
          borderRadius: 16,
          padding: 18,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 14,
        }}
      >
        <button
          type="button"
          onClick={() =>
            voiceState === "idle"
              ? startListening()
              : voiceState === "speaking"
              ? bargeInInterrupt(true)
              : bargeInInterrupt(false)
          }
          style={{
            width: 88,
            height: 88,
            borderRadius: "50%",
            border: "2px solid " + orbColor,
            background: "radial-gradient(circle, " + orbColor + " 0%, #0B1120 80%)",
            color: "#FFF",
            fontWeight: 800,
            fontSize: 12.5,
            cursor: "pointer",
            animation: voiceState !== "idle" ? "lumoVoiceOrbPulse 1.3s infinite" : "none",
            transition: "all 0.25s ease",
          }}
        >
          {voiceState === "idle"
            ? "🎙️ TALK"
            : voiceState === "listening"
            ? "LISTENING"
            : voiceState === "thinking"
            ? "THINKING"
            : "INTERRUPT"}
        </button>

        <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 3, height: 54 }}>
          {bars.map((h, idx) => (
            <div
              key={idx}
              style={{
                width: 4,
                height:
                  voiceState === "speaking"
                    ? Math.max(14, 24 + Math.round(Math.sin(idx * 0.75) * 22))
                    : h,
                borderRadius: 999,
                background: orbColor,
                transition: "height 0.09s ease, background 0.25s ease",
              }}
            />
          ))}
        </div>

        <div style={{ fontSize: 12.5, color: "#CBD5E1", textAlign: "center", minHeight: 18 }}>
          {liveTranscript
            ? "“" + liveTranscript + "”"
            : voiceState === "listening"
            ? "Speak naturally in Hindi, Hinglish, or English..."
            : voiceState === "thinking"
            ? "LUMO is preparing your neural voice reply..."
            : voiceState === "speaking"
            ? "Speaking... Tap the orb anytime to interrupt and speak"
            : "Tap TALK for hands-free neural voice call or type below"}
        </div>
      </div>

      {/* Quick Text-to-Voice Bar */}
      <div style={{ display: "flex", gap: 8 }}>
        <input
          type="text"
          value={manualInput}
          onChange={(e) => setManualInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && manualInput.trim()) {
              unlockAudioElement();
              const txt = manualInput;
              setManualInput("");
              void sendVoiceTurn(txt);
            }
          }}
          placeholder="Or type in Hindi / Hinglish / English to hear LUMO reply..."
          style={{
            flex: 1,
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: "9px 12px",
            color: "#F8FAFC",
            fontSize: 13.5,
          }}
        />
        <button
          type="button"
          onClick={() => {
            if (!manualInput.trim()) return;
            unlockAudioElement();
            const txt = manualInput;
            setManualInput("");
            void sendVoiceTurn(txt);
          }}
          style={{
            background: "#F97316",
            color: "#0B1120",
            border: "none",
            borderRadius: 10,
            padding: "9px 16px",
            fontWeight: 700,
            cursor: "pointer",
          }}
        >
          Speak
        </button>
      </div>

      {errorMsg && (
        <div
          style={{
            background: "rgba(239, 68, 68, 0.12)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            borderRadius: 10,
            padding: "8px 12px",
            color: "#FCA5A5",
            fontSize: 13,
          }}
        >
          {errorMsg}
        </div>
      )}

      {/* Transcript History */}
      {(turns.length > 0 || streamingReply) && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 12,
            padding: 12,
            display: "flex",
            flexDirection: "column",
            gap: 8,
            maxHeight: 300,
            overflowY: "auto",
          }}
        >
          {turns.map((t) => (
            <div
              key={t.id}
              style={{
                background:
                  t.role === "user" ? "rgba(34, 197, 94, 0.1)" : "rgba(249, 115, 22, 0.1)",
                border: "1px solid rgba(255,255,255,0.08)",
                borderRadius: 10,
                padding: 9,
              }}
            >
              <div
                style={{
                  fontSize: 11,
                  fontWeight: 700,
                  color: t.role === "user" ? "#4ADE80" : "#F97316",
                  marginBottom: 3,
                }}
              >
                {t.role === "user" ? "YOU" : "LUMO VOICE"}
              </div>
              {React.createElement(Markdown, { content: t.text, onToast })}
            </div>
          ))}
          {streamingReply && (
            <div
              style={{
                background: "rgba(249, 115, 22, 0.1)",
                border: "1px solid rgba(249, 115, 22, 0.3)",
                borderRadius: 10,
                padding: 9,
              }}
            >
              {React.createElement(Markdown, { content: streamingReply, isStreaming: true, onToast })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
