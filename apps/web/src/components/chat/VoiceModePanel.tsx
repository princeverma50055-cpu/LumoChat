"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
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

const PERSONA_OPTIONS = [
  { id: "kabir-hinglish", label: "Kabir (Hinglish + Indian EN)" },
  { id: "aria-en", label: "Aria (Expressive English)" },
  { id: "nova-pro", label: "Nova (Technical Co-Pilot)" },
  { id: "atlas-calm", label: "Atlas (Deep Briefing)" },
];

export const VoiceModePanel: React.FC<VoiceModePanelProps> = ({
  modelSlug = "lumo-pro",
  onClose,
  onToast,
}) => {
  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [personaId, setPersonaId] = useState("kabir-hinglish");
  const [language, setLanguage] = useState<VoiceLang>("hinglish");
  const [speechRate, setSpeechRate] = useState(1.05);
  const [handsFreeLoop, setHandsFreeLoop] = useState(false);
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
  const audioQueueRef = useRef<string[]>([]);
  const isPlayingAudioRef = useRef(false);

  const stopVisualizer = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    setBars(Array(28).fill(14));
  }, []);

  const stopAllAudio = useCallback(() => {
    audioQueueRef.current = [];
    isPlayingAudioRef.current = false;
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }, []);

  const bargeInInterrupt = () => {
    abortRef.current?.abort();
    stopAllAudio();
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {}
    }
    stopVisualizer();
    setVoiceState("idle");
  };

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      stopAllAudio();
      stopVisualizer();
    };
  }, [stopAllAudio, stopVisualizer]);

  const speakWithBrowserFallback = useCallback(
    (text: string, onEnd?: () => void) => {
      if (typeof window === "undefined" || !("speechSynthesis" in window) || !text.trim()) {
        if (onEnd) onEnd();
        return;
      }
      setVoiceState("speaking");
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = language === "en" ? "en-US" : "en-IN";
      utter.rate = speechRate;
      const voices = window.speechSynthesis.getVoices();
      const preferred = voices.find((v) =>
        language === "en" ? v.lang.startsWith("en") : v.lang.includes("IN") || v.lang.startsWith("hi")
      );
      if (preferred) utter.voice = preferred;
      utter.onend = () => {
        if (onEnd) onEnd();
      };
      utter.onerror = () => {
        if (onEnd) onEnd();
      };
      window.speechSynthesis.speak(utter);
    },
    [language, speechRate]
  );

  const playNextBackendAudio = useCallback(
    (onAllDone?: () => void) => {
      if (isPlayingAudioRef.current) return;
      const nextUrl = audioQueueRef.current.shift();
      if (!nextUrl) {
        if (onAllDone) onAllDone();
        return;
      }
      isPlayingAudioRef.current = true;
      setVoiceState("speaking");
      const audio = new Audio(nextUrl);
      audio.onended = () => {
        isPlayingAudioRef.current = false;
        playNextBackendAudio(onAllDone);
      };
      audio.onerror = () => {
        isPlayingAudioRef.current = false;
        playNextBackendAudio(onAllDone);
      };
      audio.play().catch(() => {
        isPlayingAudioRef.current = false;
        playNextBackendAudio(onAllDone);
      });
    },
    []
  );

  const sendVoiceTurn = useCallback(
    async (spokenPrompt: string) => {
      const clean = spokenPrompt.trim();
      if (!clean) return;

      setErrorMsg(null);
      setVoiceState("thinking");
      setStreamingReply("");
      stopAllAudio();

      const userTurn: VoiceTurnItem = {
        id: "u-" + Date.now(),
        role: "user",
        text: clean,
      };
      const updatedHistory = [...turns, userTurn];
      setTurns(updatedHistory);

      const controller = new AbortController();
      abortRef.current = controller;
      let backendAudioCount = 0;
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
          setVoiceState("idle");
          return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let currentEvent = "message";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split(/\r?\n/);
          buffer = lines.pop() ?? "";

          for (const line of lines) {
            if (line.startsWith("event:")) {
              currentEvent = line.slice(6).trim();
              continue;
            }
            if (!line.startsWith("data:")) continue;
            const payloadStr = line.slice(5).trim();
            if (!payloadStr || payloadStr === "[DONE]") continue;

            try {
              const payload = JSON.parse(payloadStr);
              if (currentEvent === "token" && typeof payload.delta === "string") {
                finalFullText += payload.delta;
                setStreamingReply(finalFullText);
              } else if (currentEvent === "speech_chunk") {
                if (typeof payload.audio_data_url === "string" && payload.audio_data_url) {
                  backendAudioCount += 1;
                  audioQueueRef.current.push(payload.audio_data_url);
                  playNextBackendAudio(() => setVoiceState("idle"));
                } else if (typeof payload.spoken_text === "string" && backendAudioCount === 0) {
                  speakWithBrowserFallback(payload.spoken_text, () => {
                    if (typeof window !== "undefined" && !window.speechSynthesis.speaking) {
                      setVoiceState("idle");
                    }
                  });
                }
              } else if (currentEvent === "error") {
                setErrorMsg(payload.error || payload.code || "Voice AI error.");
              } else if (currentEvent === "done") {
                const replyText = String(payload.full_text || finalFullText).trim();
                if (replyText) {
                  setTurns((prev) => [
                    ...prev,
                    { id: "a-" + Date.now(), role: "assistant", text: replyText },
                  ]);
                }
                setStreamingReply("");
              }
            } catch {}
          }
        }
      } catch (err) {
        if ((err as Error)?.name !== "AbortError") {
          setErrorMsg((err as Error)?.message || "Voice connection interrupted.");
        }
      } finally {
        abortRef.current = null;
        if (
          backendAudioCount === 0 &&
          (typeof window === "undefined" || !("speechSynthesis" in window) || !window.speechSynthesis.speaking)
        ) {
          setVoiceState("idle");
        }
      }
    },
    [turns, personaId, language, modelSlug, speechRate, stopAllAudio, playNextBackendAudio, speakWithBrowserFallback]
  );

  const startListening = async () => {
    if (voiceState === "listening") return;
    setErrorMsg(null);
    setLiveTranscript("");
    stopAllAudio();
    setVoiceState("listening");

    // 1. Live Web Audio API frequency equalizer
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 64;
      src.connect(analyser);
      const dataArr = new Uint8Array(analyser.frequencyBinCount);

      const tick = () => {
        analyser.getByteFrequencyData(dataArr);
        const nextBars: number[] = [];
        for (let i = 0; i < 28; i++) {
          const val = dataArr[i % dataArr.length] || 0;
          nextBars.push(Math.max(12, Math.min(68, Math.round((val / 255) * 68))));
        }
        setBars(nextBars);
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();
    } catch {
      // Mic visualizer unavailable; continue with SpeechRecognition or text input
    }

    // 2. Browser SpeechRecognition (English + Hindi/Hinglish)
    const SpeechRec =
      typeof window !== "undefined"
        ? (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
        : null;

    if (!SpeechRec) {
      setErrorMsg(
        "Browser SpeechRecognition unavailable on this browser — type below or use a Chromium browser for live mic STT."
      );
      stopVisualizer();
      setVoiceState("idle");
      return;
    }

    const rec = new SpeechRec();
    recognitionRef.current = rec;
    rec.lang = language === "en" ? "en-US" : "en-IN";
    rec.interimResults = true;
    rec.continuous = false;

    let capturedText = "";
    rec.onresult = (event: any) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const piece = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          capturedText += piece;
        } else {
          interim += piece;
        }
      }
      setLiveTranscript((capturedText + " " + interim).trim());
    };

    rec.onerror = (ev: any) => {
      stopVisualizer();
      setVoiceState("idle");
      if (ev?.error && ev.error !== "aborted" && ev.error !== "no-speech") {
        setErrorMsg("Microphone error: " + String(ev.error));
      }
    };

    rec.onend = () => {
      stopVisualizer();
      const finalSpoken = capturedText.trim();
      setLiveTranscript("");
      if (finalSpoken) {
        sendVoiceTurn(finalSpoken).then(() => {
          if (handsFreeLoop) {
            setTimeout(() => startListening(), 600);
          }
        });
      } else {
        setVoiceState("idle");
      }
    };

    try {
      rec.start();
    } catch {
      stopVisualizer();
      setVoiceState("idle");
    }
  };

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
            🎙️ LUMO Real-Time Voice Mode (English + Hinglish)
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Full-duplex voice assistant · Live audio equalizer · Instant barge-in interrupt
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            type="button"
            onClick={() => {
              setTurns([]);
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
                bargeInInterrupt();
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
          <option value="en">English (US/IN)</option>
          <option value="hi">Hindi</option>
          <option value="auto">Auto Detect</option>
        </select>

        <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", alignItems: "center", gap: 5 }}>
          Speed: {speechRate.toFixed(2)}x
          <input
            type="range"
            min={0.75}
            max={1.35}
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

      {/* Animated Voice Orb + Live 28-Bar Frequency Waveform */}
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
          onClick={voiceState === "idle" ? startListening : bargeInInterrupt}
          style={{
            width: 84,
            height: 84,
            borderRadius: "50%",
            border: "2px solid " + orbColor,
            background: "radial-gradient(circle, " + orbColor + " 0%, #0B1120 80%)",
            color: "#FFF",
            fontWeight: 800,
            fontSize: 13,
            cursor: "pointer",
            animation: voiceState !== "idle" ? "lumoVoiceOrbPulse 1.3s infinite" : "none",
            transition: "all 0.25s ease",
          }}
        >
          {voiceState === "idle"
            ? "🎙️ TAP"
            : voiceState === "listening"
            ? "LISTENING"
            : voiceState === "thinking"
            ? "THINKING"
            : "STOP"}
        </button>

        {/* Live Equalizer Bars */}
        <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 3, height: 54 }}>
          {bars.map((h, idx) => (
            <div
              key={idx}
              style={{
                width: 4,
                height:
                  voiceState === "speaking"
                    ? Math.max(14, 18 + Math.round(Math.sin(idx * 0.7) * 20))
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
            ? "Speak now in English or Hinglish..."
            : voiceState === "thinking"
            ? "LUMO is formulating your spoken reply..."
            : voiceState === "speaking"
            ? "Speaking... Tap the orb anytime to interrupt"
            : "Tap the orb to start talking or type a voice prompt below"}
        </div>
      </div>

      {/* Quick Text-to-Voice Bar (works without mic too) */}
      <div style={{ display: "flex", gap: 8 }}>
        <input
          type="text"
          value={manualInput}
          onChange={(e) => setManualInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && manualInput.trim()) {
              const txt = manualInput;
              setManualInput("");
              sendVoiceTurn(txt);
            }
          }}
          placeholder="Or type in English / Hinglish to hear LUMO reply..."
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
            const txt = manualInput;
            setManualInput("");
            sendVoiceTurn(txt);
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
              <div style={{ fontSize: 11, fontWeight: 700, color: t.role === "user" ? "#4ADE80" : "#F97316", marginBottom: 3 }}>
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
