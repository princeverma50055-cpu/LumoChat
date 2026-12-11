"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { consumeSseStream } from "../lib/sse";

export type LiveVoiceOrbState =
  | "idle"
  | "listening"
  | "processing"
  | "speaking"
  | "paused"
  | "error";

export type LiveVoicePersonaId =
  | "kabir-hinglish"
  | "meera-hi"
  | "aria-en"
  | "nova-pro"
  | "atlas-calm";

export type LiveVoiceLang = "hinglish" | "hi" | "en" | "auto";

interface UseLumoLiveVoiceOptions {
  modelSlug: string;
  historyProvider: () => Array<{ role: string; content: string }>;
  onTurnCompleted?: (userText: string, assistantText: string) => void;
}

const SILENT_WAV_DATA_URL =
  "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";

const FENCE_STRIP_RE = /```[\s\S]*?```/g;

/**
 * Compresses large phone camera photos/screenshots client-side to JPEG (~150-800 KB)
 * so uploads never hit Vercel's 4.5 MB request body limit and Vision analyzes them fast.
 */
export async function compressImageFileToDataUrl(
  file: File,
  maxDimension = 1600,
  quality = 0.82
): Promise<{ dataUrl: string; mimeType: string; sizeBytes: number }> {
  const rawDataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Failed to read image file"));
    reader.readAsDataURL(file);
  });

  if (typeof window === "undefined" || file.size <= 350_000) {
    return {
      dataUrl: rawDataUrl,
      mimeType: file.type || "image/jpeg",
      sizeBytes: file.size,
    };
  }

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Image decode failed"));
      el.src = rawDataUrl;
    });

    let { width, height } = img;
    if (width > maxDimension || height > maxDimension) {
      const ratio = Math.min(maxDimension / width, maxDimension / height);
      width = Math.max(1, Math.round(width * ratio));
      height = Math.max(1, Math.round(height * ratio));
    }

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return { dataUrl: rawDataUrl, mimeType: file.type || "image/jpeg", sizeBytes: file.size };
    }
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);

    let compressed = canvas.toDataURL("image/jpeg", quality);
    // Second pass if still > 1.2 MB base64 (~900 KB binary)
    if (compressed.length > 1_600_000) {
      compressed = canvas.toDataURL("image/jpeg", 0.68);
    }
    const approxBytes = Math.round((compressed.length * 3) / 4);
    return { dataUrl: compressed, mimeType: "image/jpeg", sizeBytes: approxBytes };
  } catch {
    return { dataUrl: rawDataUrl, mimeType: file.type || "image/jpeg", sizeBytes: file.size };
  }
}

export function useLumoLiveVoice({
  modelSlug,
  historyProvider,
  onTurnCompleted,
}: UseLumoLiveVoiceOptions) {
  const [voiceTalkOpen, setVoiceTalkOpen] = useState(false);
  const [voiceOrbState, setVoiceOrbState] = useState<LiveVoiceOrbState>("idle");
  const [voiceTalkCaption, setVoiceTalkCaption] = useState(
    "Tap the orb to start talking with LUMO"
  );
  const [voicePersona, setVoicePersona] = useState<LiveVoicePersonaId>("kabir-hinglish");
  const [voiceLang, setVoiceLang] = useState<LiveVoiceLang>("hinglish");
  const [speakingMsgId, setSpeakingMsgId] = useState<string | null>(null);
  const [liveBars, setLiveBars] = useState<number[]>(() => Array(20).fill(18));

  const activeRef = useRef(false);
  const recognitionRef = useRef<any>(null);
  const abortRef = useRef<AbortController | null>(null);
  const playerRef = useRef<HTMLAudioElement | null>(null);
  const queueRef = useRef<Array<{ url?: string; text?: string }>>([]);
  const playingRef = useRef(false);
  const streamDoneRef = useRef(true);
  const restartTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const rafRef = useRef<number | null>(null);
  const ttsKeepAliveRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const clearTimers = useCallback(() => {
    if (restartTimerRef.current) {
      clearTimeout(restartTimerRef.current);
      restartTimerRef.current = null;
    }
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (ttsKeepAliveRef.current) {
      clearInterval(ttsKeepAliveRef.current);
      ttsKeepAliveRef.current = null;
    }
  }, []);

  const unlockMobileAudio = useCallback(() => {
    if (typeof window === "undefined") return;
    try {
      if (!playerRef.current) {
        playerRef.current = new Audio();
      }
      const el = playerRef.current;
      el.src = SILENT_WAV_DATA_URL;
      el.volume = 0.01;
      void el
        .play()
        .then(() => {
          el.pause();
          el.volume = 1.0;
        })
        .catch(() => {
          el.volume = 1.0;
        });
    } catch {
      // Non-fatal
    }
  }, []);

  const stopAudioOnly = useCallback(() => {
    queueRef.current = [];
    playingRef.current = false;
    if (ttsKeepAliveRef.current) {
      clearInterval(ttsKeepAliveRef.current);
      ttsKeepAliveRef.current = null;
    }
    if (playerRef.current) {
      try {
        playerRef.current.onended = null;
        playerRef.current.onerror = null;
        playerRef.current.pause();
        playerRef.current.currentTime = 0;
      } catch {
        // Ignore
      }
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingMsgId(null);
  }, []);

  const stopRecognitionOnly = useCallback(() => {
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
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  const speakBrowserFallback = useCallback(
    (text: string, onDone: () => void) => {
      if (typeof window === "undefined" || !("speechSynthesis" in window) || !text.trim()) {
        onDone();
        return;
      }
      let finished = false;
      const finishOnce = () => {
        if (finished) return;
        finished = true;
        if (ttsKeepAliveRef.current) {
          clearInterval(ttsKeepAliveRef.current);
          ttsKeepAliveRef.current = null;
        }
        onDone();
      };

      const utter = new SpeechSynthesisUtterance(text.slice(0, 1200));
      utter.lang = voiceLang === "hi" ? "hi-IN" : "en-IN";
      utter.rate = 1.0;
      utter.onend = finishOnce;
      utter.onerror = finishOnce;

      // Chrome ~15s auto-pause workaround
      if (ttsKeepAliveRef.current) clearInterval(ttsKeepAliveRef.current);
      ttsKeepAliveRef.current = setInterval(() => {
        try {
          if (window.speechSynthesis.paused) window.speechSynthesis.resume();
        } catch {
          // Ignore
        }
      }, 6000);

      setTimeout(() => {
        try {
          window.speechSynthesis.resume?.();
          window.speechSynthesis.speak(utter);
        } catch {
          finishOnce();
        }
      }, 60);
    },
    [voiceLang]
  );

  const startLiveVoiceTurnRef = useRef<() => void>(() => {});

  const scheduleNextListen = useCallback(
    (delayMs = 380) => {
      if (restartTimerRef.current) clearTimeout(restartTimerRef.current);
      if (!activeRef.current) {
        setVoiceOrbState("idle");
        return;
      }
      restartTimerRef.current = setTimeout(() => {
        if (activeRef.current) startLiveVoiceTurnRef.current();
      }, delayMs);
    },
    []
  );

  const drainQueue = useCallback(() => {
    if (playingRef.current) return;
    const next = queueRef.current.shift();
    if (!next) {
      if (streamDoneRef.current) {
        if (activeRef.current) {
          setVoiceTalkCaption("Listening… speak anytime");
          scheduleNextListen(360);
        } else {
          setVoiceOrbState("idle");
        }
      }
      return;
    }

    playingRef.current = true;
    setVoiceOrbState("speaking");

    const done = () => {
      playingRef.current = false;
      drainQueue();
    };

    if (next.url) {
      if (!playerRef.current) playerRef.current = new Audio();
      const player = playerRef.current;
      player.onended = done;
      player.onerror = () => {
        if (next.text) speakBrowserFallback(next.text, done);
        else done();
      };
      player.src = next.url;
      player.volume = 1.0;
      player.play().catch(() => {
        if (next.text) speakBrowserFallback(next.text, done);
        else done();
      });
    } else if (next.text) {
      speakBrowserFallback(next.text, done);
    } else {
      done();
    }
  }, [scheduleNextListen, speakBrowserFallback]);

  const sendLiveVoicePrompt = useCallback(
    async (spokenText: string) => {
      const clean = spokenText.trim();
      if (!clean || !activeRef.current) {
        scheduleNextListen(450);
        return;
      }

      stopAudioOnly();
      streamDoneRef.current = false;
      setVoiceOrbState("processing");
      setVoiceTalkCaption(`You: “${clean}” — LUMO is replying…`);

      const ctrl = new AbortController();
      abortRef.current = ctrl;
      let fullReply = "";

      try {
        const res = await fetch("/api/lumo/voice", {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
          body: JSON.stringify({
            action: "turn",
            transcript: clean,
            history: historyProvider().slice(-8),
            persona_id: voicePersona,
            language: voiceLang,
            model_slug: modelSlug === "lumo-argon-ultra" ? "lumo-pro" : modelSlug,
            speed: 1.0,
          }),
          signal: ctrl.signal,
        });

        if (!res.ok || !res.body) {
          const errObj = await res.json().catch(() => ({}));
          setVoiceTalkCaption(errObj?.detail || "Connection hiccup — listening again…");
          streamDoneRef.current = true;
          scheduleNextListen(900);
          return;
        }

        await consumeSseStream(
          res.body,
          ({ event, data }) => {
            if (!activeRef.current) return;
            const payloadStr = data.trim();
            if (!payloadStr || payloadStr === "[DONE]") return;
            try {
              const parsed = JSON.parse(payloadStr);
              if (event === "token" && typeof parsed.delta === "string") {
                fullReply += parsed.delta;
                const preview = fullReply.replace(/[#*_`]/g, "").trim();
                setVoiceTalkCaption(
                  preview.length > 180 ? `${preview.slice(0, 180)}…` : preview
                );
              } else if (event === "speech_chunk") {
                const url =
                  typeof parsed.audio_data_url === "string" && parsed.audio_data_url
                    ? parsed.audio_data_url
                    : undefined;
                const text =
                  typeof parsed.spoken_text === "string" ? parsed.spoken_text : undefined;
                if (url || text) {
                  queueRef.current.push({ url, text });
                  drainQueue();
                }
              } else if (event === "error") {
                setVoiceTalkCaption(parsed.error || "Voice error — tap orb to continue");
              } else if (event === "done") {
                const committed = String(parsed.full_text || fullReply).trim();
                if (committed && onTurnCompleted) {
                  onTurnCompleted(clean, committed);
                }
              }
            } catch {
              // Ignore non-JSON frames
            }
          },
          ctrl.signal
        );
      } catch (err) {
        if ((err as Error)?.name !== "AbortError" && activeRef.current) {
          setVoiceTalkCaption("Reconnecting… speak anytime");
        }
      } finally {
        abortRef.current = null;
        streamDoneRef.current = true;
        if (!playingRef.current && queueRef.current.length === 0) {
          scheduleNextListen(450);
        }
      }
    },
    [
      drainQueue,
      historyProvider,
      modelSlug,
      onTurnCompleted,
      scheduleNextListen,
      stopAudioOnly,
      voiceLang,
      voicePersona,
    ]
  );

  const startLiveVoiceTurn = useCallback(() => {
    const SpeechRec =
      typeof window !== "undefined" &&
      ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition);

    if (!SpeechRec) {
      setVoiceOrbState("error");
      setVoiceTalkCaption("Speech recognition is not supported in this browser. Try Chrome.");
      return;
    }

    clearTimers();
    abortRef.current?.abort();
    stopAudioOnly();
    stopRecognitionOnly();
    unlockMobileAudio();

    activeRef.current = true;
    setVoiceOrbState("listening");
    setVoiceTalkCaption("Listening… speak clearly now");

    let waveTick = 0;
    const animateWave = () => {
      if (!activeRef.current) return;
      waveTick += 0.2;
      const bars: number[] = [];
      for (let b = 0; b < 20; b++) {
        bars.push(Math.round(22 + Math.abs(Math.sin(waveTick + b * 0.45)) * 68));
      }
      setLiveBars(bars);
      rafRef.current = requestAnimationFrame(animateWave);
    };
    animateWave();

    const rec = new SpeechRec();
    rec.continuous = false;
    rec.interimResults = true;
    rec.lang = voiceLang === "hi" ? "hi-IN" : voiceLang === "en" ? "en-US" : "en-IN";

    let finalSpoken = "";
    let lastInterim = "";
    let handledEnd = false;

    rec.onresult = (event: any) => {
      let interim = "";
      for (let i = 0; i < event.results.length; i++) {
        const t = event.results[i][0]?.transcript || "";
        if (event.results[i].isFinal) finalSpoken += t + " ";
        else interim += t;
      }
      if (interim.trim()) lastInterim = interim.trim();
      const display = (finalSpoken + interim).trim();
      if (display) setVoiceTalkCaption(`“${display}”`);
    };

    rec.onerror = (ev: any) => {
      const errCode = String(ev?.error || "unknown");
      if (errCode === "not-allowed" || errCode === "service-not-allowed") {
        handledEnd = true;
        activeRef.current = false;
        stopRecognitionOnly();
        setVoiceOrbState("error");
        setVoiceTalkCaption("Microphone permission denied. Allow mic in browser settings.");
      }
      // For no-speech / aborted, let onend perform a single debounced restart
    };

    rec.onend = () => {
      if (handledEnd) return;
      handledEnd = true;
      stopRecognitionOnly();
      const spoken = (finalSpoken.trim() || lastInterim.trim()).trim();

      if (!activeRef.current) {
        setVoiceOrbState("idle");
        setVoiceTalkCaption("Tap the orb to speak");
        return;
      }
      if (!spoken) {
        setVoiceTalkCaption("Listening… speak anytime");
        scheduleNextListen(450);
        return;
      }
      void sendLiveVoicePrompt(spoken);
    };

    recognitionRef.current = rec;
    try {
      rec.start();
    } catch {
      handledEnd = true;
      stopRecognitionOnly();
      scheduleNextListen(600);
    }
  }, [
    clearTimers,
    scheduleNextListen,
    sendLiveVoicePrompt,
    stopAudioOnly,
    stopRecognitionOnly,
    unlockMobileAudio,
    voiceLang,
  ]);

  useEffect(() => {
    startLiveVoiceTurnRef.current = startLiveVoiceTurn;
  }, [startLiveVoiceTurn]);

  const bargeInOrToggleOrb = useCallback(() => {
    if (voiceOrbState === "speaking" || voiceOrbState === "processing") {
      // Instant barge-in: cut off LUMO and start listening immediately
      abortRef.current?.abort();
      stopAudioOnly();
      startLiveVoiceTurn();
    } else if (voiceOrbState === "listening") {
      activeRef.current = false;
      clearTimers();
      stopRecognitionOnly();
      setVoiceOrbState("idle");
      setVoiceTalkCaption("Paused — tap the orb to speak");
    } else {
      startLiveVoiceTurn();
    }
  }, [clearTimers, startLiveVoiceTurn, stopAudioOnly, stopRecognitionOnly, voiceOrbState]);

  const closeVoiceTalk = useCallback(() => {
    activeRef.current = false;
    clearTimers();
    abortRef.current?.abort();
    stopRecognitionOnly();
    stopAudioOnly();
    setVoiceTalkOpen(false);
    setVoiceOrbState("idle");
  }, [clearTimers, stopAudioOnly, stopRecognitionOnly]);

  /**
   * Realistic Neural Read-Aloud for any chat message bubble (speaker icon).
   * Calls /api/lumo/voice (action: synthesize) -> plays realistic neural MP3,
   * with automatic fallback to browser SpeechSynthesis if offline.
   */
  const speakMessage = useCallback(
    async (text: string, msgId?: string) => {
      stopAudioOnly();
      unlockMobileAudio();

      const clean = text
        .replace(FENCE_STRIP_RE, " Code snippet on screen. ")
        .replace(/[#*_`>]/g, "")
        .slice(0, 1800)
        .trim();
      if (!clean) return;

      if (msgId) setSpeakingMsgId(msgId);
      setVoiceOrbState("speaking");

      try {
        const res = await fetch("/api/lumo/voice", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            action: "synthesize",
            text: clean,
            persona_id: voicePersona,
            language: voiceLang,
            speed: 1.0,
          }),
        });
        const data = await res.json().catch(() => null);
        if (res.ok && typeof data?.data_url === "string" && data.data_url) {
          if (!playerRef.current) playerRef.current = new Audio();
          const player = playerRef.current;
          player.onended = () => {
            setSpeakingMsgId(null);
            setVoiceOrbState("idle");
          };
          player.onerror = () => {
            speakBrowserFallback(clean, () => {
              setSpeakingMsgId(null);
              setVoiceOrbState("idle");
            });
          };
          player.src = data.data_url;
          player.volume = 1.0;
          await player.play();
          return;
        }
      } catch {
        // Fall back to browser SpeechSynthesis
      }

      speakBrowserFallback(clean, () => {
        setSpeakingMsgId(null);
        setVoiceOrbState("idle");
      });
    },
    [speakBrowserFallback, stopAudioOnly, unlockMobileAudio, voiceLang, voicePersona]
  );

  const stopSpeaking = useCallback(() => {
    stopAudioOnly();
    setVoiceOrbState("idle");
  }, [stopAudioOnly]);

  useEffect(() => {
    return () => {
      activeRef.current = false;
      clearTimers();
      abortRef.current?.abort();
      stopRecognitionOnly();
      stopAudioOnly();
    };
  }, [clearTimers, stopAudioOnly, stopRecognitionOnly]);

  return {
    voiceTalkOpen,
    setVoiceTalkOpen,
    voiceOrbState,
    voiceTalkCaption,
    voicePersona,
    setVoicePersona,
    voiceLang,
    setVoiceLang,
    speakingMsgId,
    liveBars,
    startLiveVoiceTurn,
    bargeInOrToggleOrb,
    closeVoiceTalk,
    speakMessage,
    stopSpeaking,
  };
}
