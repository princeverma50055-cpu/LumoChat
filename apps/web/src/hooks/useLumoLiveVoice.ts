"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { consumeSseStream } from "../lib/sse";
import {
  getAvatarProfile,
  type AvatarId,
} from "../components/voice/LumoLivingAvatars";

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

export type DetectedEmotion =
  | "Conversational"
  | "Frustrated"
  | "Stressed"
  | "Excited"
  | "Urgent"
  | "Curious";

export interface LiveVoiceTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  emotion?: DetectedEmotion;
  avatarId?: AvatarId;
  latencyMs?: number;
  timestamp: number;
}

interface UseLumoLiveVoiceOptions {
  modelSlug: string;
  historyProvider: () => Array<{ role: string; content: string }>;
  onTurnCompleted?: (userText: string, assistantText: string) => void;
}

const SILENT_WAV_DATA_URL =
  "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";

const FENCE_STRIP_RE = /```[\s\S]*?```/g;

function detectEmotionAndTone(text: string): {
  emotion: DetectedEmotion;
  toneGuide: string;
  rateDelta: number;
  pitchDelta: number;
} {
  const t = text.toLowerCase();
  if (/(gussa|angry|bakwas|bekar|frustrat|nahi chal|kaam nahi|hate|worst|irritat|dimag kharab)/.test(t)) {
    return {
      emotion: "Frustrated",
      toneGuide:
        "User sounds frustrated. Stay super calm, validate warmly in 4 words, and jump straight to the crisp fix.",
      rateDelta: -0.03,
      pitchDelta: -0.02,
    };
  }
  if (/(sad|dukhi|akela|tension|stress|worried|pareshan|dar|scared|tired|thak|cry)/.test(t)) {
    return {
      emotion: "Stressed",
      toneGuide:
        "User sounds stressed or low. Be genuinely comforting, warm, gentle, and reassuring like a close friend.",
      rateDelta: -0.05,
      pitchDelta: -0.02,
    };
  }
  if (/(awesome|mast|badhiya|great|happy|khush|wow|shandar|love|excited|maza|yay|congrats)/.test(t)) {
    return {
      emotion: "Excited",
      toneGuide: "User is excited and happy! Match their upbeat joy naturally.",
      rateDelta: 0.04,
      pitchDelta: 0.04,
    };
  }
  if (/(jaldi|urgent|fast|quick|abhi|turant|asap|fatafat)/.test(t)) {
    return {
      emotion: "Urgent",
      toneGuide: "User wants a super fast answer. Keep it to 1-2 short punchy spoken sentences.",
      rateDelta: 0.06,
      pitchDelta: 0.0,
    };
  }
  if (/(\?|kaise|kyun|kya|what|why|how|explain|samjhao|batao)/.test(t)) {
    return {
      emotion: "Curious",
      toneGuide: "User is curious. Explain crystal-clearly in easy spoken words with one vivid example.",
      rateDelta: 0.0,
      pitchDelta: 0.01,
    };
  }
  return {
    emotion: "Conversational",
    toneGuide: "Respond warmly and naturally like a realistic, intelligent human companion.",
    rateDelta: 0.0,
    pitchDelta: 0.0,
  };
}

function cleanTextForSpeech(raw: string): string {
  return raw
    .replace(FENCE_STRIP_RE, " Code snippet is on screen. ")
    .replace(/https?:\/\/\S+/g, "link")
    .replace(/[#*_`>~|]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function selectBestVoiceForAvatar(
  voices: SpeechSynthesisVoice[],
  lang: LiveVoiceLang,
  avatarId: AvatarId
): SpeechSynthesisVoice | null {
  if (!voices.length) return null;
  const profile = getAvatarProfile(avatarId);
  const wantFemale = profile.defaultGender === "female";
  const wantIndian = lang === "hi" || lang === "hinglish" || lang === "auto";
  const targetPrefix = lang === "hi" ? "hi" : "en";

  const scored = voices.map((v) => {
    const name = v.name.toLowerCase();
    const vLang = v.lang.toLowerCase();
    let score = 0;
    if (vLang.startsWith(targetPrefix)) score += 6;
    if (wantIndian && (vLang.includes("in") || name.includes("india"))) score += 7;
    if (/(google|natural|neural|online|enhanced|premium)/.test(name)) score += 6;
    if (wantFemale && /(female|swara|heera|neerja|aditi|priya|ananya|aria|samantha|zira|kalpana)/.test(name)) {
      score += 5;
    }
    if (!wantFemale && /(male|madhur|prabhat|ravi|kabir|daniel|alex|david|guy|hemant)/.test(name)) {
      score += 5;
    }
    return { v, score };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored[0]?.v || voices[0];
}

/**
 * Compresses large phone camera photos/screenshots client-side to JPEG (~150-800 KB)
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
    return { dataUrl: rawDataUrl, mimeType: file.type || "image/jpeg", sizeBytes: file.size };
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
    "Tap Mochi Panda to start talking"
  );
  const [selectedAvatar, setSelectedAvatar] = useState<AvatarId>("panda");
  const [voicePersona, setVoicePersona] = useState<LiveVoicePersonaId>("kabir-hinglish");
  const [voiceLang, setVoiceLang] = useState<LiveVoiceLang>("hinglish");
  const [speakingMsgId, setSpeakingMsgId] = useState<string | null>(null);
  const [liveBars, setLiveBars] = useState<number[]>(() => Array(20).fill(18));

  // Pro Live Avatar & Sync States
  const [detectedEmotion, setDetectedEmotion] = useState<DetectedEmotion>("Conversational");
  const [handsFree, setHandsFree] = useState(true);
  const [voiceSpeed, setVoiceSpeed] = useState(1.0);
  const [voiceTurns, setVoiceTurns] = useState<LiveVoiceTurn[]>([]);
  const [interimTranscript, setInterimTranscript] = useState("");
  const [currentReplyText, setCurrentReplyText] = useState("");
  const [activeWordIndex, setActiveWordIndex] = useState(-1);
  const [lipSyncLevel, setLipSyncLevel] = useState(0);
  const [energyLevel, setEnergyLevel] = useState(0);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const activeRef = useRef(false);
  const handsFreeRef = useRef(handsFree);
  const avatarRef = useRef<AvatarId>(selectedAvatar);
  const emotionTuningRef = useRef({ rateDelta: 0, pitchDelta: 0 });
  const recognitionRef = useRef<any>(null);
  const abortRef = useRef<AbortController | null>(null);
  const playerRef = useRef<HTMLAudioElement | null>(null);
  const queueRef = useRef<Array<{ text: string; url?: string }>>([]);
  const playingRef = useRef(false);
  const streamDoneRef = useRef(true);
  const restartTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const silenceCommitTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const rafRef = useRef<number | null>(null);
  const lipRafRef = useRef<number | null>(null);
  const ttsKeepAliveRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const speechPulseRef = useRef(0.25);

  useEffect(() => {
    handsFreeRef.current = handsFree;
  }, [handsFree]);

  useEffect(() => {
    avatarRef.current = selectedAvatar;
  }, [selectedAvatar]);

  // Preload browser speech synthesis voices immediately
  useEffect(() => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.getVoices();
      const onVoices = () => window.speechSynthesis.getVoices();
      window.speechSynthesis.addEventListener?.("voiceschanged", onVoices);
      return () => window.speechSynthesis.removeEventListener?.("voiceschanged", onVoices);
    }
  }, []);

  const stopWaveAndLipSync = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (lipRafRef.current) {
      cancelAnimationFrame(lipRafRef.current);
      lipRafRef.current = null;
    }
    setLipSyncLevel(0);
    setEnergyLevel(0);
    setLiveBars(Array(20).fill(16));
  }, []);

  // Safe hardware-free visualizer (NEVER locks Android Chrome microphone!)
  const startReactiveWave = useCallback((mode: "listening" | "speaking") => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    let tick = 0;

    const frame = () => {
      if (!activeRef.current && mode === "listening") return;
      tick += mode === "speaking" ? 0.32 : 0.19;
      speechPulseRef.current = Math.max(0.22, speechPulseRef.current * 0.94);

      const amp = mode === "speaking" ? 0.72 + Math.sin(tick * 1.9) * 0.25 : speechPulseRef.current;
      const bars: number[] = [];
      for (let i = 0; i < 20; i++) {
        const centerWeight = 1 - Math.abs(i - 9.5) / 11.5;
        const h = Math.round(
          16 + (Math.abs(Math.sin(tick + i * 0.55)) * 74 * amp * (0.55 + centerWeight * 0.55))
        );
        bars.push(Math.max(14, Math.min(96, h)));
      }
      setLiveBars(bars);
      setEnergyLevel(Math.min(1, amp));

      if (mode === "speaking") {
        // Organic syllable lip-sync cadence
        const syllable =
          Math.abs(Math.sin(tick * 2.3)) * 0.65 + Math.abs(Math.sin(tick * 4.1)) * 0.35;
        setLipSyncLevel(Math.max(0.15, Math.min(1, syllable)));
      } else {
        setLipSyncLevel(0);
      }
      rafRef.current = requestAnimationFrame(frame);
    };
    frame();
  }, []);

  const clearTimers = useCallback(() => {
    if (restartTimerRef.current) {
      clearTimeout(restartTimerRef.current);
      restartTimerRef.current = null;
    }
    if (silenceCommitTimerRef.current) {
      clearTimeout(silenceCommitTimerRef.current);
      silenceCommitTimerRef.current = null;
    }
    if (ttsKeepAliveRef.current) {
      clearInterval(ttsKeepAliveRef.current);
      ttsKeepAliveRef.current = null;
    }
    stopWaveAndLipSync();
  }, [stopWaveAndLipSync]);

  const unlockMobileAudio = useCallback(() => {
    if (typeof window === "undefined") return;
    try {
      if (!playerRef.current) playerRef.current = new Audio();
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

      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(" ");
        u.volume = 0;
        window.speechSynthesis.speak(u);
      }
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
    setLipSyncLevel(0);
    setActiveWordIndex(-1);
  }, []);

  const stopRecognitionOnly = useCallback(() => {
    if (silenceCommitTimerRef.current) {
      clearTimeout(silenceCommitTimerRef.current);
      silenceCommitTimerRef.current = null;
    }
    if (recognitionRef.current) {
      try {
        recognitionRef.current.onend = null;
        recognitionRef.current.onerror = null;
        recognitionRef.current.onresult = null;
        recognitionRef.current.stop();
      } catch {
        // Ignore
      }
      recognitionRef.current = null;
    }
  }, []);

  const startLiveVoiceTurnRef = useRef<() => void>(() => {});

  const scheduleNextListen = useCallback(
    (delayMs = 340) => {
      if (restartTimerRef.current) clearTimeout(restartTimerRef.current);
      if (!activeRef.current || !handsFreeRef.current) {
        stopWaveAndLipSync();
        setVoiceOrbState("idle");
        setVoiceTalkCaption(`Tap ${getAvatarProfile(avatarRef.current).name} to talk`);
        return;
      }
      restartTimerRef.current = setTimeout(() => {
        if (activeRef.current && handsFreeRef.current) {
          startLiveVoiceTurnRef.current();
        }
      }, delayMs);
    },
    [stopWaveAndLipSync]
  );

  const speakSingleChunk = useCallback(
    (chunkText: string, onDone: () => void) => {
      const clean = cleanTextForSpeech(chunkText);
      if (typeof window === "undefined" || !("speechSynthesis" in window) || !clean) {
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

      const profile = getAvatarProfile(avatarRef.current);
      const emo = emotionTuningRef.current;
      const utter = new SpeechSynthesisUtterance(clean.slice(0, 650));
      utter.lang = voiceLang === "hi" ? "hi-IN" : voiceLang === "en" ? "en-US" : "en-IN";
      utter.rate = Math.max(0.82, Math.min(1.32, profile.defaultRate * voiceSpeed + emo.rateDelta));
      utter.pitch = Math.max(0.75, Math.min(1.35, profile.defaultPitch + emo.pitchDelta));

      const voices = window.speechSynthesis.getVoices();
      const chosen = selectBestVoiceForAvatar(voices, voiceLang, avatarRef.current);
      if (chosen) utter.voice = chosen;

      // Word boundary karaoke sync (where supported)
      utter.onboundary = (e) => {
        if (e.name === "word") {
          const upto = clean.slice(0, e.charIndex + 1).trim();
          const idx = upto ? upto.split(/\s+/).length - 1 : 0;
          setActiveWordIndex(idx);
          speechPulseRef.current = 0.95;
        }
      };

      utter.onend = finishOnce;
      utter.onerror = finishOnce;

      // Android/Chrome safety watchdog in case onend drops
      const estDurationMs = Math.max(3500, clean.length * 95);
      const safetyTimer = setTimeout(finishOnce, estDurationMs + 2500);

      const wrappedDone = () => {
        clearTimeout(safetyTimer);
        finishOnce();
      };
      utter.onend = wrappedDone;
      utter.onerror = wrappedDone;

      if (ttsKeepAliveRef.current) clearInterval(ttsKeepAliveRef.current);
      ttsKeepAliveRef.current = setInterval(() => {
        try {
          if (window.speechSynthesis.paused) window.speechSynthesis.resume();
        } catch {
          // Ignore
        }
      }, 4500);

      try {
        window.speechSynthesis.resume?.();
        window.speechSynthesis.speak(utter);
      } catch {
        wrappedDone();
      }
    },
    [voiceLang, voiceSpeed]
  );

  const drainQueue = useCallback(() => {
    if (playingRef.current) return;
    const next = queueRef.current.shift();
    if (!next) {
      if (streamDoneRef.current) {
        stopWaveAndLipSync();
        if (activeRef.current && handsFreeRef.current) {
          setVoiceTalkCaption("Listening… speak anytime");
          scheduleNextListen(320);
        } else {
          setVoiceOrbState("idle");
        }
      }
      return;
    }

    playingRef.current = true;
    setVoiceOrbState("speaking");
    startReactiveWave("speaking");

    const done = () => {
      playingRef.current = false;
      drainQueue();
    };

    if (next.url) {
      if (!playerRef.current) playerRef.current = new Audio();
      const player = playerRef.current;
      player.onended = done;
      player.onerror = () => speakSingleChunk(next.text, done);
      player.src = next.url;
      player.volume = 1.0;
      player.play().catch(() => speakSingleChunk(next.text, done));
    } else {
      speakSingleChunk(next.text, done);
    }
  }, [scheduleNextListen, speakSingleChunk, startReactiveWave, stopWaveAndLipSync]);

  /**
   * Ultra-Fast Direct Streaming Voice Pipeline:
   * Streams directly from /api/lumo (fast path) and starts speaking
   * the VERY FIRST sentence immediately while the rest is still generating!
   */
  const sendLiveVoicePrompt = useCallback(
    async (spokenText: string) => {
      const clean = spokenText.trim();
      if (!clean) {
        scheduleNextListen(400);
        return;
      }

      const startedAt = performance.now();
      const emo = detectEmotionAndTone(clean);
      const profile = getAvatarProfile(avatarRef.current);

      setVoiceError(null);
      setDetectedEmotion(emo.emotion);
      setInterimTranscript("");
      setCurrentReplyText("");
      setActiveWordIndex(-1);
      emotionTuningRef.current = { rateDelta: emo.rateDelta, pitchDelta: emo.pitchDelta };

      setVoiceTurns((prev) => [
        ...prev.slice(-18),
        {
          id: `u-${Date.now()}`,
          role: "user",
          text: clean,
          emotion: emo.emotion,
          timestamp: Date.now(),
        },
      ]);

      stopAudioOnly();
      streamDoneRef.current = false;
      setVoiceOrbState("processing");
      setVoiceTalkCaption(`${profile.name} is thinking…`);

      const ctrl = new AbortController();
      abortRef.current = ctrl;

      const langInstruction =
        voiceLang === "hi"
          ? "Reply in natural warm Hindi."
          : voiceLang === "en"
          ? "Reply in crisp natural English."
          : "Match the user's language naturally (Hinglish, Hindi, or English).";

      const voiceSystemPrompt = [
        profile.personaPrompt,
        emo.toneGuide,
        langInstruction,
        "LIVE VOICE RULES: Reply in 2 to 4 vivid, human-like spoken sentences. Start with a quick direct answer in sentence 1 so speech feels instant. Never use markdown tables, bullet asterisks, or raw URLs.",
      ].join(" ");

      let fullReply = "";
      let sentenceBuf = "";
      let firstTokenRecorded = false;

      const flushCompletedSentences = (forceFlush = false) => {
        const cleanedBuf = sentenceBuf;
        if (forceFlush) {
          const rem = cleanTextForSpeech(cleanedBuf);
          if (rem) {
            queueRef.current.push({ text: rem });
            drainQueue();
          }
          sentenceBuf = "";
          return;
        }
        // Flush as soon as a sentence ends (minimum 16 chars for natural prosody)
        const match = cleanedBuf.match(/^([\s\S]{16,}?[.!?।|\n]+)\s*/);
        if (match) {
          const ready = cleanTextForSpeech(match[1]);
          sentenceBuf = cleanedBuf.slice(match[0].length);
          if (ready) {
            queueRef.current.push({ text: ready });
            drainQueue();
          }
        }
      };

      try {
        // Fast low-latency route: prefer lumo-lite for instant voice unless user explicitly wants pro
        const fastModel = modelSlug === "lumo-pro-ultra" ? "lumo-lite" : modelSlug || "lumo-lite";

        const res = await fetch("/api/lumo", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream, application/json",
          },
          signal: ctrl.signal,
          body: JSON.stringify({
            model: fastModel,
            stream: true,
            messages: [
              { role: "system", content: voiceSystemPrompt },
              ...historyProvider().slice(-6),
              ...voiceTurns.slice(-4).map((t) => ({ role: t.role, content: t.text })),
              { role: "user", content: clean },
            ],
          }),
        });

        if (!res.ok) {
          throw new Error(`Voice server status ${res.status}`);
        }

        const contentType = res.headers.get("content-type") || "";

        if (contentType.includes("text/event-stream") && res.body) {
          await consumeSseStream(
            res.body,
            ({ event, data }) => {
              const payload = data.trim();
              if (!payload || payload === "[DONE]") return;
              try {
                const parsed = JSON.parse(payload);
                const delta =
                  parsed?.delta ||
                  parsed?.token ||
                  parsed?.choices?.[0]?.delta?.content ||
                  (event === "message" && typeof parsed?.content === "string"
                    ? parsed.content
                    : "");

                if (typeof delta === "string" && delta) {
                  if (!firstTokenRecorded) {
                    firstTokenRecorded = true;
                    setLatencyMs(Math.round(performance.now() - startedAt));
                  }
                  fullReply += delta;
                  sentenceBuf += delta;
                  const cleanDisplay = cleanTextForSpeech(fullReply);
                  setCurrentReplyText(cleanDisplay);
                  setVoiceTalkCaption(
                    cleanDisplay.length > 180 ? `${cleanDisplay.slice(-180)}` : cleanDisplay
                  );
                  flushCompletedSentences(false);
                } else if (event === "done" && typeof parsed?.full_text === "string" && !fullReply) {
                  fullReply = parsed.full_text;
                  sentenceBuf = fullReply;
                  setCurrentReplyText(cleanTextForSpeech(fullReply));
                }
              } catch {
                // Plain text SSE chunk fallback
                if (!payload.startsWith("{")) {
                  fullReply += payload;
                  sentenceBuf += payload;
                  setCurrentReplyText(cleanTextForSpeech(fullReply));
                  flushCompletedSentences(false);
                }
              }
            },
            ctrl.signal,
            { stallTimeoutMs: 14_000 }
          );
        } else {
          // Non-streaming JSON response
          const data = await res.json().catch(() => ({}));
          const text = String(
            data?.reply ||
              data?.content ||
              data?.message?.content ||
              data?.choices?.[0]?.message?.content ||
              ""
          ).trim();
          if (text) {
            setLatencyMs(Math.round(performance.now() - startedAt));
            fullReply = text;
            sentenceBuf = text;
            const cleanDisplay = cleanTextForSpeech(fullReply);
            setCurrentReplyText(cleanDisplay);
            setVoiceTalkCaption(cleanDisplay);
          }
        }

        const finalText = cleanTextForSpeech(fullReply);
        if (finalText) {
          flushCompletedSentences(true);
          setVoiceTurns((prev) => [
            ...prev.slice(-18),
            {
              id: `a-${Date.now()}`,
              role: "assistant",
              text: finalText,
              avatarId: avatarRef.current,
              latencyMs: Math.round(performance.now() - startedAt),
              timestamp: Date.now(),
            },
          ]);
          onTurnCompleted?.(clean, finalText);
        } else {
          const fallback = "Main sun raha hoon! Ek baar thoda clear bolkar try karo.";
          setCurrentReplyText(fallback);
          setVoiceTalkCaption(fallback);
          queueRef.current.push({ text: fallback });
          drainQueue();
        }
      } catch (err) {
        if ((err as Error)?.name !== "AbortError") {
          setVoiceError("Network slow hai — dobara tap karke bolo ya neeche type karo.");
          setVoiceOrbState("error");
          setVoiceTalkCaption("Connection hiccup — tap avatar to retry");
        }
      } finally {
        abortRef.current = null;
        streamDoneRef.current = true;
        if (!playingRef.current && queueRef.current.length === 0) {
          scheduleNextListen(420);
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
      voiceTurns,
    ]
  );

  const startLiveVoiceTurn = useCallback(() => {
    const SpeechRec =
      typeof window !== "undefined" &&
      ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition);

    if (!SpeechRec) {
      setVoiceOrbState("error");
      setVoiceError("Browser mic STT unsupported hai — Chrome use karo ya neeche type karke bolo.");
      setVoiceTalkCaption("Use quick text bar below to talk with avatar");
      return;
    }

    clearTimers();
    abortRef.current?.abort();
    stopAudioOnly();
    stopRecognitionOnly();
    unlockMobileAudio();

    setVoiceError(null);
    setInterimTranscript("");
    activeRef.current = true;
    setVoiceOrbState("listening");
    setVoiceTalkCaption(`${getAvatarProfile(avatarRef.current).name} sun raha hai… bolo!`);
    startReactiveWave("listening");

    const rec = new SpeechRec();
    rec.continuous = false;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    rec.lang = voiceLang === "hi" ? "hi-IN" : voiceLang === "en" ? "en-US" : "en-IN";

    let finalSpoken = "";
    let lastInterim = "";
    let handledEnd = false;

    const commitNow = () => {
      if (handledEnd) return;
      handledEnd = true;
      stopRecognitionOnly();
      const spoken = (finalSpoken.trim() || lastInterim.trim()).trim();

      if (!activeRef.current) {
        stopWaveAndLipSync();
        setVoiceOrbState("idle");
        return;
      }
      if (!spoken) {
        setVoiceTalkCaption("Awaaz clear nahi aayi — phir se bolo ya tap karo");
        scheduleNextListen(450);
        return;
      }
      void sendLiveVoicePrompt(spoken);
    };

    rec.onresult = (event: any) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const t = event.results[i][0]?.transcript || "";
        if (event.results[i].isFinal) finalSpoken += t + " ";
        else interim += t;
      }
      if (interim.trim()) lastInterim = interim.trim();
      const liveText = (finalSpoken + interim).trim();
      if (liveText) {
        speechPulseRef.current = 0.98;
        setInterimTranscript(liveText);
        setVoiceTalkCaption(`“${liveText}”`);

        // Smart 1.15s silence commit: eliminates Android Chrome 5-second end-of-speech lag!
        if (silenceCommitTimerRef.current) clearTimeout(silenceCommitTimerRef.current);
        silenceCommitTimerRef.current = setTimeout(() => {
          try {
            rec.stop();
          } catch {
            commitNow();
          }
        }, 1150);
      }
    };

    rec.onerror = (ev: any) => {
      const errCode = String(ev?.error || "unknown");
      if (errCode === "not-allowed" || errCode === "service-not-allowed") {
        handledEnd = true;
        activeRef.current = false;
        stopRecognitionOnly();
        stopWaveAndLipSync();
        setVoiceOrbState("error");
        setVoiceError("Mic permission blocked hai — Chrome address bar se Allow karo.");
        setVoiceTalkCaption("Microphone blocked");
      }
    };

    rec.onend = commitNow;

    recognitionRef.current = rec;
    try {
      rec.start();
    } catch {
      handledEnd = true;
      stopRecognitionOnly();
      scheduleNextListen(500);
    }
  }, [
    clearTimers,
    scheduleNextListen,
    sendLiveVoicePrompt,
    startReactiveWave,
    stopAudioOnly,
    stopRecognitionOnly,
    stopWaveAndLipSync,
    unlockMobileAudio,
    voiceLang,
  ]);

  useEffect(() => {
    startLiveVoiceTurnRef.current = startLiveVoiceTurn;
  }, [startLiveVoiceTurn]);

  const sendTypedVoiceMessage = useCallback(
    (text: string) => {
      const clean = text.trim();
      if (!clean) return;
      unlockMobileAudio();
      stopRecognitionOnly();
      activeRef.current = true;
      void sendLiveVoicePrompt(clean);
    },
    [sendLiveVoicePrompt, stopRecognitionOnly, unlockMobileAudio]
  );

  const bargeInOrToggleOrb = useCallback(() => {
    unlockMobileAudio();
    if (voiceOrbState === "speaking" || voiceOrbState === "processing") {
      // Instant barge-in: cut off avatar and start listening immediately
      abortRef.current?.abort();
      stopAudioOnly();
      startLiveVoiceTurn();
    } else if (voiceOrbState === "listening") {
      activeRef.current = false;
      clearTimers();
      stopRecognitionOnly();
      setVoiceOrbState("idle");
      setVoiceTalkCaption(`Paused — tap ${getAvatarProfile(avatarRef.current).name} to speak`);
    } else {
      startLiveVoiceTurn();
    }
  }, [
    clearTimers,
    startLiveVoiceTurn,
    stopAudioOnly,
    stopRecognitionOnly,
    unlockMobileAudio,
    voiceOrbState,
  ]);

  const closeVoiceTalk = useCallback(() => {
    activeRef.current = false;
    clearTimers();
    abortRef.current?.abort();
    stopRecognitionOnly();
    stopAudioOnly();
    setVoiceTalkOpen(false);
    setVoiceOrbState("idle");
  }, [clearTimers, stopAudioOnly, stopRecognitionOnly]);

  const speakMessage = useCallback(
    async (text: string, msgId?: string) => {
      stopAudioOnly();
      unlockMobileAudio();
      const clean = cleanTextForSpeech(text).slice(0, 1500);
      if (!clean) return;
      if (msgId) setSpeakingMsgId(msgId);
      setVoiceOrbState("speaking");
      speakSingleChunk(clean, () => {
        setSpeakingMsgId(null);
        setVoiceOrbState("idle");
      });
    },
    [speakSingleChunk, stopAudioOnly, unlockMobileAudio]
  );

  const stopSpeaking = useCallback(() => {
    stopAudioOnly();
    stopWaveAndLipSync();
    setVoiceOrbState("idle");
  }, [stopAudioOnly, stopWaveAndLipSync]);

  const clearVoiceTurns = useCallback(() => {
    setVoiceTurns([]);
    setCurrentReplyText("");
    setInterimTranscript("");
  }, []);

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
    selectedAvatar,
    setSelectedAvatar,
    voicePersona,
    setVoicePersona,
    voiceLang,
    setVoiceLang,
    speakingMsgId,
    liveBars,
    detectedEmotion,
    handsFree,
    setHandsFree,
    voiceSpeed,
    setVoiceSpeed,
    voiceTurns,
    interimTranscript,
    currentReplyText,
    activeWordIndex,
    lipSyncLevel,
    energyLevel,
    latencyMs,
    voiceError,
    clearVoiceTurns,
    startLiveVoiceTurn,
    sendTypedVoiceMessage,
    bargeInOrToggleOrb,
    closeVoiceTalk,
    speakMessage,
    stopSpeaking,
  };
}
