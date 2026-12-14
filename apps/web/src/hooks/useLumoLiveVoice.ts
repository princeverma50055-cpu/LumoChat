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

const PERSONA_TUNING: Record<
  LiveVoicePersonaId,
  { gender: "male" | "female"; rate: number; pitch: number; styleHint: string }
> = {
  "kabir-hinglish": {
    gender: "male",
    rate: 1.02,
    pitch: 0.98,
    styleHint: "Speak like Kabir — a warm, sharp, friendly Indian tech companion in natural Hinglish.",
  },
  "meera-hi": {
    gender: "female",
    rate: 0.98,
    pitch: 1.06,
    styleHint: "Speak like Meera — empathetic, articulate, and warm in natural Hindi/Hinglish.",
  },
  "aria-en": {
    gender: "female",
    rate: 1.02,
    pitch: 1.04,
    styleHint: "Speak like Aria — crisp, expressive, human-like English.",
  },
  "nova-pro": {
    gender: "female",
    rate: 1.05,
    pitch: 1.0,
    styleHint: "Speak like Nova — confident, executive, concise, and high-clarity.",
  },
  "atlas-calm": {
    gender: "male",
    rate: 0.94,
    pitch: 0.92,
    styleHint: "Speak like Atlas — calm, grounded, reassuring, and thoughtful.",
  },
};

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
        "The user sounds frustrated. Stay calm, validate briefly like a caring human, skip excuses, and give a clear direct fix.",
      rateDelta: -0.04,
      pitchDelta: -0.03,
    };
  }
  if (/(sad|dukhi|akela|tension|stress|worried|pareshan|dar|scared|tired|thak|cry|depress)/.test(t)) {
    return {
      emotion: "Stressed",
      toneGuide:
        "The user sounds stressed or low. Respond with genuine warmth, gentle human empathy, and calm reassurance.",
      rateDelta: -0.06,
      pitchDelta: -0.02,
    };
  }
  if (/(awesome|mast|badhiya|great|happy|khush|wow|shandar|love|excited|maza|yay|congrats)/.test(t)) {
    return {
      emotion: "Excited",
      toneGuide:
        "The user is happy and energized. Match their upbeat energy warmly and naturally.",
      rateDelta: 0.04,
      pitchDelta: 0.04,
    };
  }
  if (/(jaldi|urgent|fast|quick|abhi|turant|asap|fatafat)/.test(t)) {
    return {
      emotion: "Urgent",
      toneGuide:
        "The user is in a hurry. Give an ultra-crisp, direct answer in 1-2 short spoken sentences.",
      rateDelta: 0.06,
      pitchDelta: 0.0,
    };
  }
  if (/(\?|kaise|kyun|kya|what|why|how|explain|samjhao|batao)/.test(t)) {
    return {
      emotion: "Curious",
      toneGuide:
        "The user is curious. Explain clearly in natural spoken language with a concrete relatable example.",
      rateDelta: 0.0,
      pitchDelta: 0.01,
    };
  }
  return {
    emotion: "Conversational",
    toneGuide:
      "Respond naturally like a realistic, intelligent human friend — warm, concise, and easy to listen to.",
    rateDelta: 0.0,
    pitchDelta: 0.0,
  };
}

function cleanTextForSpeech(raw: string): string {
  return raw
    .replace(FENCE_STRIP_RE, " Code snippet is shown on screen. ")
    .replace(/https?:\/\/\S+/g, "link")
    .replace(/[#*_`>~|]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function splitIntoSpeechChunks(text: string, maxLen = 220): string[] {
  const cleaned = cleanTextForSpeech(text);
  if (!cleaned) return [];
  const sentences = cleaned.split(/(?<=[.!?।])\s+/);
  const chunks: string[] = [];
  let current = "";
  for (const s of sentences) {
    if (!s.trim()) continue;
    if ((current + " " + s).trim().length <= maxLen) {
      current = (current + " " + s).trim();
    } else {
      if (current) chunks.push(current);
      current = s.trim();
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

function selectBestBrowserVoice(
  voices: SpeechSynthesisVoice[],
  lang: LiveVoiceLang,
  persona: LiveVoicePersonaId
): SpeechSynthesisVoice | null {
  if (!voices.length) return null;
  const targetPrefix = lang === "hi" ? "hi" : "en";
  const wantIndian = lang === "hi" || lang === "hinglish" || lang === "auto";
  const wantFemale = PERSONA_TUNING[persona].gender === "female";

  const scored = voices.map((v) => {
    const name = v.name.toLowerCase();
    const vLang = v.lang.toLowerCase();
    let score = 0;
    if (vLang.startsWith(targetPrefix)) score += 6;
    if (wantIndian && (vLang.includes("in") || name.includes("india"))) score += 6;
    if (/(google|natural|neural|online|premium|enhanced)/.test(name)) score += 5;
    if (wantFemale && /(female|swara|heera|neerja|aditi|priya|ananya|aria|samantha|zira)/.test(name)) {
      score += 4;
    }
    if (!wantFemale && /(male|madhur|prabhat|ravi|kabir|daniel|alex|david|guy)/.test(name)) {
      score += 4;
    }
    return { v, score };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored[0]?.v || voices[0];
}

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

  // Pro Voice States
  const [detectedEmotion, setDetectedEmotion] = useState<DetectedEmotion>("Conversational");
  const [handsFree, setHandsFree] = useState(true);
  const [voiceSpeed, setVoiceSpeed] = useState(1.0);
  const [voiceTurns, setVoiceTurns] = useState<LiveVoiceTurn[]>([]);

  const activeRef = useRef(false);
  const handsFreeRef = useRef(handsFree);
  const emotionTuningRef = useRef({ rateDelta: 0, pitchDelta: 0 });
  const recognitionRef = useRef<any>(null);
  const abortRef = useRef<AbortController | null>(null);
  const playerRef = useRef<HTMLAudioElement | null>(null);
  const queueRef = useRef<Array<{ url?: string; text?: string }>>([]);
  const playingRef = useRef(false);
  const streamDoneRef = useRef(true);
  const restartTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const rafRef = useRef<number | null>(null);
  const ttsKeepAliveRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    handsFreeRef.current = handsFree;
  }, [handsFree]);

  // Preload browser voices on Chrome/Android
  useEffect(() => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.getVoices();
    }
  }, []);

  const stopMicVisualizer = useCallback(() => {
    if (rafRef.current) {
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
  }, []);

  const startMicVisualizer = useCallback(async () => {
    stopMicVisualizer();

    // Fallback smooth wave if getUserMedia is unavailable
    const startFallbackWave = () => {
      let tick = 0;
      const animate = () => {
        if (!activeRef.current) return;
        tick += 0.2;
        const bars: number[] = [];
        for (let b = 0; b < 20; b++) {
          bars.push(Math.round(20 + Math.abs(Math.sin(tick + b * 0.45)) * 66));
        }
        setLiveBars(bars);
        rafRef.current = requestAnimationFrame(animate);
      };
      animate();
    };

    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      startFallbackWave();
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!activeRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      mediaStreamRef.current = stream;
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 64;
      src.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);

      const renderBars = () => {
        if (!activeRef.current) return;
        analyser.getByteFrequencyData(data);
        const bars: number[] = [];
        for (let i = 0; i < 20; i++) {
          const val = data[i % data.length] || 0;
          bars.push(Math.max(14, Math.min(96, Math.round((val / 255) * 96))));
        }
        setLiveBars(bars);
        rafRef.current = requestAnimationFrame(renderBars);
      };
      renderBars();
    } catch {
      startFallbackWave();
    }
  }, [stopMicVisualizer]);

  const clearTimers = useCallback(() => {
    if (restartTimerRef.current) {
      clearTimeout(restartTimerRef.current);
      restartTimerRef.current = null;
    }
    if (ttsKeepAliveRef.current) {
      clearInterval(ttsKeepAliveRef.current);
      ttsKeepAliveRef.current = null;
    }
    stopMicVisualizer();
  }, [stopMicVisualizer]);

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
        const silentUtter = new SpeechSynthesisUtterance("");
        silentUtter.volume = 0;
        window.speechSynthesis.speak(silentUtter);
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
    stopMicVisualizer();
  }, [stopMicVisualizer]);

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

      const tuning = PERSONA_TUNING[voicePersona];
      const emo = emotionTuningRef.current;
      const utter = new SpeechSynthesisUtterance(cleanTextForSpeech(text).slice(0, 1200));
      utter.lang = voiceLang === "hi" ? "hi-IN" : voiceLang === "en" ? "en-US" : "en-IN";
      utter.rate = Math.max(0.8, Math.min(1.3, tuning.rate * voiceSpeed + emo.rateDelta));
      utter.pitch = Math.max(0.8, Math.min(1.25, tuning.pitch + emo.pitchDelta));

      const voices = window.speechSynthesis.getVoices();
      const chosen = selectBestBrowserVoice(voices, voiceLang, voicePersona);
      if (chosen) utter.voice = chosen;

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
      }, 5000);

      setTimeout(() => {
        try {
          window.speechSynthesis.resume?.();
          window.speechSynthesis.speak(utter);
        } catch {
          finishOnce();
        }
      }, 40);
    },
    [voiceLang, voicePersona, voiceSpeed]
  );

  const startLiveVoiceTurnRef = useRef<() => void>(() => {});

  const scheduleNextListen = useCallback((delayMs = 380) => {
    if (restartTimerRef.current) clearTimeout(restartTimerRef.current);
    if (!activeRef.current || !handsFreeRef.current) {
      setVoiceOrbState("idle");
      if (!handsFreeRef.current) {
        setVoiceTalkCaption("Tap the orb to speak again");
      }
      return;
    }
    restartTimerRef.current = setTimeout(() => {
      if (activeRef.current && handsFreeRef.current) {
        startLiveVoiceTurnRef.current();
      }
    }, delayMs);
  }, []);

  const drainQueue = useCallback(() => {
    if (playingRef.current) return;
    const next = queueRef.current.shift();
    if (!next) {
      if (streamDoneRef.current) {
        if (activeRef.current && handsFreeRef.current) {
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

  const enqueueTextForSpeech = useCallback(
    (fullText: string) => {
      const chunks = splitIntoSpeechChunks(fullText);
      for (const c of chunks) {
        queueRef.current.push({ text: c });
      }
      drainQueue();
    },
    [drainQueue]
  );

  /**
   * Bulletproof fallback to /api/lumo whenever /api/lumo/voice fails or returns empty.
   */
  const fetchChatFallbackReply = useCallback(
    async (
      spoken: string,
      emotionGuide: string,
      signal: AbortSignal
    ): Promise<string> => {
      const personaHint = PERSONA_TUNING[voicePersona].styleHint;
      const systemPrompt = [
        "You are LUMO Live Voice — a realistic, emotionally intelligent human-like AI companion.",
        personaHint,
        emotionGuide,
        "VOICE RULES: Answer naturally in 2 to 4 spoken sentences. No markdown, no asterisks, no bullet lists. Match the user's language (Hinglish/Hindi/English).",
      ].join(" ");

      const res = await fetch("/api/lumo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal,
        body: JSON.stringify({
          model: modelSlug || "lumo-lite",
          stream: false,
          messages: [
            { role: "system", content: systemPrompt },
            ...historyProvider().slice(-6),
            { role: "user", content: spoken },
          ],
        }),
      });

      const data = await res.json().catch(() => ({}));
      return String(
        data?.reply ||
          data?.content ||
          data?.message?.content ||
          data?.choices?.[0]?.message?.content ||
          ""
      ).trim();
    },
    [historyProvider, modelSlug, voicePersona]
  );

  const sendLiveVoicePrompt = useCallback(
    async (spokenText: string) => {
      const clean = spokenText.trim();
      if (!clean || !activeRef.current) {
        scheduleNextListen(450);
        return;
      }

      const emo = detectEmotionAndTone(clean);
      setDetectedEmotion(emo.emotion);
      emotionTuningRef.current = { rateDelta: emo.rateDelta, pitchDelta: emo.pitchDelta };

      setVoiceTurns((prev) => [
        ...prev.slice(-14),
        { id: `u-${Date.now()}`, role: "user", text: clean, emotion: emo.emotion, timestamp: Date.now() },
      ]);

      stopAudioOnly();
      streamDoneRef.current = false;
      setVoiceOrbState("processing");
      setVoiceTalkCaption(`You: “${clean}” — LUMO is thinking…`);

      const ctrl = new AbortController();
      abortRef.current = ctrl;
      let fullReply = "";
      let receivedSpeechChunk = false;

      try {
        const res = await fetch("/api/lumo/voice", {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
          body: JSON.stringify({
            action: "turn",
            transcript: clean,
            emotion: emo.emotion,
            tone_guide: emo.toneGuide,
            history: historyProvider().slice(-8),
            persona_id: voicePersona,
            language: voiceLang,
            model_slug: modelSlug || "lumo-lite",
            speed: voiceSpeed,
          }),
          signal: ctrl.signal,
        });

        if (res.ok && res.body) {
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
                  const preview = cleanTextForSpeech(fullReply);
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
                    receivedSpeechChunk = true;
                    queueRef.current.push({ url, text });
                    drainQueue();
                  }
                } else if (event === "done") {
                  const committed = String(parsed.full_text || fullReply).trim();
                  if (committed) fullReply = committed;
                }
              } catch {
                // Ignore non-JSON frames
              }
            },
            ctrl.signal
          );
        }

        // Fallback to /api/lumo if /api/lumo/voice failed or returned no text
        if (!fullReply.trim() && activeRef.current) {
          const fallbackText = await fetchChatFallbackReply(clean, emo.toneGuide, ctrl.signal);
          if (fallbackText) {
            fullReply = fallbackText;
            const preview = cleanTextForSpeech(fullReply);
            setVoiceTalkCaption(preview.length > 180 ? `${preview.slice(0, 180)}…` : preview);
          }
        }

        // Guarantee LUMO always speaks even if server sent text without speech_chunk
        if (fullReply.trim() && activeRef.current) {
          setVoiceTurns((prev) => [
            ...prev.slice(-14),
            { id: `a-${Date.now()}`, role: "assistant", text: fullReply, timestamp: Date.now() },
          ]);
          onTurnCompleted?.(clean, fullReply);
          if (!receivedSpeechChunk) {
            enqueueTextForSpeech(fullReply);
          }
        } else if (activeRef.current) {
          setVoiceTalkCaption("Main sun raha hoon — ek baar phir bolo.");
        }
      } catch (err) {
        if ((err as Error)?.name !== "AbortError" && activeRef.current) {
          setVoiceTalkCaption("Network hiccup — tap orb or speak again");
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
      enqueueTextForSpeech,
      fetchChatFallbackReply,
      historyProvider,
      modelSlug,
      onTurnCompleted,
      scheduleNextListen,
      stopAudioOnly,
      voiceLang,
      voicePersona,
      voiceSpeed,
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
    void startMicVisualizer();

    const rec = new SpeechRec();
    rec.continuous = false;
    rec.interimResults = true;
    rec.lang = voiceLang === "hi" ? "hi-IN" : voiceLang === "en" ? "en-US" : "en-IN";

    let finalSpoken = "";
    let lastInterim = "";
    let handledEnd = false;

    rec.onresult = (event: any) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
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
    startMicVisualizer,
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

  const speakMessage = useCallback(
    async (text: string, msgId?: string) => {
      stopAudioOnly();
      unlockMobileAudio();

      const clean = cleanTextForSpeech(text).slice(0, 1800);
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
            speed: voiceSpeed,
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
    [speakBrowserFallback, stopAudioOnly, unlockMobileAudio, voiceLang, voicePersona, voiceSpeed]
  );

  const stopSpeaking = useCallback(() => {
    stopAudioOnly();
    setVoiceOrbState("idle");
  }, [stopAudioOnly]);

  const clearVoiceTurns = useCallback(() => setVoiceTurns([]), []);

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
    detectedEmotion,
    handsFree,
    setHandsFree,
    voiceSpeed,
    setVoiceSpeed,
    voiceTurns,
    clearVoiceTurns,
    startLiveVoiceTurn,
    bargeInOrToggleOrb,
    closeVoiceTalk,
    speakMessage,
    stopSpeaking,
  };
}
