"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export type OrbState = "idle" | "listening" | "thinking" | "speaking" | "error";

export interface VoiceProfile {
  id: string;
  label: string;
  lang: string;
}

export interface NeuralVoiceStatus {
  sttConfigured: boolean;
  ttsConfigured: boolean;
  sttDetail: string;
  ttsDetail: string;
  voices: VoiceProfile[];
}

interface SpeechRecognitionEventLike {
  results: ArrayLike<{ isFinal?: boolean; 0?: { transcript?: string } }>;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

function splitClientSentences(text: string): string[] {
  const clean = text
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/<!--[\s\S]*?-->/g, " ")
    .replace(/[*#`]/g, "")
    .replace(/\[\d{1,2}\]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!clean) return [];
  return clean
    .split(/(?<=[.!?।])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 2)
    .slice(0, 30);
}

/**
 * Unified Voice Engine for both LivingOrb and VoiceSheet:
 * - Unlocks AudioContext on first user tap BEFORE network calls
 * - Drives Orb & waveform bars from real AnalyserNode (mic + MP3 playback)
 * - Streams neural MP3 sentence-by-sentence into an audio queue
 * - Real mic barge-in stops audio immediately and flips state to listening
 * - Never calls speechSynthesis as main voice and never generates beep WAVs
 */
export function useNeuralVoiceEngine(options: {
  isThinking: boolean;
  onFinalTranscript?: (text: string) => void;
  onBargeIn?: () => void;
}) {
  const { isThinking, onFinalTranscript, onBargeIn } = options;

  const [sheetOpen, setSheetOpen] = useState(false);
  const [voiceState, setVoiceState] = useState<OrbState>("idle");
  const [voiceId, setVoiceId] = useState("hinglish_male");
  const [liveCaption, setLiveCaption] = useState("");
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [voiceStatus, setVoiceStatus] = useState<NeuralVoiceStatus>({
    sttConfigured: false,
    ttsConfigured: false,
    sttDetail: "Checking STT...",
    ttsDetail: "Checking neural TTS...",
    voices: [{ id: "hinglish_male", label: "Aarav (Hinglish)", lang: "hi-IN" }],
  });

  // Live audio telemetry refs read at 60fps via rAF without re-rendering React tree
  const amplitudeRef = useRef<number>(0);
  const barsRef = useRef<number[]>(new Array(16).fill(0.08));

  const audioCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micAnalyserRef = useRef<AnalyserNode | null>(null);
  const outAnalyserRef = useRef<AnalyserNode | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const outSourceConnectedRef = useRef<boolean>(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const speechRecRef = useRef<SpeechRecognitionLike | null>(null);

  const ttsQueueRef = useRef<string[]>([]);
  const ttsPlayingRef = useRef<boolean>(false);
  const ttsAbortRef = useRef<AbortController | null>(null);
  const bargeFramesRef = useRef<number>(0);
  const voiceStateRef = useRef<OrbState>("idle");
  const errorTimerRef = useRef<number | null>(null);

  useEffect(() => {
    voiceStateRef.current = voiceState;
  }, [voiceState]);

  // Fetch honest backend STT/TTS configuration status
  useEffect(() => {
    let alive = true;
    fetch("/api/lumo/neural-voice", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (!alive || !d) return;
        setVoiceStatus({
          sttConfigured: d?.stt?.status === "READY",
          ttsConfigured: d?.tts?.status === "READY",
          sttDetail: String(d?.stt?.detail || ""),
          ttsDetail: String(d?.tts?.detail || ""),
          voices: Array.isArray(d?.voices) && d.voices.length > 0 ? d.voices : voiceStatus.voices,
        });
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const triggerErrorPulse = useCallback((message: string) => {
    setStatusNotice(message);
    setVoiceState("error");
    if (errorTimerRef.current !== null) window.clearTimeout(errorTimerRef.current);
    errorTimerRef.current = window.setTimeout(() => {
      setVoiceState("idle");
    }, 900);
  }, []);

  // Unlock AudioContext + persistent HTMLAudioElement synchronously on first tap
  const unlockAudioOnTap = useCallback(() => {
    if (typeof window === "undefined") return;
    if (!audioCtxRef.current) {
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (Ctx) audioCtxRef.current = new Ctx();
    }
    if (audioCtxRef.current && audioCtxRef.current.state === "suspended") {
      void audioCtxRef.current.resume().catch(() => {});
    }
    if (!audioElRef.current) {
      const el = new Audio();
      el.preload = "auto";
      el.crossOrigin = "anonymous";
      audioElRef.current = el;
    }
    if (audioCtxRef.current && audioElRef.current && !outSourceConnectedRef.current) {
      try {
        const src = audioCtxRef.current.createMediaElementSource(audioElRef.current);
        const analyser = audioCtxRef.current.createAnalyser();
        analyser.fftSize = 128;
        analyser.smoothingTimeConstant = 0.72;
        src.connect(analyser);
        analyser.connect(audioCtxRef.current.destination);
        outAnalyserRef.current = analyser;
        outSourceConnectedRef.current = true;
      } catch {
        // ignore if already bound
      }
    }
  }, []);

  const stopSpeakingImmediately = useCallback(() => {
    ttsQueueRef.current = [];
    ttsPlayingRef.current = false;
    ttsAbortRef.current?.abort();
    ttsAbortRef.current = null;
    if (audioElRef.current) {
      audioElRef.current.pause();
      audioElRef.current.currentTime = 0;
      if (audioElRef.current.src.startsWith("blob:")) {
        URL.revokeObjectURL(audioElRef.current.src);
      }
      audioElRef.current.removeAttribute("src");
    }
  }, []);

  const stopMicrophone = useCallback(() => {
    try {
      speechRecRef.current?.stop();
    } catch {}
    speechRecRef.current = null;

    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      try {
        mediaRecorderRef.current.stop();
      } catch {}
    }
    mediaRecorderRef.current = null;

    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    micAnalyserRef.current = null;
  }, []);

  const pumpTtsQueue = useCallback(async () => {
    if (ttsPlayingRef.current) return;
    const nextSentence = ttsQueueRef.current.shift();
    if (!nextSentence) {
      if (voiceStateRef.current === "speaking") setVoiceState("idle");
      return;
    }

    ttsPlayingRef.current = true;
    setVoiceState("speaking");
    const ctrl = new AbortController();
    ttsAbortRef.current = ctrl;

    try {
      const res = await fetch("/api/lumo/neural-voice?action=tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: nextSentence, voice_id: voiceId }),
        signal: ctrl.signal,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        ttsQueueRef.current = [];
        ttsPlayingRef.current = false;
        const msg =
          err?.detail?.detail ||
          err?.detail ||
          "Neural TTS is NOT_CONFIGURED (set LUMO_TTS_BASE_URL for Kokoro/Piper MP3 voice).";
        triggerErrorPulse(String(msg));
        return;
      }

      const blob = await res.blob();
      if (ctrl.signal.aborted) {
        ttsPlayingRef.current = false;
        return;
      }

      const url = URL.createObjectURL(blob);
      const el = audioElRef.current;
      if (!el) {
        URL.revokeObjectURL(url);
        ttsPlayingRef.current = false;
        return;
      }

      await new Promise<void>((resolve) => {
        const cleanup = () => {
          el.onended = null;
          el.onerror = null;
          URL.revokeObjectURL(url);
          resolve();
        };
        el.onended = cleanup;
        el.onerror = cleanup;
        el.src = url;
        void el.play().catch(cleanup);
      });
    } catch {
      // aborted by barge-in or network drop
    } finally {
      ttsPlayingRef.current = false;
      if (!ctrl.signal.aborted && ttsQueueRef.current.length > 0) {
        void pumpTtsQueue();
      } else if (!ctrl.signal.aborted && voiceStateRef.current === "speaking") {
        setVoiceState("idle");
      }
    }
  }, [triggerErrorPulse, voiceId]);

  const speakTextQueue = useCallback(
    (fullText: string) => {
      if (!voiceStatus.ttsConfigured) {
        setStatusNotice("Neural TTS not connected (LUMO_TTS_BASE_URL unset). Showing text response.");
        return;
      }
      unlockAudioOnTap();
      const sentences = splitClientSentences(fullText);
      if (sentences.length === 0) return;
      ttsQueueRef.current.push(...sentences);
      void pumpTtsQueue();
    },
    [pumpTtsQueue, unlockAudioOnTap, voiceStatus.ttsConfigured]
  );

  const startListening = useCallback(async () => {
    unlockAudioOnTap();
    stopSpeakingImmediately();
    setStatusNotice(null);
    setLiveCaption("");
    setSheetOpen(true);

    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      triggerErrorPulse("Microphone unavailable in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      micStreamRef.current = stream;

      if (audioCtxRef.current) {
        const micSource = audioCtxRef.current.createMediaStreamSource(stream);
        const analyser = audioCtxRef.current.createAnalyser();
        analyser.fftSize = 128;
        analyser.smoothingTimeConstant = 0.72;
        micSource.connect(analyser);
        micAnalyserRef.current = analyser;
      }

      setVoiceState("listening");

      if (voiceStatus.sttConfigured && typeof MediaRecorder !== "undefined") {
        // Server Whisper STT path
        const chunks: BlobPart[] = [];
        const recorder = new MediaRecorder(stream);
        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunks.push(ev.data);
        };
        recorder.onstop = async () => {
          const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
          if (blob.size < 256) return;
          try {
            const res = await fetch("/api/lumo/neural-voice?action=stt", {
              method: "POST",
              headers: {
                "Content-Type": blob.type || "audio/webm",
                "X-Audio-Language": "hi",
              },
              body: blob,
            });
            const data = await res.json().catch(() => ({}));
            if (res.ok && data?.text) {
              setLiveCaption(String(data.text));
              onFinalTranscript?.(String(data.text));
            }
          } catch {
            triggerErrorPulse("Whisper STT upload failed.");
          }
        };
        recorder.start();
        mediaRecorderRef.current = recorder;
      } else {
        // Honest caption-only browser speech fallback when server Whisper is unset
        setStatusNotice("Whisper STT not configured — using browser speech strictly as live caption.");
        const SR =
          (window as unknown as { SpeechRecognition?: new () => SpeechRecognitionLike }).SpeechRecognition ||
          (window as unknown as { webkitSpeechRecognition?: new () => SpeechRecognitionLike }).webkitSpeechRecognition;
        if (SR) {
          const rec = new SR();
          rec.continuous = false;
          rec.interimResults = true;
          rec.lang = "en-IN";
          rec.onresult = (ev) => {
            let finalStr = "";
            let interimStr = "";
            for (let i = 0; i < ev.results.length; i++) {
              const r = ev.results[i];
              const t = r?.[0]?.transcript || "";
              if (r?.isFinal) finalStr += t;
              else interimStr += t;
            }
            const combined = (finalStr || interimStr).trim();
            setLiveCaption(combined);
            if (finalStr.trim()) {
              onFinalTranscript?.(finalStr.trim());
            }
          };
          rec.onerror = () => {
            setVoiceState("idle");
          };
          rec.onend = () => {
            if (voiceStateRef.current === "listening") setVoiceState("idle");
          };
          rec.start();
          speechRecRef.current = rec;
        }
      }
    } catch {
      triggerErrorPulse("Microphone permission denied.");
    }
  }, [onFinalTranscript, stopSpeakingImmediately, triggerErrorPulse, unlockAudioOnTap, voiceStatus.sttConfigured]);

  const stopListeningAndSend = useCallback(() => {
    stopMicrophone();
    if (voiceStateRef.current === "listening") {
      setVoiceState("idle");
    }
  }, [stopMicrophone]);

  const closeVoiceSheet = useCallback(() => {
    stopSpeakingImmediately();
    stopMicrophone();
    setSheetOpen(false);
    setVoiceState("idle");
  }, [stopMicrophone, stopSpeakingImmediately]);

  // Real 60fps AnalyserNode sampler + Barge-In detector
  useEffect(() => {
    let rafId = 0;
    const timeBuf = new Uint8Array(new ArrayBuffer(64));
    const freqBuf = new Uint8Array(new ArrayBuffer(64));

    const sample = () => {
      const st = voiceStateRef.current;
      const activeAnalyser =
        st === "speaking" ? outAnalyserRef.current : st === "listening" ? micAnalyserRef.current : null;

      if (activeAnalyser) {
        activeAnalyser.getByteTimeDomainData(timeBuf);
        let sumSq = 0;
        for (let i = 0; i < timeBuf.length; i++) {
          const n = (timeBuf[i] - 128) / 128;
          sumSq += n * n;
        }
        const rms = Math.min(1, Math.sqrt(sumSq / timeBuf.length) * 2.8);
        amplitudeRef.current = rms;

        activeAnalyser.getByteFrequencyData(freqBuf);
        const nextBars = barsRef.current;
        for (let b = 0; b < 16; b++) {
          nextBars[b] = Math.max(0.08, Math.min(1, freqBuf[b + 1] / 215));
        }

        // Barge-In check: while MP3 plays, inspect mic analyser for sustained user speech
        if (st === "speaking" && micAnalyserRef.current) {
          micAnalyserRef.current.getByteTimeDomainData(timeBuf);
          let mSq = 0;
          for (let i = 0; i < timeBuf.length; i++) {
            const n = (timeBuf[i] - 128) / 128;
            mSq += n * n;
          }
          const micRms = Math.sqrt(mSq / timeBuf.length);
          if (micRms > 0.085) {
            bargeFramesRef.current += 1;
            if (bargeFramesRef.current >= 6) {
              bargeFramesRef.current = 0;
              stopSpeakingImmediately();
              setVoiceState("listening");
              onBargeIn?.();
            }
          } else {
            bargeFramesRef.current = 0;
          }
        }
      } else {
        amplitudeRef.current = 0;
        for (let b = 0; b < 16; b++) barsRef.current[b] = 0.08;
      }

      rafId = requestAnimationFrame(sample);
    };

    rafId = requestAnimationFrame(sample);
    return () => cancelAnimationFrame(rafId);
  }, [onBargeIn, stopSpeakingImmediately]);

  useEffect(() => {
    return () => {
      stopSpeakingImmediately();
      stopMicrophone();
      if (errorTimerRef.current !== null) window.clearTimeout(errorTimerRef.current);
    };
  }, [stopMicrophone, stopSpeakingImmediately]);

  const effectiveOrbState: OrbState =
    voiceState === "error" || voiceState === "listening" || voiceState === "speaking"
      ? voiceState
      : isThinking
        ? "thinking"
        : "idle";

  return {
    sheetOpen,
    setSheetOpen,
    orbState: effectiveOrbState,
    voiceId,
    setVoiceId,
    liveCaption,
    statusNotice,
    voiceStatus,
    amplitudeRef,
    barsRef,
    unlockAudioOnTap,
    startListening,
    stopListeningAndSend,
    stopSpeakingImmediately,
    speakTextQueue,
    closeVoiceSheet,
  };
}
