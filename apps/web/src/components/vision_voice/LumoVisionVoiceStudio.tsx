"use client";

import React, { useState, useEffect, useCallback, useRef } from "react";
import { lumoFetch } from "@lumo/api-client";

interface UploadedAssetPreview {
  id: string;
  file_name: string;
  kind: "image" | "document";
  mime_type: string;
  size_bytes: number;
  image_base64?: string;
  text_preview?: string;
  data_url?: string;
  progress: number;
}

interface VoiceSessionRecord {
  id: string;
  stt_model: string;
  tts_voice: string;
  duration_seconds: number;
  created_at: string;
}

type VoiceStage = "idle" | "recording" | "preview";
type VoiceOrbState = "idle" | "listening" | "processing" | "speaking" | "paused" | "error";

interface LumoVisionVoiceStudioProps {
  defaultMode?: "vision" | "voice";
}

const MAX_ASSET_BYTES = 15 * 1024 * 1024; // 15 MB

export const LumoVisionVoiceStudio: React.FC<LumoVisionVoiceStudioProps> = ({
  defaultMode = "vision",
}) => {
  const [activeMode, setActiveMode] = useState<"vision" | "voice">(defaultMode);

  // Vision & Multimodal State
  const [visionPrompt, setVisionPrompt] = useState(
    "Analyze this image or document thoroughly, including any visible text, tables, diagrams, or key findings."
  );
  const [assets, setAssets] = useState<UploadedAssetPreview[]>([]);
  const [extractOcr, setExtractOcr] = useState<boolean>(true);
  const [visionAnalysis, setVisionAnalysis] = useState<string | null>(null);
  const [visionLatencyMs, setVisionLatencyMs] = useState<number | null>(null);
  const [analyzingVision, setAnalyzingVision] = useState<boolean>(false);
  const [visionError, setVisionError] = useState<string | null>(null);

  // Voice AI State
  const [ttsText, setTtsText] = useState(
    "Welcome to LUMO Voice Studio, powered by self-hosted Whisper STT and neural speech synthesis."
  );
  const [ttsVoice, setTtsVoice] = useState<"lumo-aura" | "lumo-deep" | "lumo-bright" | "lumo-calm">(
    "lumo-aura"
  );
  const [ttsSpeed, setTtsSpeed] = useState<number>(1.0);
  const [sttModel, setSttModel] = useState<"whisper-large-v3" | "whisper-distil-large-v3">(
    "whisper-large-v3"
  );
  const [audioDataUrl, setAudioDataUrl] = useState<string | null>(null);
  const [userTranscript, setUserTranscript] = useState<string | null>(null);
  const [assistantVoiceReply, setAssistantVoiceReply] = useState<string | null>(null);
  const [voiceSessions, setVoiceSessions] = useState<VoiceSessionRecord[]>([]);
  const [processingVoice, setProcessingVoice] = useState<boolean>(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  // Three-Stage Live Microphone & Voice Orb State
  const [voiceStage, setVoiceStage] = useState<VoiceStage>("idle");
  const [orbState, setOrbState] = useState<VoiceOrbState>("idle");
  const [micPaused, setMicPaused] = useState<boolean>(false);
  const [recordingSeconds, setRecordingSeconds] = useState<number>(0);
  const [waveformBars, setWaveformBars] = useState<number[]>(Array(24).fill(14));
  const [liveTranscript, setLiveTranscript] = useState<string>("");

  // Refs for cleanup (prevent audio/memory leaks)
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const recognitionRef = useRef<any>(null);
  const audioObjectUrlRef = useRef<string | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);

  const loadVoiceSessions = useCallback(async () => {
    try {
      const res = await lumoFetch("/api/v1/voice/sessions");
      if (res.ok) setVoiceSessions(await res.json());
    } catch {
      // Backend offline — keep existing state cleanly
    }
  }, []);

  useEffect(() => {
    setActiveMode(defaultMode);
  }, [defaultMode]);

  useEffect(() => {
    void loadVoiceSessions();
  }, [loadVoiceSessions]);

  const cleanupMic = useCallback(() => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    try {
      recognitionRef.current?.stop();
    } catch {
      // ignore
    }
    recognitionRef.current = null;
    mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
    mediaStreamRef.current = null;
    if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
      audioCtxRef.current.close().catch(() => {});
    }
    audioCtxRef.current = null;
  }, []);

  useEffect(() => {
    return () => {
      cleanupMic();
      if (audioObjectUrlRef.current) {
        URL.revokeObjectURL(audioObjectUrlRef.current);
      }
    };
  }, [cleanupMic]);

  const setManagedAudioUrl = (nextUrl: string, isBlobUrl: boolean) => {
    if (audioObjectUrlRef.current) {
      URL.revokeObjectURL(audioObjectUrlRef.current);
      audioObjectUrlRef.current = null;
    }
    if (isBlobUrl) {
      audioObjectUrlRef.current = nextUrl;
    }
    setAudioDataUrl(nextUrl);
  };

  /* ---------------- MULTIMODAL FILE & IMAGE SELECTION ---------------- */
  const handleAssetSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;
    setVisionError(null);

    Array.from(fileList)
      .slice(0, Math.max(0, 4 - assets.length))
      .forEach((file) => {
        if (file.size > MAX_ASSET_BYTES) {
          setVisionError(`"${file.name}" exceeds the 15 MB upload limit.`);
          return;
        }
        const isImg = file.type.startsWith("image/");
        const assetId = `asset-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

        setAssets((prev) => [
          ...prev.slice(0, 3),
          {
            id: assetId,
            file_name: file.name,
            kind: isImg ? "image" : "document",
            mime_type: file.type || "application/octet-stream",
            size_bytes: file.size,
            progress: 40,
          },
        ]);

        const reader = new FileReader();
        reader.onload = () => {
          const resultStr = String(reader.result || "");
          const base64Part = resultStr.includes(",") ? (resultStr.split(",", 2)[1] ?? "") : resultStr;
          setAssets((prev) =>
            prev.map((a) =>
              a.id === assetId
                ? {
                    ...a,
                    image_base64: isImg ? base64Part : undefined,
                    data_url: isImg ? resultStr : undefined,
                    text_preview: !isImg ? resultStr.slice(0, 4000) : undefined,
                    progress: 100,
                  }
                : a
            )
          );
        };
        reader.onerror = () => {
          setVisionError(`Failed to read "${file.name}".`);
          setAssets((prev) => prev.filter((a) => a.id !== assetId));
        };

        if (isImg) reader.readAsDataURL(file);
        else reader.readAsText(file);
      });
    e.target.value = "";
  };

  const handleRunVisionAnalysis = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (assets.length === 0 || analyzingVision) return;

    setAnalyzingVision(true);
    setVisionError(null);
    setVisionAnalysis(null);

    const imageAssets = assets.filter((a) => a.kind === "image" && a.image_base64);
    const docAssets = assets.filter((a) => a.kind === "document");

    try {
      if (imageAssets.length > 0) {
        const res = await lumoFetch("/api/v1/vision/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt:
              docAssets.length > 0
                ? `${visionPrompt}\n\nAttached document context:\n${docAssets
                    .map((d) => `[${d.file_name}]\n${d.text_preview || ""}`)
                    .join("\n\n")}`
                : visionPrompt,
            images: imageAssets.map((img) => ({
              file_name: img.file_name,
              mime_type: ["image/jpeg", "image/png", "image/webp"].includes(img.mime_type)
                ? img.mime_type
                : "image/jpeg",
              image_base64: img.image_base64,
            })),
            model_slug: "lumo-vision-7b",
            extract_ocr_structured: extractOcr,
          }),
        });

        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `Vision analysis unavailable (HTTP ${res.status})`);
        }
        const data = await res.json();
        setVisionAnalysis(data.analysis);
        setVisionLatencyMs(data.latency_ms ?? null);
      } else {
        // Document-only analysis via /api/lumo
        const t0 = Date.now();
        const res = await fetch("/api/lumo", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: visionPrompt,
            model_slug: "lumo-pro",
            thinking_level: "balanced",
            attachments: docAssets.map((d) => ({
              name: d.file_name,
              type: "file",
              mimeType: d.mime_type,
              sizeBytes: d.size_bytes,
              textContent: d.text_preview,
            })),
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data?.content) {
          throw new Error(data?.detail || "Document analysis failed.");
        }
        setVisionAnalysis(String(data.content));
        setVisionLatencyMs(Date.now() - t0);
      }
    } catch (err: unknown) {
      setVisionError(err instanceof Error ? err.message : "Unexpected multimodal error");
    } finally {
      setAnalyzingVision(false);
    }
  };

  /* ---------------- THREE-STAGE LIVE MICROPHONE ---------------- */
  const startLiveRecording = async () => {
    setVoiceError(null);
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setVoiceError("Microphone access is not supported in this browser.");
      setOrbState("error");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;

      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 64;
      const source = ctx.createMediaStreamSource(stream);
      source.connect(analyser);

      const dataArray = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        analyser.getByteFrequencyData(dataArray);
        const bars: number[] = [];
        for (let i = 0; i < 24; i++) {
          const val = dataArray[i % dataArray.length] || 0;
          bars.push(Math.max(12, Math.min(100, Math.round((val / 255) * 100))));
        }
        setWaveformBars(bars);
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();

      setRecordingSeconds(0);
      setMicPaused(false);
      setVoiceStage("recording");
      setOrbState("listening");

      timerRef.current = setInterval(() => {
        setRecordingSeconds((s) => s + 1);
      }, 1000);

      const SpeechRec =
        (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
      if (SpeechRec) {
        const rec = new SpeechRec();
        rec.continuous = true;
        rec.interimResults = true;
        rec.lang = "en-US";
        rec.onresult = (event: any) => {
          let full = "";
          for (let i = 0; i < event.results.length; i++) {
            full += event.results[i][0].transcript;
          }
          setLiveTranscript(full.trim());
        };
        rec.onerror = (ev: any) => {
          if (ev?.error && ev.error !== "no-speech") {
            setVoiceError(`Speech recognition error: ${ev.error}`);
          }
        };
        rec.start();
        recognitionRef.current = rec;
      }
    } catch (err) {
      setVoiceError(
        (err as Error)?.name === "NotAllowedError"
          ? "Microphone permission denied. Please allow microphone access."
          : "Unable to access microphone."
      );
      setVoiceStage("idle");
      setOrbState("error");
    }
  };

  const togglePauseMic = () => {
    if (!mediaStreamRef.current) return;
    const next = !micPaused;
    mediaStreamRef.current.getAudioTracks().forEach((t) => {
      t.enabled = !next;
    });
    setMicPaused(next);
    setOrbState(next ? "paused" : "listening");
  };

  const finishLiveRecording = () => {
    cleanupMic();
    setVoiceStage("preview");
    setOrbState("idle");
  };

  const cancelLiveRecording = () => {
    cleanupMic();
    setVoiceStage("idle");
    setLiveTranscript("");
    setRecordingSeconds(0);
    setOrbState("idle");
  };

  const sendTranscriptToTts = () => {
    if (!liveTranscript.trim()) return;
    setTtsText(liveTranscript.trim());
    setUserTranscript(liveTranscript.trim());
    setVoiceStage("idle");
  };

  /* ---------------- BACKEND TTS / STT / CONVERSE ---------------- */
  const handleSynthesizeTTS = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ttsText.trim() || processingVoice) return;

    setProcessingVoice(true);
    setVoiceError(null);
    setOrbState("processing");

    try {
      const res = await lumoFetch("/api/v1/voice/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: ttsText,
          voice: ttsVoice,
          speed: ttsSpeed,
          sample_rate: 24000,
        }),
      });

      if (!res.ok) {
        throw new Error(`Self-hosted TTS unavailable (HTTP ${res.status})`);
      }

      const wavBlob = await res.blob();
      const objectUrl = URL.createObjectURL(wavBlob);
      setManagedAudioUrl(objectUrl, true);
      setOrbState("speaking");
      await loadVoiceSessions();
    } catch (err: unknown) {
      setVoiceError(err instanceof Error ? err.message : "Voice synthesis error");
      setOrbState("error");
    } finally {
      setProcessingVoice(false);
    }
  };

  const handleStandaloneSTT = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setProcessingVoice(true);
    setVoiceError(null);
    setOrbState("processing");

    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const dataUri = String(reader.result || "");
        const base64Audio = dataUri.includes(",") ? (dataUri.split(",", 2)[1] ?? "") : dataUri;

        const res = await lumoFetch("/api/v1/voice/stt", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            audio_base64: base64Audio,
            language: "en",
            stt_model: sttModel,
            tts_voice: ttsVoice,
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "STT transcription failed");
        }
        const data = await res.json();
        setUserTranscript(data.transcript);
        setLiveTranscript(data.transcript);
        setOrbState("idle");
        await loadVoiceSessions();
      } catch (err: unknown) {
        setVoiceError(err instanceof Error ? err.message : "STT error");
        setOrbState("error");
      } finally {
        setProcessingVoice(false);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleAudioFileUploadForConverse = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setProcessingVoice(true);
    setVoiceError(null);
    setOrbState("processing");

    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const dataUri = String(reader.result || "");
        const base64Audio = dataUri.includes(",") ? (dataUri.split(",", 2)[1] ?? "") : dataUri;

        const res = await lumoFetch("/api/v1/voice/converse", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            audio_base64: base64Audio,
            language: "en",
            stt_model: sttModel,
            tts_voice: ttsVoice,
            llm_model_slug: "lumo-pro",
          }),
        });

        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Voice conversation turn failed");
        }

        const data = await res.json();
        setUserTranscript(data.user_transcript);
        setAssistantVoiceReply(data.assistant_reply);
        if (data.audio_wav_base64) {
          setManagedAudioUrl(`data:audio/wav;base64,${data.audio_wav_base64}`, false);
          setOrbState("speaking");
        } else {
          setOrbState("idle");
        }
        await loadVoiceSessions();
      } catch (err: unknown) {
        setVoiceError(err instanceof Error ? err.message : "Audio turn error");
        setOrbState("error");
      } finally {
        setProcessingVoice(false);
      }
    };
    reader.readAsDataURL(file);
  };

  const formatTimer = (sec: number) =>
    `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        minHeight: "calc(100dvh - 64px)",
        background: "var(--lumo-bg-canvas)",
        color: "var(--lumo-text-primary)",
      }}
    >
      {/* Header */}
      <header
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          padding: "14px 20px",
          background: "var(--lumo-bg-surface)",
          borderBottom: "1px solid var(--lumo-border-subtle)",
        }}
      >
        <div>
          <h1 style={{ margin: 0, fontSize: "1.15rem", fontWeight: 800 }}>
            LUMO Vision &amp; Voice Studio
          </h1>
          <p style={{ margin: "2px 0 0", fontSize: "0.8rem", color: "var(--lumo-text-muted)" }}>
            Self-Hosted Multimodal VLM, Document Analysis, Whisper STT &amp; Neural Speech
          </p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            type="button"
            onClick={() => setActiveMode("vision")}
            style={activeMode === "vision" ? activeTabBtnStyle : inactiveTabBtnStyle}
          >
            👁️ Vision &amp; Docs
          </button>
          <button
            type="button"
            onClick={() => setActiveMode("voice")}
            style={activeMode === "voice" ? activeTabBtnStyle : inactiveTabBtnStyle}
          >
            🎙️ Voice AI ({voiceSessions.length})
          </button>
        </div>
      </header>

      {activeMode === "vision" ? (
        <main className="mx-auto grid w-full max-w-5xl flex-1 grid-cols-12 gap-6 p-6">
          {/* Left: Multimodal Input */}
          <section className="col-span-6 space-y-4 lumo-card-charcoal">
            <div className="flex items-center justify-between gap-2">
              <h2 style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700 }}>
                Images, PDFs &amp; Documents (Max 4)
              </h2>
              <label
                style={{
                  background: "var(--lumo-primary)",
                  color: "#ffffff",
                  borderRadius: 9,
                  padding: "6px 12px",
                  fontSize: "0.78rem",
                  fontWeight: 700,
                  cursor: "pointer",
                }}
              >
                + Upload Files
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp,.pdf,.txt,.md,.json,.csv,.py,.ts,.tsx"
                  multiple
                  onChange={handleAssetSelect}
                  className="hidden"
                />
              </label>
            </div>

            {assets.length > 0 ? (
              <div className="grid grid-cols-2 gap-3">
                {assets.map((asset) => (
                  <div
                    key={asset.id}
                    style={{
                      borderRadius: 10,
                      border: "1px solid var(--lumo-border-subtle)",
                      background: "var(--lumo-bg-elevated)",
                      padding: 8,
                    }}
                  >
                    {asset.kind === "image" && asset.data_url ? (
                      <img
                        src={asset.data_url}
                        alt={asset.file_name}
                        style={{
                          height: 112,
                          width: "100%",
                          objectFit: "cover",
                          borderRadius: 8,
                        }}
                      />
                    ) : (
                      <div
                        style={{
                          height: 112,
                          display: "flex",
                          flexDirection: "column",
                          alignItems: "center",
                          justifyContent: "center",
                          borderRadius: 8,
                          background: "var(--lumo-bg-surface)",
                          fontSize: "0.8rem",
                          color: "var(--lumo-text-muted)",
                        }}
                      >
                        <span style={{ fontSize: 24 }}>📄</span>
                        <span>{Math.max(1, Math.round(asset.size_bytes / 1024))} KB</span>
                      </div>
                    )}
                    <div
                      style={{
                        marginTop: 6,
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        fontSize: "0.74rem",
                      }}
                    >
                      <span className="truncate">{asset.file_name}</span>
                      <button
                        type="button"
                        onClick={() => setAssets((prev) => prev.filter((x) => x.id !== asset.id))}
                        style={{
                          background: "none",
                          border: "none",
                          color: "var(--lumo-danger)",
                          fontWeight: 600,
                          cursor: "pointer",
                        }}
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div
                style={{
                  border: "1.5px dashed var(--lumo-border-strong)",
                  borderRadius: 12,
                  padding: "32px 16px",
                  textAlign: "center",
                  fontSize: "0.84rem",
                  color: "var(--lumo-text-muted)",
                }}
              >
                Upload JPEG, PNG, WEBP images or PDF, Markdown, JSON, and source code files (up to 15 MB).
              </div>
            )}

            <form onSubmit={handleRunVisionAnalysis} className="space-y-3">
              <textarea
                value={visionPrompt}
                onChange={(e) => setVisionPrompt(e.target.value)}
                rows={3}
                className="w-full p-3 text-sm"
                placeholder="Ask LUMO about the uploaded image(s) or document(s)..."
              />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="flex items-center gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={extractOcr}
                    onChange={(e) => setExtractOcr(e.target.checked)}
                  />
                  Extract structured Markdown OCR
                </label>
                <button
                  type="submit"
                  disabled={assets.length === 0 || analyzingVision}
                  style={{
                    background:
                      assets.length === 0 || analyzingVision
                        ? "var(--lumo-border-strong)"
                        : "var(--lumo-primary)",
                    color: "#ffffff",
                    border: "none",
                    borderRadius: 10,
                    padding: "8px 16px",
                    fontSize: "0.82rem",
                    fontWeight: 700,
                    cursor: assets.length === 0 || analyzingVision ? "not-allowed" : "pointer",
                  }}
                >
                  {analyzingVision ? "Analyzing…" : "Run Multimodal Analysis"}
                </button>
              </div>
            </form>
          </section>

          {/* Right: Visual Reasoning Output */}
          <section className="col-span-6 flex flex-col lumo-card-charcoal">
            <div className="flex items-center justify-between" style={{ marginBottom: 10 }}>
              <h2 style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700 }}>
                Visual Reasoning &amp; OCR Result
              </h2>
              {visionLatencyMs !== null && (
                <span
                  style={{
                    fontSize: "0.75rem",
                    fontWeight: 700,
                    color: "var(--lumo-success)",
                    fontFamily: "var(--lumo-font-mono)",
                  }}
                >
                  {visionLatencyMs} ms
                </span>
              )}
            </div>

            {visionError && (
              <div
                style={{
                  marginBottom: 10,
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "var(--lumo-danger-soft)",
                  border: "1px solid var(--lumo-danger)",
                  color: "var(--lumo-danger)",
                  fontSize: "0.8rem",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 8,
                }}
              >
                <span>⚠️ {visionError}</span>
                <button
                  type="button"
                  onClick={() => void handleRunVisionAnalysis()}
                  style={{
                    background: "var(--lumo-primary)",
                    color: "#fff",
                    border: "none",
                    borderRadius: 7,
                    padding: "4px 10px",
                    fontSize: "0.75rem",
                    cursor: "pointer",
                  }}
                >
                  Retry
                </button>
              </div>
            )}

            <div
              className="flex-1 whitespace-pre-wrap"
              style={{
                borderRadius: 10,
                border: "1px solid var(--lumo-border-subtle)",
                background: "var(--lumo-bg-elevated)",
                padding: 14,
                fontSize: "0.9rem",
                lineHeight: 1.65,
              }}
            >
              {analyzingVision ? (
                <div className="space-y-2">
                  <div className="lumo-shimmer" style={{ height: 16, borderRadius: 6, width: "85%" }} />
                  <div className="lumo-shimmer" style={{ height: 16, borderRadius: 6, width: "70%" }} />
                  <div className="lumo-shimmer" style={{ height: 16, borderRadius: 6, width: "60%" }} />
                </div>
              ) : (
                visionAnalysis ||
                "Upload an image or document and run analysis to inspect OCR text and visual reasoning."
              )}
            </div>
          </section>
        </main>
      ) : (
        <main className="mx-auto grid w-full max-w-5xl flex-1 grid-cols-12 gap-6 p-6">
          {/* Left: Live 3-Stage Mic + Voice Orb + TTS Controls */}
          <section className="col-span-6 space-y-4 lumo-card-charcoal">
            <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
              <div
                style={{
                  width: 58,
                  height: 58,
                  borderRadius: "50%",
                  background:
                    orbState === "error"
                      ? "radial-gradient(circle, #ef4444, #991b1b)"
                      : "radial-gradient(circle at 35% 35%, #60a5fa, #2563eb 65%, #1e3a8a)",
                  boxShadow: "0 0 22px var(--lumo-primary-glow)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "#ffffff",
                  fontSize: 22,
                  flexShrink: 0,
                }}
              >
                {orbState === "listening"
                  ? "🎙️"
                  : orbState === "speaking"
                  ? "🔊"
                  : orbState === "processing"
                  ? "✦"
                  : "●"}
              </div>
              <div style={{ flex: 1 }}>
                <h2 style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700 }}>
                  Live Voice Input &amp; Speech Synthesis
                </h2>
                <div style={{ fontSize: "0.78rem", color: "var(--lumo-text-muted)" }}>
                  Orb Status: <strong>{orbState.toUpperCase()}</strong>
                </div>
              </div>
              {voiceStage === "idle" && (
                <button
                  type="button"
                  onClick={() => void startLiveRecording()}
                  style={{
                    background: "var(--lumo-primary)",
                    color: "#fff",
                    border: "none",
                    borderRadius: 9999,
                    padding: "8px 14px",
                    fontSize: "0.8rem",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  🎙️ Tap to Speak
                </button>
              )}
            </div>

            {/* Stage 2: Live Recording with Real Audio Waveform */}
            {voiceStage === "recording" && (
              <div
                style={{
                  padding: 12,
                  borderRadius: 12,
                  background: "var(--lumo-primary-soft)",
                  border: "1px solid var(--lumo-primary)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                }}
              >
                <div className="flex items-center justify-between">
                  <span style={{ fontSize: "0.82rem", fontWeight: 700, color: "var(--lumo-primary)" }}>
                    {micPaused ? "⏸ Paused" : "🎙️ Listening…"} • {formatTimer(recordingSeconds)}
                  </span>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button type="button" onClick={togglePauseMic} className="lumo-pill-dark">
                      {micPaused ? "Resume" : "Pause"}
                    </button>
                    <button type="button" onClick={cancelLiveRecording} className="lumo-pill-dark">
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={finishLiveRecording}
                      style={{
                        background: "var(--lumo-primary)",
                        color: "#fff",
                        border: "none",
                        borderRadius: 9999,
                        padding: "4px 12px",
                        fontSize: "0.78rem",
                        fontWeight: 700,
                        cursor: "pointer",
                      }}
                    >
                      Finish
                    </button>
                  </div>
                </div>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: 4,
                    height: 38,
                  }}
                >
                  {waveformBars.map((h, idx) => (
                    <div
                      key={idx}
                      style={{
                        width: 4,
                        height: `${Math.max(15, h)}%`,
                        borderRadius: 4,
                        background: "var(--lumo-primary)",
                        transition: "height 75ms linear",
                      }}
                    />
                  ))}
                </div>
                {liveTranscript && (
                  <div style={{ fontSize: "0.82rem", fontStyle: "italic" }}>“{liveTranscript}”</div>
                )}
              </div>
            )}

            {/* Stage 3: Editable Transcription Preview */}
            {voiceStage === "preview" && (
              <div
                style={{
                  padding: 12,
                  borderRadius: 12,
                  background: "var(--lumo-bg-elevated)",
                  border: "1px solid var(--lumo-primary)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                }}
              >
                <span style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--lumo-primary)" }}>
                  Editable Transcription Preview
                </span>
                <textarea
                  rows={2}
                  value={liveTranscript}
                  onChange={(e) => setLiveTranscript(e.target.value)}
                  className="w-full p-2.5 text-sm"
                />
                <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                  <button type="button" onClick={cancelLiveRecording} className="lumo-pill-dark">
                    Clear
                  </button>
                  <button
                    type="button"
                    onClick={() => void startLiveRecording()}
                    className="lumo-pill-dark"
                  >
                    Retry
                  </button>
                  <button type="button" onClick={sendTranscriptToTts} className="lumo-btn-orange">
                    Use Transcript
                  </button>
                </div>
              </div>
            )}

            {/* Model & Voice Selectors */}
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="text-xs" style={{ color: "var(--lumo-text-muted)" }}>
                  STT Model
                </label>
                <select
                  value={sttModel}
                  onChange={(e) =>
                    setSttModel(e.target.value as "whisper-large-v3" | "whisper-distil-large-v3")
                  }
                  className="mt-1 w-full px-3 py-2 text-xs"
                >
                  <option value="whisper-large-v3">Whisper Large v3</option>
                  <option value="whisper-distil-large-v3">Whisper Distil v3</option>
                </select>
              </div>
              <div>
                <label className="text-xs" style={{ color: "var(--lumo-text-muted)" }}>
                  TTS Voice
                </label>
                <select
                  value={ttsVoice}
                  onChange={(e) =>
                    setTtsVoice(
                      e.target.value as "lumo-aura" | "lumo-deep" | "lumo-bright" | "lumo-calm"
                    )
                  }
                  className="mt-1 w-full px-3 py-2 text-xs"
                >
                  <option value="lumo-aura">LUMO Aura</option>
                  <option value="lumo-deep">LUMO Deep</option>
                  <option value="lumo-bright">LUMO Bright</option>
                  <option value="lumo-calm">LUMO Calm</option>
                </select>
              </div>
              <div>
                <label className="text-xs" style={{ color: "var(--lumo-text-muted)" }}>
                  Speed
                </label>
                <select
                  value={ttsSpeed}
                  onChange={(e) => setTtsSpeed(Number(e.target.value))}
                  className="mt-1 w-full px-3 py-2 text-xs"
                >
                  <option value={0.75}>0.75x</option>
                  <option value={1.0}>1.0x</option>
                  <option value={1.25}>1.25x</option>
                  <option value={1.5}>1.5x</option>
                </select>
              </div>
            </div>

            <form onSubmit={handleSynthesizeTTS} className="space-y-3">
              <label className="text-xs" style={{ color: "var(--lumo-text-muted)" }}>
                Text-to-Speech Input
              </label>
              <textarea
                value={ttsText}
                onChange={(e) => setTtsText(e.target.value)}
                rows={3}
                className="w-full p-3 text-sm"
              />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="lumo-pill-dark">
                  Transcribe Audio File
                  <input type="file" accept="audio/*" onChange={handleStandaloneSTT} className="hidden" />
                </label>
                <label className="lumo-pill-dark">
                  Voice Converse File
                  <input
                    type="file"
                    accept="audio/*"
                    onChange={handleAudioFileUploadForConverse}
                    className="hidden"
                  />
                </label>
                <button
                  type="submit"
                  disabled={processingVoice}
                  className="lumo-btn-orange"
                >
                  {processingVoice ? "Synthesizing…" : "Synthesize Speech"}
                </button>
              </div>
            </form>
          </section>

          {/* Right: Audio Playback & Transcripts */}
          <section className="col-span-6 space-y-4 lumo-card-charcoal">
            <h2 style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700 }}>
              Voice Session Output &amp; Playback
            </h2>

            {voiceError && (
              <div
                style={{
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "var(--lumo-danger-soft)",
                  border: "1px solid var(--lumo-danger)",
                  color: "var(--lumo-danger)",
                  fontSize: "0.8rem",
                }}
              >
                ⚠️ {voiceError}
              </div>
            )}

            {audioDataUrl ? (
              <div
                style={{
                  padding: 14,
                  borderRadius: 12,
                  background: "var(--lumo-bg-elevated)",
                  border: "1px solid var(--lumo-primary-border)",
                }}
              >
                <div
                  style={{
                    marginBottom: 8,
                    fontSize: "0.78rem",
                    fontWeight: 700,
                    color: "var(--lumo-primary)",
                  }}
                >
                  Synthesized 24kHz WAV Audio ({ttsSpeed}x)
                </div>
                <audio
                  ref={audioElRef}
                  controls
                  src={audioDataUrl}
                  onPlay={() => setOrbState("speaking")}
                  onPause={() => setOrbState("paused")}
                  onEnded={() => setOrbState("idle")}
                  className="w-full"
                />
              </div>
            ) : (
              <div
                style={{
                  padding: 20,
                  borderRadius: 12,
                  background: "var(--lumo-bg-elevated)",
                  border: "1px dashed var(--lumo-border-strong)",
                  fontSize: "0.84rem",
                  color: "var(--lumo-text-muted)",
                  textAlign: "center",
                }}
              >
                Synthesize speech or upload an audio turn to play back WAV audio here.
              </div>
            )}

            {userTranscript && (
              <div
                style={{
                  padding: 12,
                  borderRadius: 10,
                  background: "var(--lumo-bg-elevated)",
                  border: "1px solid var(--lumo-border-subtle)",
                }}
              >
                <div style={{ fontSize: "0.74rem", fontWeight: 700, color: "var(--lumo-text-muted)" }}>
                  RECOGNIZED TRANSCRIPT
                </div>
                <p style={{ margin: "6px 0 0", fontSize: "0.9rem" }}>{userTranscript}</p>
              </div>
            )}

            {assistantVoiceReply && (
              <div
                style={{
                  padding: 12,
                  borderRadius: 10,
                  background: "var(--lumo-primary-soft)",
                  border: "1px solid var(--lumo-primary-border)",
                }}
              >
                <div style={{ fontSize: "0.74rem", fontWeight: 700, color: "var(--lumo-primary)" }}>
                  LUMO SPOKEN RESPONSE
                </div>
                <p style={{ margin: "6px 0 0", fontSize: "0.9rem" }}>{assistantVoiceReply}</p>
              </div>
            )}
          </section>
        </main>
      )}
    </div>
  );
};

const activeTabBtnStyle: React.CSSProperties = {
  background: "var(--lumo-primary)",
  color: "#ffffff",
  border: "1px solid var(--lumo-primary)",
  borderRadius: 9,
  padding: "7px 14px",
  fontSize: "0.8rem",
  fontWeight: 700,
  cursor: "pointer",
};

const inactiveTabBtnStyle: React.CSSProperties = {
  background: "var(--lumo-bg-elevated)",
  color: "var(--lumo-text-secondary)",
  border: "1px solid var(--lumo-border-subtle)",
  borderRadius: 9,
  padding: "7px 14px",
  fontSize: "0.8rem",
  fontWeight: 600,
  cursor: "pointer",
};
