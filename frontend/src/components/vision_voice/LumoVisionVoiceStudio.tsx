"use client";

import React, { useState, useEffect, useCallback } from "react";
import { lumoFetch } from "@lumo/api-client";

interface UploadedImagePreview {
  file_name: string;
  mime_type: "image/jpeg" | "image/png" | "image/webp";
  image_base64: string;
  data_url: string;
}

interface VoiceSessionRecord {
  id: string;
  stt_model: string;
  tts_voice: string;
  duration_seconds: number;
  created_at: string;
}

interface LumoVisionVoiceStudioProps {
  defaultMode?: "vision" | "voice";
}

export const LumoVisionVoiceStudio: React.FC<LumoVisionVoiceStudioProps> = ({
  defaultMode = "vision",
}) => {
  const [activeMode, setActiveMode] = useState<"vision" | "voice">(defaultMode);

  const [visionPrompt, setVisionPrompt] = useState(
    "Analyze this image thoroughly, including any visible text, diagrams, or objects."
  );
  const [images, setImages] = useState<UploadedImagePreview[]>([]);
  const [extractOcr, setExtractOcr] = useState<boolean>(true);
  const [visionAnalysis, setVisionAnalysis] = useState<string | null>(null);
  const [visionLatencyMs, setVisionLatencyMs] = useState<number | null>(null);
  const [analyzingVision, setAnalyzingVision] = useState<boolean>(false);
  const [visionError, setVisionError] = useState<string | null>(null);

  const [ttsText, setTtsText] = useState(
    "Welcome to LUMO Voice Studio, running on private self-hosted Whisper and neural speech synthesis."
  );
  const [ttsVoice, setTtsVoice] = useState<"lumo-aura" | "lumo-deep" | "lumo-bright" | "lumo-calm">("lumo-aura");
  const [sttModel, setSttModel] = useState<"whisper-large-v3" | "whisper-distil-large-v3">("whisper-large-v3");
  const [audioDataUrl, setAudioDataUrl] = useState<string | null>(null);
  const [userTranscript, setUserTranscript] = useState<string | null>(null);
  const [assistantVoiceReply, setAssistantVoiceReply] = useState<string | null>(null);
  const [voiceSessions, setVoiceSessions] = useState<VoiceSessionRecord[]>([]);
  const [processingVoice, setProcessingVoice] = useState<boolean>(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const loadVoiceSessions = useCallback(async () => {
    try {
      const res = await lumoFetch("/api/v1/voice/sessions");
      if (res.ok) setVoiceSessions(await res.json());
    } catch {
      // Offline fallback
    }
  }, []);

  useEffect(() => {
    setActiveMode(defaultMode);
  }, [defaultMode]);

  useEffect(() => {
    void loadVoiceSessions();
  }, [loadVoiceSessions]);

  const handleImageFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;

    Array.from(fileList)
      .slice(0, 4 - images.length)
      .forEach((file) => {
        const reader = new FileReader();
        reader.onload = () => {
          const resultStr = String(reader.result || "");
          const base64Part = resultStr.includes(",") ? (resultStr.split(",", 2)[1] ?? "") : resultStr;
          const mime = (
            ["image/jpeg", "image/png", "image/webp"].includes(file.type)
              ? file.type
              : "image/jpeg"
          ) as UploadedImagePreview["mime_type"];

          setImages((prev) => [
            ...prev.slice(0, 3),
            {
              file_name: file.name,
              mime_type: mime,
              image_base64: base64Part,
              data_url: resultStr,
            },
          ]);
        };
        reader.readAsDataURL(file);
      });
  };

  const handleRunVisionAnalysis = async (e: React.FormEvent) => {
    e.preventDefault();
    if (images.length === 0 || analyzingVision) return;

    setAnalyzingVision(true);
    setVisionError(null);
    setVisionAnalysis(null);

    try {
      const res = await lumoFetch("/api/v1/vision/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: visionPrompt,
          images: images.map((img) => ({
            file_name: img.file_name,
            mime_type: img.mime_type,
            image_base64: img.image_base64,
          })),
          model_slug: "lumo-vision-7b",
          extract_ocr_structured: extractOcr,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Vision analysis request failed");
      }

      const data = await res.json();
      setVisionAnalysis(data.analysis);
      setVisionLatencyMs(data.latency_ms);
    } catch (err: unknown) {
      setVisionError(err instanceof Error ? err.message : "Unexpected error");
    } finally {
      setAnalyzingVision(false);
    }
  };

  const handleSynthesizeTTS = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ttsText.trim() || processingVoice) return;

    setProcessingVoice(true);
    setVoiceError(null);

    try {
      const res = await lumoFetch("/api/v1/voice/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: ttsText,
          voice: ttsVoice,
          speed: 1.0,
          sample_rate: 24000,
        }),
      });

      if (!res.ok) {
        throw new Error(`TTS synthesis failed (${res.status})`);
      }

      const wavBlob = await res.blob();
      const objectUrl = URL.createObjectURL(wavBlob);
      setAudioDataUrl(objectUrl);
      await loadVoiceSessions();
    } catch (err: unknown) {
      setVoiceError(err instanceof Error ? err.message : "Voice synthesis error");
    } finally {
      setProcessingVoice(false);
    }
  };

  const handleStandaloneSTT = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setProcessingVoice(true);
    setVoiceError(null);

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
          const err = await res.json();
          throw new Error(err.detail || "STT transcription failed");
        }
        const data = await res.json();
        setUserTranscript(data.transcript);
        await loadVoiceSessions();
      } catch (err: unknown) {
        setVoiceError(err instanceof Error ? err.message : "STT error");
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
            llm_model_slug: "lumo-7b-instruct",
          }),
        });

        if (!res.ok) {
          const err = await res.json();
          throw new Error(err.detail || "Voice conversation turn failed");
        }

        const data = await res.json();
        setUserTranscript(data.user_transcript);
        setAssistantVoiceReply(data.assistant_reply);
        setAudioDataUrl(`data:audio/wav;base64,${data.audio_wav_base64}`);
        await loadVoiceSessions();
      } catch (err: unknown) {
        setVoiceError(err instanceof Error ? err.message : "Audio turn error");
      } finally {
        setProcessingVoice(false);
      }
    };
    reader.readAsDataURL(file);
  };

  return (
    <div className="flex min-h-screen flex-col bg-zinc-950 text-zinc-100">
      <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-4">
        <div>
          <h1 className="text-base font-semibold text-white">LUMO VISION &amp; VOICE Studio</h1>
          <p className="text-xs text-zinc-400">
            Self-Hosted Multimodal VLM (`lumo-vision-7b`) &amp; Whisper STT / Neural TTS
          </p>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setActiveMode("vision")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeMode === "vision" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            LUMO VISION
          </button>
          <button
            type="button"
            onClick={() => setActiveMode("voice")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeMode === "voice" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            LUMO VOICE ({voiceSessions.length})
          </button>
        </div>
      </header>

      {activeMode === "vision" ? (
        <main className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-12 gap-6 p-8">
          <section className="col-span-6 space-y-5 rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Multimodal Image Input (Max 4)</h2>
              <label className="cursor-pointer rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500">
                Add Images
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  multiple
                  onChange={handleImageFileSelect}
                  className="hidden"
                />
              </label>
            </div>

            {images.length > 0 ? (
              <div className="grid grid-cols-2 gap-3">
                {images.map((img, i) => (
                  <div
                    key={i}
                    className="relative overflow-hidden rounded-lg border border-zinc-800 bg-zinc-950 p-2"
                  >
                    <img
                      src={img.data_url}
                      alt={img.file_name}
                      className="h-32 w-full rounded object-cover"
                    />
                    <div className="mt-1.5 flex items-center justify-between text-[11px] text-zinc-400">
                      <span className="truncate">{img.file_name}</span>
                      <button
                        type="button"
                        onClick={() => setImages((prev) => prev.filter((_, idx) => idx !== i))}
                        className="text-red-400 hover:underline"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="rounded-lg border border-dashed border-zinc-800 p-8 text-center text-xs text-zinc-500">
                Upload JPEG, PNG, or WEBP diagrams, screenshots, or documents for visual inspection.
              </div>
            )}

            <form onSubmit={handleRunVisionAnalysis} className="space-y-4">
              <textarea
                value={visionPrompt}
                onChange={(e) => setVisionPrompt(e.target.value)}
                rows={3}
                className="w-full rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-sm text-white focus:outline-none"
                placeholder="Ask LUMO VISION about the uploaded image(s)..."
              />
              <div className="flex items-center justify-between">
                <label className="flex items-center gap-2 text-xs text-zinc-300">
                  <input
                    type="checkbox"
                    checked={extractOcr}
                    onChange={(e) => setExtractOcr(e.target.checked)}
                    className="rounded border-zinc-700 bg-zinc-900"
                  />
                  Extract structured Markdown OCR transcript
                </label>
                <button
                  type="submit"
                  disabled={images.length === 0 || analyzingVision}
                  className="rounded-xl bg-indigo-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-40"
                >
                  {analyzingVision ? "Analyzing..." : "Inspect with LUMO VISION"}
                </button>
              </div>
            </form>
          </section>

          <section className="col-span-6 flex flex-col rounded-xl border border-zinc-800 bg-zinc-900/20 p-6">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Visual Reasoning &amp; OCR Result</h2>
              {visionLatencyMs !== null && (
                <span className="font-mono text-xs text-emerald-400">{visionLatencyMs} ms</span>
              )}
            </div>

            {visionError && (
              <div className="rounded-lg border border-red-900 bg-red-950/40 p-3 text-xs text-red-300">
                {visionError}
              </div>
            )}

            <div className="flex-1 whitespace-pre-wrap rounded-xl border border-zinc-800/80 bg-zinc-950 p-4 text-sm leading-relaxed text-zinc-200">
              {visionAnalysis || "Run an inspection to view multimodal analysis and OCR transcription."}
            </div>
          </section>
        </main>
      ) : (
        <main className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-12 gap-6 p-8">
          <section className="col-span-6 space-y-5 rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
            <h2 className="text-sm font-semibold text-white">Neural Speech Synthesis &amp; Whisper STT</h2>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs text-zinc-400">STT Model</label>
                <select
                  value={sttModel}
                  onChange={(e) => setSttModel(e.target.value as "whisper-large-v3" | "whisper-distil-large-v3")}
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
                >
                  <option value="whisper-large-v3">Whisper Large v3</option>
                  <option value="whisper-distil-large-v3">Whisper Distil Large v3</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">TTS Voice Persona</label>
                <select
                  value={ttsVoice}
                  onChange={(e) => setTtsVoice(e.target.value as "lumo-aura" | "lumo-deep" | "lumo-bright" | "lumo-calm")}
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
                >
                  <option value="lumo-aura">LUMO Aura (Balanced)</option>
                  <option value="lumo-deep">LUMO Deep (Resonant)</option>
                  <option value="lumo-bright">LUMO Bright (Clear)</option>
                  <option value="lumo-calm">LUMO Calm (Narrator)</option>
                </select>
              </div>
            </div>

            <form onSubmit={handleSynthesizeTTS} className="space-y-3">
              <label className="block text-xs text-zinc-400">Text-to-Speech Input</label>
              <textarea
                value={ttsText}
                onChange={(e) => setTtsText(e.target.value)}
                rows={4}
                className="w-full rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-sm text-white"
              />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="cursor-pointer rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800">
                  Transcribe Audio (STT)
                  <input
                    type="file"
                    accept="audio/*"
                    onChange={handleStandaloneSTT}
                    className="hidden"
                  />
                </label>
                <label className="cursor-pointer rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800">
                  Voice Converse Turn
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
                  className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  {processingVoice ? "Synthesizing..." : "Synthesize WAV Speech"}
                </button>
              </div>
            </form>
          </section>

          <section className="col-span-6 space-y-4 rounded-xl border border-zinc-800 bg-zinc-900/20 p-6">
            <h2 className="text-sm font-semibold text-white">Voice Session Output &amp; Playback</h2>

            {voiceError && (
              <div className="rounded-lg border border-red-900 bg-red-950/40 p-3 text-xs text-red-300">
                {voiceError}
              </div>
            )}

            {audioDataUrl && (
              <div className="rounded-xl border border-indigo-900/60 bg-zinc-950 p-4">
                <div className="mb-2 text-xs font-medium text-indigo-400">
                  Synthesized 24kHz 16-bit Mono RIFF WAV Stream
                </div>
                <audio controls src={audioDataUrl} className="w-full" />
              </div>
            )}

            {userTranscript && (
              <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-4 text-xs">
                <div className="font-semibold uppercase text-zinc-400">Whisper STT Transcript:</div>
                <p className="mt-1 text-sm text-zinc-200">{userTranscript}</p>
              </div>
            )}

            {assistantVoiceReply && (
              <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-4 text-xs">
                <div className="font-semibold uppercase text-emerald-400">LUMO Spoken Response:</div>
                <p className="mt-1 text-sm text-zinc-200">{assistantVoiceReply}</p>
              </div>
            )}
          </section>
        </main>
      )}
    </div>
  );
};
