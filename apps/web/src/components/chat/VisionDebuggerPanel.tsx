"use client";

import React, { useEffect, useRef, useState } from "react";
import { consumeSseStream } from "../../lib/sse";
import { Markdown } from "./Markdown";

type VisionMode = "error_fix" | "ui_to_code" | "ui_audit" | "diagram_to_arch";

interface InspectedMetadata {
  mime_type: string;
  width: number;
  height: number;
  size_kb: number;
  aspect_ratio: string;
  ocr_text?: string;
  detected_signatures?: Array<{ code: string; label: string; hint: string }>;
}

export interface VisionDebuggerPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

/**
 * Compresses large screenshots/camera photos to clean JPEG under ~900 KB
 * so Vercel's 4.5 MB body limit is never exceeded and VLM latency stays fast.
 */
async function compressImageFileToDataUrl(file: File, maxDim = 1600): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Failed to read image file."));
    reader.onload = () => {
      const rawUrl = String(reader.result || "");
      if (file.size <= 350_000) {
        resolve(rawUrl);
        return;
      }
      const img = new Image();
      img.onerror = () => resolve(rawUrl);
      img.onload = () => {
        let { width, height } = img;
        if (width > maxDim || height > maxDim) {
          const scale = Math.min(maxDim / width, maxDim / height);
          width = Math.max(1, Math.round(width * scale));
          height = Math.max(1, Math.round(height * scale));
        }
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve(rawUrl);
          return;
        }
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, width, height);
        ctx.drawImage(img, 0, 0, width, height);
        let compressed = canvas.toDataURL("image/jpeg", 0.84);
        if (compressed.length > 1_600_000) {
          compressed = canvas.toDataURL("image/jpeg", 0.68);
        }
        resolve(compressed);
      };
      img.src = rawUrl;
    };
    reader.readAsDataURL(file);
  });
}

export const VisionDebuggerPanel: React.FC<VisionDebuggerPanelProps> = ({
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>("");
  const [mode, setMode] = useState<VisionMode>("error_fix");
  const [prompt, setPrompt] = useState("");
  const [codeContext, setCodeContext] = useState("");
  const [showCodeContext, setShowCodeContext] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [telemetry, setTelemetry] = useState<InspectedMetadata | null>(null);
  const [report, setReport] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const loadImageFile = async (file: File) => {
    if (!file.type.startsWith("image/")) {
      setErrorMsg("Please select or paste a PNG, JPEG, or WEBP screenshot.");
      return;
    }
    setErrorMsg(null);
    setTelemetry(null);
    setReport("");
    setLatencyMs(null);
    setFileName(file.name || "pasted-screenshot.jpg");
    const dataUrl = await compressImageFileToDataUrl(file);
    setImageDataUrl(dataUrl);
    if (onToast) onToast("Screenshot loaded into Vision Debugger!");
  };

  const handlePaste = async (e: React.ClipboardEvent<HTMLDivElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          e.preventDefault();
          await loadImageFile(blob);
          return;
        }
      }
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      await loadImageFile(file);
    }
  };

  const stopAnalysis = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsAnalyzing(false);
  };

  const runVisionDebug = async () => {
    if (!imageDataUrl || isAnalyzing) return;
    setIsAnalyzing(true);
    setErrorMsg(null);
    setReport("");
    setLatencyMs(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/vision", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          image_data_url: imageDataUrl,
          prompt: prompt.trim(),
          mode,
          code_context: showCodeContext && codeContext.trim() ? codeContext.trim() : null,
          model_slug: modelSlug,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(
          errData?.detail || errData?.error || "Vision Debugger failed (HTTP " + res.status + ")."
        );
        setIsAnalyzing(false);
        return;
      }

      await consumeSseStream(
        res.body,
        ({ event, data }) => {
          const payloadStr = data.trim();
          if (!payloadStr || payloadStr === "[DONE]") return;
          try {
            const payload = JSON.parse(payloadStr);
            if (event === "image_inspected") {
              setTelemetry(payload as InspectedMetadata);
            } else if (event === "token" && typeof payload.delta === "string") {
              setReport((prev) => prev + payload.delta);
            } else if (event === "error") {
              setErrorMsg(payload.error || payload.code || "Vision analysis error.");
            } else if (event === "done") {
              setLatencyMs(
                typeof payload.total_latency_ms === "number" ? payload.total_latency_ms : null
              );
            }
          } catch {
            // Ignore malformed SSE frames
          }
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsAnalyzing(false);
      abortRef.current = null;
    }
  };

  const copyFix = async () => {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(report);
      if (onToast) onToast("Vision diagnosis & code fix copied!");
    } catch {
      // Ignore clipboard permission errors
    }
  };

  return (
    <div
      onPaste={handlePaste}
      style={{
        background: "linear-gradient(155deg, #070c18 0%, #0f172a 100%)",
        border: "1px solid rgba(249, 115, 22, 0.42)",
        borderRadius: 18,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        boxShadow: "0 20px 55px rgba(0, 0, 0, 0.52)",
      }}
    >
      <style>{`
        @keyframes lumoVisionLaserScan {
          0% { top: 0%; opacity: 0.95; }
          50% { top: 96%; opacity: 1; }
          100% { top: 0%; opacity: 0.95; }
        }
      `}</style>

      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div>
          <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316" }}>
            👁️ LUMO Vision & Screenshot Debugger
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Paste (Ctrl+V) or upload any error traceback, UI mockup, or architecture diagram
          </div>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            onClick={() => setShowCodeContext((v) => !v)}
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
            {showCodeContext ? "Hide Code Context" : "+ Attach Code File"}
          </button>
          {onClose && (
            <button
              type="button"
              onClick={() => {
                stopAnalysis();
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

      {/* Mode Selector */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {(
          [
            ["error_fix", "🐛 Error & StackTrace Fix"],
            ["ui_to_code", "🎨 Screenshot → React/HTML"],
            ["ui_audit", "📐 UI/UX & Layout Audit"],
            ["diagram_to_arch", "🏗️ Diagram → Architecture"],
          ] as Array<[VisionMode, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            disabled={isAnalyzing}
            onClick={() => setMode(key)}
            style={{
              padding: "6px 12px",
              borderRadius: 999,
              fontSize: 12.5,
              fontWeight: 600,
              cursor: isAnalyzing ? "not-allowed" : "pointer",
              background: mode === key ? "#F97316" : "rgba(255,255,255,0.06)",
              color: mode === key ? "#0B1120" : "#CBD5E1",
              border: mode === key ? "1px solid #F97316" : "1px solid rgba(255,255,255,0.12)",
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Drag & Drop / Clipboard Upload Zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => {
          if (!imageDataUrl) fileInputRef.current?.click();
        }}
        style={{
          position: "relative",
          border: isDragging
            ? "2px dashed #F97316"
            : "1.5px dashed rgba(255,255,255,0.22)",
          borderRadius: 14,
          background: isDragging ? "rgba(249, 115, 22, 0.08)" : "rgba(2, 6, 23, 0.75)",
          padding: imageDataUrl ? 10 : 26,
          textAlign: "center",
          cursor: imageDataUrl ? "default" : "pointer",
          overflow: "hidden",
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          style={{ display: "none" }}
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) void loadImageFile(f);
          }}
        />

        {!imageDataUrl ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 6, alignItems: "center" }}>
            <div style={{ fontSize: 24 }}>📸</div>
            <div style={{ fontSize: 13.5, fontWeight: 700, color: "#F8FAFC" }}>
              Drop screenshot here, click to browse, or press Ctrl+V anywhere in this panel
            </div>
            <div style={{ fontSize: 11.5, color: "#94A3B8" }}>
              Supports PNG, JPEG, WEBP · Auto-compressed for fast multimodal inference
            </div>
          </div>
        ) : (
          <div style={{ position: "relative", display: "inline-block", maxWidth: "100%" }}>
            <img
              src={imageDataUrl}
              alt={fileName || "Uploaded screenshot"}
              style={{
                maxHeight: 320,
                maxWidth: "100%",
                borderRadius: 10,
                display: "block",
                border: "1px solid rgba(255,255,255,0.14)",
              }}
            />

            {isAnalyzing && (
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  right: 0,
                  height: 3,
                  background: "linear-gradient(90deg, transparent, #22C55E, #F97316, transparent)",
                  boxShadow: "0 0 16px #22C55E, 0 0 28px #F97316",
                  animation: "lumoVisionLaserScan 2.1s ease-in-out infinite",
                }}
              />
            )}

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 8, gap: 8 }}>
              <span style={{ fontSize: 11.5, color: "#94A3B8" }}>{fileName}</span>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  style={{
                    background: "rgba(255,255,255,0.08)",
                    border: "1px solid rgba(255,255,255,0.14)",
                    color: "#E2E8F0",
                    borderRadius: 6,
                    padding: "4px 9px",
                    fontSize: 11.5,
                    cursor: "pointer",
                  }}
                >
                  Replace
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setImageDataUrl(null);
                    setTelemetry(null);
                    setReport("");
                  }}
                  style={{
                    background: "rgba(239, 68, 68, 0.16)",
                    border: "1px solid rgba(239, 68, 68, 0.35)",
                    color: "#FCA5A5",
                    borderRadius: 6,
                    padding: "4px 9px",
                    fontSize: 11.5,
                    cursor: "pointer",
                  }}
                >
                  Remove
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      {showCodeContext && (
        <textarea
          rows={4}
          value={codeContext}
          onChange={(e) => setCodeContext(e.target.value)}
          placeholder="Optional: paste the related source file code so LUMO can output an exact line-level patch..."
          style={{
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: 10,
            color: "#F8FAFC",
            fontFamily: "monospace",
            fontSize: 12,
          }}
        />
      )}

      {/* Prompt + Action */}
      <div style={{ display: "flex", gap: 8 }}>
        <input
          type="text"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && imageDataUrl && !isAnalyzing) void runVisionDebug();
          }}
          placeholder="Optional note (e.g. Fix this Vercel build error or convert to Tailwind component)..."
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
        {isAnalyzing ? (
          <button
            type="button"
            onClick={stopAnalysis}
            style={{
              background: "#EF4444",
              color: "#FFF",
              border: "none",
              borderRadius: 10,
              padding: "9px 16px",
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            disabled={!imageDataUrl}
            onClick={() => void runVisionDebug()}
            style={{
              background: imageDataUrl ? "linear-gradient(135deg, #F97316, #EA580C)" : "rgba(255,255,255,0.08)",
              color: imageDataUrl ? "#0B1120" : "#64748B",
              border: "none",
              borderRadius: 10,
              padding: "9px 18px",
              fontWeight: 800,
              cursor: imageDataUrl ? "pointer" : "not-allowed",
            }}
          >
            Analyze Screenshot
          </button>
        )}
      </div>

      {/* Inspected Telemetry & Signature Badges */}
      {telemetry && (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 10,
            padding: 10,
            fontSize: 12,
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          <div style={{ color: "#CBD5E1" }}>
            <strong>Inspected Screenshot:</strong> {telemetry.width}×{telemetry.height}px ·{" "}
            {telemetry.mime_type} · {telemetry.size_kb} KB · Aspect {telemetry.aspect_ratio}
          </div>
          {telemetry.detected_signatures && telemetry.detected_signatures.length > 0 && (
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {telemetry.detected_signatures.map((sig) => (
                <span
                  key={sig.code}
                  title={sig.hint}
                  style={{
                    background: "rgba(249, 115, 22, 0.16)",
                    border: "1px solid rgba(249, 115, 22, 0.35)",
                    color: "#FDBA74",
                    borderRadius: 6,
                    padding: "2px 8px",
                    fontSize: 11.5,
                  }}
                >
                  ⚡ {sig.label}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {errorMsg && (
        <div
          style={{
            background: "rgba(239, 68, 68, 0.12)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            borderRadius: 10,
            padding: "9px 12px",
            color: "#FCA5A5",
            fontSize: 13,
          }}
        >
          {errorMsg}
        </div>
      )}

      {/* Streaming Diagnosis & Copy-Paste Code Fix */}
      {report && (
        <div
          style={{
            background: "#0F172A",
            border: "1px solid rgba(249, 115, 22, 0.3)",
            borderRadius: 12,
            padding: 14,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <span style={{ fontSize: 12, color: "#94A3B8" }}>
              {latencyMs ? "Diagnosed in " + (latencyMs / 1000).toFixed(1) + "s" : "Analyzing pixels & stack trace..."}
            </span>
            <button
              type="button"
              onClick={() => void copyFix()}
              style={{
                background: "rgba(249, 115, 22, 0.16)",
                border: "1px solid rgba(249, 115, 22, 0.35)",
                color: "#FDBA74",
                borderRadius: 8,
                padding: "4px 10px",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              Copy Fix
            </button>
          </div>
          {React.createElement(Markdown, { content: report, isStreaming: isAnalyzing, onToast })}
        </div>
      )}

      {report && (
        <button
          type="button"
          onClick={() =>
            window.dispatchEvent(
              new CustomEvent("lumo:chat-result", {
                detail: {
                  userText: "Vision Debugger Analysis",
                  assistantText: `### Vision Debugger Analysis\n\n${report}`,
                  toast: "Vision Debugger Analysis sent to chat",
                },
              })
            )
          }
          style={{
            marginTop: 10,
            padding: "8px 14px",
            borderRadius: 10,
            border: "1px solid var(--lumo-primary)",
            background: "var(--lumo-primary)",
            color: "#fff",
            fontSize: 12.5,
            fontWeight: 600,
            cursor: "pointer",
          }}
        >
          Send to Main Chat →
        </button>
      )}
    </div>
  );
};
