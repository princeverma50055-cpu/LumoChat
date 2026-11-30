"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

type ArtifactType = "html" | "svg" | "mermaid" | "react";
type LayoutMode = "split" | "preview" | "code";
type ViewportSize = "desktop" | "tablet" | "mobile";

interface StarterTemplate {
  id: string;
  title: string;
  artifact_type: ArtifactType;
  description: string;
  code: string;
}

interface ArtifactVersionItem {
  version: number;
  note: string;
  char_count: number;
  created_at: string;
}

interface ArtifactItem {
  id: string;
  title: string;
  artifact_type: ArtifactType;
  code: string;
  current_version: number;
  versions: ArtifactVersionItem[];
}

export interface ArtifactsCanvasPanelProps {
  userId?: string;
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

function buildClientPreviewHtml(type: ArtifactType, code: string): string {
  const raw = (code || "").trim();
  if (type === "html") {
    if (raw.toLowerCase().includes("<html") || raw.toLowerCase().includes("<!doctype")) {
      return raw;
    }
    return (
      "<!DOCTYPE html><html><head><meta charset='UTF-8'/>" +
      "<style>body{margin:0;padding:16px;background:#020617;color:#f8fafc;font-family:system-ui,sans-serif;}</style>" +
      "</head><body>" +
      raw +
      "</body></html>"
    );
  }
  if (type === "svg") {
    return (
      "<!DOCTYPE html><html><head><meta charset='UTF-8'/>" +
      "<style>html,body{margin:0;height:100%;display:flex;align-items:center;justify-content:center;background:#020617;overflow:hidden;}</style>" +
      "</head><body>" +
      raw +
      "</body></html>"
    );
  }
  if (type === "mermaid") {
    const esc = raw.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return (
      "<!DOCTYPE html><html><head><meta charset='UTF-8'/>" +
      "<script src='https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js'></script>" +
      "<style>body{margin:0;padding:20px;background:#020617;color:#f8fafc;display:flex;justify-content:center;align-items:center;min-height:100vh;}</style>" +
      "</head><body><div class='mermaid'>" +
      esc +
      "</div><script>mermaid.initialize({startOnLoad:true,theme:'dark'});</script></body></html>"
    );
  }
  const safeJsx = raw.replace(/<\/script>/gi, "<\\/script>");
  return (
    "<!DOCTYPE html><html><head><meta charset='UTF-8'/>" +
    "<script crossorigin src='https://unpkg.com/react@18/umd/react.development.js'></script>" +
    "<script crossorigin src='https://unpkg.com/react-dom@18/umd/react-dom.development.js'></script>" +
    "<script src='https://unpkg.com/@babel/standalone/babel.min.js'></script>" +
    "<style>body{margin:0;padding:20px;background:#020617;color:#f8fafc;font-family:system-ui,sans-serif;}</style>" +
    "</head><body><div id='root'></div><script type='text/babel'>" +
    safeJsx +
    "\nif(typeof App!=='undefined'){ReactDOM.createRoot(document.getElementById('root')).render(React.createElement(App));}</script></body></html>"
  );
}

export const ArtifactsCanvasPanel: React.FC<ArtifactsCanvasPanelProps> = ({
  userId = "default",
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [templates, setTemplates] = useState<StarterTemplate[]>([]);
  const [savedArtifacts, setSavedArtifacts] = useState<ArtifactItem[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [title, setTitle] = useState("Animated Neon AI Metrics Dashboard");
  const [artifactType, setArtifactType] = useState<ArtifactType>("html");
  const [code, setCode] = useState("");
  const [layoutMode, setLayoutMode] = useState<LayoutMode>("split");
  const [viewport, setViewport] = useState<ViewportSize>("desktop");
  const [aiPrompt, setAiPrompt] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [iframeKey, setIframeKey] = useState(0);
  const [showVersions, setShowVersions] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/artifacts?user_id=" + encodeURIComponent(userId));
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        const tmpls: StarterTemplate[] = Array.isArray(data.templates) ? data.templates : [];
        const arts: ArtifactItem[] = Array.isArray(data.artifacts) ? data.artifacts : [];
        setTemplates(tmpls);
        setSavedArtifacts(arts);
        if (!code && tmpls.length > 0) {
          setTitle(tmpls[0].title);
          setArtifactType(tmpls[0].artifact_type);
          setCode(tmpls[0].code);
        }
      }
    } catch (err) {
      setErrorMsg((err as Error)?.message || "Artifacts Canvas unreachable.");
    }
  }, [userId, code]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const activeArtifact = savedArtifacts.find((a) => a.id === activeId) || null;
  const previewSrcDoc = useMemo(
    () => buildClientPreviewHtml(artifactType, code),
    [artifactType, code]
  );

  const saveSnapshot = async (note = "Canvas snapshot") => {
    if (!code.trim()) return;
    setErrorMsg(null);
    if (activeId) {
      const res = await fetch("/api/lumo/artifacts", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ artifact_id: activeId, title, code, note }),
      });
      if (res.ok) {
        await loadAll();
        if (onToast) onToast("New artifact version saved!");
      }
    } else {
      const res = await fetch("/api/lumo/artifacts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "create",
          user_id: userId,
          title,
          artifact_type: artifactType,
          code,
          note,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data?.artifact?.id) {
        setActiveId(data.artifact.id);
        await loadAll();
        if (onToast) onToast("Artifact saved to Canvas library!");
      }
    }
  };

  const restoreVersion = async (ver: number) => {
    if (!activeId) return;
    const res = await fetch("/api/lumo/artifacts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "restore", artifact_id: activeId, version: ver }),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok && data?.artifact) {
      setCode(data.artifact.code);
      await loadAll();
      if (onToast) onToast("Restored version v" + ver);
    }
  };

  const generateWithAi = async () => {
    if (aiPrompt.trim().length < 3 || isGenerating) return;
    setIsGenerating(true);
    setErrorMsg(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/artifacts", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          action: "generate",
          prompt: aiPrompt.trim(),
          artifact_type: artifactType,
          existing_code: code || null,
          model_slug: modelSlug,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(errData?.detail || "AI artifact generation failed.");
        setIsGenerating(false);
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let currentEvent = "message";
      let streamed = "";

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
              streamed += payload.delta;
              setCode(streamed);
            } else if (currentEvent === "done" && typeof payload.code === "string") {
              setCode(payload.code);
              setIframeKey((k) => k + 1);
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Generation error.");
            }
          } catch {}
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsGenerating(false);
      abortRef.current = null;
    }
  };

  const downloadArtifact = () => {
    const ext =
      artifactType === "svg"
        ? "svg"
        : artifactType === "mermaid"
        ? "mmd"
        : artifactType === "react"
        ? "jsx"
        : "html";
    const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = (title.toLowerCase().replace(/[^a-z0-9]+/g, "-") || "lumo-artifact") + "." + ext;
    a.click();
    URL.revokeObjectURL(url);
  };

  const previewWidth =
    viewport === "mobile" ? "390px" : viewport === "tablet" ? "768px" : "100%";

  return (
    <div
      style={{
        background: "linear-gradient(145deg, #090e1a 0%, #0f172a 100%)",
        border: "1px solid rgba(249, 115, 22, 0.4)",
        borderRadius: 18,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        boxShadow: "0 20px 50px rgba(0, 0, 0, 0.45)",
      }}
    >
      {/* Animated Header */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
        <div>
          <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316", letterSpacing: "0.3px" }}>
            🎨 LUMO Live Interactive Artifacts (Canvas)
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Real-time sandboxed HTML / CSS / JS / SVG / Mermaid / React preview with version history
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <button
            type="button"
            onClick={() => saveSnapshot("Manual Canvas save")}
            style={{
              background: "rgba(34, 197, 94, 0.16)",
              border: "1px solid rgba(34, 197, 94, 0.4)",
              color: "#86EFAC",
              borderRadius: 8,
              padding: "6px 10px",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            💾 Save Version
          </button>
          <button
            type="button"
            onClick={() => setShowVersions((v) => !v)}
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
            🕒 History ({activeArtifact?.versions.length || 0})
          </button>
          <button
            type="button"
            onClick={downloadArtifact}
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
            ⬇ Export
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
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

      {/* Starter Templates Bar */}
      {templates.length > 0 && (
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
          <span style={{ fontSize: 11.5, color: "#94A3B8", fontWeight: 700 }}>TEMPLATES:</span>
          {templates.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => {
                setActiveId(null);
                setTitle(t.title);
                setArtifactType(t.artifact_type);
                setCode(t.code);
                setIframeKey((k) => k + 1);
              }}
              style={{
                background: "rgba(249, 115, 22, 0.12)",
                border: "1px solid rgba(249, 115, 22, 0.3)",
                color: "#FDBA74",
                borderRadius: 999,
                padding: "4px 10px",
                fontSize: 11.5,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              ✨ {t.title}
            </button>
          ))}
        </div>
      )}

      {/* AI Generate / Refine Bar */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        <select
          value={artifactType}
          onChange={(e) => setArtifactType(e.target.value as ArtifactType)}
          style={{
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: "8px 10px",
            color: "#F8FAFC",
            fontSize: 12.5,
          }}
        >
          <option value="html">HTML / CSS / JS</option>
          <option value="svg">Animated SVG</option>
          <option value="mermaid">Mermaid Diagram</option>
          <option value="react">React JSX</option>
        </select>
        <input
          type="text"
          value={aiPrompt}
          onChange={(e) => setAiPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !isGenerating) generateWithAi();
          }}
          placeholder="Ask LUMO AI to build or refine this interactive artifact..."
          style={{
            flex: 1,
            minWidth: 220,
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: "8px 12px",
            color: "#F8FAFC",
            fontSize: 13,
          }}
        />
        <button
          type="button"
          onClick={
            isGenerating
              ? () => {
                  abortRef.current?.abort();
                  setIsGenerating(false);
                }
              : generateWithAi
          }
          style={{
            background: isGenerating ? "#EF4444" : "linear-gradient(135deg, #F97316, #EA580C)",
            color: isGenerating ? "#FFF" : "#0B1120",
            border: "none",
            borderRadius: 10,
            padding: "8px 16px",
            fontWeight: 700,
            cursor: "pointer",
            fontSize: 13,
          }}
        >
          {isGenerating ? "Stop" : "⚡ AI Build"}
        </button>
      </div>

      {/* Layout & Viewport Controls */}
      <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", gap: 6 }}>
          {(["split", "preview", "code"] as LayoutMode[]).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setLayoutMode(m)}
              style={{
                padding: "5px 10px",
                borderRadius: 8,
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
                background: layoutMode === m ? "#F97316" : "rgba(255,255,255,0.06)",
                color: layoutMode === m ? "#0B1120" : "#CBD5E1",
                border: "1px solid rgba(255,255,255,0.12)",
              }}
            >
              {m.toUpperCase()}
            </button>
          ))}
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          {(["desktop", "tablet", "mobile"] as ViewportSize[]).map((vp) => (
            <button
              key={vp}
              type="button"
              onClick={() => setViewport(vp)}
              style={{
                padding: "5px 10px",
                borderRadius: 8,
                fontSize: 11.5,
                cursor: "pointer",
                background: viewport === vp ? "rgba(56, 189, 248, 0.2)" : "rgba(255,255,255,0.05)",
                color: viewport === vp ? "#7DD3FC" : "#94A3B8",
                border: "1px solid rgba(255,255,255,0.12)",
              }}
            >
              {vp}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setIframeKey((k) => k + 1)}
            style={{
              padding: "5px 10px",
              borderRadius: 8,
              fontSize: 11.5,
              cursor: "pointer",
              background: "rgba(255,255,255,0.06)",
              color: "#E2E8F0",
              border: "1px solid rgba(255,255,255,0.12)",
            }}
          >
            ↻ Reload
          </button>
        </div>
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

      {showVersions && activeArtifact && activeArtifact.versions.length > 0 && (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 10,
            padding: 10,
            display: "flex",
            gap: 8,
            flexWrap: "wrap",
          }}
        >
          {activeArtifact.versions.map((v) => (
            <button
              key={v.version}
              type="button"
              onClick={() => restoreVersion(v.version)}
              style={{
                background: "rgba(255,255,255,0.06)",
                border: "1px solid rgba(255,255,255,0.14)",
                color: "#E2E8F0",
                borderRadius: 8,
                padding: "5px 9px",
                fontSize: 11.5,
                cursor: "pointer",
              }}
            >
              v{v.version}: {v.note}
            </button>
          ))}
        </div>
      )}

      {/* Main Split-Pane Editor + Live Sandboxed Preview */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: layoutMode === "split" ? "repeat(auto-fit, minmax(320px, 1fr))" : "1fr",
          gap: 12,
          minHeight: 420,
        }}
      >
        {(layoutMode === "split" || layoutMode === "code") && (
          <textarea
            value={code}
            onChange={(e) => setCode(e.target.value)}
            spellCheck={false}
            style={{
              width: "100%",
              minHeight: 420,
              background: "#020617",
              border: "1px solid rgba(255,255,255,0.12)",
              borderRadius: 12,
              padding: 12,
              color: "#E2E8F0",
              fontFamily: "monospace",
              fontSize: 12.5,
              lineHeight: 1.5,
              resize: "vertical",
            }}
          />
        )}

        {(layoutMode === "split" || layoutMode === "preview") && (
          <div
            style={{
              background: "#020617",
              border: "1px solid rgba(249, 115, 22, 0.3)",
              borderRadius: 12,
              overflow: "hidden",
              display: "flex",
              justifyContent: "center",
              minHeight: 420,
            }}
          >
            <iframe
              key={iframeKey}
              title={title}
              srcDoc={previewSrcDoc}
              sandbox="allow-scripts"
              style={{
                width: previewWidth,
                height: 440,
                border: "none",
                background: "#020617",
                transition: "width 0.3s ease",
              }}
            />
          </div>
        )}
      </div>
    </div>
  );
};
