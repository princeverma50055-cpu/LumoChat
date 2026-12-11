"use client";

import React, { useRef, useState } from "react";
import { Markdown } from "./Markdown";

type AuditFocus = "full" | "security" | "architecture" | "pr_fixes";

interface RepoMetadata {
  repo_key: string;
  branch: string;
  description: string;
  stars: number;
  forks: number;
  open_issues: number;
  html_url: string;
  languages: Record<string, number>;
  total_tree_files: number;
  selected_file_count: number;
}

interface StaticFinding {
  id: string;
  rule_id: string;
  severity: string;
  file: string;
  line: number;
  title: string;
  snippet: string;
  fix_hint: string;
}

interface IndexedFileItem {
  path: string;
  priority: number;
  lines: number;
  finding_count: number;
}

interface CodeSearchHit {
  file_path: string;
  chunk_index: number;
  score: number;
  code: string;
}

export interface RepoAnalyzerPanelProps {
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

const LANG_COLORS = ["#F97316", "#38BDF8", "#22C55E", "#A855F7", "#EAB308", "#EC4899"];

export const RepoAnalyzerPanel: React.FC<RepoAnalyzerPanelProps> = ({
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [repoUrl, setRepoUrl] = useState("https://github.com/princeverma50055-cpu/LumoChat");
  const [focus, setFocus] = useState<AuditFocus>("full");
  const [customQuestion, setCustomQuestion] = useState("");
  const [githubToken, setGithubToken] = useState("");
  const [showTokenInput, setShowTokenInput] = useState(false);

  const [isScanning, setIsScanning] = useState(false);
  const [stageMessage, setStageMessage] = useState<string | null>(null);
  const [repoMeta, setRepoMeta] = useState<RepoMetadata | null>(null);
  const [indexedFiles, setIndexedFiles] = useState<IndexedFileItem[]>([]);
  const [findings, setFindings] = useState<StaticFinding[]>([]);
  const [aiReport, setAiReport] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  // Codebase Semantic Search state
  const [codeQuery, setCodeQuery] = useState("");
  const [codeHits, setCodeHits] = useState<CodeSearchHit[]>([]);
  const [isSearchingCode, setIsSearchingCode] = useState(false);

  const abortRef = useRef<AbortController | null>(null);

  const stopScan = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsScanning(false);
    setStageMessage("Scan stopped by user.");
  };

  const startAnalysis = async () => {
    const trimmed = repoUrl.trim();
    if (!trimmed || isScanning) return;

    setIsScanning(true);
    setErrorMsg(null);
    setRepoMeta(null);
    setIndexedFiles([]);
    setFindings([]);
    setAiReport("");
    setCodeHits([]);
    setLatencyMs(null);
    setStageMessage("Connecting to GitHub API & validating repository...");

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/repo", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          action: "analyze",
          repo_url: trimmed,
          focus,
          question: customQuestion.trim() || null,
          github_token: githubToken.trim() || null,
          model_slug: modelSlug,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(
          errData?.detail || errData?.error || "Repository analysis failed (HTTP " + res.status + ")."
        );
        setIsScanning(false);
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
            if (currentEvent === "stage") {
              setStageMessage(String(payload.message || "Scanning..."));
            } else if (currentEvent === "repo_meta") {
              setRepoMeta(payload as RepoMetadata);
            } else if (currentEvent === "index_ready") {
              setIndexedFiles(Array.isArray(payload.indexed_files) ? payload.indexed_files : []);
              setFindings(Array.isArray(payload.static_findings) ? payload.static_findings : []);
              setStageMessage(
                "Indexed " +
                  String(payload.indexed_files?.length || 0) +
                  " files (" +
                  String(payload.chunk_count || 0) +
                  " semantic chunks)"
              );
            } else if (currentEvent === "token" && typeof payload.delta === "string") {
              setAiReport((prev) => prev + payload.delta);
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Repository analysis error.");
            } else if (currentEvent === "done") {
              setLatencyMs(
                typeof payload.total_latency_ms === "number" ? payload.total_latency_ms : null
              );
              setStageMessage("Codebase audit complete.");
            }
          } catch {}
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsScanning(false);
      abortRef.current = null;
    }
  };

  const runCodebaseSearch = async () => {
    if (!repoMeta || !codeQuery.trim() || isSearchingCode) return;
    setIsSearchingCode(true);
    try {
      const res = await fetch("/api/lumo/repo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "search",
          repo_key: repoMeta.repo_key,
          query: codeQuery.trim(),
          top_k: 5,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && Array.isArray(data.matches)) {
        setCodeHits(data.matches);
      }
    } finally {
      setIsSearchingCode(false);
    }
  };

  const copyReport = async () => {
    if (!aiReport) return;
    try {
      await navigator.clipboard.writeText(aiReport);
      if (onToast) onToast("Code audit & fixes copied to clipboard!");
    } catch {}
  };

  const totalLangBytes = repoMeta
    ? Object.values(repoMeta.languages || {}).reduce((acc, v) => acc + Number(v || 0), 0)
    : 0;

  return (
    <div
      style={{
        background: "linear-gradient(155deg, #070b14 0%, #0f172a 100%)",
        border: "1px solid rgba(249, 115, 22, 0.42)",
        borderRadius: 18,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        boxShadow: "0 20px 55px rgba(0, 0, 0, 0.5)",
      }}
    >
      <style>{`
        @keyframes lumoRadarPulse {
          0%, 100% { transform: scale(1); opacity: 1; }
          50% { transform: scale(1.35); opacity: 0.45; }
        }
        @keyframes lumoShimmerBar {
          0% { background-position: -200% 0; }
          100% { background-position: 200% 0; }
        }
      `}</style>

      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span
            style={{
              width: 10,
              height: 10,
              borderRadius: "50%",
              background: isScanning ? "#22C55E" : "#F97316",
              boxShadow: isScanning ? "0 0 12px #22C55E" : "0 0 10px #F97316",
              animation: isScanning ? "lumoRadarPulse 1.2s infinite" : "none",
            }}
          />
          <div>
            <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316" }}>
              🔍 LUMO GitHub Repo Analyzer & PR Fix Engine
            </div>
            <div style={{ fontSize: 12, color: "#94A3B8" }}>
              Full recursive tree indexer · Static security scanner · Semantic code search · AI PR patches
            </div>
          </div>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            onClick={() => setShowTokenInput((v) => !v)}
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
            {showTokenInput ? "Hide Token" : "🔑 Private Repo Token"}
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

      {/* Audit Focus Selector */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {(
          [
            ["full", "Full Audit & Fixes"],
            ["security", "Security & OWASP"],
            ["architecture", "Architecture & Scale"],
            ["pr_fixes", "PR Fix Generator"],
          ] as Array<[AuditFocus, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            disabled={isScanning}
            onClick={() => setFocus(key)}
            style={{
              padding: "6px 12px",
              borderRadius: 999,
              fontSize: 12.5,
              fontWeight: 600,
              cursor: isScanning ? "not-allowed" : "pointer",
              background: focus === key ? "#F97316" : "rgba(255,255,255,0.06)",
              color: focus === key ? "#0B1120" : "#CBD5E1",
              border: focus === key ? "1px solid #F97316" : "1px solid rgba(255,255,255,0.12)",
              transition: "all 0.2s ease",
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Repo URL + Controls */}
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <input
            type="text"
            value={repoUrl}
            onChange={(e) => setRepoUrl(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !isScanning) startAnalysis();
            }}
            placeholder="https://github.com/owner/repo or owner/repo"
            style={{
              flex: 2,
              minWidth: 240,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 10,
              padding: "9px 12px",
              color: "#F8FAFC",
              fontSize: 13.5,
            }}
          />
          <input
            type="text"
            value={customQuestion}
            onChange={(e) => setCustomQuestion(e.target.value)}
            placeholder="Optional focus (e.g. Audit FastAPI auth & SSE routes)"
            style={{
              flex: 2,
              minWidth: 200,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 10,
              padding: "9px 12px",
              color: "#F8FAFC",
              fontSize: 13,
            }}
          />
          {isScanning ? (
            <button
              type="button"
              onClick={stopScan}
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
              onClick={startAnalysis}
              style={{
                background: "linear-gradient(135deg, #F97316, #EA580C)",
                color: "#0B1120",
                border: "none",
                borderRadius: 10,
                padding: "9px 18px",
                fontWeight: 800,
                cursor: "pointer",
              }}
            >
              Analyze Repo
            </button>
          )}
        </div>

        {showTokenInput && (
          <input
            type="password"
            value={githubToken}
            onChange={(e) => setGithubToken(e.target.value)}
            placeholder="Optional GitHub PAT (ghp_...) — used only in-memory for this scan"
            style={{
              background: "#111827",
              border: "1px solid rgba(249, 115, 22, 0.35)",
              borderRadius: 8,
              padding: "7px 10px",
              color: "#F8FAFC",
              fontSize: 12.5,
            }}
          />
        )}
      </div>

      {/* Live Animated Scan Progress */}
      {stageMessage && (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px solid rgba(255,255,255,0.09)",
            borderRadius: 10,
            padding: "9px 12px",
            fontSize: 12.5,
            color: "#E2E8F0",
          }}
        >
          <div>{stageMessage}</div>
          {isScanning && (
            <div
              style={{
                marginTop: 6,
                height: 4,
                borderRadius: 999,
                background: "linear-gradient(90deg, #F97316, #38BDF8, #22C55E, #F97316)",
                backgroundSize: "200% 100%",
                animation: "lumoShimmerBar 1.8s linear infinite",
              }}
            />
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

      {/* Repository Telemetry & Language Bar */}
      {repoMeta && (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 12,
            padding: 12,
            display: "flex",
            flexDirection: "column",
            gap: 8,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <div>
              <a
                href={repoMeta.html_url}
                target="_blank"
                rel="noopener noreferrer"
                style={{ fontWeight: 700, fontSize: 14.5, color: "#F97316", textDecoration: "none" }}
              >
                {repoMeta.repo_key} ({repoMeta.branch})
              </a>
              {repoMeta.description && (
                <div style={{ fontSize: 12, color: "#94A3B8" }}>{repoMeta.description}</div>
              )}
            </div>
            <div style={{ display: "flex", gap: 10, fontSize: 12, color: "#CBD5E1" }}>
              <span>★ {repoMeta.stars}</span>
              <span>⑂ {repoMeta.forks}</span>
              <span>📁 {repoMeta.total_tree_files} total files</span>
              <span>⚡ {indexedFiles.length} indexed</span>
            </div>
          </div>

          {totalLangBytes > 0 && (
            <>
              <div style={{ display: "flex", height: 7, borderRadius: 999, overflow: "hidden", background: "#1E293B" }}>
                {Object.entries(repoMeta.languages)
                  .slice(0, 6)
                  .map(([lang, bytes], i) => (
                    <div
                      key={lang}
                      title={lang}
                      style={{
                        width: (Number(bytes) / totalLangBytes) * 100 + "%",
                        background: LANG_COLORS[i % LANG_COLORS.length],
                      }}
                    />
                  ))}
              </div>
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", fontSize: 11.5, color: "#94A3B8" }}>
                {Object.entries(repoMeta.languages)
                  .slice(0, 6)
                  .map(([lang, bytes], i) => (
                    <span key={lang}>
                      <span style={{ color: LANG_COLORS[i % LANG_COLORS.length] }}>●</span> {lang} (
                      {Math.round((Number(bytes) / totalLangBytes) * 100)}%)
                    </span>
                  ))}
              </div>
            </>
          )}

          {/* Semantic Codebase Search */}
          <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
            <input
              type="search"
              value={codeQuery}
              onChange={(e) => setCodeQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") runCodebaseSearch();
              }}
              placeholder="Search indexed codebase semantically (e.g. authentication middleware or SSE stream)..."
              style={{
                flex: 1,
                background: "#111827",
                border: "1px solid rgba(255,255,255,0.14)",
                borderRadius: 8,
                padding: "7px 10px",
                color: "#F8FAFC",
                fontSize: 12.5,
              }}
            />
            <button
              type="button"
              onClick={runCodebaseSearch}
              style={{
                background: "rgba(249, 115, 22, 0.16)",
                border: "1px solid rgba(249, 115, 22, 0.35)",
                color: "#FDBA74",
                borderRadius: 8,
                padding: "7px 12px",
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              {isSearchingCode ? "Searching..." : "Search Code"}
            </button>
          </div>

          {codeHits.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {codeHits.map((h, i) => (
                <div
                  key={i}
                  style={{
                    background: "#020617",
                    border: "1px solid rgba(255,255,255,0.08)",
                    borderRadius: 8,
                    padding: 8,
                    fontSize: 12,
                  }}
                >
                  <div style={{ color: "#38BDF8", fontWeight: 600 }}>
                    {h.file_path}#chunk-{h.chunk_index} · Match {Math.round(h.score * 100)}%
                  </div>
                  <pre style={{ marginTop: 4, fontSize: 11.5, color: "#CBD5E1", overflowX: "auto" }}>
                    {h.code.slice(0, 320)}
                  </pre>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Static Security & Bug Findings */}
      {findings.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: "#FCA5A5" }}>
            STATIC SCANNER FINDINGS ({findings.length})
          </div>
          {findings.slice(0, 8).map((f) => (
            <div
              key={f.id}
              style={{
                background: "rgba(239, 68, 68, 0.08)",
                border: "1px solid rgba(239, 68, 68, 0.28)",
                borderRadius: 8,
                padding: 8,
                fontSize: 12,
              }}
            >
              <div style={{ fontWeight: 700, color: "#FDBA74" }}>
                [{f.severity}] {f.title} — {f.file}:{f.line}
              </div>
              <div style={{ fontFamily: "monospace", color: "#E2E8F0", marginTop: 2 }}>{f.snippet}</div>
              <div style={{ color: "#86EFAC", marginTop: 2 }}>Fix: {f.fix_hint}</div>
            </div>
          ))}
        </div>
      )}

      {/* Streaming AI Audit & Copy-Paste Fixes */}
      {aiReport && (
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
              {latencyMs ? "Audit completed in " + (latencyMs / 1000).toFixed(1) + "s" : "Generating AI fixes..."}
            </span>
            <button
              type="button"
              onClick={copyReport}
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
              Copy PR Fixes
            </button>
          </div>
          {React.createElement(Markdown, { content: aiReport, isStreaming: isScanning, onToast })}
        </div>
      )}
    
      {aiReport && (<button type="button" onClick={() => window.dispatchEvent(new CustomEvent("lumo:chat-result", { detail: { userText: "GitHub Repo Analysis", assistantText: `### GitHub Repo Analysis\n\n${aiReport}`, toast: "GitHub Repo Analysis sent to chat" } }))} style={{ marginTop: 10, padding: "8px 14px", borderRadius: 10, border: "1px solid var(--lumo-primary)", background: "var(--lumo-primary)", color: "#fff", fontSize: 12.5, fontWeight: 600, cursor: "pointer" }}>Send to Main Chat →</button>)}
    </div>
  );
};
