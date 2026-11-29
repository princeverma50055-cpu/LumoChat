"use client";

import React, { useState } from "react";

const EXT_MAP: Record<string, string> = {
  python: "py",
  py: "py",
  javascript: "js",
  js: "js",
  typescript: "ts",
  ts: "ts",
  tsx: "tsx",
  jsx: "jsx",
  html: "html",
  css: "css",
  json: "json",
  sql: "sql",
  bash: "sh",
  sh: "sh",
  java: "java",
  c: "c",
  cpp: "cpp",
  go: "go",
  rust: "rs",
  yaml: "yml",
  markdown: "md",
  md: "md",
};

export interface CodeBlockProps {
  language: string;
  code: string;
  isStreaming?: boolean;
  onToast?: (msg: string) => void;
}

export const CodeBlock: React.FC<CodeBlockProps> = React.memo(
  ({ language, code, isStreaming = false, onToast }) => {
    const [collapsed, setCollapsed] = useState(false);
    const [fullscreen, setFullscreen] = useState(false);
    const [copied, setCopied] = useState(false);

    const lines = code.replace(/\n$/, "").split("\n");
    const cleanLang = (language || "text").toLowerCase();
    const ext = EXT_MAP[cleanLang] || "txt";
    const filename = "lumo_snippet." + ext;

    const handleCopy = () => {
      navigator.clipboard?.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
      onToast?.("Copied " + lines.length + " lines (" + cleanLang.toUpperCase() + ")");
    };

    const handleDownload = () => {
      const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
      onToast?.("Downloaded " + filename);
    };

    return (
      <div
        style={{
          margin: "10px 0",
          borderRadius: 12,
          border: "1px solid rgba(255,255,255,0.12)",
          background: "#0d1117",
          color: "#e6edf3",
          overflow: "hidden",
          ...(fullscreen
            ? {
                position: "fixed",
                inset: 14,
                zIndex: 160,
                display: "flex",
                flexDirection: "column",
              }
            : {}),
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: 8,
            padding: "8px 12px",
            background: "#161b22",
            borderBottom: "1px solid rgba(255,255,255,0.08)",
            fontSize: 12,
          }}
        >
          <span style={{ color: "#F97316", fontWeight: 700 }}>
            {cleanLang.toUpperCase()} • {lines.length} lines
            {isStreaming ? " • Generating…" : ""}
          </span>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              type="button"
              onClick={handleCopy}
              style={{
                background: copied ? "#16a34a" : "#F97316",
                color: "#ffffff",
                border: "none",
                borderRadius: 6,
                padding: "3px 10px",
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              {copied ? "✓ Copied" : "Copy"}
            </button>
            <button type="button" onClick={handleDownload} style={hdrBtnStyle}>
              Download
            </button>
            <button
              type="button"
              onClick={() => setCollapsed((p) => !p)}
              style={hdrBtnStyle}
            >
              {collapsed ? "Expand" : "Collapse"}
            </button>
            <button
              type="button"
              onClick={() => setFullscreen((p) => !p)}
              style={hdrBtnStyle}
            >
              {fullscreen ? "Exit" : "Fullscreen"}
            </button>
          </div>
        </div>

        {!collapsed && (
          <pre
            style={{
              margin: 0,
              padding: "12px 14px",
              fontSize: 13.5,
              lineHeight: 1.6,
              overflowX: "auto",
              maxHeight: fullscreen ? "100%" : 460,
              fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
            }}
          >
            <code>
              {lines.map((ln, idx) => (
                <div key={idx} style={{ display: "flex", gap: 14 }}>
                  <span
                    style={{
                      minWidth: 26,
                      color: "#6e7681",
                      userSelect: "none",
                      textAlign: "right",
                      fontSize: 12,
                    }}
                  >
                    {idx + 1}
                  </span>
                  <span style={{ whiteSpace: "pre" }}>{ln}</span>
                </div>
              ))}
            </code>
          </pre>
        )}
      </div>
    );
  }
);

CodeBlock.displayName = "CodeBlock";

const hdrBtnStyle: React.CSSProperties = {
  background: "rgba(255,255,255,0.08)",
  color: "#e6edf3",
  border: "1px solid rgba(255,255,255,0.14)",
  borderRadius: 6,
  padding: "3px 9px",
  fontSize: 12,
  cursor: "pointer",
};
