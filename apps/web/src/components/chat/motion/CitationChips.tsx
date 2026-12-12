"use client";

import React, { memo, useState } from "react";

export interface CitationSource {
  index?: number;
  title: string;
  url: string;
  domain?: string;
  snippet?: string;
}

export interface CitationChipsProps {
  sources: CitationSource[];
  citedIndices?: number[];
}

/**
 * Staggered (40ms) citation pills with tap/hover popover showing title, domain, and 2-line snippet.
 */
export const CitationChips: React.FC<CitationChipsProps> = memo(({ sources, citedIndices }) => {
  const [activeIdx, setActiveIdx] = useState<number | null>(null);

  if (!sources || sources.length === 0) return null;

  const filtered =
    citedIndices && citedIndices.length > 0
      ? sources.filter((s, i) => citedIndices.includes(s.index || i + 1))
      : sources;

  if (filtered.length === 0) return null;
  const activeSource = activeIdx !== null ? filtered[activeIdx] || null : null;

  return (
    <div style={{ marginTop: 6 }}>
      <div className="lumo-citation-strip" aria-label="Cited sources">
        {filtered.map((src, i) => {
          const num = src.index || i + 1;
          const domain =
            src.domain ||
            (() => {
              try {
                return new URL(src.url).hostname.replace(/^www\./, "");
              } catch {
                return src.title.slice(0, 24);
              }
            })();

          return (
            <button
              key={`${src.url}-${num}`}
              type="button"
              className="lumo-citation-pill"
              style={{ ["--stagger-idx" as string]: i }}
              onClick={() => setActiveIdx((cur) => (cur === i ? null : i))}
              onMouseEnter={() => setActiveIdx(i)}
              aria-expanded={activeIdx === i}
            >
              <span style={{ opacity: 0.85 }}>[{num}]</span>
              <span>{domain}</span>
            </button>
          );
        })}
      </div>

      {activeSource ? (
        <div
          style={{
            marginTop: 4,
            padding: "9px 11px",
            borderRadius: 11,
            background: "rgba(15, 23, 42, 0.92)",
            border: "1px solid rgba(96, 165, 250, 0.34)",
            fontSize: 12,
            color: "#e2e8f0",
            maxWidth: 520,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 3 }}>
            <strong style={{ color: "#f8fafc" }}>{activeSource.title}</strong>
            <a
              href={activeSource.url}
              target="_blank"
              rel="noopener noreferrer"
              style={{ color: "#60a5fa", fontSize: 11.5, whiteSpace: "nowrap" }}
            >
              Open ↗
            </a>
          </div>
          <div style={{ fontSize: 11, color: "#93c5fd", marginBottom: 4 }}>
            {activeSource.domain || activeSource.url}
          </div>
          {activeSource.snippet ? (
            <div
              style={{
                fontSize: 11.5,
                color: "#cbd5e1",
                lineHeight: 1.45,
                display: "-webkit-box",
                WebkitLineClamp: 2,
                WebkitBoxOrient: "vertical",
                overflow: "hidden",
              }}
            >
              {activeSource.snippet}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
});

CitationChips.displayName = "CitationChips";
