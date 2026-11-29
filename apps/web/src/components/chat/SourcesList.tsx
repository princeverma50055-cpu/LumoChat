"use client";

import React from "react";

export interface CitationItem {
  id: string | number;
  title: string;
  url: string;
  quote_span?: string;
}

export const SourcesList: React.FC<{ citations?: CitationItem[] }> = ({ citations }) => {
  if (!citations || citations.length === 0) return null;

  return (
    <div
      aria-label="Verified sources"
      style={{
        display: "flex",
        flexWrap: "wrap",
        gap: 6,
        marginTop: 10,
        paddingTop: 8,
        borderTop: "1px solid rgba(255,255,255,0.08)",
      }}
    >
      {citations.map((c, idx) => {
        const safeUrl =
          c.url && (c.url.startsWith("https://") || c.url.startsWith("http://")) ? c.url : "#";
        return (
          <a
            key={String(c.id) + "-" + idx}
            href={safeUrl}
            target="_blank"
            rel="noopener noreferrer"
            title={c.quote_span || c.title}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 5,
              padding: "4px 9px",
              borderRadius: 9999,
              background: "rgba(249, 115, 22, 0.12)",
              border: "1px solid rgba(249, 115, 22, 0.35)",
              color: "#fdba74",
              fontSize: 12,
              fontWeight: 600,
              textDecoration: "none",
              maxWidth: 240,
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
          >
            <span style={{ color: "#F97316" }}>[{idx + 1}]</span>
            <span>{c.title || safeUrl}</span>
          </a>
        );
      })}
    </div>
  );
};
