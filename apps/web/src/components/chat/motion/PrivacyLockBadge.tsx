"use client";

import React, { memo, useState } from "react";

export interface FirewallCategorySummary {
  code: string;
  label: string;
  count: number;
}

export interface FirewallSummary {
  redacted_count: number;
  categories: FirewallCategorySummary[];
  vault_ephemeral?: boolean;
  latency_ms?: number;
}

export const PrivacyLockBadge: React.FC<{ summary?: FirewallSummary | null }> = memo(({ summary }) => {
  const [expanded, setExpanded] = useState(false);

  if (!summary || !summary.redacted_count || summary.redacted_count <= 0) {
    return null;
  }

  const count = summary.redacted_count;
  const label = `${count} private ${count === 1 ? "item" : "items"} hidden from the model`;

  return (
    <div>
      <button
        type="button"
        className="lumo-privacy-lock-pill"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
      >
        <span aria-hidden="true">🔒</span>
        <span>{label}</span>
      </button>

      {expanded && summary.categories?.length > 0 ? (
        <div
          style={{
            marginTop: 6,
            padding: "8px 10px",
            borderRadius: 10,
            background: "rgba(6, 78, 59, 0.25)",
            border: "1px solid rgba(52, 211, 153, 0.25)",
            fontSize: 11.5,
            color: "#d1fae5",
            lineHeight: 1.45,
          }}
        >
          <div style={{ fontWeight: 700, marginBottom: 4 }}>
            Ephemeral Indian Privacy Vault (never saved to pgvector):
          </div>
          {summary.categories.map((c) => (
            <div key={c.code}>
              • {c.label}: {c.count}
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
});

PrivacyLockBadge.displayName = "PrivacyLockBadge";
