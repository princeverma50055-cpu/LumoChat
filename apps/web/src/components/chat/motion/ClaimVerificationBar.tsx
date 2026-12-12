"use client";

import React, { memo, useState } from "react";

export interface ClaimItem {
  sentence: string;
  status: "verified" | "unverified" | "contradicted";
  source_indices: number[];
  reason: string;
}

export interface ClaimVerificationResult {
  verified_with_sources: boolean;
  source_count: number;
  claims: ClaimItem[];
  counts: { verified: number; unverified: number; contradicted: number };
  note?: string | null;
}

/**
 * Honest Trust UI:
 * - Green chip: verified against fetched source
 * - Amber chip: unverified
 * - Red chip: contradicted against fetched source
 * - STRICTLY ZERO fake numeric trust percentages when no sources were consulted.
 */
export const ClaimVerificationBar: React.FC<{ result?: ClaimVerificationResult | null }> = memo(
  ({ result }) => {
    const [open, setOpen] = useState(false);

    if (!result) return null;

    if (!result.verified_with_sources) {
      return (
        <div style={{ marginTop: 8 }}>
          <span className="lumo-claim-chip" data-claim-status="unverified" title={result.note || ""}>
            ● Unverified (no web sources used)
          </span>
        </div>
      );
    }

    const { verified, unverified, contradicted } = result.counts || {
      verified: 0,
      unverified: 0,
      contradicted: 0,
    };

    if (verified + unverified + contradicted === 0) return null;

    return (
      <div style={{ marginTop: 8 }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center" }}>
          {verified > 0 ? (
            <button
              type="button"
              className="lumo-claim-chip"
              data-claim-status="verified"
              onClick={() => setOpen((v) => !v)}
            >
              ✓ {verified} verified
            </button>
          ) : null}
          {unverified > 0 ? (
            <button
              type="button"
              className="lumo-claim-chip"
              data-claim-status="unverified"
              onClick={() => setOpen((v) => !v)}
            >
              ● {unverified} unverified
            </button>
          ) : null}
          {contradicted > 0 ? (
            <button
              type="button"
              className="lumo-claim-chip"
              data-claim-status="contradicted"
              onClick={() => setOpen((v) => !v)}
            >
              ⚠ {contradicted} contradicted
            </button>
          ) : null}
        </div>

        {open && result.claims.length > 0 ? (
          <div
            style={{
              marginTop: 6,
              padding: "8px 10px",
              borderRadius: 10,
              background: "rgba(15, 23, 42, 0.88)",
              border: "1px solid rgba(148, 163, 184, 0.22)",
              fontSize: 11.5,
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            {result.claims.map((c, idx) => (
              <div key={idx} style={{ lineHeight: 1.4, color: "#e2e8f0" }}>
                <span
                  className="lumo-claim-chip"
                  data-claim-status={c.status}
                  style={{ marginRight: 6, padding: "1px 6px", fontSize: 10.5 }}
                >
                  {c.status}
                </span>
                <span>{c.sentence}</span>
                <span style={{ color: "#94a3b8", marginLeft: 5 }}>({c.reason})</span>
              </div>
            ))}
          </div>
        ) : null}
      </div>
    );
  }
);

ClaimVerificationBar.displayName = "ClaimVerificationBar";
