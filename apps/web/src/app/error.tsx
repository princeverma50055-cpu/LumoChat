"use client";

import React from "react";
import { Button, Card } from "@lumo/ui";

export default function GlobalErrorBoundary({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <Card padding="lg" style={{ maxWidth: "640px", margin: "3rem auto" }}>
      <h1 style={{ marginTop: 0, fontSize: "1.5rem" }}>
        LUMO Application Runtime Error
      </h1>
      <p style={{ color: "var(--lumo-text-secondary)", fontSize: "0.95rem" }}>
        An unexpected client-side or rendering exception occurred. No data has been
        fabricated or silently discarded.
      </p>
      <pre
        style={{
          padding: "0.85rem",
          borderRadius: "8px",
          background: "var(--lumo-bg-surface-2)",
          color: "var(--lumo-status-error-text)",
          overflowX: "auto",
          fontSize: "0.8rem",
        }}
      >
        {error.message || "Unknown runtime error"}
      </pre>
      <div style={{ marginTop: "1.25rem", display: "flex", gap: "0.75rem" }}>
        <Button variant="primary" onClick={reset}>
          Retry Render
        </Button>
      </div>
    </Card>
  );
}
