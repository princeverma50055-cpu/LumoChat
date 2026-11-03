import React from "react";
import { LUMO_BRAND } from "@lumo/types";
import { Card } from "@lumo/ui";

export default function PrivacyPolicyPage() {
  return (
    <Card padding="lg" style={{ maxWidth: "860px", margin: "0 auto" }}>
      <h1 style={{ marginTop: 0 }}>LUMO Privacy Policy</h1>
      <p style={{ color: "var(--lumo-text-muted)", fontSize: "0.875rem" }}>
        Effective Date: November 1, 2026 | Owner: {LUMO_BRAND.founderAndOwner} ({LUMO_BRAND.parentOrganization})
      </p>

      <h2>1. Independent Self-Hosted Processing</h2>
      <p>
        {LUMO_BRAND.ownershipStatement} Prompts, documents, images, and audio submitted
        to LUMO are processed on LUMO&apos;s self-hosted infrastructure and are never
        forwarded to third-party hosted AI providers (such as OpenAI, Gemini, or Anthropic).
      </p>

      <h2>2. Per-User Data Isolation</h2>
      <p>
        Conversations, uploaded library documents, vector embeddings, and long-term
        memories are strictly isolated per authenticated user UUID at the PostgreSQL
        database layer.
      </p>

      <h2>3. User Memory &amp; Retention Controls</h2>
      <p>
        Long-term memory in LUMO MEMORY is opt-in. Users can inspect, edit, export, or
        permanently purge individual memory records, conversation histories, and account
        records at any time.
      </p>
    </Card>
  );
}
