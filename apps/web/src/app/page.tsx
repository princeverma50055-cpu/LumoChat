"use client";

import React from "react";
import Link from "next/link";
import { LUMO_BRAND, LUMO_MODULES } from "@lumo/types";
import { Badge, Button, Card, StatusBanner } from "@lumo/ui";
import { useSystemHealth } from "@/hooks/useSystemHealth";
import styles from "./page.module.css";

export default function LandingPage() {
  const { health, isChecking, refreshHealth } = useSystemHealth();

  return (
    <div className={styles.pageContainer}>
      {/* Hero Section */}
      <section className={styles.heroSection} aria-labelledby="lumo-hero-heading">
        <div className={styles.badgeRow}>
          <Badge tone="brand">{LUMO_BRAND.parentOrganization}</Badge>
          <Badge tone="cyan">Self-Hosted Open-Weight &amp; Original AI Roadmap</Badge>
        </div>

        <h1 id="lumo-hero-heading" className={styles.heroTitle}>
          <span className={styles.brandGradient}>{LUMO_BRAND.productName}</span> —{" "}
          {LUMO_BRAND.tagline}
        </h1>

        <p className={styles.heroLead}>
          An independent AI platform designed and operated by{" "}
          <strong>{LUMO_BRAND.parentOrganization}</strong> (Founded by{" "}
          <strong>{LUMO_BRAND.founderAndOwner}</strong>) for intelligent conversations,
          live web research, isolated code execution, multimodal understanding, voice
          interaction, and OpenAI-compatible developer infrastructure.
        </p>

        <div className={styles.ctaGroup}>
          <Link href="/workspace?module=chat">
            <Button variant="primary" size="lg">
              Launch {LUMO_BRAND.mainProduct}
            </Button>
          </Link>
          <Link href="/workspace?module=api">
            <Button variant="outline" size="lg">
              Explore LUMO API (/v1/*)
            </Button>
          </Link>
        </div>
      </section>

      {/* Honest Runtime Telemetry Banner */}
      <section aria-label="Live Runtime Infrastructure Status" className={styles.statusSection}>
        <StatusBanner
          status={health.overallStatus}
          subsystemName="LUMO Self-Hosted Inference Engine"
          explanation={
            health.apiReachable
              ? `Connected to LUMO Core API. Active model: ${health.activeModelId ?? "None loaded"} (${health.inferenceBackend}).`
              : "LUMO strictly prohibits fake AI responses or silent fallbacks to external APIs (OpenAI, Gemini, Claude, Groq). Until the Phase 4 llama.cpp / vLLM model server is online and loaded with verified weights, inference modules report their honest unconfigured status."
          }
          remediationHint="Start the FastAPI backend (Phase 3) and self-hosted llama.cpp server (Phase 4) with a verified GGUF checkpoint in ./models/weights."
          onRetryCheck={refreshHealth}
          isRetrying={isChecking}
        />
      </section>

      {/* Complete 10 Product Modules Grid */}
      <section aria-labelledby="lumo-modules-heading" className={styles.modulesSection}>
        <div className={styles.sectionHeader}>
          <h2 id="lumo-modules-heading" className={styles.sectionTitle}>
            Complete LUMO Product Ecosystem
          </h2>
          <p className={styles.sectionSubtitle}>
            Ten integrated modules built on a unified PostgreSQL + pgvector data layer and
            self-hosted inference runtime.
          </p>
        </div>

        <div className={styles.moduleGrid}>
          {LUMO_MODULES.map((mod) => {
            const modHealth = health.subsystems[mod.id];
            const statusCode = modHealth?.status ?? mod.defaultStatusWhenOffline;

            return (
              <Card key={mod.id} interactive padding="md" className={styles.moduleCard}>
                <div className={styles.moduleCardTop}>
                  <span className={styles.moduleName}>{mod.name}</span>
                  <Badge
                    tone={
                      statusCode === "OPERATIONAL"
                        ? "success"
                        : statusCode === "MODEL NOT CONFIGURED"
                        ? "warning"
                        : "neutral"
                    }
                  >
                    {statusCode}
                  </Badge>
                </div>
                <p className={styles.moduleDesc}>{mod.description}</p>
                <div className={styles.moduleCardFooter}>
                  <span className={styles.phaseTag}>Target: Phase {mod.targetPhase}</span>
                  <Link href={mod.route} className={styles.moduleActionLink}>
                    Open in Workspace &rarr;
                  </Link>
                </div>
              </Card>
            );
          })}
        </div>
      </section>

      {/* Architectural Integrity & Ownership Manifesto */}
      <section aria-labelledby="lumo-architecture-heading" className={styles.manifestoSection}>
        <Card accentGlow padding="lg">
          <h2 id="lumo-architecture-heading" className={styles.sectionTitle}>
            Independent AI Infrastructure &amp; Ownership Guarantee
          </h2>
          <div className={styles.pillarsGrid}>
            <div className={styles.pillarItem}>
              <h3 className={styles.pillarTitle}>1. Zero External AI Wrapper Calls</h3>
              <p className={styles.pillarText}>
                LUMO never routes prompts to OpenAI, Gemini, Anthropic Claude, Groq,
                Together AI, or OpenRouter. Runtime execution is handled exclusively by
                LUMO&apos;s own model registry and self-hosted{" "}
                <code>llama.cpp</code> / <code>vLLM</code> workers.
              </p>
            </div>
            <div className={styles.pillarItem}>
              <h3 className={styles.pillarTitle}>2. Cryptographic Security &amp; Isolation</h3>
              <p className={styles.pillarText}>
                Argon2id password hashing, HTTP-only session cookies, strict per-user
                database row isolation, rootless Docker code sandboxing, and HMAC-SHA256
                hashed <code>lumo_live_</code> developer keys.
              </p>
            </div>
            <div className={styles.pillarItem}>
              <h3 className={styles.pillarTitle}>3. ProjectX Hub Ownership</h3>
              <p className={styles.pillarText}>
                {LUMO_BRAND.ownershipStatement} Official portal:{" "}
                <a
                  href={LUMO_BRAND.officialWebsite}
                  target="_blank"
                  rel="noopener noreferrer"
                  className={styles.inlineLink}
                >
                  {LUMO_BRAND.officialWebsite}
                </a>
                .
              </p>
            </div>
          </div>
        </Card>
      </section>
    </div>
  );
}
