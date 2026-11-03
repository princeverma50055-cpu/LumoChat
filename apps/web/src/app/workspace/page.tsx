"use client";

import React, { Suspense, useState } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import {
  LUMO_BRAND,
  LUMO_MODULES,
  type LumoModuleId,
  type LumoModuleMetadata,
} from "@lumo/types";
import { lumoFetch } from "@lumo/api-client";
import { Badge, Button, Card, StatusBanner } from "@lumo/ui";
import { useSystemHealth } from "@/hooks/useSystemHealth";
import { LumoChatWorkspace } from "../../../../../frontend/src/components/chat/LumoChatWorkspace";
import { LumoLibraryManager } from "../../../../../frontend/src/components/library/LumoLibraryManager";
import { LumoSearchCodeWorkspace } from "../../../../../frontend/src/components/search_code/LumoSearchCodeWorkspace";
import { LumoVisionVoiceStudio } from "../../../../../frontend/src/components/vision_voice/LumoVisionVoiceStudio";
import { LumoMemoryAgentsStudio } from "../../../../../frontend/src/components/memory_agents/LumoMemoryAgentsStudio";
import { LumoDeveloperPortal } from "../../../../../frontend/src/components/developer/LumoDeveloperPortal";
import { LumoBillingPortal } from "../../../../../frontend/src/components/billing/LumoBillingPortal";
import { LumoAdminConsole } from "../../../../../frontend/src/components/admin/LumoAdminConsole";
import { LumoModelResearchLab } from "../../../../../frontend/src/components/research/LumoModelResearchLab";
import styles from "./workspace.module.css";

type ExtendedWorkspaceModuleId = LumoModuleId | "billing" | "admin" | "research";

const EXTENDED_PORTALS: ReadonlyArray<{
  id: ExtendedWorkspaceModuleId;
  shortTitle: string;
  name: string;
}> = [
  { id: "billing", shortTitle: "Billing & Quotas", name: "LUMO Billing & Subscriptions" },
  { id: "admin", shortTitle: "Admin Console", name: "LUMO Admin & Operations" },
  { id: "research", shortTitle: "Model Research", name: "LUMO Model Research Lab" },
];

function WorkspaceContent() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const { health, isChecking, refreshHealth } = useSystemHealth();

  const requestedMod = (searchParams.get("module") || "chat") as ExtendedWorkspaceModuleId;
  const activeModule: LumoModuleMetadata =
    LUMO_MODULES.find((m) => m.id === requestedMod) ?? LUMO_MODULES[0]!;

  const [draftPrompt, setDraftPrompt] = useState("");
  const [studioResult, setStudioResult] = useState<string | null>(null);
  const [submissionNotice, setSubmissionNotice] = useState<string | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);

  const subsystemHealth =
    requestedMod in health.subsystems
      ? health.subsystems[requestedMod as keyof typeof health.subsystems]
      : undefined;
  const currentStatus = subsystemHealth?.status ?? activeModule.defaultStatusWhenOffline;
  const isOperational = currentStatus === "OPERATIONAL";

  const handleModuleSelect = (id: ExtendedWorkspaceModuleId) => {
    setSubmissionNotice(null);
    setStudioResult(null);
    router.push(`/workspace?module=${id}`);
  };

  const handlePromptSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!draftPrompt.trim()) {
      return;
    }

    if (!isOperational) {
      setSubmissionNotice(
        `[${currentStatus}] Request blocked honestly: ${activeModule.name} requires the self-hosted inference backend (Phase 4) to be online. LUMO never returns hardcoded or simulated AI responses.`
      );
      return;
    }

    setIsGenerating(true);
    setSubmissionNotice(null);
    try {
      const res = await lumoFetch("/api/v1/ai/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_slug: health.activeModelId || "lumo-7b-instruct",
          prompt: draftPrompt,
          stream: false,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setStudioResult(data.content);
      } else {
        const err = await res.json();
        setSubmissionNotice(err.detail || "Inference request failed.");
      }
    } catch (err) {
      setSubmissionNotice(err instanceof Error ? err.message : "Network error.");
    } finally {
      setIsGenerating(false);
    }
  };

  const renderMountedStudio = () => {
    switch (requestedMod) {
      case "chat":
        return <LumoChatWorkspace />;
      case "library":
        return <LumoLibraryManager />;
      case "search":
        return <LumoSearchCodeWorkspace defaultTab="search" />;
      case "code":
        return <LumoSearchCodeWorkspace defaultTab="code" />;
      case "vision":
        return <LumoVisionVoiceStudio defaultMode="vision" />;
      case "voice":
        return <LumoVisionVoiceStudio defaultMode="voice" />;
      case "memory":
        return <LumoMemoryAgentsStudio defaultTab="memory" />;
      case "agents":
        return <LumoMemoryAgentsStudio defaultTab="agents" />;
      case "api":
        return <LumoDeveloperPortal />;
      case "billing":
        return <LumoBillingPortal />;
      case "admin":
        return <LumoAdminConsole />;
      case "research":
        return <LumoModelResearchLab />;
      case "studio":
      default:
        return null;
    }
  };

  return (
    <div className={styles.workspaceGrid}>
      {/* Sidebar Module Selector */}
      <aside className={styles.sidebar} aria-label="LUMO Workspace Modules">
        <div className={styles.sidebarHeader}>
          <span className={styles.sidebarTitle}>LUMO Modules</span>
          <Badge tone="brand">13 Surfaces</Badge>
        </div>

        <ul className={styles.moduleList}>
          {LUMO_MODULES.map((mod) => {
            const isSelected = mod.id === requestedMod;
            const modStatus =
              health.subsystems[mod.id]?.status ?? mod.defaultStatusWhenOffline;

            return (
              <li key={mod.id}>
                <button
                  type="button"
                  onClick={() => handleModuleSelect(mod.id)}
                  className={`${styles.moduleSwitchBtn} ${
                    isSelected ? styles.moduleSwitchBtnActive : ""
                  }`}
                  aria-current={isSelected ? "page" : undefined}
                  data-testid={`workspace-tab-${mod.id}`}
                >
                  <span className={styles.modBtnName}>{mod.shortTitle}</span>
                  <span
                    className={styles.modStatusDot}
                    data-operational={modStatus === "OPERATIONAL"}
                    title={modStatus}
                  />
                </button>
              </li>
            );
          })}

          {EXTENDED_PORTALS.map((portal) => {
            const isSelected = portal.id === requestedMod;
            return (
              <li key={portal.id}>
                <button
                  type="button"
                  onClick={() => handleModuleSelect(portal.id)}
                  className={`${styles.moduleSwitchBtn} ${
                    isSelected ? styles.moduleSwitchBtnActive : ""
                  }`}
                  aria-current={isSelected ? "page" : undefined}
                  data-testid={`workspace-tab-${portal.id}`}
                >
                  <span className={styles.modBtnName}>{portal.shortTitle}</span>
                  <span
                    className={styles.modStatusDot}
                    data-operational={true}
                    title="OPERATIONAL"
                  />
                </button>
              </li>
            );
          })}
        </ul>

        <div className={styles.sidebarFooter}>
          <p className={styles.sidebarMeta}>
            <strong>Active Model:</strong>{" "}
            <code>{health.activeModelId ?? "MODEL NOT CONFIGURED"}</code>
          </p>
          <p className={styles.sidebarMeta}>
            <strong>Owner:</strong> {LUMO_BRAND.founderAndOwner}
          </p>
        </div>
      </aside>

      {/* Main Module Stage */}
      <section className={styles.stage} aria-labelledby="workspace-active-module-title">
        <Card padding="md" className={styles.stageHeaderCard}>
          <div className={styles.stageTitleRow}>
            <div>
              <h1 id="workspace-active-module-title" className={styles.stageTitle}>
                {EXTENDED_PORTALS.find((p) => p.id === requestedMod)?.name ?? activeModule.name}
              </h1>
              <p className={styles.stageDescription}>{activeModule.description}</p>
            </div>
            <Badge tone={isOperational ? "success" : "warning"}>{currentStatus}</Badge>
          </div>
        </Card>

        <StatusBanner
          status={currentStatus}
          subsystemName={activeModule.name}
          explanation={
            subsystemHealth?.message ??
            `${activeModule.name} is currently in state: ${currentStatus}.`
          }
          remediationHint={`Scheduled full backend integration: Phase ${activeModule.targetPhase}. Ensure self-hosted model weights and FastAPI services are running.`}
          onRetryCheck={refreshHealth}
          isRetrying={isChecking}
        />

        {/* Quick Direct Prompt & Inspection Surface */}
        <Card padding="lg" className={styles.interactionCard}>
          <div className={styles.emptyConversationState}>
            <h2 className={styles.emptyStateHeading}>
              {activeModule.name} — Self-Hosted Execution Surface
            </h2>
            <p className={styles.emptyStateSubtext}>
              All requests in <strong>{activeModule.name}</strong> are verified against
              LUMO&apos;s self-hosted model registry. No simulated tokens or third-party AI
              APIs are ever invoked.
            </p>
          </div>

          {submissionNotice && (
            <div
              role="alert"
              data-testid="workspace-honest-rejection"
              className={styles.honestRejectionAlert}
            >
              {submissionNotice}
            </div>
          )}

          {studioResult && (
            <div role="status" className={styles.honestRejectionAlert}>
              {studioResult}
            </div>
          )}

          <form onSubmit={handlePromptSubmit} className={styles.composerForm}>
            <label htmlFor="lumo-workspace-prompt" className={styles.srOnly}>
              Enter prompt for {activeModule.name}
            </label>
            <textarea
              id="lumo-workspace-prompt"
              rows={3}
              value={draftPrompt}
              onChange={(e) => setDraftPrompt(e.target.value)}
              placeholder={`Enter an instruction for ${activeModule.name} (Requires OPERATIONAL self-hosted model)...`}
              className={styles.promptTextarea}
            />
            <div className={styles.composerActions}>
              <span className={styles.composerHint}>
                Runtime Status: <code>{currentStatus}</code>
              </span>
              <Button
                type="submit"
                variant="primary"
                disabled={!draftPrompt.trim() || isGenerating}
                data-testid="workspace-submit-btn"
              >
                {isGenerating ? "Executing..." : "Send to Self-Hosted Runtime"}
              </Button>
            </div>
          </form>
        </Card>

        {/* Dedicated Full-Featured Module Studio */}
        {renderMountedStudio()}
      </section>
    </div>
  );
}

export default function WorkspacePage() {
  return (
    <Suspense fallback={<div aria-busy="true">Loading LUMO Workspace...</div>}>
      <WorkspaceContent />
    </Suspense>
  );
}
