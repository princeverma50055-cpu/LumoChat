"use client";
import React, { Suspense } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { LUMO_MODULES } from "@lumo/types";
import { LumoChatWorkspace } from "../../../../../frontend/src/components/chat/LumoChatWorkspace";
import { LumoSearchCodeWorkspace } from "../../../../../frontend/src/components/search_code/LumoSearchCodeWorkspace";
import { LumoVisionVoiceStudio } from "../../../../../frontend/src/components/vision_voice/LumoVisionVoiceStudio";
import { LumoLibraryManager } from "../../../../../frontend/src/components/library/LumoLibraryManager";
import { LumoMemoryAgentsStudio } from "../../../../../frontend/src/components/memory_agents/LumoMemoryAgentsStudio";
import { LumoDeveloperPortal } from "../../../../../frontend/src/components/developer/LumoDeveloperPortal";
import { LumoBillingPortal } from "../../../../../frontend/src/components/billing/LumoBillingPortal";
import { LumoAdminConsole } from "../../../../../frontend/src/components/admin/LumoAdminConsole";
import { LumoModelResearchLab } from "../../../../../frontend/src/components/research/LumoModelResearchLab";

function WorkspaceContent() {
  const searchParams = useSearchParams();
  const activeModuleId = searchParams.get("module") || "chat";
  if (activeModuleId === "chat") return <LumoChatWorkspace conversationId="00000000-0000-0000-0000-000000000101" />;
  const renderStudio = () => {
    switch (activeModuleId) {
      case "search": return <LumoSearchCodeWorkspace defaultTab="search" />;
      case "code": return <LumoSearchCodeWorkspace defaultTab="code" />;
      case "vision": return <LumoVisionVoiceStudio defaultMode="vision" />;
      case "voice": return <LumoVisionVoiceStudio defaultMode="voice" />;
      case "library": return <LumoLibraryManager />;
      case "memory":
      case "agents": return <LumoMemoryAgentsStudio />;
      case "api": return <LumoDeveloperPortal />;
      case "billing": return <LumoBillingPortal />;
      case "admin": return <LumoAdminConsole />;
      default: return <LumoModelResearchLab />;
    }
  };
  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <div className="lumo-v3-row1">
        <div className="lumo-v3-scroll-strip">
          <Link href="/chat" className="lumo-v3-mod-pill lumo-v3-mod-pill-active">💬 Chat</Link>
          {LUMO_MODULES.map((mod) => (
            <Link key={mod.id} href={mod.id === "chat" ? "/chat" : `/workspace?module=${mod.id}`} className={`lumo-v3-mod-pill ${mod.id === activeModuleId ? "lumo-v3-mod-pill-active" : ""}`}>
              {mod.shortTitle}
            </Link>
          ))}
        </div>
      </div>
      <div className="mx-auto max-w-5xl p-3">{renderStudio()}</div>
    </div>
  );
}
export default function WorkspacePage() {
  return <Suspense fallback={<div className="p-6 text-xs text-zinc-400">Loading...</div>}><WorkspaceContent /></Suspense>;
}
