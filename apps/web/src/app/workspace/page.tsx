"use client";
import React, { Suspense, useMemo } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { getCapabilityById, CAPABILITY_REGISTRY } from "../../config/capabilities";
import { LumoChatWorkspace } from "../../../../../frontend/src/components/chat/LumoChatWorkspace";
import SearchCitationWorkspace from "../../../../../frontend/src/components/search/SearchCitationWorkspace";
import CodeSandboxWorkspace from "../../../../../frontend/src/components/code/CodeSandboxWorkspace";
import VisionMultimodalWorkspace from "../../../../../frontend/src/components/vision/VisionMultimodalWorkspace";
import VoiceSpeechStudio from "../../../../../frontend/src/components/voice/VoiceSpeechStudio";
import RagKnowledgeLibrary from "../../../../../frontend/src/components/library/RagKnowledgeLibrary";
import MemoryGraphStudio from "../../../../../frontend/src/components/memory/MemoryGraphStudio";
import AgentWorkflowStudio from "../../../../../frontend/src/components/agents/AgentWorkflowStudio";
import DeepResearchStudio from "../../../../../frontend/src/components/research/DeepResearchStudio";
import SafetyGuardrailsConsole from "../../../../../frontend/src/components/safety/SafetyGuardrailsConsole";
import EvaluationBenchmarkHub from "../../../../../frontend/src/components/evaluation/EvaluationBenchmarkHub";
import FinOpsAnalyticsDashboard from "../../../../../frontend/src/components/analytics/FinOpsAnalyticsDashboard";

function WorkspaceContent() {
  const searchParams = useSearchParams();
  const activeModuleId = searchParams.get("module") || "chat";
  const capability = useMemo(() => getCapabilityById(activeModuleId), [activeModuleId]);
  if (activeModuleId === "chat") return <LumoChatWorkspace conversationId="00000000-0000-0000-0000-000000000101" />;
  const renderStudio = () => {
    switch (activeModuleId) {
      case "search": return <SearchCitationWorkspace />;
      case "code": return <CodeSandboxWorkspace />;
      case "vision": return <VisionMultimodalWorkspace />;
      case "voice": return <VoiceSpeechStudio />;
      case "library": return <RagKnowledgeLibrary />;
      case "memory": return <MemoryGraphStudio />;
      case "agents": return <AgentWorkflowStudio />;
      case "research": return <DeepResearchStudio />;
      case "safety": return <SafetyGuardrailsConsole />;
      case "evaluation": return <EvaluationBenchmarkHub />;
      case "analytics": return <FinOpsAnalyticsDashboard />;
      default: return <LumoChatWorkspace conversationId="00000000-0000-0000-0000-000000000101" />;
    }
  };
  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <div className="flex flex-wrap items-center gap-2 border-b border-zinc-800 bg-zinc-900 px-4 py-2.5">
        <Link href="/chat" className="rounded-full bg-indigo-600 px-3 py-1 text-xs font-semibold text-white">💬 Chat</Link>
        {CAPABILITY_REGISTRY.map((cap) => (
          <Link key={cap.id} href={cap.id === "chat" ? "/chat" : `/workspace?module=${cap.id}`} className={`rounded-full px-3 py-1 text-xs font-semibold ${cap.id === capability.id ? "bg-indigo-600/20 text-indigo-300 border border-indigo-500" : "bg-zinc-800 text-zinc-300"}`}>
            {cap.title.replace("LUMO ", "")}
          </Link>
        ))}
      </div>
      <div className="mx-auto max-w-5xl p-3">{renderStudio()}</div>
    </div>
  );
}

export default function WorkspacePage() {
  return <Suspense fallback={<div className="p-6 text-xs text-zinc-400">Loading...</div>}><WorkspaceContent /></Suspense>;
}
