/**
 * LUMO Platform — Canonical Domain & Honest Status Contracts
 * Parent Organization: ProjectX Hub (https://projectxhub.in)
 * Founder & Owner: Prince Verma
 */

export * from "./auth";

export const LUMO_BRAND = {
  productName: "LUMO",
  mainProduct: "LUMO CHAT",
  tagline: "Intelligence Without Limits.",
  parentOrganization: "ProjectX Hub",
  officialWebsite: "https://projectxhub.in",
  founderAndOwner: "Prince Verma",
  officialDesignation: "Founder & Owner, LUMO | ProjectX Hub",
  ownershipStatement:
    "LUMO is an independent AI product owned and operated by ProjectX Hub, founded by Prince Verma.",
} as const;

export type HonestSystemStatusCode =
  | "OPERATIONAL"
  | "DEGRADED"
  | "MODEL NOT CONFIGURED"
  | "AI SERVICE UNAVAILABLE"
  | "FEATURE NOT YET IMPLEMENTED"
  | "PAYMENT PROVIDER NOT CONFIGURED"
  | "STORAGE SERVICE UNAVAILABLE";

export type LumoModuleId =
  | "chat"
  | "search"
  | "code"
  | "vision"
  | "voice"
  | "studio"
  | "memory"
  | "agents"
  | "library"
  | "api";

export interface LumoModuleMetadata {
  id: LumoModuleId;
  name: string;
  shortTitle: string;
  description: string;
  route: string;
  targetPhase: number;
  defaultStatusWhenOffline: HonestSystemStatusCode;
  requiresSelfHostedModel: boolean;
}

export const LUMO_MODULES: readonly LumoModuleMetadata[] = [
  {
    id: "chat",
    name: "LUMO CHAT",
    shortTitle: "Chat",
    description:
      "Streaming AI conversations powered by self-hosted open-weight models via llama.cpp and vLLM with full context control.",
    route: "/workspace?module=chat",
    targetPhase: 5,
    defaultStatusWhenOffline: "MODEL NOT CONFIGURED",
    requiresSelfHostedModel: true,
  },
  {
    id: "search",
    name: "LUMO SEARCH",
    shortTitle: "Search",
    description:
      "Self-hosted SearXNG metasearch pipeline with live source extraction, robots.txt compliance, and verifiable citations.",
    route: "/workspace?module=search",
    targetPhase: 7,
    defaultStatusWhenOffline: "AI SERVICE UNAVAILABLE",
    requiresSelfHostedModel: true,
  },
  {
    id: "code",
    name: "LUMO CODE",
    shortTitle: "Code",
    description:
      "Multi-file code generation, debugging, refactoring, and isolated rootless Docker sandbox execution.",
    route: "/workspace?module=code",
    targetPhase: 7,
    defaultStatusWhenOffline: "MODEL NOT CONFIGURED",
    requiresSelfHostedModel: true,
  },
  {
    id: "vision",
    name: "LUMO VISION",
    shortTitle: "Vision",
    description:
      "Self-hosted multimodal image analysis, optical character recognition (OCR), and visual question answering.",
    route: "/workspace?module=vision",
    targetPhase: 8,
    defaultStatusWhenOffline: "MODEL NOT CONFIGURED",
    requiresSelfHostedModel: true,
  },
  {
    id: "voice",
    name: "LUMO VOICE",
    shortTitle: "Voice",
    description:
      "Self-hosted Whisper speech-to-text transcription and Piper neural text-to-speech synthesis.",
    route: "/workspace?module=voice",
    targetPhase: 8,
    defaultStatusWhenOffline: "MODEL NOT CONFIGURED",
    requiresSelfHostedModel: true,
  },
  {
    id: "studio",
    name: "LUMO STUDIO",
    shortTitle: "Studio",
    description:
      "Structured document drafting, summarization, translation, and reusable productivity templates.",
    route: "/workspace?module=studio",
    targetPhase: 5,
    defaultStatusWhenOffline: "MODEL NOT CONFIGURED",
    requiresSelfHostedModel: true,
  },
  {
    id: "memory",
    name: "LUMO MEMORY",
    shortTitle: "Memory",
    description:
      "User-approved, strictly isolated long-term context store with full review, edit, and purge controls.",
    route: "/workspace?module=memory",
    targetPhase: 9,
    defaultStatusWhenOffline: "FEATURE NOT YET IMPLEMENTED",
    requiresSelfHostedModel: false,
  },
  {
    id: "agents",
    name: "LUMO AGENTS",
    shortTitle: "Agents",
    description:
      "Multi-step task planning with explicit user permission gates before any sensitive or external tool execution.",
    route: "/workspace?module=agents",
    targetPhase: 9,
    defaultStatusWhenOffline: "FEATURE NOT YET IMPLEMENTED",
    requiresSelfHostedModel: true,
  },
  {
    id: "library",
    name: "LUMO LIBRARY",
    shortTitle: "Library",
    description:
      "Document ingestion (PDF, DOCX, TXT, CSV, XLSX), chunking, local embeddings, and pgvector RAG retrieval.",
    route: "/workspace?module=library",
    targetPhase: 6,
    defaultStatusWhenOffline: "STORAGE SERVICE UNAVAILABLE",
    requiresSelfHostedModel: true,
  },
  {
    id: "api",
    name: "LUMO API",
    shortTitle: "Developer API",
    description:
      "Independent /v1/* developer infrastructure with cryptographically hashed lumo_live_ and lumo_test_ keys.",
    route: "/workspace?module=api",
    targetPhase: 10,
    defaultStatusWhenOffline: "FEATURE NOT YET IMPLEMENTED",
    requiresSelfHostedModel: true,
  },
] as const;

export type ThemeMode = "dark" | "light" | "system";

export type SubscriptionPlanTier = "FREE" | "PLUS" | "PRO" | "ULTRA";

export interface SubsystemHealthReport {
  subsystem: string;
  status: HonestSystemStatusCode;
  message: string;
  checkedAtIso: string;
  latencyMs: number | null;
}

export interface PlatformHealthSummary {
  apiReachable: boolean;
  overallStatus: HonestSystemStatusCode;
  activeModelId: string | null;
  inferenceBackend: "nvidia_nim" | "llama_cpp" | "ollama" | "vllm" | "unconfigured";
  subsystems: Record<LumoModuleId | "billing" | "database", SubsystemHealthReport>;
}

export type LumoOfficialModelId = "lumo-lite" | "lumo-pro" | "lumo-pro-ultra" | "lumo-argon-ultra";
export type LumoThinkingMode = "fast" | "standard" | "high";

export interface LumoOfficialModelProfile {
  id: LumoOfficialModelId;
  displayName: string;
  maxOutputTokens: number;
  targetLines: number;
  contextWindow: number;
  allowedThinkingModes: readonly LumoThinkingMode[];
  defaultThinkingMode: LumoThinkingMode;
  checkpointMapping: string;
  modelVersion: string;
  inferenceBackend: "nvidia_nim" | "llama_cpp" | "vllm";
  upstreamModelId?: string;
  enforceTierOutputCap?: boolean;
  hardwareRequirements: string;
  unlimitedProductMode: boolean;
  supportsChunkContinuation: boolean;
}

export const LUMO_OFFICIAL_MODELS: readonly LumoOfficialModelProfile[] = [
  { id: "lumo-lite", displayName: "⚡ LUMO Lite", maxOutputTokens: 512, targetLines: 60, contextWindow: 131072, allowedThinkingModes: ["fast", "standard"], defaultThinkingMode: "fast", checkpointMapping: "nvidia/nemotron-3-ultra-550b-a55b", upstreamModelId: "nvidia/nemotron-3-ultra-550b-a55b", enforceTierOutputCap: true, modelVersion: "3.0-lite", inferenceBackend: "nvidia_nim", hardwareRequirements: "NVIDIA NIM Shared Backend", unlimitedProductMode: false, supportsChunkContinuation: false },
  { id: "lumo-pro", displayName: "✦ LUMO Pro", maxOutputTokens: 4096, targetLines: 1500, contextWindow: 131072, allowedThinkingModes: ["fast", "standard", "high"], defaultThinkingMode: "standard", checkpointMapping: "nvidia/nemotron-3-ultra-550b-a55b", upstreamModelId: "nvidia/nemotron-3-ultra-550b-a55b", enforceTierOutputCap: true, modelVersion: "3.0-pro", inferenceBackend: "nvidia_nim", hardwareRequirements: "NVIDIA NIM Shared Backend", unlimitedProductMode: false, supportsChunkContinuation: false },
  { id: "lumo-pro-ultra", displayName: "🚀 LUMO Pro Ultra", maxOutputTokens: 16384, targetLines: 5000, contextWindow: 131072, allowedThinkingModes: ["standard", "high"], defaultThinkingMode: "high", checkpointMapping: "nvidia/nemotron-3-ultra-550b-a55b", upstreamModelId: "nvidia/nemotron-3-ultra-550b-a55b", enforceTierOutputCap: true, modelVersion: "3.0-pro-ultra", inferenceBackend: "nvidia_nim", hardwareRequirements: "NVIDIA NIM Shared Backend", unlimitedProductMode: false, supportsChunkContinuation: true },
  { id: "lumo-argon-ultra", displayName: "🔥 LUMO Argon Ultra", maxOutputTokens: 32768, targetLines: 14500, contextWindow: 131072, allowedThinkingModes: ["high"], defaultThinkingMode: "high", checkpointMapping: "nvidia/nemotron-3-ultra-550b-a55b (Max Capacity + Continuation)", upstreamModelId: "nvidia/nemotron-3-ultra-550b-a55b", enforceTierOutputCap: false, modelVersion: "3.0-argon-ultra", inferenceBackend: "nvidia_nim", hardwareRequirements: "NVIDIA NIM Shared Backend + Controlled Continuation", unlimitedProductMode: true, supportsChunkContinuation: true },
] as const;
