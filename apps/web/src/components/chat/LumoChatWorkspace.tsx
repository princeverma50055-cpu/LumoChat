"use client";
​import React, { useState, useEffect, useRef, useMemo, useCallback } from "react";
import { useRouter } from "next/navigation";
import { LUMO_OFFICIAL_MODELS } from "@lumo/types";
import type { ThemeMode } from "@lumo/types";
import { useTheme } from "@/context/ThemeContext";
import { useAuth } from "@/context/AuthContext";
import {
ChatAttachment,
ChatMessageNode,
ResponseLengthMode,
useLumoChat,
} from "../../hooks/useLumoChat";
import { BranchSelector } from "./BranchSelector";
​// All 20 LUMO Studio Feature Panels (opened on-demand in clean overlays)
import { DeepResearchPanel } from "./DeepResearchPanel";
import { CouncilPanel } from "./CouncilPanel";
import { SchedulerPanel } from "./SchedulerPanel";
import { BrowserAgentPanel } from "./BrowserAgentPanel";
import { McpHubPanel } from "./McpHubPanel";
import { MemoryManagerPanel } from "./MemoryManagerPanel";
import { WorkspacesPanel } from "./WorkspacesPanel";
import { ChatBranchingPanel } from "./ChatBranchingPanel";
import { ContextCompressionPanel } from "./ContextCompressionPanel";
import { SlashWorkflowsPanel } from "./SlashWorkflowsPanel";
import { ArtifactsCanvasPanel } from "./ArtifactsCanvasPanel";
import { RepoAnalyzerPanel } from "./RepoAnalyzerPanel";
import { VoiceModePanel } from "./VoiceModePanel";
import { VisionDebuggerPanel } from "./VisionDebuggerPanel";
import { DataAnalystPanel } from "./DataAnalystPanel";
import { HybridRouterPanel } from "./HybridRouterPanel";
import { HallucinationCheckerPanel } from "./HallucinationCheckerPanel";
import { EvalArenaPanel } from "./EvalArenaPanel";
import { PromptFirewallPanel } from "./PromptFirewallPanel";
import { ModelHubPanel } from "./ModelHubPanel";
​/* ============================================================================
TYPES & CONSTANTS
============================================================================ */
​type VoiceTypingStage = "idle" | "recording" | "preview";
type VoiceOrbState = "idle" | "listening" | "processing" | "speaking" | "paused" | "error";
type LivePipelinePhase = "idle" | "firewall" | "memory" | "routing" | "generating";
type ThinkingVisualTheme = "default" | "research" | "canvas" | "council" | "shield" | "data";
​type StudioToolId =
| "deep_research"
| "council"
| "scheduler"
| "browser_agent"
| "mcp_hub"
| "memory"
| "workspaces"
| "branching"
| "context"
| "workflows"
| "canvas"
| "repo_analyzer"
| "voice_mode"
| "vision_debug"
| "data_analyst"
| "hybrid_router"
| "hallucination"
| "eval_arena"
| "firewall"
| "model_hub";
​interface StudioToolMeta {
id: StudioToolId;
num: number;
icon: string;
label: string;
shortDesc: string;
category: "agents" | "memory" | "studio" | "trust";
}
​interface InlineFactCheckResult {
trustScore: number;
grade: string;
contradicted: number;
totalClaims: number;
}
​interface AutoIntentMatch {
toolId: StudioToolId;
icon: string;
label: string;
reason: string;
visualTheme: ThinkingVisualTheme;
autoWebSearch?: boolean;
isComparisonOrPoll?: boolean;
}
​interface TurnAppliedMeta {
autoFeatureLabel?: string;
autoFeatureToolId?: StudioToolId;
firewallDecision?: string;
piiVaulted?: number;
memoryRecalled?: number;
routedModel?: string;
complexityScore?: number;
webSearchUsed?: boolean;
}
​interface InteractivePollOption {
id: string;
title: string;
detail: string;
recommended?: boolean;
}
​interface InteractivePollSpec {
question: string;
options: InteractivePollOption[];
}
​interface SmartFollowUpAction {
id: string;
icon: string;
label: string;
kind: "prompt" | "tool" | "fact_check";
promptText?: string;
toolId?: StudioToolId;
}
​interface LumoModelCard {
id: string;
displayName: string;
badge: string;
description: string;
contextWindow: string;
maxOutputTokens: number;
allowedThinkingModes: string[];
available: boolean;
}
​const STUDIO_TOOLS: StudioToolMeta[] = [
{ id: "deep_research", num: 1, icon: "🔬", label: "Deep Research", shortDesc: "Multi-step web research with citations", category: "agents" },
{ id: "council", num: 2, icon: "⚖️", label: "AI Council", shortDesc: "Multi-agent expert debate & verdict", category: "agents" },
{ id: "scheduler", num: 3, icon: "⏰", label: "Auto Agents", shortDesc: "Cron-scheduled background agents", category: "agents" },
{ id: "browser_agent", num: 4, icon: "🌐", label: "Browser Agent", shortDesc: "Headless web automation & capture", category: "agents" },
{ id: "mcp_hub", num: 5, icon: "🔌", label: "MCP Hub", shortDesc: "JSON-RPC 2.0 GitHub, SQL & API tools", category: "agents" },
​{ id: "memory", num: 6, icon: "🧠", label: "Long-Term Memory", shortDesc: "Cross-chat semantic recall & facts", category: "memory" },
{ id: "workspaces", num: 7, icon: "📁", label: "RAG Workspaces", shortDesc: "Project folders with chunked doc Q&A", category: "memory" },
{ id: "branching", num: 8, icon: "🌳", label: "Branch Tree", shortDesc: "Parallel forks, LCA diff & tree view", category: "memory" },
{ id: "context", num: 9, icon: "🗜️", label: "Context Compress", shortDesc: "Token budget optimizer & code digest", category: "memory" },
{ id: "workflows", num: 10, icon: "⚡", label: "/Slash Workflows", shortDesc: "Reusable multi-step /command runs", category: "memory" },
​{ id: "canvas", num: 11, icon: "🎨", label: "Canvas", shortDesc: "Live HTML/SVG/Mermaid/React preview", category: "studio" },
{ id: "repo_analyzer", num: 12, icon: "🔍", label: "Repo Analyzer", shortDesc: "GitHub tree indexer & PR bug fixes", category: "studio" },
{ id: "voice_mode", num: 13, icon: "🎙️", label: "Pro Voice Mode", shortDesc: "English/Hinglish voice AI studio", category: "studio" },
{ id: "vision_debug", num: 14, icon: "👁️", label: "Vision Debugger", shortDesc: "Screenshot error fixer & UI-to-code", category: "studio" },
{ id: "data_analyst", num: 15, icon: "📊", label: "Data Analyst", shortDesc: "CSV/Excel/JSON charts & Python", category: "studio" },
​{ id: "hybrid_router", num: 16, icon: "🧭", label: "Auto-Router", shortDesc: "Complexity routing, cache & failover", category: "trust" },
{ id: "hallucination", num: 17, icon: "🛡️", label: "Fact Checker", shortDesc: "Claim NLI verification & auto-fix", category: "trust" },
{ id: "eval_arena", num: 18, icon: "🏆", label: "Eval Arena", shortDesc: "Side-by-side battle, ELO & rubrics", category: "trust" },
{ id: "firewall", num: 19, icon: "🔐", label: "PII Firewall", shortDesc: "DPDP Aadhaar/PAN/UPI vault & shield", category: "trust" },
{ id: "model_hub", num: 20, icon: "🚀", label: "Model Hub", shortDesc: "VRAM calculator & GPU cluster deploy", category: "trust" },
];
​const STUDIO_CATEGORY_LABELS: Record<StudioToolMeta["category"], string> = {
agents: "Agents & Research",
memory: "Memory & Chat Power",
studio: "Code, Canvas & Data",
trust: "Routing, Safety & Infra",
};
​const QUICK_SLASH_COMMANDS = [
{ cmd: "/audit", hint: "Code & OWASP security audit" },
{ cmd: "/fix-ts", hint: "Next.js 15 & TypeScript error fix" },
{ cmd: "/hinglish-post", hint: "Viral Hinglish social post" },
{ cmd: "/arch", hint: "Production system architecture" },
{ cmd: "/sql-opt", hint: "PostgreSQL + pgvector optimizer" },
{ cmd: "/pitch", hint: "10-slide startup pitch deck" },
];
​const DEFAULT_LUMO_MODELS: LumoModelCard[] = [
{
id: "lumo-lite",
displayName: "LUMO Lite",
badge: "Fast",
description: "Low-latency responses for quick everyday questions and drafting.",
contextWindow: "32K context",
maxOutputTokens: 4096,
allowedThinkingModes: ["fast", "balanced"],
available: true,
},
{
id: "lumo-pro",
displayName: "LUMO Pro",
badge: "Balanced",
description: "Balanced reasoning, coding, analysis, and multimodal understanding.",
contextWindow: "64K context",
maxOutputTokens: 8192,
allowedThinkingModes: ["fast", "balanced", "deep"],
available: true,
},
{
id: "lumo-pro-ultra",
displayName: "LUMO Pro Ultra",
badge: "Deep",
description: "Extended multi-step reasoning, architecture design, and long documents.",
contextWindow: "128K context",
maxOutputTokens: 16384,
allowedThinkingModes: ["balanced", "deep", "high"],
available: true,
},
{
id: "lumo-argon-ultra",
displayName: "Argon Ultra",
badge: "Flagship",
description: "Maximum-precision synthesis for complex research and software engineering.",
contextWindow: "128K context",
maxOutputTokens: 32768,
allowedThinkingModes: ["deep", "high"],
available: true,
},
];
​const EXT_MAP: Record<string, string> = {
python: "py", py: "py", javascript: "js", js: "js", typescript: "ts", ts: "ts",
tsx: "tsx", jsx: "jsx", html: "html", css: "css", json: "json", sql: "sql",
bash: "sh", sh: "sh", java: "java", c: "c", cpp: "cpp", "c++": "cpp",
go: "go", rust: "rs", php: "php", yaml: "yml", markdown: "md", md: "md",
svg: "svg", mermaid: "mmd",
};
​const CANVAS_PREVIEWABLE_LANGS = new Set(["html", "svg", "mermaid", "jsx", "tsx"]);
const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024;
​/* ============================================================================
ADVANCED HARDWARE-ACCELERATED ANIMATION STYLESHEET
============================================================================ */
​const LUMO_ANIMATION_CSS = `
@keyframes lumoAuroraSweep {
0% { background-position: 0% 50%; }
50% { background-position: 100% 50%; }
100% { background-position: 0% 50%; }
}
@keyframes lumoMsgInUp {
0% { opacity: 0; transform: translateY(14px) scale(0.988); }
100% { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes lumoMsgInRight {
0% { opacity: 0; transform: translate3d(14px, 10px, 0) scale(0.96); }
100% { opacity: 1; transform: translate3d(0, 0, 0) scale(1); }
}
@keyframes lumoChipPop {
0% { opacity: 0; transform: scale(0.84) translateY(5px); }
70% { opacity: 1; transform: scale(1.03) translateY(-1px); }
100% { opacity: 1; transform: scale(1) translateY(0); }
}
@keyframes lumoPopUp {
0% { opacity: 0; transform: translateY(10px) scale(0.97); }
100% { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes lumoSlideInLeft {
0% { opacity: 0; transform: translateX(-28px); }
100% { opacity: 1; transform: translateX(0); }
}
@keyframes lumoSlideInRight {
0% { opacity: 0; transform: translateX(28px); }
100% { opacity: 1; transform: translateX(0); }
}
@keyframes lumoModalIn {
0% { opacity: 0; transform: scale(0.95) translateY(12px); }
100% { opacity: 1; transform: scale(1) translateY(0); }
}
@keyframes lumoToastSlide {
0% { opacity: 0; transform: translateY(-14px) scale(0.95); }
100% { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes lumoFloatSpark {
0%, 100% { transform: translateY(0px) rotate(0deg); box-shadow: 0 8px 26px rgba(59, 130, 246, 0.35); }
50% { transform: translateY(-5px) rotate(3deg); box-shadow: 0 14px 34px rgba(59, 130, 246, 0.55); }
}
@keyframes lumoOrbitCW {
from { transform: rotate(0deg); }
to { transform: rotate(360deg); }
}
@keyframes lumoOrbitCCW {
from { transform: rotate(360deg); }
to { transform: rotate(0deg); }
}
@keyframes lumoShimmerBeam {
0% { transform: translateX(-120%); }
100% { transform: translateX(220%); }
}
@keyframes lumoDotWave {
0%, 80%, 100% { transform: translateY(0px) scale(0.85); opacity: 0.45; }
40% { transform: translateY(-5px) scale(1.15); opacity: 1; }
}
@keyframes lumoStreamCaret {
0%, 100% { opacity: 1; transform: scaleY(1); }
50% { opacity: 0.25; transform: scaleY(0.82); }
}
@keyframes lumoSonarRipple {
0% { transform: scale(0.9); opacity: 0.7; }
100% { transform: scale(1.85); opacity: 0; }
}
@keyframes lumoShieldScan {
0% { transform: translateY(-100%); opacity: 0.3; }
50% { opacity: 1; }
100% { transform: translateY(180%); opacity: 0.2; }
}
@keyframes lumoBarEqualizer {
0%, 100% { transform: scaleY(0.35); }
50% { transform: scaleY(1); }
}
​.lumo-anim-msg-user {
animation: lumoMsgInRight 0.3s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.lumo-anim-msg-ai {
animation: lumoMsgInUp 0.36s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.lumo-anim-chip {
animation: lumoChipPop 0.28s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.lumo-anim-popup {
animation: lumoPopUp 0.22s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.lumo-anim-slide-left {
animation: lumoSlideInLeft 0.26s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.lumo-anim-slide-right {
animation: lumoSlideInRight 0.26s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.lumo-anim-modal {
animation: lumoModalIn 0.26s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.lumo-anim-toast {
animation: lumoToastSlide 0.24s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.lumo-anim-spark {
animation: lumoFloatSpark 3.4s ease-in-out infinite;
}
.lumo-anim-aurora-bar {
background: linear-gradient(90deg, #2563eb, #38bdf8, #a855f7, #f97316, #2563eb);
background-size: 260% 100%;
animation: lumoAuroraSweep 2.2s linear infinite;
}
.lumo-btn-interactive {
transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}
.lumo-btn-interactive:hover {
transform: translateY(-1px);
border-color: rgba(96, 165, 250, 0.45) !important;
}
.lumo-btn-interactive:active {
transform: scale(0.96);
}
.lumo-composer-shell {
transition: border-color 0.22s ease, box-shadow 0.24s ease, transform 0.2s ease;
}
.lumo-composer-shell:focus-within {
border-color: rgba(59, 130, 246, 0.55) !important;
box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.14), 0 12px 32px rgba(0, 0, 0, 0.28) !important;
}
.lumo-shimmer-card {
position: relative;
overflow: hidden;
}
.lumo-shimmer-card::after {
content: "";
position: absolute;
inset: 0;
width: 45%;
background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.09), transparent);
animation: lumoShimmerBeam 1.9s ease-in-out infinite;
pointer-events: none;
}
.lumo-stream-caret {
display: inline-block;
width: 8px;
height: 16px;
margin-left: 4px;
vertical-align: text-bottom;
border-radius: 3px;
background: linear-gradient(180deg, #60a5fa, #3b82f6);
box-shadow: 0 0 10px rgba(59, 130, 246, 0.7);
animation: lumoStreamCaret 0.9s ease-in-out infinite;
}
​@media (prefers-reduced-motion: reduce) {
.lumo-anim-msg-user,
.lumo-anim-msg-ai,
.lumo-anim-chip,
.lumo-anim-popup,
.lumo-anim-slide-left,
.lumo-anim-slide-right,
.lumo-anim-modal,
.lumo-anim-toast,
.lumo-anim-spark,
.lumo-anim-aurora-bar,
.lumo-shimmer-card::after,
.lumo-stream-caret {
animation: none !important;
}
}
`;
​/* ============================================================================
SMART IN-CHAT INTELLIGENCE HELPERS (AUTO-FEATURE, POLLS & FOLLOW-UP CHIPS)
============================================================================ */
​const COMPARISON_RE =
/\b(vs.?|versus|compare|comparison|which (?:is|one)|better|best option|poll|vote|choose between|option\s*[a1]|kaun\ssa\ssahi|kaunsa\ssahi|dono\sme(?:in)?\sse|in\sdono|ya\s+phir|sahi\sanswer|best\skonsa|konsa\s*best)\b/i;
​function detectAutoFeatureIntent(
text: string,
attachments: ChatAttachment[]
): AutoIntentMatch | null {
const clean = (text || "").trim();
const hasImage = attachments.some((a) => a.type === "image");
const hasDataFile = attachments.some((a) =>
/.(csv|tsv|xlsx|json)$/i.test(a.name || "")
);
​if (hasImage) {
return {
toolId: "vision_debug",
icon: "👁️",
label: "Vision Debug",
reason: "Screenshot/image attached — multimodal error & UI analysis active",
visualTheme: "canvas",
};
}
if (hasDataFile) {
return {
toolId: "data_analyst",
icon: "📊",
label: "Data Analyst",
reason: "Dataset attached — charts, profiling & Python sandbox ready",
visualTheme: "data",
};
}
if (!clean) return null;
​if (clean.startsWith("/")) {
return {
toolId: "workflows",
icon: "⚡",
label: "/Slash Workflow",
reason: "Slash command pipeline detected",
visualTheme: "default",
};
}
if (/https?://(?:www.)?github.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/i.test(clean)) {
return {
toolId: "repo_analyzer",
icon: "🔍",
label: "Repo Analyzer",
reason: "GitHub repository URL detected",
visualTheme: "research",
};
}
if (COMPARISON_RE.test(clean)) {
return {
toolId: "council",
icon: "⚖️",
label: "Compare & Poll",
reason: "Comparison / choice question — interactive poll & AI Council ready",
visualTheme: "council",
isComparisonOrPoll: true,
};
}
if (
/\b(build|create|make|design|generate|banao)\b[\s\S]{0,40}\b(ui|html|landing page|dashboard|svg|diagram|flowchart|mermaid|animation|canvas|button|card|website)\b/i.test(
clean
)
) {
return {
toolId: "canvas",
icon: "🎨",
label: "Canvas",
reason: "Interactive UI / visual build detected",
visualTheme: "canvas",
};
}
if (
/\b(deep research|research|latest|today|2026|current news|collect details|verify facts|citations|report on)\b/i.test(
clean
)
) {
return {
toolId: "deep_research",
icon: "🔬",
label: "Deep Research",
reason: "Live web research & citation mode auto-enabled",
visualTheme: "research",
autoWebSearch: true,
};
}
if (/\b(csv|excel|xlsx|dataset|plot|chart|graph|pandas|correlation)\b/i.test(clean)) {
return {
toolId: "data_analyst",
icon: "📊",
label: "Data Analyst",
reason: "Data analytics & charting intent detected",
visualTheme: "data",
};
}
if (/https?://[^\s]+/i.test(clean)) {
return {
toolId: "browser_agent",
icon: "🌐",
label: "Browser Agent",
reason: "External URL detected — live browser fetch ready",
visualTheme: "research",
autoWebSearch: true,
};
}
if (/\b(every day|daily|schedule|cron|remind me every|background agent|auto alert)\b/i.test(clean)) {
return {
toolId: "scheduler",
icon: "⏰",
label: "Auto Agent",
reason: "Recurring scheduled automation detected",
visualTheme: "default",
};
}
if (/\b(vram|rtx\s*4090|a100|h100|vllm|llama.cpp|ollama|quantization|self-?host model)\b/i.test(clean)) {
return {
toolId: "model_hub",
icon: "🚀",
label: "Model Hub",
reason: "Self-hosted GPU & VRAM planning detected",
visualTheme: "data",
};
}
return null;
}
​function extractInteractivePollFromTurn(
userPrompt: string,
assistantContent: string
): InteractivePollSpec | null {
const combinedPrompt = (userPrompt || "").trim();
const reply = (assistantContent || "").trim();
if (!reply || reply.length < 30) return null;
​const isChoicePrompt = COMPARISON_RE.test(combinedPrompt);
const optionHeadingRe =
/(?:^|\n)\s*(?:|#{1,3}\s+)?(?:Option\s*[A-D1-4]|Choice\s*[A-D1-4]|Set\s*[1-4]|Tarika\s*[A-D1-4]|Approach\s*[A-D1-4]|[1-4].)\s*[:-–)]?\s([^\n]{3,72})/gi;
​const extracted: InteractivePollOption[] = [];
const seen = new Set<string>();
let match: RegExpExecArray | null;
​while ((match = optionHeadingRe.exec(reply)) !== null) {
const rawTitle = (match[1] || "").replace(/[*`#]+/g, "").trim();
const key = rawTitle.toLowerCase().slice(0, 32);
if (rawTitle.length < 3 || seen.has(key)) continue;
seen.add(key);
​const afterIdx = match.index + match[0].length;
const snippet = reply
.slice(afterIdx, afterIdx + 140)
.split("\n")
.map((s) => s.replace(/^[\s:*•-]+/, "").trim())
.find((s) => s.length > 8);
​const isRec =
/recommended|best|winner|sabse\s*(?:best|powerful|sahi)|top\s*choice/i.test(
rawTitle + " " + (snippet || "")
);
​extracted.push({
id: opt-${extracted.length + 1},
title: rawTitle.slice(0, 62),
detail: (snippet || "Select this option to proceed").slice(0, 96),
recommended: isRec,
});
if (extracted.length >= 4) break;
}
​if (extracted.length < 2 && isChoicePrompt) {
const vsMatch = combinedPrompt.match(
/([A-Za-z0-9 .+#-]{2,36})\s+(?:vs.?|versus|ya|or)\s+([A-Za-z0-9 .+#-]{2,36})/i
);
if (vsMatch) {
const left = vsMatch[1].trim();
const right = vsMatch[2].replace(/[?.!,]+$/, "").trim();
return {
question: "Kaunsa option select karke aage proceed karein?",
options: [
{
id: "opt-a",
title: Option A: ${left},
detail: Proceed with ${left} & generate full action plan,
recommended: new RegExp(
\\b${left.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b.{0,40}(?:best|better|recommended|sahi),
"i"
).test(reply),
},
{
id: "opt-b",
title: Option B: ${right},
detail: Proceed with ${right} & generate full action plan,
recommended: new RegExp(
\\b${right.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b.{0,40}(?:best|better|recommended|sahi),
"i"
).test(reply),
},
{
id: "opt-hybrid",
title: "Hybrid (Dono Combine Karein)",
detail: "Best parts of both options combined in one architecture",
},
],
};
}
​return {
question: "Aap inmein se kis option ke saath aage badhna chahte hain?",
options: [
{
id: "opt-1",
title: "Option 1 (Primary Recommendation)",
detail: "Implement the #1 recommended answer step-by-step",
recommended: true,
},
{
id: "opt-2",
title: "Option 2 (Alternative Approach)",
detail: "Explore the second alternative with pros & cons",
},
],
};
}
​if (extracted.length >= 2 && (isChoicePrompt || extracted.length <= 4)) {
return {
question: isChoicePrompt
? "Select your preferred answer to proceed:"
: "Pick an option to continue:",
options: extracted,
};
}
​return null;
}
​function buildSmartFollowUpActions(
userPrompt: string,
assistantContent: string,
detectedIntent: AutoIntentMatch | null
): SmartFollowUpAction[] {
const actions: SmartFollowUpAction[] = [];
const hasCode = /[\s\S]+?/.test(assistantContent);
const hasCanvasCode = /```(?:html|svg|mermaid|jsx|tsx)\b/i.test(assistantContent);
const isComparison = COMPARISON_RE.test(userPrompt);
​if (hasCanvasCode) {
actions.push({
id: "fu-canvas",
icon: "🎨",
label: "Open in Live Canvas",
kind: "tool",
toolId: "canvas",
});
}
​if (isComparison) {
actions.push({
id: "fu-council",
icon: "⚖️",
label: "Debate in AI Council",
kind: "tool",
toolId: "council",
});
actions.push({
id: "fu-arena",
icon: "🏆",
label: "Compare in Eval Arena",
kind: "tool",
toolId: "eval_arena",
});
}
​if (hasCode) {
actions.push({
id: "fu-audit",
icon: "🔐",
label: "Security & Bug Audit",
kind: "prompt",
promptText:
"Audit the code above for security bugs, edge cases, and performance bottlenecks, then give the hardened production version.",
});
actions.push({
id: "fu-proceed-code",
icon: "⚡",
label: "Proceed & Add Tests",
kind: "prompt",
promptText:
"Proceed with the next step: write complete unit & integration tests for the code above.",
});
} else {
actions.push({
id: "fu-proceed",
icon: "➡️",
label: "Proceed Step-by-Step",
kind: "prompt",
promptText:
"Aage proceed karo — give me the exact actionable step-by-step implementation with complete details.",
});
actions.push({
id: "fu-hinglish",
icon: "✨",
label: "Short Hinglish Summary",
kind: "prompt",
promptText:
"Isko crisp 5 bullet points mein simple Hinglish mein summarize kar do.",
});
}
​actions.push({
id: "fu-fact",
icon: "🛡️",
label: "Verify Claims",
kind: "fact_check",
});
​if (detectedIntent && detectedIntent.toolId !== "council" && detectedIntent.toolId !== "canvas") {
actions.push({
id: fu-tool-${detectedIntent.toolId},
icon: detectedIntent.icon,
label: Open ${detectedIntent.label},
kind: "tool",
toolId: detectedIntent.toolId,
});
}
​return actions.slice(0, 4);
}
​/* ============================================================================
SUB-COMPONENT: STAGE-AWARE NEURAL THINKING & PIPELINE ANIMATION CARD
============================================================================ */
​const NeuralThinkingVisualizer: React.FC<{
phase: LivePipelinePhase;
visualTheme: ThinkingVisualTheme;
stageText: string;
activeFeatureLabel?: string;
}> = ({ phase, visualTheme, stageText, activeFeatureLabel }) => {
const accent =
visualTheme === "research"
? "#38bdf8"
: visualTheme === "canvas"
? "#f97316"
: visualTheme === "council"
? "#a855f7"
: visualTheme === "shield"
? "#22c55e"
: visualTheme === "data"
? "#eab308"
: "#3b82f6";
​const steps: Array<{ id: LivePipelinePhase; icon: string; label: string }> = [
{ id: "firewall", icon: "🔐", label: "Shield" },
{ id: "memory", icon: "🧠", label: "Memory" },
{ id: "routing", icon: "🧭", label: "Router" },
{ id: "generating", icon: "✦", label: "Thinking" },
];
​const activeIdx = Math.max(
0,
steps.findIndex((s) => s.id === (phase === "idle" ? "generating" : phase))
);
​return (
<div
className="lumo-anim-msg-ai lumo-shimmer-card"
style={{
padding: "14px 16px",
borderRadius: 18,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
display: "flex",
flexDirection: "column",
gap: 12,
maxWidth: 520,
}}
>
<div style={{ display: "flex", alignItems: "center", gap: 14 }}>
{/* Context-Aware Animated Emblem /}
<div
style={{
position: "relative",
width: 44,
height: 44,
flexShrink: 0,
display: "flex",
alignItems: "center",
justifyContent: "center",
}}
>
{visualTheme === "data" ? (
/ Animated Equalizer Bars for Data Analyst / Model Hub /
<div style={{ display: "flex", alignItems: "flex-end", gap: 3, height: 26 }}>
{[0, 1, 2, 3, 4].map((b) => (
<div
key={b}
style={{
width: 4,
height: "100%",
borderRadius: 4,
background: accent,
transformOrigin: "bottom",
animation: lumoBarEqualizer 0.9s ease-in-out ${b * 0.14}s infinite,
}}
/>
))}
</div>
) : (
/ Multi-Ring Counter-Rotating Orbital Core SVG */
<svg width="44" height="44" viewBox="0 0 44 44">
<circle
cx="22"
cy="22"
r="19"
fill="none"
stroke={accent}
strokeOpacity="0.28"
strokeWidth="1.8"
strokeDasharray="8 6"
style={{ transformOrigin: "22px 22px", animation: "lumoOrbitCW 4.2s linear infinite" }}
/>
<circle
cx="22"
cy="22"
r="13"
fill="none"
stroke={accent}
strokeOpacity="0.65"
strokeWidth="2"
strokeDasharray="12 10"
style={{ transformOrigin: "22px 22px", animation: "lumoOrbitCCW 2.6s linear infinite" }}
/>
<circle cx="22" cy="22" r="5" fill={accent} />
</svg>
)}
</div>
​<div style={{ flex: 1, minWidth: 0 }}>
<div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
<span style={{ fontSize: 13.5, fontWeight: 700, color: "var(--lumo-text-primary)" }}>
{phase === "firewall"
? "Securing prompt via PII Firewall"
: phase === "memory"
? "Recalling cross-chat memory"
: phase === "routing"
? "Selecting optimal LUMO tier"
: "LUMO is thinking"}
</span>
<span style={{ display: "inline-flex", gap: 3, alignItems: "center" }}>
{[0, 1, 2].map((d) => (
<span
key={d}
style={{
width: 4,
height: 4,
borderRadius: "50%",
background: accent,
animation: lumoDotWave 1.2s ease-in-out ${d * 0.18}s infinite,
}}
/>
))}
</span>
</div>
<div style={{ fontSize: 12, color: "var(--lumo-text-muted)", marginTop: 2 }}>
{activeFeatureLabel ? ${activeFeatureLabel} ·  : ""}
{stageText || "Synthesizing grounded response"}
</div>
</div>
</div>
​{/* Live 4-Stage Pipeline Progress Pills */}
<div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
{steps.map((st, idx) => {
const isDone = idx < activeIdx;
const isActive = idx === activeIdx;
return (
<div
key={st.id}
style={{
display: "inline-flex",
alignItems: "center",
gap: 4,
padding: "3px 9px",
borderRadius: 999,
fontSize: 11,
fontWeight: 600,
background: isActive
? "var(--lumo-primary-soft)"
: isDone
? "rgba(34, 197, 94, 0.12)"
: "var(--lumo-bg-elevated)",
color: isActive
? accent
: isDone
? "#4ade80"
: "var(--lumo-text-muted)",
border: isActive
? 1px solid ${accent}
: "1px solid var(--lumo-border-subtle)",
transition: "all 0.25s ease",
}}
>
<span>{isDone ? "✓" : st.icon}</span>
<span>{st.label}</span>
</div>
);
})}
</div>
</div>
);
};
​/* ============================================================================
SUB-COMPONENT: INTERACTIVE IN-CHAT POLL / OPTION PICKER CARD
============================================================================ */
​const InteractivePollCard: React.FC<{
poll: InteractivePollSpec;
selectedId: string | null;
onSelect: (opt: InteractivePollOption) => void;
onProceed: (opt: InteractivePollOption) => void;
onOpenCouncil: () => void;
}> = ({ poll, selectedId, onSelect, onProceed, onOpenCouncil }) => {
const selectedOpt = poll.options.find((o) => o.id === selectedId) || null;
​return (
<div
className="lumo-anim-msg-ai"
style={{
marginTop: 12,
padding: 13,
borderRadius: 16,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
display: "flex",
flexDirection: "column",
gap: 8,
}}
>
<div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
<span style={{ fontSize: 12.5, fontWeight: 700, color: "var(--lumo-text-primary)" }}>
🗳️ {poll.question}
</span>
<button
type="button"
onClick={onOpenCouncil}
className="lumo-btn-interactive"
style={{
background: "none",
border: "none",
color: "var(--lumo-primary)",
fontSize: 11.5,
fontWeight: 600,
cursor: "pointer",
}}
>
⚖️ AI Council
</button>
</div>
​<div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
{poll.options.map((opt, idx) => {
const isPicked = selectedId === opt.id;
return (
<button
key={opt.id}
type="button"
onClick={() => onSelect(opt)}
className="lumo-btn-interactive lumo-anim-chip"
style={{
animationDelay: ${idx * 65}ms,
textAlign: "left",
padding: "9px 12px",
borderRadius: 12,
border: isPicked
? "1.5px solid var(--lumo-primary)"
: "1px solid var(--lumo-border-subtle)",
background: isPicked ? "var(--lumo-primary-soft)" : "var(--lumo-bg-elevated)",
color: "var(--lumo-text-primary)",
cursor: "pointer",
display: "flex",
alignItems: "flex-start",
gap: 10,
}}
>
<span
style={{
marginTop: 2,
width: 17,
height: 17,
borderRadius: "50%",
border: isPicked
? "5px solid var(--lumo-primary)"
: "1.5px solid var(--lumo-text-muted)",
flexShrink: 0,
boxSizing: "border-box",
transition: "border-width 0.18s cubic-bezier(0.22, 1, 0.36, 1)",
}}
/>
<div style={{ flex: 1 }}>
<div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
<strong style={{ fontSize: 13 }}>{opt.title}</strong>
{opt.recommended && (
<span
style={{
fontSize: 10,
fontWeight: 700,
padding: "1px 6px",
borderRadius: 999,
background: "rgba(34, 197, 94, 0.16)",
color: "#4ade80",
}}
>
RECOMMENDED
</span>
)}
</div>
<div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 2 }}>
{opt.detail}
</div>
</div>
</button>
);
})}
</div>
​{selectedOpt && (
<div className="lumo-anim-chip" style={{ display: "flex", justifyContent: "flex-end", marginTop: 2 }}>
<button
type="button"
onClick={() => onProceed(selectedOpt)}
className="lumo-btn-interactive"
style={{
background: "var(--lumo-primary)",
color: "#ffffff",
border: "none",
borderRadius: 999,
padding: "7px 14px",
fontSize: 12.5,
fontWeight: 700,
cursor: "pointer",
boxShadow: "0 6px 18px var(--lumo-primary-glow)",
}}
>
Proceed with {selectedOpt.title.slice(0, 28)} →
</button>
</div>
)}
</div>
);
};
​/* ============================================================================
SUB-COMPONENT: CODE BLOCK CARD (Copy, Download, Collapse, Fullscreen, Canvas)
============================================================================ */
​const CodeBlockCard: React.FC<{
lang: string;
code: string;
isStreaming?: boolean;
onToast: (msg: string) => void;
onOpenCanvas?: () => void;
}> = ({ lang, code, isStreaming = false, onToast, onOpenCanvas }) => {
const [collapsed, setCollapsed] = useState(false);
const [fullscreen, setFullscreen] = useState(false);
const [copied, setCopied] = useState(false);
const lines = code.split("\n");
const cleanLang = (lang || "text").toLowerCase();
const ext = EXT_MAP[cleanLang] || "txt";
const filename = lumo_code.${ext};
​const copyCodeOnly = () => {
navigator.clipboard?.writeText(code);
setCopied(true);
setTimeout(() => setCopied(false), 1800);
onToast(Copied ${lines.length} lines of ${cleanLang.toUpperCase()});
};
​const downloadCode = () => {
const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
const url = URL.createObjectURL(blob);
const a = document.createElement("a");
a.href = url;
a.download = filename;
a.click();
URL.revokeObjectURL(url);
onToast(Downloaded ${filename});
};
​return (
<div
className="lumo-code-box lumo-anim-msg-ai"
style={
fullscreen
? { position: "fixed", inset: 14, zIndex: 160, display: "flex", flexDirection: "column" }
: undefined
}
>
<div className="lumo-code-hdr">
<span style={{ color: "#93c5fd", fontWeight: 600 }}>
{cleanLang.toUpperCase()} • {filename} ({lines.length} lines)
{isStreaming ? " • Generating…" : ""}
</span>
<div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
{onOpenCanvas && CANVAS_PREVIEWABLE_LANGS.has(cleanLang) && (
<button
type="button"
onClick={() => {
navigator.clipboard?.writeText(code);
onOpenCanvas();
onToast("Code copied — preview in Canvas");
}}
style={codeHdrBtnStyle}
>
🎨 Canvas
</button>
)}
<button
type="button"
onClick={copyCodeOnly}
style={{
background: copied ? "#16a34a" : "#2563eb",
color: "#ffffff",
border: "none",
borderRadius: 6,
padding: "3px 10px",
fontSize: 12,
fontWeight: 600,
cursor: "pointer",
transition: "background-color 0.2s ease",
}}
>
{copied ? "✓ Copied" : "Copy"}
</button>
<button type="button" onClick={downloadCode} style={codeHdrBtnStyle}>
Download
</button>
<button
type="button"
onClick={() => setCollapsed((p) => !p)}
style={codeHdrBtnStyle}
>
{collapsed ? "Expand" : "Collapse"}
</button>
<button
type="button"
onClick={() => setFullscreen((p) => !p)}
style={codeHdrBtnStyle}
>
{fullscreen ? "Exit" : "Fullscreen"}
</button>
</div>
</div>
​{!collapsed && (
<pre
style={{
margin: 0,
padding: "12px 14px",
fontSize: 13.5,
lineHeight: 1.6,
overflowX: "auto",
maxHeight: fullscreen ? "100%" : 460,
}}
>
<code>
{lines.map((ln, idx) => (
<div key={idx} style={{ display: "flex", gap: 14 }}>
<span
style={{
minWidth: 26,
color: "#64748b",
userSelect: "none",
textAlign: "right",
fontSize: 12,
}}
>
{idx + 1}
</span>
<span style={{ whiteSpace: "pre" }}>{ln}</span>
</div>
))}
</code>
</pre>
)}
</div>
);
};
​/* ============================================================================
ADVANCED RESPONSE RENDERING ENGINE (Markdown, Tables, Lists, Callouts, Code)
============================================================================ */
​function renderInlineMarkdown(text: string): React.ReactNode[] {
const tokens = text.split(/([^]+|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g); return tokens.map((tok, idx) => { if (tok.startsWith("") && tok.endsWith("`")) {
return (
<code
key={idx}
style={{
background: "rgba(255, 255, 255, 0.08)",
border: "1px solid rgba(255, 255, 255, 0.1)",
borderRadius: 6,
padding: "1px 6px",
fontSize: 13.5,
}}
>
{tok.slice(1, -1)}
</code>
);
}
if (tok.startsWith("") && tok.endsWith("")) {
return <strong key={idx}>{tok.slice(2, -2)}</strong>;
}
if (tok.startsWith("") && tok.endsWith("")) {
return <em key={idx}>{tok.slice(1, -1)}</em>;
}
const linkMatch = tok.match(/^[([^]]+)]((https?://[^)]+))$/);
if (linkMatch) {
return (
<a
key={idx}
href={linkMatch[2]}
target="_blank"
rel="noopener noreferrer"
style={{ color: "#60a5fa", textDecoration: "underline" }}
>
{linkMatch[1]}
</a>
);
}
return <React.Fragment key={idx}>{tok}</React.Fragment>;
});
}
​function renderRichMarkdownBlock(text: string): React.ReactNode {
const lines = text.split("\n");
const elements: React.ReactNode[] = [];
let i = 0;
​while (i < lines.length) {
const line = lines[i];
​if (
line.trim().startsWith("|") &&
i + 1 < lines.length &&
/^\s*|?[\s:-]+|[\s|:-]+\s*/.test(lines[i + 1])
) {
const headers = line.trim().replace(/^\||\|/g, "").split("|").map((c) => c.trim());
i += 2;
const rows: string[][] = [];
while (i < lines.length && lines[i].trim().startsWith("|")) {
rows.push(lines[i].trim().replace(/^|||$/g, "").split("|").map((c) => c.trim()));
i++;
}
elements.push(
<div
key={tbl-${i}}
style={{
width: "100%",
overflowX: "auto",
margin: "10px 0",
border: "1px solid var(--lumo-border-subtle)",
borderRadius: 10,
}}
>
<table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}>
<thead>
<tr>
{headers.map((h, hi) => (
<th
key={hi}
style={{
padding: "8px 10px",
background: "var(--lumo-bg-elevated)",
borderBottom: "1px solid var(--lumo-border-subtle)",
textAlign: "left",
}}
>
{renderInlineMarkdown(h)}
</th>
))}
</tr>
</thead>
<tbody>
{rows.map((r, ri) => (
<tr key={ri}>
{r.map((c, ci) => (
<td
key={ci}
style={{
padding: "8px 10px",
borderBottom: "1px solid var(--lumo-border-subtle)",
}}
>
{renderInlineMarkdown(c)}
</td>
))}
</tr>
))}
</tbody>
</table>
</div>
);
continue;
}
​if (line.startsWith("### ")) {
elements.push(
<h3 key={h3-${i}} style={{ fontSize: 17, fontWeight: 700, margin: "12px 0 6px" }}>
{renderInlineMarkdown(line.slice(4))}
</h3>
);
i++;
continue;
}
if (line.startsWith("## ")) {
elements.push(
<h2 key={h2-${i}} style={{ fontSize: 20, fontWeight: 700, margin: "14px 0 6px" }}>
{renderInlineMarkdown(line.slice(3))}
</h2>
);
i++;
continue;
}
if (line.startsWith("# ")) {
elements.push(
<h1 key={h1-${i}} style={{ fontSize: 23, fontWeight: 800, margin: "14px 0 8px" }}>
{renderInlineMarkdown(line.slice(2))}
</h1>
);
i++;
continue;
}
if (line.startsWith("> ")) {
elements.push(
<blockquote
key={bq-${i}}
style={{
margin: "8px 0",
padding: "8px 12px",
borderLeft: "3px solid var(--lumo-primary)",
background: "var(--lumo-primary-soft)",
borderRadius: "0 8px 8px 0",
fontSize: 14.5,
}}
>
{renderInlineMarkdown(line.slice(2))}
</blockquote>
);
i++;
continue;
}
if (/^\s*[-•]\s+/.test(line)) {
const items: string[] = [];
while (i < lines.length && /^\s[-•]\s+/.test(lines[i])) {
items.push(lines[i].replace(/^\s[-•]\s+/, ""));
i++;
}
elements.push(
<ul key={ul-${i}} style={{ margin: "6px 0", paddingLeft: 20, lineHeight: 1.68 }}>
{items.map((it, idx) => (
<li key={idx} style={{ marginBottom: 4, fontSize: 15.5 }}>
{renderInlineMarkdown(it)}
</li>
))}
</ul>
);
continue;
}
if (/^\s\d+.\s+/.test(line)) {
const items: string[] = [];
while (i < lines.length && /^\s*\d+.\s+/.test(lines[i])) {
items.push(lines[i].replace(/^\s*\d+.\s+/, ""));
i++;
}
elements.push(
<ol key={ol-${i}} style={{ margin: "6px 0", paddingLeft: 20, lineHeight: 1.68 }}>
{items.map((it, idx) => (
<li key={idx} style={{ marginBottom: 4, fontSize: 15.5 }}>
{renderInlineMarkdown(it)}
</li>
))}
</ol>
);
continue;
}
if (!line.trim()) {
i++;
continue;
}
​elements.push(
<p key={p-${i}} style={{ margin: "7px 0", fontSize: 15.5, lineHeight: 1.7 }}>
{renderInlineMarkdown(line)}
</p>
);
i++;
}
return elements;
}
​function renderFormattedMessage(
text: string,
onToast: (m: string) => void,
isStreaming = false,
onOpenCanvas?: () => void
): React.ReactNode {
if (!text) return null;
const parts = text.split(/([\s\S]*?|[\s\S]*$)/g); return parts.map((blk, i) => { if (blk.startsWith("")) {
const isClosed = blk.endsWith("```") && blk.length >= 6;
const inner = isClosed ? blk.slice(3, -3) : blk.slice(3);
const rawLines = inner.replace(/^\r?\n/, "").split("\n");
const first = (rawLines[0] || "").trim();
const hasLang = /^[a-zA-Z0-9_+-]+$/.test(first);
const code = hasLang ? rawLines.slice(1).join("\n") : rawLines.join("\n");
return (
<CodeBlockCard
key={i}
lang={hasLang ? first : "text"}
code={code}
isStreaming={isStreaming && !isClosed}
onToast={onToast}
onOpenCanvas={onOpenCanvas}
/>
);
}
return <div key={i}>{renderRichMarkdownBlock(blk)}</div>;
});
}
​/* ============================================================================
MAIN COMPONENT: ANIMATED NEXT-GEN LUMO CHAT WORKSPACE
============================================================================ */
​export const LumoChatWorkspace: React.FC<{
conversationId?: string;
initialTitle?: string;
initialMessages?: ChatMessageNode[];
}> = ({
conversationId = "00000000-0000-0000-0000-000000000101",
initialMessages,
}) => {
const router = useRouter();
const { theme, setTheme } = useTheme();
const { user } = useAuth();
const activeUserId = user?.id || "default";
​const availableModels: LumoModelCard[] = useMemo(() => {
const byId = new Map(DEFAULT_LUMO_MODELS.map((m) => [m.id, m]));
if (Array.isArray(LUMO_OFFICIAL_MODELS)) {
LUMO_OFFICIAL_MODELS.forEach((m: any) => {
if (m?.id && !byId.has(m.id)) {
byId.set(m.id, {
id: m.id,
displayName: m.displayName || m.id,
badge: "Model",
description: m.description || "Configured LUMO model",
contextWindow: ${m.maxOutputTokens || 8192} tok,
maxOutputTokens: m.maxOutputTokens || 8192,
allowedThinkingModes: m.allowedThinkingModes || ["fast", "balanced"],
available: true,
});
}
});
}
return Array.from(byId.values());
}, []);
​// Clean Top Bar State
const [modelSlug, setModelSlug] = useState("lumo-pro");
const [modelMenuOpen, setModelMenuOpen] = useState(false);
const [threeDotOpen, setThreeDotOpen] = useState(false);
const [think, setThink] = useState("balanced");
const [responseLength, setResponseLength] = useState<ResponseLengthMode>("balanced");
const [webSearch, setWebSearch] = useState(false);
​// Automatic Background Intelligence Toggles (Features #19, #6, #16 + Auto-Feature Engine)
const [autoFeaturesEnabled, setAutoFeaturesEnabled] = useState(true);
const [firewallEnabled, setFirewallEnabled] = useState(true);
const [memoryEnabled, setMemoryEnabled] = useState(true);
const [autoRouteEnabled, setAutoRouteEnabled] = useState(true);
​// Live Pipeline Animation Phase & Visual Theme
const [pipelinePhase, setPipelinePhase] = useState<LivePipelinePhase>("idle");
const [activeVisualTheme, setActiveVisualTheme] = useState<ThinkingVisualTheme>("default");
​// Composer Smart Chips & Studio Drawer State
const [pinnedToolChip, setPinnedToolChip] = useState<StudioToolId | null>(null);
const [dismissedAutoKey, setDismissedAutoKey] = useState<string | null>(null);
const [toolsDrawerOpen, setToolsDrawerOpen] = useState(false);
const [toolsFilter, setToolsFilter] = useState("");
const [activeStudioTool, setActiveStudioTool] = useState<StudioToolId | null>(null);
​// Per-Message Smart State: Applied Pipeline Meta, Interactive Polls & Inline Fact Check
const [turnMetaMap, setTurnMetaMap] = useState<Record<string, TurnAppliedMeta>>({});
const [latestTurnMeta, setLatestTurnMeta] = useState<TurnAppliedMeta | null>(null);
const [pollSelections, setPollSelections] = useState<Record<string, string>>({});
const [factCheckMap, setFactCheckMap] = useState<Record<string, InlineFactCheckResult>>({});
const [checkingMsgId, setCheckingMsgId] = useState<string | null>(null);
const [compressBannerDismissed, setCompressBannerDismissed] = useState(false);
​// Composer, Sidebar & Toolbar State
const [input, setInput] = useState("");
const [toast, setToast] = useState<string | null>(null);
const [plusOpen, setPlusOpen] = useState(false);
const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
const [sidebarOpen, setSidebarOpen] = useState(false);
const [searchQuery, setSearchQuery] = useState("");
const [showArchived, setShowArchived] = useState(false);
const [newProjectName, setNewProjectName] = useState("");
const [newProjectInstructions, setNewProjectInstructions] = useState("");
const [creatingProject, setCreatingProject] = useState(false);
const [openMoreMenuId, setOpenMoreMenuId] = useState<string | null>(null);
const [detailsModalMsg, setDetailsModalMsg] = useState<ChatMessageNode | null>(null);
const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
const [editingText, setEditingText] = useState("");
const [showScrollBottom, setShowScrollBottom] = useState(false);
​// Voice Typing (3-Stage) & Live Voice Talk State
const [voiceStage, setVoiceStage] = useState<VoiceTypingStage>("idle");
const [recordingSeconds, setRecordingSeconds] = useState(0);
const [waveformBars, setWaveformBars] = useState<number[]>(Array(20).fill(14));
const [transcriptPreview, setTranscriptPreview] = useState("");
const [voiceError, setVoiceError] = useState<string | null>(null);
​const [voiceTalkOpen, setVoiceTalkOpen] = useState(false);
const [voiceOrbState, setVoiceOrbState] = useState<VoiceOrbState>("idle");
const [voiceTalkCaption, setVoiceTalkCaption] = useState("Tap the orb to start talking with LUMO");
const [speakingMsgId, setSpeakingMsgId] = useState<string | null>(null);
const [ttsRate] = useState(1.0);
​// Refs
const endRef = useRef<HTMLDivElement | null>(null);
const textareaRef = useRef<HTMLTextAreaElement | null>(null);
const imgInputRef = useRef<HTMLInputElement | null>(null);
const camInputRef = useRef<HTMLInputElement | null>(null);
const fileInputRef = useRef<HTMLInputElement | null>(null);
const mediaStreamRef = useRef<MediaStream | null>(null);
const audioCtxRef = useRef<AudioContext | null>(null);
const rafRef = useRef<number | null>(null);
const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
const recognitionRef = useRef<any>(null);
const voiceTalkActiveRef = useRef<boolean>(false);
const initialLaunchHandledRef = useRef<boolean>(false);
​const {
activeBranch,
activeConversationId,
streamingContent,
isStreaming,
processingStage,
error,
lastFailedRequest,
submittedFeedbackIds,
sendMessage,
regenerateLastResponse,
continueGeneration,
retryLastFailed,
submitFeedback,
editAndBranch,
getSiblings,
selectBranchNode,
stopGeneration,
projects,
conversations,
activeProjectId,
setActiveProjectId,
savedPrompts,
createNewConversation,
selectConversation,
togglePinConversation,
toggleArchiveConversation,
createProject,
renameProject,
deleteProject,
savePrompt,
saveResponse,
} = useLumoChat({ conversationId, initialMessages });
​const showToast = useCallback((msg: string) => {
setToast(msg);
setTimeout(() => setToast(null), 2400);
}, []);
​const openStudioTool = useCallback((toolId: StudioToolId, alsoPinChip = false) => {
setToolsDrawerOpen(false);
setThreeDotOpen(false);
setModelMenuOpen(false);
setPlusOpen(false);
if (alsoPinChip) setPinnedToolChip(toolId);
setActiveStudioTool(toolId);
}, []);
​// Attach latest auto-pipeline metadata onto the newest assistant message once it finishes
useEffect(() => {
if (!isStreaming && pipelinePhase === "generating") {
setPipelinePhase("idle");
}
if (!latestTurnMeta || isStreaming || activeBranch.length === 0) return;
const last = activeBranch[activeBranch.length - 1];
if (last && last.role === "assistant" && !turnMetaMap[last.id]) {
setTurnMetaMap((prev) => ({ ...prev, [last.id]: latestTurnMeta }));
}
}, [activeBranch, isStreaming, latestTurnMeta, pipelinePhase, turnMetaMap]);
​// Real-time Auto-Feature detection while typing or attaching files
const liveAutoIntent = useMemo(() => {
if (!autoFeaturesEnabled) return null;
const detected = detectAutoFeatureIntent(input, attachments);
if (!detected) return null;
if (dismissedAutoKey === detected.toolId) return null;
if (pinnedToolChip === detected.toolId) return null;
return detected;
}, [autoFeaturesEnabled, input, attachments, dismissedAutoKey, pinnedToolChip]);
​useEffect(() => {
if (!input.trim() && attachments.length === 0) {
setDismissedAutoKey(null);
}
}, [input, attachments.length]);
​useEffect(() => {
const el = textareaRef.current;
if (!el) return;
el.style.height = "auto";
el.style.height = ${Math.min(el.scrollHeight, 150)}px;
}, [input]);
​useEffect(() => {
const onKey = (e: KeyboardEvent) => {
if (e.key === "Escape") {
if (activeStudioTool) setActiveStudioTool(null);
else if (toolsDrawerOpen) setToolsDrawerOpen(false);
else if (plusOpen) setPlusOpen(false);
else if (threeDotOpen) setThreeDotOpen(false);
else if (modelMenuOpen) setModelMenuOpen(false);
}
};
window.addEventListener("keydown", onKey);
return () => window.removeEventListener("keydown", onKey);
}, [activeStudioTool, toolsDrawerOpen, plusOpen, threeDotOpen, modelMenuOpen]);
​useEffect(() => {
if (typeof window === "undefined") return;
const sm = window.localStorage.getItem("lumo_selected_model");
if (sm && availableModels.some((m) => m.id === sm)) setModelSlug(sm);
const st = window.localStorage.getItem("lumo_selected_thinking");
if (st) setThink(st);
​if (!initialLaunchHandledRef.current) {
const initialPrompt = window.sessionStorage.getItem("lumo_initial_prompt");
if (initialPrompt && initialPrompt.trim()) {
initialLaunchHandledRef.current = true;
window.sessionStorage.removeItem("lumo_initial_prompt");
void sendMessage(
initialPrompt.trim(),
sm && availableModels.some((m) => m.id === sm) ? sm : "lumo-pro",
st || "balanced",
[],
false,
"balanced"
);
}
}
}, [availableModels, sendMessage]);
​useEffect(() => {
endRef.current?.scrollIntoView({ behavior: "smooth" });
}, [activeBranch.length, streamingContent, isStreaming, pipelinePhase]);
​const cleanupAudio = useCallback(() => {
if (rafRef.current) cancelAnimationFrame(rafRef.current);
rafRef.current = null;
if (timerRef.current) clearInterval(timerRef.current);
timerRef.current = null;
try {
recognitionRef.current?.stop();
} catch {
// ignore
}
recognitionRef.current = null;
mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
mediaStreamRef.current = null;
if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
audioCtxRef.current.close().catch(() => {});
}
audioCtxRef.current = null;
}, []);
​useEffect(() => {
return () => {
voiceTalkActiveRef.current = false;
cleanupAudio();
if (typeof window !== "undefined" && "speechSynthesis" in window) {
window.speechSynthesis.cancel();
}
};
}, [cleanupAudio]);
​const curModel =
availableModels.find((m) => m.id === modelSlug) || availableModels[1] || availableModels[0];
​/* ---------------- INLINE FACT CHECKER (FEATURE #17) ---------------- */
const runInlineFactCheck = async (msg: ChatMessageNode) => {
if (checkingMsgId) return;
setCheckingMsgId(msg.id);
try {
const res = await fetch("/api/lumo/hallucination", {
method: "POST",
headers: { "Content-Type": "application/json" },
body: JSON.stringify({
action: "verify",
response_text: msg.content,
sources: [],
}),
});
const data = await res.json().catch(() => null);
if (res.ok && data?.summary) {
const result: InlineFactCheckResult = {
trustScore: Number(data.summary.trust_score ?? 0),
grade: String(data.summary.grade || "CHECKED"),
contradicted: Number(data.summary.counts?.CONTRADICTED ?? 0),
totalClaims: Number(data.summary.total_claims ?? 0),
};
setFactCheckMap((prev) => ({ ...prev, [msg.id]: result }));
showToast(Fact Check: ${Math.round(result.trustScore)}% (${result.grade}));
} else {
openStudioTool("hallucination");
}
} catch {
openStudioTool("hallucination");
} finally {
setCheckingMsgId(null);
}
};
​/* ---------------- SPEAK TEXT ALOUD (TTS) ---------------- /
const speakText = useCallback(
(text: string, msgId?: string, onDone?: () => void) => {
if (typeof window === "undefined" || !("speechSynthesis" in window)) {
onDone?.();
return;
}
window.speechSynthesis.cancel();
const clean = text
.replace(/[\s\S]*?/g, " Code block omitted. ")
.replace(/[#_`>]/g, "")
.slice(0, 2000);
const utter = new SpeechSynthesisUtterance(clean);
utter.rate = ttsRate;
utter.onstart = () => {
if (msgId) setSpeakingMsgId(msgId);
setVoiceOrbState("speaking");
};
utter.onend = () => {
setSpeakingMsgId(null);
setVoiceOrbState("idle");
onDone?.();
};
utter.onerror = () => {
setSpeakingMsgId(null);
setVoiceOrbState("idle");
onDone?.();
};
window.speechSynthesis.speak(utter);
},
[ttsRate]
);
​const stopSpeaking = useCallback(() => {
if (typeof window !== "undefined" && "speechSynthesis" in window) {
window.speechSynthesis.cancel();
}
setSpeakingMsgId(null);
setVoiceOrbState("idle");
}, []);
​/* ---------------- HANDS-FREE LIVE VOICE TALK (MOBILE CALL EXPERIENCE) ---------------- */
const startLiveVoiceTurn = useCallback(async () => {
setVoiceError(null);
const SpeechRec =
typeof window !== "undefined" &&
((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition);
​if (!SpeechRec) {
setVoiceOrbState("error");
setVoiceTalkCaption("Speech recognition is not supported in this browser. Try Chrome.");
return;
}
​stopSpeaking();
cleanupAudio();
voiceTalkActiveRef.current = true;
setVoiceOrbState("listening");
setVoiceTalkCaption("Listening… speak now");
​try {
if (navigator.mediaDevices?.getUserMedia) {
const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
mediaStreamRef.current = stream;
const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
const ctx = new AudioCtx();
audioCtxRef.current = ctx;
const analyser = ctx.createAnalyser();
analyser.fftSize = 64;
ctx.createMediaStreamSource(stream).connect(analyser);
const arr = new Uint8Array(analyser.frequencyBinCount);
const tick = () => {
analyser.getByteFrequencyData(arr);
const bars: number[] = [];
for (let b = 0; b < 20; b++) {
bars.push(
Math.max(14, Math.min(100, Math.round(((arr[b % arr.length] || 0) / 255) * 100)))
);
}
setWaveformBars(bars);
rafRef.current = requestAnimationFrame(tick);
};
tick();
}
} catch {
// Proceed with SpeechRecognition even if waveform fails
}
​const rec = new SpeechRec();
rec.continuous = false;
rec.interimResults = true;
rec.lang = "en-IN";
let finalSpoken = "";
​rec.onresult = (event: any) => {
let interim = "";
for (let i = 0; i < event.results.length; i++) {
const t = event.results[i][0].transcript;
if (event.results[i].isFinal) finalSpoken += t + " ";
else interim += t;
}
const display = (finalSpoken + interim).trim();
if (display) setVoiceTalkCaption(“${display}”);
};
​rec.onerror = () => {
cleanupAudio();
setVoiceOrbState("idle");
setVoiceTalkCaption("Tap the orb to speak again");
};
​rec.onend = async () => {
cleanupAudio();
const spoken = finalSpoken.trim();
if (!spoken || !voiceTalkActiveRef.current) {
setVoiceOrbState("idle");
setVoiceTalkCaption("Tap the orb to speak");
return;
}
setVoiceOrbState("processing");
setVoiceTalkCaption("LUMO is thinking…");
const reply = await sendMessage(spoken, modelSlug, think, [], webSearch, "short");
if (reply && voiceTalkActiveRef.current) {
const shortCap = reply.replace(/[#*_]/g, "").slice(0, 140); setVoiceTalkCaption(reply.length > 140 ? ${shortCap}…` : shortCap);
speakText(reply, undefined, () => {
if (voiceTalkActiveRef.current) {
void startLiveVoiceTurn();
}
});
} else {
setVoiceOrbState("idle");
setVoiceTalkCaption("Tap the orb to speak");
}
};
​recognitionRef.current = rec;
rec.start();
}, [cleanupAudio, modelSlug, sendMessage, speakText, stopSpeaking, think, webSearch]);
​const closeVoiceTalk = () => {
voiceTalkActiveRef.current = false;
cleanupAudio();
stopSpeaking();
setVoiceTalkOpen(false);
setVoiceOrbState("idle");
};
​/* ---------------- 3-STAGE VOICE TYPING ---------------- */
const startVoiceTyping = async () => {
setVoiceError(null);
if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
setVoiceError("Microphone not supported in this browser.");
return;
}
try {
const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
mediaStreamRef.current = stream;
const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
const ctx = new AudioCtx();
audioCtxRef.current = ctx;
const analyser = ctx.createAnalyser();
analyser.fftSize = 64;
ctx.createMediaStreamSource(stream).connect(analyser);
const arr = new Uint8Array(analyser.frequencyBinCount);
const tick = () => {
analyser.getByteFrequencyData(arr);
const bars: number[] = [];
for (let b = 0; b < 20; b++) {
bars.push(
Math.max(14, Math.min(100, Math.round(((arr[b % arr.length] || 0) / 255) * 100)))
);
}
setWaveformBars(bars);
rafRef.current = requestAnimationFrame(tick);
};
tick();
​setRecordingSeconds(0);
setVoiceStage("recording");
timerRef.current = setInterval(() => setRecordingSeconds((s) => s + 1), 1000);
​const SpeechRec = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
if (SpeechRec) {
const rec = new SpeechRec();
rec.continuous = true;
rec.interimResults = true;
rec.lang = "en-IN";
rec.onresult = (event: any) => {
let full = "";
for (let i = 0; i < event.results.length; i++) full += event.results[i][0].transcript;
setTranscriptPreview(full.trim());
};
rec.start();
recognitionRef.current = rec;
}
} catch {
setVoiceError("Microphone permission denied.");
setVoiceStage("idle");
}
};
​const finishVoiceTyping = () => {
cleanupAudio();
setVoiceStage("preview");
};
​const cancelVoiceTyping = () => {
cleanupAudio();
setVoiceStage("idle");
setTranscriptPreview("");
setRecordingSeconds(0);
};
​const handleFilesPicked = (files: FileList | null, forceType?: "image" | "file") => {
if (!files || !files.length) return;
Array.from(files).forEach((f) => {
if (f.size > MAX_FILE_SIZE_BYTES) {
showToast(${f.name} exceeds 15 MB);
return;
}
const isImg = forceType === "image" || f.type.startsWith("image/");
const reader = new FileReader();
reader.onload = () => {
const res = String(reader.result || "");
setAttachments((p) => [
...p,
{
id: att-${Date.now()}-${Math.random().toString(36).slice(2, 6)},
name: f.name,
type: isImg ? "image" : "file",
mimeType: f.type || "application/octet-stream",
sizeBytes: f.size,
dataUrl: isImg ? res : undefined,
textContent: !isImg ? res.slice(0, 8000) : undefined,
},
]);
};
if (isImg) reader.readAsDataURL(f);
else reader.readAsText(f);
});
setPlusOpen(false);
};
​/* ---------------- SMART AUTO-APPLY SEND PIPELINE WITH ANIMATED PHASES ---------------- */
const executeSmartSend = useCallback(
async (overrideText?: string) => {
const rawPrompt = (overrideText ?? input).trim();
const curAtts = overrideText ? [] : [...attachments];
if ((!rawPrompt && !curAtts.length) || isStreaming || pipelinePhase !== "idle") return;
​if (!overrideText) {
setInput("");
setAttachments([]);
}
setPlusOpen(false);
​let promptToSend = rawPrompt;
let effectiveModel = modelSlug;
let effectiveThink = think;
let effectiveWebSearch = webSearch;
​const appliedMeta: TurnAppliedMeta = {};
​const detected = autoFeaturesEnabled
? detectAutoFeatureIntent(promptToSend, curAtts)
: null;
​setActiveVisualTheme(detected?.visualTheme || "default");
​if (detected) {
appliedMeta.autoFeatureLabel = ${detected.icon} ${detected.label};
appliedMeta.autoFeatureToolId = detected.toolId;
if (detected.autoWebSearch) {
effectiveWebSearch = true;
appliedMeta.webSearchUsed = true;
}
}
​// Auto-expand /slash workflows via Feature #10
if (autoFeaturesEnabled && promptToSend.startsWith("/")) {
try {
const wfRes = await fetch("/api/lumo/workflows", {
method: "POST",
headers: { "Content-Type": "application/json" },
body: JSON.stringify({ action: "parse", raw_input: promptToSend }),
});
const wfData = await wfRes.json().catch(() => null);
const firstStep = wfData?.expanded_steps?.[0];
if (wfRes.ok && firstStep?.rendered_user_prompt) {
promptToSend = [LUMO Workflow ${wfData.command}: ${wfData.title}]\n${firstStep.system_prompt}\n\n${firstStep.rendered_user_prompt};
appliedMeta.autoFeatureLabel = ⚡ ${wfData.command};
appliedMeta.autoFeatureToolId = "workflows";
showToast(⚡ Auto-applied ${wfData.command} workflow);
}
} catch {}
}
​// Stage 1: Feature #19 — Zero-Trust PII Firewall & Injection Guard
if (firewallEnabled && promptToSend) {
setPipelinePhase("firewall");
try {
const fwRes = await fetch("/api/lumo/firewall", {
method: "POST",
headers: { "Content-Type": "application/json" },
body: JSON.stringify({
action: "inspect",
text: promptToSend,
policy: "dpdp_india",
record_audit: true,
}),
});
const fwData = await fwRes.json().catch(() => null);
if (fwRes.ok && fwData?.inspection) {
appliedMeta.firewallDecision = fwData.inspection.decision;
appliedMeta.piiVaulted = Number(fwData.inspection.vault_token_count || 0);
if (fwData.inspection.blocked) {
setPipelinePhase("idle");
showToast("🔐 Blocked by Zero-Trust Prompt Firewall");
if (!overrideText) setInput(rawPrompt);
return;
}
if (
fwData.inspection.decision === "REDACT_AND_ALLOW" &&
fwData.inspection.sanitized_text
) {
setActiveVisualTheme("shield");
promptToSend = fwData.inspection.sanitized_text;
showToast(🔐 Auto-protected ${appliedMeta.piiVaulted} sensitive PII item(s));
}
}
} catch {}
}
​// Stage 2: Feature #6 (Long-Term Memory) + Stage 3: Feature #16 (Hybrid Auto-Router)
if (memoryEnabled && promptToSend) {
setPipelinePhase("memory");
} else if (autoRouteEnabled && promptToSend) {
setPipelinePhase("routing");
}
​const parallelTasks: Promise<void>[] = [];
​if (memoryEnabled && promptToSend) {
parallelTasks.push(
(async () => {
try {
const memRes = await fetch("/api/lumo/memory", {
method: "POST",
headers: { "Content-Type": "application/json" },
body: JSON.stringify({
action: "recall",
user_id: activeUserId,
query: promptToSend,
top_k: 4,
}),
});
const memData = await memRes.json().catch(() => null);
if (memRes.ok && typeof memData?.count === "number" && memData.count > 0) {
appliedMeta.memoryRecalled = memData.count;
}
if (promptToSend.length >= 16) {
fetch("/api/lumo/memory", {
method: "POST",
headers: { "Content-Type": "application/json" },
body: JSON.stringify({
action: "extract",
user_id: activeUserId,
text: promptToSend,
}),
}).catch(() => {});
}
} catch {}
})()
);
}
​if (autoRouteEnabled && promptToSend) {
parallelTasks.push(
(async () => {
try {
const rtRes = await fetch("/api/lumo/router", {
method: "POST",
headers: { "Content-Type": "application/json" },
body: JSON.stringify({
action: "decide",
prompt: promptToSend,
record_telemetry: true,
}),
});
const rtData = await rtRes.json().catch(() => null);
if (rtRes.ok && rtData?.decision) {
const chosen = String(rtData.decision.selected_model || modelSlug);
if (availableModels.some((m) => m.id === chosen)) {
effectiveModel = chosen;
} else if (chosen === "lumo-max") {
effectiveModel = "lumo-argon-ultra";
}
effectiveThink =
rtData.decision.thinking_mode === "high"
? "deep"
: rtData.decision.thinking_mode === "fast"
? "fast"
: "balanced";
appliedMeta.routedModel = effectiveModel;
appliedMeta.complexityScore = rtData.decision.complexity_score;
}
} catch {}
})()
);
}
​if (parallelTasks.length > 0) {
if (autoRouteEnabled && promptToSend) {
setPipelinePhase("routing");
}
await Promise.all(parallelTasks);
}
​if (pinnedToolChip === "canvas") {
appliedMeta.autoFeatureLabel = "🎨 Canvas Mode";
appliedMeta.autoFeatureToolId = "canvas";
setActiveVisualTheme("canvas");
}
​setLatestTurnMeta(appliedMeta);
setPipelinePhase("generating");
​try {
await sendMessage(
promptToSend,
effectiveModel,
effectiveThink,
curAtts,
effectiveWebSearch,
responseLength
);
} finally {
setPipelinePhase("idle");
}
},
[
input,
attachments,
isStreaming,
pipelinePhase,
modelSlug,
think,
webSearch,
autoFeaturesEnabled,
firewallEnabled,
memoryEnabled,
autoRouteEnabled,
activeUserId,
availableModels,
pinnedToolChip,
responseLength,
sendMessage,
showToast,
]
);
​const exportMarkdown = (msg: ChatMessageNode) => {
const blob = new Blob([msg.content], { type: "text/markdown;charset=utf-8" });
const url = URL.createObjectURL(blob);
const a = document.createElement("a");
a.href = url;
a.download = lumo-response-${msg.id.slice(-6)}.md;
a.click();
URL.revokeObjectURL(url);
showToast("Exported as Markdown");
};
​const exportPDF = (msg: ChatMessageNode) => {
const win = window.open("", "_blank", "width=800,height=600");
if (!win) {
showToast("Allow popups to export PDF");
return;
}
const safeHtml = msg.content.replace(/</g, "<").replace(/>/g, ">");
win.document.write(
<html><head><title>LUMO AI Export</title><style>body{font-family:Inter,sans-serif;padding:32px;line-height:1.6;color:#0f172a;}</style></head><body><h2>LUMO AI Response</h2><pre style="white-space:pre-wrap;font-family:inherit;">${safeHtml}</pre></body></html>
);
win.document.close();
win.print();
};
​const shareAnswer = (content: string) => {
if (typeof navigator !== "undefined" && (navigator as any).share) {
(navigator as any).share({ title: "LUMO AI", text: content }).catch(() => {});
} else {
navigator.clipboard?.writeText(content);
showToast("Copied response to share");
}
};
​const filteredConversations = useMemo(() => {
return conversations
.filter((c) => (showArchived ? c.archived : !c.archived))
.filter((c) => (activeProjectId ? c.projectId === activeProjectId : true))
.filter((c) =>
searchQuery.trim() ? c.title.toLowerCase().includes(searchQuery.toLowerCase()) : true
)
.sort((a, b) => Number(b.pinned) - Number(a.pinned));
}, [conversations, showArchived, activeProjectId, searchQuery]);
​const filteredSlashCommands = useMemo(() => {
if (!input.startsWith("/") || input.includes("\n")) return [];
const token = input.split(" ")[0].toLowerCase();
return QUICK_SLASH_COMMANDS.filter((c) => c.cmd.startsWith(token));
}, [input]);
​const filteredStudioTools = useMemo(() => {
const q = toolsFilter.trim().toLowerCase();
if (!q) return STUDIO_TOOLS;
return STUDIO_TOOLS.filter(
(t) =>
t.label.toLowerCase().includes(q) ||
t.shortDesc.toLowerCase().includes(q) ||
String(t.num) === q
);
}, [toolsFilter]);
​const pinnedToolMeta = pinnedToolChip
? STUDIO_TOOLS.find((t) => t.id === pinnedToolChip) || null
: null;
​const renderActiveStudioModal = () => {
if (!activeStudioTool) return null;
const onClose = () => setActiveStudioTool(null);
​let panelNode: React.ReactNode = null;
switch (activeStudioTool) {
case "deep_research":
panelNode = <DeepResearchPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "council":
panelNode = <CouncilPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "scheduler":
panelNode = <SchedulerPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "browser_agent":
panelNode = <BrowserAgentPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "mcp_hub":
panelNode = <McpHubPanel onClose={onClose} onToast={showToast} />;
break;
case "memory":
panelNode = <MemoryManagerPanel userId={activeUserId} onClose={onClose} onToast={showToast} />;
break;
case "workspaces":
panelNode = <WorkspacesPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "branching":
panelNode = <ChatBranchingPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "context":
panelNode = <ContextCompressionPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "workflows":
panelNode = <SlashWorkflowsPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "canvas":
panelNode = <ArtifactsCanvasPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "repo_analyzer":
panelNode = <RepoAnalyzerPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "voice_mode":
panelNode = <VoiceModePanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "vision_debug":
panelNode = <VisionDebuggerPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "data_analyst":
panelNode = <DataAnalystPanel userId={activeUserId} modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "hybrid_router":
panelNode = (
<HybridRouterPanel
onSelectModel={(slug) => {
if (availableModels.some((m) => m.id === slug)) setModelSlug(slug);
setAutoRouteEnabled(false);
}}
onClose={onClose}
onToast={showToast}
/>
);
break;
case "hallucination":
panelNode = <HallucinationCheckerPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "eval_arena":
panelNode = <EvalArenaPanel onClose={onClose} onToast={showToast} />;
break;
case "firewall":
panelNode = <PromptFirewallPanel modelSlug={modelSlug} onClose={onClose} onToast={showToast} />;
break;
case "model_hub":
panelNode = <ModelHubPanel onClose={onClose} onToast={showToast} />;
break;
}
​return (
<div
role="dialog"
aria-modal="true"
onClick={onClose}
style={{
position: "fixed",
inset: 0,
zIndex: 190,
background: "rgba(0, 0, 0, 0.78)",
backdropFilter: "blur(7px)",
display: "flex",
alignItems: "flex-start",
justifyContent: "center",
padding: "20px 12px",
overflowY: "auto",
}}
>
<div
className="lumo-anim-modal"
onClick={(e) => e.stopPropagation()}
style={{ width: "100%", maxWidth: 960, margin: "0 auto" }}
>
{panelNode}
</div>
</div>
);
};
​const isBusy = isStreaming || pipelinePhase !== "idle";
const hasTypedInput = Boolean(input.trim() || attachments.length > 0);
const showAutoCompressHint =
autoFeaturesEnabled && !compressBannerDismissed && activeBranch.length >= 12;
​return (
<div
style={{
display: "flex",
flexDirection: "column",
height: "100dvh",
background: "var(--lumo-bg-canvas)",
color: "var(--lumo-text-primary)",
position: "relative",
overflow: "hidden",
}}
>
{/* Hardware-Accelerated Scoped Animation Definitions */}
<style>{LUMO_ANIMATION_CSS}</style>
​{/* Live Top Aurora Progress Hairline while Pipeline/Streaming is Active */}
{isBusy && (
<div
className="lumo-anim-aurora-bar"
style={{
position: "absolute",
top: 0,
left: 0,
right: 0,
height: 2.5,
zIndex: 45,
}}
/>
)}
​{/* ==================== ULTRA-CLEAN TOP BAR (= | Model ▾ | ✎ •••) ==================== /}
<header
style={{
display: "flex",
alignItems: "center",
justifyContent: "space-between",
padding: "10px 14px",
background: "var(--lumo-bg-canvas)",
zIndex: 30,
flexShrink: 0,
}}
>
{/ Left: Minimal Hamburger (=) + Flat Model Selector */}
<div style={{ display: "flex", alignItems: "center", gap: 10, position: "relative" }}>
<button
type="button"
aria-label="Open menu and chat history"
className="lumo-btn-interactive"
onClick={() => {
setSidebarOpen(true);
setModelMenuOpen(false);
setThreeDotOpen(false);
}}
style={topIconBtn}
>
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
<line x1="4" y1="9" x2="20" y2="9" />
<line x1="4" y1="15" x2="20" y2="15" />
</svg>
</button>
​<button
type="button"
onClick={() => {
setModelMenuOpen((o) => !o);
setThreeDotOpen(false);
}}
style={{
display: "inline-flex",
alignItems: "center",
gap: 5,
padding: "6px 8px",
borderRadius: 10,
background: "transparent",
border: "none",
color: "var(--lumo-text-primary)",
fontSize: "0.96rem",
fontWeight: 600,
cursor: "pointer",
}}
>
<span>{autoRouteEnabled ? LUMO Auto · ${curModel.badge} : curModel.displayName}</span>
<svg
width="14"
height="14"
viewBox="0 0 24 24"
fill="none"
stroke="currentColor"
strokeWidth="2.2"
strokeLinecap="round"
strokeLinejoin="round"
style={{
opacity: 0.7,
transition: "transform 0.2s ease",
transform: modelMenuOpen ? "rotate(180deg)" : "rotate(0deg)",
}}
>
<polyline points="6 9 12 15 18 9" />
</svg>
</button>
​{modelMenuOpen && (
<div
className="lumo-anim-popup"
style={{
position: "absolute",
top: "115%",
left: 0,
width: 295,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
borderRadius: 14,
boxShadow: "var(--lumo-shadow-lg)",
padding: 8,
zIndex: 80,
display: "flex",
flexDirection: "column",
gap: 4,
}}
>
<button
type="button"
onClick={() => {
setAutoRouteEnabled((v) => !v);
setModelMenuOpen(false);
showToast(!autoRouteEnabled ? "🧭 Smart Auto-Router ON" : "Manual model mode");
}}
style={{
textAlign: "left",
padding: "9px 10px",
borderRadius: 10,
border: autoRouteEnabled
? "1px solid var(--lumo-primary)"
: "1px solid transparent",
background: autoRouteEnabled ? "var(--lumo-primary-soft)" : "transparent",
color: "var(--lumo-text-primary)",
cursor: "pointer",
}}
>
<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
<strong style={{ fontSize: 13 }}>🧭 Smart Hybrid Auto-Router</strong>
<span style={{ fontSize: 11, color: "var(--lumo-primary)", fontWeight: 700 }}>
{autoRouteEnabled ? "ON" : "OFF"}
</span>
</div>
<div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 2 }}>
Auto-picks optimal model + semantic cache + failover
</div>
</button>
​{availableModels.map((m) => (
<button
key={m.id}
type="button"
onClick={() => {
setModelSlug(m.id);
setAutoRouteEnabled(false);
setModelMenuOpen(false);
if (typeof window !== "undefined") {
window.localStorage.setItem("lumo_selected_model", m.id);
}
showToast(Switched to ${m.displayName});
}}
style={{
textAlign: "left",
padding: "9px 10px",
borderRadius: 10,
border:
!autoRouteEnabled && m.id === modelSlug
? "1px solid var(--lumo-primary)"
: "1px solid transparent",
background:
!autoRouteEnabled && m.id === modelSlug
? "var(--lumo-primary-soft)"
: "transparent",
color: "var(--lumo-text-primary)",
cursor: "pointer",
}}
>
<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
<strong style={{ fontSize: 13.5 }}>{m.displayName}</strong>
<span style={{ fontSize: 11, color: "var(--lumo-primary)", fontWeight: 600 }}>
{m.badge}
</span>
</div>
<div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)", marginTop: 2 }}>
{m.description}
</div>
</button>
))}
</div>
)}
</div>
​{/* Right: New Chat Icon + Horizontal Three-Dots (•••) */}
<div style={{ display: "flex", alignItems: "center", gap: 6, position: "relative" }}>
<button
type="button"
aria-label="New chat"
title="New chat"
className="lumo-btn-interactive"
onClick={() => {
createNewConversation(activeProjectId);
setPinnedToolChip(null);
setLatestTurnMeta(null);
setCompressBannerDismissed(false);
showToast("New chat started");
}}
style={topIconBtn}
>
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
<path d="M12 20h9" />
<path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4Z" />
</svg>
</button>
​<button
type="button"
aria-label="Options and LUMO tools"
title="Options & Tools"
className="lumo-btn-interactive"
onClick={() => {
setThreeDotOpen((o) => !o);
setModelMenuOpen(false);
}}
style={topIconBtn}
>
<svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
<circle cx="5" cy="12" r="1.8" />
<circle cx="12" cy="12" r="1.8" />
<circle cx="19" cy="12" r="1.8" />
</svg>
</button>
​{threeDotOpen && (
<div
className="lumo-anim-popup"
style={{
position: "absolute",
top: "115%",
right: 0,
width: 270,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
borderRadius: 14,
boxShadow: "var(--lumo-shadow-lg)",
padding: 10,
zIndex: 80,
display: "flex",
flexDirection: "column",
gap: 5,
}}
>
<button
type="button"
onClick={() => {
setThreeDotOpen(false);
setToolsDrawerOpen(true);
}}
style={{
...menuActionStyle,
background: "var(--lumo-primary-soft)",
color: "var(--lumo-primary)",
}}
>
✨ All 20 LUMO Studio Tools
</button>
​<button
type="button"
onClick={() => {
setThreeDotOpen(false);
setVoiceTalkOpen(true);
void startLiveVoiceTurn();
}}
style={menuActionStyle}
>
🎙️ Live Voice Talk
</button>
​<button
type="button"
onClick={() => {
setWebSearch((w) => !w);
showToast(!webSearch ? "Web Search ON" : "Web Search OFF");
}}
style={menuActionStyle}
>
🌐 Web Search: {webSearch ? "ON" : "OFF"}
</button>
​<div style={{ borderTop: "1px solid var(--lumo-border-subtle)", paddingTop: 6, display: "flex", flexDirection: "column", gap: 2 }}>
<span style={{ fontSize: 10.5, fontWeight: 700, color: "var(--lumo-text-muted)", paddingLeft: 10 }}>
AUTO-INTELLIGENCE
</span>
<button
type="button"
onClick={() => {
setAutoFeaturesEnabled((v) => !v);
showToast(!autoFeaturesEnabled ? "Auto-Features ON" : "Auto-Features OFF");
}}
style={menuActionStyle}
>
⚡ Auto-Apply Features: {autoFeaturesEnabled ? "ON" : "OFF"}
</button>
<button
type="button"
onClick={() => {
setFirewallEnabled((v) => !v);
showToast(!firewallEnabled ? "PII Firewall ON" : "PII Firewall OFF");
}}
style={menuActionStyle}
>
🔐 PII Firewall: {firewallEnabled ? "ON" : "OFF"}
</button>
<button
type="button"
onClick={() => {
setMemoryEnabled((v) => !v);
showToast(!memoryEnabled ? "Long-Term Memory ON" : "Memory OFF");
}}
style={menuActionStyle}
>
🧠 Long-Term Memory: {memoryEnabled ? "ON" : "OFF"}
</button>
<button
type="button"
onClick={() => openStudioTool("context")}
style={menuActionStyle}
>
🗜️ Context Compressor
</button>
</div>
​<div style={{ borderTop: "1px solid var(--lumo-border-subtle)", paddingTop: 8 }}>
<label style={{ fontSize: 11, color: "var(--lumo-text-muted)", fontWeight: 600 }}>
Thinking Mode
</label>
<select
value={think}
onChange={(e) => setThink(e.target.value)}
className="mt-1 w-full px-3 py-1.5 text-xs"
>
{curModel.allowedThinkingModes.map((t) => (
<option key={t} value={t}>
{t.toUpperCase()}
</option>
))}
</select>
</div>
​<div>
<label style={{ fontSize: 11, color: "var(--lumo-text-muted)", fontWeight: 600 }}>
Response Length
</label>
<select
value={responseLength}
onChange={(e) => setResponseLength(e.target.value as ResponseLengthMode)}
className="mt-1 w-full px-3 py-1.5 text-xs"
>
<option value="short">Short</option>
<option value="balanced">Balanced</option>
<option value="detailed">Detailed</option>
</select>
</div>
​<div>
<label style={{ fontSize: 11, color: "var(--lumo-text-muted)", fontWeight: 600 }}>
Theme
</label>
<select
value={theme}
onChange={(e) => setTheme(e.target.value as ThemeMode)}
className="mt-1 w-full px-3 py-1.5 text-xs"
>
<option value="system">System</option>
<option value="light">Light</option>
<option value="dark">Dark</option>
</select>
</div>
​<button
type="button"
onClick={() => {
setThreeDotOpen(false);
router.push("/");
}}
style={menuActionStyle}
>
🏠 Home Hub
</button>
</div>
)}
</div>
</header>
​{/* ANIMATED TOAST */}
{toast && (
<div
role="status"
className="lumo-anim-toast"
style={{
position: "fixed",
top: 60,
right: 16,
zIndex: 220,
background: "var(--lumo-primary)",
color: "#ffffff",
padding: "8px 14px",
borderRadius: 10,
fontSize: 12.5,
fontWeight: 600,
boxShadow: "0 10px 26px var(--lumo-primary-glow)",
}}
>
✓ {toast}
</div>
)}
​{/* ==================== 20-FEATURE STUDIO TOOLS SLIDE-OVER DRAWER ==================== */}
{toolsDrawerOpen && (
<div
role="dialog"
aria-modal="true"
aria-label="LUMO Studio Tools"
onClick={() => setToolsDrawerOpen(false)}
style={{
position: "fixed",
inset: 0,
zIndex: 150,
background: "var(--lumo-bg-overlay)",
backdropFilter: "blur(5px)",
display: "flex",
justifyContent: "flex-end",
}}
>
<aside
className="lumo-anim-slide-right"
onClick={(e) => e.stopPropagation()}
style={{
width: 375,
maxWidth: "92vw",
height: "100dvh",
background: "var(--lumo-bg-surface)",
borderLeft: "1px solid var(--lumo-border-subtle)",
padding: 16,
display: "flex",
flexDirection: "column",
gap: 12,
overflowY: "auto",
}}
>
<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
<div>
<strong style={{ fontSize: 15 }}>✨ LUMO Studio Tools</strong>
<div style={{ fontSize: 11.5, color: "var(--lumo-text-muted)" }}>
All 20 tools — auto-triggered or 1-tap launch
</div>
</div>
<button
type="button"
onClick={() => setToolsDrawerOpen(false)}
style={{ background: "none", border: "none", color: "var(--lumo-text-primary)", fontSize: 17, cursor: "pointer" }}
>
✕
</button>
</div>
​<input
type="search"
value={toolsFilter}
onChange={(e) => setToolsFilter(e.target.value)}
placeholder="Search tools (Canvas, Research, Firewall...)"
className="w-full px-3 py-2 text-xs"
/>
​{(["agents", "memory", "studio", "trust"] as const).map((cat) => {
const items = filteredStudioTools.filter((t) => t.category === cat);
if (items.length === 0) return null;
return (
<div key={cat} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
<div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", color: "var(--lumo-text-muted)" }}>
{STUDIO_CATEGORY_LABELS[cat]}
</div>
<div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
{items.map((tool, idx) => (
<button
key={tool.id}
type="button"
onClick={() => openStudioTool(tool.id, true)}
className="lumo-btn-interactive lumo-anim-chip"
style={{
animationDelay: ${idx * 30}ms,
textAlign: "left",
padding: "9px 10px",
borderRadius: 11,
background: "var(--lumo-bg-elevated)",
border: "1px solid var(--lumo-border-subtle)",
color: "var(--lumo-text-primary)",
cursor: "pointer",
display: "flex",
flexDirection: "column",
gap: 3,
}}
>
<span style={{ fontSize: 12.5, fontWeight: 700 }}>
{tool.icon} {tool.label}
</span>
<span style={{ fontSize: 11, color: "var(--lumo-text-muted)", lineHeight: 1.35 }}>
{tool.shortDesc}
</span>
</button>
))}
</div>
</div>
);
})}
</aside>
</div>
)}
​{/* ACTIVE STUDIO TOOL MODAL */}
{renderActiveStudioModal()}
​{/* ==================== LEFT SIDEBAR DRAWER (PROJECTS, HISTORY & TOOLS) ==================== */}
{sidebarOpen && (
<div
style={{
position: "fixed",
inset: 0,
zIndex: 120,
background: "var(--lumo-bg-overlay)",
backdropFilter: "blur(4px)",
display: "flex",
}}
onClick={() => setSidebarOpen(false)}
>
<aside
className="lumo-anim-slide-left"
onClick={(e) => e.stopPropagation()}
style={{
width: 300,
maxWidth: "85vw",
height: "100dvh",
background: "var(--lumo-bg-surface)",
padding: 14,
display: "flex",
flexDirection: "column",
gap: 10,
overflowY: "auto",
}}
>
<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
<strong>LUMO Chat</strong>
<button
type="button"
onClick={() => setSidebarOpen(false)}
style={{ background: "none", border: "none", fontSize: 16, cursor: "pointer", color: "var(--lumo-text-primary)" }}
>
✕
</button>
</div>
​<button
type="button"
onClick={() => {
createNewConversation(activeProjectId);
setSidebarOpen(false);
}}
className="lumo-btn-orange lumo-btn-interactive"
style={{ width: "100%" }}
>
+ New Chat
</button>
​<button
type="button"
onClick={() => {
setSidebarOpen(false);
setToolsDrawerOpen(true);
}}
className="lumo-pill-dark lumo-btn-interactive"
style={{ width: "100%", justifyContent: "center" }}
>
✨ All 20 LUMO Studio Tools
</button>
​<input
type="search"
value={searchQuery}
onChange={(e) => setSearchQuery(e.target.value)}
placeholder="Search chats..."
className="w-full px-3 py-2 text-xs"
/>
​<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
<span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
PROJECTS
</span>
<button
type="button"
onClick={() => setCreatingProject((v) => !v)}
style={{
background: "none",
border: "none",
color: "var(--lumo-primary)",
fontSize: 12,
fontWeight: 600,
cursor: "pointer",
}}
>
{creatingProject ? "Cancel" : "+ New"}
</button>
</div>
​{creatingProject && (
<div className="lumo-anim-popup" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
<input
value={newProjectName}
onChange={(e) => setNewProjectName(e.target.value)}
placeholder="Project name"
className="w-full px-3 py-1.5 text-xs"
/>
<textarea
rows={2}
value={newProjectInstructions}
onChange={(e) => setNewProjectInstructions(e.target.value)}
placeholder="Project instructions (optional)"
className="w-full px-3 py-1.5 text-xs"
/>
<button
type="button"
onClick={() => {
const p = createProject(newProjectName, newProjectInstructions);
if (p) {
setActiveProjectId(p.id);
setNewProjectName("");
setNewProjectInstructions("");
setCreatingProject(false);
showToast(Project "${p.name}" created);
}
}}
className="lumo-btn-orange"
>
Create Project
</button>
</div>
)}
​<button
type="button"
onClick={() => setActiveProjectId(null)}
style={{
textAlign: "left",
padding: "6px 8px",
borderRadius: 8,
border: "none",
background: activeProjectId === null ? "var(--lumo-primary-soft)" : "transparent",
color: activeProjectId === null ? "var(--lumo-primary)" : "var(--lumo-text-primary)",
fontSize: 13,
cursor: "pointer",
}}
>
All Conversations
</button>
​{projects.map((p) => (
<div key={p.id} style={{ display: "flex", alignItems: "center", gap: 4 }}>
<button
type="button"
onClick={() => setActiveProjectId(p.id)}
style={{
flex: 1,
textAlign: "left",
background: "none",
border: "none",
color: activeProjectId === p.id ? "var(--lumo-primary)" : "var(--lumo-text-primary)",
fontSize: 13,
cursor: "pointer",
}}
>
📁 {p.name}
</button>
<button
type="button"
onClick={() => {
const r = window.prompt("Rename project:", p.name);
if (r) renameProject(p.id, r);
}}
style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}
>
✏️
</button>
<button
type="button"
onClick={() => {
if (window.confirm(Delete project "${p.name}"?)) deleteProject(p.id);
}}
style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}
>
🗑️
</button>
</div>
))}
​<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 6 }}>
<span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
{showArchived ? "ARCHIVED" : "RECENT CHATS"}
</span>
<button
type="button"
onClick={() => setShowArchived((v) => !v)}
style={{ background: "none", border: "none", color: "var(--lumo-primary)", fontSize: 11.5, cursor: "pointer" }}
>
{showArchived ? "Active" : "Archived"}
</button>
</div>
​{filteredConversations.map((c) => (
<div key={c.id} style={{ display: "flex", alignItems: "center", gap: 4 }}>
<button
type="button"
onClick={() => {
selectConversation(c.id);
setSidebarOpen(false);
}}
style={{
flex: 1,
textAlign: "left",
padding: "7px 8px",
borderRadius: 8,
border: "none",
background: c.id === activeConversationId ? "var(--lumo-primary-soft)" : "transparent",
color: "var(--lumo-text-primary)",
fontSize: 13,
overflow: "hidden",
textOverflow: "ellipsis",
whiteSpace: "nowrap",
cursor: "pointer",
}}
>
{c.pinned ? "📌 " : "💬 "}
{c.title}
</button>
<button type="button" onClick={() => togglePinConversation(c.id)} style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}>
📌
</button>
<button type="button" onClick={() => toggleArchiveConversation(c.id)} style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12 }}>
📦
</button>
</div>
))}
​{savedPrompts.length > 0 && (
<div style={{ marginTop: 8 }}>
<span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--lumo-text-muted)" }}>
SAVED PROMPTS
</span>
<div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 4 }}>
{savedPrompts.slice(0, 5).map((sp) => (
<button
key={sp.id}
type="button"
onClick={() => {
setInput(sp.content);
setSidebarOpen(false);
}}
style={menuActionStyle}
>
★ {sp.title}
</button>
))}
</div>
</div>
)}
</aside>
</div>
)}
​{/* ==================== CLEAN FULL-SCREEN CHAT FEED ==================== */}
<main
onScroll={(e) => {
const el = e.currentTarget;
setShowScrollBottom(el.scrollHeight - el.scrollTop - el.clientHeight > 180);
}}
style={{ flex: 1, overflowY: "auto", padding: "8px 16px 24px" }}
>
<div style={{ maxWidth: 780, margin: "0 auto", display: "flex", flexDirection: "column", gap: 18 }}>
{activeBranch.length === 0 && !isBusy && (
<div className="lumo-anim-msg-ai" style={{ marginTop: "15vh", textAlign: "center", padding: "24px 12px" }}>
<div
className="lumo-anim-spark"
style={{
width: 52,
height: 52,
margin: "0 auto 16px",
borderRadius: 16,
background: "linear-gradient(135deg, #2563eb, #38bdf8)",
color: "#ffffff",
display: "flex",
alignItems: "center",
justifyContent: "center",
fontSize: 24,
}}
>
✦
</div>
<h1 style={{ margin: 0, fontSize: "1.65rem", fontWeight: 800 }}>
Hello, how can I help?
</h1>
<p style={{ color: "var(--lumo-text-muted)", fontSize: "0.92rem", marginTop: 6 }}>
Smart features auto-apply as you chat — compare options, build UIs, or tap voice to talk.
</p>
​{/* Staggered Animated Starter Suggestions */}
<div style={{ display: "flex", flexWrap: "wrap", justifyContent: "center", gap: 8, marginTop: 20 }}>
{[
"PostgreSQL vs MongoDB — in dono me se kaun sa sahi hai?",
"Build an animated glassmorphic pricing card in HTML",
"Deep research on self-hosted AI stack 2026",
].map((starter, idx) => (
<button
key={starter}
type="button"
onClick={() => void executeSmartSend(starter)}
className="lumo-btn-interactive lumo-anim-chip"
style={{
...smartFollowUpPill,
animationDelay: ${idx * 90}ms,
}}
>
{starter}
</button>
))}
</div>
</div>
)}
​{activeBranch.map((msg, msgIdx) => {
const isUser = msg.role === "user";
const isEditing = editingMsgId === msg.id;
const inlineFact = factCheckMap[msg.id];
const isLastMessage = msgIdx === activeBranch.length - 1;
const prevUserMsg =
!isUser && msgIdx > 0 && activeBranch[msgIdx - 1]?.role === "user"
? activeBranch[msgIdx - 1]
: null;
const turnMeta = turnMetaMap[msg.id];
​const interactivePoll = !isUser
? extractInteractivePollFromTurn(prevUserMsg?.content || "", msg.content)
: null;
const prevIntent = prevUserMsg
? detectAutoFeatureIntent(prevUserMsg.content, prevUserMsg.attachments || [])
: null;
const smartFollowUps =
!isUser && isLastMessage && !isBusy
? buildSmartFollowUpActions(prevUserMsg?.content || "", msg.content, prevIntent)
: [];
​return (
<article
key={msg.id}
className={isUser ? "lumo-anim-msg-user" : "lumo-anim-msg-ai"}
style={{
alignSelf: isUser ? "flex-end" : "stretch",
maxWidth: isUser ? "86%" : "100%",
padding: isUser ? "11px 16px" : "4px 2px",
borderRadius: isUser ? "20px 20px 6px 20px" : 12,
background: isUser ? "var(--lumo-user-bubble)" : "transparent",
border: isUser ? "1px solid var(--lumo-user-border)" : "none",
}}
>
{/* Subtle Auto-Applied Feature Strip */}
{!isUser && (turnMeta || getSiblings(msg).length > 1) && (
<div
style={{
display: "flex",
alignItems: "center",
justifyContent: "space-between",
flexWrap: "wrap",
gap: 6,
marginBottom: 6,
}}
>
<div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
{turnMeta?.autoFeatureLabel && turnMeta.autoFeatureToolId && (
<button
type="button"
onClick={() => openStudioTool(turnMeta.autoFeatureToolId!)}
className="lumo-btn-interactive lumo-anim-chip"
style={subtleAutoPill}
>
{turnMeta.autoFeatureLabel}
</button>
)}
{turnMeta?.routedModel && (
<button
type="button"
onClick={() => openStudioTool("hybrid_router")}
className="lumo-btn-interactive lumo-anim-chip"
style={subtleAutoPill}
>
🧭 {turnMeta.routedModel}
</button>
)}
{turnMeta?.piiVaulted ? (
<button
type="button"
onClick={() => openStudioTool("firewall")}
className="lumo-btn-interactive lumo-anim-chip"
style={subtleAutoPill}
>
🔐 {turnMeta.piiVaulted} PII protected
</button>
) : null}
{turnMeta?.memoryRecalled ? (
<button
type="button"
onClick={() => openStudioTool("memory")}
className="lumo-btn-interactive lumo-anim-chip"
style={subtleAutoPill}
>
🧠 {turnMeta.memoryRecalled} memory
</button>
) : null}
</div>
<BranchSelector
currentMessage={msg}
siblings={getSiblings(msg)}
onSelectBranch={selectBranchNode}
/>
</div>
)}
​{msg.attachments && msg.attachments.length > 0 && (
<div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
{msg.attachments.map((att) =>
att.type === "image" && att.dataUrl ? (
<img key={att.id} src={att.dataUrl} alt={att.name} style={{ maxHeight: 160, borderRadius: 12 }} />
) : (
<span key={att.id} className="lumo-pill-dark">📄 {att.name}</span>
)
)}
</div>
)}
​{isEditing ? (
<div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
<textarea
rows={3}
value={editingText}
onChange={(e) => setEditingText(e.target.value)}
className="w-full p-2.5 text-sm"
/>
<div style={{ display: "flex", gap: 8 }}>
<button
type="button"
onClick={async () => {
const updated = editingText.trim();
setEditingMsgId(null);
if (updated) {
await editAndBranch(msg.id, updated, modelSlug, think, responseLength);
}
}}
className="lumo-btn-orange"
>
Save & Resend
</button>
<button type="button" onClick={() => setEditingMsgId(null)} className="lumo-pill-dark">
Cancel
</button>
</div>
</div>
) : (
<div>
{renderFormattedMessage(msg.content, showToast, false, () =>
openStudioTool("canvas", true)
)}
</div>
)}
​{isUser && !isEditing && (
<div style={{ display: "flex", gap: 10, marginTop: 6 }}>
<button
type="button"
onClick={() => {
setEditingMsgId(msg.id);
setEditingText(msg.content);
}}
style={{ background: "none", border: "none", color: "var(--lumo-text-muted)", fontSize: 11.5, cursor: "pointer" }}
>
Edit
</button>
<button
type="button"
onClick={() => {
savePrompt(msg.content.slice(0, 32), msg.content, activeProjectId);
showToast("Prompt saved");
}}
style={{ background: "none", border: "none", color: "var(--lumo-text-muted)", fontSize: 11.5, cursor: "pointer" }}
>
Save
</button>
</div>
)}
​{/* INTERACTIVE IN-CHAT POLL / OPTION PICKER CARD */}
{!isUser && interactivePoll && (
<InteractivePollCard
poll={interactivePoll}
selectedId={pollSelections[msg.id] || null}
onSelect={(opt) => {
setPollSelections((prev) => ({ ...prev, [msg.id]: opt.id }));
}}
onProceed={(opt) => {
void executeSmartSend(
I choose "${opt.title}". Proceed step-by-step with complete implementation details.
);
}}
onOpenCouncil={() => openStudioTool("council", true)}
/>
)}
​{/* Inline Fact Check Badge */}
{!isUser && inlineFact && (
<div
className="lumo-anim-chip"
style={{
marginTop: 10,
padding: "6px 10px",
borderRadius: 10,
fontSize: 12,
display: "inline-flex",
alignItems: "center",
gap: 8,
background:
inlineFact.contradicted > 0
? "rgba(239, 68, 68, 0.12)"
: "rgba(34, 197, 94, 0.12)",
border:
inlineFact.contradicted > 0
? "1px solid rgba(239, 68, 68, 0.35)"
: "1px solid rgba(34, 197, 94, 0.3)",
}}
>
<span>
🛡️ Trust <strong>{Math.round(inlineFact.trustScore)}%</strong> · {inlineFact.grade} ({inlineFact.totalClaims} claims)
</span>
<button
type="button"
onClick={() => openStudioTool("hallucination")}
style={{ background: "none", border: "none", color: "var(--lumo-primary)", fontWeight: 700, cursor: "pointer", fontSize: 11.5 }}
>
Inspect →
</button>
</div>
)}
​{/* STAGGERED SMART FOLLOW-UP / PROCEED CHIPS */}
{smartFollowUps.length > 0 && (
<div style={{ display: "flex", flexWrap: "wrap", gap: 7, marginTop: 12 }}>
{smartFollowUps.map((act, idx) => (
<button
key={act.id}
type="button"
className="lumo-btn-interactive lumo-anim-chip"
onClick={() => {
if (act.kind === "prompt" && act.promptText) {
void executeSmartSend(act.promptText);
} else if (act.kind === "tool" && act.toolId) {
openStudioTool(act.toolId, true);
} else if (act.kind === "fact_check") {
void runInlineFactCheck(msg);
}
}}
style={{
...smartFollowUpPill,
animationDelay: ${idx * 70}ms,
}}
>
<span>{act.icon}</span>
<span>{act.label}</span>
</button>
))}
</div>
)}
​{/* Clean Icon-Only Action Row */}
{!isUser && (
<>
<div
style={{
display: "flex",
alignItems: "center",
justifyContent: "space-between",
marginTop: 12,
position: "relative",
}}
>
<div style={{ display: "flex", alignItems: "center", gap: 14 }}>
<button
type="button"
aria-label="Helpful"
className="lumo-btn-interactive"
onClick={() => {
submitFeedback(msg.id, "helpful");
showToast("Marked helpful");
}}
style={{
...cleanIconActionBtn,
color:
submittedFeedbackIds[msg.id] === "helpful"
? "var(--lumo-primary)"
: "var(--lumo-text-muted)",
}}
>
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
<path d="M7 10v12" />
<path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
</svg>
</button>
​<button
type="button"
aria-label="Not helpful"
className="lumo-btn-interactive"
onClick={() => {
submitFeedback(msg.id, "not_helpful");
showToast("Feedback recorded");
}}
style={{
...cleanIconActionBtn,
color:
submittedFeedbackIds[msg.id] === "not_helpful"
? "var(--lumo-danger)"
: "var(--lumo-text-muted)",
}}
>
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
<path d="M17 14V2" />
<path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z" />
</svg>
</button>
​<button
type="button"
aria-label="Share response"
className="lumo-btn-interactive"
onClick={() => shareAnswer(msg.content)}
style={cleanIconActionBtn}
>
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
<circle cx="18" cy="5" r="3" />
<circle cx="6" cy="12" r="3" />
<circle cx="18" cy="19" r="3" />
<line x1="8.59" y1="13.51" x2="15.42" y2="17.49" />
<line x1="15.41" y1="6.51" x2="8.59" y2="10.49" />
</svg>
</button>
​<button
type="button"
aria-label="Copy response"
className="lumo-btn-interactive"
onClick={() => {
navigator.clipboard?.writeText(msg.content);
showToast("Copied");
}}
style={cleanIconActionBtn}
>
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
<rect width="14" height="14" x="8" y="8" rx="2" ry="2" />
<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
</svg>
</button>
​<button
type="button"
aria-label="More message actions"
className="lumo-btn-interactive"
onClick={() =>
setOpenMoreMenuId((cur) => (cur === msg.id ? null : msg.id))
}
style={cleanIconActionBtn}
>
<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
<circle cx="5" cy="12" r="1.7" />
<circle cx="12" cy="12" r="1.7" />
<circle cx="19" cy="12" r="1.7" />
</svg>
</button>
</div>
​<button
type="button"
aria-label={speakingMsgId === msg.id ? "Stop speaking" : "Read aloud"}
className="lumo-btn-interactive"
onClick={() =>
speakingMsgId === msg.id ? stopSpeaking() : speakText(msg.content, msg.id)
}
style={{
...cleanIconActionBtn,
color:
speakingMsgId === msg.id
? "var(--lumo-primary)"
: "var(--lumo-text-muted)",
}}
>
<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
<path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
<path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
</svg>
</button>
​{openMoreMenuId === msg.id && (
<div
className="lumo-anim-popup"
style={{
position: "absolute",
bottom: "130%",
left: 0,
width: 215,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
borderRadius: 12,
boxShadow: "var(--lumo-shadow-lg)",
padding: 6,
zIndex: 60,
display: "flex",
flexDirection: "column",
gap: 2,
}}
>
<button
type="button"
style={menuActionStyle}
onClick={() => {
setOpenMoreMenuId(null);
void runInlineFactCheck(msg);
}}
>
🛡️ Fact Check Claims
</button>
<button
type="button"
style={menuActionStyle}
onClick={() => {
setOpenMoreMenuId(null);
void regenerateLastResponse(modelSlug, think, responseLength);
}}
>
🔄 Regenerate
</button>
<button
type="button"
style={menuActionStyle}
onClick={() => {
setOpenMoreMenuId(null);
void continueGeneration(modelSlug, think, responseLength);
}}
>
⏩ Continue
</button>
<button
type="button"
style={menuActionStyle}
onClick={() => {
setOpenMoreMenuId(null);
openStudioTool("canvas", true);
}}
>
🎨 Open in Canvas
</button>
<button
type="button"
style={menuActionStyle}
onClick={() => {
setOpenMoreMenuId(null);
openStudioTool("branching");
}}
>
🌳 Branch Tree View
</button>
<button
type="button"
style={menuActionStyle}
onClick={() => {
saveResponse(msg.content.slice(0, 40), msg.content, modelSlug, activeProjectId);
setOpenMoreMenuId(null);
showToast("Saved to project");
}}
>
💾 Save to Project
</button>
<button
type="button"
style={menuActionStyle}
onClick={() => {
exportMarkdown(msg);
setOpenMoreMenuId(null);
}}
>
⬇ Export Markdown
</button>
<button
type="button"
style={menuActionStyle}
onClick={() => {
exportPDF(msg);
setOpenMoreMenuId(null);
}}
>
🖨️ Export PDF
</button>
<button
type="button"
style={menuActionStyle}
onClick={() => {
setDetailsModalMsg(msg);
setOpenMoreMenuId(null);
}}
>
ℹ️ Response Details
</button>
</div>
)}
</div>
​{isLastMessage && (
<div style={{ fontSize: 12, color: "var(--lumo-text-muted)", marginTop: 10 }}>
LUMO is AI and can make mistakes.
</div>
)}
</>
)}
</article>
);
})}
​{/* STAGE-AWARE LIVE STREAMING / MULTI-STAGE NEURAL THINKING VISUALIZER */}
{isBusy &&
(streamingContent ? (
<article className="lumo-anim-msg-ai" style={{ padding: "4px 2px" }}>
<div>
{renderFormattedMessage(streamingContent, showToast, true, () =>
openStudioTool("canvas", true)
)}
<span className="lumo-stream-caret" aria-hidden="true" />
</div>
</article>
) : (
<NeuralThinkingVisualizer
phase={pipelinePhase}
visualTheme={activeVisualTheme}
stageText={processingStage || "Applying smart features & generating response"}
activeFeatureLabel={latestTurnMeta?.autoFeatureLabel}
/>
))}
​{error && (
<div
data-testid="workspace-honest-rejection"
className="lumo-anim-msg-ai"
style={{
padding: "10px 14px",
borderRadius: 12,
background: "var(--lumo-danger-soft)",
border: "1px solid var(--lumo-danger)",
fontSize: 13,
display: "flex",
justifyContent: "space-between",
alignItems: "center",
gap: 8,
}}
>
<span>⚠️ {error}</span>
{lastFailedRequest && (
<button type="button" onClick={() => void retryLastFailed()} className="lumo-btn-orange">
Retry
</button>
)}
</div>
)}
<div ref={endRef} />
</div>
</main>
​{/* SCROLL TO BOTTOM BUTTON */}
{showScrollBottom && (
<button
type="button"
aria-label="Scroll to bottom"
className="lumo-btn-interactive lumo-anim-chip"
onClick={() => endRef.current?.scrollIntoView({ behavior: "smooth" })}
style={{
position: "absolute",
bottom: 138,
right: 20,
zIndex: 30,
width: 36,
height: 36,
borderRadius: "50%",
background: "var(--lumo-bg-surface)",
color: "var(--lumo-text-primary)",
border: "1px solid var(--lumo-border-subtle)",
boxShadow: "var(--lumo-shadow-md)",
cursor: "pointer",
fontWeight: 700,
}}
>
↓
</button>
)}
​{/* ==================== FLOATING ROUNDED GEMINI-STYLE BOTTOM COMPOSER ==================== /}
<footer style={{ padding: "6px 12px 14px", background: "var(--lumo-bg-canvas)", flexShrink: 0 }}>
<input ref={imgInputRef} type="file" accept="image/" multiple style={{ display: "none" }} onChange={(e) => handleFilesPicked(e.target.files, "image")} />
<input ref={camInputRef} type="file" accept="image/*" capture="environment" style={{ display: "none" }} onChange={(e) => handleFilesPicked(e.target.files, "image")} />
<input ref={fileInputRef} type="file" accept=".txt,.md,.json,.csv,.tsv,.xlsx,.py,.js,.ts,.tsx,.html,.css,.sql,.pdf" multiple style={{ display: "none" }} onChange={(e) => handleFilesPicked(e.target.files, "file")} />
​<div style={{ maxWidth: 780, margin: "0 auto", display: "flex", flexDirection: "column", gap: 8 }}>
{voiceError && <div style={{ fontSize: 12, color: "var(--lumo-danger)" }}>⚠️ {voiceError}</div>}
​{/* Auto-Detected Long Context Compression Suggestion (Feature #9) */}
{showAutoCompressHint && (
<div
className="lumo-anim-popup"
style={{
display: "flex",
alignItems: "center",
justifyContent: "space-between",
gap: 8,
padding: "7px 12px",
borderRadius: 12,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
fontSize: 12,
}}
>
<span style={{ color: "var(--lumo-text-muted)" }}>
🗜️ Long thread ({activeBranch.length} msgs) — compress context to stay fast
</span>
<div style={{ display: "flex", gap: 8 }}>
<button
type="button"
onClick={() => openStudioTool("context")}
style={{ background: "none", border: "none", color: "var(--lumo-primary)", fontWeight: 700, cursor: "pointer", fontSize: 12 }}
>
Compress
</button>
<button
type="button"
onClick={() => setCompressBannerDismissed(true)}
style={{ background: "none", border: "none", color: "var(--lumo-text-muted)", cursor: "pointer", fontSize: 12 }}
>
✕
</button>
</div>
</div>
)}
​{/* /Slash Workflow Autocomplete Palette (Feature #10) */}
{filteredSlashCommands.length > 0 && (
<div
className="lumo-anim-popup"
style={{
padding: 8,
borderRadius: 16,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-strong)",
boxShadow: "var(--lumo-shadow-lg)",
display: "flex",
flexDirection: "column",
gap: 2,
}}
>
{filteredSlashCommands.map((sc) => (
<button
key={sc.cmd}
type="button"
onClick={() => setInput(${sc.cmd} )}
style={{ ...menuActionStyle, display: "flex", justifyContent: "space-between", alignItems: "center" }}
>
<strong style={{ color: "var(--lumo-primary)" }}>{sc.cmd}</strong>
<span style={{ fontSize: 11.5, color: "var(--lumo-text-muted)" }}>{sc.hint}</span>
</button>
))}
</div>
)}
​{/* Voice Typing Stage 2: Live Waveform */}
{voiceStage === "recording" && (
<div
className="lumo-anim-popup"
style={{
padding: "10px 14px",
borderRadius: 18,
background: "var(--lumo-primary-soft)",
border: "1px solid var(--lumo-primary)",
display: "flex",
flexDirection: "column",
gap: 8,
}}
>
<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
<span style={{ fontSize: 13, fontWeight: 700, color: "var(--lumo-primary)" }}>
🎙️ Listening… {String(Math.floor(recordingSeconds / 60)).padStart(2, "0")}:
{String(recordingSeconds % 60).padStart(2, "0")}
</span>
<div style={{ display: "flex", gap: 6 }}>
<button type="button" onClick={cancelVoiceTyping} className="lumo-pill-dark">Cancel</button>
<button type="button" onClick={finishVoiceTyping} className="lumo-btn-orange">Done</button>
</div>
</div>
<div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 4, height: 32 }}>
{waveformBars.map((h, i) => (
<div
key={i}
style={{
width: 4,
height: ${h}%,
borderRadius: 4,
background: "var(--lumo-primary)",
transition: "height 0.08s ease",
}}
/>
))}
</div>
{transcriptPreview && <div style={{ fontSize: 13 }}>“{transcriptPreview}”</div>}
</div>
)}
​{/* Voice Typing Stage 3: Editable Preview */}
{voiceStage === "preview" && (
<div
className="lumo-anim-popup"
style={{
padding: 10,
borderRadius: 16,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-primary)",
display: "flex",
flexDirection: "column",
gap: 8,
}}
>
<textarea
rows={2}
value={transcriptPreview}
onChange={(e) => setTranscriptPreview(e.target.value)}
placeholder="Edit recognized text..."
className="w-full p-2 text-sm"
/>
<div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
<button type="button" onClick={cancelVoiceTyping} className="lumo-pill-dark">Clear</button>
<button
type="button"
onClick={async () => {
const t = transcriptPreview.trim();
cancelVoiceTyping();
if (t) await executeSmartSend(t);
}}
className="lumo-btn-orange"
>
Send to LUMO
</button>
</div>
</div>
)}
​{/* Clean + Attachment & Tool Picker Sheet */}
{plusOpen && (
<div
className="lumo-anim-popup"
style={{
padding: 12,
borderRadius: 18,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
boxShadow: "var(--lumo-shadow-lg)",
display: "flex",
flexDirection: "column",
gap: 10,
}}
>
<div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
<button type="button" onClick={() => imgInputRef.current?.click()} className="lumo-pill-dark lumo-btn-interactive">🖼️ Image</button>
<button type="button" onClick={() => camInputRef.current?.click()} className="lumo-pill-dark lumo-btn-interactive">📷 Camera</button>
<button type="button" onClick={() => fileInputRef.current?.click()} className="lumo-pill-dark lumo-btn-interactive">📄 File / CSV / PDF</button>
<button
type="button"
onClick={() => {
setWebSearch((w) => !w);
setPlusOpen(false);
showToast(!webSearch ? "Web Search ON" : "Web Search OFF");
}}
className={webSearch ? "lumo-btn-orange lumo-btn-interactive" : "lumo-pill-dark lumo-btn-interactive"}
>
🌐 Search {webSearch ? "ON" : "OFF"}
</button>
</div>
<div style={{ borderTop: "1px solid var(--lumo-border-subtle)", paddingTop: 8, display: "flex", flexWrap: "wrap", gap: 8 }}>
<button type="button" onClick={() => openStudioTool("canvas", true)} className="lumo-pill-dark lumo-btn-interactive">🎨 Canvas</button>
<button type="button" onClick={() => openStudioTool("deep_research", true)} className="lumo-pill-dark lumo-btn-interactive">🔬 Deep Research</button>
<button type="button" onClick={() => openStudioTool("council", true)} className="lumo-pill-dark lumo-btn-interactive">⚖️ AI Council</button>
<button type="button" onClick={() => openStudioTool("vision_debug", true)} className="lumo-pill-dark lumo-btn-interactive">👁️ Vision Debug</button>
<button type="button" onClick={() => openStudioTool("data_analyst", true)} className="lumo-pill-dark lumo-btn-interactive">📊 Data Analyst</button>
<button
type="button"
onClick={() => {
setPlusOpen(false);
setToolsDrawerOpen(true);
}}
className="lumo-pill-dark lumo-btn-interactive"
>
✨ All 20 Tools
</button>
</div>
</div>
)}
​{/* TWO-ROW FLOATING COMPOSER CARD WITH FOCUS AURA /}
<form
className="lumo-composer-shell"
onSubmit={(e) => {
e.preventDefault();
void executeSmartSend();
}}
style={{
display: "flex",
flexDirection: "column",
gap: 8,
padding: "10px 12px 10px 14px",
borderRadius: 26,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
boxShadow: "var(--lumo-shadow-md)",
}}
>
{/ Top Attachment Thumbnails + Active / Auto-Detected Tool Chip Row */}
{(attachments.length > 0 || pinnedToolMeta || liveAutoIntent) && (
<div style={{ display: "flex", alignItems: "center", gap: 8, overflowX: "auto", paddingBottom: 2 }}>
{attachments.map((att) =>
att.type === "image" && att.dataUrl ? (
<div
key={att.id}
className="lumo-anim-chip"
style={{
position: "relative",
width: 68,
height: 52,
borderRadius: 12,
overflow: "hidden",
border: "1px solid var(--lumo-border-subtle)",
flexShrink: 0,
}}
>
<img src={att.dataUrl} alt={att.name} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
<button
type="button"
aria-label={Remove ${att.name}}
onClick={() => setAttachments((p) => p.filter((x) => x.id !== att.id))}
style={chipDismissCircle}
>
✕
</button>
</div>
) : (
<div key={att.id} className="lumo-anim-chip" style={composerChipPill}>
<span>📄 {att.name.slice(0, 18)}</span>
<button
type="button"
onClick={() => setAttachments((p) => p.filter((x) => x.id !== att.id))}
style={inlineChipCloseBtn}
>
✕
</button>
</div>
)
)}
​{pinnedToolMeta && (
<div className="lumo-anim-chip" style={composerChipPill}>
<button
type="button"
onClick={() => setActiveStudioTool(pinnedToolMeta.id)}
style={{
background: "none",
border: "none",
color: "var(--lumo-text-primary)",
cursor: "pointer",
fontSize: 13,
fontWeight: 600,
padding: 0,
}}
>
{pinnedToolMeta.icon} {pinnedToolMeta.label}
</button>
<button
type="button"
aria-label={Remove ${pinnedToolMeta.label}}
onClick={() => setPinnedToolChip(null)}
style={inlineChipCloseBtn}
>
✕
</button>
</div>
)}
​{/* Real-Time Auto-Detected Feature Chip with Shimmer */}
{liveAutoIntent && (
<div
title={liveAutoIntent.reason}
className="lumo-anim-chip lumo-shimmer-card"
style={{
...composerChipPill,
border: "1px solid var(--lumo-primary)",
background: "var(--lumo-primary-soft)",
}}
>
<button
type="button"
onClick={() => openStudioTool(liveAutoIntent.toolId, true)}
style={{
background: "none",
border: "none",
color: "var(--lumo-text-primary)",
cursor: "pointer",
fontSize: 12.5,
fontWeight: 600,
padding: 0,
}}
>
{liveAutoIntent.icon} Auto: {liveAutoIntent.label}
</button>
<button
type="button"
aria-label="Dismiss auto feature"
onClick={() => setDismissedAutoKey(liveAutoIntent.toolId)}
style={inlineChipCloseBtn}
>
✕
</button>
</div>
)}
</div>
)}
​{/* Textarea */}
<textarea
ref={textareaRef}
id="lumo-workspace-prompt"
rows={1}
value={input}
onChange={(e) => setInput(e.target.value)}
onKeyDown={(e) => {
if (e.key === "Enter" && !e.shiftKey) {
e.preventDefault();
void executeSmartSend();
}
}}
placeholder="Ask LUMO..."
style={{
width: "100%",
border: "none",
background: "transparent",
color: "var(--lumo-text-primary)",
fontSize: 15.5,
lineHeight: 1.5,
padding: "4px 2px",
resize: "none",
outline: "none",
boxShadow: "none",
maxHeight: 150,
}}
/>
​{/* Bottom Controls Row inside Composer */}
<div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
<button
type="button"
aria-label="Attach files or tools"
className="lumo-btn-interactive"
onClick={() => setPlusOpen((o) => !o)}
style={{
...composerIconBtn,
transform: plusOpen ? "rotate(45deg)" : "rotate(0deg)",
}}
>
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
<line x1="12" y1="5" x2="12" y2="19" />
<line x1="5" y1="12" x2="19" y2="12" />
</svg>
</button>
​<div style={{ display: "flex", alignItems: "center", gap: 8 }}>
<button
type="button"
aria-label="Voice typing"
title="Voice typing"
className="lumo-btn-interactive"
onClick={() =>
voiceStage === "recording" ? finishVoiceTyping() : void startVoiceTyping()
}
style={{
...composerIconBtn,
color: voiceStage === "recording" ? "var(--lumo-danger)" : "var(--lumo-text-secondary)",
}}
>
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
<path d="M19 10v2a7 7 0 0 1-14 0v-2" />
<line x1="12" x2="12" y1="19" y2="22" />
</svg>
</button>
​{isBusy ? (
<button
type="button"
aria-label="Stop generation"
className="lumo-btn-interactive"
onClick={() => {
stopGeneration();
setPipelinePhase("idle");
}}
style={{
width: 40,
height: 40,
borderRadius: "50%",
border: "none",
background: "var(--lumo-danger)",
color: "#ffffff",
display: "inline-flex",
alignItems: "center",
justifyContent: "center",
cursor: "pointer",
flexShrink: 0,
}}
>
<svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor">
<rect width="12" height="12" x="2" y="2" rx="2" />
</svg>
</button>
) : hasTypedInput ? (
<button
type="submit"
data-testid="workspace-submit-btn"
aria-label="Send message"
className="lumo-btn-interactive lumo-anim-chip"
style={{
width: 40,
height: 40,
borderRadius: "50%",
border: "none",
background: "var(--lumo-primary)",
color: "#ffffff",
display: "inline-flex",
alignItems: "center",
justifyContent: "center",
cursor: "pointer",
flexShrink: 0,
boxShadow: "0 4px 16px var(--lumo-primary-glow)",
}}
>
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
<line x1="12" y1="19" x2="12" y2="5" />
<polyline points="5 12 12 5 19 12" />
</svg>
</button>
) : (
<button
type="button"
aria-label="Start live voice talk"
title="Live Voice Talk"
className="lumo-btn-interactive"
onClick={() => {
setVoiceTalkOpen(true);
void startLiveVoiceTurn();
}}
style={{
width: 40,
height: 40,
borderRadius: "50%",
border: "none",
background: "var(--lumo-primary)",
color: "#ffffff",
display: "inline-flex",
alignItems: "center",
justifyContent: "center",
cursor: "pointer",
flexShrink: 0,
boxShadow: "0 4px 16px var(--lumo-primary-glow)",
}}
>
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
<line x1="4" y1="10" x2="4" y2="14" />
<line x1="8" y1="7" x2="8" y2="17" />
<line x1="12" y1="4" x2="12" y2="20" />
<line x1="16" y1="7" x2="16" y2="17" />
<line x1="20" y1="10" x2="20" y2="14" />
</svg>
</button>
)}
</div>
</div>
</form>
</div>
</footer>
​{/* ==================== FULLSCREEN ANIMATED LIVE VOICE TALK OVERLAY ==================== */}
{voiceTalkOpen && (
<div
role="dialog"
aria-modal="true"
aria-label="LUMO Live Voice Talk"
className="lumo-anim-modal"
style={{
position: "fixed",
inset: 0,
zIndex: 200,
background: "var(--lumo-bg-canvas)",
display: "flex",
flexDirection: "column",
alignItems: "center",
justifyContent: "space-between",
padding: "28px 20px 40px",
}}
>
<div style={{ width: "100%", maxWidth: 460, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
<span style={{ fontWeight: 800, color: "var(--lumo-primary)" }}>✦ LUMO Live Voice</span>
<div style={{ display: "flex", gap: 8 }}>
<button
type="button"
onClick={() => {
closeVoiceTalk();
openStudioTool("voice_mode");
}}
className="lumo-pill-dark"
style={{ fontSize: 11.5 }}
>
Pro Voice Studio
</button>
<button
type="button"
onClick={closeVoiceTalk}
style={{
width: 36,
height: 36,
borderRadius: "50%",
border: "1px solid var(--lumo-border-subtle)",
background: "var(--lumo-bg-surface)",
color: "var(--lumo-text-primary)",
fontSize: 16,
cursor: "pointer",
}}
>
✕
</button>
</div>
</div>
​<div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 22, textAlign: "center", maxWidth: 360 }}>
{/* Concentric Sonar Ripples + Neural Voice Orb */}
<div style={{ position: "relative", width: 170, height: 170, display: "flex", alignItems: "center", justifyContent: "center" }}>
{(voiceOrbState === "listening" || voiceOrbState === "speaking") && (
<>
<span
style={{
position: "absolute",
inset: 10,
borderRadius: "50%",
border: 2px solid ${voiceOrbState === "listening" ? "#22c55e" : "#3b82f6"},
animation: "lumoSonarRipple 1.8s ease-out infinite",
pointerEvents: "none",
}}
/>
<span
style={{
position: "absolute",
inset: 10,
borderRadius: "50%",
border: 2px solid ${voiceOrbState === "listening" ? "#22c55e" : "#3b82f6"},
animation: "lumoSonarRipple 1.8s ease-out 0.9s infinite",
pointerEvents: "none",
}}
/>
</>
)}
<button
type="button"
onClick={() =>
voiceOrbState === "speaking"
? stopSpeaking()
: voiceOrbState === "listening"
? cleanupAudio()
: void startLiveVoiceTurn()
}
style={{
position: "relative",
zIndex: 2,
width: 148,
height: 148,
borderRadius: "50%",
border: "none",
background:
voiceOrbState === "error"
? "radial-gradient(circle, #ef4444, #991b1b)"
: voiceOrbState === "listening"
? "radial-gradient(circle at 35% 35%, #4ade80, #16a34a 65%, #14532d)"
: "radial-gradient(circle at 35% 35%, #60a5fa, #2563eb 65%, #1e3a8a)",
boxShadow: "0 0 46px var(--lumo-primary-glow)",
color: "#ffffff",
fontSize: 42,
cursor: "pointer",
transition: "transform 0.25s cubic-bezier(0.22, 1, 0.36, 1)",
transform:
voiceOrbState === "listening" || voiceOrbState === "speaking"
? "scale(1.06)"
: "scale(1)",
}}
>
{voiceOrbState === "listening"
? "🎙️"
: voiceOrbState === "speaking"
? "🔊"
: voiceOrbState === "processing"
? "✦"
: "●"}
</button>
</div>
​{/* Live Equalizer Strip */}
<div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 3, height: 34 }}>
{waveformBars.map((h, i) => (
<div
key={i}
style={{
width: 4,
height:
voiceOrbState === "listening"
? ${h}%
: voiceOrbState === "speaking"
? ${Math.max(24, 30 + Math.round(Math.abs(Math.sin(i * 0.7)) * 65))}%
: "20%",
borderRadius: 999,
background: voiceOrbState === "listening" ? "#4ade80" : "var(--lumo-primary)",
transition: "height 0.1s ease",
}}
/>
))}
</div>
​<div style={{ fontSize: 13.5, fontWeight: 700, color: "var(--lumo-primary)", textTransform: "uppercase", letterSpacing: "0.08em" }}>
{voiceOrbState}
</div>
​<p style={{ margin: 0, fontSize: 16, lineHeight: 1.55, color: "var(--lumo-text-primary)" }}>
{voiceTalkCaption}
</p>
</div>
​<div style={{ display: "flex", gap: 14 }}>
<button
type="button"
onClick={() => void startLiveVoiceTurn()}
className="lumo-btn-orange lumo-btn-interactive"
style={{ padding: "10px 22px", fontSize: 14 }}
>
🎙️ Speak
</button>
<button
type="button"
onClick={closeVoiceTalk}
className="lumo-btn-interactive"
style={{
padding: "10px 22px",
borderRadius: 9999,
border: "none",
background: "var(--lumo-danger)",
color: "#ffffff",
fontWeight: 700,
fontSize: 14,
cursor: "pointer",
}}
>
End Talk
</button>
</div>
</div>
)}
​{/* RESPONSE DETAILS MODAL */}
{detailsModalMsg && (
<div
role="dialog"
aria-modal="true"
style={{
position: "fixed",
inset: 0,
background: "var(--lumo-bg-overlay)",
backdropFilter: "blur(4px)",
display: "flex",
alignItems: "center",
justifyContent: "center",
zIndex: 170,
padding: 16,
}}
onClick={() => setDetailsModalMsg(null)}
>
<div
className="lumo-anim-modal"
onClick={(e) => e.stopPropagation()}
style={{
width: 400,
maxWidth: "100%",
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
borderRadius: 14,
padding: 20,
boxShadow: "var(--lumo-shadow-lg)",
}}
>
<h3 style={{ margin: "0 0 12px", fontSize: 17 }}>Response Details</h3>
<div style={{ fontSize: 13.5, display: "flex", flexDirection: "column", gap: 6 }}>
<div><strong>Message ID:</strong> {detailsModalMsg.id}</div>
<div><strong>Model:</strong> {detailsModalMsg.model_id || modelSlug}</div>
<div><strong>Tokens:</strong> {detailsModalMsg.token_count}</div>
<div>
<strong>Latency:</strong>{" "}
{detailsModalMsg.latency_ms ? ${detailsModalMsg.latency_ms} ms : "N/A"}
</div>
<div><strong>Time:</strong> {new Date(detailsModalMsg.created_at).toLocaleString()}</div>
</div>
<button
type="button"
onClick={() => setDetailsModalMsg(null)}
className="lumo-btn-orange"
style={{ marginTop: 16 }}
>
Close
</button>
</div>
</div>
)}
</div>
);
};
​const topIconBtn: React.CSSProperties = {
width: 36,
height: 36,
borderRadius: "50%",
border: "none",
background: "transparent",
color: "var(--lumo-text-primary)",
display: "inline-flex",
alignItems: "center",
justifyContent: "center",
cursor: "pointer",
};
​const codeHdrBtnStyle: React.CSSProperties = {
background: "rgba(255,255,255,0.08)",
color: "#e2e8f0",
border: "1px solid rgba(255,255,255,0.14)",
borderRadius: 6,
padding: "3px 9px",
fontSize: 12,
cursor: "pointer",
};
​const composerIconBtn: React.CSSProperties = {
width: 38,
height: 38,
borderRadius: "50%",
border: "none",
background: "transparent",
color: "var(--lumo-text-secondary)",
display: "inline-flex",
alignItems: "center",
justifyContent: "center",
cursor: "pointer",
flexShrink: 0,
};
​const menuActionStyle: React.CSSProperties = {
textAlign: "left",
background: "transparent",
border: "none",
borderRadius: 8,
padding: "8px 10px",
color: "var(--lumo-text-primary)",
fontSize: 13,
fontWeight: 600,
cursor: "pointer",
};
​const cleanIconActionBtn: React.CSSProperties = {
background: "transparent",
border: "none",
padding: 4,
color: "var(--lumo-text-muted)",
display: "inline-flex",
alignItems: "center",
justifyContent: "center",
cursor: "pointer",
};
​const composerChipPill: React.CSSProperties = {
display: "inline-flex",
alignItems: "center",
gap: 8,
padding: "6px 11px",
borderRadius: 999,
background: "var(--lumo-bg-elevated)",
border: "1px solid var(--lumo-border-subtle)",
fontSize: 12.5,
fontWeight: 600,
flexShrink: 0,
};
​const subtleAutoPill: React.CSSProperties = {
display: "inline-flex",
alignItems: "center",
gap: 4,
padding: "3px 9px",
borderRadius: 999,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
color: "var(--lumo-text-muted)",
fontSize: 11,
fontWeight: 600,
cursor: "pointer",
};
​const smartFollowUpPill: React.CSSProperties = {
display: "inline-flex",
alignItems: "center",
gap: 6,
padding: "7px 13px",
borderRadius: 999,
background: "var(--lumo-bg-surface)",
border: "1px solid var(--lumo-border-subtle)",
color: "var(--lumo-text-primary)",
fontSize: 12.5,
fontWeight: 600,
cursor: "pointer",
};
​const chipDismissCircle: React.CSSProperties = {
position: "absolute",
top: 4,
right: 4,
width: 18,
height: 18,
borderRadius: "50%",
border: "none",
background: "rgba(255,255,255,0.92)",
color: "#0f172a",
fontSize: 10,
fontWeight: 800,
display: "inline-flex",
alignItems: "center",
justifyContent: "center",
cursor: "pointer",
};
​const inlineChipCloseBtn: React.CSSProperties = {
width: 18,
height: 18,
borderRadius: "50%",
border: "none",
background: "rgba(255,255,255,0.88)",
color: "#0f172a",
fontSize: 10,
fontWeight: 800,
display: "inline-flex",
alignItems: "center",
justifyContent: "center",
cursor: "pointer",
};
