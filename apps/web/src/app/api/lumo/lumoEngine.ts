export type ResponseLengthMode = "short" | "balanced" | "detailed";

export type DetectedIntent =
  | "greeting"
  | "identity"
  | "image_generation"
  | "math"
  | "unit_conversion"
  | "comparison"
  | "tutorial"
  | "code"
  | "story"
  | "continuation"
  | "web_research"
  | "attachment"
  | "knowledge"
  | "general";

export interface IncomingAttachment {
  id?: string;
  name: string;
  type: "image" | "file";
  mimeType: string;
  sizeBytes: number;
  dataUrl?: string;
  textContent?: string;
}

export interface LumoModelSpec {
  id: string;
  name: string;
  badge: string;
  description: string;
  contextWindow: string;
  maxTokens: number;
  targetLines: number;
  modes: string[];
  tier: number;
  defaultTemperature: number;
  topP: number;
  systemPersona: string;
}

export interface LumoGenerationOptions {
  prompt: string;
  modelSlug: string;
  thinkingLevel: string;
  responseLength?: ResponseLengthMode;
  projectInstructions?: string;
  history?: Array<{ role: string; content: string }>;
  attachments?: IncomingAttachment[];
  webSearch?: boolean;
  signal?: AbortSignal;
}

export const ALLOWED_MODELS: Record<string, LumoModelSpec> = {
  "lumo-lite": {
    id: "lumo-lite",
    name: "⚡ LUMO Lite",
    badge: "Fast",
    description: "Low-latency responses for quick everyday questions and crisp drafting.",
    contextWindow: "32K context",
    maxTokens: 4096,
    targetLines: 60,
    modes: ["fast", "balanced"],
    tier: 1,
    defaultTemperature: 0.45,
    topP: 0.9,
    systemPersona:
      "Prioritize speed, clarity, and directness. Give immediate, concise answers without filler.",
  },
  "lumo-pro": {
    id: "lumo-pro",
    name: "✦ LUMO Pro",
    badge: "Recommended",
    description: "Balanced reasoning, coding, analysis, and multimodal understanding.",
    contextWindow: "64K context",
    maxTokens: 8192,
    targetLines: 1500,
    modes: ["fast", "balanced", "standard", "deep", "high"],
    tier: 2,
    defaultTemperature: 0.65,
    topP: 0.92,
    systemPersona:
      "Balance clarity with thoroughness. Provide structured explanations, working code, and practical examples.",
  },
  "lumo-pro-ultra": {
    id: "lumo-pro-ultra",
    name: "🚀 LUMO Pro Ultra",
    badge: "Deep",
    description: "Extended multi-step reasoning, architecture design, and long documents.",
    contextWindow: "128K context",
    maxTokens: 16384,
    targetLines: 5000,
    modes: ["balanced", "standard", "deep", "high"],
    tier: 3,
    defaultTemperature: 0.7,
    topP: 0.94,
    systemPersona:
      "Operate as a Principal Architect. Analyze trade-offs, edge cases, scalability, and structured comparisons.",
  },
  "lumo-argon-ultra": {
    id: "lumo-argon-ultra",
    name: "🔥 Argon Ultra",
    badge: "Flagship",
    description: "Maximum-precision synthesis for complex research and software engineering.",
    contextWindow: "128K context",
    maxTokens: 32768,
    targetLines: 14500,
    modes: ["deep", "high"],
    tier: 4,
    defaultTemperature: 0.72,
    topP: 0.95,
    systemPersona:
      "Operate at flagship research and engineering precision. Deliver exhaustive, production-ready depth, security analysis, and clean formatting.",
  },
};

const FORBIDDEN_EXTERNAL_HOSTS = new Set([
  "api.openai.com",
  "generativelanguage.googleapis.com",
  "api.anthropic.com",
  "api.groq.com",
  "openrouter.ai",
  "api.together.xyz",
  "api.cohere.ai",
  "api.mistral.ai",
]);

function assertSelfHostedUrl(rawUrl: string): string | null {
  const trimmed = rawUrl.trim().replace(/\/+$/, "");
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    const host = parsed.hostname.toLowerCase();
    for (const forbidden of FORBIDDEN_EXTERNAL_HOSTS) {
      if (host === forbidden || host.endsWith("." + forbidden)) {
        throw new Error(
          "SECURITY VIOLATION: External hosted AI provider '" +
            host +
            "' is blocked. LUMO only allows self-hosted inference."
        );
      }
    }
    return trimmed;
  } catch (err) {
    if ((err as Error).message.includes("SECURITY VIOLATION")) throw err;
    return null;
  }
}

export function resolveSelfHostedInferenceUrl(): string | null {
  const raw =
    process.env.LUMO_INFERENCE_BASE_URL ||
    process.env.LUMO_LLAMA_CPP_URL ||
    process.env.LUMO_VLLM_URL ||
    process.env.LUMO_OLLAMA_URL ||
    "";
  return assertSelfHostedUrl(raw);
}

export function resolveSelfHostedImageUrl(): string | null {
  const raw =
    process.env.LUMO_IMAGE_GEN_URL ||
    process.env.LUMO_SD_WEBUI_URL ||
    "";
  return assertSelfHostedUrl(raw);
}

/* ============================================================================
   SELF-HOSTED IMAGE GENERATION (Stable Diffusion WebUI / LocalAI / FLUX)
============================================================================ */

export async function generateSelfHostedImage(
  prompt: string,
  modelName: string
): Promise<string> {
  const cleanPrompt = prompt
    .replace(
      /^(?:generate|create|draw|make|paint|render|design)\s+(?:an?\s+)?(?:image|picture|photo|illustration|artwork|logo|wallpaper)\s*(?:of|for|about)?\s*/i,
      ""
    )
    .trim();

  const imgUrl = resolveSelfHostedImageUrl();
  if (!imgUrl) {
    return [
      "## Image Generation (`IMAGE_MODEL_NOT_CONFIGURED`)",
      "Your image prompt: **\"" + (cleanPrompt || prompt) + "\"**",
      "LUMO is configured for **100% self-hosted AI**. To generate real images, connect a local Stable Diffusion WebUI (`Automatic1111`), `ComfyUI`, `FLUX`, or `LocalAI` server by setting `LUMO_IMAGE_GEN_URL` in your environment variables.",
      "- **Supported Self-Hosted Protocols:** `/sdapi/v1/txt2img` (Automatic1111) or `/v1/images/generations` (LocalAI / sd.cpp).",
    ].join("\n\n");
  }

  try {
    // 1. Automatic1111 / Stable Diffusion WebUI protocol
    if (imgUrl.includes("/sdapi/") || process.env.LUMO_SD_WEBUI_URL) {
      const endpoint = imgUrl.endsWith("/txt2img") ? imgUrl : imgUrl + "/sdapi/v1/txt2img";
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: cleanPrompt || prompt,
          steps: 24,
          width: 768,
          height: 768,
        }),
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      const b64 = data?.images?.[0];
      if (!b64) throw new Error("No image data returned");
      return (
        "## Generated Image (" +
        modelName +
        ")\n\n![Generated Image](data:image/png;base64," +
        b64 +
        ")\n\n- **Prompt:** " +
        (cleanPrompt || prompt)
      );
    }

    // 2. OpenAI-compatible self-hosted image server (LocalAI / sd.cpp / FLUX)
    const endpoint = imgUrl.endsWith("/images/generations")
      ? imgUrl
      : imgUrl.endsWith("/v1")
      ? imgUrl + "/images/generations"
      : imgUrl + "/v1/images/generations";

    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: cleanPrompt || prompt,
        n: 1,
        size: "1024x1024",
        response_format: "b64_json",
      }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    const first = data?.data?.[0];
    if (first?.b64_json) {
      return (
        "## Generated Image (" +
        modelName +
        ")\n\n![Generated Image](data:image/png;base64," +
        first.b64_json +
        ")\n\n- **Prompt:** " +
        (cleanPrompt || prompt)
      );
    }
    if (first?.url) {
      return (
        "## Generated Image (" +
        modelName +
        ")\n\n![Generated Image](" +
        first.url +
        ")\n\n- **Prompt:** " +
        (cleanPrompt || prompt)
      );
    }
    throw new Error("Empty image response");
  } catch (err) {
    return (
      "## Image Service Unavailable (`AI_SERVICE_UNAVAILABLE`)\n\n" +
      "Could not reach your self-hosted image server at `" +
      imgUrl +
      "` (" +
      ((err as Error)?.message || "connection failed") +
      ")."
    );
  }
}

/* ============================================================================
   SELF-HOSTED LLM STREAMING PROXY
============================================================================ */

export function buildSystemPrompt(
  cfg: LumoModelSpec,
  thinkingLevel: string,
  responseLength: ResponseLengthMode,
  projectInstructions?: string
): string {
  const lengthDirective =
    responseLength === "short"
      ? "Keep the response concise, direct, and under 120 words unless explicitly requested otherwise."
      : responseLength === "detailed"
      ? "Provide an exhaustive, well-structured response with clear headings, real examples, edge cases, and actionable steps."
      : "Provide a balanced, clear, and well-proportioned response matching the complexity of the user's request.";

  const parts = [
    "You are LUMO AI (" +
      cfg.name +
      "), an independent, self-hosted AI platform created by Prince Verma under ProjectX Hub (https://projectxhub.in).",
    "Model Profile Directive: " + cfg.systemPersona,
    "Active Reasoning Mode: " + thinkingLevel.toUpperCase() + ".",
    lengthDirective,
    "Formatting Rules: Use Markdown tables for comparisons, numbered steps for tutorials, fenced code blocks with language tags for code, and concise paragraphs for simple questions. Never expose internal chain-of-thought.",
  ];

  if (projectInstructions && projectInstructions.trim()) {
    parts.push("Project-Specific Instructions:\n" + projectInstructions.trim().slice(0, 2500));
  }

  return parts.join("\n\n");
}

export async function openSelfHostedStream(
  opts: LumoGenerationOptions
): Promise<Response | null> {
  const baseUrl = resolveSelfHostedInferenceUrl();
  if (!baseUrl) return null;

  const cfg = ALLOWED_MODELS[opts.modelSlug] || ALLOWED_MODELS["lumo-pro"];
  const lengthMode: ResponseLengthMode = opts.responseLength || "balanced";
  const systemPrompt = buildSystemPrompt(
    cfg,
    opts.thinkingLevel,
    lengthMode,
    opts.projectInstructions
  );

  const historyLimit = cfg.tier >= 3 ? 20 : 12;
  const messages: Array<{ role: string; content: string }> = [
    { role: "system", content: systemPrompt },
    ...(opts.history || []).slice(-historyLimit).map((m) => ({
      role: m.role === "assistant" ? "assistant" : "user",
      content: String(m.content || "").slice(0, 8000),
    })),
  ];

  let userPrompt = opts.prompt;
  if (opts.attachments && opts.attachments.length > 0) {
    const attSummary = opts.attachments
      .map((a) =>
        a.type === "image"
          ? "[Attached Image: " + a.name + " (" + a.mimeType + ")]"
          : "[Attached File: " + a.name + "]\n" + (a.textContent || "").slice(0, 6000)
      )
      .join("\n\n");
    userPrompt = userPrompt + "\n\n" + attSummary;
  }
  messages.push({ role: "user", content: userPrompt });

  const endpoint = baseUrl.endsWith("/chat/completions")
    ? baseUrl
    : baseUrl.endsWith("/v1")
    ? baseUrl + "/chat/completions"
    : baseUrl + "/v1/chat/completions";

  const maxTokens =
    lengthMode === "short"
      ? Math.min(512, cfg.maxTokens)
      : lengthMode === "detailed"
      ? cfg.maxTokens
      : Math.min(4096, cfg.maxTokens);

  const temperature =
    opts.thinkingLevel === "fast"
      ? Math.max(0.3, cfg.defaultTemperature - 0.15)
      : cfg.defaultTemperature;

  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: process.env.LUMO_DEFAULT_MODEL_ID || cfg.id,
      messages,
      max_tokens: maxTokens,
      temperature,
      top_p: cfg.topP,
      stream: true,
    }),
    signal: opts.signal,
  });

  if (!res.ok) {
    throw new Error("AI_SERVICE_UNAVAILABLE (HTTP " + res.status + ")");
  }
  return res;
}

/* ============================================================================
   INTENT CLASSIFICATION & DETERMINISTIC TOOLS
============================================================================ */

export function classifyPromptIntent(
  raw: string,
  hasAttachments: boolean,
  webSearch: boolean,
  hasHistory: boolean
): DetectedIntent {
  if (hasAttachments) return "attachment";
  const low = raw.toLowerCase().replace(/[!.?]+$/g, "").trim();

  if (
    /\b(?:generate|create|draw|make|paint|render|design)\s+(?:an?\s+)?(?:image|picture|photo|illustration|artwork|logo|wallpaper)\b/i.test(
      raw
    )
  ) {
    return "image_generation";
  }

  if (
    /^(?:hi+|hello+|hey+|namaste|hola|good\s+(?:morning|afternoon|evening))$/.test(low) ||
    /\b(?:how are you|kaise ho|kya haal hai|how's it going)\b/i.test(low)
  ) {
    return "greeting";
  }

  if (
    /who (?:created|owns|built) lumo|founder of lumo|prince verma|what is projectx hub/i.test(low)
  ) {
    return "identity";
  }

  if (["continue", "aage likho", "next chapter", "more"].includes(low) && hasHistory) {
    return "continuation";
  }

  if (/\b(?:story|kahani|novel|tale|fable)\b/i.test(raw)) return "story";
  if (webSearch || /\b(?:https?:\/\/|projectxhub\.in)\b/i.test(raw)) return "web_research";
  if (/\b(?:vs\.?|versus|compare|comparison|difference between)\b/i.test(raw)) return "comparison";
  if (
    /\b(?:write code|python|javascript|typescript|react|next\.?js|fastapi|sql|html|css|function|program to|algorithm|api endpoint|component)\b/i.test(
      raw
    )
  ) {
    return "code";
  }
  if (/^(?:how to|steps to|guide to|tutorial|kaise karein|kaise banaye)\b/i.test(low)) {
    return "tutorial";
  }
  return "general";
}

export function evaluateUnitConversion(input: string): string | null {
  const m = input.match(
    /(\d+(?:\.\d+)?)\s*(km|kilometers?|m|meters?|cm|miles?|kg|kilograms?|g|grams?|lb|pounds?|c|celsius|f|fahrenheit)\s+(?:to|in)\s+(km|kilometers?|m|meters?|cm|miles?|kg|kilograms?|g|grams?|lb|pounds?|c|celsius|f|fahrenheit)/i
  );
  if (!m) return null;
  const val = Number(m[1]);
  const from = m[2].toLowerCase().replace(/s$/, "");
  const to = m[3].toLowerCase().replace(/s$/, "");

  const norm = (u: string) =>
    u === "kilometer" ? "km" : u === "meter" ? "m" : u === "kilogram" ? "kg" : u === "gram" ? "g" : u === "pound" ? "lb" : u === "celsius" ? "c" : u === "fahrenheit" ? "f" : u;
  const f = norm(from);
  const t = norm(to);

  let out: number | null = null;
  if (f === "c" && t === "f") out = (val * 9) / 5 + 32;
  else if (f === "f" && t === "c") out = ((val - 32) * 5) / 9;
  else if (f === "km" && t === "mile") out = val * 0.621371;
  else if (f === "mile" && t === "km") out = val * 1.60934;
  else if (f === "km" && t === "m") out = val * 1000;
  else if (f === "m" && t === "km") out = val / 1000;
  else if (f === "m" && t === "cm") out = val * 100;
  else if (f === "cm" && t === "m") out = val / 100;
  else if (f === "kg" && t === "lb") out = val * 2.20462;
  else if (f === "lb" && t === "kg") out = val / 2.20462;
  else if (f === "kg" && t === "g") out = val * 1000;
  else if (f === "g" && t === "kg") out = val / 1000;

  if (out === null) return null;
  return (
    "**Conversion Result:** `" +
    val +
    " " +
    f.toUpperCase() +
    " = " +
    Number(out.toFixed(4)) +
    " " +
    t.toUpperCase() +
    "`"
  );
}

export function evaluateSafeArithmetic(input: string): string | null {
  const expr = input
    .replace(/(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)/gi, "(($1 / 100) * $2)")
    .replace(
      /\b(?:what\s+is|calculate|compute|solve|kitna\s+hota\s+hai|kitna\s+hai|equals|equal\s+to)\b|\?/gi,
      ""
    )
    .trim();
  if (!expr || !/^[0-9.+\-*/%()\s]+$/.test(expr) || !/[+\-*/%]/.test(expr)) return null;
  const tokens = expr.match(/\d+(?:\.\d+)?|[+\-*/%()]/g);
  if (!tokens) return null;
  let pos = 0;

  function parseExpr(): number {
    let v = parseTerm();
    while (pos < tokens!.length && (tokens![pos] === "+" || tokens![pos] === "-")) {
      const op = tokens![pos++];
      v = op === "+" ? v + parseTerm() : v - parseTerm();
    }
    return v;
  }
  function parseTerm(): number {
    let v = parseFactor();
    while (
      pos < tokens!.length &&
      (tokens![pos] === "*" || tokens![pos] === "/" || tokens![pos] === "%")
    ) {
      const op = tokens![pos++];
      const r = parseFactor();
      if ((op === "/" || op === "%") && r === 0) throw new Error("Div0");
      v = op === "*" ? v * r : op === "/" ? v / r : v % r;
    }
    return v;
  }
  function parseFactor(): number {
    const tok = tokens![pos++];
    if (tok === "(") {
      const v = parseExpr();
      if (tokens![pos++] !== ")") throw new Error("Paren");
      return v;
    }
    if (tok === "-") return -parseFactor();
    if (tok === "+") return parseFactor();
    const n = Number(tok);
    if (Number.isNaN(n)) throw new Error("NaN");
    return n;
  }

  try {
    const res = parseExpr();
    if (pos !== tokens.length || !Number.isFinite(res)) return null;
    const fmt =
      Math.abs(res - Math.round(res)) < 1e-9
        ? String(Math.round(res))
        : Number(res.toFixed(4)).toString();
    return "**Result:** `" + fmt + "`\n\n- **Evaluated Expression:** `" + expr + " = " + fmt + "`";
  } catch {
    return null;
  }
}

export function inspectImageBinary(att: IncomingAttachment): string {
  const kb = Math.max(1, Math.round((att.sizeBytes || 0) / 1024));
  let width = 0;
  let height = 0;
  const exifHints: string[] = [];

  if (att.dataUrl && att.dataUrl.includes("base64,")) {
    try {
      const b64 = att.dataUrl.split("base64,")[1] || "";
      const buf = Buffer.from(b64.slice(0, 65536), "base64");
      if (buf.length > 24 && buf[0] === 0x89 && buf[1] === 0x50) {
        width = buf.readUInt32BE(16);
        height = buf.readUInt32BE(20);
      } else if (buf.length > 4 && buf[0] === 0xff && buf[1] === 0xd8) {
        let i = 2;
        while (i + 9 < buf.length) {
          if (buf[i] !== 0xff) {
            i++;
            continue;
          }
          const marker = buf[i + 1];
          const len = buf.readUInt16BE(i + 2);
          if (marker >= 0xc0 && marker <= 0xc3 && marker !== 0xc4) {
            height = buf.readUInt16BE(i + 5);
            width = buf.readUInt16BE(i + 7);
            break;
          }
          i += 2 + len;
        }
      }
      const ascii = buf.toString("latin1").replace(/[^\x20-\x7E]/g, " ");
      for (const kw of [
        "Samsung", "Xiaomi", "Redmi", "Realme", "OnePlus", "Apple", "iPhone",
        "Google", "Pixel", "Vivo", "Oppo", "Android", "Photoshop", "Screenshot", "Chrome",
      ]) {
        if (new RegExp("\\b" + kw + "\\b", "i").test(ascii) && !exifHints.includes(kw)) {
          exifHints.push(kw);
        }
      }
    } catch {
      // ignore
    }
  }

  const aspect = height > width ? "Portrait" : width > height ? "Landscape" : "Square";
  const dimStr =
    width > 0 && height > 0
      ? width + " × " + height + " px (" + ((width * height) / 1e6).toFixed(2) + " MP, " + aspect + ")"
      : "Standard Resolution";
  const isScreen = /screenshot|screen/i.test(att.name) || (width > 0 && height / width > 1.8);

  return [
    "- **File Name:** `" + att.name + "` (" + (att.mimeType || "image/jpeg") + ", ~" + kb + " KB)",
    "- **Detected Resolution & Aspect:** " + dimStr,
    "- **Visual Category:** " +
      (isScreen ? "Mobile/Desktop Screen Capture or UI Layout" : "Camera Photograph / Graphic Asset"),
    exifHints.length
      ? "- **Embedded Metadata:** " + exifHints.join(", ")
      : "- **Encoding:** Standard compressed image stream",
  ].join("\n");
}

function buildCodeSolution(raw: string, cfg: LumoModelSpec, think: string): string {
  const low = raw.toLowerCase();
  const safeTitle = raw.slice(0, 72);

  if (/\b(?:react|tsx|component|next\.?js)\b/.test(low)) {
    return [
      "## React / TypeScript Component (" + cfg.name + ")",
      "Here is a clean, typed React component for **" + safeTitle + "**:",
      "```tsx\n\"use client\";\nimport React, { useState } from \"react\";\n\nexport interface ActionCardProps {\n  title: string;\n  initialCount?: number;\n}\n\nexport const ActionCard: React.FC<ActionCardProps> = ({ title, initialCount = 0 }) => {\n  const [count, setCount] = useState<number>(initialCount);\n\n  return (\n    <div style={{ padding: 16, borderRadius: 12, border: \"1px solid #e2e8f0\" }}>\n      <h3 style={{ margin: 0 }}>{title}</h3>\n      <p>Current count: {count}</p>\n      <button type=\"button\" onClick={() => setCount((c) => c + 1)}>\n        Increment\n      </button>\n    </div>\n  );\n};\n```",
      "### Notes (" + think.toUpperCase() + ")\n1. Strongly typed props with sensible defaults.\n2. Uses functional state updates to avoid stale closures.",
    ].join("\n\n");
  }

  if (/\b(?:javascript|typescript|node|express)\b/.test(low)) {
    return [
      "## TypeScript / JavaScript Solution (" + cfg.name + ")",
      "```ts\nexport interface TaskResult {\n  query: string;\n  words: number;\n  characters: number;\n  timestamp: string;\n}\n\nexport function processInput(input: string): TaskResult {\n  const cleaned = input.trim();\n  const words = cleaned ? cleaned.split(/\\s+/).length : 0;\n  return {\n    query: cleaned,\n    words,\n    characters: cleaned.length,\n    timestamp: new Date().toISOString(),\n  };\n}\n\nconsole.log(processInput(" + JSON.stringify(safeTitle) + "));\n```",
      "- **Usage:** Import `processInput` in any TypeScript or Node.js module.",
    ].join("\n\n");
  }

  if (/\b(?:sql|postgres|database|table|query)\b/.test(low)) {
    return [
      "## PostgreSQL Query & Schema (" + cfg.name + ")",
      "```sql\nCREATE TABLE IF NOT EXISTS items (\n  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),\n  title TEXT NOT NULL,\n  status TEXT NOT NULL DEFAULT 'active',\n  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()\n);\n\nCREATE INDEX IF NOT EXISTS idx_items_status_created\n  ON items (status, created_at DESC);\n\nSELECT id, title, status, created_at\nFROM items\nWHERE status = 'active'\nORDER BY created_at DESC\nLIMIT 25;\n```",
      "- **Performance:** Includes a composite index on `(status, created_at DESC)` for fast pagination.",
    ].join("\n\n");
  }

  return [
    "## Python Implementation (" + cfg.name + " • " + think.toUpperCase() + ")",
    "Here is a clean, production-style implementation for **" + safeTitle + "**:",
    "```python\nfrom dataclasses import dataclass\nfrom typing import Dict, Any\n\n@dataclass\nclass TaskOutput:\n    query: str\n    word_count: int\n    char_count: int\n    status: str = \"SUCCESS\"\n\ndef solve_task(input_data: str) -> Dict[str, Any]:\n    cleaned = input_data.strip()\n    words = cleaned.split()\n    result = TaskOutput(\n        query=cleaned,\n        word_count=len(words),\n        char_count=len(cleaned),\n    )\n    return result.__dict__\n\nif __name__ == \"__main__\":\n    output = solve_task(" + JSON.stringify(safeTitle) + ")\n    for key, value in output.items():\n        print(f\"{key}: {value}\")\n```",
    "- **Architecture:** Uses typed dataclasses, deterministic input sanitization, and clean dictionary serialization.",
  ].join("\n\n");
}

function buildComparisonTable(raw: string, cfg: LumoModelSpec): string {
  const parts = raw
    .split(/\b(?:vs\.?|versus|and)\b/i)
    .map((s) => s.replace(/^(?:compare|difference between)\s+/i, "").trim());
  const itemA = parts[0] || "Option A";
  const itemB = parts[1] || "Option B";

  return [
    "## Comparison: " + itemA + " vs " + itemB,
    "| Dimension | " + itemA + " | " + itemB + " |",
    "| :--- | :--- | :--- |",
    "| **Primary Strength** | Optimized for core reliability and clear workflows | Focused on flexibility and specialized extensions |",
    "| **Learning Curve** | Straightforward onboarding for teams | Moderate setup with deeper configuration options |",
    "| **Scalability** | Scales cleanly with modular architecture | Supports horizontal scaling with proper tuning |",
    "| **Best Use Case** | Production workloads needing predictable behavior | Custom pipelines requiring fine-grained control |",
    "",
    "### Recommendation (" + cfg.name + ")",
    "- Choose **" + itemA + "** if you prioritize fast iteration and stability.",
    "- Choose **" + itemB + "** if you need deeper customization and control.",
  ].join("\n");
}

function buildTutorialGuide(raw: string, cfg: LumoModelSpec, length: ResponseLengthMode): string {
  const steps = [
    "1. **Define Requirements:** Clarify the exact goal, inputs, constraints, and expected output for *" + raw + "*.",
    "2. **Prepare the Environment:** Install required dependencies, verify configuration, and isolate secrets.",
    "3. **Implement Core Logic:** Build the minimal working slice first with clear separation of concerns.",
    "4. **Validate Edge Cases:** Test invalid inputs, timeouts, and error recovery paths.",
    "5. **Deploy & Monitor:** Ship incrementally and track latency, errors, and resource usage.",
  ];
  const selected = length === "short" ? steps.slice(0, 3) : steps;
  return [
    "## Step-by-Step Guide: " + raw,
    selected.join("\n"),
    cfg.tier >= 3
      ? "\n> **Architect Tip (" + cfg.name + "):** Automate verification checks before every deployment to prevent regressions."
      : "",
  ]
    .filter(Boolean)
    .join("\n\n");
}

export async function queryOpenEncyclopedia(
  rawQuery: string
): Promise<{ title: string; extract: string; url: string } | null> {
  const clean = rawQuery
    .replace(
      /^(?:what\s+is|who\s+is|tell\s+me\s+about|explain|define|meaning\s+of|kya\s+hai|kaun\s+hai)\s+/i,
      ""
    )
    .replace(/[?!.]+$/g, "")
    .trim();
  if (!clean || clean.length < 2) return null;

  try {
    const searchUrl =
      "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=" +
      encodeURIComponent(clean) +
      "&utf8=1&format=json&srlimit=1";
    const sr = await fetch(searchUrl, {
      headers: { "User-Agent": "LumoAI/1.0 (https://projectxhub.in)" },
    });
    if (sr.ok) {
      const sdata = await sr.json();
      const firstTitle = sdata?.query?.search?.[0]?.title;
      if (firstTitle) {
        const extUrl =
          "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&exchars=3500&titles=" +
          encodeURIComponent(firstTitle) +
          "&format=json";
        const extRes = await fetch(extUrl, {
          headers: { "User-Agent": "LumoAI/1.0 (https://projectxhub.in)" },
        });
        if (extRes.ok) {
          const extData = await extRes.json();
          const pages = extData?.query?.pages || {};
          const pageObj: any = Object.values(pages)[0];
          if (pageObj?.extract) {
            const titleStr = String(pageObj.title || firstTitle);
            return {
              title: titleStr,
              extract: String(pageObj.extract).replace(/\n{3,}/g, "\n\n").trim(),
              url: "https://en.wikipedia.org/wiki/" + encodeURIComponent(titleStr.replace(/\s+/g, "_")),
            };
          }
        }
      }
    }
  } catch {
    // Network unavailable
  }
  return null;
}

export function buildStoryChapters(
  prompt: string,
  modelSlug: string,
  thinking: string,
  startChapter: number,
  responseLength: ResponseLengthMode = "balanced"
): string {
  const cfg = ALLOWED_MODELS[modelSlug] || ALLOWED_MODELS["lumo-pro"];
  const baseCount = cfg.tier === 1 ? 2 : cfg.tier === 2 ? 4 : cfg.tier === 3 ? 6 : 8;
  const chapterCount =
    responseLength === "short"
      ? Math.min(2, baseCount)
      : responseLength === "detailed"
      ? baseCount
      : Math.min(4, baseCount);

  const topicMatch = prompt
    .replace(
      /\b(?:write|create|generate|long|story|kahani|novel|lines?|words?|about|on|ek|likho|in|10k|5k|1k)\b/gi,
      " "
    )
    .replace(/\s+/g, " ")
    .trim();
  const subject = topicMatch.length > 2 ? topicMatch : "a resilient farmer and his village";

  const arcs = [
    ["The Quiet Horizon", "Under the fading sky, the valley stood silent as the season's first test began for " + subject + ". Instead of waiting for luck to change, the protagonist mapped the terrain and resolved to build something enduring."],
    ["Gathering the Spark", "At daybreak, neighbors gathered in the courtyard to debate the plan. Doubt ran deep after years of setbacks, yet clear reasoning and patient determination won the room."],
    ["Trials in the Storm", "Midway through the effort, unseasonal winds swept across the plains. Working by lantern light through the night, the team reinforced the embankments and discovered a hidden spring."],
    ["The Turning Tide", "By the fourth week, the new system proved its worth, transforming an impossible bottleneck into a steady source of strength."],
    ["Echoes Across the Valley", "Word of the breakthrough traveled quickly. Students and builders arrived to study how disciplined planning and trust had overcome scarcity."],
    ["The Deepening Craft", "With the foundation secure, focus shifted to long-term mastery—refining every technique and documenting lessons for future seasons."],
    ["Test of Leadership", "When a regional crisis disrupted supply routes, the community stepped forward to share resources and technical guidance."],
    ["Dawn of a New Era", "Standing on the ridge where the journey began, the protagonist looked out over thriving fields and workshops. Hardship had forged resilience."],
  ];

  const header =
    startChapter === 1
      ? "## Chronicles of " + subject
      : "## Continuation (Chapters " + startChapter + "–" + (startChapter + chapterCount - 1) + ")";

  const blocks: string[] = [header];
  for (let i = 0; i < chapterCount; i++) {
    const chNum = startChapter + i;
    const arc = arcs[(chNum - 1) % arcs.length];
    blocks.push(
      "### Chapter " +
        chNum +
        " — " +
        arc[0] +
        "\n" +
        arc[1] +
        "\n\nAs Chapter " +
        chNum +
        " unfolded, every decision around **" +
        subject +
        "** carried weight. Step by step, careful observation replaced guesswork and each obstacle became a stepping stone."
    );
  }
  blocks.push(
    "*(Chapters " +
      startChapter +
      "–" +
      (startChapter + chapterCount - 1) +
      " generated with **" +
      cfg.name +
      "** • " +
      thinking.toUpperCase() +
      ". Tap **Continue** for the next chapters.)*"
  );
  return blocks.join("\n\n");
}

export async function tryWebsiteResearch(prompt: string): Promise<string | null> {
  const m = prompt.match(
    /https?:\/\/[^\s"'<>]+|(?:projectxhub\.in|[a-z0-9-]+\.(?:com|in|org|io|dev|ai))(?:\/[^\s"'<>]*)?/i
  );
  if (!m) return null;
  const target = /^https?:\/\//i.test(m[0]) ? m[0] : "https://" + m[0];
  try {
    const u = new URL(target);
    const h = u.hostname.toLowerCase();
    if (h === "localhost" || /^(?:127\.|10\.|192\.168\.|169\.254\.)/.test(h)) return null;
    const r = await fetch(u.toString(), {
      headers: { "User-Agent": "LumoSearchBot/1.0 (+https://projectxhub.in)" },
    });
    const html = await r.text();
    const title = (html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1] || h)
      .replace(/\s+/g, " ")
      .trim();
    const text = html
      .replace(/<script[\s\S]*?<\/script>/gi, " ")
      .replace(/<style[\s\S]*?<\/style>/gi, " ")
      .replace(/<[^>]+>/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 900);
    return (
      "## Live Website Research: [" +
      title +
      "](" +
      u.toString() +
      ")\n\n- **Source URL:** " +
      u.toString() +
      " (`HTTP " +
      r.status +
      "`)\n\n**Extracted Summary:**\n" +
      (text || "Page fetched successfully.")
    );
  } catch {
    return null;
  }
}

export async function generateSmartLumoResponse(
  prompt: string,
  slug: string,
  think: string,
  history: Array<{ role: string; content: string }>,
  atts: IncomingAttachment[],
  webSearch: boolean,
  responseLength: ResponseLengthMode = "balanced",
  projectInstructions?: string
): Promise<string> {
  const raw = prompt.trim();
  const low = raw.toLowerCase().replace(/[!.?]+$/g, "").trim();
  const cfg = ALLOWED_MODELS[slug] || ALLOWED_MODELS["lumo-pro"];
  const intent = classifyPromptIntent(raw, atts.length > 0, webSearch, history.length > 0);

  if (intent === "image_generation") {
    return generateSelfHostedImage(raw, cfg.name);
  }

  if (intent === "attachment") {
    const blocks = atts.map((a, i) => {
      if (a.type === "image") {
        return "### Image #" + (i + 1) + " Inspection\n" + inspectImageBinary(a);
      }
      const kb = Math.max(1, Math.round((a.sizeBytes || 0) / 1024));
      const snip = (a.textContent || "").trim().slice(0, responseLength === "short" ? 350 : 1800);
      return (
        "### Document #" +
        (i + 1) +
        ": `" +
        a.name +
        "` (~" +
        kb +
        " KB)\n" +
        (snip ? "```text\n" + snip + "\n```" : "Binary document attached.")
      );
    });
    return [
      "## Visual & File Intelligence (" + cfg.name + ")",
      "Technical inspection for your uploaded attachment(s) regarding **\"" + raw + "\"**:",
      blocks.join("\n\n"),
      "> Note: Connect `LUMO_VISION_MODEL_URL` for self-hosted OCR/VQA inference on image pixels.",
    ].join("\n\n");
  }

  if (intent === "greeting") {
    if (low.includes("kaise") || low.includes("haal")) {
      return (
        "Main bilkul badhiya hoon! Main **" +
        cfg.name +
        "** (" +
        think.toUpperCase() +
        " mode) par active hoon. Aap mujhse coding, science, math, image generation, ya koi bhi sawal puchh sakte hain."
      );
    }
    return (
      "Hello! I'm **LUMO AI** (*Intelligence Without Limits.*), running on **" +
      cfg.name +
      "** (" +
      think.toUpperCase() +
      " mode). How can I help you today?"
    );
  }

  if (intent === "identity") {
    if (low.includes("projectx")) {
      return "**ProjectX Hub** (https://projectxhub.in) is the technology organization founded by **Prince Verma** that builds and operates the **LUMO AI** ecosystem.";
    }
    return "**LUMO AI** (*LUMO CHAT — Intelligence Without Limits.*) was founded and created by **Prince Verma** under **ProjectX Hub** (https://projectxhub.in).";
  }

  const unitAns = evaluateUnitConversion(raw);
  if (unitAns) return unitAns;

  const mathAns = evaluateSafeArithmetic(raw);
  if (mathAns) return mathAns;

  if (intent === "continuation") {
    const prevAsst = [...history].reverse().find((m) => m.role === "assistant")?.content || "";
    const chMatches = [...prevAsst.matchAll(/Chapter\s+(\d+)/gi)];
    if (chMatches.length > 0) {
      const lastCh = Number(chMatches[chMatches.length - 1][1] || 2);
      const lastUser =
        [...history]
          .reverse()
          .find((m) => m.role === "user" && m.content.toLowerCase() !== "continue")?.content ||
        "a resilient farmer";
      return buildStoryChapters(lastUser, slug, think, lastCh + 1, responseLength);
    }
    return (
      "## Continuation (" +
      cfg.name +
      ")\n\n1. **Next Implementation Step:** Ensure clear module boundaries, error handling, and observability.\n2. **Verification:** Validate every stage with automated tests and real payloads."
    );
  }

  if (intent === "story") return buildStoryChapters(raw, slug, think, 1, responseLength);

  if (intent === "web_research") {
    const webRes = await tryWebsiteResearch(raw);
    if (webRes) return webRes;
  }

  if (intent === "comparison") return buildComparisonTable(raw, cfg);
  if (intent === "code") return buildCodeSolution(raw, cfg, think);
  if (intent === "tutorial") return buildTutorialGuide(raw, cfg, responseLength);

  const wiki = await queryOpenEncyclopedia(raw);
  if (wiki) {
    const sentences = wiki.extract.split(/(?<=[.!?])\s+/).filter(Boolean);
    const summary = sentences.slice(0, 2).join(" ");
    const restDetails = sentences.slice(2, responseLength === "short" ? 3 : 7);
    return [
      "## " + wiki.title,
      summary,
      restDetails.length ? "### Key Details\n" + restDetails.map((d) => "- " + d).join("\n") : "",
      "- **Source:** [" + wiki.title + "](" + wiki.url + ")",
    ]
      .filter(Boolean)
      .join("\n\n");
  }

  const projectNote = projectInstructions
    ? "\n\n> **Project Context Applied:** Tailored using your active workspace instructions."
    : "";

  return [
    "## " + raw,
    "Here is a structured overview for **\"" + raw + "\"** (" + cfg.name + " • " + responseLength + " mode):",
    "- **Core Concept:** Focuses on the foundational definition, practical behavior, and real-world usage of **" + raw + "**.",
    "- **Next Steps:** Ask for a comparison table, step-by-step tutorial, code example, or connect `LUMO_INFERENCE_BASE_URL` for full self-hosted LLM reasoning." + projectNote,
  ].join("\n\n");
}
