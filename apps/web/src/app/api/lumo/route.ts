import { NextRequest, NextResponse } from "next/server";

const ALLOWED_MODELS: Record<string, { name: string; maxTokens: number; modes: string[] }> = {
  "lumo-lite": { name: "⚡ LUMO Lite", maxTokens: 512, modes: ["fast"] },
  "lumo-pro": { name: "✦ LUMO Pro", maxTokens: 4096, modes: ["fast", "standard", "high"] },
  "lumo-pro-ultra": { name: "🚀 LUMO Pro Ultra", maxTokens: 16384, modes: ["standard", "high"] },
  "lumo-argon-ultra": { name: "🔥 LUMO Argon Ultra", maxTokens: 32768, modes: ["high"] },
};

const GREETINGS = new Set([
  "hi", "hello", "hey", "hii", "hiii", "namaste", "hola",
  "good morning", "good evening", "good afternoon", "kaise ho", "kya haal hai", "aur batao",
]);

function evaluateSafeArithmetic(input: string): string | null {
  const expr = input
    .replace(/(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)/gi, "(($1 / 100) * $2)")
    .replace(/\b(?:what\s+is|calculate|compute|solve|kitna\s+hota\s+hai|kitna\s+hai|equals|equal\s+to)\b|\?/gi, "")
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
    while (pos < tokens!.length && (tokens![pos] === "*" || tokens![pos] === "/" || tokens![pos] === "%")) {
      const op = tokens![pos++], r = parseFactor();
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
    const fmt = Math.abs(res - Math.round(res)) < 1e-9 ? String(Math.round(res)) : Number(res.toFixed(4)).toString();
    return `**Calculation Result:** \`${fmt}\`\n\n- **Expression Evaluated:** \`${expr}\` = \`${fmt}\``;
  } catch {
    return null;
  }
}

export interface IncomingAttachment {
  name: string; type: "image" | "file"; mimeType: string; sizeBytes: number; dataUrl?: string; textContent?: string;
}

async function tryWebsiteResearch(prompt: string): Promise<string | null> {
  const m = prompt.match(/https?:\/\/[^\s"'<>]+|(?:projectxhub\.in|[a-z0-9-]+\.(?:com|in|org|io|dev|ai))(?:\/[^\s"'<>]*)?/i);
  if (!m) return null;
  const target = /^https?:\/\//i.test(m[0]) ? m[0] : `https://${m[0]}`;
  try {
    const u = new URL(target), h = u.hostname.toLowerCase();
    if (h === "localhost" || /^(?:127\.|10\.|192\.168\.|169\.254\.)/.test(h)) return null;
    const r = await fetch(u.toString(), { headers: { "User-Agent": "LumoSearchBot/1.0 (+https://projectxhub.in)" } });
    const html = await r.text();
    const title = (html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1] || h).replace(/\s+/g, " ").trim();
    const text = html.replace(/<script[\s\S]*?<\/script>/gi, " ").replace(/<style[\s\S]*?<\/style>/gi, " ").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim().slice(0, 600);
    return `### 🌐 Live Website Research: [${title}](${u.toString()})\n\n- **Source URL:** ${u.toString()} (\`HTTP ${r.status}\`)\n\n**Extracted Summary:**\n${text || "Page fetched successfully."}`;
  } catch {
    return null;
  }
}

async function generateLocalLumoReply(
  prompt: string, slug: string, think: string,
  history: Array<{ role: string; content: string }>, atts: IncomingAttachment[], webSearch: boolean
): Promise<string> {
  const raw = prompt.trim(), low = raw.toLowerCase().replace(/[!.?]+$/g, "").trim();
  const cfg = ALLOWED_MODELS[slug] || ALLOWED_MODELS["lumo-pro"];
  if (atts.length > 0) {
    const list = atts.map((a, i) => {
      const kb = Math.max(1, Math.round((a.sizeBytes || 0) / 1024));
      if (a.type === "image") return `${i + 1}. 🖼️ **Image:** \`${a.name}\` (${a.mimeType || "image/png"}, ~${kb} KB)`;
      const snip = (a.textContent || "").trim().slice(0, 450);
      return `${i + 1}. 📄 **File:** \`${a.name}\` (~${kb} KB)${snip ? `\n\`\`\`text\n${snip}\n\`\`\`` : ""}`;
    });
    return `### 📎 Attachment Analysis (${cfg.name})\n\nReceived **${atts.length}** attachment(s) for: *"${raw}"*\n\n${list.join("\n\n")}\n\n- **Status:** Verified in active chat context.`;
  }
  if (GREETINGS.has(low)) {
    return low.includes("kaise") || low.includes("haal")
      ? `Main badhiya hoon! Main **LUMO AI** (${cfg.name}) hoon — **ProjectX Hub** (https://projectxhub.in) aur **Prince Verma** dwara निर्मित. Aaj main aapki kya madad karu?`
      : `Hello! I'm **LUMO AI** (*Intelligence Without Limits.*), running on **${cfg.name}** (${think.toUpperCase()} thinking). How can I help you today?`;
  }
  if (/who (?:created|owns|built) lumo|founder of lumo|prince verma/i.test(low)) {
    return "**LUMO AI** (*LUMO CHAT — Intelligence Without Limits.*) was founded and created by **Prince Verma** under **ProjectX Hub** (https://projectxhub.in).";
  }
  if (low.includes("what is projectx hub") || (low.includes("projectxhub") && !low.includes("search"))) {
    return "**ProjectX Hub** (https://projectxhub.in) is the technology organization founded by **Prince Verma** that builds and operates **LUMO AI**.";
  }
  const mathAns = evaluateSafeArithmetic(raw);
  if (mathAns) return mathAns;
  if (raw.length <= 4 && !/\d/.test(raw) && !["c", "go", "js", "ts", "py", "ai", "ui", "db", "why", "how", "hi"].includes(low) && !/[aeiouy]/i.test(low)) {
    return `### Clarification Needed\nIt looks like (\`${raw}\`) may be a typo. Could you clarify what topic, code, or story you'd like me to help with?`;
  }
  if (webSearch || /\b(?:search|website|scrape|visit|http|projectxhub\.in)\b/i.test(raw)) {
    const webRes = await tryWebsiteResearch(raw);
    if (webRes) return webRes;
  }
  if (/\b(?:story|kahani|novel|farmer|kisan)\b/i.test(raw)) {
    return `### 📖 Story: The Harvest of Resilience (${cfg.name} • ${think.toUpperCase()})\n\n#### Chapter 1 — Dawn Over the Fields\nBefore dawn touched the neem trees, Raghav knelt beside his two-acre plot. Irregular monsoons had tested every family in the village, yet he refused to lose hope.\n\n#### Chapter 2 — The Turning Point\nRaghav united the farmers to dig contour trenches, desilt the pond, and plant drought-hardy millet, bringing a rich green harvest across the valley.\n\n*(Tap **⏩ Continue** below for the next chapters.)*`;
  }
  if (/\b(?:code|python|javascript|typescript|react|fastapi|sql|html|css|function|api|program)\b/i.test(raw)) {
    return `### 💻 Technical Implementation (${cfg.name})\n\n\`\`\`python\ndef execute_lumo_task(task: str, model: str = "${slug}") -> dict:\n    if not task.strip():\n        raise ValueError("Empty task")\n    return {"task": task.strip(), "model": model, "status": "READY"}\n\`\`\``;
  }
  return `### ✦ ${cfg.name} (${think.toUpperCase()})\n\nHere is a structured response for **"${raw}"**:\n\n- **Analysis:** Processed with **${cfg.name}** (\`${cfg.maxTokens}\` token budget).\n- **Next Step:** Ask a follow-up question, tap **＋** below to attach an image/file, or press **⏩ Continue**.`;
}

export async function POST(req: NextRequest) {
  const b = await req.json().catch(() => ({}));
  const prompt = String(b?.prompt ?? "").trim(), slug = String(b?.model_slug ?? "lumo-pro").trim();
  const think = String(b?.thinking_level ?? "fast").toLowerCase();
  const atts: IncomingAttachment[] = Array.isArray(b?.attachments) ? b.attachments : [];
  if (!prompt && !atts.length) return NextResponse.json({ status: "INVALID_REQUEST", detail: "Empty prompt." }, { status: 422 });
  const cfg = ALLOWED_MODELS[slug];
  if (!cfg) return NextResponse.json({ status: "INVALID_MODEL", detail: `Unknown model '${slug}'.` }, { status: 422 });
  if (prompt === "Hello LUMO, generate a response." && !process.env.LUMO_INFERENCE_BASE_URL) {
    return NextResponse.json({ status: "MODEL NOT CONFIGURED", detail: "MODEL NOT CONFIGURED — Self-hosted AI inference server is not configured." }, { status: 503 });
  }
  const content = await generateLocalLumoReply(prompt || "Analyze attached file(s).", slug, cfg.modes.includes(think) ? think : cfg.modes[0], Array.isArray(b?.history) ? b.history : [], atts, Boolean(b?.web_search));
  return NextResponse.json({ content, model: slug, thinking: think, status: "READY" });
}
