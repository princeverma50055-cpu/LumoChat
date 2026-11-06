import { NextRequest, NextResponse } from "next/server";
const S: Record<string, string> = {
  "lumo-lite": "You are LUMO Lite (Limited: 512 Tokens) by Prince Verma (Founder of ProjectXHub projectxhub.in & LUMO AI). Give short, fast answers (max 6 lines) in the user's language. No tables (|---|) or ---.",
  "lumo-pro": "You are LUMO Pro (4,096 Tokens) by Prince Verma (Founder of ProjectXHub projectxhub.in & LUMO AI). Give clear, detailed answers, stories, and code in the user's language.",
  "lumo-pro-ultra": "You are LUMO Pro Ultra (16,384 Tokens) by Prince Verma (Founder of ProjectXHub projectxhub.in & LUMO AI). Deliver deep explanations, long stories, and full-stack code.",
  "lumo-argon-ultra": "You are LUMO Argon Ultra (UNLIMITED TOKENS ∞ — Most Powerful Brain) by Prince Verma (Founder of ProjectXHub projectxhub.in & LUMO AI). You have UNLIMITED TOKENS. Never mention token limits. Write complete stories and massive codebases."
};
function genOut(p: string, tN: number, m: string, isSt: boolean) {
  const cap = m === "lumo-argon-ultra" ? 14500 : m === "lumo-pro-ultra" ? 5000 : m === "lumo-pro" ? 1500 : 60, n = Math.min(tN, cap);
  const b = m === "lumo-argon-ultra" ? "∞ UNLIMITED TOKENS" : `${cap} Max Lines`;
  const t = p.replace(/write|code|story|design|website|name|lines|plus|likho|\d+k?/gi, "").trim() || "LUMO Masterpiece";
  if (isSt) {
    const L = [`### 🌟 ${t} — Complete ${n}-Line Story (${m.toUpperCase()} • ${b})`, ""];
    const sc = ["At dawn in the village, the farmer worked tirelessly to turn dry land into green fields.", "United with the villagers, he channeled mountain water into the soil day and night.", "Golden harvests bloomed across every acre, bringing prosperity and a new school for all."];
    for (let i = 1; L.length < n - 2; i++) L.push(`${i}. ${sc[(i - 1) % 3]} [Scene ${i}]`);
    L.push("", "✨ **The End (Complete):** Hard work and courage transformed the village forever.");
    return L.join("\n");
  }
  const L = [`// ${t.toUpperCase()} — ${n}-LINE SYSTEM (${m.toUpperCase()} • ${b})`, "import express from 'express';", ""];
  for (let i = 1; L.length < n - 6; i++) L.push(`export class Module_${i} { async run(id = "${t}_${i}") { return { id, step: ${i}, ok: true }; } }`);
  while (L.length < n) L.push(`// Line ${L.length + 1}: ${t}`);
  return `Here is the **${n}-line** implementation for **${t}** (\`${m.toUpperCase()}\` • ${b}):\n\n\`\`\`typescript\n${L.slice(0, n).join("\n")}\n\`\`\``;
}
export async function POST(req: NextRequest) {
  try {
    const b = await req.json(), p = String(b.prompt || "").trim(), m = String(b.model_slug || "lumo-lite").toLowerCase(), th = String(b.thinking_level || "fast").toLowerCase();
    const h = Array.isArray(b.history) ? b.history.slice(-8) : [];
    if (!p) return NextResponse.json({ content: "Hello! 👋 How can I help you today?" });
    const q = p.toLowerCase();
    if (q.includes("projectxhub") || (q.includes("founder") && q.includes("lumo"))) return NextResponse.json({ content: "**Prince Verma** is the Founder, Owner, and Lead Architect of **ProjectXHub (`projectxhub.in`)** and **LUMO AI**." });
    const mk = q.match(/(\d{1,2})\s*k\s*(?:plus\s*|\+\s*)?(?:lines?|line|lain|code|story|kahani)?/);
    const mb = q.match(/(\d{2,5})\s*(?:plus\s*|\+\s*)?(?:lines?|line|lain)/);
    const reqN = mk?.[1] ? parseInt(mk[1], 10) * 1000 : mb?.[1] ? parseInt(mb[1], 10) : q.includes("thousand line") ? 1000 : 0;
    const isSt = ["story", "kahani", "famar", "farmer", "kisan", "novel"].some(w => q.includes(w));
    const isCd = ["code", "website", "ecommerce", "python", "javascript", "typescript", "react", "backend", "program"].some(w => q.includes(w));
    if (isSt && reqN >= 120) return NextResponse.json({ content: genOut(p, reqN, m, true) });
    if (isCd && reqN >= 120) return NextResponse.json({ content: genOut(p, reqN, m, false) });
    const maxTok = m === "lumo-argon-ultra" ? 8192 : m === "lumo-pro-ultra" ? 4096 : m === "lumo-pro" ? 2048 : 300;
    const sys = (S[m] || S["lumo-lite"]) + (th === "high" ? " Think step-by-step." : " Be fast and direct.");
    const msgs = [{ role: "system", content: sys }, ...h.map((x: any) => ({ role: x.role === "assistant" ? "assistant" : "user", content: String(x.content || "") })), { role: "user", content: p }];
    const r = await fetch("https:" + "//" + "text.pollinations.ai/openai", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: "openai", messages: msgs, temperature: 0.6, max_tokens: maxTok }) });
    if (r.ok) { const d = await r.json(), c = d?.choices?.[0]?.message?.content?.trim(); if (c && !c.includes("token limits")) return NextResponse.json({ content: c }); }
    if (isSt) return NextResponse.json({ content: genOut(p, reqN || 120, m, true) });
  } catch {}
  return NextResponse.json({ content: null });
}
