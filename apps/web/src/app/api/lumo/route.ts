import { NextRequest, NextResponse } from "next/server";
const S: Record<string, string> = {
  "lumo-lite": "You are LUMO Lite, a fast, friendly, accurate AI assistant. Reply naturally in the user's exact language (English, Hindi, Hinglish). Never repeat generic templates.",
  "lumo-pro": "You are LUMO Pro, an advanced AI assistant with strong analytical, coding, and multilingual capabilities. Reply clearly with examples in the user's language.",
  "lumo-pro-ultra": "You are LUMO Pro Ultra, a deep technical and creative AI architect. Provide thorough explanations and production code in the user's language.",
  "lumo-argon-ultra": "You are LUMO Argon Ultra, the flagship maximum-power System-2 reasoning AI model. Provide expert, deeply reasoned answers and complete production code in the user's language."
};
export async function POST(req: NextRequest) {
  try {
    const b = await req.json(), p = String(b.prompt || "").trim(), m = String(b.model_slug || "lumo-lite").toLowerCase(), t = String(b.thinking_level || "fast").toLowerCase();
    const h = Array.isArray(b.history) ? b.history.slice(-8) : [];
    if (!p) return NextResponse.json({ content: "Hello! 👋 How can I help you today?" });
    const sys = (S[m] || S["lumo-lite"]) + (t === "high" ? " Use deep step-by-step reasoning." : "");
    const msgs = [{ role: "system", content: sys }, ...h.map((x: any) => ({ role: x.role === "assistant" ? "assistant" : "user", content: String(x.content || "") })), { role: "user", content: p }];
    const r = await fetch("https:" + "//" + "text.pollinations.ai/openai", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: "openai", messages: msgs, temperature: 0.7 }) });
    if (r.ok) { const d = await r.json(), c = d?.choices?.[0]?.message?.content?.trim(); if (c) return NextResponse.json({ content: c }); }
    const r2 = await fetch("https:" + "//" + "text.pollinations.ai/" + encodeURIComponent(sys + "\n\nUser: " + p + "\nAssistant:"));
    if (r2.ok) { const c2 = (await r2.text()).trim(); if (c2 && !c2.startsWith("<!DOCTYPE")) return NextResponse.json({ content: c2 }); }
  } catch {}
  return NextResponse.json({ content: null }, { status: 200 });
}
