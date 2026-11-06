import { NextRequest, NextResponse } from "next/server";

const MODEL_SYSTEM_PROMPTS: Record<string, string> = {
  "lumo-lite":
    "You are LUMO Lite, a fast, friendly, and accurate AI assistant. Reply naturally and concisely in the exact same language as the user (English, Hindi, Hinglish, etc.). Never repeat boilerplate templates. Answer questions, write stories, explain concepts, and write clean code directly.",
  "lumo-pro":
    "You are LUMO Pro, an advanced AI assistant with strong analytical, coding, and multilingual capabilities. Reply in the user's exact language with well-structured headings, clear examples, and accurate facts. Understand typos and context naturally.",
  "lumo-pro-ultra":
    "You are LUMO Pro Ultra, a deep technical and creative AI architect. Provide comprehensive, thorough explanations, production-grade code, and nuanced insights in the user's language.",
  "lumo-argon-ultra":
    "You are LUMO Argon Ultra, the flagship maximum-power System-2 reasoning AI model. Provide expert-level, deeply reasoned, exhaustive, and crystal-clear answers in the user's language. When asked for code of a specific length, write complete, real, domain-specific production code.",
};

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const prompt = String(body.prompt || "").trim();
    const modelSlug = String(body.model_slug || "lumo-lite").toLowerCase();
    const thinkingLevel = String(body.thinking_level || "fast").toLowerCase();
    const history: Array<{ role: string; content: string }> = Array.isArray(body.history)
      ? body.history.slice(-10)
      : [];

    if (!prompt) {
      return NextResponse.json({ content: "Hello! 👋 How can I help you today?" });
    }

    const baseSys = MODEL_SYSTEM_PROMPTS[modelSlug] || MODEL_SYSTEM_PROMPTS["lumo-lite"]!;
    const thinkDirective =
      thinkingLevel === "high"
        ? " Use deep step-by-step analytical reasoning and provide a thorough, comprehensive answer."
        : thinkingLevel === "standard"
        ? " Provide a balanced, clear, and well-structured response."
        : " Keep the response direct, natural, and fast.";

    const messages = [
      { role: "system", content: baseSys + thinkDirective },
      ...history.map((m) => ({
        role: m.role === "assistant" ? "assistant" : "user",
        content: String(m.content || ""),
      })),
      { role: "user", content: prompt },
    ];

    const llmEndpoint = "https:" + "//" + "text.pollinations.ai/openai";
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 18000);

    try {
      const res = await fetch(llmEndpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "openai",
          messages,
          temperature: 0.7,
        }),
        signal: controller.signal,
      });
      clearTimeout(timer);

      if (res.ok) {
        const data = await res.json();
        const reply = data?.choices?.[0]?.message?.content;
        if (reply && typeof reply === "string" && reply.trim().length > 0) {
          return NextResponse.json({
            content: reply.trim(),
            model: modelSlug,
            thinking: thinkingLevel,
          });
        }
      }
    } catch {
      clearTimeout(timer);
    }

    // Secondary GET fallback to text.pollinations.ai
    try {
      const fallbackUrl =
        "https:" +
        "//" +
        "text.pollinations.ai/" +
        encodeURIComponent(`${baseSys}\n\nUser: ${prompt}\nAssistant:`);
      const r2 = await fetch(fallbackUrl);
      if (r2.ok) {
        const txt = await r2.text();
        if (txt && txt.trim().length > 0) {
          return NextResponse.json({
            content: txt.trim(),
            model: modelSlug,
            thinking: thinkingLevel,
          });
        }
      }
    } catch {}

    return NextResponse.json({ content: "", fallback: true }, { status: 200 });
  } catch (err) {
    return NextResponse.json(
      { content: "", error: err instanceof Error ? err.message : "Error" },
      { status: 200 }
    );
  }
}
