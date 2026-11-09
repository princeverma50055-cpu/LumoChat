import { NextRequest, NextResponse } from "next/server";

const BACKEND_BASE_URL = (
  process.env.LUMO_BACKEND_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://localhost:8000"
).replace(/\/+$/, "");

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const prompt = String(body.prompt || "").trim();
    const modelSlug = String(body.model_slug || "lumo-pro").trim().toLowerCase();
    const thinkingLevel = String(body.thinking_level || "fast").trim().toLowerCase();
    const history = Array.isArray(body.history) ? body.history.slice(-12) : [];

    if (!prompt) {
      return NextResponse.json(
        { error: "Prompt is required.", status: "INVALID_REQUEST" },
        { status: 400 }
      );
    }

    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 15000);
    try {
      const upstream = await fetch(`${BACKEND_BASE_URL}/api/v1/ai/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          model_slug: modelSlug,
          thinking_level: thinkingLevel,
          chat_history: history.map((m: { role?: string; content?: string }) => ({
            role: m.role === "assistant" ? "assistant" : "user",
            content: String(m.content || ""),
          })),
        }),
        signal: ctrl.signal,
      });
      clearTimeout(timer);

      if (upstream.ok) {
        const data = await upstream.json();
        return NextResponse.json({
          content: data.content,
          metrics: data.metrics ?? null,
          status: "READY",
        });
      }

      const errData = await upstream.json().catch(() => ({}));
      return NextResponse.json(
        {
          content: null,
          status: "BLOCKED",
          error_code: "AI_SERVICE_UNAVAILABLE",
          detail:
            errData?.detail ||
            `Self-hosted inference for '${modelSlug}' returned HTTP ${upstream.status}.`,
        },
        { status: upstream.status }
      );
    } catch {
      clearTimeout(timer);
      return NextResponse.json(
        {
          content: null,
          status: "BLOCKED",
          error_code: "MODEL_NOT_CONFIGURED",
          detail:
            "Self-hosted AI inference server (llama.cpp / vLLM) is not reachable or not configured in this environment.",
        },
        { status: 503 }
      );
    }
  } catch {
    return NextResponse.json(
      { content: null, status: "ERROR", detail: "Malformed request payload." },
      { status: 400 }
    );
  }
}
