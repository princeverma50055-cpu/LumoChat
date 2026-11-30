import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

function resolveCoreBackendUrl(): string | null {
  const raw = (
    process.env.INTERNAL_API_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    ""
  )
    .trim()
    .replace(/\/+$/, "");
  return raw || null;
}

function buildForwardHeaders(req: NextRequest, accept = "application/json"): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: accept,
  };
  const cookie = req.headers.get("cookie");
  if (cookie) headers["cookie"] = cookie;
  const auth = req.headers.get("authorization");
  if (auth) headers["authorization"] = auth;
  const csrf = req.headers.get("x-csrf-token");
  if (csrf) headers["x-csrf-token"] = csrf;
  return headers;
}

export async function GET(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json(
      {
        ready: false,
        stt_configured: false,
        tts_configured: false,
        detail: "INTERNAL_API_URL is not configured.",
      },
      { status: 503 }
    );
  }
  try {
    const upstream = await fetch(coreBackend + "/api/v1/voice/status", {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { ready: false, detail: "Voice service unreachable: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function POST(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }

  const body = await req.json().catch(() => ({}));
  const action = String(body?.action ?? "turn");

  try {
    if (action === "transcribe") {
      const upstream = await fetch(coreBackend + "/api/v1/voice/transcribe", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          audio_base64: body?.audio_base64 || "",
          mime_type: body?.mime_type || "audio/webm",
          language: body?.language || "auto",
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "synthesize") {
      const upstream = await fetch(coreBackend + "/api/v1/voice/synthesize", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          text: body?.text || "",
          persona_id: body?.persona_id || "kabir-hinglish",
          speed: Number(body?.speed || 1.0),
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/voice/turn/stream", {
      method: "POST",
      headers: buildForwardHeaders(req, "text/event-stream"),
      body: JSON.stringify({
        transcript: String(body?.transcript || "").slice(0, 4000),
        history: Array.isArray(body?.history) ? body.history.slice(-8) : [],
        persona_id: String(body?.persona_id || "kabir-hinglish"),
        language: String(body?.language || "hinglish"),
        model_slug: String(body?.model_slug || "lumo-pro"),
        speed: Number(body?.speed || 1.0),
      }),
      signal: req.signal,
    });

    if (upstream.ok && upstream.body) {
      return new Response(upstream.body, {
        status: 200,
        headers: {
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache, no-transform",
          Connection: "keep-alive",
        },
      });
    }

    const errData = await upstream.json().catch(() => ({}));
    return NextResponse.json(errData, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Voice request failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}
