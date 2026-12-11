import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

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

function buildForwardHeaders(req: NextRequest): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
  };
  const cookie = req.headers.get("cookie");
  if (cookie) headers["cookie"] = cookie;
  const auth = req.headers.get("authorization");
  if (auth) headers["authorization"] = auth;
  const csrf = req.headers.get("x-csrf-token");
  if (csrf) headers["x-csrf-token"] = csrf;
  return headers;
}

export async function POST(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json(
      { detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }

  const body = await req.json().catch(() => ({}));
  const action = String(body?.action ?? "compress");
  const targetPath =
    action === "analyze" ? "/api/v1/context/analyze" : "/api/v1/context/compress";

  try {
    const upstream = await fetch(coreBackend + targetPath, {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify(
        action === "analyze"
          ? {
              messages: body?.messages || [],
              max_context_tokens: Number(body?.max_context_tokens || 8192),
              trigger_threshold: Number(body?.trigger_threshold || 0.72),
            }
          : {
              messages: body?.messages || [],
              strategy: body?.strategy || "balanced",
              keep_recent_turns: Number(body?.keep_recent_turns || 4),
              model_slug: body?.model_slug || "lumo-lite",
              prefer_llm: body?.prefer_llm !== false,
            }
      ),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      {
        detail:
          "Context Compression service unreachable: " +
          ((err as Error)?.message || "network error"),
      },
      { status: 503 }
    );
  }
}
