import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_CHAT = 40;
const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

function makeRequestId(): string {
  return "lumo-chat-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
}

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

function getClientIp(req: NextRequest): string {
  const fwd = req.headers.get("x-forwarded-for");
  if (fwd) return fwd.split(",")[0].trim();
  return req.headers.get("x-real-ip") || "unknown";
}

function checkRateLimit(ip: string): { allowed: boolean; retryAfterSec: number } {
  const now = Date.now();
  const entry = ipWindowMap.get(ip);
  if (!entry || now > entry.resetAt) {
    ipWindowMap.set(ip, { count: 1, resetAt: now + RATE_LIMIT_WINDOW_MS });
    return { allowed: true, retryAfterSec: 0 };
  }
  if (entry.count >= RATE_LIMIT_MAX_CHAT) {
    return {
      allowed: false,
      retryAfterSec: Math.max(1, Math.ceil((entry.resetAt - now) / 1000)),
    };
  }
  entry.count += 1;
  return { allowed: true, retryAfterSec: 0 };
}

function normalizeThinkingLevel(raw: unknown): string | null {
  const v = String(raw ?? "").trim().toLowerCase();
  if (!v) return null;
  if (v === "fast" || v === "low" || v === "instant") return "fast";
  if (v === "high" || v === "deep" || v === "max") return "high";
  return "standard";
}

export async function POST(req: NextRequest) {
  const requestId = makeRequestId();
  const rate = checkRateLimit(getClientIp(req));
  if (!rate.allowed) {
    return NextResponse.json(
      {
        status: "RATE_LIMIT_EXCEEDED",
        detail: "Chat rate limit reached. Retry in " + rate.retryAfterSec + "s.",
        request_id: requestId,
      },
      { status: 429, headers: { "Retry-After": String(rate.retryAfterSec) } }
    );
  }

  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json(
      {
        status: "BACKEND_NOT_CONFIGURED",
        detail: "Set INTERNAL_API_URL or NEXT_PUBLIC_API_URL to connect LUMO Chat.",
        request_id: requestId,
      },
      { status: 503 }
    );
  }

  const body = await req.json().catch(() => ({}));
  const prompt = String(body?.prompt ?? body?.message ?? "").trim().slice(0, 24000);
  if (!prompt) {
    return NextResponse.json(
      { detail: "Prompt is required.", request_id: requestId },
      { status: 422 }
    );
  }

  const history = Array.isArray(body?.history)
    ? body.history
        .slice(-20)
        .map((m: any) => ({
          role: String(m?.role || "user"),
          content: String(m?.content || "").slice(0, 12000),
        }))
    : [];

  const forwardHeaders: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "text/event-stream",
    "X-Correlation-ID": requestId,
  };
  const cookie = req.headers.get("cookie");
  if (cookie) forwardHeaders["cookie"] = cookie;
  const auth = req.headers.get("authorization");
  if (auth) forwardHeaders["authorization"] = auth;
  const csrf = req.headers.get("x-csrf-token");
  if (csrf) forwardHeaders["x-csrf-token"] = csrf;

  try {
    const upstream = await fetch(coreBackend + "/api/v1/chat-pipeline/stream", {
      method: "POST",
      headers: forwardHeaders,
      body: JSON.stringify({
        prompt,
        history,
        user_id: String(body?.user_id || "default"),
        model_slug: String(body?.model_slug || "auto"),
        thinking_level: normalizeThinkingLevel(body?.thinking_level),
        auto_route: body?.auto_route !== false,
        routing_policy: body?.routing_policy || null,
        firewall_enabled: body?.firewall_enabled !== false,
        firewall_policy: body?.firewall_policy || null,
        rehydrate_pii: body?.rehydrate_pii !== false,
        memory_enabled: body?.memory_enabled !== false,
        auto_extract_memory: body?.auto_extract_memory !== false,
        memory_top_k: Number(body?.memory_top_k || 6),
        temperature: typeof body?.temperature === "number" ? body.temperature : null,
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
          "X-Lumo-Request-Id": requestId,
        },
      });
    }

    const errData = await upstream.json().catch(() => ({}));
    return NextResponse.json(errData, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      {
        status: "AI_SERVICE_UNAVAILABLE",
        detail: "Unified chat stream failed: " + ((err as Error)?.message || "network error"),
        request_id: requestId,
      },
      { status: 503 }
    );
  }
}
o
