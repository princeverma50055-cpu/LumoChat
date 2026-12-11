import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_ROUTER = 30;
const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

function makeRequestId(): string {
  return "lumo-rt-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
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
  if (entry.count >= RATE_LIMIT_MAX_ROUTER) {
    return {
      allowed: false,
      retryAfterSec: Math.max(1, Math.ceil((entry.resetAt - now) / 1000)),
    };
  }
  entry.count += 1;
  return { allowed: true, retryAfterSec: 0 };
}

function buildForwardHeaders(
  req: NextRequest,
  requestId: string,
  accept = "application/json"
): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: accept,
    "X-Correlation-ID": requestId,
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
      { ready: false, detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  try {
    const upstream = await fetch(coreBackend + "/api/v1/router/status", {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      {
        ready: false,
        detail: "Hybrid Router unreachable: " + ((err as Error)?.message || "network error"),
      },
      { status: 503 }
    );
  }
}

export async function POST(req: NextRequest) {
  const requestId = makeRequestId();
  const rate = checkRateLimit(getClientIp(req));
  if (!rate.allowed) {
    return NextResponse.json(
      {
        status: "RATE_LIMIT_EXCEEDED",
        detail: "Auto-Router rate limit reached. Retry in " + rate.retryAfterSec + "s.",
        request_id: requestId,
      },
      { status: 429, headers: { "Retry-After": String(rate.retryAfterSec) } }
    );
  }

  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json(
      { detail: "INTERNAL_API_URL is not configured.", request_id: requestId },
      { status: 503 }
    );
  }

  const body = await req.json().catch(() => ({}));
  const action = String(body?.action ?? "decide");

  try {
    if (action === "policy") {
      const upstream = await fetch(coreBackend + "/api/v1/router/policy", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId),
        body: JSON.stringify({
          default_policy: body?.default_policy,
          cache_enabled: body?.cache_enabled,
          cache_threshold: body?.cache_threshold,
          cascade_escalation_threshold: body?.cascade_escalation_threshold,
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "circuit") {
      const upstream = await fetch(coreBackend + "/api/v1/router/circuit", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId),
        body: JSON.stringify({
          model_slug: body?.model_slug,
          action: body?.circuit_action || "trip",
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "clear_cache") {
      const upstream = await fetch(coreBackend + "/api/v1/router/cache/clear", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "stream") {
      const upstream = await fetch(coreBackend + "/api/v1/router/stream", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId, "text/event-stream"),
        body: JSON.stringify({
          prompt: String(body?.prompt || "").slice(0, 16000),
          policy: body?.policy || null,
          context_tokens: Number(body?.context_tokens || 0),
          has_attachments: Boolean(body?.has_attachments),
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
    }

    const upstream = await fetch(coreBackend + "/api/v1/router/decide", {
      method: "POST",
      headers: buildForwardHeaders(req, requestId),
      body: JSON.stringify({
        prompt: String(body?.prompt || "").slice(0, 16000),
        policy: body?.policy || null,
        context_tokens: Number(body?.context_tokens || 0),
        has_attachments: Boolean(body?.has_attachments),
        record_telemetry: body?.record_telemetry !== false,
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      {
        detail: "Hybrid Auto-Router failed: " + ((err as Error)?.message || "network error"),
        request_id: requestId,
      },
      { status: 503 }
    );
  }
}
