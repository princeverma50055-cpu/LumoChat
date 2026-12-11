
import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_RESEARCH = 15;
const COLD_START_RETRY_DELAYS_MS = [1500, 3000, 5000];
const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

function makeRequestId(): string {
  return "lumo-res-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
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
  if (entry.count >= RATE_LIMIT_MAX_RESEARCH) {
    return {
      allowed: false,
      retryAfterSec: Math.max(1, Math.ceil((entry.resetAt - now) / 1000)),
    };
  }
  entry.count += 1;
  return { allowed: true, retryAfterSec: 0 };
}

async function fetchWithColdStartRetry(
  url: string,
  init: RequestInit,
  signal?: AbortSignal
): Promise<Response> {
  let lastRes: Response | null = null;
  let lastErr: unknown = null;
  for (let i = 0; i <= COLD_START_RETRY_DELAYS_MS.length; i++) {
    try {
      const res = await fetch(url, { ...init, signal });
      if (res.status !== 502 && res.status !== 503 && res.status !== 504) return res;
      lastRes = res;
    } catch (err) {
      if (signal?.aborted || (err as Error)?.name === "AbortError") throw err;
      lastErr = err;
    }
    if (i < COLD_START_RETRY_DELAYS_MS.length) {
      await new Promise((r) => setTimeout(r, COLD_START_RETRY_DELAYS_MS[i]));
    }
  }
  if (lastRes) return lastRes;
  throw lastErr || new Error("Core backend unreachable");
}

export async function GET(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json(
      {
        ready: false,
        searxng_configured: false,
        llm_configured: false,
        detail: "INTERNAL_API_URL is not configured on the web gateway.",
      },
      { status: 503 }
    );
  }

  try {
    const upstream = await fetchWithColdStartRetry(
      coreBackend + "/api/v1/research/status",
      { method: "GET", headers: { Accept: "application/json" } },
      req.signal
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      {
        ready: false,
        detail: "Core backend unreachable: " + ((err as Error)?.message || "network error"),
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
        detail: "Deep Research rate limit reached. Retry in " + rate.retryAfterSec + "s.",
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
        detail: "Set INTERNAL_API_URL or NEXT_PUBLIC_API_URL to connect Deep Research.",
        request_id: requestId,
      },
      { status: 503 }
    );
  }

  const body = await req.json().catch(() => ({}));
  const query = String(body?.query ?? "").trim().slice(0, 4000);
  const rawDepth = String(body?.depth ?? "deep").toLowerCase();
  const depth =
    rawDepth === "quick" || rawDepth === "exhaustive" ? rawDepth : "deep";
  const modelSlug = String(body?.model_slug ?? "lumo-pro-ultra").trim();
  const domainFilter = Array.isArray(body?.domain_filter)
    ? body.domain_filter.map((d: unknown) => String(d).trim()).filter(Boolean).slice(0, 10)
    : undefined;

  if (query.length < 3) {
    return NextResponse.json(
      {
        status: "INVALID_REQUEST",
        detail: "Research query must be at least 3 characters.",
        request_id: requestId,
      },
      { status: 422 }
    );
  }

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
    const upstream = await fetchWithColdStartRetry(
      coreBackend + "/api/v1/research/stream",
      {
        method: "POST",
        headers: forwardHeaders,
        body: JSON.stringify({
          query,
          depth,
          model_slug: modelSlug,
          ...(domainFilter && domainFilter.length > 0 ? { domain_filter: domainFilter } : {}),
        }),
      },
      req.signal
    );

    if (upstream.ok && upstream.body) {
      return new Response(upstream.body, {
        status: 200,
        headers: {
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache, no-transform",
          "X-Accel-Buffering": "no",
          Connection: "keep-alive",
          "X-Lumo-Request-Id": requestId,
        },
      });
    }

    const errData = await upstream.json().catch(() => ({}));
    return NextResponse.json(errData, { status: upstream.status });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") {
      return new Response(null, { status: 499 });
    }
    return NextResponse.json(
      {
        status: "AI_SERVICE_UNAVAILABLE",
        detail:
          "Deep Research stream failed: " + ((err as Error)?.message || "network error"),
        request_id: requestId,
      },
      { status: 503 }
    );
  }
}
