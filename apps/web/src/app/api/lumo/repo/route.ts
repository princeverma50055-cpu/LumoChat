import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_REPO = 10;
const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

function makeRequestId(): string {
  return "lumo-repo-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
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
  if (entry.count >= RATE_LIMIT_MAX_REPO) {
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
    const upstream = await fetch(coreBackend + "/api/v1/repo/status", {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { ready: false, detail: "Repo Analyzer unreachable: " + ((err as Error)?.message || "network error") },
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
        detail: "Repo Analyzer rate limit reached. Retry in " + rate.retryAfterSec + "s.",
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
        detail: "Set INTERNAL_API_URL or NEXT_PUBLIC_API_URL to connect Repo Analyzer.",
        request_id: requestId,
      },
      { status: 503 }
    );
  }

  const body = await req.json().catch(() => ({}));
  const action = String(body?.action ?? "analyze");

  try {
    if (action === "search") {
      const upstream = await fetch(coreBackend + "/api/v1/repo/search", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId, "application/json"),
        body: JSON.stringify({
          repo_key: String(body?.repo_key || "").trim(),
          query: String(body?.query || "").trim(),
          top_k: Number(body?.top_k || 6),
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/repo/analyze/stream", {
      method: "POST",
      headers: buildForwardHeaders(req, requestId, "text/event-stream"),
      body: JSON.stringify({
        repo_url: String(body?.repo_url || "").trim().slice(0, 500),
        focus: body?.focus || "full",
        question: body?.question ? String(body.question).slice(0, 2000) : null,
        github_token: body?.github_token ? String(body.github_token).slice(0, 256) : null,
        model_slug: String(body?.model_slug || "lumo-pro-ultra").trim(),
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
        detail: "Repo Analyzer failed: " + ((err as Error)?.message || "network error"),
        request_id: requestId,
      },
      { status: 503 }
    );
  }
}
