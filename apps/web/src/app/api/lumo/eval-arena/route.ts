import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_ARENA = 20;
const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

function makeRequestId(): string {
  return "lumo-ev-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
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
  if (entry.count >= RATE_LIMIT_MAX_ARENA) {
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
      { ready: false, leaderboard: [], benchmark_cases: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  try {
    const upstream = await fetch(coreBackend + "/api/v1/eval-arena/status", {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { ready: false, detail: "Eval Arena unreachable: " + ((err as Error)?.message || "network error") },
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
        detail: "Eval Arena rate limit reached. Retry in " + rate.retryAfterSec + "s.",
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
  const action = String(body?.action ?? "battle");

  try {
    if (action === "vote") {
      const upstream = await fetch(coreBackend + "/api/v1/eval-arena/vote", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId),
        body: JSON.stringify({
          model_a: body?.model_a,
          model_b: body?.model_b,
          outcome: body?.outcome,
          prompt_preview: body?.prompt_preview || "",
          blind_mode: Boolean(body?.blind_mode),
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "score") {
      const upstream = await fetch(coreBackend + "/api/v1/eval-arena/score", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId),
        body: JSON.stringify({
          candidates: Array.isArray(body?.candidates) ? body.candidates : [],
          rubric: body?.rubric || {},
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "create_case") {
      const upstream = await fetch(coreBackend + "/api/v1/eval-arena/suites", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId),
        body: JSON.stringify({
          suite: body?.suite || "custom",
          title: body?.title,
          prompt: body?.prompt,
          rubric: body?.rubric || {},
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "reset_elo") {
      const upstream = await fetch(coreBackend + "/api/v1/eval-arena/reset-elo", {
        method: "POST",
        headers: buildForwardHeaders(req, requestId),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/eval-arena/battle/stream", {
      method: "POST",
      headers: buildForwardHeaders(req, requestId, "text/event-stream"),
      body: JSON.stringify({
        prompt: String(body?.prompt || "").slice(0, 12000),
        models: Array.isArray(body?.models) ? body.models.slice(0, 4) : ["lumo-lite", "lumo-pro-ultra"],
        blind_mode: Boolean(body?.blind_mode),
        temperature: Number(body?.temperature ?? 0.45),
        rubric: body?.rubric || null,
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
      { detail: "Eval Arena failed: " + ((err as Error)?.message || "network error"), request_id: requestId },
      { status: 503 }
    );
  }
}
