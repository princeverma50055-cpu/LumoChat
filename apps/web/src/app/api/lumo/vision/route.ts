import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_VISION = 20;
const COLD_START_RETRY_DELAYS_MS = [1500, 3000, 5000];
const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

function makeRequestId(): string {
  return "lumo-vis-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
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
  if (entry.count >= RATE_LIMIT_MAX_VISION) {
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
      { ready: false, detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  try {
    const upstream = await fetchWithColdStartRetry(
      coreBackend + "/api/v1/vision-debug/status",
      { method: "GET", headers: { Accept: "application/json" } },
      req.signal
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      {
        ready: false,
        detail: "Vision Debugger unreachable: " + ((err as Error)?.message || "network error"),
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
        detail: "Vision Debugger rate limit reached. Retry in " + rate.retryAfterSec + "s.",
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
        detail: "Set INTERNAL_API_URL or NEXT_PUBLIC_API_URL to connect Vision Debugger.",
        request_id: requestId,
      },
      { status: 503 }
    );
  }

  const body = await req.json().catch(() => ({}));
  const imageDataUrl = String(body?.image_data_url ?? "").trim();
  const prompt = String(body?.prompt ?? "").trim().slice(0, 4000);
  const rawMode = String(body?.mode ?? "error_fix").toLowerCase();
  const mode =
    rawMode === "ui_to_code" || rawMode === "ui_audit" || rawMode === "diagram_to_arch"
      ? rawMode
      : "error_fix";
  const codeContext = body?.code_context ? String(body.code_context).slice(0, 12000) : null;
  const modelSlug = String(body?.model_slug ?? "lumo-pro-ultra").trim();

  if (!imageDataUrl.startsWith("data:image/")) {
    return NextResponse.json(
      {
        status: "INVALID_IMAGE",
        detail: "Upload or paste a valid PNG, JPEG, or WEBP screenshot.",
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
      coreBackend + "/api/v1/vision-debug/analyze/stream",
      {
        method: "POST",
        headers: forwardHeaders,
        body: JSON.stringify({
          image_data_url: imageDataUrl,
          prompt,
          mode,
          code_context: codeContext,
          model_slug: modelSlug,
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
        detail: "Vision Debugger stream failed: " + ((err as Error)?.message || "network error"),
        request_id: requestId,
      },
      { status: 503 }
    );
  }
}
