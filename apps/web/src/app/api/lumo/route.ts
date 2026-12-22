import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const OFFICIAL_MODEL_ID = "lumo-pro";
const MAX_PROMPT_CHARS = 32_000;
const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_REQUESTS = 60;

const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

function makeRequestId(): string {
  return "lumo-req-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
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

function checkRateLimit(ip: string): {
  allowed: boolean;
  retryAfterSec: number;
  remaining: number;
} {
  const now = Date.now();
  const entry = ipWindowMap.get(ip);

  if (!entry || now > entry.resetAt) {
    ipWindowMap.set(ip, { count: 1, resetAt: now + RATE_LIMIT_WINDOW_MS });
    if (ipWindowMap.size > 2000) {
      for (const [key, val] of ipWindowMap.entries()) {
        if (now > val.resetAt) ipWindowMap.delete(key);
      }
    }
    return {
      allowed: true,
      retryAfterSec: 0,
      remaining: RATE_LIMIT_MAX_REQUESTS - 1,
    };
  }

  if (entry.count >= RATE_LIMIT_MAX_REQUESTS) {
    return {
      allowed: false,
      retryAfterSec: Math.max(1, Math.ceil((entry.resetAt - now) / 1000)),
      remaining: 0,
    };
  }

  entry.count += 1;
  return {
    allowed: true,
    retryAfterSec: 0,
    remaining: Math.max(0, RATE_LIMIT_MAX_REQUESTS - entry.count),
  };
}

function buildForwardHeaders(
  req: NextRequest,
  requestId: string,
  accept: string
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

function sanitizeHistory(
  rawHistory: unknown
): Array<{ role: "system" | "user" | "assistant"; content: string }> {
  if (!Array.isArray(rawHistory)) return [];
  const out: Array<{ role: "system" | "user" | "assistant"; content: string }> = [];
  for (const item of rawHistory.slice(-16)) {
    const role =
      item?.role === "assistant"
        ? "assistant"
        : item?.role === "system"
        ? "system"
        : item?.role === "user"
        ? "user"
        : null;
    const content =
      typeof item?.content === "string" ? item.content.trim().slice(0, 12_000) : "";
    if (role && content.length > 0) {
      out.push({ role, content });
    }
  }
  return out;
}

export async function GET() {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json(
      {
        engine: "LUMO Pro First-Party Gateway",
        status_code: "INFERENCE_SERVER_UNAVAILABLE",
        available: false,
        detail:
          "INTERNAL_API_URL / NEXT_PUBLIC_API_URL is not configured. Connect the first-party LUMO FastAPI backend.",
        models: [
          {
            id: OFFICIAL_MODEL_ID,
            displayName: "LUMO Pro",
            available: false,
            availabilityStatus: "INFERENCE_SERVER_UNAVAILABLE",
            supportedCapabilities: [],
          },
        ],
      },
      { status: 503 }
    );
  }

  try {
    const res = await fetch(`${coreBackend}/api/v1/ai/status`, {
      method: "GET",
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    const data = await res.json().catch(() => null);
    if (!res.ok || !data) {
      return NextResponse.json(
        {
          engine: "LUMO Pro First-Party Gateway",
          status_code: "INFERENCE_SERVER_UNAVAILABLE",
          available: false,
          detail: `First-party LUMO backend returned HTTP ${res.status}.`,
          models: [
            {
              id: OFFICIAL_MODEL_ID,
              displayName: "LUMO Pro",
              available: false,
              availabilityStatus: "INFERENCE_SERVER_UNAVAILABLE",
              supportedCapabilities: [],
            },
          ],
        },
        { status: 503 }
      );
    }

    const st = data.status || {};
    const meta = data.metadata || {};
    const available = Boolean(st.available);
    const statusCode = String(st.status_code || "MODEL_NOT_CONFIGURED");

    return NextResponse.json(
      {
        engine: "LUMO Pro First-Party Gateway",
        status_code: statusCode,
        available,
        detail: String(st.detail || ""),
        models: [
          {
            id: OFFICIAL_MODEL_ID,
            displayName: "LUMO Pro",
            modelVersion: meta.model_version || "unloaded",
            architecture: meta.architecture || "lumo-pro-v1",
            parameterCount: meta.parameter_count ?? null,
            contextWindow: meta.context_window ?? null,
            maxGenerationLength: meta.max_generation_length ?? 256,
            tokenizerVersion: meta.tokenizer_version ?? null,
            checkpointStatus: meta.checkpoint_status || "not_loaded",
            trainingStatus: meta.training_status || "unverified",
            availabilityStatus: statusCode,
            available,
            supportedCapabilities: Array.isArray(meta.supported_capabilities)
              ? meta.supported_capabilities
              : [],
          },
        ],
      },
      { status: 200 }
    );
  } catch (err) {
    return NextResponse.json(
      {
        engine: "LUMO Pro First-Party Gateway",
        status_code: "INFERENCE_SERVER_UNAVAILABLE",
        available: false,
        detail:
          "First-party LUMO backend unreachable: " +
          ((err as Error)?.message || "network error"),
        models: [
          {
            id: OFFICIAL_MODEL_ID,
            displayName: "LUMO Pro",
            available: false,
            availabilityStatus: "INFERENCE_SERVER_UNAVAILABLE",
            supportedCapabilities: [],
          },
        ],
      },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const reqId = (req.nextUrl.searchParams.get("request_id") || "").trim();
  if (!reqId || reqId.length > 128) {
    return NextResponse.json({ detail: "Invalid request_id." }, { status: 400 });
  }
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ request_id: reqId, cancelled: false }, { status: 503 });
  }

  try {
    const upstream = await fetch(
      `${coreBackend}/api/v1/ai/cancel/${encodeURIComponent(reqId)}`,
      {
        method: "POST",
        headers: buildForwardHeaders(req, reqId, "application/json"),
      }
    );
    const data = await upstream
      .json()
      .catch(() => ({ request_id: reqId, cancelled: upstream.ok }));
    return NextResponse.json(data, { status: upstream.status });
  } catch {
    return NextResponse.json({ request_id: reqId, cancelled: false }, { status: 503 });
  }
}

export async function POST(req: NextRequest) {
  const startTime = Date.now();
  const requestId = (req.headers.get("x-correlation-id") || "").trim() || makeRequestId();
  const clientIp = getClientIp(req);

  const rate = checkRateLimit(clientIp);
  if (!rate.allowed) {
    return NextResponse.json(
      {
        status_code: "RATE_LIMIT_EXCEEDED",
        detail: `Too many requests. Retry in ${rate.retryAfterSec} seconds.`,
        request_id: requestId,
      },
      {
        status: 429,
        headers: {
          "Retry-After": String(rate.retryAfterSec),
          "X-Lumo-Request-Id": requestId,
          "X-RateLimit-Remaining": "0",
        },
      }
    );
  }

  const body = await req.json().catch(() => ({}));
  const requestedModel = String(body?.model_slug ?? body?.model ?? OFFICIAL_MODEL_ID)
    .trim()
    .toLowerCase();

  if (requestedModel && requestedModel !== "auto" && requestedModel !== OFFICIAL_MODEL_ID) {
    return NextResponse.json(
      {
        status_code: "UNSUPPORTED_MODEL",
        detail: `Only the single official self-hosted model '${OFFICIAL_MODEL_ID}' is supported.`,
        request_id: requestId,
      },
      { status: 400, headers: { "X-Lumo-Request-Id": requestId } }
    );
  }

  const prompt = String(body?.prompt ?? body?.message ?? "")
    .trim()
    .slice(0, MAX_PROMPT_CHARS);
  const rawMessages = sanitizeHistory(body?.messages ?? body?.history);

  if (!prompt && rawMessages.length === 0) {
    return NextResponse.json(
      {
        status_code: "INVALID_REQUEST",
        detail: "Provide a non-empty prompt or messages array.",
        request_id: requestId,
      },
      { status: 422, headers: { "X-Lumo-Request-Id": requestId } }
    );
  }

  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json(
      {
        status_code: "INFERENCE_SERVER_UNAVAILABLE",
        detail:
          "First-party LUMO backend is not configured (set INTERNAL_API_URL or NEXT_PUBLIC_API_URL).",
        request_id: requestId,
      },
      { status: 503, headers: { "X-Lumo-Request-Id": requestId } }
    );
  }

  const wantsStream =
    body?.stream !== false &&
    (req.headers.get("accept")?.includes("text/event-stream") || body?.stream === true);

  const systemPrompt =
    typeof body?.system_prompt === "string" && body.system_prompt.trim()
      ? body.system_prompt.trim().slice(0, 3000)
      : typeof body?.project_instructions === "string" && body.project_instructions.trim()
      ? body.project_instructions.trim().slice(0, 3000)
      : undefined;

  const backendPayload: Record<string, unknown> = {
    model_slug: OFFICIAL_MODEL_ID,
    prompt: prompt || undefined,
    messages: rawMessages.length > 0 ? rawMessages : undefined,
    system_prompt: systemPrompt,
    temperature: typeof body?.temperature === "number" ? body.temperature : undefined,
    max_tokens: typeof body?.max_tokens === "number" ? body.max_tokens : undefined,
    stream: wantsStream,
  };

  const targetEndpoint = wantsStream
    ? `${coreBackend}/api/v1/ai/stream`
    : `${coreBackend}/api/v1/ai/generate`;

  const baseHeaders: Record<string, string> = {
    "X-Lumo-Request-Id": requestId,
    "X-Lumo-Model": OFFICIAL_MODEL_ID,
    "X-RateLimit-Remaining": String(rate.remaining),
  };

  try {
    const upstream = await fetch(targetEndpoint, {
      method: "POST",
      headers: buildForwardHeaders(
        req,
        requestId,
        wantsStream ? "text/event-stream" : "application/json"
      ),
      body: JSON.stringify(backendPayload),
      signal: req.signal,
    });

    const upstreamReqId = upstream.headers.get("x-lumo-request-id") || requestId;

    if (wantsStream && upstream.ok && upstream.body) {
      return new Response(upstream.body, {
        status: 200,
        headers: {
          ...baseHeaders,
          "X-Lumo-Request-Id": upstreamReqId,
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache, no-transform",
          "X-Accel-Buffering": "no",
          Connection: "keep-alive",
        },
      });
    }

    const data = await upstream.json().catch(() => ({
      status_code: "INFERENCE_SERVER_UNAVAILABLE",
      detail: `First-party LUMO backend returned HTTP ${upstream.status}.`,
    }));

    return NextResponse.json(data, {
      status: upstream.status,
      headers: {
        ...baseHeaders,
        "X-Lumo-Request-Id": upstreamReqId,
        "X-Lumo-Latency-Ms": String(Date.now() - startTime),
      },
    });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") {
      return new Response(null, { status: 499 });
    }
    return NextResponse.json(
      {
        status_code: "INFERENCE_SERVER_UNAVAILABLE",
        detail:
          "First-party LUMO backend unreachable: " +
          ((err as Error)?.message || "network error"),
        request_id: requestId,
      },
      { status: 503, headers: baseHeaders }
    );
  }
}
