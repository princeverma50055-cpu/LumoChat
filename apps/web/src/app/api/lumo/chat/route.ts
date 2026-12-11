import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_CHAT = 60;
const MAX_ATTACHMENTS_PER_REQUEST = 5;
const COLD_START_RETRY_DELAYS_MS = [1500, 3000, 5000];
const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

interface RawHistoryEntry {
  role?: unknown;
  content?: unknown;
}

interface RawAttachmentEntry {
  id?: unknown;
  name?: unknown;
  type?: unknown;
  mimeType?: unknown;
  sizeBytes?: unknown;
  dataUrl?: unknown;
  data_url?: unknown;
  textContent?: unknown;
  content?: unknown;
}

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

function normalizeAttachments(raw: unknown): Array<Record<string, unknown>> {
  if (!Array.isArray(raw)) return [];
  return (raw as RawAttachmentEntry[])
    .slice(0, MAX_ATTACHMENTS_PER_REQUEST)
    .map((att) => {
      const dataUrl =
        typeof att?.dataUrl === "string"
          ? att.dataUrl
          : typeof att?.data_url === "string"
          ? att.data_url
          : "";
      const textContent =
        typeof att?.textContent === "string"
          ? att.textContent.slice(0, 16000)
          : typeof att?.content === "string"
          ? att.content.slice(0, 16000)
          : "";
      return {
        id: typeof att?.id === "string" ? att.id : undefined,
        name: String(att?.name || "attachment").slice(0, 180),
        type:
          att?.type === "image" || dataUrl.startsWith("data:image/")
            ? "image"
            : "file",
        mimeType: String(att?.mimeType || ""),
        sizeBytes: Number(att?.sizeBytes || 0),
        dataUrl: dataUrl || undefined,
        data_url: dataUrl || undefined,
        textContent: textContent || undefined,
        content: textContent || undefined,
      };
    });
}

async function fetchWithColdStartRetry(
  url: string,
  init: RequestInit,
  signal?: AbortSignal
): Promise<Response> {
  let lastResponse: Response | null = null;
  let lastError: unknown = null;

  for (let attempt = 0; attempt <= COLD_START_RETRY_DELAYS_MS.length; attempt++) {
    try {
      const res = await fetch(url, { ...init, signal });
      if (res.status !== 502 && res.status !== 503 && res.status !== 504) {
        return res;
      }
      lastResponse = res;
    } catch (err) {
      if (signal?.aborted || (err as Error)?.name === "AbortError") throw err;
      lastError = err;
    }

    if (attempt < COLD_START_RETRY_DELAYS_MS.length) {
      await new Promise((r) => setTimeout(r, COLD_START_RETRY_DELAYS_MS[attempt]));
    }
  }

  if (lastResponse) return lastResponse;
  throw lastError || new Error("Core backend did not respond");
}

export async function POST(req: NextRequest) {
  const requestId = (req.headers.get("x-correlation-id") || "").trim() || makeRequestId();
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
  const attachments = normalizeAttachments(body?.attachments);
  const rawPrompt = String(body?.prompt ?? body?.message ?? "").trim().slice(0, 28000);
  const prompt = rawPrompt || (attachments.length ? "Analyze attached file(s)." : "");

  if (!prompt && !attachments.length) {
    return NextResponse.json(
      { detail: "Prompt or attachment is required.", request_id: requestId },
      { status: 422 }
    );
  }

  const history = Array.isArray(body?.history)
    ? (body.history as RawHistoryEntry[])
        .slice(-24)
        .map((m) => ({
          role: m?.role === "assistant" ? "assistant" : "user",
          content: String(m?.content || "").slice(0, 14000),
        }))
        .filter((m) => m.content.trim().length > 0)
    : [];

  const rawLength = String(body?.response_length ?? "balanced").toLowerCase();
  const responseLength =
    rawLength === "short" || rawLength === "detailed" ? rawLength : "balanced";
  const projectInstructions =
    typeof body?.project_instructions === "string" && body.project_instructions.trim()
      ? body.project_instructions.trim().slice(0, 3000)
      : null;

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
      coreBackend + "/api/v1/chat-pipeline/stream",
      {
        method: "POST",
        headers: forwardHeaders,
        body: JSON.stringify({
          prompt,
          history,
          user_id: String(body?.user_id || "default"),
          model_slug: String(body?.model_slug || "auto"),
          thinking_level: normalizeThinkingLevel(body?.thinking_level),
          response_length: responseLength,
          project_instructions: projectInstructions,
          max_tokens: typeof body?.max_tokens === "number" ? body.max_tokens : null,
          auto_route: body?.auto_route !== false,
          routing_policy: body?.routing_policy || null,
          firewall_enabled: body?.firewall_enabled !== false,
          firewall_policy: body?.firewall_policy || null,
          rehydrate_pii: body?.rehydrate_pii !== false,
          memory_enabled: body?.memory_enabled !== false,
          auto_extract_memory: body?.auto_extract_memory !== false,
          memory_top_k: Number(body?.memory_top_k || 6),
          temperature: typeof body?.temperature === "number" ? body.temperature : null,
          attachments,
          web_search: Boolean(body?.web_search),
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
          "X-Lumo-Request-Id": upstream.headers.get("x-lumo-request-id") || requestId,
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
        detail: "Unified chat stream failed: " + ((err as Error)?.message || "network error"),
        request_id: requestId,
      },
      { status: 503 }
    );
  }
}
