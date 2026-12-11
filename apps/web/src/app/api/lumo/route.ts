import { NextRequest, NextResponse } from "next/server";
import { consumeSseStream } from "../../../lib/sse";
import {
  ALLOWED_MODELS,
  IncomingAttachment,
  ResponseLengthMode,
  generateSelfHostedImage,
  openSelfHostedStream,
  resolveSelfHostedImageUrl,
  resolveSelfHostedInferenceUrl,
} from "./lumoEngine";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
// Safe on Vercel Hobby (60s). If Vercel Pro / Fluid Compute is enabled, bump to 300.
export const maxDuration = 60;

const MAX_ATTACHMENTS_PER_REQUEST = 5;
const MAX_PROMPT_CHARS = 32000;
const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_REQUESTS = 60;
const COLD_START_RETRY_DELAYS_MS = [1500, 3000, 5000];

const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

const NON_CONTENT_EVENTS = new Set([
  "reasoning",
  "continuation",
  "done",
  "pipeline_complete",
  "pipeline_firewall",
  "pipeline_memory",
  "pipeline_routing",
  "firewall",
  "memory",
  "router",
  "sources",
  "error",
]);

function makeRequestId(): string {
  return "lumo-req-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
}

function normalizeModelSlug(raw: unknown): string {
  const s = String(raw ?? "lumo-pro").trim().toLowerCase();
  if (s === "lumo-max" || s === "argon-ultra") return "lumo-argon-ultra";
  return s || "lumo-pro";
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

function mapThinkingLevelForBackend(rawThink: string): "fast" | "standard" | "high" {
  const t = (rawThink || "").toLowerCase();
  if (t === "fast" || t === "low" || t === "instant") return "fast";
  if (t === "deep" || t === "high" || t === "max") return "high";
  return "standard";
}

function resolveMaxTokensForLength(
  modelMaxTokens: number,
  responseLength: ResponseLengthMode
): number | undefined {
  if (responseLength === "short") return Math.min(modelMaxTokens, 1024);
  if (responseLength === "balanced") return Math.min(modelMaxTokens, 4096);
  // "detailed" -> let backend use full model budget + seamless continuation
  return Math.max(modelMaxTokens, 8192);
}

function sanitizeHistoryForBackend(
  rawHistory: unknown
): Array<{ role: "user" | "assistant"; content: string }> {
  if (!Array.isArray(rawHistory)) return [];
  const cleaned: Array<{ role: "user" | "assistant"; content: string }> = [];
  for (const item of rawHistory.slice(-24)) {
    const role =
      item?.role === "assistant"
        ? "assistant"
        : item?.role === "user"
        ? "user"
        : null;
    const content =
      typeof item?.content === "string" ? item.content.trim().slice(0, 14000) : "";
    if (role && content.length > 0) {
      cleaned.push({ role, content });
    }
  }
  return cleaned;
}

function normalizeAttachmentsForBackend(rawAtts: IncomingAttachment[]): Array<Record<string, unknown>> {
  return rawAtts.slice(0, MAX_ATTACHMENTS_PER_REQUEST).map((att) => {
    const dataUrl = typeof att?.dataUrl === "string" ? att.dataUrl : "";
    const textContent =
      typeof att?.textContent === "string" ? att.textContent.slice(0, 16000) : "";
    return {
      id: att?.id || undefined,
      name: String(att?.name || "attachment").slice(0, 180),
      type: att?.type === "image" || dataUrl.startsWith("data:image/") ? "image" : "file",
      mimeType: String(att?.mimeType || ""),
      sizeBytes: Number(att?.sizeBytes || 0),
      // Dual keys for full backward/forward compatibility with FastAPI chat_pipeline
      dataUrl: dataUrl || undefined,
      data_url: dataUrl || undefined,
      textContent: textContent || undefined,
      content: textContent || undefined,
    };
  });
}

function checkRateLimit(ip: string): { allowed: boolean; retryAfterSec: number; remaining: number } {
  const now = Date.now();
  const entry = ipWindowMap.get(ip);

  if (!entry || now > entry.resetAt) {
    ipWindowMap.set(ip, { count: 1, resetAt: now + RATE_LIMIT_WINDOW_MS });
    if (ipWindowMap.size > 2000) {
      for (const [key, val] of ipWindowMap.entries()) {
        if (now > val.resetAt) ipWindowMap.delete(key);
      }
    }
    return { allowed: true, retryAfterSec: 0, remaining: RATE_LIMIT_MAX_REQUESTS - 1 };
  }

  if (entry.count >= RATE_LIMIT_MAX_REQUESTS) {
    const retryAfterSec = Math.max(1, Math.ceil((entry.resetAt - now) / 1000));
    return { allowed: false, retryAfterSec, remaining: 0 };
  }

  entry.count += 1;
  return {
    allowed: true,
    retryAfterSec: 0,
    remaining: Math.max(0, RATE_LIMIT_MAX_REQUESTS - entry.count),
  };
}

function getClientIp(req: NextRequest): string {
  const fwd = req.headers.get("x-forwarded-for");
  if (fwd) return fwd.split(",")[0].trim();
  return req.headers.get("x-real-ip") || "unknown";
}

async function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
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
      if (signal?.aborted || (err as Error)?.name === "AbortError") {
        throw err;
      }
      lastError = err;
    }

    if (attempt < COLD_START_RETRY_DELAYS_MS.length) {
      await sleepWithAbort(COLD_START_RETRY_DELAYS_MS[attempt], signal);
    }
  }

  if (lastResponse) return lastResponse;
  throw lastError || new Error("Core backend did not respond after retries");
}

async function collectSseStreamText(
  body: ReadableStream<Uint8Array>,
  signal?: AbortSignal
): Promise<string> {
  let collected = "";
  await consumeSseStream(
    body,
    ({ event, data }) => {
      if (NON_CONTENT_EVENTS.has(event)) return;
      const payload = data.trim();
      if (!payload || payload === "[DONE]") return;
      try {
        const parsed = JSON.parse(payload);
        const delta =
          parsed?.choices?.[0]?.delta?.content ??
          parsed?.delta ??
          parsed?.content ??
          "";
        if (typeof delta === "string" && delta) {
          collected += delta;
        }
      } catch {
        // Ignore non-JSON frames
      }
    },
    signal
  );
  return collected;
}

export async function GET() {
  const coreBackendUrl = resolveCoreBackendUrl();
  let inferenceUrl: string | null = null;
  let imageUrl: string | null = null;
  let securityError: string | null = null;

  try {
    inferenceUrl = resolveSelfHostedInferenceUrl();
    imageUrl = resolveSelfHostedImageUrl();
  } catch (err) {
    securityError = (err as Error).message;
  }

  const ready = Boolean(!securityError && (coreBackendUrl || inferenceUrl));

  return NextResponse.json(
    {
      engine: "LUMO AI Gateway v3.2 (Unified Pipeline + Multimodal + Auto-Continuation)",
      status: securityError
        ? "SECURITY_BLOCKED"
        : ready
        ? "BACKEND_READY"
        : "MODEL_NOT_CONFIGURED",
      core_backend_configured: Boolean(coreBackendUrl),
      self_hosted_configured: Boolean(inferenceUrl),
      self_hosted_image_configured: Boolean(imageUrl || coreBackendUrl),
      capabilities: {
        streaming_sse: true,
        thinking_reasoning_stream: true,
        argon_controlled_continuation: true,
        request_cancellation: Boolean(coreBackendUrl),
        multimodal_attachments: true,
        web_research: Boolean(coreBackendUrl),
        image_generation: Boolean(imageUrl || coreBackendUrl),
        adaptive_length: true,
        project_instructions: true,
      },
      detail:
        securityError ||
        (ready
          ? undefined
          : "Set INTERNAL_API_URL (FastAPI Core backend) or LUMO_INFERENCE_BASE_URL."),
      models: Object.values(ALLOWED_MODELS).map((m) => ({
        id: m.id,
        displayName: m.name,
        badge: m.badge,
        description: m.description,
        contextWindow: m.contextWindow,
        maxOutputTokens: m.maxTokens,
        targetLines: m.targetLines,
        allowedThinkingModes: m.modes,
        available: ready,
      })),
    },
    { status: securityError ? 403 : 200 }
  );
}

export async function DELETE(req: NextRequest) {
  const reqId = (req.nextUrl.searchParams.get("request_id") || "").trim();
  if (!reqId || reqId.length > 128) {
    return NextResponse.json({ detail: "Invalid request_id." }, { status: 400 });
  }
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ request_id: reqId, cancelled: false }, { status: 200 });
  }

  const forwardHeaders: Record<string, string> = { "Content-Type": "application/json" };
  const cookie = req.headers.get("cookie");
  if (cookie) forwardHeaders["cookie"] = cookie;
  const auth = req.headers.get("authorization");
  if (auth) forwardHeaders["authorization"] = auth;
  const csrf = req.headers.get("x-csrf-token");
  if (csrf) forwardHeaders["x-csrf-token"] = csrf;

  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/chat-pipeline/cancel/" + encodeURIComponent(reqId),
      { method: "POST", headers: forwardHeaders }
    );
    const data = await upstream.json().catch(() => ({ request_id: reqId, cancelled: upstream.ok }));
    return NextResponse.json(data, { status: upstream.status });
  } catch {
    return NextResponse.json({ request_id: reqId, cancelled: false }, { status: 200 });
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
        status: "RATE_LIMIT_EXCEEDED",
        detail: "Too many requests. Please retry in " + rate.retryAfterSec + " seconds.",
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

  const b = await req.json().catch(() => ({}));
  const prompt = String(b?.prompt ?? b?.message ?? "").trim().slice(0, MAX_PROMPT_CHARS);
  const slug = normalizeModelSlug(b?.model_slug ?? b?.model);
  const think = String(b?.thinking_level ?? "standard").toLowerCase();
  const rawLength = String(b?.response_length ?? "balanced").toLowerCase();
  const responseLength: ResponseLengthMode =
    rawLength === "short" || rawLength === "detailed" ? rawLength : "balanced";
  const projectInstructions =
    typeof b?.project_instructions === "string" && b.project_instructions.trim()
      ? b.project_instructions.trim().slice(0, 3000)
      : undefined;

  const rawAtts: IncomingAttachment[] = Array.isArray(b?.attachments) ? b.attachments : [];
  if (rawAtts.length > MAX_ATTACHMENTS_PER_REQUEST) {
    return NextResponse.json(
      {
        status: "INVALID_REQUEST",
        detail: "Maximum " + MAX_ATTACHMENTS_PER_REQUEST + " attachments allowed per message.",
        request_id: requestId,
      },
      { status: 422 }
    );
  }

  const history = Array.isArray(b?.history) ? b.history.slice(-24) : [];
  const webSearch = Boolean(b?.web_search);
  const wantsStream =
    b?.stream !== false &&
    (req.headers.get("accept")?.includes("text/event-stream") || b?.stream === true);

  if (!prompt && !rawAtts.length) {
    return NextResponse.json(
      { status: "INVALID_REQUEST", detail: "Empty prompt.", request_id: requestId },
      { status: 422 }
    );
  }

  const cfg = ALLOWED_MODELS[slug];
  if (!cfg) {
    return NextResponse.json(
      {
        status: "INVALID_MODEL",
        detail: "Unknown model '" + slug + "'.",
        request_id: requestId,
      },
      { status: 422 }
    );
  }

  const resolvedThink = cfg.modes.includes(think) ? think : cfg.modes[0];
  const backendThink = mapThinkingLevelForBackend(resolvedThink);
  const effectivePrompt = prompt || "Analyze the attached image(s) or file(s) in detail.";

  // Never intercept vision/attachment prompts as image-generation requests
  const isImageGen =
    rawAtts.length === 0 &&
    /^(?:gen[ae]r[ae]te|create|draw|make|banao|paint|render)\s+(?:an?\s+)?(?:images?|pictures?|photos?|illustrations?|logos?|wallpapers?)\b/i.test(
      effectivePrompt
    );
  const detectedIntent = isImageGen ? "image_generation" : "general";

  const baseHeaders: Record<string, string> = {
    "X-Lumo-Request-Id": requestId,
    "X-Lumo-Model": slug,
    "X-Lumo-Intent": detectedIntent,
    "X-RateLimit-Remaining": String(rate.remaining),
  };

  if (isImageGen) {
    const coreBackendForImg = resolveCoreBackendUrl();
    if (coreBackendForImg) {
      try {
        const imgRes = await fetchWithColdStartRetry(
          coreBackendForImg + "/api/v1/chat-pipeline/image",
          {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Correlation-ID": requestId },
            body: JSON.stringify({ prompt: effectivePrompt }),
          },
          req.signal
        );
        const imgData = await imgRes.json().catch(() => null);
        // Reject fake SVG placeholders when real image generation failed
        if (imgRes.ok && imgData?.markdown && imgData?.provider !== "lumo-svg-studio") {
          const latencyMs = Date.now() - startTime;
          return NextResponse.json(
            {
              content: imgData.markdown,
              model: slug,
              thinking: resolvedThink,
              response_length: responseLength,
              intent: "image_generation",
              status: "READY",
              metadata: {
                request_id: requestId,
                latency_ms: latencyMs,
                inference: imgData.provider || "nvidia-nim-flux",
              },
            },
            { headers: { ...baseHeaders, "X-Lumo-Latency-Ms": String(latencyMs) } }
          );
        }
      } catch {
        // Fall through to self-hosted image server or chat pipeline
      }
    }

    const imgUrl = resolveSelfHostedImageUrl();
    if (imgUrl) {
      try {
        const imgMarkdown = await generateSelfHostedImage(effectivePrompt, cfg.name);
        const latencyMs = Date.now() - startTime;
        return NextResponse.json(
          {
            content: imgMarkdown,
            model: slug,
            thinking: resolvedThink,
            response_length: responseLength,
            intent: detectedIntent,
            status: "READY",
            metadata: {
              request_id: requestId,
              latency_ms: latencyMs,
              inference: "self-hosted-image",
            },
          },
          { headers: { ...baseHeaders, "X-Lumo-Latency-Ms": String(latencyMs) } }
        );
      } catch {
        // Fall through cleanly to chat pipeline instead of hard 503
      }
    }
  }

  const coreBackend = resolveCoreBackendUrl();
  if (coreBackend) {
    const cookie = req.headers.get("cookie");
    const auth = req.headers.get("authorization");
    const csrf = req.headers.get("x-csrf-token");

    const forwardHeaders: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: wantsStream ? "text/event-stream" : "application/json",
      "X-Correlation-ID": requestId,
    };
    if (cookie) forwardHeaders["cookie"] = cookie;
    if (auth) forwardHeaders["authorization"] = auth;
    if (csrf) forwardHeaders["x-csrf-token"] = csrf;

    const cleanHistory = sanitizeHistoryForBackend(history);
    const normalizedAttachments = normalizeAttachmentsForBackend(rawAtts);
    const maxTokens = resolveMaxTokensForLength(cfg.maxTokens, responseLength);

    // Unified payload for BOTH guest and authenticated sessions -> always routes through chat-pipeline
    // so attachments (vision/files), web_search, project_instructions, memory, and continuation work uniformly.
    const upstreamPayload = {
      prompt: effectivePrompt.slice(0, 28000),
      history: cleanHistory,
      user_id: typeof b?.user_id === "string" && b.user_id.trim()
        ? b.user_id.trim().slice(0, 64)
        : "guest-" + clientIp.slice(0, 32),
      model_slug: slug,
      thinking_level: backendThink,
      response_length: responseLength,
      max_tokens: maxTokens,
      project_instructions: projectInstructions || null,
      auto_route: Boolean(b?.auto_route === true),
      firewall_enabled: b?.firewall_enabled !== false,
      memory_enabled: b?.memory_enabled !== false,
      attachments: normalizedAttachments,
      web_search: webSearch,
      temperature: typeof b?.temperature === "number" ? b.temperature : null,
    };

    try {
      const upstream = await fetchWithColdStartRetry(
        coreBackend + "/api/v1/chat-pipeline/stream",
        {
          method: "POST",
          headers: forwardHeaders,
          body: JSON.stringify(upstreamPayload),
        },
        req.signal
      );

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
            "X-Lumo-Inference": "core-pipeline",
          },
        });
      }

      if (!wantsStream && upstream.ok && upstream.body) {
        const collected = await collectSseStreamText(upstream.body, req.signal);
        const latencyMs = Date.now() - startTime;
        return NextResponse.json(
          {
            content: collected,
            model: slug,
            thinking: resolvedThink,
            response_length: responseLength,
            intent: detectedIntent,
            status: "READY",
            metadata: {
              request_id: upstreamReqId,
              latency_ms: latencyMs,
              inference: "core-pipeline",
            },
          },
          {
            headers: {
              ...baseHeaders,
              "X-Lumo-Request-Id": upstreamReqId,
              "X-Lumo-Inference": "core-pipeline",
              "X-Lumo-Latency-Ms": String(latencyMs),
            },
          }
        );
      }

      const data = await upstream.json().catch(() => ({}));
      const latencyMs = Date.now() - startTime;
      return NextResponse.json(data, {
        status: upstream.status,
        headers: {
          ...baseHeaders,
          "X-Lumo-Request-Id": upstreamReqId,
          "X-Lumo-Inference": "core-pipeline",
          "X-Lumo-Latency-Ms": String(latencyMs),
        },
      });
    } catch (err) {
      if ((err as Error)?.name === "AbortError") {
        return new Response(null, { status: 499 });
      }
      return NextResponse.json(
        {
          status: "AI_SERVICE_UNAVAILABLE",
          detail:
            "AI_SERVICE_UNAVAILABLE — Core backend unreachable: " +
            ((err as Error)?.message || "network error"),
          request_id: requestId,
        },
        { status: 503, headers: baseHeaders }
      );
    }
  }

  try {
    const upstream = await openSelfHostedStream({
      prompt: effectivePrompt,
      modelSlug: slug,
      thinkingLevel: resolvedThink,
      responseLength,
      projectInstructions,
      history,
      attachments: rawAtts,
      webSearch,
      signal: req.signal,
    });

    if (upstream && upstream.body) {
      if (wantsStream) {
        return new Response(upstream.body, {
          status: 200,
          headers: {
            ...baseHeaders,
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            Connection: "keep-alive",
            "X-Lumo-Inference": "self-hosted",
          },
        });
      }

      const collected = await collectSseStreamText(upstream.body, req.signal);
      const latencyMs = Date.now() - startTime;
      return NextResponse.json(
        {
          content: collected,
          model: slug,
          thinking: resolvedThink,
          response_length: responseLength,
          intent: detectedIntent,
          status: "READY",
          inference: "self-hosted",
          metadata: {
            request_id: requestId,
            latency_ms: latencyMs,
            inference: "self-hosted",
          },
        },
        {
          headers: {
            ...baseHeaders,
            "X-Lumo-Inference": "self-hosted",
            "X-Lumo-Latency-Ms": String(latencyMs),
          },
        }
      );
    }
  } catch (err) {
    const msg = (err as Error)?.message || "Self-hosted inference error";
    if (msg.includes("SECURITY VIOLATION")) {
      return NextResponse.json(
        { status: "SECURITY_BLOCKED", detail: msg, request_id: requestId },
        { status: 403, headers: baseHeaders }
      );
    }
    return NextResponse.json(
      {
        status: "AI_SERVICE_UNAVAILABLE",
        detail: "AI_SERVICE_UNAVAILABLE — " + msg,
        request_id: requestId,
      },
      { status: 503, headers: baseHeaders }
    );
  }

  return NextResponse.json(
    {
      status: "MODEL_NOT_CONFIGURED",
      detail:
        "MODEL_NOT_CONFIGURED — Set INTERNAL_API_URL (FastAPI Core backend) or LUMO_INFERENCE_BASE_URL.",
      request_id: requestId,
    },
    { status: 503, headers: baseHeaders }
  );
}
