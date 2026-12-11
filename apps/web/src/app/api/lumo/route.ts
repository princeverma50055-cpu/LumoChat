import { NextRequest, NextResponse } from "next/server";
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
export const maxDuration = 60;

const MAX_ATTACHMENTS_PER_REQUEST = 5;
const MAX_PROMPT_CHARS = 32000;
const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_REQUESTS = 45;

const ipWindowMap = new Map<string, { count: number; resetAt: number }>();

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
  if (t === "fast") return "fast";
  if (t === "deep" || t === "high") return "high";
  return "standard";
}

function sanitizeHistoryForBackend(
  rawHistory: unknown
): Array<{ role: "user" | "assistant"; content: string }> | undefined {
  if (!Array.isArray(rawHistory)) return undefined;
  const cleaned: Array<{ role: "user" | "assistant"; content: string }> = [];
  for (const item of rawHistory.slice(-20)) {
    const role = item?.role === "assistant" ? "assistant" : item?.role === "user" ? "user" : null;
    const content = typeof item?.content === "string" ? item.content.trim() : "";
    if (role && content.length > 0) {
      cleaned.push({ role, content });
    }
  }
  return cleaned.length > 0 ? cleaned : undefined;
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

async function collectSseStreamText(body: ReadableStream<Uint8Array>): Promise<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let carry = "";
  let collected = "";
  let currentEvent = "message";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      carry += decoder.decode(value, { stream: true });
      const lines = carry.split(/\r?\n/);
      carry = lines.pop() ?? "";

      for (const line of lines) {
        if (!line.trim()) {
          currentEvent = "message";
          continue;
        }
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
          continue;
        }
        if (!line.startsWith("data:")) continue;
        if (
          currentEvent === "reasoning" ||
          currentEvent === "continuation" ||
          currentEvent === "done" ||
          currentEvent === "pipeline_complete" ||
          currentEvent === "firewall" ||
          currentEvent === "memory" ||
          currentEvent === "router"
        ) {
          continue;
        }
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;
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
          // Ignore non-JSON heartbeat frames
        }
      }
    }
  } finally {
    reader.releaseLock();
  }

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
      engine: "LUMO AI Gateway v3.1 (NVIDIA Nemotron 3 Ultra 550B Backend)",
      status: securityError
        ? "SECURITY_BLOCKED"
        : ready
        ? "BACKEND_READY"
        : "MODEL_NOT_CONFIGURED",
      core_backend_configured: Boolean(coreBackendUrl),
      self_hosted_configured: Boolean(inferenceUrl),
      self_hosted_image_configured: Boolean(imageUrl),
      capabilities: {
        streaming_sse: true,
        thinking_reasoning_stream: true,
        argon_controlled_continuation: true,
        request_cancellation: Boolean(coreBackendUrl),
        multimodal_attachments: true,
        web_research: Boolean(coreBackendUrl),
        image_generation: Boolean(imageUrl),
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

  const cancelPath = auth
    ? "/api/v1/ai/cancel/" + encodeURIComponent(reqId)
    : "/api/v1/chat-pipeline/cancel/" + encodeURIComponent(reqId);

  try {
    const upstream = await fetch(coreBackend + cancelPath, {
      method: "POST",
      headers: forwardHeaders,
    });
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
  const prompt = String(b?.prompt ?? "").trim().slice(0, MAX_PROMPT_CHARS);
  const slug = normalizeModelSlug(b?.model_slug);
  const think = String(b?.thinking_level ?? "standard").toLowerCase();
  const rawLength = String(b?.response_length ?? "balanced").toLowerCase();
  const responseLength: ResponseLengthMode =
    rawLength === "short" || rawLength === "detailed" ? rawLength : "balanced";
  const projectInstructions =
    typeof b?.project_instructions === "string" && b.project_instructions.trim()
      ? b.project_instructions.trim().slice(0, 2500)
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

  const history = Array.isArray(b?.history) ? b.history.slice(-20) : [];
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
  const effectivePrompt = prompt || "Analyze attached file(s).";
  const isImageGen =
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
        const imgRes = await fetch(coreBackendForImg + "/api/v1/chat-pipeline/image", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: effectivePrompt }),
          signal: req.signal,
        });
        const imgData = await imgRes.json().catch(() => null);
        if (imgRes.ok && imgData?.markdown) {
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
        // Fallback to self-hosted image server check below
      }
    }
    const imgUrl = resolveSelfHostedImageUrl();
    if (!imgUrl) {
      return NextResponse.json(
        {
          status: "IMAGE_MODEL_NOT_CONFIGURED",
          detail:
            "IMAGE_MODEL_NOT_CONFIGURED — Backend image generator unavailable.",
          request_id: requestId,
        },
        { status: 503, headers: baseHeaders }
      );
    }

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
  }

  const coreBackend = resolveCoreBackendUrl();
  if (coreBackend) {
    const cookie = req.headers.get("cookie");
    const auth = req.headers.get("authorization");
    const csrf = req.headers.get("x-csrf-token");
    const useAuthenticatedAi = Boolean(auth);

    const forwardHeaders: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: wantsStream ? "text/event-stream" : "application/json",
      "X-Correlation-ID": requestId,
    };
    if (cookie) forwardHeaders["cookie"] = cookie;
    if (auth) forwardHeaders["authorization"] = auth;
    if (csrf) forwardHeaders["x-csrf-token"] = csrf;

    const cleanHistory = sanitizeHistoryForBackend(history);

    const targetPath = useAuthenticatedAi
      ? wantsStream
        ? "/api/v1/ai/stream"
        : "/api/v1/ai/generate"
      : "/api/v1/chat-pipeline/stream";

    const upstreamPayload = useAuthenticatedAi
      ? {
          prompt: effectivePrompt,
          model_slug: slug,
          thinking_level: backendThink,
          enable_thinking: true,
          stream: wantsStream,
          ...(cleanHistory ? { chat_history: cleanHistory } : {}),
          ...(projectInstructions ? { system_prompt: projectInstructions } : {}),
        }
      : {
          prompt: effectivePrompt.slice(0, 24000),
          history: cleanHistory || [],
          user_id: "guest-" + clientIp.slice(0, 32),
          model_slug: slug,
          thinking_level: backendThink,
          auto_route: false,
          firewall_enabled: true,
          memory_enabled: true,
        };

    try {
      let upstream: Response | null = null;
      let lastFetchErr: unknown = null;
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          upstream = await fetch(coreBackend + targetPath, {
            method: "POST",
            headers: forwardHeaders,
            body: JSON.stringify(upstreamPayload),
            signal: req.signal,
          });
          if (upstream.status !== 502 && upstream.status !== 503 && upstream.status !== 504) {
            break;
          }
        } catch (fetchErr) {
          lastFetchErr = fetchErr;
          if (req.signal?.aborted) throw fetchErr;
        }
        if (attempt === 0) {
          await new Promise((r) => setTimeout(r, 2200));
        }
      }
      if (!upstream) throw lastFetchErr || new Error("Core backend did not respond");

      const upstreamReqId = upstream.headers.get("x-lumo-request-id") || requestId;

      if (wantsStream && upstream.ok && upstream.body) {
        return new Response(upstream.body, {
          status: 200,
          headers: {
            ...baseHeaders,
            "X-Lumo-Request-Id": upstreamReqId,
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            Connection: "keep-alive",
            "X-Lumo-Inference": useAuthenticatedAi ? "core-backend" : "core-pipeline",
          },
        });
      }

      if (!wantsStream && !useAuthenticatedAi && upstream.ok && upstream.body) {
        const collected = await collectSseStreamText(upstream.body);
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
          "X-Lumo-Inference": "core-backend",
          "X-Lumo-Latency-Ms": String(latencyMs),
        },
      });
    } catch (err) {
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
            Connection: "keep-alive",
            "X-Lumo-Inference": "self-hosted",
          },
        });
      }

      const collected = await collectSseStreamText(upstream.body);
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
