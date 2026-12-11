import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const RETRY_DELAYS_MS = [1500, 3000, 5000];

function resolveCoreBackendUrl(): string | null {
  return (process.env.INTERNAL_API_URL || process.env.NEXT_PUBLIC_API_URL || "").trim().replace(/\/+$/, "") || null;
}

async function fetchWithRetry(url: string, init: RequestInit, signal?: AbortSignal): Promise<Response> {
  let lastRes: Response | null = null;
  let lastErr: unknown = null;
  for (let i = 0; i <= RETRY_DELAYS_MS.length; i++) {
    try {
      const res = await fetch(url, { ...init, signal });
      if (res.status !== 502 && res.status !== 503 && res.status !== 504) return res;
      lastRes = res;
    } catch (err) {
      if (signal?.aborted || (err as Error)?.name === "AbortError") throw err;
      lastErr = err;
    }
    if (i < RETRY_DELAYS_MS.length) await new Promise((r) => setTimeout(r, RETRY_DELAYS_MS[i]));
  }
  if (lastRes) return lastRes;
  throw lastErr || new Error("File backend unreachable");
}

export async function GET(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) return NextResponse.json({ ready: false, detail: "INTERNAL_API_URL not set." }, { status: 503 });

  const fileId = (req.nextUrl.searchParams.get("id") || "").trim();
  if (fileId) {
    try {
      const upstream = await fetchWithRetry(
        coreBackend + "/api/v1/files/" + encodeURIComponent(fileId) + "/download",
        { method: "GET" },
        req.signal
      );
      if (!upstream.ok || !upstream.body) {
        return NextResponse.json(await upstream.json().catch(() => ({ detail: "File not found." })), { status: upstream.status });
      }
      return new Response(upstream.body, {
        status: 200,
        headers: {
          "Content-Type": upstream.headers.get("content-type") || "application/octet-stream",
          "Content-Disposition": upstream.headers.get("content-disposition") || 'attachment; filename="lumo-file"',
          "Cache-Control": "no-store",
        },
      });
    } catch (err) {
      return NextResponse.json({ detail: "Download failed: " + ((err as Error)?.message || "network error") }, { status: 503 });
    }
  }

  try {
    const upstream = await fetchWithRetry(coreBackend + "/api/v1/files/status", { method: "GET", headers: { Accept: "application/json" } }, req.signal);
    return NextResponse.json(await upstream.json().catch(() => ({})), { status: upstream.status });
  } catch (err) {
    return NextResponse.json({ ready: false, detail: (err as Error)?.message || "unreachable" }, { status: 503 });
  }
}

export async function POST(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });

  const body = await req.json().catch(() => ({}));
  if (String(body?.action || "") === "compile") {
    try {
      const upstream = await fetchWithRetry(
        coreBackend + "/api/v1/files/compile",
        {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify({
            title: String(body?.title || "LUMO AI Document").slice(0, 160),
            content: String(body?.content || "").slice(0, 120000),
            format: String(body?.format || "pdf"),
            sources: Array.isArray(body?.sources) ? body.sources.slice(0, 20) : [],
          }),
        },
        req.signal
      );
      return NextResponse.json(await upstream.json().catch(() => ({})), { status: upstream.status });
    } catch (err) {
      return NextResponse.json({ detail: "Compile failed: " + ((err as Error)?.message || "network error") }, { status: 503 });
    }
  }

  const prompt = String(body?.prompt ?? "").trim().slice(0, 24000);
  if (prompt.length < 2) return NextResponse.json({ detail: "Prompt is required." }, { status: 422 });

  const headers: Record<string, string> = { "Content-Type": "application/json", Accept: "text/event-stream" };
  const cookie = req.headers.get("cookie");
  if (cookie) headers["cookie"] = cookie;
  const auth = req.headers.get("authorization");
  if (auth) headers["authorization"] = auth;

  try {
    const upstream = await fetchWithRetry(
      coreBackend + "/api/v1/files/generate/stream",
      {
        method: "POST",
        headers,
        body: JSON.stringify({
          prompt,
          format: String(body?.format || "pdf"),
          title: body?.title ? String(body.title).slice(0, 160) : null,
          use_research: typeof body?.use_research === "boolean" ? body.use_research : null,
          model_slug: String(body?.model_slug || "lumo-pro"),
          history: Array.isArray(body?.history) ? body.history.slice(-8) : [],
        }),
      },
      req.signal
    );
    if (upstream.ok && upstream.body) {
      return new Response(upstream.body, {
        status: 200,
        headers: { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", Connection: "keep-alive" },
      });
    }
    return NextResponse.json(await upstream.json().catch(() => ({})), { status: upstream.status });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") return new Response(null, { status: 499 });
    return NextResponse.json({ detail: "File generation failed: " + ((err as Error)?.message || "network error") }, { status: 503 });
  }
}
