import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const RETRY_DELAYS_MS = [1500, 3000, 5000];

function resolveCoreBackendUrl(): string | null {
  return (
    (process.env.INTERNAL_API_URL || process.env.NEXT_PUBLIC_API_URL || "")
      .trim()
      .replace(/\/+$/, "") || null
  );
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
  throw lastErr || new Error("Image backend unreachable");
}

export async function GET(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) return NextResponse.json({ ready: false, detail: "INTERNAL_API_URL not set." }, { status: 503 });

  const imageId = (req.nextUrl.searchParams.get("id") || "").trim();
  if (imageId) {
    try {
      const upstream = await fetchWithRetry(
        coreBackend + "/api/v1/images/" + encodeURIComponent(imageId) + "/download",
        { method: "GET" },
        req.signal
      );
      if (!upstream.ok || !upstream.body) {
        return NextResponse.json(await upstream.json().catch(() => ({ detail: "Image not found." })), { status: upstream.status });
      }
      return new Response(upstream.body, {
        status: 200,
        headers: {
          "Content-Type": upstream.headers.get("content-type") || "image/png",
          "Content-Disposition": upstream.headers.get("content-disposition") || 'attachment; filename="lumo-image.png"',
          "Cache-Control": "no-store",
        },
      });
    } catch (err) {
      return NextResponse.json({ detail: "Image download failed: " + ((err as Error)?.message || "network error") }, { status: 503 });
    }
  }

  try {
    const upstream = await fetchWithRetry(
      coreBackend + "/api/v1/images/status",
      { method: "GET", headers: { Accept: "application/json" } },
      req.signal
    );
    return NextResponse.json(await upstream.json().catch(() => ({})), { status: upstream.status });
  } catch (err) {
    return NextResponse.json({ ready: false, detail: (err as Error)?.message || "unreachable" }, { status: 503 });
  }
}

export async function POST(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) return NextResponse.json({ detail: "INTERNAL_API_URL not set." }, { status: 503 });

  const body = await req.json().catch(() => ({}));
  const prompt = String(body?.prompt ?? "").trim().slice(0, 4000);
  if (prompt.length < 2) return NextResponse.json({ detail: "Enter an image description." }, { status: 422 });

  const headers: Record<string, string> = { "Content-Type": "application/json", Accept: "application/json" };
  const cookie = req.headers.get("cookie");
  if (cookie) headers["cookie"] = cookie;
  const auth = req.headers.get("authorization");
  if (auth) headers["authorization"] = auth;

  try {
    const upstream = await fetchWithRetry(
      coreBackend + "/api/v1/images/generate",
      {
        method: "POST",
        headers,
        body: JSON.stringify({
          prompt,
          aspect_ratio: body?.aspect_ratio ? String(body.aspect_ratio) : null,
          reference_image_data_url: typeof body?.reference_image_data_url === "string" ? body.reference_image_data_url : null,
        }),
      },
      req.signal
    );
    return NextResponse.json(await upstream.json().catch(() => ({})), { status: upstream.status });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") return new Response(null, { status: 499 });
    return NextResponse.json({ detail: "Image generation failed: " + ((err as Error)?.message || "network error") }, { status: 503 });
  }
}
