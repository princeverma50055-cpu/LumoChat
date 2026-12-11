import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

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

function buildForwardHeaders(req: NextRequest): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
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
      { count: 0, items: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  const qs = req.nextUrl.searchParams.toString();
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/memory/items" + (qs ? "?" + qs : ""),
      { method: "GET", headers: buildForwardHeaders(req), signal: req.signal }
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Memory service unreachable: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function POST(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }

  const body = await req.json().catch(() => ({}));
  const action = String(body?.action ?? "create");

  try {
    if (action === "recall") {
      const upstream = await fetch(coreBackend + "/api/v1/memory/recall", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          user_id: body?.user_id || "default",
          query: body?.query || "",
          top_k: Number(body?.top_k || 6),
          category: body?.category || null,
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "extract") {
      const upstream = await fetch(coreBackend + "/api/v1/memory/extract", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          user_id: body?.user_id || "default",
          text: body?.text || "",
          model_slug: body?.model_slug || "lumo-lite",
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/memory/items", {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify({
        user_id: body?.user_id || "default",
        content: body?.content,
        category: body?.category || "fact",
        importance: Number(body?.importance ?? 0.75),
        pinned: Boolean(body?.pinned),
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Memory request failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function PATCH(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const body = await req.json().catch(() => ({}));
  const memoryId = String(body?.memory_id ?? "").trim();
  if (!memoryId) {
    return NextResponse.json({ detail: "memory_id is required." }, { status: 422 });
  }

  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/memory/items/" + encodeURIComponent(memoryId),
      {
        method: "PATCH",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          user_id: body?.user_id || "default",
          content: body?.content,
          category: body?.category,
          importance: body?.importance,
          pinned: body?.pinned,
        }),
        signal: req.signal,
      }
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Memory update failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const memoryId = req.nextUrl.searchParams.get("memory_id") || "";
  const userId = req.nextUrl.searchParams.get("user_id") || "default";
  if (!memoryId) {
    return NextResponse.json({ detail: "memory_id query param is required." }, { status: 422 });
  }

  try {
    const upstream = await fetch(
      coreBackend +
        "/api/v1/memory/items/" +
        encodeURIComponent(memoryId) +
        "?user_id=" +
        encodeURIComponent(userId),
      { method: "DELETE", headers: buildForwardHeaders(req), signal: req.signal }
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Memory delete failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}
