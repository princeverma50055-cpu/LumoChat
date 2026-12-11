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

function buildForwardHeaders(req: NextRequest, accept = "application/json"): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: accept,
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
      { count: 0, workspaces: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  const qs = req.nextUrl.searchParams.toString();
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/workspaces" + (qs ? "?" + qs : ""),
      { method: "GET", headers: buildForwardHeaders(req), signal: req.signal }
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Workspaces unreachable: " + ((err as Error)?.message || "network error") },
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
  const wsId = String(body?.workspace_id ?? "").trim();

  try {
    if (action === "add_doc" && wsId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/workspaces/" + encodeURIComponent(wsId) + "/documents",
        {
          method: "POST",
          headers: buildForwardHeaders(req),
          body: JSON.stringify({
            filename: body?.filename,
            content: body?.content,
            doc_type: body?.doc_type || "text",
          }),
          signal: req.signal,
        }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "search" && wsId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/workspaces/" + encodeURIComponent(wsId) + "/search",
        {
          method: "POST",
          headers: buildForwardHeaders(req),
          body: JSON.stringify({
            query: body?.query || "",
            top_k: Number(body?.top_k || 6),
          }),
          signal: req.signal,
        }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "ask" && wsId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/workspaces/" + encodeURIComponent(wsId) + "/ask/stream",
        {
          method: "POST",
          headers: buildForwardHeaders(req, "text/event-stream"),
          body: JSON.stringify({
            question: body?.question || "",
            model_slug: body?.model_slug || "lumo-pro-ultra",
            top_k: Number(body?.top_k || 6),
          }),
          signal: req.signal,
        }
      );
      if (upstream.ok && upstream.body) {
        return new Response(upstream.body, {
          status: 200,
          headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            Connection: "keep-alive",
          },
        });
      }
      const errData = await upstream.json().catch(() => ({}));
      return NextResponse.json(errData, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/workspaces", {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify({
        user_id: body?.user_id || "default",
        name: body?.name,
        description: body?.description || "",
        system_instructions: body?.system_instructions || "",
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Workspace request failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const wsId = req.nextUrl.searchParams.get("workspace_id") || "";
  const docId = req.nextUrl.searchParams.get("doc_id") || "";
  if (!wsId) {
    return NextResponse.json({ detail: "workspace_id is required." }, { status: 422 });
  }

  const target = docId
    ? coreBackend +
      "/api/v1/workspaces/" +
      encodeURIComponent(wsId) +
      "/documents/" +
      encodeURIComponent(docId)
    : coreBackend + "/api/v1/workspaces/" + encodeURIComponent(wsId);

  try {
    const upstream = await fetch(target, {
      method: "DELETE",
      headers: buildForwardHeaders(req),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Delete failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}
