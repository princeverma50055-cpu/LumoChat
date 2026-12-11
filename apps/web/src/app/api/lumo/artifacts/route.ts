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
      { artifacts: [], templates: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  const artifactId = req.nextUrl.searchParams.get("artifact_id") || "";
  const userId = req.nextUrl.searchParams.get("user_id") || "";
  const target = artifactId
    ? coreBackend + "/api/v1/artifacts/" + encodeURIComponent(artifactId)
    : coreBackend + "/api/v1/artifacts" + (userId ? "?user_id=" + encodeURIComponent(userId) : "");

  try {
    const upstream = await fetch(target, {
      method: "GET",
      headers: buildForwardHeaders(req),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Artifacts Canvas unreachable: " + ((err as Error)?.message || "network error") },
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
    if (action === "generate") {
      const upstream = await fetch(coreBackend + "/api/v1/artifacts/generate/stream", {
        method: "POST",
        headers: buildForwardHeaders(req, "text/event-stream"),
        body: JSON.stringify({
          prompt: body?.prompt || "",
          artifact_type: body?.artifact_type || "html",
          existing_code: body?.existing_code || null,
          model_slug: body?.model_slug || "lumo-pro-ultra",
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
          },
        });
      }
      const errData = await upstream.json().catch(() => ({}));
      return NextResponse.json(errData, { status: upstream.status });
    }

    if (action === "restore" && body?.artifact_id) {
      const upstream = await fetch(
        coreBackend + "/api/v1/artifacts/" + encodeURIComponent(String(body.artifact_id)) + "/restore",
        {
          method: "POST",
          headers: buildForwardHeaders(req),
          body: JSON.stringify({ version: Number(body?.version || 1) }),
          signal: req.signal,
        }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/artifacts", {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify({
        user_id: body?.user_id || "default",
        title: body?.title || "Untitled Artifact",
        artifact_type: body?.artifact_type || "html",
        code: body?.code || "",
        note: body?.note || "Initial version",
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Artifacts request failed: " + ((err as Error)?.message || "network error") },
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
  const artifactId = String(body?.artifact_id ?? "").trim();
  if (!artifactId) {
    return NextResponse.json({ detail: "artifact_id is required." }, { status: 422 });
  }
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/artifacts/" + encodeURIComponent(artifactId),
      {
        method: "PATCH",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          code: body?.code || "",
          title: body?.title || null,
          note: body?.note || "Updated in Canvas",
        }),
        signal: req.signal,
      }
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Artifact update failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const artifactId = req.nextUrl.searchParams.get("artifact_id") || "";
  if (!artifactId) {
    return NextResponse.json({ detail: "artifact_id is required." }, { status: 422 });
  }
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/artifacts/" + encodeURIComponent(artifactId),
      { method: "DELETE", headers: buildForwardHeaders(req), signal: req.signal }
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Delete failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}
