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
      { servers: [], total_tools: 0, audit: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  try {
    const upstream = await fetch(coreBackend + "/api/v1/mcp/servers", {
      method: "GET",
      headers: buildForwardHeaders(req),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "MCP Hub unreachable: " + ((err as Error)?.message || "network error") },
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
  const action = String(body?.action ?? "register");

  try {
    if (action === "sync" && body?.server_id) {
      const upstream = await fetch(
        coreBackend + "/api/v1/mcp/servers/" + encodeURIComponent(String(body.server_id)) + "/sync",
        { method: "POST", headers: buildForwardHeaders(req), signal: req.signal }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "call") {
      const upstream = await fetch(coreBackend + "/api/v1/mcp/tools/call", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          server_id: body?.server_id,
          tool_name: body?.tool_name,
          arguments: body?.arguments || {},
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/mcp/servers", {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify({
        name: body?.name,
        endpoint_url: body?.endpoint_url,
        description: body?.description || "",
        auth_header: body?.auth_header || null,
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "MCP Hub request failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const serverId = req.nextUrl.searchParams.get("server_id") || "";
  if (!serverId) {
    return NextResponse.json({ detail: "server_id query param is required." }, { status: 422 });
  }
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/mcp/servers/" + encodeURIComponent(serverId),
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
