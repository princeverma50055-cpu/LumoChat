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
      { count: 0, workflows: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  try {
    const upstream = await fetch(coreBackend + "/api/v1/workflows", {
      method: "GET",
      headers: buildForwardHeaders(req),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Workflows unreachable: " + ((err as Error)?.message || "network error") },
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
  const action = String(body?.action ?? "run");

  try {
    if (action === "parse") {
      const upstream = await fetch(coreBackend + "/api/v1/workflows/parse", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({ raw_input: body?.raw_input || "" }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "create") {
      const upstream = await fetch(coreBackend + "/api/v1/workflows", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          command: body?.command,
          title: body?.title,
          description: body?.description || "",
          category: body?.category || "custom",
          system_prompt: body?.system_prompt,
          user_template: body?.user_template || "{{input}}",
          second_step_prompt: body?.second_step_prompt || null,
          default_model: body?.default_model || "lumo-pro",
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/workflows/run/stream", {
      method: "POST",
      headers: buildForwardHeaders(req, "text/event-stream"),
      body: JSON.stringify({
        raw_input: body?.raw_input || "",
        model_slug: body?.model_slug || null,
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
  } catch (err) {
    return NextResponse.json(
      { detail: "Workflow request failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const cmd = req.nextUrl.searchParams.get("command") || "";
  if (!cmd) {
    return NextResponse.json({ detail: "command query param is required." }, { status: 422 });
  }
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/workflows/" + encodeURIComponent(cmd),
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
