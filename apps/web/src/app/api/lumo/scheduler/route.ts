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
      { worker_running: false, tasks: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  try {
    const upstream = await fetch(coreBackend + "/api/v1/scheduler/tasks", {
      method: "GET",
      headers: buildForwardHeaders(req),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Scheduler unreachable: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function POST(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json(
      { detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }

  const body = await req.json().catch(() => ({}));
  const action = String(body?.action ?? "create");
  const taskId = String(body?.task_id ?? "").trim();

  try {
    if (action === "run" && taskId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/scheduler/tasks/" + encodeURIComponent(taskId) + "/run",
        {
          method: "POST",
          headers: buildForwardHeaders(req),
          signal: req.signal,
        }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/scheduler/tasks", {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify({
        name: body?.name,
        prompt: body?.prompt,
        mode: body?.mode || "chat",
        interval_minutes: Number(body?.interval_minutes || 60),
        model_slug: body?.model_slug || "lumo-pro",
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Scheduler request failed: " + ((err as Error)?.message || "network error") },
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
  const taskId = String(body?.task_id ?? "").trim();
  if (!taskId) {
    return NextResponse.json({ detail: "task_id is required." }, { status: 422 });
  }

  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/scheduler/tasks/" + encodeURIComponent(taskId) + "/toggle",
      {
        method: "PATCH",
        headers: buildForwardHeaders(req),
        signal: req.signal,
      }
    );
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Toggle failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const taskId = req.nextUrl.searchParams.get("task_id") || "";
  if (!taskId) {
    return NextResponse.json({ detail: "task_id query param is required." }, { status: 422 });
  }

  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/scheduler/tasks/" + encodeURIComponent(taskId),
      {
        method: "DELETE",
        headers: buildForwardHeaders(req),
        signal: req.signal,
      }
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
