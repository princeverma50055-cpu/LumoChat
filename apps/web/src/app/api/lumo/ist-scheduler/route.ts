import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

function resolveCoreBackendUrl(): string | null {
  return (
    (process.env.INTERNAL_API_URL || process.env.NEXT_PUBLIC_API_URL || "")
      .trim()
      .replace(/\/+$/, "") || null
  );
}

export async function GET(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ ready: false, detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const mode = (req.nextUrl.searchParams.get("mode") || "status").trim();
  const userId = (req.nextUrl.searchParams.get("user_id") || "default").trim();
  const convId = (req.nextUrl.searchParams.get("conversation_id") || "").trim();

  const target =
    mode === "tasks"
      ? `${core}/api/v1/ist-scheduler/tasks?user_id=${encodeURIComponent(userId)}${convId ? `&conversation_id=${encodeURIComponent(convId)}` : ""}`
      : `${core}/api/v1/ist-scheduler/status?user_id=${encodeURIComponent(userId)}`;

  try {
    const res = await fetch(target, { headers: { Accept: "application/json" }, signal: req.signal });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ ready: false, detail: (err as Error)?.message || "unreachable" }, { status: 503 });
  }
}

export async function POST(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const action = (req.nextUrl.searchParams.get("action") || "create").trim();
  const taskId = (req.nextUrl.searchParams.get("task_id") || "").trim();
  const body = await req.json().catch(() => ({}));

  const endpoint =
    action === "run_now" && taskId
      ? `/api/v1/ist-scheduler/tasks/${encodeURIComponent(taskId)}/run-now`
      : "/api/v1/ist-scheduler/tasks";

  try {
    const res = await fetch(`${core}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "scheduler failed" }, { status: 503 });
  }
}

export async function PATCH(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });
  const taskId = (req.nextUrl.searchParams.get("task_id") || "").trim();
  if (!taskId) return NextResponse.json({ detail: "Missing task_id" }, { status: 400 });
  const body = await req.json().catch(() => ({}));

  try {
    const res = await fetch(`${core}/api/v1/ist-scheduler/tasks/${encodeURIComponent(taskId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "update failed" }, { status: 503 });
  }
}

export async function DELETE(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });
  const taskId = (req.nextUrl.searchParams.get("task_id") || "").trim();
  if (!taskId) return NextResponse.json({ detail: "Missing task_id" }, { status: 400 });

  try {
    const res = await fetch(`${core}/api/v1/ist-scheduler/tasks/${encodeURIComponent(taskId)}`, {
      method: "DELETE",
      headers: { Accept: "application/json" },
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "delete failed" }, { status: 503 });
  }
}
