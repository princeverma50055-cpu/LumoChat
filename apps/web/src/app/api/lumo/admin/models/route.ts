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
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const pw = req.headers.get("x-admin-password") || "";
  try {
    const res = await fetch(`${core}/api/v1/admin/models/overview`, {
      headers: { Accept: "application/json", "X-Admin-Password": pw },
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "unreachable" }, { status: 503 });
  }
}

export async function POST(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const pw = req.headers.get("x-admin-password") || "";
  const action = (req.nextUrl.searchParams.get("action") || "toggle").trim();
  const endpoint =
    action === "nemotron"
      ? "/api/v1/admin/models/nemotron-admin-run"
      : "/api/v1/admin/models/toggle";
  const body = await req.json().catch(() => ({}));

  try {
    const res = await fetch(`${core}${endpoint}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        "X-Admin-Password": pw,
      },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "admin action failed" }, { status: 503 });
  }
}
