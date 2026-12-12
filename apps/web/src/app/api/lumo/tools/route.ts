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
  try {
    const res = await fetch(`${core}/api/v1/chat/tools/status`, {
      headers: { Accept: "application/json" },
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ ready: false, detail: (err as Error)?.message || "unreachable" }, { status: 503 });
  }
}

export async function POST(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const action = (req.nextUrl.searchParams.get("action") || "search").trim();
  const routeMap: Record<string, string> = {
    search: "/api/v1/chat/tools/search",
    browse: "/api/v1/chat/tools/browse",
    verify: "/api/v1/chat/tools/verify-claims",
  };
  const endpoint = routeMap[action] || routeMap.search;
  const body = await req.json().catch(() => ({}));

  try {
    const res = await fetch(`${core}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "tool call failed" }, { status: 503 });
  }
}
