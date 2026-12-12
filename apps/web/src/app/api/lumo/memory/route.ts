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
  const q = (req.nextUrl.searchParams.get("q") || "").trim();

  const target =
    mode === "list"
      ? `${core}/api/v1/unified-memory/list?user_id=${encodeURIComponent(userId)}${q ? `&q=${encodeURIComponent(q)}` : ""}`
      : `${core}/api/v1/unified-memory/status?user_id=${encodeURIComponent(userId)}`;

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

  const action = (req.nextUrl.searchParams.get("action") || "save").trim();
  const map: Record<string, string> = {
    save: "/api/v1/unified-memory/save",
    consent: "/api/v1/unified-memory/consent",
    forget: "/api/v1/unified-memory/forget-command",
  };
  const endpoint = map[action] || map.save;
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
    return NextResponse.json({ detail: (err as Error)?.message || "memory write failed" }, { status: 503 });
  }
}

export async function PATCH(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const body = await req.json().catch(() => ({}));
  try {
    const res = await fetch(`${core}/api/v1/unified-memory/pin`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "memory pin failed" }, { status: 503 });
  }
}

export async function DELETE(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const id = (req.nextUrl.searchParams.get("id") || "").trim();
  const userId = (req.nextUrl.searchParams.get("user_id") || "default").trim();
  if (!id) return NextResponse.json({ detail: "Missing id parameter" }, { status: 400 });

  try {
    const res = await fetch(
      `${core}/api/v1/unified-memory/${encodeURIComponent(id)}?user_id=${encodeURIComponent(userId)}`,
      { method: "DELETE", headers: { Accept: "application/json" }, signal: req.signal }
    );
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "memory delete failed" }, { status: 503 });
  }
}
