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

  const convId = (req.nextUrl.searchParams.get("conversation_id") || "").trim();
  const target = convId
    ? `${core}/api/v1/chat/ledger/${encodeURIComponent(convId)}`
    : `${core}/api/v1/chat/ledger/status`;

  try {
    const res = await fetch(target, { headers: { Accept: "application/json" }, signal: req.signal });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "ledger unreachable" }, { status: 503 });
  }
}

export async function POST(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const body = await req.json().catch(() => ({}));
  const action = (req.nextUrl.searchParams.get("action") || "checkpoint").trim();
  const endpoint = action === "scan" ? "/api/v1/chat/ledger/firewall-scan" : "/api/v1/chat/ledger/checkpoint";

  try {
    const res = await fetch(`${core}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "ledger write failed" }, { status: 503 });
  }
}
