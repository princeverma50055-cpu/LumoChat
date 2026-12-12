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
    mode === "actions"
      ? `${core}/api/v1/connectors/actions?user_id=${encodeURIComponent(userId)}${convId ? `&conversation_id=${encodeURIComponent(convId)}` : ""}`
      : `${core}/api/v1/connectors/status?user_id=${encodeURIComponent(userId)}`;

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

  const action = (req.nextUrl.searchParams.get("action") || "propose").trim();
  const proposalId = (req.nextUrl.searchParams.get("proposal_id") || "").trim();
  const body = await req.json().catch(() => ({}));

  let endpoint = "/api/v1/connectors/propose";
  if (action === "connect") endpoint = "/api/v1/connectors/connect";
  else if (action === "read") endpoint = "/api/v1/connectors/execute-read";
  else if (action === "confirm" && proposalId) endpoint = `/api/v1/connectors/actions/${encodeURIComponent(proposalId)}/confirm`;
  else if (action === "cancel" && proposalId) endpoint = `/api/v1/connectors/actions/${encodeURIComponent(proposalId)}/cancel`;

  try {
    const res = await fetch(`${core}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "connector request failed" }, { status: 503 });
  }
}

export async function DELETE(req: NextRequest) {
  const core = resolveCoreBackendUrl();
  if (!core) return NextResponse.json({ detail: "INTERNAL_API_URL unset" }, { status: 503 });
  const id = (req.nextUrl.searchParams.get("id") || "").trim();
  const userId = (req.nextUrl.searchParams.get("user_id") || "default").trim();
  if (!id) return NextResponse.json({ detail: "Missing id" }, { status: 400 });

  try {
    const res = await fetch(
      `${core}/api/v1/connectors/${encodeURIComponent(id)}?user_id=${encodeURIComponent(userId)}`,
      { method: "DELETE", headers: { Accept: "application/json" }, signal: req.signal }
    );
    return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
  } catch (err) {
    return NextResponse.json({ detail: (err as Error)?.message || "disconnect failed" }, { status: 503 });
  }
}
