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
      { count: 0, trees: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  const treeId = req.nextUrl.searchParams.get("tree_id") || "";
  const userId = req.nextUrl.searchParams.get("user_id") || "";
  const target = treeId
    ? coreBackend + "/api/v1/branches/trees/" + encodeURIComponent(treeId)
    : coreBackend + "/api/v1/branches/trees" + (userId ? "?user_id=" + encodeURIComponent(userId) : "");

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
      { detail: "Branching service unreachable: " + ((err as Error)?.message || "network error") },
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
  const treeId = String(body?.tree_id ?? "").trim();

  try {
    if (action === "switch" && treeId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/branches/trees/" + encodeURIComponent(treeId) + "/switch",
        {
          method: "POST",
          headers: buildForwardHeaders(req),
          body: JSON.stringify({ target_node_id: body?.target_node_id }),
          signal: req.signal,
        }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "compare" && treeId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/branches/trees/" + encodeURIComponent(treeId) + "/compare",
        {
          method: "POST",
          headers: buildForwardHeaders(req),
          body: JSON.stringify({
            leaf_a_id: body?.leaf_a_id,
            leaf_b_id: body?.leaf_b_id,
          }),
          signal: req.signal,
        }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "stream" && treeId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/branches/trees/" + encodeURIComponent(treeId) + "/stream",
        {
          method: "POST",
          headers: buildForwardHeaders(req, "text/event-stream"),
          body: JSON.stringify({
            parent_node_id: body?.parent_node_id,
            content: body?.content,
            model_slug: body?.model_slug || "lumo-pro",
            branch_label: body?.branch_label || null,
            fork_of_node_id: body?.fork_of_node_id || null,
          }),
          signal: req.signal,
        }
      );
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

    const upstream = await fetch(coreBackend + "/api/v1/branches/trees", {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify({
        user_id: body?.user_id || "default",
        title: body?.title || "New Branched Conversation",
        system_prompt: body?.system_prompt || "You are LUMO AI, an advanced helpful assistant.",
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Branching request failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const treeId = req.nextUrl.searchParams.get("tree_id") || "";
  if (!treeId) {
    return NextResponse.json({ detail: "tree_id is required." }, { status: 422 });
  }
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/branches/trees/" + encodeURIComponent(treeId),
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
