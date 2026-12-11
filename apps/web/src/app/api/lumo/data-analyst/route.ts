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
      { count: 0, datasets: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  const datasetId = req.nextUrl.searchParams.get("dataset_id") || "";
  const userId = req.nextUrl.searchParams.get("user_id") || "";
  const target = datasetId
    ? coreBackend + "/api/v1/data-analyst/datasets/" + encodeURIComponent(datasetId)
    : coreBackend +
      "/api/v1/data-analyst/datasets" +
      (userId ? "?user_id=" + encodeURIComponent(userId) : "");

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
      { detail: "Data Analyst unreachable: " + ((err as Error)?.message || "network error") },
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
  const action = String(body?.action ?? "ingest");
  const datasetId = String(body?.dataset_id ?? "").trim();

  try {
    if (action === "sample") {
      const uid = encodeURIComponent(String(body?.user_id || "default"));
      const upstream = await fetch(coreBackend + "/api/v1/data-analyst/sample?user_id=" + uid, {
        method: "POST",
        headers: buildForwardHeaders(req),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "clean" && datasetId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/data-analyst/datasets/" + encodeURIComponent(datasetId) + "/clean",
        {
          method: "POST",
          headers: buildForwardHeaders(req),
          body: JSON.stringify({ operations: body?.operations || ["drop_duplicates", "trim_whitespace"] }),
          signal: req.signal,
        }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "run_python" && datasetId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/data-analyst/datasets/" + encodeURIComponent(datasetId) + "/run-python",
        {
          method: "POST",
          headers: buildForwardHeaders(req),
          body: JSON.stringify({ code: String(body?.code || "") }),
          signal: req.signal,
        }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "ask" && datasetId) {
      const upstream = await fetch(
        coreBackend + "/api/v1/data-analyst/datasets/" + encodeURIComponent(datasetId) + "/ask/stream",
        {
          method: "POST",
          headers: buildForwardHeaders(req, "text/event-stream"),
          body: JSON.stringify({
            question: String(body?.question || "").slice(0, 4000),
            model_slug: String(body?.model_slug || "lumo-pro-ultra"),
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

    const upstream = await fetch(coreBackend + "/api/v1/data-analyst/ingest", {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify({
        user_id: body?.user_id || "default",
        name: body?.name || "uploaded.csv",
        source_format: body?.source_format || "csv",
        content: body?.content || "",
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Data Analyst request failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const datasetId = req.nextUrl.searchParams.get("dataset_id") || "";
  if (!datasetId) {
    return NextResponse.json({ detail: "dataset_id is required." }, { status: 422 });
  }
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/data-analyst/datasets/" + encodeURIComponent(datasetId),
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
