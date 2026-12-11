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
      { ready: false, catalog: [], nodes: [], detail: "INTERNAL_API_URL is not configured." },
      { status: 503 }
    );
  }
  const profile = req.nextUrl.searchParams.get("profile") || "";
  const target =
    coreBackend +
    "/api/v1/model-hub/status" +
    (profile ? "?profile=" + encodeURIComponent(profile) : "");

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
      { ready: false, detail: "Model Hub unreachable: " + ((err as Error)?.message || "network error") },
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
  const action = String(body?.action ?? "vram_calc");

  try {
    if (action === "deploy_config") {
      const upstream = await fetch(coreBackend + "/api/v1/model-hub/deploy-config", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          model_id: body?.model_id || "qwen2.5-coder-14b",
          target: body?.target || "vllm_docker",
          quantization: body?.quantization || "Q4_K_M",
          context_length: Number(body?.context_length || 16384),
          port: Number(body?.port || 8000),
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "register_node") {
      const upstream = await fetch(coreBackend + "/api/v1/model-hub/nodes", {
        method: "POST",
        headers: buildForwardHeaders(req),
        body: JSON.stringify({
          name: body?.name,
          base_url: body?.base_url,
          backend_engine: body?.backend_engine || "vllm",
          gpu_label: body?.gpu_label || "Self-Hosted GPU",
        }),
        signal: req.signal,
      });
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    if (action === "probe_node" && body?.node_id) {
      const upstream = await fetch(
        coreBackend + "/api/v1/model-hub/nodes/" + encodeURIComponent(String(body.node_id)) + "/probe",
        { method: "POST", headers: buildForwardHeaders(req), signal: req.signal }
      );
      const data = await upstream.json().catch(() => ({}));
      return NextResponse.json(data, { status: upstream.status });
    }

    const upstream = await fetch(coreBackend + "/api/v1/model-hub/vram-calc", {
      method: "POST",
      headers: buildForwardHeaders(req),
      body: JSON.stringify({
        model_id: body?.model_id || "qwen2.5-coder-14b",
        quantization: body?.quantization || "Q4_K_M",
        context_length: Number(body?.context_length || 16384),
        concurrent_users: Number(body?.concurrent_users || 2),
        kv_cache_fp8: body?.kv_cache_fp8 !== false,
      }),
      signal: req.signal,
    });
    const data = await upstream.json().catch(() => ({}));
    return NextResponse.json(data, { status: upstream.status });
  } catch (err) {
    return NextResponse.json(
      { detail: "Model Hub request failed: " + ((err as Error)?.message || "network error") },
      { status: 503 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const coreBackend = resolveCoreBackendUrl();
  if (!coreBackend) {
    return NextResponse.json({ detail: "INTERNAL_API_URL is not configured." }, { status: 503 });
  }
  const nodeId = req.nextUrl.searchParams.get("node_id") || "";
  if (!nodeId) {
    return NextResponse.json({ detail: "node_id query param is required." }, { status: 422 });
  }
  try {
    const upstream = await fetch(
      coreBackend + "/api/v1/model-hub/nodes/" + encodeURIComponent(nodeId),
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
