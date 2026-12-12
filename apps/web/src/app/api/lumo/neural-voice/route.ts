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
    const res = await fetch(`${core}/api/v1/neural-voice/status`, {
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
  if (!core) return NextResponse.json({ status: "NOT_CONFIGURED", detail: "INTERNAL_API_URL unset" }, { status: 503 });

  const action = (req.nextUrl.searchParams.get("action") || "tts").trim();

  try {
    if (action === "stt") {
      const buf = await req.arrayBuffer();
      const res = await fetch(`${core}/api/v1/neural-voice/stt`, {
        method: "POST",
        headers: {
          "Content-Type": req.headers.get("content-type") || "audio/webm",
          "X-Audio-Filename": req.headers.get("x-audio-filename") || "speech.webm",
          "X-Audio-Language": req.headers.get("x-audio-language") || "hi",
        },
        body: buf,
        signal: req.signal,
      });
      return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
    }

    const body = await req.json().catch(() => ({}));
    if (action === "split") {
      const res = await fetch(`${core}/api/v1/neural-voice/split-sentences`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: req.signal,
      });
      return NextResponse.json(await res.json().catch(() => ({})), { status: res.status });
    }

    const res = await fetch(`${core}/api/v1/neural-voice/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "audio/mpeg, application/json" },
      body: JSON.stringify(body),
      signal: req.signal,
    });

    if (!res.ok) {
      return NextResponse.json(await res.json().catch(() => ({ status: "TTS_ERROR" })), { status: res.status });
    }

    const mp3Buf = await res.arrayBuffer();
    return new NextResponse(mp3Buf, {
      status: 200,
      headers: {
        "Content-Type": res.headers.get("content-type") || "audio/mpeg",
        "Cache-Control": "no-store",
      },
    });
  } catch (err) {
    return NextResponse.json({ status: "VOICE_PROXY_ERROR", detail: (err as Error)?.message || "failed" }, { status: 503 });
  }
}
