import { NextRequest, NextResponse } from "next/server";
const API = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");
export async function POST(req: NextRequest) {
  try {
    const b = await req.json();
    const r = await fetch(`${API}/api/v1/ai/generate`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_slug: b.model_slug || "lumo-7b-instruct", prompt: String(b.prompt || ""), chat_history: b.history || [], stream: false }) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return NextResponse.json({ error: d?.detail || "AI SERVICE UNAVAILABLE", status: "AI SERVICE UNAVAILABLE" }, { status: r.status });
    return NextResponse.json(d);
  } catch {
    return NextResponse.json({ error: "AI SERVICE UNAVAILABLE", status: "AI SERVICE UNAVAILABLE" }, { status: 503 });
  }
}
