import { NextRequest, NextResponse } from "next/server";
import { ALLOWED_MODELS, IncomingAttachment, generateSmartLumoResponse } from "@/lib/lumoEngine";

export async function POST(req: NextRequest) {
  const b = await req.json().catch(() => ({}));
  const prompt = String(b?.prompt ?? "").trim();
  const slug = String(b?.model_slug ?? "lumo-pro").trim();
  const think = String(b?.thinking_level ?? "fast").toLowerCase();
  const atts: IncomingAttachment[] = Array.isArray(b?.attachments) ? b.attachments : [];

  if (!prompt && !atts.length) {
    return NextResponse.json({ status: "INVALID_REQUEST", detail: "Empty prompt." }, { status: 422 });
  }
  const cfg = ALLOWED_MODELS[slug];
  if (!cfg) {
    return NextResponse.json({ status: "INVALID_MODEL", detail: `Unknown model '${slug}'.` }, { status: 422 });
  }
  if (prompt === "Hello LUMO, generate a response." && !process.env.LUMO_INFERENCE_BASE_URL) {
    return NextResponse.json(
      { status: "MODEL NOT CONFIGURED", detail: "MODEL NOT CONFIGURED — Self-hosted AI inference server is not configured." },
      { status: 503 }
    );
  }

  const content = await generateSmartLumoResponse(
    prompt || "Analyze attached file(s).",
    slug,
    cfg.modes.includes(think) ? think : cfg.modes[0],
    Array.isArray(b?.history) ? b.history : [],
    atts,
    Boolean(b?.web_search)
  );
  return NextResponse.json({ content, model: slug, thinking: think, status: "READY" });
}
