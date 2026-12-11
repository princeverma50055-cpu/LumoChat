from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional
import uuid

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.artifacts")

ArtifactType = Literal["html", "svg", "mermaid", "react"]
VALID_ARTIFACT_TYPES = {"html", "svg", "mermaid", "react"}

_CODE_FENCE_RE = re.compile(r"```(?:html|svg|mermaid|jsx|tsx|javascript|xml)?\s*([\s\S]*?)```", re.IGNORECASE)


STARTER_TEMPLATES: List[Dict[str, str]] = [
    {
        "id": "neon-dashboard",
        "title": "Animated Neon AI Metrics Dashboard",
        "artifact_type": "html",
        "description": "Glassmorphic animated live telemetry dashboard with interactive controls.",
        "code": """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
  body {
    min-height: 100vh;
    background: radial-gradient(circle at 15% 20%, #1e1b4b, #020617 65%);
    color: #f8fafc;
    padding: 24px;
    overflow-x: hidden;
  }
  .header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 24px; padding-bottom: 16px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
  }
  .brand { font-size: 20px; font-weight: 800; letter-spacing: 0.5px; color: #f97316; }
  .pulse {
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(34, 197, 94, 0.14); border: 1px solid rgba(34, 197, 94, 0.4);
    color: #4ade80; padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%; background: #22c55e;
    box-shadow: 0 0 12px #22c55e; animation: blink 1.4s infinite;
  }
  @keyframes blink { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(1.3); } }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card {
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px; padding: 18px;
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
  }
  .card:hover {
    transform: translateY(-4px);
    border-color: rgba(249, 115, 22, 0.55);
    box-shadow: 0 12px 30px rgba(249, 115, 22, 0.15);
  }
  .label { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.8px; }
  .val { font-size: 28px; font-weight: 800; margin-top: 8px; color: #fff; }
  .bar-wrap { margin-top: 12px; height: 6px; background: rgba(255,255,255,0.08); border-radius: 999px; overflow: hidden; }
  .bar { height: 100%; background: linear-gradient(90deg, #f97316, #fb923c); border-radius: 999px; transition: width 0.6s cubic-bezier(.4,0,.2,1); }
  .btn {
    background: linear-gradient(135deg, #f97316, #ea580c);
    color: #0b1120; border: none; border-radius: 10px;
    padding: 10px 18px; font-weight: 700; cursor: pointer;
    transition: transform 0.15s ease, box-shadow 0.2s ease;
  }
  .btn:hover { transform: scale(1.03); box-shadow: 0 0 20px rgba(249, 115, 22, 0.45); }
</style>
</head>
<body>
  <div class="header">
    <div class="brand">✦ LUMO LIVE TELEMETRY</div>
    <div class="pulse"><span class="dot"></span> ENGINE OPERATIONAL</div>
  </div>
  <div class="grid">
    <div class="card">
      <div class="label">Tokens / Sec</div>
      <div class="val" id="tps">142.8</div>
      <div class="bar-wrap"><div class="bar" id="b1" style="width: 78%"></div></div>
    </div>
    <div class="card">
      <div class="label">RAG Recall Accuracy</div>
      <div class="val" id="rag">98.4%</div>
      <div class="bar-wrap"><div class="bar" id="b2" style="width: 98%"></div></div>
    </div>
    <div class="card">
      <div class="label">Active Agents</div>
      <div class="val" id="agents">11</div>
      <div class="bar-wrap"><div class="bar" id="b3" style="width: 55%"></div></div>
    </div>
  </div>
  <button class="btn" onclick="simulateSpike()">⚡ Simulate Load Burst</button>
  <script>
    function simulateSpike() {
      const tps = (120 + Math.random() * 90).toFixed(1);
      const rag = (95 + Math.random() * 4.8).toFixed(1);
      const ag = Math.floor(8 + Math.random() * 12);
      document.getElementById('tps').textContent = tps;
      document.getElementById('rag').textContent = rag + '%';
      document.getElementById('agents').textContent = ag;
      document.getElementById('b1').style.width = Math.min(100, tps / 2.2) + '%';
      document.getElementById('b2').style.width = rag + '%';
      document.getElementById('b3').style.width = Math.min(100, ag * 5) + '%';
    }
  </script>
</body>
</html>""",
    },
    {
        "id": "animated-svg-orbit",
        "title": "Animated LUMO Neural Core SVG",
        "artifact_type": "svg",
        "description": "Vector animation of LUMO's multi-agent neural core.",
        "code": """<svg viewBox="0 0 420 260" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:100%;background:#020617;border-radius:14px;">
  <defs>
    <radialGradient id="coreGlow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#f97316" stop-opacity="1" />
      <stop offset="100%" stop-color="#f97316" stop-opacity="0" />
    </radialGradient>
  </defs>
  <circle cx="210" cy="130" r="88" fill="none" stroke="rgba(249,115,22,0.28)" stroke-width="1.5" stroke-dasharray="6 6">
    <animateTransform attributeName="transform" type="rotate" from="0 210 130" to="360 210 130" dur="18s" repeatCount="indefinite" />
  </circle>
  <circle cx="210" cy="130" r="56" fill="none" stroke="rgba(56,189,248,0.4)" stroke-width="1.5" stroke-dasharray="4 8">
    <animateTransform attributeName="transform" type="rotate" from="360 210 130" to="0 210 130" dur="12s" repeatCount="indefinite" />
  </circle>
  <circle cx="210" cy="130" r="44" fill="url(#coreGlow)" opacity="0.65">
    <animate attributeName="r" values="38;48;38" dur="3s" repeatCount="indefinite" />
  </circle>
  <circle cx="210" cy="130" r="24" fill="#f97316" />
  <text x="210" y="135" text-anchor="middle" fill="#0b1120" font-family="system-ui" font-weight="800" font-size="11">LUMO</text>
  <g>
    <animateTransform attributeName="transform" type="rotate" from="0 210 130" to="360 210 130" dur="9s" repeatCount="indefinite" />
    <circle cx="298" cy="130" r="7" fill="#38bdf8" />
  </g>
  <g>
    <animateTransform attributeName="transform" type="rotate" from="180 210 130" to="540 210 130" dur="6s" repeatCount="indefinite" />
    <circle cx="266" cy="130" r="6" fill="#22c55e" />
  </g>
</svg>""",
    },
    {
        "id": "lumo-mermaid-flow",
        "title": "LUMO Agent Pipeline Flowchart",
        "artifact_type": "mermaid",
        "description": "Mermaid architecture diagram of LUMO's autonomous routing.",
        "code": """graph LR
  U[User Prompt] --> R{Smart Router}
  R -->|Research| DR[Deep Research Engine]
  R -->|Code Audit| MC[Multi-Agent Council]
  R -->|Docs| WS[Project RAG Workspaces]
  R -->|UI / Visual| CV[Live Artifacts Canvas]
  DR --> LLM[Self-Hosted LLM]
  MC --> LLM
  WS --> LLM
  CV --> LLM
  LLM --> OUT[Live SSE Stream]""",
    },
]


def extract_clean_artifact_code(raw_output: str) -> str:
    """Extracts code from markdown fences if the LLM wrapped the response."""
    text = (raw_output or "").strip()
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text


def build_sandboxed_preview_html(artifact_type: ArtifactType, code: str) -> str:
    """
    Wraps HTML, SVG, Mermaid, or React/JSX into a self-contained HTML document
    for safe rendering inside an <iframe sandbox="allow-scripts">.
    """
    raw = (code or "").strip()

    if artifact_type == "html":
        if "<html" in raw.lower() or "<!doctype" in raw.lower():
            return raw
        return (
            "<!DOCTYPE html><html><head><meta charset='UTF-8'/>"
            "<style>body{margin:0;padding:16px;background:#020617;color:#f8fafc;font-family:system-ui,sans-serif;}</style>"
            f"</head><body>{raw}</body></html>"
        )

    if artifact_type == "svg":
        return (
            "<!DOCTYPE html><html><head><meta charset='UTF-8'/>"
            "<style>html,body{margin:0;height:100%;display:flex;align-items:center;justify-content:center;"
            "background:#020617;color:#f8fafc;overflow:hidden;}</style>"
            f"</head><body>{raw}</body></html>"
        )

    if artifact_type == "mermaid":
        escaped = raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8" />
  <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
  <style>
    body {{ margin:0; padding:20px; background:#020617; color:#f8fafc; display:flex; justify-content:center; align-items:center; min-height:100vh; font-family:system-ui,sans-serif; }}
    .mermaid {{ width: 100%; text-align: center; }}
  </style>
</head>
<body>
  <div class="mermaid">{escaped}</div>
  <script>mermaid.initialize({{ startOnLoad: true, theme: 'dark' }});</script>
</body>
</html>"""

    # React / JSX live browser preview via React 18 UMD + Babel Standalone
    safe_jsx = raw.replace("</script>", "<\\/script>")
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8" />
  <script crossorigin src="https://unpkg.com/react@18/umd/react.development.js"></script>
  <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.development.js"></script>
  <script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
  <style>
    body {{ margin:0; padding:20px; background:#020617; color:#f8fafc; font-family:system-ui,sans-serif; }}
  </style>
</head>
<body>
  <div id="root"></div>
  <script type="text/babel">
    {safe_jsx}
    if (typeof App !== 'undefined') {{
      ReactDOM.createRoot(document.getElementById('root')).render(React.createElement(App));
    }}
  </script>
</body>
</html>"""


@dataclass
class ArtifactVersion:
    version: int
    code: str
    note: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "code": self.code,
            "note": self.note,
            "char_count": len(self.code),
            "created_at": self.created_at,
        }


@dataclass
class ArtifactRecord:
    id: str
    user_id: str
    title: str
    artifact_type: ArtifactType
    code: str
    current_version: int = 1
    versions: List[ArtifactVersion] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self, include_preview: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "user_id": self.user_id,
            "title": self.title,
            "artifact_type": self.artifact_type,
            "code": self.code,
            "current_version": self.current_version,
            "version_count": len(self.versions),
            "versions": [v.to_dict() for v in self.versions[-15:]],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if include_preview:
            out["preview_html"] = build_sandboxed_preview_html(self.artifact_type, self.code)
        return out


class ArtifactsCanvasEngine:
    """
    Live Interactive Artifacts (Canvas) Engine for LUMO AI.
    Manages versioned HTML/CSS/JS, SVG, Mermaid, and React artifacts
    with sandboxed preview bundling and live SSE AI generation/refinement.
    """

    def __init__(self) -> None:
        self._artifacts: Dict[str, ArtifactRecord] = {}

    def list_templates(self) -> List[Dict[str, str]]:
        return list(STARTER_TEMPLATES)

    def create_artifact(
        self,
        user_id: str,
        title: str,
        artifact_type: ArtifactType,
        code: str,
        note: str = "Initial version",
    ) -> ArtifactRecord:
        atype: ArtifactType = artifact_type if artifact_type in VALID_ARTIFACT_TYPES else "html"
        art_id = f"art-{uuid.uuid4().hex[:10]}"
        clean_code = (code or "").strip()[:120000]
        v1 = ArtifactVersion(version=1, code=clean_code, note=note[:160])
        rec = ArtifactRecord(
            id=art_id,
            user_id=(user_id or "default").strip() or "default",
            title=title.strip()[:120] or "Untitled Artifact",
            artifact_type=atype,
            code=clean_code,
            current_version=1,
            versions=[v1],
        )
        self._artifacts[art_id] = rec
        return rec

    def list_artifacts(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        items = list(self._artifacts.values())
        if user_id:
            items = [a for a in items if a.user_id == user_id]
        items.sort(key=lambda a: a.updated_at, reverse=True)
        return [a.to_dict(include_preview=False) for a in items]

    def get_artifact(self, artifact_id: str) -> Optional[ArtifactRecord]:
        return self._artifacts.get(artifact_id)

    def update_artifact(
        self,
        artifact_id: str,
        code: str,
        title: Optional[str] = None,
        note: str = "Manual edit",
    ) -> Optional[ArtifactRecord]:
        rec = self._artifacts.get(artifact_id)
        if not rec:
            return None
        clean_code = (code or "").strip()[:120000]
        next_ver = rec.current_version + 1
        rec.code = clean_code
        if title and title.strip():
            rec.title = title.strip()[:120]
        rec.current_version = next_ver
        rec.updated_at = datetime.now(timezone.utc).isoformat()
        rec.versions.append(ArtifactVersion(version=next_ver, code=clean_code, note=note[:160]))
        if len(rec.versions) > 25:
            rec.versions = rec.versions[-25:]
        return rec

    def restore_version(self, artifact_id: str, version_number: int) -> Optional[ArtifactRecord]:
        rec = self._artifacts.get(artifact_id)
        if not rec:
            return None
        target = next((v for v in rec.versions if v.version == version_number), None)
        if not target:
            return None
        return self.update_artifact(
            artifact_id=artifact_id,
            code=target.code,
            note=f"Restored from v{version_number}",
        )

    def delete_artifact(self, artifact_id: str) -> bool:
        return self._artifacts.pop(artifact_id, None) is not None

    async def generate_stream(
        self,
        prompt: str,
        artifact_type: ArtifactType = "html",
        existing_code: Optional[str] = None,
        model_slug: str = "lumo-pro-ultra",
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"artgen-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        "MODEL_NOT_CONFIGURED — Connect a self-hosted inference server "
                        "(LUMO_INFERENCE_BASE_URL) to generate live AI artifacts. "
                        "You can still edit code or load starter templates in the Canvas."
                    ),
                },
            }
            return

        atype: ArtifactType = artifact_type if artifact_type in VALID_ARTIFACT_TYPES else "html"
        model = model_registry.get_model(model_slug)

        format_rules = {
            "html": "Return a single complete, self-contained HTML5 document with modern CSS animations, dark glassmorphism, and vanilla JS. No external build tools.",
            "svg": "Return a single complete, animated <svg viewBox='...'> element with crisp vector graphics.",
            "mermaid": "Return ONLY valid Mermaid diagram syntax (e.g. graph TD / sequenceDiagram).",
            "react": "Return a single React functional component named 'App' using React.useState/useEffect without import/export statements.",
        }[atype]

        system_prompt = (
            f"You are LUMO Live Artifacts Studio ({model.display_name}).\n"
            f"Directive: {format_rules}\n"
            "Output ONLY the raw runnable code without explanation prose."
        )
        user_msg = (
            f"Refine this existing {atype.upper()} artifact:\n{existing_code[:12000]}\n\nRequested Changes: {prompt}"
            if existing_code and existing_code.strip()
            else f"Build a visually stunning, interactive {atype.upper()} artifact for: {prompt}"
        )

        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()
        payload = {
            "model": model.resolve_upstream_model(),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.4,
            "max_tokens": min(6144, model.max_output_tokens),
            "stream": True,
        }

        think_filter = ThinkTagStreamFilter()
        collected: List[str] = []
        try:
            async with http_client.stream("POST", url, json=payload, timeout=180.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)) as resp:
                if resp.status_code >= 400:
                    raise InferenceConfigurationError(
                        LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                        f"Inference server returned HTTP {resp.status_code}",
                    )
                async for line in resp.aiter_lines():
                    if ai_client.is_cancelled(req_id):
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = (
                            ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                            or ""
                        )
                        if delta:
                            clean_delta = think_filter.feed(delta)
                            if clean_delta:
                                collected.append(clean_delta)
                                yield {"event": "token", "data": {"delta": clean_delta}}
                    except json.JSONDecodeError:
                        continue

            tail = think_filter.flush()
            if tail:
                collected.append(tail)
                yield {"event": "token", "data": {"delta": tail}}

        except Exception as exc:
            yield {"event": "error", "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)}}
            return

        final_code = extract_clean_artifact_code("".join(collected))
        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "artifact_type": atype,
                "code": final_code,
                "preview_html": build_sandboxed_preview_html(atype, final_code),
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


artifacts_engine = ArtifactsCanvasEngine()
