import json
from typing import AsyncGenerator, List
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from app.ai.orchestrator import ai_orchestrator
from app.ai.registry import model_registry
from app.ai.telemetry import hardware_telemetry
from app.schemas.ai import (
    AIModelOut,
    InferenceGenerateRequest,
    InferenceGenerateResponse,
)

router = APIRouter(prefix="/api/v1/ai", tags=["LUMO AI Engine"])

@router.get("/models", response_model=List[AIModelOut], status_code=status.HTTP_200_OK)
async def list_registered_models() -> List[AIModelOut]:
    models = model_registry.list_models()
    return [
        AIModelOut(
            slug=m.slug,
            display_name=m.display_name,
            provider_type=m.provider_type,
            context_window=m.context_window,
            supports_vision=m.supports_vision,
            supports_tools=m.supports_tools,
            is_default=m.is_default,
        )
        for m in models
    ]

@router.get("/telemetry", status_code=status.HTTP_200_OK)
async def get_engine_telemetry() -> dict:
    return {
        "engine": "LUMO Self-Hosted Inference Runtime",
        "default_model": model_registry.get_default_model().slug,
        "hardware": hardware_telemetry.get_gpu_telemetry(),
    }

@router.post("/generate", response_model=InferenceGenerateResponse, status_code=status.HTTP_200_OK)
async def generate_sync(payload: InferenceGenerateRequest) -> InferenceGenerateResponse:
    try:
        content, metrics = await ai_orchestrator.generate_complete(payload)
        return InferenceGenerateResponse(content=content, metrics=metrics)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI engine inference failure: {exc}",
        ) from exc

@router.post("/stream", status_code=status.HTTP_200_OK)
async def generate_sse_stream(payload: InferenceGenerateRequest) -> StreamingResponse:
    try:
        model_registry.get_model(payload.model_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    async def event_publisher() -> AsyncGenerator[str, None]:
        try:
            async for packet in ai_orchestrator.stream_with_fallback(payload):
                event_name = packet["event"]
                data_json = json.dumps(packet["data"])
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        except Exception as exc:
            err_payload = json.dumps({"error": str(exc)})
            yield f"event: error\ndata: {err_payload}\n\n"

    return StreamingResponse(
        event_publisher(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
