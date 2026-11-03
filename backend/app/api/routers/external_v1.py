import json
import time
import uuid
from typing import AsyncGenerator
from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.orchestrator import ai_orchestrator
from app.ai.registry import model_registry
from app.core.security.rate_limiter import RateLimitDecision, api_key_rate_limiter
from app.db.session import get_db_session
from app.models.billing_ops import APIKey
from app.rag.embedder import embedding_generator
from app.repositories.api_key_repo import SystemAPIKeyLookupRepository
from app.schemas.ai import ChatMessageInput, InferenceGenerateRequest
from app.schemas.dev_api import (
    OpenAIChatChoice,
    OpenAIChatCompletionRequest,
    OpenAIChatCompletionResponse,
    OpenAIChatMessage,
    OpenAIEmbeddingObject,
    OpenAIEmbeddingRequest,
    OpenAIEmbeddingResponse,
    OpenAIUsageStats,
)
from app.services.chat_service import estimate_token_count

router = APIRouter(prefix="/v1", tags=["LUMO External OpenAI-Compatible API"])
api_key_bearer = HTTPBearer(auto_error=False)

async def require_valid_api_key(
    response: Response,
    credentials: HTTPAuthorizationCredentials | None = Depends(api_key_bearer),
    session: AsyncSession = Depends(get_db_session),
) -> APIKey:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer API key (expected lumo_sk_...)",
        )

    lookup_repo = SystemAPIKeyLookupRepository(session)
    api_key = await lookup_repo.get_active_by_raw_key(credentials.credentials)
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked LUMO API key.",
        )

    decision: RateLimitDecision = api_key_rate_limiter.check_and_record(
        key_identifier=str(api_key.id),
        limit_rpm=api_key.rate_limit_rpm,
    )
    response.headers["X-RateLimit-Limit"] = str(decision.limit_rpm)
    response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
    response.headers["X-RateLimit-Reset"] = str(decision.reset_after_seconds)

    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({decision.limit_rpm} RPM). Retry in {decision.reset_after_seconds}s.",
            headers={"Retry-After": str(decision.reset_after_seconds)},
        )

    return api_key

@router.get("/models", status_code=status.HTTP_200_OK)
async def list_openai_compatible_models(
    _api_key: APIKey = Depends(require_valid_api_key),
) -> dict:
    models = model_registry.list_models()
    return {
        "object": "list",
        "data": [
            {
                "id": m.slug,
                "object": "model",
                "created": 1730000000,
                "owned_by": "projectxhub-lumo",
                "context_window": m.context_window,
            }
            for m in models
        ],
    }

@router.post("/chat/completions", response_model=None)
async def create_openai_chat_completion(
    payload: OpenAIChatCompletionRequest,
    response: Response,
    _api_key: APIKey = Depends(require_valid_api_key),
) -> OpenAIChatCompletionResponse | StreamingResponse:
    try:
        model_registry.get_model(payload.model)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    system_prompt = next((m.content for m in payload.messages if m.role == "system"), None)
    non_system = [m for m in payload.messages if m.role != "system"]
    if not non_system:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one user or assistant message is required.",
        )

    last_msg = non_system[-1]
    prior_history = [
        ChatMessageInput(role=m.role, content=m.content) for m in non_system[:-1]
    ]

    inf_req = InferenceGenerateRequest(
        model_slug=payload.model,
        prompt=last_msg.content,
        chat_history=prior_history,
        system_prompt=system_prompt,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        stream=payload.stream,
    )

    completion_id = f"chatcmpl-lumo-{uuid.uuid4().hex[:16]}"
    created_ts = int(time.time())

    if payload.stream:
        async def openai_sse_stream() -> AsyncGenerator[str, None]:
            async for packet in ai_orchestrator.stream_with_fallback(inf_req):
                if packet["event"] == "token":
                    chunk_obj = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": payload.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": packet["data"]["delta"]},  # type: ignore[index]
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk_obj)}\n\n"
                elif packet["event"] == "done":
                    stop_obj = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": payload.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(stop_obj)}\n\n"
                    yield "data: [DONE]\n\n"

        return StreamingResponse(
            openai_sse_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    content, metrics = await ai_orchestrator.generate_complete(inf_req)
    prompt_tokens = sum(estimate_token_count(m.content) for m in payload.messages)
    completion_tokens = metrics.estimated_tokens

    return OpenAIChatCompletionResponse(
        id=completion_id,
        created=created_ts,
        model=metrics.model_slug,
        choices=[
            OpenAIChatChoice(
                index=0,
                message=OpenAIChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=OpenAIUsageStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )

@router.post("/embeddings", response_model=OpenAIEmbeddingResponse)
async def create_openai_embeddings(
    payload: OpenAIEmbeddingRequest,
    _api_key: APIKey = Depends(require_valid_api_key),
) -> OpenAIEmbeddingResponse:
    texts = [payload.input] if isinstance(payload.input, str) else payload.input
    vectors = await embedding_generator.embed_texts(texts)
    token_total = sum(estimate_token_count(t) for t in texts)

    return OpenAIEmbeddingResponse(
        data=[
            OpenAIEmbeddingObject(index=idx, embedding=vec)
            for idx, vec in enumerate(vectors)
        ],
        model=payload.model,
        usage={"prompt_tokens": token_total, "total_tokens": token_total},
    )
