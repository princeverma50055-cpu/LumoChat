from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.ai.image_generator import lumo_image_generator
from app.api.dependencies.rate_limit import rate_limit

router = APIRouter(prefix="/images", tags=["LUMO Image Studio (FLUX)"])


class ImageGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=4000)
    aspect_ratio: Optional[str] = Field(default=None, max_length=12)
    reference_image_data_url: Optional[str] = Field(default=None, max_length=8_000_000)


@router.get("/status")
async def images_status() -> dict:
    return lumo_image_generator.get_readiness()


@router.get("/{image_id}/download")
async def download_generated_image(image_id: str) -> Response:
    rec = lumo_image_generator.get_image(image_id.strip())
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Generated image expired or not found. Please regenerate it in chat.",
        )
    return Response(
        content=rec.raw_bytes,
        media_type=rec.mime_type,
        headers={
            "Content-Disposition": f'attachment; filename="{rec.filename}"',
            "Cache-Control": "no-store",
            "X-Lumo-Image-Id": rec.image_id,
        },
    )


@router.post(
    "/generate",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit(max_requests=20, window_seconds=60, scope="images_generate"))],
)
async def generate_image_endpoint(payload: ImageGenerateRequest) -> dict:
    try:
        return await lumo_image_generator.generate_image(
            prompt=payload.prompt,
            aspect_ratio=payload.aspect_ratio,
            reference_image_data_url=payload.reference_image_data_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
