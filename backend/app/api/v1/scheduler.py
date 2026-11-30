from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.ai.scheduler import background_scheduler

router = APIRouter(prefix="/scheduler", tags=["Scheduled Background Agents"])


class CreateScheduledAgentRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    prompt: str = Field(..., min_length=3, max_length=8000)
    mode: Literal["chat", "deep_research", "council"] = Field(default="chat")
    interval_minutes: int = Field(default=60, ge=5, le=10080)
    model_slug: str = Field(default="lumo-pro")


@router.get("/tasks")
async def list_scheduled_tasks():
    return {
        "worker_running": background_scheduler.is_running,
        "tasks": background_scheduler.list_tasks(),
    }


@router.post("/tasks")
async def create_scheduled_task(payload: CreateScheduledAgentRequest):
    task = background_scheduler.create_task(
        name=payload.name,
        prompt=payload.prompt,
        mode=payload.mode,
        interval_minutes=payload.interval_minutes,
        model_slug=payload.model_slug,
    )
    return {"status": "CREATED", "task": task.to_dict()}


@router.post("/tasks/{task_id}/run")
async def run_scheduled_task_now(task_id: str):
    if not background_scheduler.get_task(task_id):
        raise HTTPException(status_code=404, detail="Scheduled agent task not found.")
    record = await background_scheduler.execute_task(task_id)
    if not record:
        raise HTTPException(status_code=409, detail="Task is already running.")
    task = background_scheduler.get_task(task_id)
    return {
        "status": record.status,
        "run": record.to_dict(),
        "task": task.to_dict() if task else None,
    }


@router.patch("/tasks/{task_id}/toggle")
async def toggle_scheduled_task(task_id: str):
    task = background_scheduler.toggle_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Scheduled agent task not found.")
    return {"status": "UPDATED", "task": task.to_dict()}


@router.delete("/tasks/{task_id}")
async def delete_scheduled_task(task_id: str):
    deleted = background_scheduler.delete_task(task_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Scheduled agent task not found.")
    return {"status": "DELETED", "task_id": task_id}
