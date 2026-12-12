from __future__ import annotations

import hmac
import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, Field

from app.scheduler.ist_scheduler import ist_scheduler, parse_ist_schedule

router = APIRouter(prefix="/ist-scheduler", tags=["LUMO Persistent IST Scheduler"])


class CreateScheduleRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    conversation_id: str = Field(default="default-conv", max_length=120)
    prompt: str = Field(..., min_length=3, max_length=1000)
    title: Optional[str] = Field(default=None, max_length=140)
    hour_ist: Optional[int] = Field(default=None, ge=0, le=23)
    minute_ist: Optional[int] = Field(default=None, ge=0, le=59)
    webhook_url: Optional[str] = Field(default=None, max_length=500)


class ToggleScheduleRequest(BaseModel):
    status: str = Field(..., pattern="^(active|paused)$")


@router.get("/status")
async def scheduler_status(user_id: str = Query(default="default")) -> Dict[str, Any]:
    tasks = await ist_scheduler.list_tasks(user_id=user_id, limit=50)
    return {
        "ready": True,
        "active_tasks": sum(1 for t in tasks if t["status"] == "active"),
        "total_tasks": len(tasks),
        "storage": ist_scheduler.storage_status(),
    }


@router.get("/tasks")
async def list_scheduled_tasks(
    user_id: str = Query(default="default"),
    conversation_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    tasks = await ist_scheduler.list_tasks(
        user_id=user_id, conversation_id=conversation_id, limit=30
    )
    return {"tasks": tasks, "storage": ist_scheduler.storage_status()}


@router.post("/tasks")
async def create_scheduled_task(payload: CreateScheduleRequest) -> Dict[str, Any]:
    h = payload.hour_ist
    m = payload.minute_ist
    if h is None or m is None:
        parsed = parse_ist_schedule(payload.prompt)
        if parsed:
            h, m, _ = parsed
        else:
            h = 9 if h is None else h
            m = 0 if m is None else m

    task = await ist_scheduler.create_task(
        user_id=payload.user_id,
        conversation_id=payload.conversation_id,
        prompt=payload.prompt,
        hour_ist=h,
        minute_ist=m,
        title=payload.title,
        webhook_url=payload.webhook_url,
    )
    return {"ok": True, "task": task}


@router.patch("/tasks/{task_id}")
async def toggle_scheduled_task(task_id: str, payload: ToggleScheduleRequest) -> Dict[str, Any]:
    ok = await ist_scheduler.set_status(task_id, payload.status)
    if not ok:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return {"updated": True, "task_id": task_id, "status": payload.status}


@router.delete("/tasks/{task_id}")
async def delete_scheduled_task(task_id: str) -> Dict[str, Any]:
    ok = await ist_scheduler.delete_task(task_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return {"deleted": True, "task_id": task_id}


@router.post("/tasks/{task_id}/run-now")
async def run_scheduled_task_now(task_id: str) -> Dict[str, Any]:
    res = await ist_scheduler.tick_due_tasks(force_task_id=task_id)
    if res["executed_count"] == 0:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return {"ok": True, **res}


@router.post("/tick")
async def tick_scheduler_endpoint(
    x_scheduler_secret: Optional[str] = Header(default=None, alias="X-Scheduler-Secret"),
) -> Dict[str, Any]:
    """
    External cron wakeup endpoint (for GitHub Actions / cron-job.org on Render free tier).
    Protected by SCHEDULER_TICK_SECRET when set in Render environment.
    """
    expected = os.getenv("SCHEDULER_TICK_SECRET", "").strip()
    if expected:
        provided = (x_scheduler_secret or "").strip()
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=401, detail="Invalid X-Scheduler-Secret")
    return await ist_scheduler.tick_due_tasks()
