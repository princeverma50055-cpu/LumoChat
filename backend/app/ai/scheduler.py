from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
import time
from typing import Any, Dict, List, Literal, Optional
import uuid

from app.ai.client import ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.council import council_engine
from app.ai.deep_research import deep_research_engine
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.scheduler")

AgentExecutionMode = Literal["chat", "deep_research", "council"]


@dataclass
class AgentRunRecord:
    run_id: str
    started_at: str
    finished_at: str
    status: str
    latency_ms: float
    output: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "output": self.output,
            "error": self.error,
        }


@dataclass
class ScheduledAgentTask:
    id: str
    name: str
    prompt: str
    mode: AgentExecutionMode
    interval_minutes: int
    model_slug: str
    enabled: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_run_at: Optional[str] = None
    next_run_at: Optional[str] = None
    run_count: int = 0
    is_running: bool = False
    last_status: str = "IDLE"
    last_output: str = ""
    last_error: Optional[str] = None
    history: List[AgentRunRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "prompt": self.prompt,
            "mode": self.mode,
            "interval_minutes": self.interval_minutes,
            "model_slug": self.model_slug,
            "enabled": self.enabled,
            "created_at": self.created_at,
            "last_run_at": self.last_run_at,
            "next_run_at": self.next_run_at,
            "run_count": self.run_count,
            "is_running": self.is_running,
            "last_status": self.last_status,
            "last_output": self.last_output,
            "last_error": self.last_error,
            "history": [r.to_dict() for r in self.history[-10:]],
        }


class BackgroundAgentScheduler:
    """
    Lightweight async cron-like scheduler for LUMO autonomous background agents.
    Runs inside FastAPI lifespan without requiring external broker infrastructure.
    """

    def __init__(self, poll_interval_sec: int = 15, max_concurrent: int = 2) -> None:
        self.poll_interval_sec = poll_interval_sec
        self._tasks: Dict[str, ScheduledAgentTask] = {}
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()
        self._sem = asyncio.Semaphore(max_concurrent)

    @property
    def is_running(self) -> bool:
        return self._worker_task is not None and not self._worker_task.done()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._worker_task = asyncio.create_task(self._loop(), name="lumo-agent-scheduler")
        logger.info("LUMO Background Agent Scheduler started (poll=%ss).", self.poll_interval_sec)

    async def stop(self) -> None:
        if not self._worker_task:
            return
        self._stop_event.set()
        self._worker_task.cancel()
        try:
            await self._worker_task
        except asyncio.CancelledError:
            pass
        self._worker_task = None
        logger.info("LUMO Background Agent Scheduler stopped.")

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                now = datetime.now(timezone.utc)
                for task in list(self._tasks.values()):
                    if not task.enabled or task.is_running or not task.next_run_at:
                        continue
                    due_at = datetime.fromisoformat(task.next_run_at)
                    if now >= due_at:
                        asyncio.create_task(self.execute_task(task.id))
            except Exception as exc:
                logger.warning("Scheduler tick error: %s", exc)

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_sec)
            except asyncio.TimeoutError:
                continue

    def create_task(
        self,
        name: str,
        prompt: str,
        mode: AgentExecutionMode = "chat",
        interval_minutes: int = 60,
        model_slug: str = "lumo-pro",
    ) -> ScheduledAgentTask:
        safe_interval = max(5, min(interval_minutes, 10080))  # 5 mins to 7 days
        now = datetime.now(timezone.utc)
        task_id = f"agent-{uuid.uuid4().hex[:10]}"
        task = ScheduledAgentTask(
            id=task_id,
            name=name.strip()[:120],
            prompt=prompt.strip()[:8000],
            mode=mode,
            interval_minutes=safe_interval,
            model_slug=model_slug.strip() or "lumo-pro",
            enabled=True,
            next_run_at=(now + timedelta(minutes=safe_interval)).isoformat(),
        )
        self._tasks[task_id] = task
        return task

    def list_tasks(self) -> List[Dict[str, Any]]:
        ordered = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)
        return [t.to_dict() for t in ordered]

    def get_task(self, task_id: str) -> Optional[ScheduledAgentTask]:
        return self._tasks.get(task_id)

    def toggle_task(self, task_id: str) -> Optional[ScheduledAgentTask]:
        task = self._tasks.get(task_id)
        if not task:
            return None
        task.enabled = not task.enabled
        if task.enabled:
            task.next_run_at = (
                datetime.now(timezone.utc) + timedelta(minutes=task.interval_minutes)
            ).isoformat()
        return task

    def delete_task(self, task_id: str) -> bool:
        return self._tasks.pop(task_id, None) is not None

    async def _run_chat_mode(self, prompt: str, model_slug: str) -> str:
        model = model_registry.get_model(model_slug)
        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()

        payload = {
            "model": model.resolve_upstream_model(),
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a LUMO Scheduled Background Agent. Execute the recurring task "
                        "clearly, concisely, and in structured Markdown with actionable takeaways."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.35,
            "max_tokens": min(2048, model.max_output_tokens),
            "stream": False,
        }
        resp = await http_client.post(url, json=payload, timeout=120.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True))
        if resp.status_code >= 400:
            raise RuntimeError(f"Inference server returned HTTP {resp.status_code}")
        raw = str(((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        flt = ThinkTagStreamFilter()
        return (flt.feed(raw) + flt.flush()).strip()

    async def execute_task(self, task_id: str) -> Optional[AgentRunRecord]:
        task = self._tasks.get(task_id)
        if not task or task.is_running:
            return None

        async with self._sem:
            task.is_running = True
            task.last_status = "RUNNING"
            run_id = f"run-{uuid.uuid4().hex[:8]}"
            started_dt = datetime.now(timezone.utc)
            t0 = time.perf_counter()

            output_text = ""
            error_text: Optional[str] = None
            status_label = "SUCCESS"

            try:
                if not ai_client.is_configured():
                    status_label = LumoErrorCode.MODEL_NOT_CONFIGURED.value
                    error_text = (
                        "MODEL_NOT_CONFIGURED — Connect a self-hosted inference server "
                        "(LUMO_INFERENCE_BASE_URL) to run scheduled background agents."
                    )
                elif task.mode == "deep_research":
                    chunks: List[str] = []
                    async for evt in deep_research_engine.run_stream(
                        query=task.prompt, depth="quick", model_slug=task.model_slug
                    ):
                        if evt.get("event") == "token":
                            chunks.append(str(evt.get("data", {}).get("delta", "")))
                        elif evt.get("event") == "error":
                            status_label = str(evt.get("data", {}).get("code", "ERROR"))
                            error_text = str(evt.get("data", {}).get("error", "Deep research error"))
                    output_text = "".join(chunks).strip()
                elif task.mode == "council":
                    chunks = []
                    async for evt in council_engine.run_stream(
                        prompt=task.prompt, preset="strategy", model_slug=task.model_slug
                    ):
                        if evt.get("event") == "token":
                            chunks.append(str(evt.get("data", {}).get("delta", "")))
                        elif evt.get("event") == "error":
                            status_label = str(evt.get("data", {}).get("code", "ERROR"))
                            error_text = str(evt.get("data", {}).get("error", "Council error"))
                    output_text = "".join(chunks).strip()
                else:
                    output_text = await self._run_chat_mode(task.prompt, task.model_slug)
            except Exception as exc:
                status_label = "FAILED"
                error_text = str(exc)

            finished_dt = datetime.now(timezone.utc)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            record = AgentRunRecord(
                run_id=run_id,
                started_at=started_dt.isoformat(),
                finished_at=finished_dt.isoformat(),
                status=status_label,
                latency_ms=latency_ms,
                output=output_text,
                error=error_text,
            )

            task.is_running = False
            task.run_count += 1
            task.last_run_at = finished_dt.isoformat()
            task.next_run_at = (
                finished_dt + timedelta(minutes=task.interval_minutes)
            ).isoformat()
            task.last_status = status_label
            task.last_output = output_text
            task.last_error = error_text
            task.history.append(record)
            if len(task.history) > 10:
                task.history = task.history[-10:]

            return record


background_scheduler = BackgroundAgentScheduler()
