"""HTTP entry point.

  HARNESS_MODEL  demo (default) or openai
  HARNESS_ROOT   directory the filesystem tools may read (default: current directory)
  HARNESS_EVENT_STORE  memory (default) or sqlite
  HARNESS_EVENT_DB     SQLite file for the sqlite store (default: harness-events.db)

  uvicorn apps.api.main:app
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from apps.factory import build_model, build_registry, build_store
from core.agent.loop import Limits, run


class RunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=8000)
    max_iterations: int = Field(10, ge=1, le=50)
    timeout_s: float = Field(120.0, gt=0, le=600)


class RunResponse(BaseModel):
    run_id: str
    answer: str | None
    stop_reason: str
    error: str | None
    iterations: int
    usage: dict[str, int]
    steps: list[dict[str, Any]]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = build_model(os.environ.get("HARNESS_MODEL", "demo"))
    app.state.registry = build_registry(os.environ.get("HARNESS_ROOT", "."))
    app.state.store = build_store(os.environ.get("HARNESS_EVENT_STORE", "memory"), os.environ.get("HARNESS_EVENT_DB"))
    yield
    await app.state.model.aclose()
    close = getattr(app.state.store, "close", None)
    if close:
        close()


app = FastAPI(title="harness", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health(request: Request):
    return {"status": "ok", "model": request.app.state.model.name, "tools": request.app.state.registry.names()}


@app.post("/v1/runs", response_model=RunResponse)
async def create_run(body: RunRequest, request: Request):
    state = await run(
        body.task,
        request.app.state.model,
        request.app.state.registry,
        Limits(max_iterations=body.max_iterations, timeout_s=body.timeout_s),
        store=request.app.state.store,
    )
    return RunResponse(
        run_id=state.session_id,
        answer=state.answer,
        stop_reason=state.stop_reason.value,
        error=state.error,
        iterations=state.iteration,
        usage={"prompt": state.usage.prompt_tokens, "completion": state.usage.completion_tokens},
        steps=[s.to_dict() for s in state.steps],
    )


@app.get("/v1/runs/{run_id}/events")
async def get_run_events(run_id: str, request: Request):
    """The run's events in sequence order. 404 if the store has none for this id."""
    events = request.app.state.store.read(run_id)
    if not events:
        raise HTTPException(status_code=404, detail=f"no events for run {run_id!r}")
    return {"run_id": run_id, "events": [e.model_dump(mode="json") for e in events]}
