"""Rebuild a run's result from its stored events alone (docs/phase2.md §4).

``replay`` reads the event log and folds it into the same result the live loop
returned: answer, stop reason, error, iteration count, token usage and the step
trace. It never calls a model or a tool. Step wall-clock timings are not part of
the log, so the replayed trace carries ``index``, ``kind`` and ``data`` only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.session.events import (
    Event,
    ModelCallCompleted,
    ModelCallRequested,
    SessionCompleted,
    ToolCallCompleted,
    ToolCallFailed,
    ToolCallRequested,
)
from core.session.store import EventStore


class UnknownRunError(LookupError):
    """The store has no events for this run id."""


class IncompleteRunError(ValueError):
    """The log has no session_completed event, so there is no final result yet."""


@dataclass
class ReplayedRun:
    run_id: str
    task: str
    answer: str | None
    stop_reason: str
    error: str | None
    iterations: int
    usage: dict[str, int]
    steps: list[dict[str, Any]] = field(default_factory=list)  # {index, kind, data}


def rebuild(run_id: str, events: list[Event]) -> ReplayedRun:
    """Fold an ordered event list into a ReplayedRun."""
    if not events:
        raise UnknownRunError(run_id)
    task = ""
    iterations = 0
    prompt = completion = 0
    steps: list[dict[str, Any]] = []
    pending: dict[str, ToolCallRequested] = {}
    done: SessionCompleted | None = None

    def add(kind: str, data: dict[str, Any]) -> None:
        steps.append({"index": len(steps), "kind": kind, "data": data})

    for ev in events:
        if ev.type == "session_created":
            task = ev.task
        elif isinstance(ev, ModelCallRequested):
            # The live loop counts a call when it is made, so one that failed or
            # was cut off by the run timeout counts too.
            iterations = ev.iteration
        elif isinstance(ev, ModelCallCompleted):
            prompt += ev.prompt_tokens
            completion += ev.completion_tokens
            add(
                "model",
                {
                    "iteration": ev.iteration,
                    "content": ev.content,
                    "tool_calls": ev.tool_calls,
                    "usage": {"prompt": ev.prompt_tokens, "completion": ev.completion_tokens},
                },
            )
        elif isinstance(ev, ToolCallRequested):
            pending[ev.call_id] = ev
        elif isinstance(ev, (ToolCallCompleted, ToolCallFailed)):
            req = pending.pop(ev.call_id, None)
            failed = isinstance(ev, ToolCallFailed)
            add(
                "tool",
                {
                    "call_id": ev.call_id,
                    "name": ev.name,
                    "arguments": req.arguments if req else None,
                    "is_error": failed,
                    "result": ev.error if failed else ev.result,
                },
            )
        elif isinstance(ev, SessionCompleted):
            done = ev
    if done is None:
        raise IncompleteRunError(run_id)
    return ReplayedRun(
        run_id=run_id,
        task=task,
        answer=done.answer,
        stop_reason=done.stop_reason,
        error=done.error,
        iterations=iterations,
        usage={"prompt": prompt, "completion": completion},
        steps=steps,
    )


def replay(store: EventStore, run_id: str) -> ReplayedRun:
    """Rebuild run ``run_id`` from ``store``. Raises UnknownRunError or IncompleteRunError."""
    return rebuild(run_id, store.read(run_id))
