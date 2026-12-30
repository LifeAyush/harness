"""Rebuild a run's result from its stored events alone (docs/phase2.md §4).

``replay`` returns the same result the live loop returned: answer, stop reason,
error, iteration count, token usage and the step trace. It never calls a model
or a tool. A run that was interrupted and resumed is one log, so it replays as
one run. Step wall-clock timings are not part of the log, so the replayed trace
carries ``index``, ``kind`` and ``data`` only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.session.events import Event
from core.session.history import read_history
from core.session.store import EventStore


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
    history = read_history(run_id, events)
    done = history.completed
    if done is None:
        raise IncompleteRunError(run_id)
    return ReplayedRun(
        run_id=run_id,
        task=history.task,
        answer=done.answer,
        stop_reason=done.stop_reason,
        error=done.error,
        iterations=history.iterations,
        usage={"prompt": history.usage.prompt_tokens, "completion": history.usage.completion_tokens},
        steps=history.steps,
    )


def replay(store: EventStore, run_id: str) -> ReplayedRun:
    """Rebuild run ``run_id`` from ``store``. Raises UnknownRunError or IncompleteRunError."""
    return rebuild(run_id, store.read(run_id))
