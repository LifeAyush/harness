"""Rebuild where a run got to from its events alone (docs/phase2.md §4).

``read_history`` folds the ordered log into the context the model had seen, the
call and token counts, the step trace, and the tool calls still waiting for a
result. Replay reports it as a finished result; resume carries on from it. It
never calls a model or a tool.

Tool calls are matched to their outcomes by position within the latest model
turn. The loop runs a turn's calls in order, so position is exact, while call
ids come from the provider and can repeat across turns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.model.interface import Message, ToolCall, Usage
from core.session.events import (
    Event,
    ModelCallCompleted,
    ModelCallRequested,
    RunLimits,
    SessionCompleted,
    SessionCreated,
    ToolCallCompleted,
    ToolCallFailed,
    ToolCallRequested,
)


class UnknownRunError(LookupError):
    """The store has no events for this run id."""


class InvalidLogError(ValueError):
    """The events are not in an order the loop could have written."""


@dataclass
class RunHistory:
    run_id: str
    task: str
    limits: RunLimits | None  # None: written before limits were saved
    messages: list[Message]
    next_sequence: int
    iterations: int = 0
    usage: Usage = field(default_factory=Usage)
    steps: list[dict[str, Any]] = field(default_factory=list)  # {index, kind, data}
    waiting: list[ToolCall] = field(default_factory=list)  # calls of the latest turn with no outcome
    # Sequence number of the tool_call_requested event for waiting[0], if it was
    # started. Its outcome is missing, so it may or may not have run.
    started_at: int | None = None
    completed: SessionCompleted | None = None

    def _step(self, kind: str, data: dict[str, Any]) -> None:
        self.steps.append({"index": len(self.steps), "kind": kind, "data": data})


def read_history(run_id: str, events: list[Event]) -> RunHistory:
    if not events:
        raise UnknownRunError(run_id)
    first = events[0]
    if not isinstance(first, SessionCreated):
        raise InvalidLogError(f"run {run_id!r} does not start with session_created")
    h = RunHistory(
        run_id=run_id,
        task=first.task,
        limits=first.limits,
        messages=[Message("system", first.system_prompt), Message("user", first.task)],
        next_sequence=len(events),
    )
    for ev in events[1:]:
        if isinstance(ev, ModelCallRequested):
            # The live loop counts a call when it is made, so one that failed or
            # was interrupted counts too.
            h.iterations = ev.iteration
        elif isinstance(ev, ModelCallCompleted):
            h.usage = h.usage + Usage(ev.prompt_tokens, ev.completion_tokens)
            h.waiting = [ToolCall.from_dict(c) for c in ev.tool_calls]
            h.started_at = None
            h.messages.append(Message("assistant", ev.content, tuple(h.waiting)))
            h._step(
                "model",
                {
                    "iteration": ev.iteration,
                    "content": ev.content,
                    "tool_calls": ev.tool_calls,
                    "usage": {"prompt": ev.prompt_tokens, "completion": ev.completion_tokens},
                },
            )
        elif isinstance(ev, (ToolCallRequested, ToolCallCompleted, ToolCallFailed)):
            if not h.waiting or (h.waiting[0].id, h.waiting[0].name) != (ev.call_id, ev.name):
                raise InvalidLogError(f"run {run_id!r}: event {ev.sequence_number} does not match the next tool call")
            if isinstance(ev, ToolCallRequested):
                h.started_at = ev.sequence_number
                continue
            call = h.waiting.pop(0)
            h.started_at = None
            failed = isinstance(ev, ToolCallFailed)
            result = ev.error if failed else ev.result
            h.messages.append(Message("tool", result, tool_call_id=call.id, name=call.name))
            h._step(
                "tool",
                {"call_id": call.id, "name": call.name, "arguments": call.arguments, "is_error": failed, "result": result},
            )
        elif isinstance(ev, SessionCompleted):
            h.completed = ev
    return h
