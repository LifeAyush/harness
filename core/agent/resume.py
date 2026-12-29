"""Carry on a run that was interrupted (docs/phase2.md §4).

The log is the only input: events → context, counts and unfinished tool calls →
the normal loop, appending to the same log.

The hard case is a tool call that was started and has no outcome. The process
may have died before, during or after the tool's work, and the log can't tell
which. A tool marked ``safe_to_repeat`` is simply run again. For any other,
``resume`` raises UnfinishedToolError before writing anything, and the user
decides after checking what the tool did.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Literal

from core.agent.agent import AgentState, Step
from core.agent.loop import Limits, RunLog, finish, record_result
from core.model.interface import ModelProvider, ToolCall
from core.session.events import SessionResumed
from core.session.history import RunHistory, read_history
from core.session.store import EventStore, SequenceError
from core.tools.interface import ToolResult
from core.tools.registry import ToolRegistry


class ResumeError(Exception):
    """The run can't be resumed as asked. Nothing was written to its log."""


class RunFinishedError(ResumeError):
    """The run already has a stop reason."""


class ResumeConflictError(ResumeError):
    """Another process wrote to the run's log first."""


class StaleChoiceError(ResumeError):
    """The choice names a tool call that is no longer the unfinished one."""


class UnfinishedToolError(ResumeError):
    """A tool that isn't safe to repeat may already have run. The user must choose."""

    def __init__(self, run_id: str, call: ToolCall, sequence_number: int) -> None:
        self.run_id = run_id
        self.call = call
        self.sequence_number = sequence_number  # what a ToolChoice must name
        super().__init__(
            f"Run {run_id} stopped while this tool was running, so it may already have run:\n"
            f"\n  {call.name}({json.dumps(call.arguments)})\n\n"
            "Check for its side effects before you choose. For example, if the tool deletes a file, "
            "check whether the file is gone. Then either re-run the tool or skip it."
        )


@dataclass(frozen=True)
class ToolChoice:
    """The user's decision about one unfinished call.

    It names the call by the sequence number of its tool_call_requested event, so
    a decision about one call can never be applied to a later one.
    """

    action: Literal["rerun", "skip"]
    sequence_number: int


async def resume(
    session_id: str,
    model: ModelProvider,
    registry: ToolRegistry,
    store: EventStore,
    choice: ToolChoice | None = None,
) -> AgentState:
    """Continue run ``session_id`` to a stop reason.

    Iterations and tokens already used still count against the run's own limits;
    the timeout starts again. ``model`` and ``registry`` are not in the log, so
    the caller must pass the ones the run started with.
    """
    history = read_history(session_id, store.read(session_id))
    if history.completed is not None:
        raise RunFinishedError(f"run {session_id} already finished ({history.completed.stop_reason})")
    _check_unfinished_tool(history, registry, choice)

    log = RunLog(store, session_id, history.next_sequence)
    try:
        # Claims the run: of two processes that read the same log, only one can
        # append this sequence number.
        log.emit(SessionResumed, choice=choice.action if choice else None)
    except SequenceError as exc:
        raise ResumeConflictError(f"run {session_id} is being continued by another process") from exc

    state = AgentState(
        task=history.task,
        messages=history.messages,
        iteration=history.iterations,
        usage=history.usage,
        steps=[Step(s["index"], s["kind"], None, None, s["data"]) for s in history.steps],
        session_id=session_id,
    )
    waiting = history.waiting
    if choice is not None and choice.action == "skip":
        skipped, *waiting = waiting
        record_result(skipped, _skipped(skipped), time.time(), state, log)
    # Logs written before limits were saved fall back to the defaults.
    limits = Limits(**history.limits.model_dump()) if history.limits else Limits()
    return await finish(state, model, registry, limits, log, waiting)


def _check_unfinished_tool(history: RunHistory, registry: ToolRegistry, choice: ToolChoice | None) -> None:
    if choice is not None and choice.sequence_number != history.started_at:
        raise StaleChoiceError(
            f"tool call {choice.sequence_number} is not the unfinished one in run {history.run_id}; "
            "resume again without a choice to see where it stopped"
        )
    if history.started_at is None or choice is not None:
        return
    call = history.waiting[0]
    if not registry.safe_to_repeat(call):
        raise UnfinishedToolError(history.run_id, call, history.started_at)


def _skipped(call: ToolCall) -> ToolResult:
    return ToolResult(
        f"{call.name} was interrupted and its outcome is unknown: it may or may not have taken effect. "
        "The user chose not to run it again.",
        is_error=True,
    )
