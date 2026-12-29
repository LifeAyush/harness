"""Event-sourced sessions (docs/phase2.md): a run is an ordered, append-only event log."""

from core.session.events import (
    Event,
    EventAdapter,
    ModelCallCompleted,
    ModelCallRequested,
    RunLimits,
    SessionCompleted,
    SessionCreated,
    ToolCallCompleted,
    ToolCallFailed,
    ToolCallRequested,
)
from core.session.replay import IncompleteRunError, ReplayedRun, UnknownRunError, rebuild, replay
from core.session.store import (
    EventStore,
    InMemoryEventStore,
    SequenceError,
    SequenceGapError,
    SequenceRewriteError,
    SQLiteEventStore,
)

__all__ = [
    "Event",
    "EventAdapter",
    "EventStore",
    "IncompleteRunError",
    "ReplayedRun",
    "RunLimits",
    "UnknownRunError",
    "rebuild",
    "replay",
    "InMemoryEventStore",
    "ModelCallCompleted",
    "ModelCallRequested",
    "SequenceError",
    "SequenceGapError",
    "SequenceRewriteError",
    "SQLiteEventStore",
    "SessionCompleted",
    "SessionCreated",
    "ToolCallCompleted",
    "ToolCallFailed",
    "ToolCallRequested",
]
