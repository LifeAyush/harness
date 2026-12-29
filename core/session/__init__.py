"""Event-sourced sessions (docs/phase2.md): a run is an ordered, append-only event log."""

from core.session.events import (
    Event,
    EventAdapter,
    ModelCallCompleted,
    ModelCallRequested,
    RunLimits,
    SessionCompleted,
    SessionCreated,
    SessionResumed,
    ToolCallCompleted,
    ToolCallFailed,
    ToolCallRequested,
)
from core.session.history import InvalidLogError, RunHistory, UnknownRunError, read_history
from core.session.replay import IncompleteRunError, ReplayedRun, rebuild, replay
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
    "InvalidLogError",
    "ReplayedRun",
    "RunHistory",
    "RunLimits",
    "UnknownRunError",
    "read_history",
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
    "SessionResumed",
    "ToolCallCompleted",
    "ToolCallFailed",
    "ToolCallRequested",
]
