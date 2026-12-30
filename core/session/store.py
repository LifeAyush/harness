"""EventStore: append-only storage for run events.

The invariant (docs/phase2.md §2) is that ``(session_id, sequence_number)`` is
unique and gap-free: the next append for a session must carry exactly the next
sequence number. That makes ordering explicit, lets a writer detect a
concurrent writer, and keeps replay deterministic. The SQLite store backs the rule
with a primary key; a PostgreSQL store (docs/phase2.md) would do likewise.
"""

from __future__ import annotations

import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.session.events import Event, EventAdapter, SessionCompleted, SessionCreated


class SequenceError(ValueError):
    """An append did not carry the next sequence number for its session."""


class SequenceGapError(SequenceError):
    """The event skipped ahead: sequence_number is greater than the next expected."""


class SequenceRewriteError(SequenceError):
    """The event reuses a sequence number that is already stored."""


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    task: str
    events: int
    last_event_at: datetime
    stop_reason: str | None  # None: not finished, so it can still be resumed


class EventStore(ABC):
    @abstractmethod
    def append(self, event: Event) -> None:
        """Append ``event``. Raises SequenceError unless it is the next one for its session."""

    @abstractmethod
    def read(self, session_id: str) -> list[Event]:
        """All events for the session in sequence order; empty if it has none."""

    @abstractmethod
    def sessions(self) -> list[SessionInfo]:
        """Every session in the store, the one with the oldest last event first."""

    @abstractmethod
    def delete(self, session: SessionInfo) -> bool:
        """Delete the whole session. False, and nothing deleted, if its log has
        changed since ``session`` was read. Single events can't be deleted."""


class SQLiteEventStore(EventStore):
    """Durable store on the standard-library ``sqlite3``.

    One table keyed by ``(session_id, sequence_number)``; the event is stored as
    JSON. Rows are never updated, and only ``delete`` removes them, a whole
    session at a time. The PRIMARY KEY means a second writer
    racing for the same sequence number fails instead of overwriting. The default
    path keeps the database in memory, for tests.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS events ("
            " session_id TEXT NOT NULL,"
            " sequence_number INTEGER NOT NULL,"
            " type TEXT NOT NULL,"
            " payload TEXT NOT NULL,"
            " PRIMARY KEY (session_id, sequence_number))"
        )

    def append(self, event: Event) -> None:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute(
                    "SELECT COUNT(*) FROM events WHERE session_id = ?", (event.session_id,)
                ).fetchone()
                expected = row[0]
                if event.sequence_number < expected:
                    raise SequenceRewriteError(
                        f"session {event.session_id!r}: sequence {event.sequence_number} already stored (next is {expected})"
                    )
                if event.sequence_number > expected:
                    raise SequenceGapError(
                        f"session {event.session_id!r}: sequence {event.sequence_number} skips ahead (next is {expected})"
                    )
                self._db.execute(
                    "INSERT INTO events (session_id, sequence_number, type, payload) VALUES (?, ?, ?, ?)",
                    (event.session_id, event.sequence_number, event.type, event.model_dump_json()),
                )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def read(self, session_id: str) -> list[Event]:
        with self._lock:
            rows = self._db.execute(
                "SELECT payload FROM events WHERE session_id = ? ORDER BY sequence_number", (session_id,)
            ).fetchall()
        return [EventAdapter.validate_json(r[0]) for r in rows]

    def sessions(self) -> list[SessionInfo]:
        with self._lock:
            rows = self._db.execute(
                "SELECT first.payload, last.payload FROM"
                " (SELECT session_id, MIN(sequence_number) AS lo, MAX(sequence_number) AS hi FROM events GROUP BY session_id) s"
                " JOIN events first ON first.session_id = s.session_id AND first.sequence_number = s.lo"
                " JOIN events last ON last.session_id = s.session_id AND last.sequence_number = s.hi"
            ).fetchall()
        found = []
        for row in rows:
            first, last = (EventAdapter.validate_json(payload) for payload in row)
            found.append(
                SessionInfo(
                    session_id=last.session_id,
                    task=first.task if isinstance(first, SessionCreated) else "",
                    events=last.sequence_number + 1,
                    last_event_at=last.created_at,
                    stop_reason=last.stop_reason if isinstance(last, SessionCompleted) else None,
                )
            )
        return sorted(found, key=lambda s: s.last_event_at)

    def delete(self, session: SessionInfo) -> bool:
        with self._lock:
            # One statement, so it is atomic: no event can slip in between the check and the delete.
            done = self._db.execute(
                "DELETE FROM events WHERE session_id = ?1"
                " AND (SELECT COUNT(*) FROM events WHERE session_id = ?1) = ?2",
                (session.session_id, session.events),
            )
            return done.rowcount > 0

    def compact(self) -> None:
        """Give the space of deleted sessions back to the disk."""
        with self._lock:
            self._db.execute("VACUUM")

    def close(self) -> None:
        with self._lock:
            self._db.close()
