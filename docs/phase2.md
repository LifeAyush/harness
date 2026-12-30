# Phase 2 — Event-Sourced Sessions

- **Status:** Completion criteria met with SQLite and the scripted models. Not tried with a live model
- **Goal:** Move from an ephemeral agent to a persistent runtime.
- **Prev:** [phase1.md](phase1.md) · **Next:** [phase3.md](phase3.md)

## 1. Objective

Replace “session = giant JSON object” with “session = ordered event log”:

```text
Session
   │
   ├── Event
   ├── Event
   ├── Event
   ├── Event
   └── Event
```

Storage starts with PostgreSQL.

## 2. Core Entities

```text
sessions
---------
id
user_id
status
created_at
updated_at

events
------
id
session_id
sequence_number
type
payload
created_at
```

Related tables introduced here: `sessions`, `events`, `tool_calls`, `agents`.

Critical constraint:

```text
(session_id, sequence_number) UNIQUE
```

This enforces ordering, enables idempotent appends, and makes replay deterministic.

Early code surface:

```text
core/session/models.py      # sessions, events, tool_calls, agents
core/session/repository.py  # append, load, resume helpers
core/session/events.py      # event types + payload schemas
```

## 3. Event Examples

```json
{
  "type": "user_message",
  "session_id": "abc",
  "content": "Find FastAPI endpoints"
}
```

```json
{
  "type": "model_response",
  "session_id": "abc",
  "tool_calls": []
}
```

```json
{
  "type": "tool_call",
  "session_id": "abc",
  "tool": "filesystem.read",
  "arguments": {}
}
```

```json
{
  "type": "tool_result",
  "session_id": "abc",
  "result": []
}
```

Minimum event taxonomy: `user_message`, `model_response`, `tool_call`, `tool_result`, plus session lifecycle events (`session_created`, `session_resumed`, `session_completed`, `session_failed`).

### Implemented so far

- `core/session/events.py`: typed pydantic events (`session_created`, `model_call_requested/completed`, `tool_call_requested/completed/failed`, `session_completed` with its stop reason). Each carries `session_id`, `sequence_number` (from 0) and a UTC timestamp.
- `core/session/store.py`: the `EventStore` interface. Appends must carry the next `sequence_number`; gaps and rewrites are rejected, mirroring the planned `(session_id, sequence_number)` UNIQUE constraint.
- `core/session/store.py` also has `SQLiteEventStore` (standard-library `sqlite3`, no new dependency): one `events` table with `PRIMARY KEY (session_id, sequence_number)`, the event stored as JSON. It is the only store. An in-memory one was the default at first, but a killed run was then lost, so it was removed.
- `core/agent/loop.py` appends every step to the `EventStore` it is given, under a `session_id` that the CLI prints as the run id. The store is a required argument, so no caller can lose events by accident. The step trace the CLI prints is still built the Phase 1 way, alongside the events.
- Config: every CLI run is saved to `harness-events.db` in the current folder, or the file given with `--event-db`.
- Deviation from the plan above: storage starts with SQLite instead of PostgreSQL, so the log persists without an external service or a new dependency. The `EventStore` interface is the same, so a PostgreSQL store can slot in later.
- `core/session/replay.py`: `replay(store, run_id)` folds a run's events into a `ReplayedRun` (answer, stop reason, error, iterations, token usage, step trace) without calling a model or a tool. It raises `UnknownRunError` for a run with no events and `IncompleteRunError` for one with no `session_completed`. The step trace has `index`, `kind` and `data` but no `started_at`/`duration_ms`, because the log keeps only an event timestamp, not per-step timing. Tests assert the replayed result equals the live one.
- What the log keeps so a run can be rebuilt faithfully: replay counts a model call when it is requested, so one that failed or timed out counts as it does live; arguments that were not a JSON object stay `null`, with the parse error in `arguments_error`; `session_created` carries the run's limits (absent in older logs, which still load).
- `core/session/history.py`: `read_history` folds the events into the model's context, the call and token counts, the step trace and the tool calls still waiting for a result. Replay and resume both use it. Tool calls are matched to outcomes by position in the latest model turn, because call ids can repeat.
- `core/agent/resume.py`: `resume(session_id, model, registry, store)` appends `session_resumed`, finishes the tool calls left over from the last model turn, and enters the normal loop. The sequence number makes that append a claim: of two processes resuming one run, only one can write it, and a process that was only slow fails at its next write.
- A tool call that was started and has no outcome may already have run, and the log can't tell. Tools declare `safe_to_repeat` (default no; the two filesystem tools say yes). A safe one runs again. For any other, `resume` writes nothing and raises, naming the tool and its arguments, and the user checks its side effects and chooses to re-run or skip. The choice names one call by its sequence number, so it can't be applied to a later one. A skip is logged as a failed call that tells the model the outcome is unknown.
- Model calls and tokens used before the interruption count against the run's own limits; the timeout starts again. A model call that was interrupted counts as a call, but its tokens are unknown and aren't counted.
- CLI: `python -m apps.cli resume RUN_ID`, and the run id is printed before a run starts. It asks on a terminal; without one it exits with code 3 and prints the `--rerun-tool N` and `--skip-tool N` commands.
- Cleanup: `python -m apps.cli clean` deletes whole runs whose last event is older than `--older-than` days (default 30), after listing them and asking. Unfinished runs are kept unless `--include-unfinished` is given, because they can be resumed. A run whose log changed after it was listed is kept. Single events are never edited or deleted, and nothing is deleted automatically.
- The HTTP API from Phase 1, and its events endpoint, were removed: only the CLI is needed for now. Phase 8 can add one back.
- Tests cut a finished run's log after every event and resume each one, and kill a real process with SIGKILL inside a tool before resuming it from SQLite.
- Deviations from the plan above: the code is in `events.py`, `store.py`, `history.py` and `replay.py`, not `models.py` and `repository.py`; there is one `events` table, with no `sessions`, `tool_calls` or `agents`; a failed run ends in `session_completed` with a stop reason, not `session_failed`.
- Not yet: PostgreSQL; restarting a run that already has a stop reason. The model, tools and root directory aren't in the log, so the caller must pass the ones the run started with. Nothing stops an outside effect from happening twice if the user re-runs a tool that did finish, or if the model asks again for one that was skipped; idempotency keys are Phase 3. A run cancelled from outside looks the same in the log as a crash, and can be resumed.

## 4. Core Flow

Crash scenario without persistence:

```text
User
 ↓
LLM
 ↓
Tool
 ↓
Tool Result
 ↓
💥
```

Recovery with event sourcing:

```mermaid
flowchart TB
    Load[Load events] --> Recon[Reconstruct state]
    Recon --> Cont[Continue agent]
```

```text
Load events
     ↓
Reconstruct state
     ↓
Continue agent
```

Append path:

```text
Create session
      ↓
Execute agent
      ↓
Persist events
      ↓
Crash
      ↓
Restart
      ↓
Load events
      ↓
Resume execution
```

Implementation notes:

- Append events in a transaction with the state transition.
- Use `(session_id, sequence_number)` for optimistic concurrency.
- Make tool-result application idempotent so replay is safe.
- Rebuild Phase 1 loop context from the event log rather than in-memory state.

## 5. What This Introduces

- event sourcing
- ordered events
- persistence
- transactions
- idempotency
- recovery
- replay
- session resumption

## 6. Completion Criteria

We can:

- [x] create a session
- [x] execute the agent with every important step persisted
- [x] crash mid-run (process kill)
- [x] restart and load events (SQLite store; `replay` and `resume` read them back)
- [x] resume execution without duplicating tool effects (a tool that may already have run is repeated only if it is marked safe or the user says so)
- [x] reconstruct context for the model from events alone

## 7. Exit Criteria / Unlocks

- No agent progress exists only in memory.
- Phase 3 workers can consume and produce events independently of the agent process.
