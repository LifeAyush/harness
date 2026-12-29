# harness

[![ci](https://github.com/LifeAyush/harness/actions/workflows/ci.yml/badge.svg)](https://github.com/LifeAyush/harness/actions/workflows/ci.yml)

An agent runtime built from first principles: the infrastructure that turns an LLM into an agent that uses tools, keeps state and stops reliably. No LangChain, no LangGraph. The loop, tool registry and provider boundary are written here, so each one can be understood and replaced.

```text
Agent capability ≈ model + harness + environment + state
```

**Status: Phase 2 of 8, event-sourced sessions (replay and resume work with the scripted models; not tried with a live one).** The roadmap is in [docs/overview.md](docs/overview.md). Later phases add tool workers, a Docker sandbox, a context engine, subagents, plugins and a distributed deployment.

## What works now

- **Agent loop** ([core/agent/loop.py](core/agent/loop.py)). Model → tool calls → results → model, until there's a final answer. Every run ends in one of: final answer, `max_iterations`, wall-clock timeout, token budget, or model error. Each model and tool call is recorded as a step and appended to an event log (see below).
- **Tools** ([core/tools](core/tools)). A tool is a name, a description, a pydantic input model and an async `run`. The input model provides both the JSON Schema the model sees and the validation, so they can't drift apart. The registry turns unknown tools, bad arguments, exceptions and timeouts into error results that go back to the model, which can then correct itself. Adding a tool is one `register` call; the loop doesn't change.
- **Filesystem tools.** `filesystem.list` and `filesystem.read`, confined to one root directory. Path traversal and symlinks out of the root are blocked, binary files are refused, and output is capped.
- **Model providers** ([core/model](core/model)):
  - `OpenAICompatibleProvider` works with DeepSeek (default), OpenAI, or any `/chat/completions` server with tool calling. It retries 429 and 5xx responses, and maps dotted tool names to wire-safe ones and back.
  - `ScriptedModel` replays fixed turns, for tests.
  - `DemoModel` follows a hard-coded plan for the example task, so everything runs without an API key. It pattern-matches source; it doesn't reason.
- **Event log** ([core/session/](core/session/), [docs/phase2.md](docs/phase2.md)). Each run appends typed events (`session_created`, `model_call_*`, `tool_call_*`, `session_resumed`, `session_completed` with the stop reason) to an `EventStore`. The default is in-memory; `HARNESS_EVENT_STORE=sqlite` (or `--event-store sqlite` on the CLI) persists them to a SQLite file.
- **Replay** ([core/session/replay.py](core/session/replay.py)). `replay(store, run_id)` rebuilds a run's result (answer, stop reason, error, iteration count, token usage and step trace) from its stored events alone, without calling a model or a tool. Tests check that the replayed result equals the live one for demo and scripted runs, including failed tool calls, broken tool arguments, a failed model call, a run that hit its limit, and a SQLite file reopened after the run. The replayed trace has no per-step timings, since the log doesn't store them.
- **Resume** ([core/agent/resume.py](core/agent/resume.py)). A run that was killed can be carried on from its SQLite log: the model's context is rebuilt from the events and the loop continues under the run's original call and token limits. If the process died while a tool was running, the log can't tell whether the tool took effect. Tools marked safe to repeat, such as the two filesystem tools, run again; for any other, resume stops and asks you to check its side effects, then re-run or skip it. Tests resume from every point in a run and after a real SIGKILL.
- **API and CLI.** `POST /v1/runs` and `python -m apps.cli` both return the answer, the stop reason, token usage and the full step trace (the API also returns a `run_id`). `GET /v1/runs/{run_id}/events` returns that run's events in order, or 404 for an unknown run. With the default in-memory store, runs are only readable until the process exits.

Not verified yet: a live run against a real model. The provider is tested against a mocked HTTP transport only, and resume only with scripted models.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

Example task from [docs/phase1.md](docs/phase1.md), with the keyless demo model:

```console
$ python -m apps.cli "Find all Python files and tell me which contain FastAPI endpoints" --root ../some-fastapi-project
run 5b0c…

[ 0] model  #1 → filesystem.list({"pattern": "**/*.py"})
[ 1] tool   filesystem.list: app/__init__.py ⏎ app/auth.py ⏎ app/main.py ⏎ app/routes/api.py ⏎ …
[ 2] model  #2 → filesystem.read ×17
[ 3] tool   filesystem.read: # app/__init__.py ⏎
…
stop: final_answer · 3 model calls · ~11523 tokens

These files define FastAPI endpoints:
- app/main.py
- app/routes/api.py
- app/routes/terminal.py
```

With a real model:

```bash
export HARNESS_API_KEY=...                            # DeepSeek by default
export HARNESS_BASE_URL=https://api.openai.com/v1     # optional: OpenAI or another compatible server
export HARNESS_MODEL_NAME=gpt-4o-mini                 # optional
python -m apps.cli "…" --model openai --root .
```

Resume an interrupted run (the run id is printed when it starts):

```bash
python -m apps.cli "…" --root . --event-store sqlite --event-db runs.db
python -m apps.cli resume RUN_ID --root . --event-db runs.db   # same --root and --model as the run
```

API:

```bash
HARNESS_MODEL=demo HARNESS_ROOT=. uvicorn apps.api.main:app
curl -s localhost:8000/v1/runs -H 'content-type: application/json' -d '{"task": "Which files define FastAPI routes?"}'
```

## Layout

```text
core/agent/    run loop, resume, per-run state and step trace
core/model/    ModelProvider interface, OpenAI-compatible, scripted and demo models
core/session/  event types, stores, history and replay
core/tools/    Tool interface, registry, filesystem tools
apps/          FastAPI app and CLI
docs/          architecture overview and the eight phases
tests/         loop, tools, provider, events, replay, resume and API tests
```

## License

MIT

---

Building something similar, or stuck on an agent loop or tool calling? Happy to dig in with you: [grab 30 min](https://cal.com/ayush-patil-s2zg3v/30min).
