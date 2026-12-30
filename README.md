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
- **Event log** ([core/session/](core/session/), [docs/phase2.md](docs/phase2.md)). Each run appends typed events (`session_created`, `model_call_*`, `tool_call_*`, `session_resumed`, `session_completed` with the stop reason) to an `EventStore`. Every run is saved to a SQLite file, `harness-events.db` in the current folder unless `--event-db` says otherwise.
- **Replay** ([core/session/replay.py](core/session/replay.py)). `replay(store, run_id)` rebuilds a run's result (answer, stop reason, error, iteration count, token usage and step trace) from its stored events alone, without calling a model or a tool. Tests check that the replayed result equals the live one for demo and scripted runs, including failed tool calls, broken tool arguments, a failed model call, a run that hit its limit, and a SQLite file reopened after the run. The replayed trace has no per-step timings, since the log doesn't store them.
- **Resume** ([core/agent/resume.py](core/agent/resume.py)). A run that was killed can be carried on from its SQLite log: the model's context is rebuilt from the events and the loop continues under the run's original call and token limits. If the process died while a tool was running, the log can't tell whether the tool took effect. Tools marked safe to repeat, such as the two filesystem tools, run again; for any other, resume stops and asks you to check its side effects, then re-run or skip it. Tests resume from every point in a run and after a real SIGKILL.
- **CLI** ([apps/cli.py](apps/cli.py)). `python -m apps.cli` runs a task and prints the step trace, the stop reason, token usage and the answer. `resume` carries on an interrupted run, and `clean` deletes old ones.

Not verified yet: a live run against a real model. The provider is tested against a mocked HTTP transport only, and resume only with scripted models.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

Example task from [docs/phase1.md](docs/phase1.md), with the keyless demo model:

```console
$ python -m apps.cli "Find the Python files outside tests/ that define tools the model can call, and list each tool's name." --root .
run 5b0c… · events in harness-events.db

[ 0] model  #1 → filesystem.list({"pattern": "**/*.py"})
[ 1] tool   filesystem.list: apps/__init__.py ⏎ apps/cli.py ⏎ apps/factory.py ⏎ core/__init__.py ⏎ …
[ 2] model  #2 → filesystem.read ×21
[ 3] tool   filesystem.read: # apps/__init__.py ⏎
…
stop: final_answer · 3 model calls · ~16941 tokens

These files define tools the model can call:
- core/tools/filesystem.py: filesystem.list, filesystem.read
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
python -m apps.cli resume RUN_ID --root .   # same --root, --model and --event-db as the run
```

Delete old runs. It lists them and asks first, and keeps unfinished runs unless you add `--include-unfinished`:

```bash
python -m apps.cli clean                  # finished runs older than 30 days
python -m apps.cli clean --older-than 7
```

Saved runs include the contents of every file the tools read, so treat `harness-events.db` as you would those files.

## Layout

```text
core/agent/    run loop, resume, per-run state and step trace
core/model/    ModelProvider interface, OpenAI-compatible, scripted and demo models
core/session/  event types, SQLite store, history and replay
core/tools/    Tool interface, registry, filesystem tools
apps/          CLI
docs/          architecture overview and the eight phases
tests/         loop, tools, provider, events, replay, resume and cleanup tests
```

## License

MIT

---

Building something similar, or stuck on an agent loop or tool calling? Happy to dig in with you: [grab 30 min](https://cal.com/ayush-patil-s2zg3v/30min).
