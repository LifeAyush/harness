import pytest

from core.agent.loop import Limits, run
from core.model.scripted import DemoModel, ScriptedModel, answer, call, calls
from core.session import (
    IncompleteRunError,
    InMemoryEventStore,
    SessionCreated,
    SQLiteEventStore,
    UnknownRunError,
    replay,
)
from core.tools.registry import ToolRegistry
from tests.conftest import Boom, Echo


def live_result(state) -> dict:
    """The parts of a live run that the event log must be able to reproduce."""
    return {
        "answer": state.answer,
        "stop_reason": state.stop_reason.value,
        "error": state.error,
        "iterations": state.iteration,
        "usage": {"prompt": state.usage.prompt_tokens, "completion": state.usage.completion_tokens},
        "steps": [{"index": s.index, "kind": s.kind, "data": s.data} for s in state.steps],
    }


def replayed_result(r) -> dict:
    return {
        "answer": r.answer,
        "stop_reason": r.stop_reason,
        "error": r.error,
        "iterations": r.iterations,
        "usage": r.usage,
        "steps": r.steps,
    }


async def test_replay_equals_original_for_demo_run(fs_registry):
    store = InMemoryEventStore()
    state = await run("Find all Python files and tell me which contain FastAPI endpoints.", DemoModel(), fs_registry, store=store)
    replayed = replay(store, state.session_id)
    assert replayed_result(replayed) == live_result(state)
    assert replayed.run_id == state.session_id
    assert "app/main.py" in replayed.answer


async def test_replay_equals_original_for_scripted_run_with_tools():
    registry = ToolRegistry()
    registry.register(Echo())
    model = ScriptedModel([calls(call("echo", text="hi"), call("echo", text="there")), answer("done")])
    store = InMemoryEventStore()
    state = await run("say it", model, registry, store=store)
    replayed = replay(store, state.session_id)
    assert replayed_result(replayed) == live_result(state)
    assert [s["kind"] for s in replayed.steps] == ["model", "tool", "tool", "model"]


async def test_replay_keeps_failed_tool_calls():
    registry = ToolRegistry()
    registry.register(Boom())
    model = ScriptedModel([calls(call("boom")), answer("it failed")])
    store = InMemoryEventStore()
    state = await run("go", model, registry, store=store)
    replayed = replay(store, state.session_id)
    assert replayed_result(replayed) == live_result(state)
    assert replayed.steps[1]["data"]["is_error"] is True


async def test_replay_of_a_run_that_hit_its_limit():
    registry = ToolRegistry()
    registry.register(Echo())
    model = ScriptedModel([calls(call("echo", text="a")), calls(call("echo", text="b"))])
    store = InMemoryEventStore()
    state = await run("loop", model, registry, Limits(max_iterations=2), store=store)
    replayed = replay(store, state.session_id)
    assert replayed.stop_reason == "max_iterations" and replayed.answer is None
    assert replayed_result(replayed) == live_result(state)


async def test_replay_from_a_reopened_sqlite_file(tmp_path, fs_registry):
    db = tmp_path / "events.db"
    store = SQLiteEventStore(db)
    state = await run("Find all Python files and tell me which contain FastAPI endpoints.", DemoModel(), fs_registry, store=store)
    store.close()
    reopened = SQLiteEventStore(db)
    try:
        assert replayed_result(replay(reopened, state.session_id)) == live_result(state)
    finally:
        reopened.close()


def test_replay_unknown_run_raises():
    with pytest.raises(UnknownRunError):
        replay(InMemoryEventStore(), "nope")


def test_replay_run_without_completion_raises():
    store = InMemoryEventStore()
    store.append(SessionCreated(session_id="r", sequence_number=0, task="t", system_prompt="s"))
    with pytest.raises(IncompleteRunError):
        replay(store, "r")
