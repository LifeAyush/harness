import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from pydantic import BaseModel

import apps.cli as cli
from core.agent.agent import StopReason
from core.agent.loop import Limits, run
from core.agent.resume import (
    ResumeConflictError,
    RunFinishedError,
    StaleChoiceError,
    ToolChoice,
    UnfinishedToolError,
    resume,
)
from core.model.interface import Message, ModelProvider, ModelResponse, ToolCall, Usage
from core.model.scripted import DemoModel, ScriptedModel, answer, calls
from core.session import (
    InvalidLogError,
    SequenceRewriteError,
    ModelCallCompleted,
    ModelCallRequested,
    SessionCreated,
    SessionResumed,
    SQLiteEventStore,
    ToolCallCompleted,
    UnknownRunError,
    replay,
)
from core.tools.interface import Tool, ToolResult
from core.tools.registry import ToolRegistry
from tests.interrupted_run import CreateFile
from tests.test_replay import live_result, replayed_result

ROOT = Path(__file__).parent.parent


class Send(Tool):
    """Stands in for a tool with an outside effect. Not safe to repeat."""

    name = "send"
    description = "Send a message."

    class Input(BaseModel):
        text: str = "empty"

    def __init__(self, sent: list[str]):
        self.sent = sent

    async def run(self, args):
        self.sent.append(args.text)
        return ToolResult(f"sent {args.text}")


class SafeSend(Send):
    safe_to_repeat = True


class Plan(ModelProvider):
    """Chooses its turn from the context alone, so it behaves the same in a new
    process. Every call id is "same": resume must not rely on ids being unique."""

    name = "plan"

    def __init__(self):
        self.seen: list[list[Message]] = []

    async def complete(self, messages, tools):
        self.seen.append(list(messages))
        turn = sum(m.role == "assistant" for m in messages)
        texts = [["a", "b"], ["c"]]
        if turn < len(texts):
            reply = Message("assistant", None, tuple(ToolCall("same", "send", {"text": t}) for t in texts[turn]))
        else:
            reply = Message("assistant", "sent all")
        return ModelResponse(reply, Usage(10, 1))


async def finished_run(limits=Limits()):
    """(events, final state, last context the model saw) of an uninterrupted run."""
    store, model = SQLiteEventStore(), Plan()
    state = await run("send a, b and c", model, ToolRegistry([Send([])]), limits, store=store, session_id="r")
    return store.read("r"), state, model.seen[-1]


def cut(events, length):
    store = SQLiteEventStore()
    for e in events[:length]:
        store.append(e)
    return store


async def cut_in_first_tool():
    """A store whose log ends at the first tool_call_requested."""
    events, _, _ = await finished_run()
    at = next(e.sequence_number for e in events if e.type == "tool_call_requested")
    return cut(events, at + 1), at


EVENTS_IN_FULL_RUN = 14


@pytest.mark.parametrize("length", range(1, EVENTS_IN_FULL_RUN))
@pytest.mark.parametrize("ran", [True, False], ids=["tool-ran", "tool-did-not-run"])
async def test_resume_from_every_point(length, ran):
    events, original, last_context = await finished_run()
    assert len(events) == EVENTS_IN_FULL_RUN
    store = cut(events, length)
    last = events[length - 1]
    sent = [e.result.removeprefix("sent ") for e in events[:length] if isinstance(e, ToolCallCompleted)]
    in_tool = last.type == "tool_call_requested"
    if in_tool and ran:
        sent.append(last.arguments["text"])

    model, registry = Plan(), ToolRegistry([Send(sent)])
    choice = None
    if in_tool:
        with pytest.raises(UnfinishedToolError) as caught:
            await resume("r", model, registry, store)
        assert store.read("r") == events[:length]  # asking wrote nothing
        choice = ToolChoice("skip" if ran else "rerun", caught.value.sequence_number)
    state = await resume("r", model, registry, store, choice)

    assert (state.answer, state.stop_reason) == ("sent all", StopReason.FINAL_ANSWER)
    assert sent == ["a", "b", "c"]  # each effect exactly once
    assert replayed_result(replay(store, "r")) == live_result(state)
    # A model call that was interrupted counts, and is made again.
    assert state.iteration == original.iteration + (last.type == "model_call_requested")
    if not (in_tool and ran):
        assert state.messages == original.messages
        if model.seen:
            assert model.seen[-1] == last_context


async def test_a_run_can_be_interrupted_and_resumed_twice():
    store, at = await cut_in_first_tool()
    store.append(SessionResumed(session_id="r", sequence_number=at + 1, choice="rerun"))  # died before re-running
    sent: list[str] = []
    with pytest.raises(UnfinishedToolError) as caught:
        await resume("r", Plan(), ToolRegistry([Send(sent)]), store)
    assert caught.value.sequence_number == at
    state = await resume("r", Plan(), ToolRegistry([Send(sent)]), store, ToolChoice("rerun", at))
    assert sent == ["a", "b", "c"] and state.answer == "sent all"
    assert replayed_result(replay(store, "r")) == live_result(state)


async def test_unfinished_tool_message_says_what_to_check():
    store, at = await cut_in_first_tool()
    with pytest.raises(UnfinishedToolError) as caught:
        await resume("r", Plan(), ToolRegistry([Send([])]), store)
    text = str(caught.value)
    assert 'send({"text": "a"})' in text
    assert "may already have run" in text and "Check for its side effects" in text


async def test_skip_is_logged_and_reported_to_the_model_as_unknown():
    store, at = await cut_in_first_tool()
    model, sent = Plan(), []
    await resume("r", model, ToolRegistry([Send(sent)]), store, ToolChoice("skip", at))
    assert sent == ["b", "c"]
    resumed, failed = store.read("r")[at + 1 : at + 3]
    assert (resumed.type, resumed.choice) == ("session_resumed", "skip")
    assert failed.type == "tool_call_failed" and "outcome is unknown" in failed.error
    assert failed.error in [m.content for m in model.seen[0] if m.role == "tool"]


async def test_safe_tool_is_repeated_without_asking():
    store, _ = await cut_in_first_tool()
    sent = ["a"]
    state = await resume("r", Plan(), ToolRegistry([SafeSend(sent)]), store)
    assert sent == ["a", "a", "b", "c"] and state.answer == "sent all"
    assert replayed_result(replay(store, "r")) == live_result(state)


async def test_a_tool_that_is_no_longer_registered_is_not_assumed_safe():
    store, _ = await cut_in_first_tool()
    with pytest.raises(UnfinishedToolError):
        await resume("r", Plan(), ToolRegistry(), store)


async def test_a_choice_only_applies_to_the_call_it_names():
    store, at = await cut_in_first_tool()
    before = store.read("r")
    with pytest.raises(StaleChoiceError):
        await resume("r", Plan(), ToolRegistry([Send([])]), store, ToolChoice("rerun", at + 7))
    assert store.read("r") == before


async def test_broken_arguments_are_not_run_as_an_empty_call_on_resume():
    broken = ToolCall("c1", "send", None, arguments_error="Expecting value")
    full = SQLiteEventStore()
    await run("go", ScriptedModel([calls(broken), answer("x")]), ToolRegistry([Send([])]), store=full, session_id="r")
    for length in (3, 4):  # before and after the call was started
        sent: list[str] = []
        state = await resume("r", ScriptedModel([answer("ok")]), ToolRegistry([Send(sent)]), cut(full.read("r"), length))
        assert sent == [] and "Expecting value" in state.steps[1].data["result"]


async def test_a_log_from_before_limits_and_parse_errors_were_saved_can_be_resumed():
    store, sent = SQLiteEventStore(), []
    store.append(SessionCreated(session_id="r", sequence_number=0, task="t", system_prompt="s"))
    store.append(ModelCallRequested(session_id="r", sequence_number=1, iteration=1, message_count=2))
    lost_error = {"id": "c1", "name": "send", "arguments": None}
    store.append(ModelCallCompleted(session_id="r", sequence_number=2, iteration=1, tool_calls=[lost_error]))
    state = await resume("r", ScriptedModel([answer("ok")]), ToolRegistry([Send(sent)]), store)
    assert state.answer == "ok" and sent == []
    assert state.steps[1].data["is_error"] is True


async def test_call_and_token_limits_carry_over():
    events, _, _ = await finished_run(Limits(max_iterations=2))
    assert events[-1].stop_reason == "max_iterations"
    state = await resume("r", Plan(), ToolRegistry([Send([])]), cut(events, 3))
    assert (state.stop_reason, state.iteration) == (StopReason.MAX_ITERATIONS, 2)

    events, _, _ = await finished_run(Limits(max_tokens=20))
    model = Plan()
    state = await resume("r", model, ToolRegistry([Send([])]), cut(events, 3))
    assert (state.stop_reason, state.usage.total, len(model.seen)) == (StopReason.TOKEN_BUDGET, 22, 1)


async def test_unknown_finished_and_invalid_runs_are_refused():
    events, _, _ = await finished_run()
    store = cut(events, len(events))
    with pytest.raises(UnknownRunError):
        await resume("nope", Plan(), ToolRegistry(), store)
    with pytest.raises(RunFinishedError, match="final_answer"):
        await resume("r", Plan(), ToolRegistry(), store)
    assert store.read("r") == events

    bad = cut(events, 1)
    bad.append(ToolCallCompleted(session_id="r", sequence_number=1, call_id="x", name="send", result="?"))
    with pytest.raises(InvalidLogError):
        await resume("r", Plan(), ToolRegistry(), bad)


async def test_only_one_of_two_resumers_wins(tmp_path):
    db = tmp_path / "events.db"
    first, second = SQLiteEventStore(db), SQLiteEventStore(db)
    events, _, _ = await finished_run()
    for e in events[:3]:
        first.append(e)

    # Both read the same log, then the first one gets in before the second writes.
    stale = second.read("r")
    second.read = lambda _: stale
    sent: list[str] = []
    await resume("r", Plan(), ToolRegistry([Send(sent)]), first)
    with pytest.raises(ResumeConflictError):
        await resume("r", Plan(), ToolRegistry([Send(sent)]), second)
    assert sent == ["a", "b", "c"]
    assert [e.type for e in first.read("r")].count("session_resumed") == 1
    first.close(), second.close()


async def test_a_run_that_was_taken_over_stops_before_its_next_tool():
    """The original process was slow, not dead. Its next write fails, so it can't run anything more."""
    store, sent = SQLiteEventStore(), []

    class TakenOver(Plan):
        async def complete(self, messages, tools):
            reply = await super().complete(messages, tools)
            if len(self.seen) == 1:
                await resume("r", Plan(), ToolRegistry([Send(sent)]), store)
            return reply

    with pytest.raises(SequenceRewriteError):
        await run("send a, b and c", TakenOver(), ToolRegistry([Send(sent)]), store=store, session_id="r")
    assert sent == ["a", "b", "c"]


# -- a real process, killed ----------------------------------------------------


@pytest.mark.parametrize("hang, action", [("before", "rerun"), ("after", "skip")])
async def test_killed_process_is_resumed_from_sqlite(tmp_path, hang, action):
    db, effect = tmp_path / "events.db", tmp_path / "effect.txt"
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.interrupted_run", str(db), str(tmp_path), hang], cwd=ROOT
    )
    try:
        deadline = time.monotonic() + 20
        while not (tmp_path / "ready").exists():
            assert process.poll() is None and time.monotonic() < deadline, "the run never reached its tool"
            time.sleep(0.01)
    finally:
        process.kill()
        process.wait()
    assert process.returncode == -signal.SIGKILL
    assert effect.exists() is (hang == "after")

    store = SQLiteEventStore(db)
    registry = ToolRegistry([CreateFile(tmp_path)])
    with pytest.raises(UnfinishedToolError) as caught:
        await resume("killed", ScriptedModel([]), registry, store)
    choice = ToolChoice(action, caught.value.sequence_number)
    state = await resume("killed", ScriptedModel([answer("done")]), registry, store, choice)
    assert state.answer == "done"
    assert effect.read_text() == "x"  # exactly once
    assert replayed_result(replay(store, "killed")) == live_result(state)
    store.close()


# -- the command line ----------------------------------------------------------


@pytest.fixture()
async def cli_run(tmp_path, monkeypatch):
    """An interrupted run in a SQLite file, and a CLI wired to the unsafe tool."""
    cut_store, at = await cut_in_first_tool()
    db = tmp_path / "events.db"
    store = SQLiteEventStore(db)
    for e in cut_store.read("r"):
        store.append(e)
    store.close()
    sent: list[str] = []
    monkeypatch.setattr(cli, "build_model", lambda kind: Plan())
    monkeypatch.setattr(cli, "build_registry", lambda root: ToolRegistry([Send(sent)]))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    return ["resume", "r", "--event-db", str(db)], at, sent


async def test_cli_without_a_terminal_changes_nothing_and_says_how_to_choose(cli_run, capsys):
    argv, at, sent = cli_run
    assert await cli.main(argv) == 3
    err = capsys.readouterr().err
    assert "may already have run" in err and "Check for its side effects" in err
    assert f"--rerun-tool {at}" in err and f"--skip-tool {at}" in err
    assert sent == []
    store = SQLiteEventStore(argv[-1])
    assert store.read("r")[-1].type == "tool_call_requested"
    store.close()


@pytest.mark.parametrize("flag, expected", [("--rerun-tool", ["a", "b", "c"]), ("--skip-tool", ["b", "c"])])
async def test_cli_takes_an_explicit_choice(cli_run, capsys, flag, expected):
    argv, at, sent = cli_run
    assert await cli.main([*argv, flag, str(at)]) == 0
    assert sent == expected and "sent all" in capsys.readouterr().out


@pytest.mark.parametrize(
    "replies, code, expected",
    [(["what?", "rerun"], 0, ["a", "b", "c"]), (["skip"], 0, ["b", "c"]), (["quit"], 3, [])],
)
async def test_cli_asks_on_a_terminal(cli_run, monkeypatch, replies, code, expected):
    argv, _, sent = cli_run
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: replies.pop(0))
    assert await cli.main(argv) == code
    assert sent == expected and replies == []


async def test_cli_refuses_missing_files_and_unknown_or_finished_runs(cli_run, tmp_path, capsys):
    argv, at, _ = cli_run
    missing = tmp_path / "missing.db"
    assert await cli.main(["resume", "r", "--event-db", str(missing)]) == 2 and not missing.exists()
    assert await cli.main(["resume", "nope", *argv[2:]]) == 2
    assert await cli.main([*argv, "--skip-tool", str(at)]) == 0
    assert await cli.main(argv) == 2
    assert "already finished" in capsys.readouterr().err


async def test_cli_shows_the_run_id_before_the_run_starts(project, tmp_path, monkeypatch, capsys):
    shown = []

    class Watching(DemoModel):
        async def complete(self, messages, tools):
            shown.append(capsys.readouterr().out)
            return await super().complete(messages, tools)

    monkeypatch.setattr(cli, "build_model", lambda kind: Watching())
    db = tmp_path / "events.db"
    assert await cli.main(["find", "--root", str(project), "--event-db", str(db)]) == 0
    run_id = shown[0].split()[1]
    store = SQLiteEventStore(db)
    assert isinstance(store.read(run_id)[0], SessionCreated)
    store.close()


async def test_cli_saves_and_resumes_runs_in_the_default_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sent: list[str] = []
    monkeypatch.setattr(cli, "build_model", lambda kind: Plan())
    monkeypatch.setattr(cli, "build_registry", lambda root: ToolRegistry([SafeSend(sent)]))
    assert await cli.main(["send a, b and c"]) == 0
    run_id = capsys.readouterr().out.split()[1]

    store = SQLiteEventStore(tmp_path / "harness-events.db")
    events = store.read(run_id)
    assert events[-1].stop_reason == "final_answer"
    for e in events[:5]:  # the same run under another id, interrupted
        store.append(e.model_copy(update={"session_id": "cut"}))
    store.close()

    sent.clear()
    assert await cli.main(["resume", "cut"]) == 0
    assert sent == ["b", "c"] and "sent all" in capsys.readouterr().out


@pytest.mark.parametrize("command", [["task"], ["resume", "r"]], ids=["run", "resume"])
async def test_cli_reports_an_unusable_event_file(tmp_path, capsys, command):
    db = tmp_path / "events.db"
    db.write_text("this is not a database" * 100)
    assert await cli.main([*command, "--event-db", str(db)]) == 2
    assert "can't use event file" in capsys.readouterr().err
