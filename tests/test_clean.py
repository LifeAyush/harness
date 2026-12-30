import sys
from datetime import datetime, timedelta, timezone

import pytest

import apps.cli as cli
from core.agent.loop import run
from core.model.scripted import ScriptedModel, answer
from core.session import SequenceGapError, SessionCompleted, SessionCreated, SQLiteEventStore
from core.tools.registry import ToolRegistry


def add(store, session_id, days_ago, finished=True, started_days_ago=None, task="a task"):
    now = datetime.now(timezone.utc)
    last = now - timedelta(days=days_ago)
    first = now - timedelta(days=started_days_ago if started_days_ago is not None else days_ago)
    store.append(SessionCreated(session_id=session_id, sequence_number=0, created_at=first, task=task, system_prompt="s"))
    if finished:
        store.append(SessionCompleted(session_id=session_id, sequence_number=1, created_at=last, stop_reason="final_answer"))


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    path = tmp_path / "events.db"
    store = SQLiteEventStore(path)
    add(store, "old", 40)
    add(store, "week", 10)
    add(store, "new", 0)
    add(store, "long", 1, started_days_ago=50)  # started long ago, finished yesterday
    add(store, "old-unfinished", 40, finished=False)
    store.close()
    return path


def left(db):
    store = SQLiteEventStore(db)
    try:
        return {s.session_id: store.read(s.session_id) for s in store.sessions()}
    finally:
        store.close()


async def clean(db, *flags):
    return await cli.main(["clean", "--event-db", str(db), *flags])


@pytest.mark.parametrize(
    "flags, deleted",
    [
        ([], {"old"}),
        (["--older-than", "7"], {"old", "week"}),
        (["--older-than", "0"], {"old", "week", "new", "long"}),
        (["--include-unfinished"], {"old", "old-unfinished"}),
    ],
)
async def test_deletes_only_what_was_asked_for(db, flags, deleted):
    before = left(db)
    assert await clean(db, "--yes", *flags) == 0
    assert left(db) == {k: v for k, v in before.items() if k not in deleted}


async def test_says_what_it_keeps_and_warns_about_unfinished_runs(db, capsys):
    await clean(db)
    out = capsys.readouterr().out
    assert "Keeping 1 old unfinished" in out and "may still be running" not in out
    assert "old " in out and "final_answer" in out and "a task" in out
    await clean(db, "--include-unfinished")
    out = capsys.readouterr().out
    assert "old-unfinished" in out and "may still be running" in out


async def test_without_a_terminal_nothing_is_deleted(db, capsys):
    before = left(db)
    assert await clean(db) == 3
    assert left(db) == before and "--yes" in capsys.readouterr().err


@pytest.mark.parametrize("reply, code, gone", [("yes", 0, True), ("no", 3, False), ("", 3, False)])
async def test_asks_on_a_terminal(db, monkeypatch, reply, code, gone):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: reply)
    assert await clean(db) == code
    assert ("old" not in left(db)) is gone


async def test_a_run_that_changed_while_asking_is_kept(db, monkeypatch, capsys):
    def finish_it(prompt):
        store = SQLiteEventStore(db)
        store.append(SessionCompleted(session_id="old-unfinished", sequence_number=1, stop_reason="final_answer"))
        store.close()
        return "yes"

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", finish_it)
    assert await clean(db, "--include-unfinished") == 0
    assert "old-unfinished" in left(db) and "old" not in left(db)
    assert "Kept old-unfinished" in capsys.readouterr().out


async def test_nothing_to_delete_missing_file_and_bad_days(db, tmp_path, capsys):
    assert await clean(db, "--older-than", "365") == 0
    assert "Nothing to delete" in capsys.readouterr().out
    missing = tmp_path / "missing.db"
    assert await clean(missing) == 2 and not missing.exists()
    with pytest.raises(SystemExit):
        await clean(db, "--older-than", "-1")


async def test_the_file_gets_smaller(db):
    store = SQLiteEventStore(db)
    add(store, "big", 40, task="x" * 500_000)
    store.close()
    before = db.stat().st_size
    assert await clean(db, "--yes") == 0
    assert db.stat().st_size < before - 400_000


async def test_a_run_deleted_while_it_is_running_stops():
    store = SQLiteEventStore()

    def delete_it(messages):
        [info] = store.sessions()
        assert store.delete(info)
        return answer("done")

    with pytest.raises(SequenceGapError):
        await run("t", ScriptedModel([delete_it]), ToolRegistry(), store=store)
    assert store.sessions() == []
