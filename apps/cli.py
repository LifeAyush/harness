"""Run one task from the terminal and print the trace.

  python -m apps.cli "Find the Python files that define tools, and list each tool's name" --root .

Every run is saved to a SQLite file, so an interrupted one can be carried on:

  python -m apps.cli resume RUN_ID --root .
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sqlite3
import sys
import uuid
from pathlib import Path

from apps.factory import DEFAULT_EVENT_DB, MODELS, build_model, build_registry, build_store
from core.agent.agent import AgentState, StopReason
from core.agent.loop import Limits, run
from core.agent.resume import ResumeError, ToolChoice, UnfinishedToolError, resume
from core.session import InvalidLogError, SequenceError, UnknownRunError


def _short(value, width=90) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    text = text.replace("\n", " ⏎ ")
    return text if len(text) <= width else text[: width - 1] + "…"


async def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["resume"]:
        return await _resume(argv[1:])
    return await _run(argv)


async def _run(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="harness", description="Run the agent loop on one task.")
    p.add_argument("task")
    p.add_argument("--root", default=".", help="directory the filesystem tools may read")
    p.add_argument("--model", choices=MODELS, default="demo")
    p.add_argument("--max-iterations", type=int, default=10)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--event-db", default=DEFAULT_EVENT_DB, help="SQLite file to save the run's events in (default: %(default)s)")
    args = p.parse_args(argv)

    try:
        model = build_model(args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        store = build_store(args.event_db)
    except sqlite3.Error as exc:
        await model.aclose()
        return _unusable(args.event_db, exc)
    run_id = uuid.uuid4().hex
    # Printed before the run starts, so it is known even if the process is killed.
    print(f"run {run_id} · events in {args.event_db}\n", flush=True)
    try:
        state = await run(
            args.task,
            model,
            build_registry(args.root),
            Limits(args.max_iterations, args.timeout),
            store=store,
            session_id=run_id,
        )
    except SequenceError:
        return _taken_over(run_id)
    finally:
        await model.aclose()
        store.close()
    return _report(state)


async def _resume(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="harness resume", description="Carry on an interrupted run from its saved events.")
    p.add_argument("run_id")
    p.add_argument("--root", default=".", help="the directory the run started with")
    p.add_argument("--model", choices=MODELS, default="demo", help="the model the run started with")
    p.add_argument("--event-db", default=DEFAULT_EVENT_DB, help="SQLite file that holds the run's events (default: %(default)s)")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--rerun-tool", type=int, metavar="N", help="run unfinished tool call N again")
    which.add_argument("--skip-tool", type=int, metavar="N", help="don't run unfinished tool call N again")
    args = p.parse_args(argv)

    if not Path(args.event_db).is_file():  # opening it would create an empty one
        print(f"error: no event file at {args.event_db}", file=sys.stderr)
        return 2
    choice = None
    if args.rerun_tool is not None:
        choice = ToolChoice("rerun", args.rerun_tool)
    elif args.skip_tool is not None:
        choice = ToolChoice("skip", args.skip_tool)
    try:
        model = build_model(args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        store = build_store(args.event_db)
    except sqlite3.Error as exc:
        await model.aclose()
        return _unusable(args.event_db, exc)
    registry = build_registry(args.root)
    try:
        try:
            state = await resume(args.run_id, model, registry, store, choice)
        except UnfinishedToolError as exc:
            print(exc, file=sys.stderr)
            choice = _ask(exc)
            if choice is None:
                command = ["python", "-m", "apps.cli", "resume", args.run_id]
                command += ["--root", args.root, "--model", args.model, "--event-db", args.event_db]
                print("\nNothing was changed. To continue, run one of:", file=sys.stderr)
                for flag in ("--rerun-tool", "--skip-tool"):
                    print(f"  {shlex.join([*command, flag, str(exc.sequence_number)])}", file=sys.stderr)
                return 3
            state = await resume(args.run_id, model, registry, store, choice)
    except UnknownRunError:
        print(f"error: no run {args.run_id} in {args.event_db}", file=sys.stderr)
        return 2
    except (ResumeError, InvalidLogError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except SequenceError:
        return _taken_over(args.run_id)
    finally:
        await model.aclose()
        store.close()
    return _report(state)


def _ask(unfinished: UnfinishedToolError) -> ToolChoice | None:
    """The user's choice, or None if they quit or there is no terminal to ask on."""
    if not sys.stdin.isatty():
        return None
    while True:
        try:
            reply = input("\nRe-run it, skip it, or quit? [rerun/skip/quit] ").strip().lower()
        except EOFError:
            return None
        if reply in ("rerun", "skip"):
            return ToolChoice(reply, unfinished.sequence_number)
        if reply == "quit":
            return None


def _unusable(path: str, exc: sqlite3.Error) -> int:
    print(f"error: can't use event file {path}: {exc}", file=sys.stderr)
    return 2


def _taken_over(run_id: str) -> int:
    print(f"error: another process is now continuing run {run_id}; this one stopped", file=sys.stderr)
    return 1


def _report(state: AgentState) -> int:
    for step in state.steps:
        d = step.data
        if step.kind == "model":
            calls = d["tool_calls"]
            if len(calls) > 3:
                names = sorted({c["name"] for c in calls})
                what = ", ".join(f"{n} ×{sum(c['name'] == n for c in calls)}" for n in names)
            else:
                what = ", ".join(f"{c['name']}({_short(c['arguments'], 40)})" for c in calls) or "answer"
            print(f"[{step.index:>2}] model  #{d['iteration']} → {what}")
        else:
            flag = "ERROR " if d["is_error"] else ""
            print(f"[{step.index:>2}] tool   {d['name']}: {flag}{_short(d['result'])}")
    print(f"\nstop: {state.stop_reason.value} · {state.iteration} model calls · ~{state.usage.total} tokens")
    if state.error:
        print(f"error: {state.error}")
    if state.answer is not None:
        print(f"\n{state.answer}")
    return 0 if state.stop_reason is StopReason.FINAL_ANSWER else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
