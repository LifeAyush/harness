"""A run that hangs inside an unsafe tool, for test_resume.py to kill with SIGKILL.

  python -m tests.interrupted_run DB DIRECTORY before|after

The tool creates DIRECTORY/effect.txt. "before" hangs before creating it and
"after" hangs once it exists. DIRECTORY/ready tells the test it is time to kill.
"""

import asyncio
import sys
from pathlib import Path

from pydantic import BaseModel

from core.agent.loop import run
from core.model.scripted import ScriptedModel, answer, call, calls
from core.session import SQLiteEventStore
from core.tools.interface import Tool, ToolResult
from core.tools.registry import ToolRegistry


class CreateFile(Tool):
    name = "create_file"
    description = "Create effect.txt. Appends, so running twice shows."
    timeout = 60.0

    class Input(BaseModel):
        text: str

    def __init__(self, directory: Path, hang: str | None = None):
        self.directory = directory
        self.hang = hang

    async def _hang(self):
        (self.directory / "ready").touch()
        await asyncio.sleep(60)

    async def run(self, args):
        if self.hang == "before":
            await self._hang()
        with (self.directory / "effect.txt").open("a") as f:
            f.write(args.text)
        if self.hang == "after":
            await self._hang()
        return ToolResult("created")


if __name__ == "__main__":
    db, directory, hang = sys.argv[1:]
    model = ScriptedModel([calls(call("create_file", text="x")), answer("never reached")])
    registry = ToolRegistry([CreateFile(Path(directory), hang)])
    asyncio.run(run("create it", model, registry, store=SQLiteEventStore(db), session_id="killed"))
