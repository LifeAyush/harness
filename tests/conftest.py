import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel

from core.tools.filesystem import FilesystemTools
from core.tools.interface import Tool, ToolResult
from core.tools.registry import ToolRegistry


DEMO_TASK = "Find the Python files outside tests/ that define tools the model can call, and list each tool's name."


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    """A small project: two modules that define tools, two that don't, and noise that must be skipped."""
    for name in ("app", "tests", ".venv"):
        (tmp_path / name).mkdir()
    (tmp_path / "app" / "base.py").write_text("class Tool(ABC):\n    name = 'not a tool'\n\nclass ToolProvider(ABC):\n    name = 'nor this'\n")
    (tmp_path / "app" / "mail.py").write_text('class Send(Tool, Base):\n    """Sends."""\n\n    name = "mail.send"\n\nclass Read(Tool):\n    name = "mail.read"\n')
    (tmp_path / "app" / "search.py").write_text("class Search(Tool):\n    name = 'web.search'\n")
    (tmp_path / "app" / "util.py").write_text("def add(a, b):\n    return a + b\n")
    (tmp_path / "tests" / "fakes.py").write_text("class Fake(Tool):\n    name = 'fake'\n")
    (tmp_path / ".venv" / "site.py").write_text("class Vendored(Tool):\n    name = 'ignored'\n")
    (tmp_path / "README.md").write_text("# demo\n")
    return tmp_path


@pytest.fixture()
def fs_registry(project: Path) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_provider(FilesystemTools(project))
    return registry


class Echo(Tool):
    name = "echo"
    description = "Echo the text back."

    class Input(BaseModel):
        text: str

    async def run(self, args):
        return ToolResult(args.text)


class Boom(Tool):
    name = "boom"
    description = "Always fails."

    class Input(BaseModel):
        pass

    async def run(self, args):
        raise RuntimeError("disk on fire")


class Slow(Tool):
    name = "slow"
    description = "Takes too long."
    timeout = 0.05

    class Input(BaseModel):
        pass

    async def run(self, args):
        await asyncio.sleep(1)
        return ToolResult("never")
