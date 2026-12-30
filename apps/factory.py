"""Builds the model, tools and event store the CLI runs with."""

from __future__ import annotations

from pathlib import Path

from core.model.interface import ModelProvider
from core.model.openai_compat import OpenAICompatibleProvider
from core.model.scripted import DemoModel
from core.session.store import SQLiteEventStore
from core.tools.filesystem import FilesystemTools
from core.tools.registry import ToolRegistry

MODELS = ("demo", "openai")
DEFAULT_EVENT_DB = "harness-events.db"


def build_model(kind: str) -> ModelProvider:
    """'demo' needs no key. 'openai' is any OpenAI-compatible API, configured by HARNESS_* variables."""
    if kind == "demo":
        return DemoModel()
    if kind == "openai":
        return OpenAICompatibleProvider.from_env()
    raise ValueError(f"unknown model {kind!r}; choose one of {', '.join(MODELS)}")


def build_registry(root: str | Path) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_provider(FilesystemTools(root))
    return registry


def build_store(path: str | Path = DEFAULT_EVENT_DB) -> SQLiteEventStore:
    """The SQLite file that keeps every run's events. Raises sqlite3.Error if it can't be used."""
    return SQLiteEventStore(path)
