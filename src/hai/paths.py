"""Where Seadive keeps its files. The app was called HAI before 0.3.0, so folders from then stay in use."""

from __future__ import annotations

from pathlib import Path


def _folder(parent: Path, name: str, old_name: str) -> Path:
    old, new = parent / old_name, parent / name
    return old if old.is_dir() and not new.exists() else new


def data_dir() -> Path:
    """The records of tasks and the lock that two copies of the app share."""
    return _folder(Path.home(), ".seadive", ".hai")


def config_dir() -> Path:
    return _folder(Path.home() / ".config", "seadive", "hai")


def log_dir() -> Path:
    return Path.home() / "Library" / "Logs" / "Seadive"
