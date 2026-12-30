"""Write a report on this Mac when Seadive crashes. Nothing is ever sent."""

from __future__ import annotations

import faulthandler
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from types import TracebackType
from typing import Any

from hai import __version__

KEEP_REPORTS = 5


class CrashReports:
    """The file "crash-current.log" stays empty unless Seadive crashes. The next start gives it a name of its own."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.current = folder / "crash-current.log"
        self.last: Path | None = None  # From the run before this one.
        self._file: Any = None

    def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        if self.current.is_file() and self.current.stat().st_size > 0:
            self.last = self.folder / time.strftime("crash-%Y%m%d-%H%M%S.log", time.localtime(self.current.stat().st_mtime))
            self.current.replace(self.last)
        for old in sorted(self.folder.glob("crash-2*.log"))[:-KEEP_REPORTS]:
            old.unlink(missing_ok=True)
        fd = os.open(self.current, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        self._file = os.fdopen(fd, "w", encoding="utf-8")
        faulthandler.enable(self._file)  # For crashes below Python, e.g. in a macOS library.
        previous = sys.excepthook

        def _hook(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
            if not issubclass(kind, KeyboardInterrupt):
                self.write(kind, error, trace)
            previous(kind, error, trace)

        sys.excepthook = _hook

    def write(self, kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
        """Where it happened, but not the message of the error: that could quote what the user typed."""
        del error
        if self._file is None:
            return
        self._file.write(f"Seadive {__version__}, macOS {platform.mac_ver()[0]}, {platform.machine()}, Python {platform.python_version()}\n")
        self._file.write("".join(traceback.format_tb(trace)) + f"{kind.__name__}\n")
        self._file.flush()
