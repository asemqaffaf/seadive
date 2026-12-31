"""Quit, minimize or hide apps through macOS itself, instead of looking for their buttons."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

QUIT_WAIT_SEC = 3.0


def _apps() -> list[tuple[str, Any]]:
    """The apps that are open and have an icon in the Dock, without Seadive itself."""
    from AppKit import NSRunningApplication

    result = []
    # NSWorkspace has a list too, but it is only kept up to date while the main thread handles events.
    for pid in _app_pids():
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app is None or app.activationPolicy() != 0 or pid == os.getpid():
            continue
        url = app.bundleURL()
        name = Path(str(url.path())).stem if url is not None else str(app.localizedName() or "")
        if name and name not in ("Seadive", "HAI"):
            result.append((name, app))
    return result


def _app_pids() -> list[int]:
    try:
        import Quartz  # type: ignore[import-not-found]

        wins = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionAll, Quartz.kCGNullWindowID)
        if wins:
            return list(dict.fromkeys(int(w["kCGWindowOwnerPID"]) for w in wins if "kCGWindowOwnerPID" in w))
    except Exception:
        pass
    listed = subprocess.run(["/bin/ps", "-axo", "pid=,comm="], capture_output=True, text=True, timeout=5, check=False).stdout
    rows = (line.strip().split(None, 1) for line in listed.splitlines())
    return [int(row[0]) for row in rows if len(row) == 2 and ".app/" in row[1]]


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def running_apps() -> list[str]:
    return list(dict.fromkeys(name for name, _ in _apps()))


def _find(name: str) -> list[Any]:
    found = [app for title, app in _apps() if title == name]
    if not found:
        raise RuntimeError(f"{name} is not open")
    return found


def quit_app(name: str) -> None:
    """Ask the app to quit, as its own Quit command does. It can still ask the user to save first, so this never forces it."""
    apps = _find(name)
    for app in apps:
        app.terminate()
    deadline = time.monotonic() + QUIT_WAIT_SEC
    while time.monotonic() < deadline and any(_is_alive(app.processIdentifier()) for app in apps):
        time.sleep(0.1)


def hide_app(name: str) -> None:
    for app in _find(name):
        app.hide()


def minimize_app(ax: Any, name: str) -> None:
    """Minimize every window of the app. One without windows that can be minimized is hidden."""
    for app in _find(name):
        element = ax.AXUIElementCreateApplication(app.processIdentifier())
        ax.AXUIElementSetMessagingTimeout(element, 1.0)
        err, windows = ax.AXUIElementCopyAttributeValue(element, "AXWindows", None)
        done = [ax.AXUIElementSetAttributeValue(window, "AXMinimized", True) == 0 for window in (windows or [] if err == 0 else [])]
        if not any(done):
            app.hide()
