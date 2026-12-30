"""Which app has the keyboard focus, also while macOS's own system-wide answer is stuck."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

NO_VALUE_ERRORS = (-25205, -25212)  # The app answered: it does not have this value.
ASK_TIMEOUT_SEC = 0.25


def _window_owners() -> list[tuple[int, bool]]:
    """Every process with a window on screen, and whether it can ever get the keyboard focus."""
    import Quartz
    from AppKit import NSRunningApplication

    windows = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID) or []
    owners = {int(w["kCGWindowOwnerPID"]): str(w.get("kCGWindowOwnerName", "")) for w in windows}
    result = []
    for pid, name in owners.items():
        if name == "Window Server":
            continue
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        result.append((pid, app is None or app.activationPolicy() != 2))  # 2 = never becomes active
    return result


def focused_app(ax: Any, owners_fn: Callable[[], list[tuple[int, bool]]] = _window_owners) -> tuple[Any | None, str | None]:
    """The element of the app that typing goes to, or None and the reason.

    The system-wide query sometimes fails for minutes, for every app. Then each app with a window on screen
    is asked itself. SECURITY: panels such as Spotlight say that they have the focus too, so the answer counts
    only if exactly one app says so and none is silent.
    """
    err, app = ax.AXUIElementCopyAttributeValue(ax.AXUIElementCreateSystemWide(), "AXFocusedApplication", None)
    if err == 0 and app is not None:
        return app, None
    reason = f"AXFocusedApplication returned error {err!r}"
    try:
        focused = []
        for pid, can_focus in owners_fn():
            if not can_focus:
                continue
            element = ax.AXUIElementCreateApplication(pid)
            ax.AXUIElementSetMessagingTimeout(element, ASK_TIMEOUT_SEC)
            err, is_front = ax.AXUIElementCopyAttributeValue(element, "AXFrontmost", None)
            if err == 0 and is_front:
                err, window = ax.AXUIElementCopyAttributeValue(element, "AXFocusedWindow", None)
                if err == 0 and window is not None:
                    focused.append(element)
            if err != 0 and err not in NO_VALUE_ERRORS:
                return None, f"{reason}, and process {pid} did not answer ({err!r})"
        if len(focused) == 1:
            return focused[0], None
        return None, f"{reason}, and {len(focused)} apps say that they have the focus"
    except Exception as exc:
        return None, f"{reason} ({type(exc).__name__}: {exc})"
