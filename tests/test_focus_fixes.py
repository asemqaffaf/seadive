"""Regression tests for the macOS focus check (-25204) and handing focus back from Seadive."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from hai.desktop.window import _activate_first, _focus_candidates
from hai.driver.macos_local import MacOSLocalDriver

HAI_PID = 900


class _FakeWindowServer:
    """Models macOS: system-wide AX queries fail until the process has listed windows."""

    kCGWindowListOptionOnScreenOnly = 1
    kCGWindowListExcludeDesktopElements = 16
    kCGNullWindowID = 0

    def __init__(self, *, reachable: bool = True) -> None:
        self.reachable = reachable
        self.connected = False

    def CGWindowListCopyWindowInfo(self, _opts: int, _wid: int) -> list[dict[str, Any]]:
        if not self.reachable:
            raise RuntimeError("no window server")
        self.connected = True
        return [{"kCGWindowLayer": 0, "kCGWindowOwnerPID": 420, "kCGWindowOwnerName": "TextEdit"}]

    def ax_module(self) -> Any:
        def _copy(el: str, attr: str, _out: Any) -> tuple[int, Any]:
            if not self.connected:
                return (-25204, None)
            if (el, attr) == ("sys", "AXFocusedApplication"):
                return (0, "app")
            return (0, "TextEdit") if attr == "AXTitle" else (-25205, None)

        return SimpleNamespace(
            AXUIElementCreateSystemWide=lambda: "sys",
            AXUIElementCopyAttributeValue=_copy,
            AXUIElementGetPid=lambda _el, _out: (0, 420),
        )


def _driver(monkeypatch: pytest.MonkeyPatch, server: _FakeWindowServer) -> MacOSLocalDriver:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "ApplicationServices", server.ax_module())
    return MacOSLocalDriver(quartz=server)


def test_focus_check_connects_to_window_server_first(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = _driver(monkeypatch, _FakeWindowServer())
    assert driver.get_frontmost_app() == (420, "TextEdit")
    assert driver.last_focus_error is None


def test_focus_check_still_fails_closed_without_window_server(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = _driver(monkeypatch, _FakeWindowServer(reachable=False))
    assert driver.get_frontmost_app() == (None, None)
    assert "-25204" in str(driver.last_focus_error)


def _win(pid: int, layer: int = 0) -> dict[str, Any]:
    return {"kCGWindowOwnerPID": pid, "kCGWindowLayer": layer}


def test_focus_goes_to_target_then_last_app_then_topmost_window() -> None:
    windows = [_win(77, layer=25), _win(HAI_PID), _win(30), _win(20), _win(30)]

    def _order(target: int | None, last: int | None) -> list[int]:
        return _focus_candidates(own_pid=HAI_PID, target_pid=target, last_active_pid=last, windows=windows)

    assert _order(10, 20) == [10, 20, 30]
    assert _order(None, 20) == [20, 30]
    # Right after launch nothing has been observed: use the window directly behind Seadive.
    assert _order(None, None) == [30, 20]
    # Seadive must never hand focus to itself.
    assert HAI_PID not in _order(HAI_PID, HAI_PID)


def test_focus_skips_apps_that_quit_or_refuse_activation() -> None:
    tried: list[int] = []

    def _activate(pid: int) -> bool:
        tried.append(pid)
        return pid == 30

    assert _activate_first([10, 20, 30, 40], _activate) == 30
    assert tried == [10, 20, 30]
    assert _activate_first([], _activate) is None
