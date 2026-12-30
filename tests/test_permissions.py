"""Asking macOS for permissions: never without a click of the user, and never with a switch of an earlier version."""

from __future__ import annotations

import sys

import pytest

from hai.desktop import setup
from hai.driver import macos_local


@pytest.mark.skipif(sys.platform != "darwin", reason="Needs macOS")
@pytest.mark.parametrize("allowed", [False, True])
def test_no_test_screenshot_without_the_permission(monkeypatch: pytest.MonkeyPatch, allowed: bool) -> None:
    # The settings look every 3 seconds, and each screenshot without the permission opened a window of macOS.
    import Quartz

    taken: list[list[str]] = []

    def no_shot(command: list[str], **_: object) -> None:
        taken.append(command)
        raise OSError("not in a test")

    monkeypatch.setattr(Quartz, "CGPreflightScreenCaptureAccess", lambda: allowed)
    monkeypatch.setattr(macos_local.subprocess, "run", no_shot)
    diag = macos_local.check_macos_environment(test_capture=True)
    assert bool(taken) is allowed
    assert diag.capture_pixel_size is None


def test_the_switch_of_an_earlier_version_is_removed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[list[str]] = []
    monkeypatch.setattr(setup, "_forgotten", set())
    setup.forget_old_permission("screen_recording", run=lambda c, **_: ran.append(c))
    assert ran == []  # Started from the source code, the switch belongs to Python.
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    for pane in ("screen_recording", "screen_recording", "accessibility", "other"):
        setup.forget_old_permission(pane, run=lambda c, **_: ran.append(c))
    assert [c[1:] for c in ran] == [
        ["reset", "ScreenCapture", "io.github.asemqaffaf.seadive"],
        ["reset", "Accessibility", "io.github.asemqaffaf.seadive"],
    ]
