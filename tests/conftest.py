"""The tests must not depend on whether the Mac that runs them is locked, nor touch the keys of its user."""

from __future__ import annotations

import sys

import pytest

from hai.driver.macos_local import MacOSLocalDriver


@pytest.fixture(autouse=True)
def _screen_is_usable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MacOSLocalDriver, "screen_unusable", lambda self: None)


@pytest.fixture(autouse=True)
def _no_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading a real key makes macOS ask for permission, and the test waits until somebody answers."""
    monkeypatch.setitem(sys.modules, "Security", None)
