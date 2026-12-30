"""The tests must not depend on whether the Mac that runs them is locked."""

from __future__ import annotations

import pytest

from hai.driver.macos_local import MacOSLocalDriver


@pytest.fixture(autouse=True)
def _screen_is_usable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MacOSLocalDriver, "screen_unusable", lambda self: None)
