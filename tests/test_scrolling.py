"""Scrolling goes most of what is in view at once: each step costs seconds of waiting for the model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from hai.agent import screen_list
from hai.agent.providers.gemini import parse_gemini_function_call
from hai.driver import macos_local
from hai.driver.ax_items import scroll_area
from hai.driver.base import SCROLL_PAGE, Action, scroll_magnitude

BOUNDS = macos_local.DisplayBounds(origin_x=0.0, origin_y=0.0, width=1000.0, height=1000.0)


class _Ax:
    """The elements under the mouse, from the inside to the window."""

    kAXValueCGPointType, kAXValueCGSizeType = 1, 2

    def __init__(self, *chain: tuple[str, tuple[float, float, float, float]], pid: int = 1) -> None:
        self.element: dict[str, Any] | None = None
        for role, (x, y, w, h) in reversed(chain):
            self.element = {"AXRole": role, "AXPosition": (x, y), "AXSize": (w, h), "AXParent": self.element}
        self.pid = pid

    def AXUIElementCreateSystemWide(self) -> str:
        return "system"

    def AXUIElementSetMessagingTimeout(self, *_: Any) -> None: ...

    def AXUIElementCopyElementAtPosition(self, *_: Any) -> tuple[int, Any]:
        return (0, self.element) if self.element else (-1, None)

    def AXUIElementGetPid(self, *_: Any) -> tuple[int, int]:
        return 0, self.pid

    def AXUIElementCopyAttributeValue(self, element: Any, name: str, _: None) -> tuple[int, Any]:
        return (0, element[name]) if element.get(name) is not None else (-1, None)

    def AXUIElementCopyMultipleAttributeValues(self, element: Any, names: Any, *_: Any) -> tuple[int, list[Any]]:
        return 0, [element.get(name) for name in names]

    def AXValueGetType(self, _: Any) -> int:
        return 0

    def AXValueGetValue(self, value: Any, kind: int, _: None) -> tuple[bool, Any]:
        point = kind == self.kAXValueCGPointType
        return True, SimpleNamespace(x=value[0], y=value[1]) if point else SimpleNamespace(width=value[0], height=value[1])


WINDOW = ("AXWindow", (0, 0, 1000, 900))


@pytest.mark.parametrize(
    ("chain", "expected"),
    [
        # A web page reports its full length; only 800 of it are in view.
        ((("AXLink", (10, 300, 50, 20)), ("AXWebArea", (0, -2000, 1000, 9000)), ("AXScrollArea", (0, 100, 1000, 800)), WINDOW), (1000, 800)),
        # A small list inside a bigger one scrolls by its own height.
        ((("AXRow", (10, 300, 50, 20)), ("AXScrollArea", (0, 200, 200, 250)), ("AXScrollArea", (0, 100, 1000, 800)), WINDOW), (200, 250)),
        ((("AXScrollArea", (10, 300, 90, 30)), ("AXScrollArea", (0, 100, 1000, 800)), WINDOW), (1000, 800)),  # A small ad.
        ((("AXGroup", (10, 300, 90, 30)), WINDOW), (1000, 900)),  # An app that tells nothing about it.
        ((), None),
    ],
)
def test_what_scrolls_under_the_mouse(chain: Any, expected: Any) -> None:
    assert scroll_area(_Ax(*chain), BOUNDS, 50, 310) == expected


def test_a_list_on_a_web_page_scrolls_by_its_own_height() -> None:
    # Safari calls it a plain group, so it once moved by most of the page and skipped entries.
    ax = _Ax(("AXGroup", (20, 200, 250, 200)), ("AXWebArea", (0, 100, 1000, 800)), WINDOW)
    rows = [{"AXRole": "AXGroup", "AXPosition": (20, 200 + 23 * n), "AXSize": (250, 23)} for n in range(200)]
    assert ax.element is not None
    ax.element["AXChildren"] = rows
    assert scroll_area(ax, BOUNDS, 50, 310) == (250, 200)
    ax.element["AXChildren"] = rows[:8]  # Everything in it is in view, so the page scrolls.
    assert scroll_area(ax, BOUNDS, 50, 310) == (1000, 800)


def test_one_scroll_shows_the_next_part_and_keeps_the_last_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = macos_local.MacOSLocalDriver(ax=_Ax(("AXScrollArea", (0, 100, 600, 800)), WINDOW))
    monkeypatch.setattr(driver, "get_display_bounds", lambda: BOUNDS)
    assert driver._page_length(300, 300, "down") == 640
    assert driver._page_length(300, 300, "right") == 480
    monkeypatch.setattr(driver, "_ax", _Ax())
    assert driver._page_length(300, 300, "down") == 500  # Nothing known.


def test_models_that_ask_for_the_usual_distance_get_a_page() -> None:
    assert [scroll_magnitude(asked) for asked in (None, 300, 300.0, 120, 900)] == [SCROLL_PAGE, SCROLL_PAGE, SCROLL_PAGE, 120, 900]
    for arguments, expected in (({}, SCROLL_PAGE), ({"magnitude_in_pixels": 300}, SCROLL_PAGE), ({"magnitude_in_pixels": 80}, 80)):
        assert parse_gemini_function_call("scroll", {"direction": "down", **arguments}).magnitude == expected
    (listed,) = screen_list.to_raw_actions({"kind": "scroll", "direction": "up"}, [])
    assert (listed["direction"], listed["magnitude"]) == ("up", SCROLL_PAGE)
    assert "magnitude=page" in Action(kind="scroll", x=1, y=1, direction="down", magnitude=SCROLL_PAGE).summary()
