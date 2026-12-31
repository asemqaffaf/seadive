"""Unit tests for MacOSLocalDriver using mocked Quartz and screencapture subprocess."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Any

import pytest
from PIL import Image

from hai.driver.macos_local import (
    MacOSLocalDriver,
    build_screencapture_command,
    resolve_macos_keycode,
)


@dataclass
class _Point:
    x: float
    y: float


@dataclass
class _Size:
    width: float
    height: float


@dataclass
class _Rect:
    origin: _Point
    size: _Size


@dataclass
class _FakeEvent:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    fields: dict[int, int] = field(default_factory=dict)
    flags: int = 0
    unicode_text: str | None = None


class _FakeQuartz:
    kCGHIDEventTap = 0
    kCGEventMouseMoved = 5
    kCGEventLeftMouseDown = 1
    kCGEventLeftMouseUp = 2
    kCGEventLeftMouseDragged = 6
    kCGEventRightMouseDown = 3
    kCGEventRightMouseUp = 4
    kCGEventRightMouseDragged = 7
    kCGEventOtherMouseDown = 25
    kCGEventOtherMouseUp = 26
    kCGEventOtherMouseDragged = 27
    kCGMouseButtonLeft = 0
    kCGMouseButtonRight = 1
    kCGMouseButtonCenter = 2
    kCGMouseEventClickState = 1
    kCGScrollEventUnitPixel = 0
    kCGEventFlagMaskShift = 1 << 17
    kCGEventFlagMaskControl = 1 << 18
    kCGEventFlagMaskAlternate = 1 << 19
    kCGEventFlagMaskCommand = 1 << 20

    def __init__(self, width: float = 1512.0, height: float = 982.0) -> None:
        self.width = width
        self.height = height
        self.posted: list[_FakeEvent] = []
        self.cursor = _Point(300.0, 200.0)

    def CGMainDisplayID(self) -> int:
        return 1

    def CGDisplayBounds(self, display_id: int) -> _Rect:
        assert display_id == 1
        return _Rect(origin=_Point(0.0, 0.0), size=_Size(self.width, self.height))

    def CGEventCreateMouseEvent(
        self, source: Any, event_type: int, point: tuple[float, float], button: int
    ) -> _FakeEvent:
        self.cursor = _Point(point[0], point[1])
        return _FakeEvent("mouse", {"type": event_type, "point": point, "button": button})

    def CGEventCreateScrollWheelEvent(
        self, source: Any, units: int, wheel_count: int, dy: int, dx: int
    ) -> _FakeEvent:
        return _FakeEvent("scroll", {"units": units, "wheel_count": wheel_count, "dy": dy, "dx": dx})

    def CGEventCreateKeyboardEvent(self, source: Any, keycode: int, is_down: bool) -> _FakeEvent:
        return _FakeEvent("key", {"keycode": keycode, "is_down": is_down})

    def CGEventKeyboardSetUnicodeString(self, event: _FakeEvent, length: int, text: str) -> None:
        assert length == len(text.encode("utf-16-le")) // 2
        event.unicode_text = text

    def CGEventSetIntegerValueField(self, event: _FakeEvent, field_id: int, value: int) -> None:
        event.fields[field_id] = value

    def CGEventSetFlags(self, event: _FakeEvent, flags: int) -> None:
        event.flags = flags

    def CGEventPost(self, tap: int, event: _FakeEvent) -> None:
        assert tap == self.kCGHIDEventTap
        self.posted.append(event)

    def CGEventCreate(self, source: Any) -> _FakeEvent:
        return _FakeEvent("null")

    def CGEventGetLocation(self, event: _FakeEvent) -> _Point:
        return self.cursor


def test_resolve_macos_keycode() -> None:
    assert resolve_macos_keycode("a") == 0x00
    assert resolve_macos_keycode("Command") == 0x37
    assert resolve_macos_keycode("Return") == 0x24
    assert resolve_macos_keycode("ArrowLeft") == 0x7B
    with pytest.raises(ValueError, match="Unknown macOS key"):
        resolve_macos_keycode("nonexistent_key_xyz")


def test_build_screencapture_command() -> None:
    cmd = build_screencapture_command("/tmp/out.jpg", display_index=2, include_cursor=True)
    assert cmd == ["/usr/sbin/screencapture", "-x", "-C", "-D", "2", "-t", "jpg", "/tmp/out.jpg"]


def test_macos_driver_screenshot_downscales_retina() -> None:
    fake_q = _FakeQuartz(width=1512.0, height=982.0)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_path = cmd[-1]
        Image.new("RGB", (3024, 1964), color=(40, 80, 120)).save(out_path, format="PNG")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    driver = MacOSLocalDriver(
        quartz=fake_q,
        subprocess_runner=fake_run,
        sleep_fn=lambda _: None,
    )
    frame = driver.screenshot(max_width=1280)
    assert frame.native_width == 1512
    assert frame.native_height == 982
    assert frame.capture_width == 1280
    assert frame.capture_height == 831


def test_macos_driver_double_click_sets_click_state() -> None:
    fake_q = _FakeQuartz(width=1512.0, height=982.0)
    driver = MacOSLocalDriver(quartz=fake_q, sleep_fn=lambda _: None)

    driver.click(500, 500, button="left", clicks=2)
    # move + (down1, up1) + (down2, up2)
    assert len(fake_q.posted) == 5
    assert fake_q.posted[1].payload["point"] == (755.5, 490.5)
    assert fake_q.posted[1].fields[fake_q.kCGMouseEventClickState] == 1
    assert fake_q.posted[3].fields[fake_q.kCGMouseEventClickState] == 2
    assert fake_q.posted[4].fields[fake_q.kCGMouseEventClickState] == 2


def test_macos_driver_drag_scroll_type_hotkey_and_release() -> None:
    fake_q = _FakeQuartz(width=1000.0, height=1000.0)
    driver = MacOSLocalDriver(quartz=fake_q, drag_steps=4, sleep_fn=lambda _: None)

    driver.drag(100, 100, 500, 500)
    drag_events = [e for e in fake_q.posted if e.payload.get("type") == fake_q.kCGEventLeftMouseDragged]
    assert len(drag_events) == 4
    assert fake_q.posted[-1].payload["type"] == fake_q.kCGEventLeftMouseUp
    assert fake_q.posted[-1].payload["point"] == (499.5, 499.5)

    fake_q.posted.clear()
    driver.scroll(500, 500, "down", magnitude=240)
    assert fake_q.posted[-1].kind == "scroll"
    assert fake_q.posted[-1].payload["dy"] == -240
    assert fake_q.posted[-1].payload["dx"] == 0

    fake_q.posted.clear()
    driver.type_text("こんにちは世界\nnext", press_enter=True)
    unicode_chunks = [e.unicode_text for e in fake_q.posted if e.unicode_text is not None]
    assert "こんにちは世界" in unicode_chunks
    assert "next" in unicode_chunks
    enter_downs = [
        e
        for e in fake_q.posted
        if e.kind == "key" and e.payload["keycode"] == 0x24 and e.payload["is_down"]
    ]
    assert len(enter_downs) == 2  # newline + press_enter

    fake_q.posted.clear()
    driver.hotkey(["Command", "c"])
    assert fake_q.posted[0].payload == {"keycode": 0x37, "is_down": True}
    assert fake_q.posted[1].payload == {"keycode": 0x08, "is_down": True}
    assert fake_q.posted[1].flags == fake_q.kCGEventFlagMaskCommand
    assert fake_q.posted[2].payload == {"keycode": 0x08, "is_down": False}
    assert fake_q.posted[3].payload == {"keycode": 0x37, "is_down": False}

    # Stuck key / mouse release
    fake_q.posted.clear()
    driver.key_down("shift")
    driver.mouse_down(200, 200)
    driver.release_all()
    assert any(e.kind == "key" and not e.payload["is_down"] for e in fake_q.posted)
    assert any(e.kind == "mouse" and e.payload["type"] == fake_q.kCGEventLeftMouseUp for e in fake_q.posted)

    # Emoji on 16-UTF-16-unit boundary passes accurate UniCharCount without cutting surrogate pair
    fake_q.posted.clear()
    driver.type_text("A" * 15 + "😀" + "B")
    chunks = [e.unicode_text for e in fake_q.posted if e.unicode_text is not None and e.payload.get("is_down")]
    assert chunks == ["A" * 15, "😀B"]

    # A web address goes to a browser, which takes whole blocks. Other short texts go letter by letter.
    for text, count in (("https://www.google.com/search?q=lamp", 3), ("12*34=", 6)):
        fake_q.posted.clear()
        driver.type_text(text)
        chunks = [e.unicode_text for e in fake_q.posted if e.unicode_text is not None and e.payload.get("is_down")]
        assert "".join(chunks) == text and len(chunks) == count
