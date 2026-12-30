"""Tests for driver base protocol, coordinate conversions, key aliases, and MockDriver."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from hai.driver import (
    Action,
    ComputerDriver,
    MockDriver,
    canonicalize_key,
    clamp_norm,
    dispatch_action,
    encode_image_to_frame,
    norm_to_hid_unsigned,
    norm_to_kvmd_signed,
    norm_to_logical,
)


def test_clamp_norm_bounds() -> None:
    assert clamp_norm(-25) == 0.0
    assert clamp_norm(0) == 0.0
    assert clamp_norm(500.5) == 500.5
    assert clamp_norm(1500) == 1000.0


def test_norm_to_logical_handles_retina_and_origin() -> None:
    assert norm_to_logical(0, 0, 1512, 982) == (0.0, 0.0)
    assert norm_to_logical(500, 500, 1512, 982) == (755.5, 490.5)
    assert norm_to_logical(1000, 1000, 1512, 982, origin_x=1512, origin_y=0) == (3023.0, 981.0)


def test_norm_to_kvmd_signed_range() -> None:
    assert norm_to_kvmd_signed(0, 0) == (-32768, -32768)
    assert norm_to_kvmd_signed(500, 500) == (0, 0)
    assert norm_to_kvmd_signed(1000, 1000) == (32767, 32767)


def test_norm_to_hid_unsigned_range() -> None:
    assert norm_to_hid_unsigned(0, 0) == (0, 0)
    assert norm_to_hid_unsigned(500, 500) == (16384, 16384)
    assert norm_to_hid_unsigned(1000, 1000) == (32767, 32767)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Command", "meta"),
        ("cmd", "meta"),
        ("Return", "enter"),
        ("Esc", "escape"),
        ("ArrowDown", "down"),
        ("Option", "alt"),
        ("Control", "ctrl"),
        ("KeyC", "c"),
        ("Digit5", "5"),
    ],
)
def test_canonicalize_key(raw: str, expected: str) -> None:
    assert canonicalize_key(raw) == expected


def test_encode_image_to_frame_downscales_retina() -> None:
    retina = Image.new("RGB", (3024, 1964), color=(10, 20, 30))
    frame = encode_image_to_frame(retina, native_width=1512, native_height=982, max_width=1280)
    assert frame.mime_type == "image/jpeg"
    assert frame.capture_width == 1280
    assert frame.capture_height == 831
    assert frame.native_width == 1512
    assert frame.native_height == 982
    with Image.open(io.BytesIO(frame.image_bytes)) as decoded:
        assert decoded.size == (1280, 831)


def test_mock_driver_protocol_and_dispatch() -> None:
    driver = MockDriver(logical_width=1440, logical_height=900)
    assert isinstance(driver, ComputerDriver)

    frame = dispatch_action(driver, Action(kind="screenshot"))
    assert frame is not None
    assert frame.capture_width == 1280
    assert frame.native_width == 1440

    dispatch_action(driver, Action(kind="click", x=500, y=500, clicks=2))
    assert driver.get_cursor_position() == (719.5, 449.5)

    dispatch_action(driver, Action(kind="type_text", text="hello", press_enter=True))
    assert "".join(driver.typed_buffer) == "hello\n"

    dispatch_action(driver, Action(kind="hotkey", keys=("Command", "KeyC")))
    assert driver.events[-1] == ("hotkey", {"keys": ["meta", "c"]})

    with pytest.raises(ValueError, match="disabled for safety"):
        dispatch_action(driver, Action(kind="mouse_down", x=100, y=100))
    with pytest.raises(ValueError, match="disabled for safety"):
        dispatch_action(driver, Action(kind="key_down", key="shift"))
    driver.mouse_down(100, 100)
    driver.key_down("shift")
    driver.release_all()
    assert not driver.held_keys
    assert not driver.held_buttons
