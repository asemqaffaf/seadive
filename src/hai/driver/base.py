"""Core ComputerDriver protocol, action schema, coordinate validation, escaping, and frame encoding."""

from __future__ import annotations

import inspect
import io
import math
import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from PIL import Image

MAX_WAIT_SECONDS: float = 30.0
MAX_CLICKS: int = 3

# Only known non-character named keys may appear in on-disk audit logs / screenshot banners (U4).
SAFE_LOGGABLE_KEY_NAMES: frozenset[str] = frozenset(
    {
        "enter",
        "tab",
        "escape",
        "backspace",
        "delete",
        "space",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "meta",
        "ctrl",
        "alt",
        "shift",
        "caps_lock",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "f6",
        "f7",
        "f8",
        "f9",
        "f10",
        "f11",
        "f12",
    }
)

# Standard whitespace plus blank Unicode filler characters (e.g. U+2800 Braille Blank).
_BLANK_CHAR_CLASS = r"[\s\u2800\u3164\uffa0\u115f\u1160\u00a0\u2000-\u200a\u3000]"
_WHITESPACE_RUN_RE = re.compile(f"{_BLANK_CHAR_CLASS}+")
_LONG_SPACE_RUN_RE = re.compile(f"{_BLANK_CHAR_CLASS}{{8,}}")
MAX_PROMPT_INTENT_CHARS: int = 200
OWN_EVENT_MARK: int = 0x484149  # "Seadive", on every key that Seadive presses itself.

MouseButton = Literal["left", "right", "middle"]
ScrollDirection = Literal["up", "down", "left", "right"]
ActionKind = Literal[
    "screenshot",
    "move_mouse",
    "click",
    "mouse_down",
    "mouse_up",
    "drag",
    "scroll",
    "type_text",
    "press_key",
    "key_down",
    "key_up",
    "hotkey",
    "menu",
    "open",
    "quit_app",
    "minimize_app",
    "hide_app",
    "wait",
]

APP_COMMANDS: frozenset[str] = frozenset({"quit_app", "minimize_app", "hide_app"})

_KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "ret": "enter",
    "cr": "enter",
    "esc": "escape",
    "bksp": "backspace",
    "back": "backspace",
    "del": "delete",
    "forwarddelete": "delete",
    "spc": "space",
    "spacebar": "space",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "pgup": "pageup",
    "page_up": "pageup",
    "pgdn": "pagedown",
    "pgdown": "pagedown",
    "page_down": "pagedown",
    "cmd": "meta",
    "command": "meta",
    "super": "meta",
    "win": "meta",
    "windows": "meta",
    "metaleft": "meta",
    "metaright": "meta",
    "control": "ctrl",
    "controlleft": "ctrl",
    "controlright": "ctrl",
    "opt": "alt",
    "option": "alt",
    "altleft": "alt",
    "altright": "alt",
    "shiftleft": "shift",
    "shiftright": "shift",
    "capslock": "caps_lock",
    "caps": "caps_lock",
}

_SIMPLE_CONTROL_ESCAPES: dict[str, str] = {
    "\\": "\\\\",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\b": "\\b",
    "\f": "\\f",
    "\v": "\\v",
    "\0": "\\x00",
}

_UNSAFE_UNICODE_CATEGORIES: frozenset[str] = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs"})
_INVISIBLE_JOINER_CODEPOINTS: frozenset[int] = frozenset(
    {
        0x034F,  # Combining Grapheme Joiner (Mn, invisible)
        0x115F,  # Hangul Choseong Filler
        0x1160,  # Hangul Jungseong Filler
        0x17B4,  # Khmer Vowel Inherent Aq
        0x17B5,  # Khmer Vowel Inherent Aa
        0x3164,  # Hangul Filler
        0xFFA0,  # Halfwidth Hangul Filler
    }
)


def _is_invisible_or_unsafe_unicode(code: int, ch: str) -> bool:
    if 0xD800 <= code <= 0xDFFF:
        return True
    if code in _INVISIBLE_JOINER_CODEPOINTS:
        return True
    if 0x180B <= code <= 0x180E or 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF:
        return True
    return unicodedata.category(ch) in _UNSAFE_UNICODE_CATEGORIES


def escape_control_chars(value: str) -> str:
    """Escape backslashes, controls, Zl/Zp breaks, bidi/invisible joiners (incl. U+034F), and surrogates."""
    out: list[str] = []
    for ch in value:
        code = ord(ch)
        if ch in _SIMPLE_CONTROL_ESCAPES:
            out.append(_SIMPLE_CONTROL_ESCAPES[ch])
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\x{code:02x}")
        elif _is_invisible_or_unsafe_unicode(code, ch):
            out.append(f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}")
        else:
            out.append(ch)
    return "".join(out)


def sanitize_intent_for_prompt(value: str, max_chars: int = MAX_PROMPT_INTENT_CHARS) -> str:
    """Escape controls/invisibles, collapse space/blank fillers (incl. U+2800), and cap length (N4)."""
    escaped = escape_control_chars(value)
    collapsed = _WHITESPACE_RUN_RE.sub(" ", escaped).strip()
    if max_chars > 0 and len(collapsed) > max_chars:
        return collapsed[: max(1, max_chars - 1)] + "…"
    return collapsed


def format_text_for_prompt(value: str) -> str:
    """Escape controls/invisibles and condense >=8-char space runs as `[N spaces]` without truncating."""
    escaped = escape_control_chars(value)
    return _LONG_SPACE_RUN_RE.sub(lambda m: f"[{len(m.group(0))} spaces]", escaped)


def validate_norm_coord(value: float, name: str = "coord") -> float:
    """Validate that a normalized coordinate is finite and within [0.0, 1000.0]."""
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Coordinate {name!r} must be numeric, got {value!r}") from exc
    if not math.isfinite(num) or num < 0.0 or num > 1000.0:
        raise ValueError(
            f"Coordinate {name!r} must be in [0, 1000], got {value!r}"
        )
    return num


def validate_clicks(clicks: int) -> int:
    """Validate mouse click count is within [1, MAX_CLICKS]."""
    if isinstance(clicks, bool) or not isinstance(clicks, int) or clicks < 1 or clicks > MAX_CLICKS:
        raise ValueError(f"clicks must be an integer in [1, {MAX_CLICKS}], got {clicks!r}")
    return clicks


def validate_menu_path(path: str | None) -> str:
    """A menu command such as "Insert > New Slide"."""
    if not isinstance(path, str) or not path.strip() or len(path) > 300 or path != escape_control_chars(path):
        raise ValueError("menu requires the path of a command, e.g. 'File > Save'")
    return path


def validate_open_target(target: str | None) -> str:
    """Accept a plain web address or an app name. Never a file, a path, or another kind of link."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError("open requires a web address or an app name")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in target):
        raise ValueError("open target must not contain control characters")
    if re.match(r"https?://[a-z0-9.-]+(:\d{1,5})?([/?#]|$)", target, re.IGNORECASE):
        return target
    if target.startswith("-") or any(ch in target for ch in "/\\:"):
        raise ValueError("open accepts only http(s) addresses and app names")
    return target.strip()


def validate_app_name(name: str | None) -> str:
    app = validate_open_target(name)
    if re.match(r"https?://", app, re.IGNORECASE):
        raise ValueError("this needs the name of an app, not a web address")
    return app


def validate_action(action: Action) -> None:
    """Strictly validate an Action's coordinates, button, clicks, and key fields before evaluation."""
    kind = action.kind
    if kind in ("mouse_down", "mouse_up"):
        raise ValueError(
            f"Separate '{kind}' actions are disabled for safety; use 'drag' instead"
        )
    if kind in ("key_down", "key_up"):
        raise ValueError(
            f"Separate '{kind}' actions are disabled for safety; use 'hotkey' or 'press_key' instead"
        )
    if kind == "screenshot":
        return
    if kind in ("move_mouse", "click"):
        if action.x is None or action.y is None:
            raise ValueError(f"{kind} requires x and y coordinates")
        validate_norm_coord(action.x, "x")
        validate_norm_coord(action.y, "y")
        if action.button not in ("left", "right", "middle"):
            raise ValueError(f"Invalid mouse button: {action.button!r}")
        if kind == "click":
            validate_clicks(action.clicks)
        return
    if kind == "drag":
        if None in (action.x, action.y, action.end_x, action.end_y):
            raise ValueError("drag requires x, y, end_x, and end_y coordinates")
        assert (
            action.x is not None
            and action.y is not None
            and action.end_x is not None
            and action.end_y is not None
        )
        validate_norm_coord(action.x, "x")
        validate_norm_coord(action.y, "y")
        validate_norm_coord(action.end_x, "end_x")
        validate_norm_coord(action.end_y, "end_y")
        if action.button not in ("left", "right", "middle"):
            raise ValueError(f"Invalid mouse button: {action.button!r}")
        return
    if kind == "scroll":
        if action.x is None or action.y is None or action.direction is None:
            raise ValueError("scroll requires x, y, and direction")
        validate_norm_coord(action.x, "x")
        validate_norm_coord(action.y, "y")
        if action.direction not in ("up", "down", "left", "right"):
            raise ValueError(f"Invalid scroll direction: {action.direction!r}")
        if isinstance(action.magnitude, bool) or not isinstance(action.magnitude, int):
            raise ValueError(f"scroll magnitude must be an integer, got {action.magnitude!r}")
        return
    if kind == "type_text":
        if not isinstance(action.press_enter, bool):
            raise ValueError(f"press_enter must be a boolean, got {action.press_enter!r}")
        return
    if kind == "press_key":
        if not isinstance(action.key, str) or not action.key.strip():
            raise ValueError("press_key requires non-empty key")
        return
    if kind == "hotkey":
        if not action.keys or not all(isinstance(k, str) and k.strip() for k in action.keys):
            raise ValueError("hotkey requires non-empty keys")
        return
    if kind == "menu":
        validate_menu_path(action.text)
        return
    if kind == "open":
        validate_open_target(action.text)
        return
    if kind in APP_COMMANDS:
        validate_app_name(action.text)
        return
    if kind == "wait":
        return
    raise ValueError(f"Unsupported action kind: {kind!r}")


@dataclass(frozen=True)
class ScreenFrame:
    """Normalized screenshot payload returned by any ComputerDriver."""

    image_bytes: bytes
    mime_type: str
    capture_width: int
    capture_height: int
    native_width: int
    native_height: int
    timestamp_ms: int


SCROLL_PAGE = 0  # As the magnitude: almost as far as the part of the window under the mouse is high.
USUAL_SCROLL = 300  # What models give when they just want to see more. It takes three steps for one page.


def scroll_magnitude(asked: float | None) -> int:
    """How far to scroll. A model waits seconds for each step, so "a bit further" means to the next part of the page."""
    return SCROLL_PAGE if asked is None or int(asked) == USUAL_SCROLL else int(asked)


@dataclass(frozen=True)
class Action:
    """Driver-agnostic action using normalized [0, 1000] screen coordinates."""

    kind: ActionKind
    x: float | None = None
    y: float | None = None
    end_x: float | None = None
    end_y: float | None = None
    button: MouseButton = "left"
    clicks: int = 1
    direction: ScrollDirection | None = None
    magnitude: int = 300
    text: str | None = None
    press_enter: bool = False
    key: str | None = None
    keys: tuple[str, ...] = ()
    seconds: float = 1.0
    intent: str = ""
    exact: bool = False  # macOS gave this position, so it needs no correction.
    only_empty: bool = False  # Typing that adds something, so it must not replace what is in a cell.
    require_confirmation: bool = False
    call_id: str | None = None
    raw_name: str | None = None

    def _format_summary(
        self,
        *,
        redact_for_disk: bool,
        redact_text_only: bool = False,
        include_intent: bool = True,
    ) -> str:
        if self.kind == "screenshot":
            detail = "screenshot()"
        elif self.kind == "click":
            detail = f"click(x={self.x}, y={self.y}, button={self.button}, clicks={self.clicks})"
        elif self.kind in ("move_mouse", "mouse_down", "mouse_up"):
            detail = f"{self.kind}(x={self.x}, y={self.y}, button={self.button})"
        elif self.kind == "drag":
            detail = (
                f"drag(start=({self.x}, {self.y}), end=({self.end_x}, {self.end_y}), "
                f"button={self.button})"
            )
        elif self.kind == "scroll":
            detail = (
                f"scroll(x={self.x}, y={self.y}, direction={self.direction}, "
                f"magnitude={self.magnitude or 'page'})"
            )
        elif self.kind == "type_text":
            full_text = self.text or ""
            if redact_for_disk or redact_text_only:
                detail = f"type_text(<redacted, len={len(full_text)}>, press_enter={self.press_enter})"
            else:
                safe_text = format_text_for_prompt(full_text)
                detail = (
                    f"type_text('{safe_text}', len={len(full_text)}, "
                    f"press_enter={self.press_enter})"
                )
        elif self.kind in ("press_key", "key_down", "key_up"):
            raw_key = self.key or ""
            canon = canonicalize_key(raw_key)
            if redact_for_disk:
                if canon in SAFE_LOGGABLE_KEY_NAMES:
                    detail = f"{self.kind}('{canon}')"
                else:
                    detail = f"{self.kind}(<redacted-key>)"
            else:
                safe_key = escape_control_chars(raw_key)
                detail = f"{self.kind}('{safe_key}')"
        elif self.kind == "hotkey":
            if redact_for_disk:
                safe_keys = ", ".join(
                    f"'{canonicalize_key(k)}'"
                    if canonicalize_key(k) in SAFE_LOGGABLE_KEY_NAMES
                    else "'<redacted-key>'"
                    for k in self.keys
                )
            else:
                safe_keys = ", ".join(f"'{escape_control_chars(k)}'" for k in self.keys)
            detail = f"hotkey([{safe_keys}])"
        elif self.kind == "menu":
            path = self.text or ""
            detail = f"menu(<redacted, len={len(path)}>)" if redact_for_disk else f"menu('{escape_control_chars(path)}')"
        elif self.kind == "open":
            hidden = redact_for_disk or redact_text_only
            target = self.text or ""
            detail = f"open(<redacted, len={len(target)}>)" if hidden else f"open('{escape_control_chars(target)}')"
        elif self.kind in APP_COMMANDS:
            hidden = redact_for_disk or redact_text_only
            target = self.text or ""
            detail = f"{self.kind}(<redacted, len={len(target)}>)" if hidden else f"{self.kind}('{escape_control_chars(target)}')"
        elif self.kind == "wait":
            detail = f"wait({self.seconds}s)"
        else:
            detail = f"{self.kind}()"

        if include_intent and self.intent:
            if redact_for_disk:
                return f"{detail} [intent_len={len(self.intent)}]"
            safe_intent = sanitize_intent_for_prompt(
                self.intent, max_chars=120 if redact_text_only else MAX_PROMPT_INTENT_CHARS
            )
            return f"{detail} — {safe_intent}"
        return detail

    def summary(self) -> str:
        """Interactive HITL description (full untruncated typed text, space-collapsed capped intent)."""
        return self._format_summary(redact_for_disk=False, redact_text_only=False)

    def detail_summary(self) -> str:
        """Trusted action parameters built directly WITHOUT untrusted model intent (Minor N4)."""
        return self._format_summary(
            redact_for_disk=False, redact_text_only=False, include_intent=False
        )

    def model_history_summary(self) -> str:
        """In-memory turn-history summary for the LLM: keeps key/intent context, redacts typed text."""
        return self._format_summary(redact_for_disk=False, redact_text_only=True)

    def redacted_summary(self) -> str:
        """Strict on-disk redaction (hides typed text, non-known keys, and raw intent)."""
        return self._format_summary(redact_for_disk=True)

    def banner_label(self, max_chars: int = 120) -> str:
        """Redacted compact label strictly for pixel-bounded screenshot overlay banners."""
        text = self.redacted_summary()
        if len(text) <= max_chars:
            return text
        return text[: max(1, max_chars - 1)] + "…"


@runtime_checkable
class ComputerDriver(Protocol):
    """Unified interface implemented by Phase 1 macOS, Phase 2 IP-KVM, and Mock drivers."""

    def screenshot(self, max_width: int = 1280, quality: int = 80) -> ScreenFrame: ...

    def move_mouse(self, x_norm: float, y_norm: float) -> None: ...

    def click(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
        clicks: int = 1,
    ) -> None: ...

    def mouse_down(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
    ) -> None: ...

    def mouse_up(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
    ) -> None: ...

    def drag(
        self,
        start_x_norm: float,
        start_y_norm: float,
        end_x_norm: float,
        end_y_norm: float,
        button: MouseButton = "left",
    ) -> None: ...

    def scroll(
        self,
        x_norm: float,
        y_norm: float,
        direction: ScrollDirection,
        magnitude: int = 300,
    ) -> None: ...

    def type_text(
        self,
        text: str,
        press_enter: bool = False,
        before_chunk: Callable[[], None] | None = None,
    ) -> None: ...

    def press_key(self, key: str) -> None: ...

    def key_down(self, key: str) -> None: ...

    def key_up(self, key: str) -> None: ...

    def hotkey(self, keys: Sequence[str]) -> None: ...

    def release_all(self) -> None: ...

    def get_cursor_position(self) -> tuple[float, float] | None: ...


def clamp_norm(value: float) -> float:
    """Clamp a normalized screen coordinate to [0.0, 1000.0] (for display drawing only)."""
    num = float(value)
    if math.isnan(num):
        return 0.0
    return max(0.0, min(1000.0, num))


def norm_to_logical(
    x_norm: float,
    y_norm: float,
    logical_width: float,
    logical_height: float,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
) -> tuple[float, float]:
    """Map validated [0, 1000] coordinates strictly within [origin, origin + size - 1]."""
    nx = validate_norm_coord(x_norm, "x") / 1000.0
    ny = validate_norm_coord(y_norm, "y") / 1000.0
    max_x = max(0.0, float(logical_width) - 1.0)
    max_y = max(0.0, float(logical_height) - 1.0)
    return (origin_x + nx * max_x, origin_y + ny * max_y)


def norm_to_kvmd_signed(x_norm: float, y_norm: float) -> tuple[int, int]:
    """Map validated [0, 1000] coordinates into PiKVM / GL.iNet kvmd signed [-32768, 32767]."""
    nx = validate_norm_coord(x_norm, "x") / 1000.0
    ny = validate_norm_coord(y_norm, "y") / 1000.0
    to_x = max(-32768, min(32767, int(round(nx * 65535.0 - 32768.0))))
    to_y = max(-32768, min(32767, int(round(ny * 65535.0 - 32768.0))))
    return (to_x, to_y)


def norm_to_hid_unsigned(x_norm: float, y_norm: float) -> tuple[int, int]:
    """Map validated [0, 1000] coordinates into unsigned USB HID absolute [0, 32767]."""
    nx = validate_norm_coord(x_norm, "x") / 1000.0
    ny = validate_norm_coord(y_norm, "y") / 1000.0
    return (
        max(0, min(32767, int(round(nx * 32767.0)))),
        max(0, min(32767, int(round(ny * 32767.0)))),
    )


def canonicalize_key(key: str) -> str:
    """Normalize key names across LLM providers, macOS Quartz, and KVM backends."""
    cleaned = key.strip().lower()
    if cleaned.startswith("key") and len(cleaned) == 4 and cleaned[3].isalpha():
        return cleaned[3]
    if cleaned.startswith("digit") and len(cleaned) == 6 and cleaned[5].isdigit():
        return cleaned[5]
    return _KEY_ALIASES.get(cleaned, cleaned)


def encode_image_to_frame(
    image: Image.Image,
    native_width: int,
    native_height: int,
    max_width: int = 1280,
    quality: int = 80,
) -> ScreenFrame:
    """Downscale an image to max_width (preserving aspect ratio) and JPEG-encode it."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if max_width > 0 and rgb.width > max_width:
        scale = max_width / float(rgb.width)
        new_height = max(1, int(round(rgb.height * scale)))
        rgb = rgb.resize((max_width, new_height), Image.Resampling.BICUBIC)

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return ScreenFrame(
        image_bytes=buf.getvalue(),
        mime_type="image/jpeg",
        capture_width=rgb.width,
        capture_height=rgb.height,
        native_width=native_width,
        native_height=native_height,
        timestamp_ms=int(time.time() * 1000),
    )


def _drag_supported_kwargs(drag_fn: Any) -> tuple[bool, bool, bool]:
    """Inspect drag_fn signature instead of catching TypeError (prevents unchecked retries)."""
    try:
        params = inspect.signature(drag_fn).parameters
    except (TypeError, ValueError):
        return (False, False, False)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return (
        has_var_kw or "on_step" in params,
        has_var_kw or "on_after_mouse_down" in params,
        has_var_kw or "on_before_mouse_up" in params,
    )


def dispatch_action(
    driver: ComputerDriver,
    action: Action,
    *,
    max_width: int = 1280,
    quality: int = 80,
    max_wait_seconds: float = MAX_WAIT_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    before_type_chunk: Callable[[], None] | None = None,
) -> ScreenFrame | None:
    """Validate and execute a canonical Action against any ComputerDriver implementation."""
    kind = action.kind
    if kind in ("mouse_down", "mouse_up"):
        raise ValueError(
            f"Separate '{kind}' actions are disabled for safety; use 'drag' instead"
        )
    if kind in ("key_down", "key_up"):
        raise ValueError(
            f"Separate '{kind}' actions are disabled for safety; use 'hotkey' or 'press_key' instead"
        )
    if kind == "screenshot":
        return driver.screenshot(max_width=max_width, quality=quality)
    if kind == "move_mouse":
        if action.x is None or action.y is None:
            raise ValueError("move_mouse requires x and y coordinates")
        x = validate_norm_coord(action.x, "x")
        y = validate_norm_coord(action.y, "y")
        driver.move_mouse(x, y)
        return None
    if kind == "click":
        if action.x is None or action.y is None:
            raise ValueError("click requires x and y coordinates")
        x = validate_norm_coord(action.x, "x")
        y = validate_norm_coord(action.y, "y")
        clicks = validate_clicks(action.clicks)
        if before_type_chunk is not None:
            before_type_chunk()
        driver.click(x, y, button=action.button, clicks=clicks)
        return None
    if kind == "drag":
        if None in (action.x, action.y, action.end_x, action.end_y):
            raise ValueError("drag requires x, y, end_x, and end_y coordinates")
        assert (
            action.x is not None
            and action.y is not None
            and action.end_x is not None
            and action.end_y is not None
        )
        sx = validate_norm_coord(action.x, "x")
        sy = validate_norm_coord(action.y, "y")
        ex = validate_norm_coord(action.end_x, "end_x")
        ey = validate_norm_coord(action.end_y, "end_y")
        if before_type_chunk is not None:
            before_type_chunk()
        accepts_step, accepts_after_down, accepts_before_up = _drag_supported_kwargs(driver.drag)
        drag_kwargs: dict[str, Any] = {"button": action.button}
        if accepts_step:
            drag_kwargs["on_step"] = before_type_chunk
        if accepts_after_down:
            drag_kwargs["on_after_mouse_down"] = getattr(
                before_type_chunk, "on_after_mouse_down", None
            )
        if accepts_before_up:
            drag_kwargs["on_before_mouse_up"] = getattr(
                before_type_chunk, "on_before_mouse_up", None
            )
        driver.drag(sx, sy, ex, ey, **drag_kwargs)
        return None
    if kind == "scroll":
        if action.x is None or action.y is None or action.direction is None:
            raise ValueError("scroll requires x, y, and direction")
        x = validate_norm_coord(action.x, "x")
        y = validate_norm_coord(action.y, "y")
        if before_type_chunk is not None:
            before_type_chunk()
        driver.scroll(x, y, action.direction, magnitude=action.magnitude)
        return None
    if kind == "type_text":
        driver.type_text(
            action.text or "",
            press_enter=action.press_enter,
            before_chunk=before_type_chunk,
        )
        return None
    if kind == "press_key":
        if not action.key:
            raise ValueError("press_key requires key")
        if before_type_chunk is not None:
            before_type_chunk()
        driver.press_key(action.key)
        return None
    if kind == "hotkey":
        if not action.keys:
            raise ValueError("hotkey requires non-empty keys")
        if before_type_chunk is not None:
            before_type_chunk()
        driver.hotkey(action.keys)
        return None
    if kind == "menu":
        path = validate_menu_path(action.text)
        choose = getattr(driver, "choose_menu_command", None)
        if not callable(choose):
            raise ValueError("this driver cannot use the menu bar")
        if before_type_chunk is not None:
            before_type_chunk()
        choose(path)
        return None
    if kind == "open":
        target = validate_open_target(action.text)
        open_target = getattr(driver, "open_target", None)
        if not callable(open_target):
            raise ValueError("this driver cannot open apps or websites")
        if before_type_chunk is not None:
            before_type_chunk()
        open_target(target)
        return None
    if kind in APP_COMMANDS:
        app = validate_app_name(action.text)
        command = getattr(driver, kind, None)
        if not callable(command):
            raise ValueError("this driver cannot quit or hide apps")
        if before_type_chunk is not None:
            before_type_chunk()
        command(app)
        return None
    if kind == "wait":
        req = float(action.seconds)
        cap = max(0.0, float(max_wait_seconds))
        if math.isnan(req) or req <= 0.0:
            capped = 0.0
        elif math.isinf(req):
            capped = cap
        else:
            capped = min(req, cap)
        if before_type_chunk is None or capped <= 0.0:
            if before_type_chunk is not None:
                before_type_chunk()
            sleep_fn(capped)
        else:
            # Binary-exact 1/16s (62.5ms) slices prevent IEEE-754 rounding drift over long waits.
            slice_sec = 0.0625
            slept_total = 0.0
            while slept_total + 1e-12 < capped:
                before_type_chunk()
                step = min(slice_sec, capped - slept_total)
                sleep_fn(step)
                slept_total += step
            before_type_chunk()
        return None
    raise ValueError(f"Unsupported action kind: {kind}")
