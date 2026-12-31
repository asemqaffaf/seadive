"""Provider-agnostic Observe -> Reason -> SafetyGate -> Act loop with guaranteed cleanup."""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
import signal
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from PIL import Image, ImageChops

from hai.agent.shortcuts import SHORTHAND_WAIT_PREFIX, is_browser
from hai.driver.base import (
    Action,
    ComputerDriver,
    ScreenFrame,
    canonicalize_key,
    dispatch_action,
    escape_control_chars,
    validate_action,
)
from hai.safety.gate import (
    STUCK_EXCLUDED_KINDS,
    TARGET_PINNED_ACTION_KINDS,
    SafetyAbortError,
    SafetyDecision,
    SafetyGate,
    terminate_active_dialogs,
)

ACTION_SPEED_SETTLE_SEC: dict[str, float] = {
    "fast": 0.08,
    "balanced": 0.20,
    "deliberate": 0.50,
}

# How long the mouse must rest before Seadive acts, and how long to wait for that, when the user
# moved it while the model was thinking.
MOUSE_STILL_SEC = 0.75
MOUSE_STILL_TIMEOUT_SEC = 60.0
MOUSE_STILL_TOLERANCE_PX = 3.0
# Steps in which Seadive only waits or looks, so the user is free to move the mouse.
PASSIVE_ACTION_KINDS = frozenset({"wait", "screenshot"})
# How long to wait for the target app to come forward after Seadive gives up focus.
FOCUS_RETURN_TIMEOUT_SEC = 1.5


_TYPES_INTO_CELL = re.compile(r"Type into ([A-Z]{1,2}\d+)\b")


_GRAY_CACHE_MAX = 16
_gray_full_cache: OrderedDict[int, tuple[bytes, Image.Image]] = OrderedDict()
_gray_640_cache: OrderedDict[int, tuple[bytes, Image.Image]] = OrderedDict()
_gray_cache_lock = threading.Lock()


def _gray_full(frame: ScreenFrame) -> Image.Image:
    raw = frame.image_bytes
    key = id(raw)
    with _gray_cache_lock:
        hit = _gray_full_cache.get(key)
        if hit is not None and hit[0] is raw:
            _gray_full_cache.move_to_end(key)
            return hit[1]
    img = Image.open(io.BytesIO(raw)).convert("L")
    with _gray_cache_lock:
        _gray_full_cache[key] = (raw, img)
        if len(_gray_full_cache) > _GRAY_CACHE_MAX:
            _gray_full_cache.popitem(last=False)
    return img


def _gray_640(frame: ScreenFrame) -> Image.Image:
    raw = frame.image_bytes
    key = id(raw)
    with _gray_cache_lock:
        hit = _gray_640_cache.get(key)
        if hit is not None and hit[0] is raw:
            _gray_640_cache.move_to_end(key)
            return hit[1]
    with Image.open(io.BytesIO(raw)) as src:
        src.draft("L", (640, 400))
        img = src.convert("L").resize((640, 400), Image.Resampling.BILINEAR)
    with _gray_cache_lock:
        _gray_640_cache[key] = (raw, img)
        if len(_gray_640_cache) > _GRAY_CACHE_MAX:
            _gray_640_cache.popitem(last=False)
    return img


def screen_changed(before: ScreenFrame, after: ScreenFrame, *, min_width: int = 6) -> bool:
    """Whether anything visibly changed below the menu bar (its clock changes on its own).

    `min_width` is the narrowest change that counts, so a blinking text cursor does not.
    """
    if before.image_bytes == after.image_bytes:
        return False
    try:
        images = (_gray_full(before), _gray_full(after))
    except Exception:
        return True
    if images[0].size != images[1].size:
        return True
    width, height = images[0].size
    area = (0, int(height * 0.035), width, height)
    diff = ImageChops.difference(images[0].crop(area), images[1].crop(area))
    box = diff.point(lambda value: 255 if value > 40 else 0).getbbox()
    return box is not None and box[2] - box[0] >= min_width


PAGE_CELL_PX = 20  # Cells of a 640x400 screenshot, so 640 in all
PAGE_CHANGED_CELLS = 32
PAGE_LOAD_WAIT_SEC = 1.5
BLANK_PAGE_WAIT_SEC = 6.0
USER_STEPPED_IN_REASON = "not done: the user used the mouse meanwhile, so check the new screenshot"


def page_changed(before: ScreenFrame, after: ScreenFrame) -> bool:
    """Whether much of the screen changed, as when a new page shows, rather than a button or spinner."""
    if before.image_bytes == after.image_bytes:
        return False
    try:
        images = (_gray_640(before), _gray_640(after))
    except Exception:
        return True
    diff = ImageChops.difference(images[0], images[1]).point(lambda value: 255 if value > 40 else 0)
    cells = diff.reduce(PAGE_CELL_PX)  # Averages each cell; one changed pixel still leaves it above 0.
    return sum(1 for value in cells.tobytes() if value) >= PAGE_CHANGED_CELLS


def looks_blank(frame: ScreenFrame) -> bool:
    """Whether the middle of the screen is one flat color, as while a web page is still loading."""
    try:
        image = _gray_640(frame)
    except Exception:
        return False
    width, height = image.size
    page = image.crop((round(width * 0.15), round(height * 0.2), round(width * 0.95), round(height * 0.85)))
    dark, light = page.getextrema()
    return light - dark <= 12


def shows_much(frame: ScreenFrame) -> bool:
    """Whether the middle of the screen is full of texts or pictures, and not of the pale boxes that stand for them."""
    try:
        image = _gray_640(frame)
    except Exception:
        return False
    edges = ImageChops.difference(image, ImageChops.offset(image, 1, 0)).point(lambda value: 255 if value > 40 else 0)
    cells = edges.crop((100, 80, 600, 340)).reduce(PAGE_CELL_PX).tobytes()
    return sum(1 for value in cells if value) >= 0.2 * len(cells)


def _plain_words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def aim_at_label(action: Action, labels: Sequence[tuple[str, float, float]]) -> Action:
    """Move a click onto the nearby label that its intent names, e.g. "Click the Images link".

    Small models know what to click but can miss a small target by a few pixels and hit its neighbor.
    The longest label named in the intent wins, then the nearest. Without one, the click stays put.
    """
    named = _label_named_in(action, labels)
    if named is None:
        return action
    _, x, y = named
    return replace(action, x=x, y=y) if math.dist((x, y), (action.x, action.y)) > 4 else action  # type: ignore[arg-type]


def _label_named_in(action: Action, labels: Sequence[tuple[str, float, float]]) -> tuple[str, float, float] | None:
    if action.x is None or action.y is None:
        return None
    words = f" {_plain_words(action.intent)} "
    named = []
    for text, x, y in labels:
        label = _plain_words(text)
        if len(label) >= 2 and label not in _GENERIC_LABELS and f" {label} " in words:
            named.append((-len(label), math.dist((x, y), (action.x, action.y)), label, x, y))
    return min(named)[2:] if named else None


def takes_long_text(field: tuple[str, str]) -> bool:
    """Whether the focused element, as (role, description), can hold a long text. Search boxes cannot."""
    role, description = field
    return role not in ("AXSearchField", "AXComboBox", "AXTextField") and not re.search(r"\bsearch\b", description, re.I)


LONG_TEXT_CHARS = 200
WRONG_CELL_ERROR = "not typed: the click did not select the cell"
FILLED_CELL_ERROR = "not typed: the selected cell has a value already. Click an empty cell first"
WRONG_FIELD_ERROR = (
    "not typed: a search box or a one-line field is selected, not the page. "
    "Open a document or click the page first"
)


_GENERIC_LABELS = frozenset(
    {"button", "click", "field", "icon", "in", "link", "menu", "on", "open", "press", "select", "tab", "the", "to"}
)


def same_click(first: Action | None, second: Action) -> bool:
    """Whether `second` clicks the same spot as `first` in the same way."""
    return (
        first is not None
        and first.kind == second.kind == "click"
        and (first.button, first.clicks) == (second.button, second.clicks)
        and None not in (first.x, first.y, second.x, second.y)
        and math.dist((first.x, first.y), (second.x, second.y)) <= 12  # type: ignore[arg-type]
    )


# Provider shorthands that expand into several fixed steps; their steps are not judged one by one.
SHORTHAND_ACTIONS = frozenset({"open_app", "open_website"})
NO_FIELD_ERROR = (
    "nothing appeared on screen, so no text field was selected. "
    "Click the text field first, then type the text again"
)
SHORTCUT_INTENT = "Use the shortcut for "
NO_EFFECT_MENU_ERROR = "nothing changed: this menu command does not work now, e.g. because nothing is selected"
NO_SCROLL_ERROR = "nothing moved, so there is nothing more in that direction, or another part of the window scrolls"
NO_EFFECT_CLICK_ERROR = "nothing changed on screen. That was probably the wrong spot"


_CELL_INTENT = re.compile(r"Type into ([A-Z]{1,3}\d+)\b")


class RetypeGuard:
    """Stops the model from typing the same text into the same field again.

    Small models often do not notice that their text is already on screen and type it forever.
    Repeated short or single-character input such as "11" or "---" is left alone.
    """

    MAX_TOTAL = 2
    SAME_FIELD_UNITS = 60.0

    def __init__(self) -> None:
        self._in_field: set[str] = set()
        self._totals: dict[str, int] = {}
        self._last_click: tuple[float, float] | None = None
        self.unsent = False
        self._entered = False
        self._dropped_enters = 0
        self._shortcut: str | None = None

    @staticmethod
    def _key(action: Action) -> str | None:
        if action.kind != "type_text":
            return None
        key = "".join(ch for ch in (action.text or "").lower() if ch.isalnum())
        if len(key) < 3 or len(set(key)) == 1:
            return None
        cell = _CELL_INTENT.match(action.intent)
        return f"{cell.group(1)} {key}" if cell else key  # The same value can go into several cells.

    @staticmethod
    def _shortcut_key(action: Action) -> str | None:
        """The letter of a Cmd shortcut that is used once, such as Bold. Undo, paste and zoom may be repeated."""
        if action.kind != "hotkey":
            return None
        keys = {canonicalize_key(key) for key in action.keys or ()}
        rest = keys - {"meta", "shift"}
        letter = next(iter(rest)) if "meta" in keys and len(rest) == 1 else ""
        return "+".join(sorted(keys)) if len(letter) == 1 and letter.isalpha() and letter not in "zyvgd" else None

    def forget_shortcut(self) -> None:
        self._shortcut = None

    def is_repeat_shortcut(self, action: Action) -> bool:
        """Whether this is the shortcut that was just used. Again, it would undo Bold or open one more window."""
        key = self._shortcut_key(action)
        return key is not None and key == self._shortcut

    def is_repeat(self, action: Action) -> bool:
        key = self._key(action)
        return key is not None and (key in self._in_field or self._totals.get(key, 0) >= self.MAX_TOTAL)

    def is_repeat_enter(self, action: Action) -> bool:
        """Whether this presses Enter right after Enter, which makes Calculator repeat its last step.

        Refused at most twice in a row, in case the app really needs it.
        """
        if not (self._entered and action.kind == "press_key" and canonicalize_key(action.key or "") == "enter"):
            return False
        self._dropped_enters += 1
        return self._dropped_enters <= 2

    def record(self, action: Action) -> None:
        """Track an executed action; moving to another field allows the same text again."""
        if action.kind not in PASSIVE_ACTION_KINDS:
            self._entered = action.press_enter or (
                action.kind == "press_key" and canonicalize_key(action.key or "") == "enter"
            )
            self._dropped_enters = 0
            self._shortcut = self._shortcut_key(action)
        if action.kind == "type_text":
            key = self._key(action)
            if key is not None:
                self._in_field.add(key)
                self._totals[key] = self._totals.get(key, 0) + 1
            self.unsent = not action.press_enter
        elif action.kind == "press_key" and action.key == "enter":
            self.unsent = False
        elif action.kind == "click" and action.x is not None and action.y is not None:
            here = (action.x, action.y)
            if self._last_click is not None and math.dist(here, self._last_click) > self.SAME_FIELD_UNITS:
                self._in_field.clear()
            self._last_click = here
        elif action.kind in ("hotkey", "drag", "menu", "open") or (
            action.kind == "press_key" and action.key in ("tab", "up", "down", "left", "right")
        ):
            self._in_field.clear()

    def reset(self) -> None:
        """Forget everything, e.g. after the user gives a new instruction."""
        self.__init__()  # type: ignore[misc]


class ProviderError(RuntimeError):
    """Raised by an AgentProvider on API errors or unsupported model commands."""


class ModelFormatError(ProviderError):
    """Raised when a model's output violates the strict JSON/action schema (eligible for retry)."""


class _StoppedWhileThinking(Exception):
    """The user pressed Stop while the model was still working on its reply."""


class SignalAbortError(BaseException):
    """Raised when SIGTERM or SIGHUP interrupts an active computer-control session."""

    def __init__(self, signum: int) -> None:
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = f"signal {signum}"
        self.signum = signum
        self.signal_name = name
        super().__init__(f"interrupted by signal ({name})")


def _release_ignoring_signals(
    driver: ComputerDriver | None,
    safety_gate: SafetyGate | None,
) -> None:
    """Release all held keys/buttons while ignoring SIGTERM/SIGHUP/SIGINT so cleanup finishes atomically (U8)."""
    on_main = threading.current_thread() is threading.main_thread()
    masked: list[int] = [signal.SIGTERM, signal.SIGINT]
    if hasattr(signal, "SIGHUP"):
        masked.append(signal.SIGHUP)
    prev: dict[int, Any] = {}
    if on_main:
        for sig in masked:
            try:
                prev[sig] = signal.getsignal(sig)
                signal.signal(sig, signal.SIG_IGN)
            except (ValueError, OSError):
                pass
    try:
        if driver is not None:
            try:
                driver.release_all()
            except Exception:
                pass
        if safety_gate is not None:
            try:
                safety_gate.notify_release_all()
            except Exception:
                pass
    finally:
        if on_main:
            for sig, handler in prev.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass


@contextlib.contextmanager
def install_signal_abort_handlers(
    *,
    driver: ComputerDriver | None = None,
    safety_gate: SafetyGate | None = None,
    shutdown_event: threading.Event | None = None,
    force_exit_on_signal: bool = False,
) -> Iterator[threading.Event]:
    """Install signal handlers on the main thread that terminate dialogs and finish `release_all()` atomically.

    - Ignores any subsequent SIGTERM/SIGHUP/SIGINT until `release_all()` completes (U8).
    - Terminates any active approval dialog subprocesses so no orphaned dialog lingers (Minor SIGTERM).
    - Sets `shutdown_event` immediately so in-flight MCP threads abort (N1).
    - When `force_exit_on_signal=True` (used by `hai mcp`), also traps SIGINT (Ctrl+C) and calls
      `os._exit(128 + signum)` right after `release_all()` so stdin/anyio never blocks termination (R2).
    """
    cleanup_done = threading.Event()
    if threading.current_thread() is not threading.main_thread():
        yield cleanup_done
        return

    handled: list[int] = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        handled.append(signal.SIGHUP)
    if force_exit_on_signal:
        handled.append(signal.SIGINT)
    else:
        try:
            if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
                handled.append(signal.SIGINT)
        except (ValueError, OSError):
            pass
    all_mask: list[int] = list(dict.fromkeys(list(handled) + [signal.SIGINT]))

    previous: dict[int, Any] = {}

    def _on_signal(signum: int, _frame: Any) -> None:
        # U8: Mask further signals immediately so a second signal cannot interrupt release_all().
        for s in all_mask:
            try:
                signal.signal(s, signal.SIG_IGN)
            except (ValueError, OSError):
                pass
        if shutdown_event is not None:
            shutdown_event.set()
        try:
            terminate_active_dialogs()
        except Exception:
            pass
        if not cleanup_done.is_set():
            cleanup_done.set()
            if driver is not None:
                try:
                    driver.release_all()
                except Exception:
                    pass
            if safety_gate is not None:
                try:
                    safety_gate.notify_release_all()
                except Exception:
                    pass
        if force_exit_on_signal:
            try:
                sys.stderr.flush()
            except Exception:
                pass
            os._exit(128 + int(signum))
        if signum == signal.SIGINT:
            raise KeyboardInterrupt()
        raise SignalAbortError(signum)

    for sig in handled:
        try:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass

    try:
        yield cleanup_done
    finally:
        for sig, prev_handler in previous.items():
            try:
                signal.signal(sig, prev_handler)
            except (ValueError, OSError):
                pass


@dataclass
class StepOutcome:
    """Result of executing (or rejecting/dry-running) a single planned action."""

    step: int
    action: Action
    decision: SafetyDecision
    executed: bool
    error: str | None = None
    frame_after: ScreenFrame | None = None


@dataclass
class TurnRecord:
    """One model reasoning turn + resulting action outcomes for history & pruning."""

    turn: int
    model_text: str | None
    outcomes: list[StepOutcome] = field(default_factory=list)
    screenshot_frame: ScreenFrame | None = None
    format_error: str | None = None


@dataclass
class AgentTurnResult:
    """Structured response returned by an AgentProvider for a single turn."""

    actions: list[Action] = field(default_factory=list)
    final_text: str | None = None
    done: bool = False
    # The model expects these actions to finish the goal.
    finishes: bool = False
    interaction_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRunSummary:
    """Final status returned when AgentLoop finishes or aborts."""

    goal: str
    completed: bool
    aborted_reason: str | None
    final_text: str | None
    turns: list[TurnRecord]


class AgentProvider(Protocol):
    """Interface implemented by Gemini, Claude, OpenAI, or local VLM adapters."""

    def next_turn(
        self,
        *,
        goal: str,
        latest_frame: ScreenFrame,
        history: Sequence[TurnRecord],
        previous_outcomes: Sequence[StepOutcome],
        previous_interaction_id: str | None,
    ) -> AgentTurnResult: ...


def prune_history_screenshots(history: list[TurnRecord], keep_last: int = 3) -> None:
    """Drop old screenshot byte payloads beyond the most recent `keep_last` turns."""
    keep = max(1, keep_last)
    if len(history) <= keep:
        return
    for old_turn in history[:-keep]:
        old_turn.screenshot_frame = None
        for outcome in old_turn.outcomes:
            outcome.frame_after = None


class AgentLoop:
    """Executes an LLM vision-action loop safely across any ComputerDriver backend."""

    def __init__(
        self,
        *,
        driver: ComputerDriver,
        provider: AgentProvider,
        safety_gate: SafetyGate,
        max_width: int = 1280,
        jpeg_quality: int = 80,
        settle_delay_sec: float = 0.25,
        keep_screenshots: int = 3,
        max_format_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        cancel_event: threading.Event | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        drain_steering_fn: Callable[[], Sequence[str]] | None = None,
        mouse_takeover_stop: bool = False,
        mouse_takeover_threshold_px: float = 65.0,
        release_focus_fn: Callable[[], None] | None = None,
    ) -> None:
        self.driver = driver
        self.provider = provider
        self.safety_gate = safety_gate
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.settle_delay_sec = settle_delay_sec
        self.keep_screenshots = keep_screenshots
        self.max_format_retries = max(0, int(max_format_retries))
        self._sleep = sleep_fn
        self.cancel_event = cancel_event
        self.on_event = on_event
        self._drain_steering_fn = drain_steering_fn
        self._release_focus_fn = release_focus_fn
        self.mouse_takeover_stop = bool(mouse_takeover_stop)
        self.mouse_takeover_threshold_px = max(10.0, float(mouse_takeover_threshold_px))

    def _is_cancelled(self) -> bool:
        return bool(self.cancel_event is not None and self.cancel_event.is_set())

    def _emit(self, event_type: str, **payload: Any) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event({"type": event_type, **payload})
        except Exception:
            pass

    def _front_app(self) -> tuple[int | None, str | None]:
        try:
            return self.driver.get_frontmost_app()  # type: ignore[attr-defined]
        except Exception:
            return (None, None)

    def _is_opened(self, kind: str, name: str, before: tuple[int | None, str | None]) -> bool:
        """Whether app `name`, or for a website any browser, came to the front."""
        pid, front = self._front_app()
        if kind == "open_website":
            return is_browser(front)
        if pid is None or not front or front.lower() == "spotlight":
            return False
        wanted = name.strip().lower()
        names = {front.lower()}
        get_names = getattr(self.driver, "get_app_names", None)
        if callable(get_names):
            names |= {other.lower() for other in get_names(pid)}
        elif before[0] is not None and pid != before[0]:
            return True  # The reported name can be translated, so accept any newly opened app.
        return any(wanted in other or other in wanted for other in names if other)

    def _wait_until_opened(self, kind: str, name: str, before: tuple[int | None, str | None]) -> bool:
        """Wait up to about 6 seconds for an app or browser that was just opened, and return as soon as it shows."""
        self._give_focus_back()  # The user may have opened Seadive's bar over it.
        for _ in range(100):
            if self._is_opened(kind, name, before):
                return True
            if self._is_cancelled():
                break
            self._sleep_cancellable(0.06)
        return self._is_opened(kind, name, before)

    def _wait_for_page(
        self, before: ScreenFrame, seconds: float, latest: ScreenFrame | None = None
    ) -> ScreenFrame:
        """Return a fresh screenshot, waiting up to `seconds` for a page other than `before`."""
        waited = 0.0
        if latest is None:
            latest = self.driver.screenshot(max_width=self.max_width, quality=self.jpeg_quality)
        while waited < seconds and not page_changed(before, latest) and not self._is_cancelled():
            self._sleep_cancellable(0.15)
            waited += 0.15
            latest = self.driver.screenshot(max_width=self.max_width, quality=self.jpeg_quality)
        return latest

    def _wait_until_loaded(self, before: ScreenFrame, title_before: str, seconds: float, check: Callable[[], None]) -> ScreenFrame | None:
        """Wait for a web page until it is there and stands still, but at most `seconds`. Returns the last screenshot."""
        deadline = time.monotonic() + seconds
        latest, still, shot_taken = before, 0, False
        for pause in (0.15, *[0.05] * 45):
            check()
            self._sleep_cancellable(min(pause, max(0.0, deadline - time.monotonic())))
            try:
                title = self.driver.get_window_title()  # type: ignore[attr-defined]  # A browser shows the title of the page there.
                # Skip taking expensive screenshots while the browser still shows the old title, until deadline.
                if title in (None, "", title_before) and time.monotonic() < deadline:
                    continue
                newer = self.driver.screenshot(max_width=self.max_width, quality=self.jpeg_quality)
                shot_taken = True
            except Exception:
                return None  # The caller takes the next one, and reports it if that fails too.
            # The old page often stays in view until the new one can be shown, and then come pale boxes.
            is_new = title not in (None, "", title_before) and page_changed(before, newer) and shows_much(newer)
            still = still + 1 if is_new and not page_changed(latest, newer) else 0
            latest = newer
            if still == 1 or time.monotonic() >= deadline:
                break
        if not shot_taken:
            try:
                latest = self.driver.screenshot(max_width=self.max_width, quality=self.jpeg_quality)
            except Exception:
                return None
        check()
        return latest

    def _wait_until_browser_page(
        self, before: ScreenFrame, seconds: float, check: Callable[[], None], front_before: tuple[int | None, str | None]
    ) -> ScreenFrame | None:
        """Wait for a newly-launched browser tab to come forward and render, without sleeping a blind 2 s."""
        deadline = time.monotonic() + seconds
        latest, still = before, 0
        # 1. Wait until a browser is frontmost.
        while not self._is_opened("open_website", "", front_before) and time.monotonic() < deadline:
            check()
            if self._is_cancelled():
                return None
            self._sleep_cancellable(min(0.06, max(0.0, deadline - time.monotonic())))
        # 2. Wait for the page to render and settle.
        for pause in (0.15, *[0.06] * 35):
            if time.monotonic() >= deadline or self._is_cancelled():
                break
            check()
            self._sleep_cancellable(min(pause, max(0.0, deadline - time.monotonic())))
            try:
                newer = self.driver.screenshot(max_width=self.max_width, quality=self.jpeg_quality)
            except Exception:
                return None
            ready = page_changed(before, newer) and shows_much(newer) and not looks_blank(newer)
            still = still + 1 if ready and not page_changed(latest, newer) else 0
            latest = newer
            if still == 1:
                break
        check()
        return latest if latest is not before else None

    def _wait_until_changed(self, before: ScreenFrame, seconds: float, check: Callable[[], None]) -> ScreenFrame | None:
        """Wait up to `seconds` for a new document/window to appear, returning as soon as the screen changes."""
        deadline = time.monotonic() + seconds
        for pause in (0.12, *[0.08] * 20):
            if time.monotonic() >= deadline or self._is_cancelled():
                break
            check()
            self._sleep_cancellable(min(pause, max(0.0, deadline - time.monotonic())))
            try:
                newer = self.driver.screenshot(max_width=self.max_width, quality=self.jpeg_quality)
            except Exception:
                return None
            if screen_changed(before, newer, min_width=6):
                check()
                return newer
        return None

    def _wait_while_blank(self, latest: ScreenFrame) -> ScreenFrame:
        """A page that is still empty tells the model nothing, so give it a moment to load."""
        waited = 0.0
        while waited < BLANK_PAGE_WAIT_SEC and looks_blank(latest) and not self._is_cancelled():
            self._sleep_cancellable(0.2)
            waited += 0.2
            latest = self.driver.screenshot(max_width=self.max_width, quality=self.jpeg_quality)
        return latest

    def _sleep_cancellable(self, seconds: float) -> None:
        dur = max(0.0, float(seconds))
        if dur <= 0.0:
            return
        if self.cancel_event is not None and self._sleep is time.sleep:
            self.cancel_event.wait(dur)
            return
        self._sleep(dur)

    def _ask_provider(self, **kwargs: Any) -> AgentTurnResult:
        """Ask the model for the next step, but return at once if the user presses Stop.

        A late reply is ignored, so nothing it asks for is ever done.
        """
        if self.cancel_event is None:
            return self.provider.next_turn(**kwargs)
        finished = threading.Event()
        results: list[AgentTurnResult] = []
        errors: list[Exception] = []

        def _ask() -> None:
            try:
                results.append(self.provider.next_turn(**kwargs))
            except Exception as exc:
                errors.append(exc)
            finally:
                finished.set()

        threading.Thread(target=_ask, name="hai-model-request", daemon=True).start()
        while not finished.wait(0.05):
            if self._is_cancelled():
                cancel = getattr(self.provider, "cancel", None)
                if callable(cancel):
                    with contextlib.suppress(Exception):
                        cancel()
                raise _StoppedWhileThinking
        if errors:
            raise errors[0]
        return results[0]

    def _give_focus_back(self) -> None:
        """If Seadive's own window is in front, return focus to the target app before acting.

        If that does not work, SafetyGate still refuses the action.
        """
        if self._release_focus_fn is None or not self.safety_gate.is_self_frontmost(self.driver):
            return
        self._release_focus_fn()
        clock = self.safety_gate.clock_fn
        deadline = clock() + FOCUS_RETURN_TIMEOUT_SEC
        while (
            clock() < deadline
            and not self._is_cancelled()
            and self.safety_gate.is_self_frontmost(self.driver)
        ):
            self.safety_gate.sleep_fn(0.05)

    def _check_screen(self) -> None:
        """Stop when the Mac was locked or its screen went dark: Seadive would only click on a black picture."""
        unusable = getattr(self.driver, "screen_unusable", None)
        if callable(unusable) and (reason := unusable()):
            raise SafetyAbortError(reason)

    def _read_cursor(self) -> tuple[float, float] | None:
        fn = getattr(self.driver, "get_cursor_position", None)
        if not callable(fn):
            return None
        try:
            pos = fn()
            if isinstance(pos, tuple) and len(pos) == 2:
                return (float(pos[0]), float(pos[1]))
        except Exception:
            pass
        return None

    def run(self, goal: str) -> AgentRunSummary:
        """Run the Observe -> Reason -> SafetyGate -> Act loop until done or halted."""
        history: list[TurnRecord] = []
        previous_outcomes: list[StepOutcome] = []
        previous_interaction_id: str | None = None
        final_text: str | None = None
        aborted_reason: str | None = None
        completed = False
        system_lock = self.safety_gate.make_system_lock()
        cleanup_done_ref: list[threading.Event] = []
        steering_notes: list[str] = []
        retype_guard = RetypeGuard()
        repeat_only_turns = 0
        typing_was_visible = True
        claimed_done_without_typing = False
        last_click: Action | None = None
        dead_label: str | None = None  # What the last click hit, if nothing happened.
        warned_click: Action | None = None  # A spot the user may really want clicked again.
        last_click_frames: tuple[ScreenFrame, ScreenFrame] | None = None
        unopened: tuple[str, str] | None = None  # (open_app or open_website, name)
        front_before_open: tuple[int | None, str | None] = (None, None)
        title_before_open: str | None = None
        expected_cursor: list[tuple[float, float] | None] = [None]

        def _pull_steering(turn: int) -> list[str]:
            if self._drain_steering_fn is None:
                return []
            try:
                raw = list(self._drain_steering_fn() or [])
            except Exception:
                return []
            cleaned = [str(item).strip() for item in raw if str(item).strip()]
            if not cleaned:
                return []
            steering_notes.extend(cleaned)
            retype_guard.reset()
            if len(steering_notes) > 10:
                del steering_notes[:-10]
            self._emit("steering_applied", turn=turn, notes=cleaned)
            return cleaned

        def _effective_goal() -> str:
            if not steering_notes:
                return goal
            bullets = "\n".join(f"- {note}" for note in steering_notes)
            return (
                f"{goal}\n\n"
                "LIVE USER STEERING UPDATES (prioritize the latest instruction):\n"
                f"{bullets}"
            )

        def _mouse_taken_over() -> bool:
            if not self.mouse_takeover_stop or self.safety_gate.policy.mode == "dry-run":
                return False
            ref = expected_cursor[0]
            if ref is None:
                return False
            cur = self._read_cursor()
            if cur is None:
                return False
            return math.hypot(cur[0] - ref[0], cur[1] - ref[1]) >= self.mouse_takeover_threshold_px

        def _wait_for_mouse_to_rest(turn: int) -> bool:
            """Let the user finish with the mouse; False if it never rests before the timeout.

            Seadive is not using the mouse while the model thinks or during passive steps, so moving
            it then is ordinary use of the computer, not a takeover. Acting while the user is mid-movement would still
            fight them for the cursor, so wait until it rests.
            """
            if not _mouse_taken_over():
                return True
            self._emit("waiting_mouse", turn=turn)
            clock = self.safety_gate.clock_fn
            started = still_since = clock()
            last = self._read_cursor()
            try:
                while not self._is_cancelled():
                    self.safety_gate.check_failsafe_corner(self.driver)
                    now = clock()
                    cur = self._read_cursor()
                    if cur is None or last is None or math.dist(cur, last) > MOUSE_STILL_TOLERANCE_PX:
                        still_since, last = now, cur
                    elif now - still_since >= MOUSE_STILL_SEC:
                        expected_cursor[0] = cur
                        return True
                    if now - started >= MOUSE_STILL_TIMEOUT_SEC:
                        return False
                    self.safety_gate.sleep_fn(0.05)
                return True
            finally:
                self.safety_gate._paused_sec += max(0.0, clock() - started)

        self._emit(
            "session_started",
            goal=goal,
            mode=self.safety_gate.policy.mode,
            audit_dir=str(self.safety_gate.policy.audit_dir)
            if self.safety_gate.policy.audit_dir is not None
            else None,
        )

        try:
            with install_signal_abort_handlers(
                driver=self.driver,
                safety_gate=self.safety_gate,
            ) as cleanup_done:
                cleanup_done_ref.append(cleanup_done)
                self.safety_gate.start_session()

                def _capture_diff_frame(fallback: ScreenFrame) -> ScreenFrame:
                    fn = getattr(self.driver, "capture_comparison_frame", None)
                    if callable(fn):
                        try:
                            frame = fn(max_width=self.max_width, quality=self.jpeg_quality)
                            if frame is not None:
                                return frame
                        except Exception:
                            pass
                    return fallback

                # R1 / Minor D: Verify Accessibility focus immediately, then wait to leave terminal/Seadive.
                if self.safety_gate.policy.mode != "dry-run" and self.safety_gate.policy.startup_focus_wait_sec > 0.0:
                    self._emit(
                        "waiting_focus",
                        seconds=self.safety_gate.policy.startup_focus_wait_sec,
                    )
                ok_initial, initial_reason = self.safety_gate.wait_for_initial_focus(
                    driver=self.driver,
                    is_cancelled_fn=self._is_cancelled,
                )
                if self._is_cancelled():
                    aborted_reason = "stopped by user"
                    latest_frame = None
                elif not ok_initial:
                    aborted_reason = f"startup focus check failed: {initial_reason}"
                    latest_frame = None
                else:
                    if callable(think_ahead := getattr(self.provider, "think_ahead", None)):
                        think_ahead(goal)
                    try:
                        latest_frame = self.driver.screenshot(
                            max_width=self.max_width, quality=self.jpeg_quality
                        )
                    except Exception as exc:
                        aborted_reason = f"initial screenshot failed: {exc}"
                        latest_frame = None

                if latest_frame is not None:
                    self.safety_gate.record_frame(
                        _capture_diff_frame(latest_frame), count_for_stuck=False
                    )
                    expected_cursor[0] = self._read_cursor()

                turn_index = 0
                consecutive_format_errors = 0
                consecutive_dropped_plans = 0
                last_refusal_reason: str | None = None
                consecutive_refusals = 0
                needs_fresh_frame = False

                def _abort_check_for_lock() -> None:
                    if self._is_cancelled():
                        raise SafetyAbortError("stopped by user")
                    self.safety_gate.check_failsafe_corner(self.driver)

                def _acquire_lock_with_pause(wait_sec: float) -> tuple[bool, bool]:
                    waited_box = [False]
                    t0 = self.safety_gate.clock_fn()

                    def _on_wait() -> None:
                        waited_box[0] = True
                        # #3: Never keep Cmd/modifiers held while waiting for another Seadive process.
                        try:
                            self.driver.release_all()
                        except Exception:
                            pass
                        self.safety_gate.notify_release_all()
                        self._emit(
                            "waiting_lock",
                            seconds=wait_sec,
                        )
                        print(
                            f"[Seadive] Another Seadive action or approval dialog is open. "
                            f"Waiting up to {wait_sec:.0f}s...",
                            file=sys.stderr,
                            flush=True,
                        )

                    try:
                        ok = system_lock.acquire_with_wait(
                            wait_sec,
                            clock_fn=self.safety_gate.clock_fn,
                            sleep_fn=self.safety_gate.sleep_fn,
                            poll_sec=self.safety_gate.policy.refocus_poll_sec,
                            abort_check=_abort_check_for_lock,
                            on_wait=_on_wait,
                        )
                    finally:
                        if waited_box[0]:
                            self.safety_gate._paused_sec += max(
                                0.0, self.safety_gate.clock_fn() - t0
                            )
                            # The other Seadive process (or the user answering its dialog) may have
                            # moved the mouse while we waited; that is not a takeover of this run.
                            expected_cursor[0] = self._read_cursor()
                    return (ok, waited_box[0])

                def _probe_frame() -> ScreenFrame:
                    if self.settle_delay_sec > 0:
                        self._sleep_cancellable(min(0.15, self.settle_delay_sec))
                    fn = getattr(self.driver, "capture_comparison_frame", None)
                    if callable(fn):
                        try:
                            frame = fn(max_width=self.max_width, quality=self.jpeg_quality)
                            if frame is not None:
                                return frame
                        except Exception:
                            pass
                    return self.driver.screenshot(
                        max_width=self.max_width, quality=self.jpeg_quality
                    )

                while latest_frame is not None:
                    if self._is_cancelled():
                        aborted_reason = "stopped by user"
                        break

                    # #5: Before calling the model, wait for any open approval dialog/lock to finish
                    # so `hai run` never burns LLM calls or aborts early when another Seadive process is busy.
                    if (
                        self.safety_gate.policy.mode != "dry-run"
                        and self.safety_gate.policy.lock_wait_sec > 0.0
                    ):
                        lock_ok, waited_for_lock = _acquire_lock_with_pause(
                            self.safety_gate.policy.lock_wait_sec
                        )
                        if not lock_ok:
                            aborted_reason = (
                                f"timed out waiting {self.safety_gate.policy.lock_wait_sec:.0f}s "
                                "for another Seadive action or approval dialog to finish"
                            )
                            break
                        system_lock.release()
                        if waited_for_lock:
                            needs_fresh_frame = True

                    # Minor #1: Never feed a stale pre-click image to the model after screenshot failure.
                    if needs_fresh_frame:
                        try:
                            latest_frame = self.driver.screenshot(
                                max_width=self.max_width, quality=self.jpeg_quality
                            )
                            needs_fresh_frame = False
                        except Exception as exc:
                            aborted_reason = (
                                f"post-action screenshot failed (action WAS executed): {exc}"
                            )
                            break

                    turn_index += 1
                    _pull_steering(turn_index)
                    self.safety_gate.check_runtime_limits(self.driver)
                    self._check_screen()
                    self._emit(
                        "turn_started",
                        turn=turn_index,
                        frame=latest_frame,
                    )
                    self._emit("model_thinking", turn=turn_index)

                    try:
                        result = self._ask_provider(
                            goal=_effective_goal(),
                            latest_frame=latest_frame,
                            history=history,
                            previous_outcomes=previous_outcomes,
                            previous_interaction_id=previous_interaction_id,
                        )
                    except _StoppedWhileThinking:
                        aborted_reason = "stopped by user"
                        break
                    except ModelFormatError as exc:
                        # R5: Keep strict parser, but feed format error back and allow up to 2 retries.
                        consecutive_format_errors += 1
                        if consecutive_format_errors > self.max_format_retries:
                            aborted_reason = f"provider error: {exc}"
                            break
                        history.append(
                            TurnRecord(
                                turn=turn_index,
                                model_text=None,
                                screenshot_frame=latest_frame,
                                format_error=str(exc),
                            )
                        )
                        prune_history_screenshots(history, keep_last=self.keep_screenshots)
                        continue
                    except (ProviderError, ValueError) as exc:
                        aborted_reason = f"provider error: {exc}"
                        break
                    except Exception as exc:
                        aborted_reason = f"provider API error ({type(exc).__name__}): {exc}"
                        break

                    mouse_rested = _wait_for_mouse_to_rest(turn_index)
                    if self._is_cancelled():
                        aborted_reason = "stopped by user"
                        break
                    if not mouse_rested:
                        aborted_reason = "paused: human mouse takeover detected"
                        break

                    # Advance the chain BEFORE any early `continue`: the next turn answers this
                    # response's function calls, so it must reference this response's interaction id.
                    consecutive_format_errors = 0
                    previous_interaction_id = result.interaction_id or previous_interaction_id

                    # If the user sent a live steering instruction while the model was thinking,
                    # skip executing the stale plan and re-query immediately with the updated goal!
                    arrived_during_think = _pull_steering(turn_index)
                    if arrived_during_think and result.actions:
                        stale_reason = f"superseded by live user steering: {arrived_during_think[-1]}"
                        stale_outcomes = [
                            StepOutcome(
                                step=self.safety_gate.step_count,
                                action=act,
                                decision=SafetyDecision(
                                    allowed=False,
                                    dry_run=False,
                                    reason=stale_reason,
                                ),
                                executed=False,
                                error=stale_reason,
                                frame_after=latest_frame,
                            )
                            for act in result.actions
                        ]
                        history.append(
                            TurnRecord(
                                turn=turn_index,
                                model_text=result.final_text,
                                outcomes=stale_outcomes,
                                screenshot_frame=latest_frame,
                            )
                        )
                        previous_outcomes = stale_outcomes
                        prune_history_screenshots(history, keep_last=self.keep_screenshots)
                        needs_fresh_frame = True
                        continue

                    final_text = result.final_text or final_text

                    turn_record = TurnRecord(
                        turn=turn_index,
                        model_text=result.final_text,
                        screenshot_frame=latest_frame,
                    )
                    history.append(turn_record)
                    self._emit(
                        "model_plan",
                        turn=turn_index,
                        action_count=len(result.actions),
                        done=bool(result.done or not result.actions),
                        final_text=result.final_text,
                    )

                    if result.done or not result.actions:
                        if arrived_during_think or _pull_steering(turn_index):
                            # This response made no function calls, so there is nothing to answer;
                            # resending older outcomes would answer the same calls twice.
                            previous_outcomes = []
                            needs_fresh_frame = True
                            continue
                        if unopened is not None and self._is_opened(*unopened, front_before_open):
                            unopened = None  # It was only slow to open.
                        if unopened is not None:
                            if claimed_done_without_typing:
                                aborted_reason = f"{unopened[1]} did not open"
                                break
                            claimed_done_without_typing = True
                            needs_fresh_frame = True
                            continue
                        if not typing_was_visible:
                            # The text never appeared, so "done" is wrong. Say so once, then stop.
                            if claimed_done_without_typing:
                                aborted_reason = (
                                    "Stuck-loop detected: typing did not change the screen, "
                                    "so no text field seems to be selected"
                                )
                                break
                            claimed_done_without_typing = True
                            needs_fresh_frame = True
                            continue
                        completed = True
                        break

                    current_outcomes: list[StepOutcome] = []
                    executed_actions: list[Action] = []
                    batch_abort_reason: str | None = None
                    post_action_screenshot_failed = False
                    dropped_stale_plan = False
                    user_stepped_in = False
                    dropped_from_idx: int | None = None
                    preempted_by_steering = False
                    dropped_repeats = 0

                    for act_idx, action in enumerate(result.actions):
                        if self._is_cancelled():
                            aborted_reason = "stopped by user"
                            break
                        after_passive = act_idx > 0 and result.actions[act_idx - 1].kind in PASSIVE_ACTION_KINDS
                        if after_passive or action.kind in PASSIVE_ACTION_KINDS:
                            mouse_free = _wait_for_mouse_to_rest(turn_index)
                            if self._is_cancelled():
                                aborted_reason = "stopped by user"
                                break
                        elif _mouse_taken_over():
                            # The user stepped in, so the rest of this plan may be wrong. Let them
                            # finish, then look at the screen again.
                            mouse_free = _wait_for_mouse_to_rest(turn_index)
                            if self._is_cancelled():
                                aborted_reason = "stopped by user"
                                break
                            if mouse_free:
                                needs_fresh_frame = True
                                dropped_stale_plan = user_stepped_in = True
                                dropped_from_idx = act_idx
                                break
                        else:
                            mouse_free = True
                        if not mouse_free:
                            aborted_reason = "paused: human mouse takeover detected"
                            break

                        # Check for live mid-batch steering before every queued action.
                        if act_idx > 0:
                            mid_steer = _pull_steering(turn_index)
                            if mid_steer:
                                steer_reason = f"superseded by live user steering: {mid_steer[-1]}"
                                for rem_act in result.actions[act_idx:]:
                                    rem_outcome = StepOutcome(
                                        step=self.safety_gate.step_count,
                                        action=rem_act,
                                        decision=SafetyDecision(
                                            allowed=False,
                                            dry_run=False,
                                            reason=steer_reason,
                                        ),
                                        executed=False,
                                        error=steer_reason,
                                        frame_after=latest_frame,
                                    )
                                    current_outcomes.append(rem_outcome)
                                    self._emit("step_outcome", turn=turn_index, outcome=rem_outcome)
                                preempted_by_steering = True
                                needs_fresh_frame = True
                                break

                        if batch_abort_reason is not None:
                            outcome = StepOutcome(
                                step=self.safety_gate.step_count,
                                action=action,
                                decision=SafetyDecision(
                                    allowed=False,
                                    dry_run=False,
                                    reason=batch_abort_reason,
                                ),
                                executed=False,
                                error=batch_abort_reason,
                                frame_after=latest_frame,
                            )
                            current_outcomes.append(outcome)
                            self._emit("step_outcome", turn=turn_index, outcome=outcome)
                            continue

                        # Several Enters in one reply are deliberate; one more in the next reply is not.
                        repeats_enter = act_idx == 0 and retype_guard.is_repeat_enter(action)
                        repeats_shortcut = act_idx == 0 and retype_guard.is_repeat_shortcut(action)
                        if repeats_enter or repeats_shortcut or retype_guard.is_repeat(action):
                            if action.press_enter and retype_guard.unsent:
                                # The text is there but was never submitted: only submit it.
                                action = Action(
                                    kind="press_key",
                                    key="enter",
                                    intent=action.intent,
                                    require_confirmation=action.require_confirmation,
                                    call_id=action.call_id,
                                    raw_name=action.raw_name,
                                )
                            else:
                                dropped_repeats += 0 if repeats_enter else 1
                                already = "this text was already typed"
                                if repeats_enter:
                                    already = "Enter was already pressed"
                                elif repeats_shortcut:
                                    already = "this shortcut was just used and worked"
                                repeat_reason = (
                                    f"not repeated: {already}. If the goal is achieved, "
                                    'reply with "done": true'
                                )
                                outcome = StepOutcome(
                                    step=self.safety_gate.step_count,
                                    action=action,
                                    decision=SafetyDecision(allowed=False, dry_run=False, reason=repeat_reason),
                                    executed=False,
                                    error=repeat_reason,
                                    frame_after=latest_frame,
                                )
                                current_outcomes.append(outcome)
                                self._emit("step_outcome", turn=turn_index, outcome=outcome)
                                continue

                        get_cells = getattr(self.driver, "get_selected_cells", None)
                        cell = _TYPES_INTO_CELL.match(action.intent) if action.kind == "type_text" else None
                        after_tab = bool(current_outcomes) and current_outcomes[-1].action.kind == "press_key"
                        chosen = get_cells() if (cell or action.only_empty) and not after_tab and callable(get_cells) else {}
                        cell_error = None
                        if chosen and cell and cell.group(1) not in chosen:
                            # E.g. the cell was half hidden behind the tabs. Typing now would replace another one.
                            cell_error = WRONG_CELL_ERROR
                        elif chosen and action.kind == "type_text" and action.only_empty and all(chosen.values()):
                            cell_error = FILLED_CELL_ERROR
                        if cell_error is not None:
                            self.safety_gate.record_dropped_plan()
                            outcome = StepOutcome(
                                step=self.safety_gate.step_count,
                                action=action,
                                decision=SafetyDecision(allowed=False, dry_run=False, reason=cell_error),
                                executed=False,
                                error=cell_error,
                                frame_after=latest_frame,
                            )
                            current_outcomes.append(outcome)
                            self._emit("step_outcome", turn=turn_index, outcome=outcome)
                            batch_abort_reason = f"skipped: {cell_error}"
                            continue

                        get_before = getattr(self.driver, "get_text_before_cursor", None)
                        if action.kind == "type_text" and action.only_empty and (action.text or " ")[0].isalnum() and callable(get_before):
                            before = get_before()
                            if isinstance(before, str) and before and before[-1] in ".!?:;,":
                                action = replace(action, text=f" {action.text}")  # Else the sentences stick together.

                        label_name: str | None = None
                        get_field = getattr(self.driver, "get_focused_field", None)
                        typed_text = action.text or ""
                        if (
                            action.kind == "type_text"
                            and (len(typed_text) > LONG_TEXT_CHARS or "\n" in typed_text.strip())
                            and callable(get_field)
                            and (field := get_field()) is not None
                            and not takes_long_text(field)
                        ):
                            self.safety_gate.record_dropped_plan()
                            outcome = StepOutcome(
                                step=self.safety_gate.step_count,
                                action=action,
                                decision=SafetyDecision(allowed=False, dry_run=False, reason=WRONG_FIELD_ERROR),
                                executed=False,
                                error=WRONG_FIELD_ERROR,
                                frame_after=latest_frame,
                            )
                            current_outcomes.append(outcome)
                            self._emit("step_outcome", turn=turn_index, outcome=outcome)
                            batch_abort_reason = f"skipped: {WRONG_FIELD_ERROR}"
                            continue

                        get_behind = getattr(self.driver, "get_app_behind", None)
                        if action.kind == "click" and None not in (action.x, action.y) and callable(get_behind):
                            behind = get_behind(action.x, action.y)
                            if behind and behind.lower() not in goal.lower():
                                self.safety_gate.record_dropped_plan()
                                behind_reason = (
                                    f"not clicked: that spot is a window of {escape_control_chars(behind)[:60]} behind the app "
                                    "you work in. Choose something inside the window in front"
                                )
                                outcome = StepOutcome(
                                    step=self.safety_gate.step_count,
                                    action=action,
                                    decision=SafetyDecision(allowed=False, dry_run=False, reason=behind_reason),
                                    executed=False,
                                    error=behind_reason,
                                    frame_after=latest_frame,
                                )
                                current_outcomes.append(outcome)
                                self._emit("step_outcome", turn=turn_index, outcome=outcome)
                                batch_abort_reason = f"skipped: {behind_reason}"
                                continue

                        get_labels = getattr(self.driver, "get_labels_near", None)
                        if action.kind == "click" and None not in (action.x, action.y) and callable(get_labels):
                            # Before the safety check, so the user approves the spot that is really clicked.
                            labels = get_labels(action.x, action.y)
                            if not action.exact:
                                action = aim_at_label(action, labels)
                            aimed_label = _label_named_in(action, labels)
                            label_name = aimed_label[0] if aimed_label else None
                            if (
                                label_name is not None
                                and label_name == dead_label
                                and (action.button, action.clicks) == ("left", 1)
                            ):
                                # The last click hit this very item and nothing happened: it was only
                                # selected, like a template in a start screen. Those open on a double-click.
                                action = replace(action, clicks=2)

                        if (
                            len(result.actions) == 1
                            and same_click(last_click, action)
                            and not same_click(warned_click, action)
                        ):
                            # The first click may have worked: a slow page can still show its old content,
                            # and a small model does not always notice the new one. Ask once.
                            seen_frame = latest_frame
                            loaded = last_click_frames is not None and page_changed(*last_click_frames)
                            wait_sec = 0.0 if loaded else PAGE_LOAD_WAIT_SEC
                            latest_frame = self._wait_for_page(seen_frame, wait_sec)
                            if loaded or page_changed(seen_frame, latest_frame):
                                warned_click = action
                                self.safety_gate.record_dropped_plan()
                                repeat_reason = (
                                    "not repeated: your first click there worked, and the new page is on screen now. "
                                    'If the goal is achieved, reply with "done": true'
                                )
                                outcome = StepOutcome(
                                    step=self.safety_gate.step_count,
                                    action=action,
                                    decision=SafetyDecision(allowed=False, dry_run=False, reason=repeat_reason),
                                    executed=False,
                                    error=repeat_reason,
                                    frame_after=latest_frame,
                                )
                                current_outcomes.append(outcome)
                                self._emit("step_outcome", turn=turn_index, outcome=outcome)
                                continue

                        try:
                            validate_action(action)
                        except ValueError as exc:
                            err_msg = f"invalid action parameters: {exc}"
                            outcome = StepOutcome(
                                step=self.safety_gate.step_count,
                                action=action,
                                decision=SafetyDecision(
                                    allowed=False,
                                    dry_run=False,
                                    reason=err_msg,
                                ),
                                executed=False,
                                error=err_msg,
                                frame_after=latest_frame,
                            )
                            current_outcomes.append(outcome)
                            self._emit("step_outcome", turn=turn_index, outcome=outcome)
                            batch_abort_reason = f"skipped: earlier action '{action.kind}' invalid ({exc})"
                            continue

                        # Minor dry-run: read-only dry-run never opens dialogs or injects input,
                        # so it does not contend on the cross-process action lock.
                        is_dry_run = self.safety_gate.policy.mode == "dry-run"
                        if not is_dry_run:
                            lock_wait = self.safety_gate.policy.lock_wait_sec
                            acquired_lock, waited_for_action_lock = _acquire_lock_with_pause(
                                lock_wait
                            )
                            if not acquired_lock:
                                busy_reason = (
                                    "refused: another Seadive action or approval dialog is already in progress"
                                )
                                outcome = StepOutcome(
                                    step=self.safety_gate.step_count,
                                    action=action,
                                    decision=SafetyDecision(
                                        allowed=False,
                                        dry_run=False,
                                        reason=busy_reason,
                                    ),
                                    executed=False,
                                    error=busy_reason,
                                    frame_after=latest_frame,
                                )
                                current_outcomes.append(outcome)
                                self._emit("step_outcome", turn=turn_index, outcome=outcome)
                                batch_abort_reason = f"skipped: {busy_reason}"
                                continue
                            if waited_for_action_lock:
                                # #6: Another Seadive process ran while we waited — drop this stale
                                # plan, release the lock, take a fresh screenshot, and re-query.
                                system_lock.release()
                                needs_fresh_frame = True
                                dropped_stale_plan = True
                                dropped_from_idx = act_idx
                                break

                        self._emit("action_started", turn=turn_index, action=action)
                        if action.raw_name in SHORTHAND_ACTIONS and action.kind in ("hotkey", "open"):
                            front_before_open = self._front_app()
                            get_title = getattr(self.driver, "get_window_title", None)
                            # A browser that was not in front may show an old page first, so that one gets its full time.
                            title_before_open = get_title() if action.kind == "hotkey" and callable(get_title) else None

                        try:
                            if not is_dry_run and (action.kind in TARGET_PINNED_ACTION_KINDS or action.kind == "open"):
                                self._give_focus_back()
                            glide = getattr(self.driver, "glide_to", None)
                            skip_glide = action.kind == "scroll" and action.intent == "Look further down the page"
                            if not is_dry_run and not skip_glide and action.kind in ("click", "drag", "scroll") and callable(glide):
                                # Before the safety check, so nothing can change between it and the click.
                                if action.x is not None and action.y is not None:
                                    glide(action.x, action.y)
                                    expected_cursor[0] = self._read_cursor()
                            self._check_screen()  # The model may have thought for a while.
                            prompts_before = self.safety_gate.confirm_prompt_count
                            decision = self.safety_gate.evaluate(
                                action,
                                driver=self.driver,
                                latest_frame=latest_frame,
                                is_cancelled_fn=self._is_cancelled,
                            )
                            if self.safety_gate.confirm_prompt_count != prompts_before:
                                # Moving the mouse to click Approve/Deny is not a takeover.
                                expected_cursor[0] = self._read_cursor()
                            if not decision.allowed:
                                outcome = StepOutcome(
                                    step=self.safety_gate.step_count,
                                    action=action,
                                    decision=decision,
                                    executed=False,
                                    frame_after=latest_frame,
                                )
                                current_outcomes.append(outcome)
                                self._emit("step_outcome", turn=turn_index, outcome=outcome)
                                if not decision.dry_run:
                                    batch_abort_reason = (
                                        f"skipped: earlier action '{action.kind}' was rejected ({decision.reason})"
                                    )
                                continue

                            if not is_dry_run and not system_lock.verify_still_held():
                                raise SafetyAbortError(
                                    "action lock file was deleted or replaced during approval"
                                )

                            # 1. Dispatch the action with per-chunk / pre-mouse focus & failsafe verification.
                            try:
                                max_wait = self.safety_gate.clamp_wait_seconds(action.seconds)
                                focus_verifier = self.safety_gate.make_focus_verifier(
                                    self.driver,
                                    decision,
                                    is_cancelled_fn=self._is_cancelled,
                                    system_lock=None if is_dry_run else system_lock,
                                    allow_own_window=action.kind == "wait",
                                )
                                if self.mouse_takeover_stop and action.kind == "type_text":
                                    base_verifier = focus_verifier

                                    def _takeover_aware_verifier() -> None:
                                        base_verifier()
                                        if _mouse_taken_over():
                                            raise SafetyAbortError("paused: human mouse takeover detected")

                                    focus_verifier = _takeover_aware_verifier
                                page_frame: ScreenFrame | None = None
                                if action.kind == "wait" and action.raw_name == "open_website":
                                    if title_before_open:
                                        page_frame = self._wait_until_loaded(
                                            latest_frame, title_before_open, min(action.seconds, max_wait), focus_verifier
                                        )
                                        max_wait = max_wait if page_frame is None else 0.0
                                    elif action.intent.startswith(SHORTHAND_WAIT_PREFIX):
                                        page_frame = self._wait_until_browser_page(
                                            latest_frame, min(action.seconds, max_wait), focus_verifier, front_before_open
                                        )
                                        if page_frame is not None:
                                            max_wait = 0.0
                                elif (
                                    action.kind == "wait"
                                    and action.raw_name == "open_app"
                                    and action.intent.startswith(SHORTHAND_WAIT_PREFIX)
                                ):
                                    # Proceed as soon as the app comes to the front instead of sleeping blindly.
                                    app_name = action.intent.removeprefix(SHORTHAND_WAIT_PREFIX)
                                    wait_limit = min(action.seconds, max_wait)
                                    waited = 0.0
                                    while waited < wait_limit and not self._is_opened("open_app", app_name, front_before_open):
                                        focus_verifier()
                                        if self._is_cancelled():
                                            break
                                        step = min(0.05, wait_limit - waited)
                                        self._sleep_cancellable(step)
                                        waited += step
                                    focus_verifier()
                                    max_wait = 0.0
                                elif action.kind == "wait" and action.intent == "Wait for the new document":
                                    page_frame = self._wait_until_changed(
                                        latest_frame, min(action.seconds, max_wait), focus_verifier
                                    )
                                    if page_frame is not None:
                                        max_wait = 0.0
                                maybe_frame = dispatch_action(
                                    self.driver,
                                    action,
                                    max_width=self.max_width,
                                    quality=self.jpeg_quality,
                                    max_wait_seconds=max_wait,
                                    sleep_fn=self._sleep_cancellable,
                                    before_type_chunk=focus_verifier,
                                )
                            except SafetyAbortError:
                                raise
                            except Exception as exc:
                                outcome = StepOutcome(
                                    step=self.safety_gate.step_count,
                                    action=action,
                                    decision=decision,
                                    executed=False,
                                    error=str(exc),
                                    frame_after=latest_frame,
                                )
                                current_outcomes.append(outcome)
                                self._emit("step_outcome", turn=turn_index, outcome=outcome)
                                batch_abort_reason = (
                                    f"skipped: earlier action '{action.kind}' failed ({exc})"
                                )
                                if action.kind == "open":
                                    aborted_reason = str(exc)  # Asking the model again cannot help.
                                    break
                                continue
                        finally:
                            if not is_dry_run:
                                system_lock.release()

                        # Action succeeded! Record cursor position after Seadive's own movement so
                        # human mouse takeover only triggers on user movement. Passive steps move
                        # nothing, so keep the old position and notice if the user moved meanwhile.
                        if action.kind not in PASSIVE_ACTION_KINDS:
                            expected_cursor[0] = self._read_cursor()
                        executed_actions.append(action)
                        screenshot_error: str | None = None
                        frame_before = latest_frame
                        frame_after: ScreenFrame | None = latest_frame

                        opened_site = False
                        if (
                            action.raw_name in SHORTHAND_ACTIONS
                            and action.kind == "wait"
                            and action.intent.startswith(SHORTHAND_WAIT_PREFIX)
                        ):
                            unopened = None
                            opened_site = action.raw_name == "open_website"
                            target = (action.raw_name, action.intent.removeprefix(SHORTHAND_WAIT_PREFIX))
                            if not self._wait_until_opened(*target, front_before_open):
                                unopened = target
                                in_front = target[1] if action.raw_name == "open_app" else "a browser"
                                screenshot_error = f"{in_front} is not in front, so {target[1]} is not open"

                        # Nothing looks at the screen between the steps that open something, only at the end of them.
                        opens_midway = action.raw_name in SHORTHAND_ACTIONS and act_idx + 1 < len(result.actions) and action.kind != "wait"
                        if opens_midway:
                            needs_fresh_frame = True  # In case the rest is not done.
                            self._sleep_cancellable(min(0.02, self.settle_delay_sec))
                        elif action.kind != "screenshot":
                            try:
                                if action.kind != "wait" and self.settle_delay_sec > 0:
                                    self._sleep_cancellable(self.settle_delay_sec)
                                latest_frame = page_frame or self.driver.screenshot(
                                    max_width=self.max_width, quality=self.jpeg_quality
                                )
                                needs_fresh_frame = False
                                if opened_site:
                                    latest_frame = self._wait_while_blank(latest_frame)
                                frame_after = latest_frame
                            except Exception as exc:
                                screenshot_error = (
                                    f"post-action screenshot failed (action WAS executed): {exc}"
                                )
                                frame_after = None
                                post_action_screenshot_failed = True
                                needs_fresh_frame = True
                                batch_abort_reason = f"skipped: {screenshot_error}"
                            if frame_after is not None and action.raw_name not in SHORTHAND_ACTIONS:
                                # Look for the effect of the model's own typing and single clicks.
                                length = len((action.text or "").strip())
                                if action.kind == "type_text" and length < 3:
                                    typing_was_visible = True  # Too small to judge from a screenshot.
                                elif action.kind == "type_text":
                                    wide = min(2 * length, 60)
                                    typing_was_visible = screen_changed(frame_before, frame_after, min_width=wide)
                                    if not typing_was_visible:
                                        self._sleep_cancellable(0.4)  # Slow apps draw late.
                                        latest_frame = frame_after = self.driver.screenshot(
                                            max_width=self.max_width, quality=self.jpeg_quality
                                        )
                                        typing_was_visible = screen_changed(frame_before, frame_after, min_width=wide)
                                    if not typing_was_visible:
                                        screenshot_error = NO_FIELD_ERROR
                                elif action.kind == "scroll" and len(result.actions) == 1:
                                    if not screen_changed(frame_before, frame_after, min_width=1):
                                        screenshot_error = NO_SCROLL_ERROR
                                elif action.kind == "menu" or action.intent.startswith(SHORTCUT_INTENT):
                                    if not screen_changed(frame_before, frame_after, min_width=1):
                                        self._sleep_cancellable(0.6)
                                        latest_frame = frame_after = self.driver.screenshot(
                                            max_width=self.max_width, quality=self.jpeg_quality
                                        )
                                    if not screen_changed(frame_before, frame_after, min_width=1):
                                        screenshot_error = NO_EFFECT_MENU_ERROR
                                elif action.kind == "click" and len(result.actions) == 1:
                                    # Pages take a moment to load; acting on the old page wastes a step.
                                    if is_browser(self._front_app()[1]):
                                        latest_frame = frame_after = self._wait_for_page(
                                            frame_before, PAGE_LOAD_WAIT_SEC, frame_after
                                        )
                                    elif not screen_changed(frame_before, frame_after, min_width=1):
                                        self._sleep_cancellable(0.8)
                                        latest_frame = frame_after = self.driver.screenshot(
                                            max_width=self.max_width, quality=self.jpeg_quality
                                        )
                                    if not screen_changed(frame_before, frame_after, min_width=1):
                                        screenshot_error = NO_EFFECT_CLICK_ERROR
                                    last_click_frames = (frame_before, frame_after)
                        elif maybe_frame is not None:
                            latest_frame = maybe_frame
                            frame_after = latest_frame

                        if screenshot_error != NO_FIELD_ERROR:
                            retype_guard.record(action)
                            if opens_midway or frame_after is None or not screen_changed(frame_before, frame_after, min_width=1):
                                retype_guard.forget_shortcut()  # It did nothing, so it was not used up.
                        last_click = action if action.kind == "click" and screenshot_error is None else None
                        if action.kind != "wait":
                            dead_label = label_name if screenshot_error == NO_EFFECT_CLICK_ERROR else None
                        outcome = StepOutcome(
                            step=self.safety_gate.step_count,
                            action=action,
                            decision=decision,
                            executed=True,
                            error=screenshot_error,
                            frame_after=frame_after,
                        )
                        current_outcomes.append(outcome)
                        self._emit("step_outcome", turn=turn_index, outcome=outcome)

                    if self._is_cancelled() or aborted_reason is not None:
                        aborted_reason = aborted_reason or "stopped by user"
                        turn_record.outcomes = current_outcomes
                        break

                    if preempted_by_steering:
                        turn_record.outcomes = current_outcomes
                        previous_outcomes = current_outcomes
                        prune_history_screenshots(history, keep_last=self.keep_screenshots)
                        continue

                    if dropped_stale_plan and dropped_from_idx is not None:
                        # Minors (Dropped plans + Gemini):
                        # 1. Count dropped plans toward max_steps so a busy lock cannot spin forever.
                        # 2. Record explicit unexecuted outcomes for every remaining action so Gemini's
                        #    chained interaction always answers every function_call cleanly.
                        self.safety_gate.record_dropped_plan()
                        drop_reason = (
                            USER_STEPPED_IN_REASON
                            if user_stepped_in
                            else "dropped: another Seadive action ran while waiting; re-observing fresh screenshot"
                        )
                        for dropped_act in result.actions[dropped_from_idx:]:
                            current_outcomes.append(
                                StepOutcome(
                                    step=self.safety_gate.step_count,
                                    action=dropped_act,
                                    decision=SafetyDecision(
                                        allowed=False,
                                        dry_run=False,
                                        reason=drop_reason,
                                    ),
                                    executed=False,
                                    error=drop_reason,
                                    frame_after=None,
                                )
                            )
                        turn_record.outcomes = current_outcomes
                        previous_outcomes = current_outcomes
                        prune_history_screenshots(history, keep_last=self.keep_screenshots)
                        consecutive_dropped_plans += 0 if user_stepped_in else 1
                        drop_limit = max(2, self.safety_gate.policy.max_consecutive_refusals)
                        if consecutive_dropped_plans >= drop_limit:
                            aborted_reason = (
                                f"aborted after {consecutive_dropped_plans} consecutive dropped plans "
                                "(another Seadive process kept holding the action lock)"
                            )
                            break
                        continue

                    consecutive_dropped_plans = 0
                    turn_record.outcomes = current_outcomes
                    previous_outcomes = current_outcomes
                    prune_history_screenshots(history, keep_last=self.keep_screenshots)

                    if dropped_repeats and all(a.kind in PASSIVE_ACTION_KINDS for a in executed_actions):
                        # The whole turn was a repeat. Tell the model once; if it insists, it has
                        # nothing new to do, so finish instead of looping.
                        repeat_only_turns += 1
                        if repeat_only_turns >= 2 and not typing_was_visible:
                            aborted_reason = (
                                "Stuck-loop detected: typing did not change the screen, "
                                "so no text field seems to be selected"
                            )
                            break
                        if repeat_only_turns >= 2:
                            final_text = "The last step worked. I stopped because the model had no new step."
                            completed = True
                            break
                        continue
                    repeat_only_turns = 0

                    has_non_excluded = any(
                        a.kind not in STUCK_EXCLUDED_KINDS for a in executed_actions
                    )
                    first_refusal_reason = next(
                        (
                            (o.error if o.decision.allowed and o.error else o.decision.reason)
                            for o in current_outcomes
                            if not o.executed and not o.decision.dry_run
                        ),
                        None,
                    )

                    if executed_actions and has_non_excluded:
                        # #9: Only a real non-passive mutating action resets the refusal streak.
                        last_refusal_reason = None
                        consecutive_refusals = 0
                        if not post_action_screenshot_failed:
                            self.safety_gate.record_turn_progress(
                                executed_actions,
                                _capture_diff_frame(latest_frame),
                                probe_frame_fn=_probe_frame,
                            )
                        else:
                            self.safety_gate.record_executed_actions(
                                executed_actions, screen_changed=False
                            )
                    elif executed_actions:
                        # #9: Passive turns (screenshot / wait / move_mouse) do NOT reset refusal streaks.
                        if not post_action_screenshot_failed:
                            self.safety_gate.record_frame(
                                _capture_diff_frame(latest_frame), count_for_stuck=False
                            )
                        if first_refusal_reason is not None:
                            if first_refusal_reason == last_refusal_reason:
                                consecutive_refusals += 1
                            else:
                                last_refusal_reason = first_refusal_reason
                                consecutive_refusals = 1
                            refusal_limit = max(2, self.safety_gate.policy.max_consecutive_refusals)
                            if consecutive_refusals >= refusal_limit:
                                aborted_reason = (
                                    f"aborted after {consecutive_refusals} consecutive identical refusals "
                                    f"({first_refusal_reason})"
                                )
                                break
                    elif all(o.decision.dry_run for o in current_outcomes):
                        aborted_reason = "dry-run completed first proposed action batch"
                        break
                    else:
                        # #9 / R1: Count refusals by reason (not by action kind) so alternating
                        # hotkey + type_text or hotkey + screenshot hits the refusal limit cleanly.
                        if first_refusal_reason is not None and first_refusal_reason == last_refusal_reason:
                            consecutive_refusals += 1
                        elif first_refusal_reason is not None:
                            last_refusal_reason = first_refusal_reason
                            consecutive_refusals = 1
                        refusal_limit = max(2, self.safety_gate.policy.max_consecutive_refusals)
                        if consecutive_refusals >= refusal_limit and first_refusal_reason is not None:
                            aborted_reason = (
                                f"aborted after {consecutive_refusals} consecutive identical refusals "
                                f"({first_refusal_reason})"
                            )
                            break

        except SafetyAbortError as exc:
            was_stop = self._is_cancelled() and "cancelled" in str(exc)
            aborted_reason = "stopped by user" if was_stop else str(exc)
        except SignalAbortError as exc:
            terminate_active_dialogs()
            aborted_reason = str(exc)
        except KeyboardInterrupt:
            terminate_active_dialogs()
            aborted_reason = "interrupted by user (KeyboardInterrupt)"
        finally:
            if not (cleanup_done_ref and cleanup_done_ref[0].is_set()):
                _release_ignoring_signals(self.driver, self.safety_gate)
            flush = getattr(self.safety_gate, "flush_audit", None)
            if callable(flush):
                with contextlib.suppress(Exception):
                    flush()

        summary = AgentRunSummary(
            goal=goal,
            completed=completed,
            aborted_reason=aborted_reason,
            final_text=final_text,
            turns=history,
        )
        self._emit(
            "session_finished",
            completed=summary.completed,
            aborted_reason=summary.aborted_reason,
            final_text=summary.final_text,
            steps=self.safety_gate.step_count,
        )
        return summary
