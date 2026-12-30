"""Global macOS hotkeys for Seadive Skydive pill: Command+Shift+Space summon & Double-Esc abort."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from hai.driver.base import OWN_EVENT_MARK

# Standard macOS virtual keycodes
KEYCODE_SPACE = 49
KEYCODE_ESCAPE = 53

# NSEventModifierFlags masks (matching AppKit)
MOD_SHIFT = 1 << 17
MOD_CTRL = 1 << 18
MOD_ALT = 1 << 19
MOD_CMD = 1 << 20
_RELEVANT_MOD_MASK = MOD_SHIFT | MOD_CTRL | MOD_ALT | MOD_CMD

HOTKEY_PRESETS: dict[str, tuple[int, int]] = {
    "cmd+shift+space": (KEYCODE_SPACE, MOD_CMD | MOD_SHIFT),
    "opt+space": (KEYCODE_SPACE, MOD_ALT),
    "alt+space": (KEYCODE_SPACE, MOD_ALT),
    "ctrl+space": (KEYCODE_SPACE, MOD_CTRL),
}


def normalize_summon_hotkey(raw: str | None) -> str:
    cleaned = str(raw or "").strip().lower().replace(" ", "")
    if cleaned in HOTKEY_PRESETS:
        return "opt+space" if cleaned == "alt+space" else cleaned
    return "cmd+shift+space"


def is_own_key(event: Any) -> bool:
    """Whether Seadive pressed this key itself, e.g. Escape to clear a calculator."""
    try:
        import Quartz  # type: ignore[import-not-found]

        return Quartz.CGEventGetIntegerValueField(event.CGEvent(), Quartz.kCGEventSourceUserData) == OWN_EVENT_MARK
    except Exception:
        return False


class GlobalHotkeyMatcher:
    """Pure-Python state machine matching summon hotkey and double-tap Escape within window."""

    def __init__(
        self,
        *,
        summon_hotkey: str = "cmd+shift+space",
        double_esc_window_sec: float = 0.8,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.summon_hotkey = normalize_summon_hotkey(summon_hotkey)
        self.double_esc_window_sec = max(0.15, float(double_esc_window_sec))
        self._clock = clock_fn
        self._last_esc_at: float | None = None

    def set_summon_hotkey(self, hotkey: str) -> None:
        self.summon_hotkey = normalize_summon_hotkey(hotkey)

    def handle_key_down(self, keycode: int, modifier_flags: int) -> str | None:
        """Process a macOS keyDown event and return `'summon'`, `'double_esc'`, or `None`."""
        mods = int(modifier_flags) & _RELEVANT_MOD_MASK
        expected_code, expected_mods = HOTKEY_PRESETS[self.summon_hotkey]
        if int(keycode) == expected_code and mods == expected_mods:
            self._last_esc_at = None
            return "summon"

        if int(keycode) == KEYCODE_ESCAPE and mods == 0:
            now = self._clock()
            if self._last_esc_at is not None and (now - self._last_esc_at) <= self.double_esc_window_sec:
                self._last_esc_at = None
                return "double_esc"
            self._last_esc_at = now
            return None

        self._last_esc_at = None
        return None


class MacOSGlobalHotkeyMonitor:
    """Installs global + local macOS NSEvent key monitors for summon and double-Esc stop."""

    def __init__(
        self,
        *,
        summon_hotkey: str = "cmd+shift+space",
        on_summon: Callable[..., None] | None = None,
        on_double_esc: Callable[[], None] | None = None,
    ) -> None:
        self.matcher = GlobalHotkeyMatcher(summon_hotkey=summon_hotkey)
        self._on_summon = on_summon
        self._on_double_esc = on_double_esc
        self._global_monitor: Any = None
        self._local_monitor: Any = None

    def set_summon_hotkey(self, hotkey: str) -> None:
        self.matcher.set_summon_hotkey(hotkey)

    @staticmethod
    def _fire_async(fn: Callable[..., None], *args: Any) -> None:
        def _run() -> None:
            try:
                fn(*args)
            except Exception:
                pass

        threading.Thread(target=_run, name="hai-hotkey-action", daemon=True).start()

    def start(self) -> bool:
        if sys.platform != "darwin":
            return False

        def _install() -> None:
            try:
                import AppKit  # type: ignore[import-not-found]

                mask = getattr(AppKit, "NSEventMaskKeyDown", 1 << 10)

                def _dispatch(event: Any, is_local: bool) -> Any:
                    try:
                        if is_own_key(event):
                            return event
                        kc = int(event.keyCode())
                        flags = int(event.modifierFlags())
                        hit = self.matcher.handle_key_down(kc, flags)
                        if hit == "summon":
                            if self._on_summon is not None:
                                # Run off the AppKit main thread so callbacks can safely call
                                # pywebview's evaluate_js without deadlocking the main run loop.
                                self._fire_async(self._on_summon, is_local)
                            return None if is_local else event
                        if hit == "double_esc":
                            if self._on_double_esc is not None:
                                self._fire_async(self._on_double_esc)
                    except Exception:
                        pass
                    return event

                self._global_monitor = AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                    mask, lambda ev: _dispatch(ev, False)
                )
                self._local_monitor = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
                    mask, lambda ev: _dispatch(ev, True)
                )
            except Exception:
                pass

        try:
            from PyObjCTools import AppHelper  # type: ignore[import-not-found]

            AppHelper.callAfter(_install)
            return True
        except Exception:
            _install()
            return bool(self._global_monitor or self._local_monitor)

    def stop(self) -> None:
        if sys.platform != "darwin":
            return

        def _remove() -> None:
            try:
                import AppKit  # type: ignore[import-not-found]

                if self._global_monitor is not None:
                    AppKit.NSEvent.removeMonitor_(self._global_monitor)
                    self._global_monitor = None
                if self._local_monitor is not None:
                    AppKit.NSEvent.removeMonitor_(self._local_monitor)
                    self._local_monitor = None
            except Exception:
                pass

        try:
            from PyObjCTools import AppHelper  # type: ignore[import-not-found]

            AppHelper.callAfter(_remove)
        except Exception:
            _remove()
