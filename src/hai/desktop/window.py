"""Native macOS WebKit / cross-platform pywebview window: a floating command bar plus settings."""

from __future__ import annotations

import io
import json
import math
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from hai.desktop.config import DesktopConfig
from hai.desktop.controller import DesktopController, DesktopWindowHooks
from hai.desktop.crash import CrashReports
from hai.desktop.hotkeys import MacOSGlobalHotkeyMonitor
from hai.desktop.pointer import PointerOverlay
from hai.paths import log_dir

UI_DIR = Path(__file__).resolve().parent / "ui"

FULL_WIDTH = 460
FULL_HEIGHT = 480
SHOWN_BY_MACOS = (
    "CFBundleName", "CFBundleDisplayName", "CFBundleVersion", "CFBundleShortVersionString", "NSHumanReadableCopyright",
)  # fmt: skip
HUD_WIDTH = 640
HUD_HEIGHT_COMPACT = 64
HUD_HEIGHT_CHAT = 140  # Until the page tells how much room the chat needs.
CHAT_SCREEN_SHARE = 0.7  # Of the height of the screen, for a long reply.
HUD_HEIGHT_APPROVAL = 560
HUD_CORNER_RADIUS = 32.0
BAR_UNFOCUSED_OPACITY = 0.75


def load_ui_html() -> str:
    """Assemble the self-contained offline desktop HTML document (zero HTTP server needed)."""
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    css = (UI_DIR / "styles.css").read_text(encoding="utf-8")
    js = (UI_DIR / "app.js").read_text(encoding="utf-8")
    safe_css = css.replace("</style>", "<\\/style>")
    safe_js = js.replace("</script>", "<\\/script>")
    return html.replace("/*__HAI_STYLES__*/", safe_css).replace("/*__HAI_SCRIPT__*/", safe_js)


# Set by the window: makes the bar as high as the chat in it.
_chat_fit: dict[str, Any] = {"fn": None}


def chat_bar_height(content: Any, screen_height: int) -> int | None:
    """The height of the bar for a chat of this height, or None if the page sent nonsense."""
    if isinstance(content, bool) or not isinstance(content, (int, float)) or not 0 < content < 100_000:
        return None
    return min(HUD_HEIGHT_COMPACT + math.ceil(content), round(screen_height * CHAT_SCREEN_SHARE))


class DesktopJsBridge:
    """Explicitly allowlisted JS->Python bridge exposed via `window.pywebview.api`."""

    def __init__(self, controller: DesktopController) -> None:
        self._controller = controller

    def get_bootstrap(self) -> dict[str, Any]:
        return self._controller.get_bootstrap()

    def get_state(self) -> dict[str, Any]:
        return self._controller.get_state()

    def check_environment(self) -> dict[str, Any]:
        return self._controller.check_environment()

    def save_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        return self._controller.save_config(patch)

    def test_connection(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        return self._controller.test_connection(base_url=base_url, api_key=api_key)

    def open_privacy_settings(self, pane: str) -> dict[str, Any]:
        return self._controller.open_privacy_settings(pane)

    def open_audit_folder(self) -> dict[str, Any]:
        return self._controller.open_audit_folder()

    def toggle_hud(self, collapsed: bool) -> dict[str, Any]:
        return self._controller.toggle_hud(collapsed)

    def drag_window(self) -> None:
        _drag_macos_bar()

    def minimize_bar(self) -> dict[str, Any]:
        return self._controller.minimize_bar()

    def fit_chat(self, content_height: float) -> None:
        if _chat_fit["fn"] is not None and (height := chat_bar_height(content_height, _get_primary_screen_size()[1])) is not None:
            _chat_fit["fn"](height)

    def clear_chat(self) -> dict[str, Any]:
        return self._controller.clear_chat()

    def quit_app(self) -> dict[str, Any]:
        return self._controller.quit_app()

    def setup_status(self) -> dict[str, Any]:
        return self._controller.setup_status()

    def run_setup_step(self, step: str) -> dict[str, Any]:
        return self._controller.run_setup_step(step)

    def reopen_app(self) -> dict[str, Any]:
        return self._controller.reopen_app()

    def open_update(self) -> dict[str, Any]:
        return self._controller.open_update()

    def open_key_page(self) -> dict[str, Any]:
        return self._controller.open_key_page()

    def open_crash_report(self) -> dict[str, Any]:
        return self._controller.open_crash_report()

    def run_demo_dry_run(self) -> dict[str, Any]:
        return self._controller.run_demo_dry_run()

    def start_run(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._controller.start_run(params)

    def steer_run(self, text: str) -> dict[str, Any]:
        return self._controller.steer_run(text)

    def submit_command(
        self,
        text: str,
        from_hud: bool = True,
        mode: str | None = None,
    ) -> dict[str, Any]:
        return self._controller.submit_command(text, from_hud=from_hud, mode=mode)

    def get_ready(self) -> dict[str, Any]:
        return self._controller.get_ready()

    def toggle_voice(self) -> dict[str, Any]:
        return self._controller.toggle_voice()

    def stop_voice(self, commit: bool = False) -> dict[str, Any]:
        return self._controller.stop_voice(commit=commit)

    def stop_run(self) -> dict[str, Any]:
        return self._controller.stop_run()

    def resolve_approval(self, approval_id: str, approved: bool) -> dict[str, Any]:
        return self._controller.resolve_approval(approval_id, approved)


def _run_on_macos_main(fn: Any) -> None:
    if sys.platform != "darwin":
        return
    try:
        from PyObjCTools import AppHelper  # type: ignore[import-not-found]

        AppHelper.callAfter(fn)
    except Exception:
        try:
            fn()
        except Exception:
            pass


# Whether the bar is showing something the user must see (an approval, or that it is listening).
_bar_attention = {"on": False}


def _bar_opacity(*, floating: bool, focused: bool, attention: bool) -> float:
    """The bar fades while the user works in another app, unless it needs them."""
    return BAR_UNFOCUSED_OPACITY if floating and not focused and not attention else 1.0


def _update_bar_opacity(*_: Any) -> None:
    """Fade or restore the Seadive window to match its current focus."""

    def _apply() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]
            from webview.platforms.cocoa import BrowserView  # type: ignore[import-not-found]

            for win in AppKit.NSApplication.sharedApplication().windows() or []:
                if win.isKindOfClass_(BrowserView.WindowHost):
                    win.animator().setAlphaValue_(
                        _bar_opacity(
                            floating=win.styleMask() == AppKit.NSWindowStyleMaskBorderless,
                            focused=bool(win.isKeyWindow()),
                            attention=_bar_attention["on"],
                        )
                    )
        except Exception:
            pass

    _run_on_macos_main(_apply)


# The last mouse press inside a Seadive window; macOS needs it to start moving the window.
_last_mouse_down: dict[str, Any] = {"event": None, "was_key": True}


def _is_bar(win: Any) -> bool:
    import AppKit  # type: ignore[import-not-found]
    from webview.platforms.cocoa import BrowserView  # type: ignore[import-not-found]

    return (
        win is not None
        and bool(win.isKindOfClass_(BrowserView.WindowHost))
        and win.styleMask() == AppKit.NSWindowStyleMaskBorderless
    )


def _drag_macos_bar() -> None:
    """Let macOS move the bar with the mouse until the button is released."""
    if sys.platform != "darwin":
        return

    def _settle() -> None:
        import AppKit  # type: ignore[import-not-found]

        while AppKit.NSEvent.pressedMouseButtons() & 1:
            time.sleep(0.05)
        _keep_bar_on_screen()

    def _drag() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]

            event = _last_mouse_down["event"]
            if event is not None and AppKit.NSEvent.pressedMouseButtons() & 1 and _is_bar(event.window()):
                event.window().performWindowDragWithEvent_(event)
                threading.Thread(target=_settle, name="hai-bar-drag", daemon=True).start()
        except Exception:
            pass

    _run_on_macos_main(_drag)


def _track_macos_bar_drag() -> None:
    """Remember mouse presses, and move the bar directly while another app has focus.

    The page decides what can be dragged when the bar has focus. Without focus, the first press only
    activates the bar and never reaches the page, so any drag moves it.
    """
    if sys.platform != "darwin":
        return

    def _install() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]

            def _on_mouse(event: Any) -> Any:
                try:
                    if event.type() == AppKit.NSEventTypeLeftMouseDown:
                        window = event.window()
                        _last_mouse_down["event"] = event
                        _last_mouse_down["was_key"] = window is None or bool(window.isKeyWindow())
                    elif not _last_mouse_down["was_key"]:
                        _last_mouse_down["was_key"] = True
                        _drag_macos_bar()
                except Exception:
                    pass
                return event

            _active_app_observers.append(
                AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
                    AppKit.NSEventMaskLeftMouseDown | AppKit.NSEventMaskLeftMouseDragged, _on_mouse
                )
            )
        except Exception:
            pass

    _run_on_macos_main(_install)


def _bar_visible(state: Mapping[str, Any], *, pointer_shown: bool, opened: bool) -> bool:
    """While Seadive works, its pointer stands in for the bar unless the user opened or needs the bar."""
    return (
        opened
        or not pointer_shown
        or not state.get("running")
        or not state.get("hud_collapsed")
        or state.get("pending_approval") is not None
        or bool(state.get("voice_listening"))
    )


def _name_macos_app() -> None:
    """Show Seadive's name, version and icon. The development app runs inside Python's own app, so macOS shows Python's."""
    if sys.platform != "darwin":
        return
    try:
        import objc
        from AppKit import NSApplication, NSImage
        from Foundation import NSBundle, NSData, NSProcessInfo

        from hai.desktop.brand import app_icon
        from hai.desktop.bundle import BUNDLE_ID, app_info

        bundle = NSBundle.mainBundle()
        if bundle.bundleIdentifier() == BUNDLE_ID:
            return  # The standalone app has all of this already.
        ours = app_info()
        for info in (bundle.infoDictionary(), bundle.localizedInfoDictionary()):
            if info is not None:
                for key in SHOWN_BY_MACOS:
                    info[key] = ours[key]
        NSProcessInfo.processInfo().setProcessName_("Seadive")
        png = io.BytesIO()
        app_icon(512).save(png, format="PNG")
        icon = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(png.getvalue(), len(png.getvalue())))
        NSApplication.sharedApplication().setApplicationIconImage_(icon)

        def about(app: Any, _sender: Any) -> None:
            app.orderFrontStandardAboutPanelWithOptions_({"ApplicationIcon": icon})

        # The About window takes the icon from the bundle, so it has to be given ours.
        objc.classAddMethod(NSApplication, b"orderFrontStandardAboutPanel:", about)
    except Exception:
        pass  # Only the name or the icon is wrong then.


def _set_macos_bar_visible(visible: bool) -> None:
    def _apply() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]

            for win in AppKit.NSApplication.sharedApplication().windows() or []:
                if _is_bar(win) and bool(win.isVisible()) != visible:
                    if visible:
                        win.orderFrontRegardless()  # Shows it without taking focus.
                    else:
                        win.orderOut_(None)
        except Exception:
            pass

    _run_on_macos_main(_apply)


def _clamp_to_screen(frame: tuple[float, ...], screen: tuple[float, ...]) -> tuple[float, float]:
    """Origin that keeps an (x, y, width, height) frame inside `screen`; y grows upward."""
    x, y, width, height = frame
    left, bottom, screen_w, screen_h = screen
    return (
        max(left, min(x, left + screen_w - width)),
        min(max(y, bottom), bottom + screen_h - height),
    )


def _keep_bar_on_screen() -> None:
    """The bar grows downward, so one dragged low would show its chat or approval off screen."""
    if sys.platform != "darwin":
        return

    def _apply() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]

            for win in AppKit.NSApplication.sharedApplication().windows() or []:
                if not _is_bar(win):
                    continue
                f, s = win.frame(), (win.screen() or AppKit.NSScreen.mainScreen()).visibleFrame()
                origin = _clamp_to_screen(
                    (f.origin.x, f.origin.y, f.size.width, f.size.height),
                    (s.origin.x, s.origin.y, s.size.width, s.size.height),
                )
                if origin != (f.origin.x, f.origin.y):
                    win.setFrameOrigin_(AppKit.NSMakePoint(*origin))
        except Exception:
            pass

    _run_on_macos_main(_apply)


def _track_macos_bar_focus() -> None:
    """Update the bar's opacity whenever a Seadive window gains or loses focus."""
    if sys.platform != "darwin":
        return

    def _install() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]

            for name in (AppKit.NSWindowDidBecomeKeyNotification, AppKit.NSWindowDidResignKeyNotification):
                _active_app_observers.append(
                    AppKit.NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
                        name, None, None, _update_bar_opacity
                    )
                )
        except Exception:
            pass

    _run_on_macos_main(_install)
    _update_bar_opacity()


# Called when the settings window's close button is clicked: go back to the bar, do not quit.
_on_settings_close: dict[str, Callable[[], Any] | None] = {"fn": None}
_close_button_targets: list[Any] = []


def _close_button_target() -> Any:
    """AppKit target object for the settings close button (created once, then kept alive)."""
    if not _close_button_targets:
        import AppKit  # type: ignore[import-not-found]

        class HAISettingsCloseTarget(AppKit.NSObject):  # type: ignore[misc]
            def closeSettings_(self, _sender: Any) -> None:  # noqa: N802 (Objective-C selector)
                fn = _on_settings_close["fn"]
                if fn is not None:
                    threading.Thread(target=fn, name="hai-close-settings", daemon=True).start()

        _close_button_targets.append(HAISettingsCloseTarget.alloc().init())
    return _close_button_targets[0]


def _style_macos_window(win: Any, floating: bool) -> None:
    """Switch one NSWindow between a borderless rounded panel and a normal titled window."""
    import AppKit  # type: ignore[import-not-found]

    titled = (
        AppKit.NSWindowStyleMaskTitled
        | AppKit.NSWindowStyleMaskClosable
        | AppKit.NSWindowStyleMaskMiniaturizable
        | AppKit.NSWindowStyleMaskResizable
    )
    mask = AppKit.NSWindowStyleMaskBorderless if floating else titled
    if win.styleMask() != mask:
        responder = win.firstResponder()
        win.setStyleMask_(mask)
        win.makeFirstResponder_(responder)
        win.setTitle_("Seadive" if floating else "Seadive Settings")
    close_button = win.standardWindowButton_(AppKit.NSWindowCloseButton)
    if close_button is not None and not floating:
        close_button.setTarget_(_close_button_target())
        close_button.setAction_("closeSettings:")
    win.setOpaque_(not floating)
    win.setBackgroundColor_(
        AppKit.NSColor.clearColor() if floating else AppKit.NSColor.windowBackgroundColor()
    )
    view = win.contentView()
    view.setWantsLayer_(True)
    view.layer().setCornerRadius_(HUD_CORNER_RADIUS if floating else 0.0)
    view.layer().setMasksToBounds_(True)
    win.setHasShadow_(True)
    win.invalidateShadow()
    _update_bar_opacity()


def _apply_macos_window_flags(hide_from_capture: bool, floating: bool) -> None:
    """Set capture visibility, Spaces behavior, and window style.

    The floating bar is a borderless rounded panel; the settings window keeps its title bar.
    """
    if sys.platform != "darwin":
        return

    def _apply() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]
            from webview.platforms.cocoa import BrowserView  # type: ignore[import-not-found]

            app = AppKit.NSApplication.sharedApplication()
            sharing = (
                getattr(AppKit, "NSWindowSharingNone", 0)
                if hide_from_capture
                else getattr(AppKit, "NSWindowSharingReadOnly", 1)
            )
            can_join = getattr(AppKit, "NSWindowCollectionBehaviorCanJoinAllSpaces", 1 << 0)
            full_aux = getattr(AppKit, "NSWindowCollectionBehaviorFullScreenAuxiliary", 1 << 8)
            for win in app.windows() or []:
                try:
                    if not win.isKindOfClass_(BrowserView.WindowHost):
                        continue
                    win.setSharingType_(sharing)
                    if floating:
                        win.setCollectionBehavior_(can_join | full_aux)
                    _style_macos_window(win, floating)
                except Exception:
                    pass
        except Exception:
            pass

    _run_on_macos_main(_apply)


# PID of the last app other than Seadive that was active, kept current by `_track_macos_active_app`.
_last_external_app: dict[str, int | None] = {"pid": None}
_active_app_observers: list[Any] = []


def _focus_candidates(
    *,
    own_pid: int,
    target_pid: int | None,
    last_active_pid: int | None,
    windows: Iterable[Mapping[str, Any]],
) -> list[int]:
    """Order the PIDs that should receive focus when Seadive steps back, best first, never Seadive itself.

    `windows` is front-to-back, so its first normal (layer 0) window that is not Seadive's belongs to
    the app the user was in when no activation has been observed yet (e.g. right after launch).
    """
    ordered = [target_pid, last_active_pid]
    ordered += [w.get("kCGWindowOwnerPID") for w in windows if w.get("kCGWindowLayer") == 0]
    pids = [int(pid) for pid in ordered if pid is not None and int(pid) != own_pid]
    return list(dict.fromkeys(pids))


def _activate_first(candidates: Iterable[int], activate: Callable[[int], bool]) -> int | None:
    """Activate the first candidate that accepts focus and return its PID."""
    for pid in candidates:
        if activate(pid):
            return pid
    return None


def _track_macos_active_app() -> None:
    """Remember which app the user was in, so focus can be handed back to it."""
    if sys.platform != "darwin":
        return

    def _install() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]

            workspace = AppKit.NSWorkspace.sharedWorkspace()

            def _remember(app: Any) -> None:
                if app is not None and int(app.processIdentifier()) != os.getpid():
                    _last_external_app["pid"] = int(app.processIdentifier())

            _remember(workspace.frontmostApplication())
            _active_app_observers.append(
                workspace.notificationCenter().addObserverForName_object_queue_usingBlock_(
                    AppKit.NSWorkspaceDidActivateApplicationNotification,
                    None,
                    None,
                    lambda note: _remember(note.userInfo()[AppKit.NSWorkspaceApplicationKey]),
                )
            )
        except Exception:
            pass

    _run_on_macos_main(_install)


def _yield_macos_focus(target_pid: int | None) -> None:
    """Return macOS keyboard focus to `target_pid` (or previous app) without hiding the pill."""
    if sys.platform != "darwin":
        return

    def _yield() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]

            import Quartz  # type: ignore[import-not-found]

            def _try_activate(pid: int) -> bool:
                running = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
                if running is None or running.activationPolicy() != 0:  # 0 = regular Dock app
                    return False
                # NSApplicationActivateIgnoringOtherApps = 1 << 1
                return bool(running.activateWithOptions_(1 << 1))

            # NSApplication.deactivate() does not hand focus to another app, so Seadive would stay
            # frontmost and every run would time out waiting for the user to leave Seadive.
            windows = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly
                | Quartz.kCGWindowListExcludeDesktopElements,
                Quartz.kCGNullWindowID,
            )
            _activate_first(
                _focus_candidates(
                    own_pid=os.getpid(),
                    target_pid=target_pid,
                    last_active_pid=_last_external_app["pid"],
                    windows=windows or [],
                ),
                _try_activate,
            )
        except Exception:
            pass

    _run_on_macos_main(_yield)


def _seconds_since_user_input() -> float:
    """Seconds since the last key press or mouse click, so Seadive never takes focus mid-typing."""
    try:
        import Quartz  # type: ignore[import-not-found]

        return min(
            float(
                Quartz.CGEventSourceSecondsSinceLastEventType(
                    Quartz.kCGEventSourceStateHIDSystemState, kind
                )
            )
            for kind in (Quartz.kCGEventKeyDown, Quartz.kCGEventLeftMouseDown)
        )
    except Exception:
        return float("inf")


def _activate_macos_self() -> None:
    """Bring the Seadive floating pill window to focus (called on global summon hotkey)."""
    if sys.platform != "darwin":
        return

    def _activate() -> None:
        try:
            import AppKit  # type: ignore[import-not-found]

            app = AppKit.NSApplication.sharedApplication()
            from webview.platforms.cocoa import BrowserView  # type: ignore[import-not-found]

            app.activateIgnoringOtherApps_(True)
            for win in app.windows() or []:
                try:
                    if win.isKindOfClass_(BrowserView.WindowHost):  # Not Seadive's pointer.
                        win.makeKeyAndOrderFront_(None)
                except Exception:
                    pass
        except Exception:
            pass

    _run_on_macos_main(_activate)


def _get_primary_screen_size() -> tuple[int, int]:
    try:
        import webview  # type: ignore[import-not-found]

        screens = getattr(webview, "screens", None)
        if screens:
            s0 = screens[0]
            return (int(s0.width), int(s0.height))
    except Exception:
        pass
    return (1440, 900)


def launch_desktop_app(
    *,
    base_url: str | None = None,
    driver: str | None = None,
    mode: str | None = None,
    config_path: Path | None = None,
) -> int:
    """Launch the native macOS WebKit (pywebview) Seadive desktop application."""
    try:
        import webview  # type: ignore[import-not-found]
    except ImportError:
        print(
            "pywebview is required for the Seadive desktop app.\n"
            "Install it with:\n"
            "  uv sync --extra desktop\n"
            "Then launch with:\n"
            "  uv run hai app",
            file=sys.stderr,
        )
        return 1

    _name_macos_app()  # Before the first window: macOS reads the name once.
    window_ref: list[Any] = []
    controller_ref: list[DesktopController] = []
    hotkey_ref: list[MacOSGlobalHotkeyMonitor] = []
    ready_event = threading.Event()
    closing_event = threading.Event()
    js_queue: queue.Queue[str | None] = queue.Queue()
    last_pill_height = {"h": 0}
    chat_height = {"h": HUD_HEIGHT_CHAT}
    bar_placed = {"done": False}
    work_view = {"opened": False, "pointer": False, "running": False}
    bar_position: dict[str, tuple[int, int] | None] = {"xy": None}
    hud_state = {"collapsed": True, "hide_from_capture": True}

    def _js_eval_worker() -> None:
        while True:
            script = js_queue.get()
            if script is None or closing_event.is_set():
                return
            # Coalesce queued state-update scripts so WebKit never lags rendering stale frames.
            if script.startswith("window.__haiUpdateState"):
                while True:
                    try:
                        nxt = js_queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None or closing_event.is_set():
                        return
                    if nxt.startswith("window.__haiUpdateState"):
                        script = nxt
                    else:
                        js_queue.put(nxt)
                        break
            if not window_ref or not ready_event.is_set():
                continue
            try:
                window_ref[0].evaluate_js(script)
            except Exception:
                pass

    js_thread = threading.Thread(target=_js_eval_worker, name="hai-js-eval", daemon=True)
    js_thread.start()

    def _eval_js_async(script: str) -> None:
        """Queue JS evaluation onto a non-main thread (Cocoa evaluate_js deadlocks on main thread)."""
        if not closing_event.is_set() and ready_event.is_set() and window_ref:
            js_queue.put(script)

    def _compute_pill_height(has_approval: bool, has_chat: bool) -> int:
        if has_approval:
            return HUD_HEIGHT_APPROVAL
        if has_chat:
            return chat_height["h"]
        return HUD_HEIGHT_COMPACT

    def _apply_window_geometry(collapsed: bool, has_approval: bool, has_chat: bool) -> None:
        hud_state["collapsed"] = bool(collapsed)
        if not window_ref:
            return
        win = window_ref[0]
        sw, sh = _get_primary_screen_size()
        if not collapsed and last_pill_height["h"]:
            bar_position["xy"] = (win.x, win.y)  # Come back here after settings.
        # Style first: removing the title bar changes how a frame height maps to content height.
        _apply_macos_window_flags(hud_state["hide_from_capture"], floating=collapsed)
        try:
            if collapsed:
                target_h = _compute_pill_height(has_approval, has_chat)
                win.on_top = True
                if last_pill_height["h"] != target_h:
                    win.resize(HUD_WIDTH, target_h)
                    last_pill_height["h"] = target_h
                # Start top-center under the menu bar, then stay wherever the user drags it.
                if not bar_placed["done"]:
                    win.move(*(bar_position["xy"] or (max(16, (sw - HUD_WIDTH) // 2), 38)))
                    bar_placed["done"] = True
                _keep_bar_on_screen()
            else:
                last_pill_height["h"] = 0
                bar_placed["done"] = False
                win.on_top = False
                win.resize(FULL_WIDTH, FULL_HEIGHT)
                win.move(max(20, (sw - FULL_WIDTH) // 2), max(40, (sh - FULL_HEIGHT) // 2))
        except Exception:
            pass
        _apply_macos_window_flags(hud_state["hide_from_capture"], floating=collapsed)

    def _fit_chat(height: int) -> None:
        chat_height["h"] = height
        state = controller_ref[0].get_state() if controller_ref else {}
        if not closing_event.is_set() and state.get("hud_collapsed") and state.get("chat_messages") and last_pill_height["h"] != height:
            if state.get("pending_approval") is None:
                _apply_window_geometry(True, False, True)

    _chat_fit["fn"] = _fit_chat

    def _update_bar_visibility(state: Mapping[str, Any]) -> None:
        if bool(state.get("running")) != work_view["running"]:
            work_view.update(running=bool(state.get("running")), opened=False)
        _set_macos_bar_visible(
            _bar_visible(state, pointer_shown=work_view["pointer"], opened=work_view["opened"])
        )

    def _on_pointer(text: str | None, points: list[tuple[float, float]]) -> None:
        if text is None:
            pointer.hide()
        else:
            pointer.show(text, points)
        if work_view["pointer"] != (text is not None):
            work_view["pointer"] = text is not None
            _update_bar_visibility(controller_ref[0].get_state())

    def _open_bar() -> None:
        """Show the bar with the cursor in its field, for a correction or the next task."""
        work_view["opened"] = True
        _update_bar_visibility(controller_ref[0].get_state())
        _activate_macos_self()
        _eval_js_async("window.__haiFocusInput && window.__haiFocusInput();")

    def _minimize_bar() -> None:
        work_view["opened"] = False
        _update_bar_visibility(controller_ref[0].get_state())
        _yield_macos_focus(None)

    def _on_state_change(state: dict[str, Any]) -> None:
        if closing_event.is_set() or not ready_event.is_set() or not window_ref:
            return
        _update_bar_visibility(state)
        attention = state.get("pending_approval") is not None or bool(state.get("voice_listening"))
        if attention != _bar_attention["on"]:
            _bar_attention["on"] = attention
            _update_bar_opacity()
        if state.get("hud_collapsed"):
            has_approval = state.get("pending_approval") is not None
            has_chat = bool(state.get("chat_messages"))
            target_h = _compute_pill_height(has_approval, has_chat)
            if last_pill_height["h"] != target_h:
                _apply_window_geometry(True, has_approval, has_chat)
            # The compact bar never displays screenshots or timeline images; omit megabytes of base64.
            push_state = {
                **state,
                "latest_image": None,
                "timeline": [{**item, "annotated_image": None} for item in (state.get("timeline") or ())],
            }
        else:
            push_state = state
        payload = json.dumps(push_state, ensure_ascii=True)
        _eval_js_async(f"window.__haiUpdateState && window.__haiUpdateState({payload});")

    def _on_set_hud_mode(collapsed: bool, has_approval: bool) -> None:
        has_chat = False
        if controller_ref:
            has_chat = bool(controller_ref[0].get_state().get("chat_messages"))
        _apply_window_geometry(collapsed, has_approval, has_chat)

    def _on_set_hide_from_capture(enabled: bool) -> None:
        hud_state["hide_from_capture"] = bool(enabled)
        _apply_macos_window_flags(hud_state["hide_from_capture"], floating=hud_state["collapsed"])

    def _on_hotkey_changed(new_hotkey: str) -> None:
        if hotkey_ref:
            hotkey_ref[0].set_summon_hotkey(new_hotkey)

    pre_cfg = DesktopConfig.load(config_path)
    start_collapsed = bool(pre_cfg.start_in_pill)
    hud_state["collapsed"] = start_collapsed
    hud_state["hide_from_capture"] = pre_cfg.hide_from_capture

    pointer = PointerOverlay(lambda: controller_ref[0].stop_run(), _open_bar)
    hooks = DesktopWindowHooks(
        on_state_change=_on_state_change,
        on_set_hud_mode=_on_set_hud_mode,
        on_yield_focus=_yield_macos_focus,
        on_set_hide_from_capture=_on_set_hide_from_capture,
        on_hotkey_changed=_on_hotkey_changed,
        # Someone writing a correction pauses to think, so give them longer.
        seconds_since_user_input=lambda: _seconds_since_user_input() - (3.0 if work_view["opened"] else 0.0),
        on_quit=lambda: window_ref[0].destroy() if window_ref else None,
        on_pointer=_on_pointer,
        on_minimize=_minimize_bar,
        on_ready=_open_bar,
    )
    controller = DesktopController(
        config_path=config_path,
        window_hooks=hooks,
        initial_hud_collapsed=start_collapsed,
    )
    controller_ref.append(controller)
    if config_path is None:  # Not for a second Seadive that is only a test.
        reports = CrashReports(log_dir())
        try:
            reports.start()
        except OSError:
            pass
        controller.crash_report = reports.last
    _on_settings_close["fn"] = lambda: controller.toggle_hud(True)

    # Apply optional CLI launch overrides cleanly.
    overrides: dict[str, Any] = {}
    if base_url:
        overrides["base_url"] = base_url
    if driver:
        overrides["driver"] = driver
    if mode:
        overrides["mode"] = mode
    if overrides:
        controller.save_config(overrides)

    cfg = DesktopConfig.load(controller.config_path)
    hud_state["hide_from_capture"] = cfg.hide_from_capture

    def _on_global_summon(was_active: bool = False) -> None:
        st = controller.get_state()
        if was_active and st.get("hud_collapsed") and (work_view["opened"] or not st.get("running")):
            _minimize_bar()
            return
        if not st.get("hud_collapsed"):
            controller.toggle_hud(True)
        _open_bar()

    def _on_global_double_esc() -> None:
        st = controller.get_state()
        if st.get("running") or st.get("voice_listening"):
            controller.stop_run()

    hotkey_monitor = MacOSGlobalHotkeyMonitor(
        summon_hotkey=cfg.summon_hotkey,
        on_summon=_on_global_summon,
        on_double_esc=_on_global_double_esc,
    )
    hotkey_ref.append(hotkey_monitor)

    bridge = DesktopJsBridge(controller)
    html = load_ui_html()

    sw, sh = _get_primary_screen_size()
    init_w = HUD_WIDTH if start_collapsed else FULL_WIDTH
    init_h = HUD_HEIGHT_COMPACT if start_collapsed else FULL_HEIGHT
    init_x = max(16, (sw - init_w) // 2)
    init_y = 38 if start_collapsed else max(40, (sh - init_h) // 2)

    window = webview.create_window(
        "Seadive",
        html=html,
        js_api=bridge,
        width=init_w,
        height=init_h,
        x=init_x,
        y=init_y,
        min_size=(420, HUD_HEIGHT_COMPACT),
        resizable=True,
        on_top=start_collapsed,
        confirm_close=False,
    )
    window_ref.append(window)

    def _on_loaded() -> None:
        ready_event.set()
        if start_collapsed:
            # Size and position again: dropping the title bar shrinks the window, and Cocoa cascades it.
            _apply_window_geometry(True, False, False)
        else:
            _apply_macos_window_flags(hud_state["hide_from_capture"], floating=False)
        hotkey_monitor.start()
        _track_macos_active_app()
        _track_macos_bar_focus()
        _track_macos_bar_drag()
        _on_state_change(controller.get_state())
        controller.prepare()
        controller.tidy_up()
        controller.check_for_update()

    shutdown_started = threading.Event()

    def _shutdown_background() -> None:
        try:
            hotkey_monitor.stop()
        except Exception:
            pass
        try:
            controller.stop_run()
        except Exception:
            pass
        try:
            controller.wait_for_worker(timeout_sec=1.0)
        except Exception:
            pass

    def _begin_shutdown() -> None:
        """Never block the AppKit main thread on close; hard-exit if cleanup hangs."""
        closing_event.set()
        js_queue.put(None)
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        threading.Thread(target=_shutdown_background, name="hai-shutdown", daemon=True).start()

        def _watchdog() -> None:
            time.sleep(3.0)
            os._exit(0)

        threading.Thread(target=_watchdog, name="hai-exit-watchdog", daemon=True).start()

    def _on_closing() -> None:
        _begin_shutdown()

    window.events.loaded += _on_loaded
    window.events.closing += _on_closing

    try:
        webview.start(debug=False)
    finally:
        _begin_shutdown()
        time.sleep(0.3)
    return 0


def main() -> int:
    return launch_desktop_app()
