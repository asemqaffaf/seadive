"""Phase 1 macOS local ComputerDriver using Apple screencapture + Quartz CGEvent."""

from __future__ import annotations

import io
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from hai.driver import running_apps
from hai.driver.ax_items import ScreenItem, enlarge_low_window, front_app_and_window_area, front_window_area, name_empty_cells, read_front_items, scroll_area, selected_cells
from hai.driver.base import (
    OWN_EVENT_MARK,
    SCROLL_PAGE,
    MouseButton,
    ScreenFrame,
    ScrollDirection,
    canonicalize_key,
    encode_image_to_frame,
    norm_to_logical,
    validate_clicks,
    validate_open_target,
)
from hai.driver.front_app import focused_app
from hai.driver.menu_commands import MenuCommand, close_open_menu, press_command, read_commands
from hai.driver.visible_text import add_visible_text, read_lines, read_lines_from_cgimage

# Offsets, in thousandths of the screen, where `get_labels_near` looks around a click.
LABEL_SCAN_X = tuple(range(-60, 61, 6))
LABEL_SCAN_Y = (-20, -10, 0, 10, 20)
GLIDE_STEPS = 16
GLIDE_STEP_SEC = 0.015
GLIDE_MIN_PX = 4.0
LABEL_SCAN_LIMIT_SEC = 0.4

# Standard ANSI macOS virtual keycodes (Carbon / HIToolbox/Events.h)
MACOS_KEYCODES: dict[str, int] = {
    "a": 0x00,
    "s": 0x01,
    "d": 0x02,
    "f": 0x03,
    "h": 0x04,
    "g": 0x05,
    "z": 0x06,
    "x": 0x07,
    "c": 0x08,
    "v": 0x09,
    "b": 0x0B,
    "q": 0x0C,
    "w": 0x0D,
    "e": 0x0E,
    "r": 0x0F,
    "y": 0x10,
    "t": 0x11,
    "1": 0x12,
    "2": 0x13,
    "3": 0x14,
    "4": 0x15,
    "6": 0x16,
    "5": 0x17,
    "=": 0x18,
    "9": 0x19,
    "7": 0x1A,
    "-": 0x1B,
    "8": 0x1C,
    "0": 0x1D,
    "]": 0x1E,
    "o": 0x1F,
    "u": 0x20,
    "[": 0x21,
    "i": 0x22,
    "p": 0x23,
    "enter": 0x24,
    "l": 0x25,
    "j": 0x26,
    "'": 0x27,
    "k": 0x28,
    ";": 0x29,
    "\\": 0x2A,
    ",": 0x2B,
    "/": 0x2C,
    "n": 0x2D,
    "m": 0x2E,
    ".": 0x2F,
    "tab": 0x30,
    "space": 0x31,
    "`": 0x32,
    "backspace": 0x33,
    "escape": 0x35,
    "meta": 0x37,
    "shift": 0x38,
    "caps_lock": 0x39,
    "alt": 0x3A,
    "ctrl": 0x3B,
    "f5": 0x60,
    "f6": 0x61,
    "f7": 0x62,
    "f3": 0x63,
    "f8": 0x64,
    "f9": 0x65,
    "f11": 0x67,
    "f10": 0x6D,
    "f12": 0x6F,
    "home": 0x73,
    "pageup": 0x74,
    "delete": 0x75,
    "f4": 0x76,
    "end": 0x77,
    "f2": 0x78,
    "pagedown": 0x79,
    "f1": 0x7A,
    "left": 0x7B,
    "right": 0x7C,
    "down": 0x7D,
    "up": 0x7E,
}

MODIFIER_KEYS: frozenset[str] = frozenset({"meta", "shift", "alt", "ctrl"})

TERM_PROGRAM_APP_NAMES: dict[str, tuple[str, ...]] = {
    "apple_terminal": ("terminal",),
    "iterm.app": ("iterm2", "iterm"),
    "wezterm": ("wezterm", "wezterm-gui"),
    "alacritty": ("alacritty",),
    "kitty": ("kitty",),
    "ghostty": ("ghostty",),
    "warpterminal": ("warp",),
    "hyper": ("hyper",),
    "vscode": ("code", "visual studio code", "cursor", "windsurf"),
}

COMMON_TERMINAL_APP_NAMES: frozenset[str] = frozenset(
    {
        "terminal",
        "iterm2",
        "iterm",
        "wezterm",
        "wezterm-gui",
        "alacritty",
        "kitty",
        "ghostty",
        "warp",
        "hyper",
    }
)


@dataclass(frozen=True)
class DisplayBounds:
    """Logical point bounds for a macOS display (not Retina backing pixels)."""

    origin_x: float
    origin_y: float
    width: float
    height: float


@dataclass(frozen=True)
class MacOSDiagnostics:
    """Result of checking macOS prerequisites and TCC permissions."""

    is_macos: bool
    quartz_available: bool
    accessibility_trusted: bool | None
    screencapture_available: bool
    display_bounds: DisplayBounds | None
    capture_pixel_size: tuple[int, int] | None
    notes: tuple[str, ...]
    ax_focus_ok: bool | None = None
    ax_focus_app: str | None = None
    ax_focus_error: str | None = None


def chunk_utf16_text(text: str, max_utf16_units: int = 16) -> list[tuple[str, int]]:
    """Split text into chunks of at most `max_utf16_units` UTF-16 code units without cutting emojis."""
    limit = max(1, int(max_utf16_units))
    chunks: list[tuple[str, int]] = []
    cur_chars: list[str] = []
    cur_units = 0

    for ch in text:
        units = 2 if ord(ch) > 0xFFFF else 1
        if cur_chars and cur_units + units > limit:
            chunks.append(("".join(cur_chars), cur_units))
            cur_chars = [ch]
            cur_units = units
        else:
            cur_chars.append(ch)
            cur_units += units

    if cur_chars:
        chunks.append(("".join(cur_chars), cur_units))
    return chunks


def resolve_macos_keycode(key: str) -> int:
    """Translate a canonical or alias key name into a macOS CGKeyCode."""
    canonical = canonicalize_key(key)
    if canonical not in MACOS_KEYCODES:
        raise ValueError(f"Unknown macOS key: {key!r} (canonical={canonical!r})")
    return MACOS_KEYCODES[canonical]


def build_screencapture_command(
    output_path: str,
    *,
    display_index: int = 1,
    include_cursor: bool = True,
) -> list[str]:
    """Build an Apple /usr/sbin/screencapture command compatible with macOS 15/26."""
    cmd = ["/usr/sbin/screencapture", "-x"]
    if include_cursor:
        cmd.append("-C")
    cmd.extend(["-D", str(display_index), "-t", "jpg", output_path])  # A PNG takes 0.1 seconds longer.
    return cmd


def _import_quartz() -> Any:
    if sys.platform != "darwin":
        raise RuntimeError(
            "MacOSLocalDriver requires macOS (darwin). Use MockDriver on Linux/CI."
        )
    try:
        import Quartz  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "pyobjc-framework-Quartz is not installed. Run `uv sync` on macOS."
        ) from exc
    return Quartz


def _may_record_screen() -> bool:
    """Whether macOS allows it, without asking the user: a test screenshot without the permission opens a window of macOS."""
    try:
        import Quartz  # type: ignore[import-not-found]

        return bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        return True  # Unknown, so the test screenshot tells.


def check_macos_environment(
    *,
    test_capture: bool = True,
    ax: Any | None = None,
) -> MacOSDiagnostics:
    """Inspect macOS platform, PyObjC Quartz, Accessibility trust/focus, and screencapture."""
    notes: list[str] = []
    is_macos = sys.platform == "darwin"
    if not is_macos and ax is None:
        notes.append(f"Running on {sys.platform}, not macOS. Use --driver mock here.")
        return MacOSDiagnostics(
            is_macos=False,
            quartz_available=False,
            accessibility_trusted=None,
            screencapture_available=False,
            display_bounds=None,
            capture_pixel_size=None,
            notes=tuple(notes),
            ax_focus_ok=None,
            ax_focus_app=None,
            ax_focus_error=None,
        )

    quartz_ok = False
    bounds: DisplayBounds | None = None
    if is_macos:
        try:
            import Quartz  # type: ignore[import-not-found]

            quartz_ok = True
            rect = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
            bounds = DisplayBounds(
                origin_x=float(rect.origin.x),
                origin_y=float(rect.origin.y),
                width=float(rect.size.width),
                height=float(rect.size.height),
            )
        except Exception as exc:
            notes.append(f"Quartz unavailable: {exc}")

    accessibility_trusted: bool | None = None
    if is_macos:
        try:
            import ApplicationServices  # type: ignore[import-not-found]

            accessibility_trusted = bool(ApplicationServices.AXIsProcessTrusted())
            if not accessibility_trusted:
                notes.append(
                    "Grant Accessibility permission in System Settings -> Privacy & Security -> "
                    "Accessibility, then restart your terminal."
                )
        except Exception as exc:
            notes.append(f"Could not check AXIsProcessTrusted(): {exc}")

    # #6: Verify AXFocusedApplication actually succeeds (keyboard actions refuse if this fails).
    probe_drv = MacOSLocalDriver(ax=ax)
    ax_ok, ax_pid, ax_name, ax_err = probe_drv._probe_ax_focused_app()
    ax_app_label = f"{ax_name or 'unknown'} (pid={ax_pid})" if ax_ok and ax_pid is not None else None
    if not ax_ok:
        notes.append(
            f"Accessibility focus check (AXFocusedApplication) failed: {ax_err}. "
            "Input actions (keyboard, click, drag, scroll) will be refused until Accessibility permission works."
        )

    sc_exists = is_macos and os.path.exists("/usr/sbin/screencapture")
    capture_pixels: tuple[int, int] | None = None
    if sc_exists and test_capture and not _may_record_screen():
        notes.append(
            "Grant Screen & System Audio Recording permission in System Settings -> Privacy & Security, "
            "then restart Seadive or your terminal."
        )
    elif sc_exists and test_capture:
        try:
            with tempfile.TemporaryDirectory(prefix="hai_doc_") as tmpdir:
                out_path = os.path.join(tmpdir, "check.jpg")
                proc = subprocess.run(
                    build_screencapture_command(out_path, display_index=1, include_cursor=False),
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if proc.returncode == 0 and os.path.exists(out_path):
                    with Image.open(out_path) as img:
                        capture_pixels = (img.width, img.height)
                else:
                    notes.append(
                        "screencapture failed — grant Screen & System Audio Recording in "
                        "System Settings -> Privacy & Security and restart your terminal."
                    )
        except Exception as exc:
            notes.append(f"screencapture test error: {exc}")

    return MacOSDiagnostics(
        is_macos=is_macos,
        quartz_available=quartz_ok,
        accessibility_trusted=accessibility_trusted,
        screencapture_available=sc_exists,
        display_bounds=bounds,
        capture_pixel_size=capture_pixels,
        notes=tuple(notes),
        ax_focus_ok=ax_ok,
        ax_focus_app=ax_app_label,
        ax_focus_error=ax_err,
    )


def get_process_ancestor_pids(
    pid: int | None = None,
    *,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    max_depth: int = 16,
) -> set[int]:
    """Walk ancestor PIDs of the process (excluding PID 1) to identify the host terminal."""
    runner = subprocess_runner or subprocess.run
    cur = os.getpid() if pid is None else int(pid)
    ancestors: set[int] = {cur} if cur > 1 else set()
    for _ in range(max_depth):
        if cur <= 1:
            break
        try:
            proc = runner(
                ["ps", "-o", "ppid=", "-p", str(cur)],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc.returncode != 0:
                break
            parent = int(proc.stdout.strip())
        except Exception:
            break
        if parent <= 1 or parent in ancestors:
            break
        ancestors.add(parent)
        cur = parent
    return ancestors


def _get_tmux_client_ancestor_pids(
    *,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
) -> set[int]:
    """When running inside tmux, resolve client PID(s) and walk their ancestors to the outer terminal."""
    runner = subprocess_runner or subprocess.run
    pids: set[int] = set()
    try:
        proc = runner(
            ["tmux", "list-clients", "-F", "#{client_pid}"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line.isdigit():
                    pids.update(
                        get_process_ancestor_pids(int(line), subprocess_runner=runner)
                    )
    except Exception:
        pass
    return pids


def build_approval_terminal_guard(
    driver: Any,
    *,
    term_program: str | None = None,
    ancestor_pids: set[int] | None = None,
    in_multiplexer: bool | None = None,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    fail_closed_when_unknown: bool = True,
) -> Callable[[], bool]:
    """Return a predicate that is True whenever the launching/approval terminal is frontmost.

    Handles direct terminals, tmux/screen multiplexers (walking tmux client ancestors and
    including common terminal names when multiplexed), and fails closed if frontmost app
    cannot be determined.
    """
    pids: set[int] = (
        set(ancestor_pids)
        if ancestor_pids is not None
        else get_process_ancestor_pids(subprocess_runner=subprocess_runner)
    )
    names: set[str] = set()

    tp = (
        term_program
        if term_program is not None
        else (os.environ.get("TERM_PROGRAM") or os.environ.get("LC_TERMINAL") or "")
    ).strip()
    if tp:
        names.add(tp.lower())
        names.update(TERM_PROGRAM_APP_NAMES.get(tp.lower(), ()))

    multiplexed = (
        in_multiplexer
        if in_multiplexer is not None
        else bool(os.environ.get("TMUX") or os.environ.get("STY"))
    )
    if multiplexed:
        tmux_pids = _get_tmux_client_ancestor_pids(subprocess_runner=subprocess_runner)
        pids.update(tmux_pids)
        # Inside tmux/screen, protect all standard macOS terminal emulators in addition to resolved PIDs.
        names.update(COMMON_TERMINAL_APP_NAMES)

    get_frontmost = getattr(driver, "get_frontmost_app", None)

    def _is_frontmost() -> bool:
        if not callable(get_frontmost):
            return False
        try:
            front_pid, front_name = get_frontmost()
        except Exception:
            return fail_closed_when_unknown
        if front_pid is None and not front_name:
            return fail_closed_when_unknown
        if front_pid is not None and int(front_pid) in pids:
            return True
        if front_name and str(front_name).lower() in names:
            return True
        return False

    return _is_frontmost


_OUTERMOST_APP_BUNDLE_RE = re.compile(r"^(.*?\.app)(?:/|$)", re.IGNORECASE)
_PROC_CACHE_TTL_SEC = 10.0


def _extract_outermost_app_bundle(exec_path: str | None) -> str | None:
    """Extract the enclosing outermost `.app` bundle path from an executable path."""
    if not exec_path or not exec_path.strip():
        return None
    m = _OUTERMOST_APP_BUNDLE_RE.match(exec_path.strip())
    return m.group(1).lower() if m else None


def _get_process_executable_path(
    pid: int,
    *,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
) -> str | None:
    """Return executable path (`ps -o comm= -p <pid>`) or None if unavailable."""
    runner = subprocess_runner or subprocess.run
    try:
        proc = runner(
            ["ps", "-o", "comm=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode == 0:
            val = (proc.stdout or "").strip()
            return val or None
    except Exception:
        pass
    return None


def _between(a: tuple[float, float], b: tuple[float, float], part: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part)


class MacOSLocalDriver:
    """Phase 1 macOS ComputerDriver using Apple screencapture + Quartz CGEvent.

    Uses `/usr/sbin/screencapture` instead of deprecated `CGWindowListCreateImage`
    for clean macOS 15 Sequoia / macOS 26 Tahoe compatibility, queries logical
    display bounds via `Quartz.CGDisplayBounds`, and reads the keyboard-focused
    application from the Accessibility API (`AXFocusedApplication`, failing closed
    if unavailable).
    """

    glide_steps: int = GLIDE_STEPS
    glide_step_sec: float = GLIDE_STEP_SEC
    type_delay_sec: float = 0.004
    _custom_quartz: bool = False
    _last_capture_cursor_free: bool = False
    _bounds_cache: tuple[float, int, DisplayBounds] | None = None
    _menu_may_be_open: bool = False

    def __init__(
        self,
        *,
        display_index: int = 1,
        include_cursor: bool = True,
        drag_steps: int = 12,
        drag_step_delay: float = 0.008,
        glide_steps: int = GLIDE_STEPS,
        glide_step_sec: float = GLIDE_STEP_SEC,
        type_delay_sec: float = 0.004,
        quartz: Any | None = None,
        ax: Any | None = None,
        frontmost_app_fn: Callable[[], tuple[int | None, str | None]] | None = None,
        app_at_point_fn: Callable[[float, float], tuple[int | None, str | None]] | None = None,
        resolve_main_app_fn: Callable[[int, str], tuple[int | None, str | None]] | None = None,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.display_index = max(1, int(display_index))
        self.include_cursor = include_cursor
        self.drag_steps = max(2, int(drag_steps))
        self.drag_step_delay = drag_step_delay
        self.glide_steps = max(1, int(glide_steps))
        self.glide_step_sec = max(0.0, float(glide_step_sec))
        self.type_delay_sec = max(0.0, float(type_delay_sec))
        self._quartz = quartz
        self._custom_quartz = quartz is not None
        self._ax = ax
        self._frontmost_app_fn = frontmost_app_fn
        self._app_at_point_fn = app_at_point_fn
        self._resolve_main_app_fn = resolve_main_app_fn
        self._run = subprocess_runner or subprocess.run
        self._sleep = sleep_fn
        self._held_keys: set[str] = set()
        self._held_buttons: set[MouseButton] = set()
        self._drag_start_pt: tuple[float, float] | None = None
        self.last_focus_error: str | None = None
        self._window_server_connected = False
        self._last_capture_cursor_free = False
        self._bounds_cache: tuple[float, int, DisplayBounds] | None = None
        self._menu_may_be_open = False
        # Minor #5: TTL cache for ps metadata so pointer lookups stay fast even with 15+ open apps.
        self._ppid_cache: dict[int, tuple[float, int | None]] = {}
        self._comm_cache: dict[int, tuple[float, str | None]] = {}

    def _connect_window_server(self) -> None:
        """Connect this process to the macOS window server, once per driver.

        System-wide Accessibility queries return kAXErrorCannotComplete (-25204) in a process
        with no window server connection, such as a plain CLI or MCP server. Listing windows
        opens one without creating a Dock icon or taking focus. If it fails, the focus query
        still reports its own error and input stays refused.
        """
        if self._window_server_connected:
            return
        try:
            q = self._q()
            q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID)
            self._window_server_connected = True
        except Exception:
            pass

    def _load_ax(self) -> tuple[Any | None, str | None]:
        ax = self._ax
        if ax is not None:
            return (ax, None)
        if sys.platform != "darwin":
            return (None, "Accessibility API unavailable on non-macOS")
        self._connect_window_server()
        try:
            import ApplicationServices as ax  # type: ignore[import-not-found]

            return (ax, None)
        except Exception:
            try:
                import HIServices as ax  # type: ignore[import-not-found]

                return (ax, None)
            except Exception as exc:
                return (None, f"ApplicationServices/HIServices import failed: {exc}")

    def _lookup_pid_name(self, pid: int, ax: Any | None = None, app_el: Any | None = None) -> str:
        """Best-effort display name lookup ONLY for an already-verified AX PID."""
        if ax is not None:
            target_el = app_el
            if target_el is None:
                create_app = getattr(ax, "AXUIElementCreateApplication", None)
                if callable(create_app):
                    try:
                        target_el = create_app(int(pid))
                    except Exception:
                        target_el = None
            if target_el is not None:
                try:
                    t_err, raw_title = ax.AXUIElementCopyAttributeValue(
                        target_el, "AXTitle", None
                    )
                    if t_err == 0 and raw_title:
                        return str(raw_title)
                except Exception:
                    pass
        try:
            q = self._q()
            opts = q.kCGWindowListOptionOnScreenOnly | q.kCGWindowListExcludeDesktopElements
            for win in q.CGWindowListCopyWindowInfo(opts, q.kCGNullWindowID) or []:
                if int(win.get("kCGWindowOwnerPID", -1)) == int(pid):
                    owner = win.get("kCGWindowOwnerName")
                    if owner:
                        return str(owner)
        except Exception:
            pass
        return ""

    def _visible_main_app_candidates(self) -> list[tuple[int, str]]:
        """Collect (pid, name) of frontmost app + visible layer-0 GUI apps for helper matching."""
        seen: dict[int, str] = {}
        try:
            f_pid, f_name = self.get_frontmost_app()
            if f_pid is not None:
                seen[int(f_pid)] = str(f_name or "")
        except Exception:
            pass
        try:
            q = self._q()
            opts = q.kCGWindowListOptionOnScreenOnly | q.kCGWindowListExcludeDesktopElements
            for win in q.CGWindowListCopyWindowInfo(opts, q.kCGNullWindowID) or []:
                if int(win.get("kCGWindowLayer", -1)) == 0:
                    w_pid = win.get("kCGWindowOwnerPID")
                    if w_pid is not None:
                        ip = int(w_pid)
                        owner = str(win.get("kCGWindowOwnerName") or "")
                        if ip not in seen or (not seen[ip] and owner):
                            seen[ip] = owner
        except Exception:
            pass
        return list(seen.items())

    def _batch_prime_proc_cache(self, pids: Sequence[int]) -> None:
        """Fetch (ppid, comm) for multiple uncached PIDs in ONE `ps` call (Minor #5)."""
        now = time.monotonic()
        missing = sorted(
            {
                int(p)
                for p in pids
                if int(p) > 1
                and (
                    int(p) not in self._ppid_cache
                    or (now - self._ppid_cache[int(p)][0]) >= _PROC_CACHE_TTL_SEC
                    or int(p) not in self._comm_cache
                    or (now - self._comm_cache[int(p)][0]) >= _PROC_CACHE_TTL_SEC
                )
            }
        )
        if not missing:
            return
        # Use single batched `ps` call when running against real OS `ps` (1 call instead of N+1).
        if self._run is subprocess.run:
            try:
                proc = self._run(
                    ["ps", "-o", "pid=,ppid=,comm=", "-p", ",".join(str(p) for p in missing)],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if proc.returncode == 0:
                    seen_pids: set[int] = set()
                    for line in (proc.stdout or "").splitlines():
                        parts = line.strip().split(None, 2)
                        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                            p_id = int(parts[0])
                            pp_id = int(parts[1])
                            comm = parts[2].strip() if len(parts) >= 3 else None
                            self._ppid_cache[p_id] = (now, pp_id)
                            self._comm_cache[p_id] = (now, comm or None)
                            seen_pids.add(p_id)
                    for p_id in missing:
                        if p_id not in seen_pids:
                            self._ppid_cache[p_id] = (now, None)
                            self._comm_cache[p_id] = (now, None)
            except Exception:
                pass

    def _cached_ppid(self, pid: int) -> int | None:
        now = time.monotonic()
        ip = int(pid)
        cached = self._ppid_cache.get(ip)
        if cached is not None and (now - cached[0]) < _PROC_CACHE_TTL_SEC:
            return cached[1]
        parent: int | None = None
        try:
            proc = self._run(
                ["ps", "-o", "ppid=", "-p", str(ip)],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                parent = int(proc.stdout.strip())
        except Exception:
            parent = None
        self._ppid_cache[ip] = (now, parent)
        return parent

    def _cached_ancestors(self, pid: int, max_depth: int = 16) -> set[int]:
        cur = int(pid)
        ancestors: set[int] = {cur} if cur > 1 else set()
        for _ in range(max_depth):
            if cur <= 1:
                break
            parent = self._cached_ppid(cur)
            if parent is None or parent <= 1 or parent in ancestors:
                break
            ancestors.add(parent)
            cur = parent
        return ancestors

    def _cached_comm(self, pid: int) -> str | None:
        now = time.monotonic()
        ip = int(pid)
        cached = self._comm_cache.get(ip)
        if cached is not None and (now - cached[0]) < _PROC_CACHE_TTL_SEC:
            return cached[1]
        val = _get_process_executable_path(ip, subprocess_runner=self._run)
        self._comm_cache[ip] = (now, val)
        return val

    def _resolve_helper_to_main_app(
        self,
        pid: int,
        title: str,
        *,
        ax: Any | None = None,
        element: Any | None = None,
    ) -> tuple[int, str]:
        """Map a helper/renderer/XPC child process PID to its owning main app (Items 4 & #4/#5).

        SECURITY (#4): NEVER matches on process name alone (an untrusted app named "Slack Helper"
        must not spoof Slack). Requires structural OS evidence: AXParent hop, process ancestry
        (`ps -o ppid=`), or identical enclosing outermost `.app` bundle path (`ps -o comm=`).
        """
        ip = int(pid)
        if self._resolve_main_app_fn is not None:
            try:
                m_pid, m_name = self._resolve_main_app_fn(ip, title)
                if m_pid is not None:
                    return (int(m_pid), str(m_name or title))
            except Exception:
                pass

        # Fast path: known macOS system UI agents (Dock, ControlCenter, etc.) are never app helpers.
        if title.strip().lower() in {
            "dock",
            "systemuiserver",
            "controlcenter",
            "control center",
            "notificationcenter",
            "notification center",
            "windowmanager",
        }:
            return (ip, title)

        candidates = self._visible_main_app_candidates()
        cand_map = dict(candidates)

        # Fast path: PID is already a known frontmost / layer-0 main app.
        if ip in cand_map:
            return (ip, title or cand_map[ip])

        # 1. AXParent hop across remote XPC/WebKit view boundaries (when element is available).
        if ax is not None and element is not None:
            cur_el = element
            for _ in range(8):
                try:
                    p_err, parent_el = ax.AXUIElementCopyAttributeValue(cur_el, "AXParent", None)
                    if p_err != 0 or parent_el is None:
                        break
                    pid_err, p_pid = ax.AXUIElementGetPid(parent_el, None)
                    if pid_err == 0 and p_pid is not None and int(p_pid) != ip:
                        p_ip = int(p_pid)
                        if p_ip in cand_map:
                            return (p_ip, cand_map[p_ip] or self._lookup_pid_name(p_ip, ax=ax))
                    cur_el = parent_el
                except Exception:
                    break

        if not candidates:
            return (ip, title)

        # Prime batched ps cache in ONE call for `ip` + all candidate PIDs (Minor #5).
        self._batch_prime_proc_cache([ip, *(c_pid for c_pid, _ in candidates)])

        # 2. Process ancestor walk (e.g. helper child spawned directly by main app PID).
        ancestors = self._cached_ancestors(ip)
        for c_pid, c_name in candidates:
            if c_pid != ip and c_pid in ancestors:
                return (c_pid, c_name)

        # 3. Same enclosing outermost `.app` bundle path (never name-only matching!).
        exec_path = self._cached_comm(ip)
        helper_bundle = _extract_outermost_app_bundle(exec_path)
        if helper_bundle:
            for c_pid, c_name in candidates:
                if c_pid == ip:
                    continue
                c_path = self._cached_comm(c_pid)
                if _extract_outermost_app_bundle(c_path) == helper_bundle:
                    return (c_pid, c_name)

        return (ip, title)

    def _probe_ax_focused_app(self) -> tuple[bool, int | None, str | None, str | None]:
        """Query macOS Accessibility `AXFocusedApplication`, returning (ok, pid, title, error)."""
        ax, ax_err = self._load_ax()
        if ax is None:
            return (False, None, None, ax_err)
        try:
            app_el, reason = focused_app(ax)
            if app_el is None:
                return (False, None, None, reason)
            pid_err, pid = ax.AXUIElementGetPid(app_el, None)
            if pid_err != 0 or pid is None:
                return (False, None, None, f"AXUIElementGetPid returned error {pid_err!r}")
            title = self._lookup_pid_name(int(pid), ax=ax, app_el=app_el)
            return (True, int(pid), title, None)
        except Exception as exc:
            return (False, None, None, f"AXFocusedApplication raised {type(exc).__name__}: {exc}")

    def _probe_ax_app_at_point(
        self, pt_x: float, pt_y: float
    ) -> tuple[bool, int | None, str | None, str | None]:
        """Query Accessibility `AXUIElementCopyElementAtPosition` and resolve helper PIDs (Fixes B/4)."""
        ax, ax_err = self._load_ax()
        if ax is None:
            return (False, None, None, ax_err)
        copy_at_pos = getattr(ax, "AXUIElementCopyElementAtPosition", None)
        if not callable(copy_at_pos):
            return (False, None, None, "AXUIElementCopyElementAtPosition unavailable")
        try:
            sys_wide = ax.AXUIElementCreateSystemWide()
            err, el = copy_at_pos(sys_wide, float(pt_x), float(pt_y), None)
            if err != 0 or el is None:
                return (False, None, None, f"AXUIElementCopyElementAtPosition returned error {err!r}")
            pid_err, pid = ax.AXUIElementGetPid(el, None)
            if pid_err != 0 or pid is None:
                return (False, None, None, f"AXUIElementGetPid returned error {pid_err!r}")
            title = self._lookup_pid_name(int(pid), ax=ax, app_el=None)
            resolved_pid, resolved_title = self._resolve_helper_to_main_app(
                int(pid), title, ax=ax, element=el
            )
            return (True, resolved_pid, resolved_title, None)
        except Exception as exc:
            return (
                False,
                None,
                None,
                f"AXUIElementCopyElementAtPosition raised {type(exc).__name__}: {exc}",
            )

    def get_labels_near(self, x_norm: float, y_norm: float) -> list[tuple[str, float, float]]:
        """Labels of buttons, links and text around a point, each with the middle of its visible part.

        Reads the screen through Accessibility only, in about 0.05 seconds, and never Seadive's own windows.
        """
        ax, _ = self._load_ax()
        if ax is None or not callable(getattr(ax, "AXUIElementCopyElementAtPosition", None)):
            return []
        hits: dict[str, list[tuple[float, float]]] = {}
        deadline = time.monotonic() + LABEL_SCAN_LIMIT_SEC
        try:
            sys_wide = ax.AXUIElementCreateSystemWide()
            for dy in LABEL_SCAN_Y:
                for dx in LABEL_SCAN_X:
                    x, y = x_norm + dx, y_norm + dy
                    if not (0 <= x <= 1000 and 0 <= y <= 1000):
                        continue
                    if time.monotonic() > deadline:
                        return []
                    err, element = ax.AXUIElementCopyElementAtPosition(sys_wide, *self._norm_to_point(x, y), None)
                    if err != 0 or element is None or ax.AXUIElementGetPid(element, None)[1] == os.getpid():
                        continue
                    for attribute in ("AXTitle", "AXDescription", "AXValue"):
                        err, text = ax.AXUIElementCopyAttributeValue(element, attribute, None)
                        if err == 0 and isinstance(text, str) and 0 < len(text.strip()) <= 60:
                            hits.setdefault(text.strip(), []).append((x, y))
        except Exception:
            return []
        return [
            (text, sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points))
            for text, points in hits.items()
        ]

    def _get_ax_focused_app(self) -> tuple[int | None, str | None]:
        """Compatibility helper returning (pid, title) from AXFocusedApplication or (None, None)."""
        ok, pid, title, _ = self._probe_ax_focused_app()
        return (pid, title) if ok else (None, None)

    def get_frontmost_app(self) -> tuple[int | None, str | None]:
        """Return live (pid, app_name) of the keyboard-focused macOS app via Accessibility API.

        SECURITY (#6 / A): Never silently falls back to layer-0 `CGWindowListCopyWindowInfo` when
        `AXFocusedApplication` fails (layer-0 ignores floating panels like Spotlight and
        1Password); `focused_app` asks the apps themselves then. Returns `(None, None)` and records `self.last_focus_error` so all pinned
        input actions fail closed.
        """
        if self._frontmost_app_fn is not None:
            self.last_focus_error = None
            return self._frontmost_app_fn()

        ok, ax_pid, ax_name, ax_err = self._probe_ax_focused_app()
        if ok and ax_pid is not None:
            self.last_focus_error = None
            return (ax_pid, ax_name or "")

        self.last_focus_error = ax_err
        return (None, None)

    def get_app_at_norm_point(self, x_norm: float, y_norm: float) -> tuple[int | None, str | None]:
        """Return (pid, app_name) owning the UI element under normalized (x_norm, y_norm) via AX."""
        if self._app_at_point_fn is not None:
            raw_pid, raw_name = self._app_at_point_fn(x_norm, y_norm)
            if raw_pid is None:
                return (None, None)
            return self._resolve_helper_to_main_app(int(raw_pid), str(raw_name or ""))
        try:
            pt_x, pt_y = self._norm_to_point(x_norm, y_norm)
        except Exception:
            return (None, None)
        ok, pid, title, _ = self._probe_ax_app_at_point(pt_x, pt_y)
        return (pid, title or "") if (ok and pid is not None) else (None, None)

    def _q(self) -> Any:
        if self._quartz is None:
            self._quartz = _import_quartz()
        return self._quartz

    def _display_id(self) -> Any:
        q = self._q()
        if self.display_index == 1:
            return q.CGMainDisplayID()
        err, displays, count = q.CGGetActiveDisplayList(16, None, None)
        if err == 0 and count >= self.display_index:
            return displays[self.display_index - 1]
        return q.CGMainDisplayID()

    def get_display_bounds(self) -> DisplayBounds:
        """Return logical point bounds for the target display."""
        if not self._custom_quartz:
            now = time.monotonic()
            cached = self._bounds_cache
            if cached is not None and cached[1] == self.display_index and now - cached[0] < 2.0:
                return cached[2]
        q = self._q()
        rect = q.CGDisplayBounds(self._display_id())
        bounds = DisplayBounds(
            origin_x=float(rect.origin.x),
            origin_y=float(rect.origin.y),
            width=float(rect.size.width),
            height=float(rect.size.height),
        )
        if not self._custom_quartz:
            self._bounds_cache = (time.monotonic(), self.display_index, bounds)
        return bounds

    def get_all_display_bounds(self) -> list[DisplayBounds]:
        """Return logical point bounds for all active displays (for multi-monitor fail-safe corner)."""
        q = self._q()
        bounds_list: list[DisplayBounds] = []
        get_list = getattr(q, "CGGetActiveDisplayList", None)
        if callable(get_list):
            try:
                res = get_list(16, None, None)
                if isinstance(res, tuple) and len(res) == 3:
                    err, displays, count = res
                    if err == 0 and count > 0:
                        for did in list(displays)[: int(count)]:
                            rect = q.CGDisplayBounds(did)
                            bounds_list.append(
                                DisplayBounds(
                                    origin_x=float(rect.origin.x),
                                    origin_y=float(rect.origin.y),
                                    width=float(rect.size.width),
                                    height=float(rect.size.height),
                                )
                            )
            except Exception:
                pass
        if not bounds_list:
            bounds_list.append(self.get_display_bounds())
        return bounds_list

    def _norm_to_point(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        bounds = self.get_display_bounds()
        return norm_to_logical(
            x_norm,
            y_norm,
            logical_width=bounds.width,
            logical_height=bounds.height,
            origin_x=bounds.origin_x,
            origin_y=bounds.origin_y,
        )

    def _modifier_flags(self, keys: Sequence[str]) -> int:
        if not keys:
            return 0
        q = self._q()
        flags = 0
        flag_map = {
            "meta": q.kCGEventFlagMaskCommand,
            "shift": q.kCGEventFlagMaskShift,
            "alt": q.kCGEventFlagMaskAlternate,
            "ctrl": q.kCGEventFlagMaskControl,
        }
        for key in keys:
            flags |= flag_map.get(canonicalize_key(key), 0)
        return flags

    def _mouse_event_types(self, button: MouseButton) -> tuple[int, int, int, int]:
        q = self._q()
        if button == "left":
            return (
                q.kCGEventLeftMouseDown,
                q.kCGEventLeftMouseUp,
                q.kCGEventLeftMouseDragged,
                q.kCGMouseButtonLeft,
            )
        if button == "right":
            return (
                q.kCGEventRightMouseDown,
                q.kCGEventRightMouseUp,
                q.kCGEventRightMouseDragged,
                q.kCGMouseButtonRight,
            )
        if button == "middle":
            return (
                q.kCGEventOtherMouseDown,
                q.kCGEventOtherMouseUp,
                q.kCGEventOtherMouseDragged,
                q.kCGMouseButtonCenter,
            )
        raise ValueError(f"Unsupported mouse button: {button!r}")

    def _post(self, event: Any) -> None:
        q = self._q()
        q.CGEventPost(q.kCGHIDEventTap, event)

    def _capture_native(
        self,
        bounds: DisplayBounds,
        *,
        max_width: int,
        quality: int,
    ) -> ScreenFrame | None:
        """Fast in-memory screen capture via Quartz + ImageIO hardware JPEG (~50 ms vs ~200 ms CLI).

        Respects `NSWindowSharingNone` (Seadive's own hidden bar and pointer stay excluded) and is
        inherently cursor-free, eliminating the redundant comparison capture at startup.
        """
        if sys.platform != "darwin" or self._run is not subprocess.run or self._custom_quartz:
            return None
        if not _may_record_screen():
            return None
        try:
            import Foundation  # type: ignore[import-not-found]

            q = self._q()
            rect = q.CGRectMake(bounds.origin_x, bounds.origin_y, bounds.width, bounds.height)
            # Use 1x logical pixels when they already exceed max_width (skips capturing 4x Retina pixels).
            img_opts = (
                q.kCGWindowImageNominalResolution
                if 0 < max_width <= bounds.width
                else q.kCGWindowImageDefault
            )
            cg_img = q.CGWindowListCreateImage(
                rect,
                q.kCGWindowListOptionOnScreenOnly,
                q.kCGNullWindowID,
                img_opts,
            )
            if cg_img is None:
                return None
            src_w = int(q.CGImageGetWidth(cg_img))
            src_h = int(q.CGImageGetHeight(cg_img))
            if src_w <= 0 or src_h <= 0:
                return None
            # ImageIO's quality scale runs higher than libjpeg's (~0.66 matches Pillow q=80, ~20% smaller uploads).
            io_quality = max(0.1, min(1.0, (quality / 100.0) * 0.82))
            opts: dict[Any, Any] = {q.kCGImageDestinationLossyCompressionQuality: io_quality}
            cap_w, cap_h = src_w, src_h
            if max_width > 0 and src_w > max_width:
                scale = max_width / float(src_w)
                cap_w = max_width
                cap_h = max(1, int(round(src_h * scale)))
                # kCGImageDestinationImageMaxPixelSize bounds max(width, height).
                opts[q.kCGImageDestinationImageMaxPixelSize] = max(cap_w, cap_h)
            data = Foundation.NSMutableData.data()
            dest = q.CGImageDestinationCreateWithData(data, "public.jpeg", 1, None)
            if dest is None:
                return None
            q.CGImageDestinationAddImage(dest, cg_img, opts)
            if not q.CGImageDestinationFinalize(dest):
                return None
            self._last_capture_cursor_free = True
            return ScreenFrame(
                image_bytes=bytes(data),
                mime_type="image/jpeg",
                capture_width=cap_w,
                capture_height=cap_h,
                native_width=int(round(bounds.width)),
                native_height=int(round(bounds.height)),
                timestamp_ms=int(time.time() * 1000),
            )
        except Exception:
            return None

    def _capture_screen(
        self,
        *,
        max_width: int = 1280,
        quality: int = 80,
        include_cursor: bool,
    ) -> ScreenFrame:
        bounds = self.get_display_bounds()
        native = self._capture_native(bounds, max_width=max_width, quality=quality)
        if native is not None:
            return native
        self._last_capture_cursor_free = not include_cursor
        with tempfile.TemporaryDirectory(prefix="hai_cap_") as tmpdir:
            out_path = os.path.join(tmpdir, "screen.jpg")
            cmd = build_screencapture_command(
                out_path,
                display_index=self.display_index,
                include_cursor=include_cursor,
            )
            proc = self._run(cmd, capture_output=True, text=True, timeout=15, check=False)
            if proc.returncode != 0 or not os.path.exists(out_path):
                stderr = (proc.stderr or "").strip()
                raise RuntimeError(
                    f"screencapture failed (rc={proc.returncode}): {stderr or 'check Screen Recording permission'}"
                )
            with Image.open(out_path) as img:
                if 0 < max_width < img.width:  # Reading only as many pixels as needed saves 0.03 seconds.
                    img.draft("RGB", (max_width, round(max_width * img.height / img.width)))
                return encode_image_to_frame(
                    img,
                    native_width=int(round(bounds.width)),
                    native_height=int(round(bounds.height)),
                    max_width=max_width,
                    quality=quality,
                )

    def screenshot(self, max_width: int = 1280, quality: int = 80) -> ScreenFrame:
        return self._capture_screen(
            max_width=max_width,
            quality=quality,
            include_cursor=self.include_cursor,
        )

    def capture_comparison_frame(
        self, max_width: int = 1280, quality: int = 80
    ) -> ScreenFrame | None:
        """Capture a cursor-free screenshot (omitting `-C`) for stuck-loop diffing (Fix E)."""
        if (
            self._last_capture_cursor_free
            or not self.include_cursor
            or type(self).screenshot is not MacOSLocalDriver.screenshot
            or "screenshot" in self.__dict__
        ):
            return None
        return self._capture_screen(
            max_width=max_width,
            quality=quality,
            include_cursor=False,
        )

    def move_mouse(self, x_norm: float, y_norm: float) -> None:
        q = self._q()
        pt = self._norm_to_point(x_norm, y_norm)
        ev = q.CGEventCreateMouseEvent(None, q.kCGEventMouseMoved, pt, q.kCGMouseButtonLeft)
        self._post(ev)

    def _menu_corner(self, start: tuple[float, float], pt: tuple[float, float]) -> tuple[float, float] | None:
        """Where the mouse turns on its way to a menu item: straight down from the menu bar, sideways to a submenu."""
        try:
            ax, _ = self._load_ax()
            sys_wide = ax.AXUIElementCreateSystemWide()
            err, element = ax.AXUIElementCopyElementAtPosition(sys_wide, float(pt[0]), float(pt[1]), None)
            err, end_role = ax.AXUIElementCopyAttributeValue(element, "AXRole", None) if err == 0 else (err, None)
            if err != 0 or end_role != "AXMenuItem":
                return None
            err, element = ax.AXUIElementCopyElementAtPosition(sys_wide, float(start[0]), float(start[1]), None)
            err, start_role = ax.AXUIElementCopyAttributeValue(element, "AXRole", None) if err == 0 else (err, None)
            start_role = start_role if err == 0 else None
        except Exception:
            return None
        return (pt[0], start[1]) if start_role == "AXMenuItem" else (start[0], pt[1])

    def glide_to(self, x_norm: float, y_norm: float) -> None:
        """Move the mouse to a point the way a hand does, so the user can follow it."""
        q = self._q()
        pt = self._norm_to_point(x_norm, y_norm)
        start = self.get_cursor_position()
        steps = self.glide_steps if start is not None and math.dist(start, pt) > GLIDE_MIN_PX else 1
        # A straight line to an item of an open menu can cross the next menu, which opens then.
        corner = self._menu_corner(start, pt) if start is not None and steps > 1 else None
        first = math.dist(start, corner) / ((math.dist(start, corner) + math.dist(corner, pt)) or 1) if corner else 0.0
        for step in range(1, steps + 1):
            t = step / steps
            eased = t * t * (3 - 2 * t)
            if step == steps or start is None:
                spot = pt
            elif corner is None:
                spot = _between(start, pt, eased)
            elif eased < first:
                spot = _between(start, corner, eased / first)
            else:
                spot = _between(corner, pt, (eased - first) / ((1 - first) or 1))
            self._post(q.CGEventCreateMouseEvent(None, q.kCGEventMouseMoved, spot, q.kCGMouseButtonLeft))
            if step < steps and self.glide_step_sec > 0:
                self._sleep(self.glide_step_sec)

    def get_screen_items(self) -> list[ScreenItem]:
        """Buttons, fields and texts of the window in front, plus the text that only a picture of it shows."""
        ax, _ = self._load_ax()
        if ax is None:
            return []
        try:
            bounds = self.get_display_bounds()
            app, area = front_app_and_window_area(ax, bounds)
            if app is None:
                return []
            with ThreadPoolExecutor(1) as pool:  # Reading the picture and asking the app take about as long.
                lines = pool.submit(self._read_text, area, bounds) if area is not None else None
                items = read_front_items(ax, bounds, app=app)
                if items and all(item.kind == "menu item" for item in items):
                    return items  # An open menu covers the window.
                return name_empty_cells(add_visible_text(items, lines.result()) if lines is not None else items)
        except Exception:
            return []

    def make_room(self) -> bool:
        """Make the window in front bigger if it is so low that almost nothing fits into it."""
        ax, _ = self._load_ax()
        try:
            return ax is not None and enlarge_low_window(ax, self.get_display_bounds())
        except Exception:
            return False

    def get_selected_cells(self) -> dict[str, str]:
        ax, _ = self._load_ax()
        try:
            return selected_cells(ax, self.get_display_bounds()) if ax is not None else {}
        except Exception:
            return {}

    def _read_text(self, area: tuple[float, float, float, float], bounds: DisplayBounds) -> list[ScreenItem]:
        left, top, width, height = area
        lines = None
        if sys.platform == "darwin" and self._run is subprocess.run and not self._custom_quartz and _may_record_screen():
            try:
                q = self._q()
                cg_img = q.CGWindowListCreateImage(
                    q.CGRectMake(left, top, width, height),
                    q.kCGWindowListOptionOnScreenOnly,
                    q.kCGNullWindowID,
                    q.kCGWindowImageNominalResolution,
                )
                if cg_img is not None:
                    lines = read_lines_from_cgimage(cg_img)
            except Exception:
                lines = None
        if lines is None:
            with tempfile.TemporaryDirectory(prefix="hai_txt_") as folder:
                path = Path(folder) / "window.jpg"
                region = ",".join(str(int(value)) for value in area)
                command = ["/usr/sbin/screencapture", "-x", "-R", region, "-t", "jpg", str(path)]
                if self._run(command, capture_output=True, timeout=5, check=False).returncode != 0 or not path.exists():
                    return []
                lines = read_lines(path.read_bytes())
        return [
            ScreenItem(
                "text",
                line.text,
                (left + line.x * width - bounds.origin_x) / bounds.width * 1000,
                (top + line.y * height - bounds.origin_y) / bounds.height * 1000,
                from_picture=True,
            )
            for line in lines
        ]

    @staticmethod
    def prepare_reading() -> None:
        """Load the text recognition and window-server connection before they are needed."""
        if sys.platform == "darwin":
            try:
                q = _import_quartz()
                q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID)
            except Exception:
                pass
        picture = io.BytesIO()
        Image.new("RGB", (400, 100), "white").save(picture, "JPEG")
        read_lines(picture.getvalue())

    def get_app_behind(self, x_norm: float, y_norm: float) -> str | None:
        """The app whose window is at this spot, if it is an ordinary app but not the one in front."""
        front = self.get_frontmost_app()[0]
        pid, name = self.get_app_at_norm_point(x_norm, y_norm)
        if None in (front, pid) or pid == front or pid == os.getpid():
            return None
        try:
            import AppKit  # type: ignore[import-not-found]

            app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            ordinary = app is not None and app.activationPolicy() == AppKit.NSApplicationActivationPolicyRegular
        except Exception:
            return None
        return name if ordinary and name not in ("Dock", "Finder") else None

    def get_menu_commands(self) -> list[MenuCommand]:
        """Every command in the menu bar of the app in front."""
        ax, _ = self._load_ax()
        app = focused_app(ax)[0] if ax is not None else None
        if app is None or ax.AXUIElementGetPid(app, None)[1] == os.getpid():
            return []
        ax.AXUIElementSetMessagingTimeout(app, 0.5)
        return read_commands(ax, app)

    def choose_menu_command(self, path: str) -> None:
        """Run a command of the menu bar, e.g. "Insert > New Slide", without opening the menu."""
        ax, reason = self._load_ax()
        app, reason = focused_app(ax) if ax is not None else (None, reason)
        if app is None:
            raise RuntimeError(f"no app is in front ({reason})")
        ax.AXUIElementSetMessagingTimeout(app, 1.0)
        if close_open_menu(ax, app):
            self._sleep(0.25)
        press_command(ax, app, path)

    def _close_open_menu(self) -> None:
        try:
            ax, _ = self._load_ax()
            app = focused_app(ax)[0]
            ax.AXUIElementSetMessagingTimeout(app, 0.3)
            if close_open_menu(ax, app):
                self._sleep(0.25)
        except Exception:
            pass  # Most apps have none open; the shortcut is checked by its effect anyway.

    def get_new_command(self) -> str | None:
        """The title of the menu command with the shortcut Cmd+N in the app in front, e.g. "New Document"."""
        ax, _ = self._load_ax()
        if ax is None:
            return None

        def _read(element: Any, attribute: str) -> Any:
            err, value = ax.AXUIElementCopyAttributeValue(element, attribute, None)
            return value if err == 0 else None

        def _find(menu: Any, depth: int) -> str | None:
            for item in _read(menu, "AXChildren") or []:
                if _read(item, "AXMenuItemCmdChar") == "N" and _read(item, "AXMenuItemCmdModifiers") == 0:
                    return str(_read(item, "AXTitle") or "") or None
                if depth < 2 and (found := next(filter(None, (_find(c, depth + 1) for c in _read(item, "AXChildren") or [])), None)):
                    return found
            return None

        try:
            app, _ = focused_app(ax)
            ax.AXUIElementSetMessagingTimeout(app, 0.3)
            for title in (_read(_read(app, "AXMenuBar"), "AXChildren") or [])[2:5]:  # File, or what comes near it.
                for menu in _read(title, "AXChildren") or []:
                    if found := _find(menu, 0):
                        return found
        except Exception:
            pass
        return None

    def get_focused_field(self) -> tuple[str, str] | None:
        """The role and description of the element that typing goes to; None if macOS does not say."""
        ax, _ = self._load_ax()
        if ax is None:
            return None
        try:
            err, element = ax.AXUIElementCopyAttributeValue(ax.AXUIElementCreateSystemWide(), "AXFocusedUIElement", None)
            if (err != 0 or element is None) and (app := focused_app(ax)[0]) is not None:
                err, element = ax.AXUIElementCopyAttributeValue(app, "AXFocusedUIElement", None)
            if err != 0 or element is None:
                return None
            values = {}
            for name in ("AXRole", "AXSubrole", "AXDescription", "AXTitle", "AXPlaceholderValue", "AXRoleDescription"):
                err, value = ax.AXUIElementCopyAttributeValue(element, name, None)
                values[name] = value if err == 0 and isinstance(value, str) else ""
            role = "AXSearchField" if values["AXSubrole"] == "AXSearchField" else values.pop("AXRole")
            return (role, " ".join(value for value in values.values() if value))
        except Exception:
            return None

    def get_window_title(self) -> str | None:
        """The title of the window in front; None if the app does not say."""
        ax, _ = self._load_ax()
        try:
            app = focused_app(ax)[0]
            ax.AXUIElementSetMessagingTimeout(app, 0.2)
            window = ax.AXUIElementCopyAttributeValue(app, "AXFocusedWindow", None)[1]
            title = ax.AXUIElementCopyAttributeValue(window, "AXTitle", None)[1]
            return title if isinstance(title, str) else None
        except Exception:
            return None

    def get_text_before_cursor(self) -> str:
        """The last characters before the cursor in a longer text; empty if there are none or the app does not say."""
        ax, _ = self._load_ax()
        try:
            app = focused_app(ax)[0]
            err, element = ax.AXUIElementCopyAttributeValue(app, "AXFocusedUIElement", None)
            if err != 0 or ax.AXUIElementCopyAttributeValue(element, "AXRole", None)[1] != "AXTextArea":
                return ""
            ok, (start, _length) = ax.AXValueGetValue(
                ax.AXUIElementCopyAttributeValue(element, "AXSelectedTextRange", None)[1], ax.kAXValueCFRangeType, None
            )
            text = ax.AXUIElementCopyAttributeValue(element, "AXValue", None)[1]
            return text[max(0, start - 20) : start] if ok and isinstance(text, str) else ""
        except Exception:
            return ""

    def get_work_point(self) -> tuple[float, float] | None:
        """Where typing goes, or else the middle of the window in front (normalized). None if unknown."""
        ax, _ = self._load_ax()
        if ax is None:
            return None

        def _read(element: Any, attribute: str) -> Any:
            err, value = ax.AXUIElementCopyAttributeValue(element, attribute, None)
            return value if err == 0 else None

        try:
            app, _ = focused_app(ax)
            if app is None or ax.AXUIElementGetPid(app, None)[1] == os.getpid():
                return None
            ax.AXUIElementSetMessagingTimeout(app, 0.2)
            bounds = self.get_display_bounds()
            field = _read(app, "AXFocusedUIElement")
            if field is not None and _read(field, "AXRole") not in ("AXTextField", "AXTextArea", "AXComboBox"):
                field = None
            for element in (field, _read(app, "AXFocusedWindow")):
                if element is None:
                    continue
                ok, position = ax.AXValueGetValue(_read(element, "AXPosition"), ax.kAXValueCGPointType, None)
                ok2, size = ax.AXValueGetValue(_read(element, "AXSize"), ax.kAXValueCGSizeType, None)
                x = (position.x + size.width / 2 - bounds.origin_x) / bounds.width * 1000
                y = (position.y + size.height / 2 - bounds.origin_y) / bounds.height * 1000
                if ok and ok2 and 0 <= x <= 1000 and 0 <= y <= 1000:
                    return (x, y)
        except Exception:
            pass
        return None

    def click(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
        clicks: int = 1,
    ) -> None:
        clicks = validate_clicks(clicks)
        q = self._q()
        pt = self._norm_to_point(x_norm, y_norm)
        down_type, up_type, _, btn_code = self._mouse_event_types(button)

        move_ev = q.CGEventCreateMouseEvent(None, q.kCGEventMouseMoved, pt, btn_code)
        self._post(move_ev)

        for count in range(1, clicks + 1):
            down_ev = q.CGEventCreateMouseEvent(None, down_type, pt, btn_code)
            up_ev = q.CGEventCreateMouseEvent(None, up_type, pt, btn_code)
            q.CGEventSetIntegerValueField(down_ev, q.kCGMouseEventClickState, count)
            q.CGEventSetIntegerValueField(up_ev, q.kCGMouseEventClickState, count)
            self._post(down_ev)
            self._sleep(0.015)
            self._post(up_ev)
            if count < clicks:
                self._sleep(0.03)

    def mouse_down(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
    ) -> None:
        q = self._q()
        pt = self._norm_to_point(x_norm, y_norm)
        down_type, _, _, btn_code = self._mouse_event_types(button)
        ev = q.CGEventCreateMouseEvent(None, down_type, pt, btn_code)
        self._post(ev)
        self._held_buttons.add(button)

    def mouse_up(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
    ) -> None:
        q = self._q()
        pt = self._norm_to_point(x_norm, y_norm)
        _, up_type, _, btn_code = self._mouse_event_types(button)
        ev = q.CGEventCreateMouseEvent(None, up_type, pt, btn_code)
        self._post(ev)
        self._held_buttons.discard(button)

    def drag(
        self,
        start_x_norm: float,
        start_y_norm: float,
        end_x_norm: float,
        end_y_norm: float,
        button: MouseButton = "left",
        on_step: Callable[[], None] | None = None,
        on_after_mouse_down: Callable[[], None] | None = None,
        on_before_mouse_up: Callable[[], None] | None = None,
    ) -> None:
        q = self._q()
        start_pt = self._norm_to_point(start_x_norm, start_y_norm)
        end_pt = self._norm_to_point(end_x_norm, end_y_norm)
        down_type, up_type, drag_type, btn_code = self._mouse_event_types(button)

        if on_step is not None:
            on_step()
        self._post(q.CGEventCreateMouseEvent(None, q.kCGEventMouseMoved, start_pt, btn_code))
        self._post(q.CGEventCreateMouseEvent(None, down_type, start_pt, btn_code))
        self._held_buttons.add(button)
        self._drag_start_pt = start_pt
        cur = start_pt
        drag_completed = False
        try:
            if on_after_mouse_down is not None:
                on_after_mouse_down()
            for step in range(1, self.drag_steps + 1):
                if on_step is not None:
                    on_step()
                t = step / float(self.drag_steps)
                cur = (
                    start_pt[0] + (end_pt[0] - start_pt[0]) * t,
                    start_pt[1] + (end_pt[1] - start_pt[1]) * t,
                )
                self._post(q.CGEventCreateMouseEvent(None, drag_type, cur, btn_code))
                self._sleep(self.drag_step_delay)
            if on_before_mouse_up is not None:
                on_before_mouse_up()
            drag_completed = True
        finally:
            if not drag_completed:
                # #1: Cancel aborted drag safely: Escape, drag back to start_pt, then release.
                try:
                    self.press_key("escape")
                except Exception:
                    pass
                try:
                    self._post(q.CGEventCreateMouseEvent(None, drag_type, start_pt, btn_code))
                    self._sleep(0.01)
                except Exception:
                    pass
                self._post(q.CGEventCreateMouseEvent(None, up_type, start_pt, btn_code))
            else:
                self._post(q.CGEventCreateMouseEvent(None, up_type, cur, btn_code))
            self._drag_start_pt = None
            self._held_buttons.discard(button)

    def _page_length(self, x_norm: float, y_norm: float, direction: ScrollDirection) -> int:
        """Most of what is visible there, so that the last lines stay in view and nothing is skipped."""
        try:
            ax, _ = self._load_ax()
            area = scroll_area(ax, self.get_display_bounds(), *self._norm_to_point(x_norm, y_norm)) if ax is not None else None
        except Exception:
            area = None
        return round(area[direction in ("up", "down")] * 0.8) if area else 500

    def scroll(
        self,
        x_norm: float,
        y_norm: float,
        direction: ScrollDirection,
        magnitude: int = 300,
    ) -> None:
        q = self._q()
        self.move_mouse(x_norm, y_norm)
        pixels = self._page_length(x_norm, y_norm, direction) if magnitude == SCROLL_PAGE else max(1, abs(int(magnitude)))
        dy = pixels if direction == "up" else (-pixels if direction == "down" else 0)
        dx = pixels if direction == "left" else (-pixels if direction == "right" else 0)
        ev = q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitPixel, 2, dy, dx)
        self._post(ev)

    def _post_key(self, keycode: int, is_down: bool, flags: int = 0) -> None:
        q = self._q()
        ev = q.CGEventCreateKeyboardEvent(None, keycode, is_down)
        if (mark := getattr(q, "kCGEventSourceUserData", None)) is not None:
            q.CGEventSetIntegerValueField(ev, mark, OWN_EVENT_MARK)  # So Seadive's own Esc Esc does not stop Seadive.
        if flags:
            q.CGEventSetFlags(ev, flags)
        self._post(ev)

    def type_text(
        self,
        text: str,
        press_enter: bool = False,
        before_chunk: Callable[[], None] | None = None,
    ) -> None:
        if "\t" in text and self._paste(text, before_chunk):
            if press_enter:
                self.press_key("enter")
            return
        q = self._q()
        # Some apps (e.g. Calculator) read only the first character of each key event. Longer or
        # non-ASCII text goes in blocks, which is faster and keeps combined characters whole.
        # So does a web address, which only a browser or another text field gets.
        block = 1 if len(text) <= 100 and text.isascii() and not text.startswith("https://") else 16
        lines = text.split("\n")
        for idx, segment in enumerate(lines):
            for chunk, utf16_units in chunk_utf16_text(segment, max_utf16_units=block):
                if before_chunk is not None:
                    before_chunk()
                down = q.CGEventCreateKeyboardEvent(None, 0, True)
                up = q.CGEventCreateKeyboardEvent(None, 0, False)
                q.CGEventKeyboardSetUnicodeString(down, utf16_units, chunk)
                q.CGEventKeyboardSetUnicodeString(up, utf16_units, chunk)
                self._post(down)
                self._post(up)
                if self.type_delay_sec > 0:
                    self._sleep(self.type_delay_sec)
            if idx < len(lines) - 1:
                if before_chunk is not None:
                    before_chunk()
                self.press_key("enter")
        if press_enter:
            if before_chunk is not None:
                before_chunk()
            self.press_key("enter")

    def _paste(self, text: str, before: Callable[[], None] | None) -> bool:
        """Paste a table, so that its cells land in the cells of any spreadsheet. The clipboard is put back."""
        try:
            import AppKit  # type: ignore[import-not-found]

            board = AppKit.NSPasteboard.generalPasteboard()
        except Exception:
            return False
        saved = []
        for item in board.pasteboardItems() or []:
            copy = AppKit.NSPasteboardItem.alloc().init()
            for kind in item.types():
                if (data := item.dataForType_(kind)) is not None:
                    copy.setData_forType_(data, kind)
            saved.append(copy)
        board.clearContents()
        entry = AppKit.NSPasteboardItem.alloc().init()
        entry.setString_forType_(text, AppKit.NSPasteboardTypeString)
        entry.setString_forType_("", "org.nspasteboard.TransientType")  # Clipboard managers skip it.
        try:
            if not board.writeObjects_([entry]):
                return False
            if before is not None:
                before()
            self.hotkey(["meta", "v"])
            self._sleep(0.8)  # The app reads the clipboard a moment later.
            if before is not None:
                before()
            self.press_key("up")  # Else the whole table stays selected, and the next command hits all of it.
        finally:
            board.clearContents()
            if saved:
                board.writeObjects_(saved)
        return True

    def press_key(self, key: str) -> None:
        keycode = resolve_macos_keycode(key)
        flags = self._modifier_flags(list(self._held_keys))
        self._post_key(keycode, True, flags=flags)
        self._sleep(0.015)
        self._post_key(keycode, False, flags=flags)

    def key_down(self, key: str) -> None:
        canonical = canonicalize_key(key)
        keycode = resolve_macos_keycode(canonical)
        self._held_keys.add(canonical)
        flags = self._modifier_flags(list(self._held_keys))
        self._post_key(keycode, True, flags=flags)

    def key_up(self, key: str) -> None:
        canonical = canonicalize_key(key)
        keycode = resolve_macos_keycode(canonical)
        self._held_keys.discard(canonical)
        flags = self._modifier_flags(list(self._held_keys))
        self._post_key(keycode, False, flags=flags)

    def get_app_names(self, pid: int) -> list[str]:
        """The translated name of a running app and the name of its file, e.g. "Calculator"."""
        try:
            import AppKit  # type: ignore[import-not-found]

            app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(int(pid))
            url = app.bundleURL() if app is not None else None
            names = [app.localizedName() if app is not None else None, Path(url.path()).stem if url else None]
        except Exception:
            return []
        return [str(name) for name in names if name]

    def open_target(self, target: str) -> None:
        """Open a web address in the default browser, or an installed app by name."""
        target = validate_open_target(target)
        is_url = target.lower().startswith(("http://", "https://"))
        proc = self._run(
            ["/usr/bin/open", target] if is_url else ["/usr/bin/open", "-a", target],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError("macOS could not open the website" if is_url else f"There is no app named {target!r} on this Mac")

    def screen_unusable(self) -> str | None:
        """Why nobody can work on the screen now, or None."""
        import Quartz

        session = Quartz.CGSessionCopyCurrentDictionary()
        if session is not None and session.get("CGSSessionScreenIsLocked"):
            return "Your Mac is locked. Unlock it and ask me again."
        if Quartz.CGDisplayIsAsleep(Quartz.CGMainDisplayID()):
            return "The screen of your Mac is off. Wake it and ask me again."
        return None

    def get_running_apps(self) -> list[str]:
        return running_apps.running_apps()

    def quit_app(self, name: str) -> None:
        running_apps.quit_app(name)

    def hide_app(self, name: str) -> None:
        running_apps.hide_app(name)

    def minimize_app(self, name: str) -> None:
        ax, reason = self._load_ax()
        if ax is None:
            raise RuntimeError(f"macOS does not let Seadive minimize windows ({reason})")
        running_apps.minimize_app(ax, name)

    def hotkey(self, keys: Sequence[str]) -> None:
        canonical_keys = [canonicalize_key(k) for k in keys if k.strip()]
        if not canonical_keys:
            raise ValueError("hotkey requires at least one key")

        self._close_open_menu()
        modifiers = [k for k in canonical_keys if k in MODIFIER_KEYS]
        non_modifiers = [k for k in canonical_keys if k not in MODIFIER_KEYS]
        flags = self._modifier_flags(modifiers)

        pressed_mods: list[str] = []
        try:
            for mod in modifiers:
                self._post_key(resolve_macos_keycode(mod), True, flags=self._modifier_flags(pressed_mods + [mod]))
                pressed_mods.append(mod)
                self._held_keys.add(mod)
                self._sleep(0.01)

            for key in non_modifiers:
                kc = resolve_macos_keycode(key)
                self._post_key(kc, True, flags=flags)
                self._sleep(0.015)
                self._post_key(kc, False, flags=flags)
        finally:
            for mod in reversed(pressed_mods):
                self._held_keys.discard(mod)
                remaining_flags = self._modifier_flags(list(self._held_keys))
                self._post_key(resolve_macos_keycode(mod), False, flags=remaining_flags)

    def release_all(self) -> None:
        for key in list(self._held_keys):
            try:
                self._post_key(resolve_macos_keycode(key), False, flags=0)
            finally:
                self._held_keys.discard(key)

        if self._held_buttons:
            drag_start = self._drag_start_pt
            pos = drag_start if drag_start is not None else (self.get_cursor_position() or (0.0, 0.0))
            q = self._q()
            if drag_start is not None:
                try:
                    self.press_key("escape")
                except Exception:
                    pass
            for btn in list(self._held_buttons):
                try:
                    _, up_type, drag_type, btn_code = self._mouse_event_types(btn)
                    if drag_start is not None:
                        try:
                            self._post(q.CGEventCreateMouseEvent(None, drag_type, drag_start, btn_code))
                        except Exception:
                            pass
                    self._post(q.CGEventCreateMouseEvent(None, up_type, pos, btn_code))
                finally:
                    self._held_buttons.discard(btn)
            self._drag_start_pt = None

    def get_cursor_position(self) -> tuple[float, float] | None:
        try:
            q = self._q()
            ev = q.CGEventCreate(None)
            loc = q.CGEventGetLocation(ev)
            return (float(loc.x), float(loc.y))
        except Exception:
            return None
