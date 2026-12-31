"""Deterministic SafetyGate sitting outside the LLM to guard all computer actions."""

from __future__ import annotations

import errno
import io
import json
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageChops, ImageDraw

from hai.paths import data_dir
from hai.driver.base import (
    MAX_WAIT_SECONDS,
    Action,
    ComputerDriver,
    ScreenFrame,
    canonicalize_key,
    clamp_norm,
    escape_control_chars,
    format_text_for_prompt,
    norm_to_logical,
    sanitize_intent_for_prompt,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import termios
except ImportError:  # pragma: no cover - Windows fallback
    termios = None  # type: ignore[assignment]

SafetyMode = Literal["dry-run", "confirm", "supervised-auto", "super-access"]
ConfirmBackend = Literal["macos-dialog", "terminal", "tty", "deny"]

# Only non-mutating observation and passive cursor/scroll actions auto-run in supervised-auto.
AUTO_ALLOWED_KINDS: frozenset[str] = frozenset(
    {"screenshot", "wait", "move_mouse", "scroll"}
)

# Passive observation/wait actions that must NOT count toward stuck-loop detection.
STUCK_EXCLUDED_KINDS: frozenset[str] = frozenset({"screenshot", "wait", "move_mouse"})

# Keyboard-mutating actions protected by the approval-terminal & Accessibility focus guard.
KEYBOARD_ACTION_KINDS: frozenset[str] = frozenset(
    {"type_text", "press_key", "hotkey", "menu"}
)

# All actions whose frontmost app PID is pinned across approval (keys + mouse clicks/drags/scrolls).
TARGET_PINNED_ACTION_KINDS: frozenset[str] = KEYBOARD_ACTION_KINDS | frozenset(
    {"click", "drag", "scroll"}
)

# macOS system UI agents that never become AXFocusedApplication when clicked/dragged (Item 4).
NON_ACTIVATING_SYSTEM_APPS: frozenset[str] = frozenset(
    {
        "dock",
        "systemuiserver",
        "controlcenter",
        "control center",
        "notificationcenter",
        "notification center",
        "windowmanager",
    }
)

_CONFIRM_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, threading.Lock] = {}
_ACTIVE_DIALOG_LOCK = threading.Lock()
_ACTIVE_DIALOG_PROCS: set[subprocess.Popen[Any]] = set()
_THREAD_LOCAL = threading.local()


def current_confirmation_context() -> dict[str, Any]:
    """Return read-only metadata for the active confirmation call on this thread."""
    ctx = getattr(_THREAD_LOCAL, "confirm_context", None)
    return dict(ctx) if isinstance(ctx, dict) else {}

_APPLESCRIPT_CONFIRM = """
on run argv
    set msg to item 1 of argv
    try
        set res to display dialog msg with title "Seadive Approval Required" buttons {"Deny", "Approve"} default button "Deny" cancel button "Deny" with icon caution
        if button returned of res is "Approve" then
            return "APPROVED"
        end if
    end try
    return "DENIED"
end run
"""

DEFAULT_DESTRUCTIVE_HOTKEYS: tuple[frozenset[str], ...] = (
    frozenset({"meta", "q"}),
    frozenset({"meta", "w"}),
    frozenset({"meta", "backspace"}),
    frozenset({"meta", "delete"}),
    frozenset({"meta", "shift", "backspace"}),
    frozenset({"meta", "alt", "escape"}),
    frozenset({"ctrl", "alt", "delete"}),
    frozenset({"ctrl", "c"}),
    frozenset({"ctrl", "d"}),
)

_SENSITIVE_TEXT_PATTERN = re.compile(
    r"(\bsudo\b"
    r"|\brm\s+-[a-z]*[rf]"
    r"|\bfind\b[^\n]*\s-(delete|exec|execdir)\b"
    r"|\bmkfs\b|\bdd\s+if=|\bshutdown\b|\breboot\b|\bkillall\b|\bkill\s+-9\b"
    r"|\b(curl|wget)\b"
    r"|\b(sh|bash|zsh|python3?|perl|ruby|osascript)\s+-[ce]\b"
    r"|\bchmod\b|\bchown\b|\beval\b"
    r"|[;|&`]\s*\S"
    r"|\$\()",
    re.IGNORECASE,
)

_DESTRUCTIVE_INTENT_PATTERN = re.compile(
    r"\b(delete|remove|erase|format|uninstall|purchase|buy|pay|checkout|send\s+email|"
    r"transfer|password|credential|terminal|sudo|quit|close|kill)\b",
    re.IGNORECASE,
)


class SafetyAbortError(RuntimeError):
    """Raised when a hard safety boundary (kill switch, cap, focus loss, or stuck loop) halts execution."""


class FocusChangedError(SafetyAbortError):
    """Raised mid-input when window focus shifts away from the approved target app or to the terminal."""


class CancelToken:
    """Thread-safe cancellation token that runs registered cleanup callbacks (e.g. kill osascript)."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def register(self, callback: Callable[[], None]) -> None:
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._callbacks.append(callback)
        if run_now:
            try:
                callback()
            except Exception:
                pass

    def cancel(self) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass


def terminate_active_dialogs() -> None:
    """Terminate all active approval dialog subprocesses (e.g. on SIGTERM/SIGHUP/SIGINT)."""
    with _ACTIVE_DIALOG_LOCK:
        procs = list(_ACTIVE_DIALOG_PROCS)
    for proc in procs:
        try:
            proc.terminate()
        except Exception:
            pass
    for proc in procs:
        try:
            proc.wait(timeout=0.2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


@dataclass(frozen=True)
class SafetyDecision:
    """Outcome of evaluating an Action through SafetyGate."""

    allowed: bool
    dry_run: bool
    reason: str
    annotated_path: Path | None = None
    target_pid: int | None = None
    target_app_name: str | None = None
    require_non_terminal: bool = False
    drag_target_pid: int | None = None
    drag_target_app_name: str | None = None
    drag_end_pid: int | None = None
    drag_end_app_name: str | None = None
    point_check: tuple[float, float, int | None] | None = None
    drag_end_check: tuple[float, float, int | None] | None = None


@dataclass
class SafetyPolicy:
    """Configurable guardrails enforced outside the LLM."""

    mode: SafetyMode = "confirm"
    max_steps: int | None = 25
    max_wall_time_sec: float | None = 300.0
    max_wait_sec: float = MAX_WAIT_SECONDS
    stuck_threshold: int = 3
    max_identical_changing_repeats: int = 8
    max_identical_typing_repeats: int = 20
    max_consecutive_refusals: int = 3
    frame_diff_pixel_delta: int = 8
    frame_diff_min_changed_pixels: int = 5
    frame_diff_ignore_top_ratio: float = 0.035
    frame_diff_ignore_top_min_px: int = 28
    frame_diff_localized_max_width: int = 6
    frame_diff_localized_max_height: int = 32
    frame_diff_spinner_max_size: int = 48
    frame_diff_aba_max_size: int = 64
    refocus_wait_sec: float = 0.0
    refocus_poll_sec: float = 0.1
    drag_focus_settle_sec: float = 0.5
    startup_focus_wait_sec: float = 0.0
    lock_wait_sec: float = 0.0
    enable_failsafe_corner: bool = True
    failsafe_corner_px: float = 2.0
    destructive_hotkeys: tuple[frozenset[str], ...] = DEFAULT_DESTRUCTIVE_HOTKEYS
    audit_dir: Path | None = None
    async_audit: bool = False
    lock_path: Path | None = None
    protected_pids: frozenset[int] = field(default_factory=frozenset)


def default_action_lock_path() -> Path:
    """Return the single per-user lock path shared across all `hai mcp` and `hai run` processes."""
    home_dir = data_dir()
    try:
        if not home_dir.is_symlink():
            if not home_dir.exists():
                home_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            if home_dir.is_dir() and os.access(home_dir, os.W_OK):
                return home_dir / "action.lock"
    except OSError:
        pass
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(tempfile.gettempdir()) / f"hai-{uid}" / "action.lock"


def _get_process_lock_for_path(path: Path) -> threading.Lock:
    key = path.resolve(strict=False)
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[key] = lock
        return lock


class SystemActionLock:
    """Cross-process + cross-thread inode-verified `flock` shared by `hai run` and `hai mcp`."""

    def __init__(self, lock_path: Path | None = None) -> None:
        self.path = lock_path if lock_path is not None else default_action_lock_path()
        self._thread_lock = _get_process_lock_for_path(self.path)
        self._state_lock = threading.Lock()
        self._fd: int | None = None

    def try_acquire(self) -> bool:
        """Attempt to acquire exclusive inode-verified lock immediately; return False if busy."""
        if not self._thread_lock.acquire(blocking=False):
            return False

        for _attempt in range(2):
            fd: int | None = None
            try:
                _ensure_safe_dir(self.path.parent)
                if self.path.is_symlink():
                    raise SafetyAbortError(f"Refusing to use symlinked lock file: {self.path}")
                flags = os.O_CREAT | os.O_RDWR | _O_NOFOLLOW
                fd = os.open(self.path, flags, 0o600)
                try:
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
                if fcntl is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError as exc:
                        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                            os.close(fd)
                            self._thread_lock.release()
                            return False
                        raise
                # Verify locked FD still matches the live inode at self.path (handles delete/recreate race).
                st_fd = os.fstat(fd)
                try:
                    st_path = os.lstat(self.path)
                except FileNotFoundError:
                    os.close(fd)
                    continue
                if st_fd.st_ino != st_path.st_ino or st_fd.st_dev != st_path.st_dev:
                    os.close(fd)
                    continue
                with self._state_lock:
                    self._fd = fd
                return True
            except SafetyAbortError:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                self._thread_lock.release()
                raise
            except OSError as exc:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                self._thread_lock.release()
                raise SafetyAbortError(f"Failed to acquire action lock {self.path}: {exc}") from exc
            except Exception:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                self._thread_lock.release()
                raise

        self._thread_lock.release()
        raise SafetyAbortError(
            f"Action lock file {self.path} was repeatedly unlinked or replaced while acquiring"
        )

    def acquire_with_wait(
        self,
        timeout_sec: float,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        poll_sec: float = 0.1,
        abort_check: Callable[[], None] | None = None,
        on_wait: Callable[[], None] | None = None,
    ) -> bool:
        """Acquire lock immediately, or poll up to `timeout_sec` without burning LLM calls."""
        if self.try_acquire():
            return True
        if timeout_sec <= 0.0:
            return False
        deadline = clock_fn() + timeout_sec
        notified = False
        while True:
            if abort_check is not None:
                abort_check()
            now = clock_fn()
            if now >= deadline:
                return False
            if not notified:
                notified = True
                if on_wait is not None:
                    on_wait()
            step = min(max(0.01, poll_sec), max(0.0, deadline - now))
            sleep_fn(step)
            if self.try_acquire():
                return True

    def verify_still_held(self) -> bool:
        """Return True iff our locked FD is still linked at `self.path` (catches rm action.lock)."""
        with self._state_lock:
            fd = self._fd
        if fd is None:
            return False
        try:
            st_fd = os.fstat(fd)
            if st_fd.st_nlink <= 0:
                return False
            st_path = os.lstat(self.path)
            return st_fd.st_ino == st_path.st_ino and st_fd.st_dev == st_path.st_dev
        except OSError:
            return False

    def release(self) -> None:
        """Release the cross-process `flock` and in-process thread lock."""
        with self._state_lock:
            fd = self._fd
            self._fd = None
        try:
            if fd is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        finally:
            try:
                self._thread_lock.release()
            except RuntimeError:
                pass


def generate_confirm_code(length: int = 4) -> str:
    """Generate a random uppercase confirmation code so pre-typed 'y' can never approve."""
    return "".join(secrets.choice(_CONFIRM_CODE_ALPHABET) for _ in range(max(4, length)))


def flush_terminal_input(fd: int | None = None) -> bool:
    """Discard any unread/injected bytes queued on the terminal input buffer via termios.tcflush."""
    if termios is None:
        return False
    try:
        target_fd = fd if fd is not None else sys.stdin.fileno()
        termios.tcflush(target_fd, termios.TCIFLUSH)
        return True
    except Exception:
        return False


def compute_dhash(image_bytes: bytes, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) using Pillow."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img.draft("L", (hash_size * 4, hash_size * 4))
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        get_data = getattr(gray, "get_flattened_data", gray.getdata)
        pixels = list(get_data())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits <<= 1
            if pixels[row_start + col] > pixels[row_start + col + 1]:
                bits |= 1
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Return bit-level Hamming distance between two integer perceptual hashes."""
    return (a ^ b).bit_count()


def count_changed_pixels(
    img_a: Image.Image,
    img_b: Image.Image,
    *,
    pixel_delta: int = 15,
) -> int:
    """Count grayscale pixels differing by more than `pixel_delta` between two frames."""
    if img_a.size != img_b.size:
        img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
    diff = ImageChops.difference(img_a, img_b)
    hist = diff.histogram()
    start = max(1, min(255, int(pixel_delta) + 1))
    return int(sum(hist[start:]))


def _crop_menu_bar(
    img: Image.Image,
    *,
    ignore_top_ratio: float = 0.035,
    ignore_top_min_px: int = 28,
) -> Image.Image:
    w, h = img.size
    top_crop = min(h // 4, max(ignore_top_min_px, int(h * ignore_top_ratio))) if h > 200 else 0
    if top_crop > 0:
        return img.crop((0, top_crop, w, h))
    return img


def _diff_mask_and_count(
    img_a: Image.Image,
    img_b: Image.Image,
    *,
    pixel_delta: int = 15,
    ignore_top_ratio: float = 0.035,
    ignore_top_min_px: int = 28,
) -> tuple[int, Image.Image | None, Image.Image | None]:
    """Return (changed_pixel_count, binary_diff_mask, raw_diff) ignoring the top menu bar."""
    if img_a.size != img_b.size:
        img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
    a_body = _crop_menu_bar(
        img_a,
        ignore_top_ratio=ignore_top_ratio,
        ignore_top_min_px=ignore_top_min_px,
    )
    b_body = _crop_menu_bar(
        img_b,
        ignore_top_ratio=ignore_top_ratio,
        ignore_top_min_px=ignore_top_min_px,
    )
    diff = ImageChops.difference(a_body, b_body)
    start = max(1, min(255, int(pixel_delta) + 1))
    changed = int(sum(diff.histogram()[start:]))
    if changed == 0:
        return (0, None, None)
    mask = diff.point(lambda p: 255 if p > pixel_delta else 0)
    return (changed, mask, diff)


def _is_caret_cluster(
    raw_diff: Image.Image,
    box: tuple[int, int, int, int],
    *,
    localized_max_width: int = 6,
    localized_max_height: int = 32,
    core_max_width: int = 4,
) -> bool:
    """Return True if a diff cluster is a tall narrow vertical text caret (not a small/faint digit)."""
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    if bh > localized_max_height or bh < 10 or bw > max(12, localized_max_width):
        return False
    crop = raw_diff.crop(box)
    hist = crop.histogram()
    peak = max((i for i, c in enumerate(hist) if c > 0), default=0)
    if peak == 0:
        return True
    # Relative half-peak threshold handles both high-contrast JPEG-ringed carets AND faint grey digits.
    core_thresh = max(12, peak // 2)
    core_box = crop.point(lambda p: 255 if p >= core_thresh else 0).getbbox()
    if core_box is None:
        return False
    cbw = core_box[2] - core_box[0]
    cbh = core_box[3] - core_box[1]
    return cbw <= core_max_width and cbh >= 10 and cbh >= 2.5 * cbw


def _find_diff_clusters(
    mask: Image.Image,
    *,
    tile_size: int = 8,
) -> list[tuple[tuple[int, int, int, int], int]]:
    """Find 8-connected regions of changed pixels and return [(exact_bbox, pixel_count), ...]."""
    w, h = mask.size
    gw = max(1, (w + tile_size - 1) // tile_size)
    gh = max(1, (h + tile_size - 1) // tile_size)
    padded_w = gw * tile_size
    padded_h = gh * tile_size
    if padded_w != w or padded_h != h:
        padded = Image.new("L", (padded_w, padded_h), 0)
        padded.paste(mask, (0, 0))
    else:
        padded = mask
    grid_img = padded.resize((gw, gh), Image.Resampling.BOX)
    get_data = getattr(grid_img, "get_flattened_data", grid_img.getdata)
    grid = list(get_data())

    visited = bytearray(gw * gh)
    clusters: list[tuple[tuple[int, int, int, int], int]] = []
    for idx, val in enumerate(grid):
        if val == 0 or visited[idx]:
            continue
        stack = [idx]
        visited[idx] = 1
        min_gx = max_gx = idx % gw
        min_gy = max_gy = idx // gw
        while stack:
            cur = stack.pop()
            cx = cur % gw
            cy = cur // gw
            if cx < min_gx:
                min_gx = cx
            if cx > max_gx:
                max_gx = cx
            if cy < min_gy:
                min_gy = cy
            if cy > max_gy:
                max_gy = cy
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= gh:
                    continue
                row_off = ny * gw
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = cx + dx
                    if 0 <= nx < gw:
                        nidx = row_off + nx
                        if grid[nidx] != 0 and not visited[nidx]:
                            visited[nidx] = 1
                            stack.append(nidx)

        x0 = min_gx * tile_size
        y0 = min_gy * tile_size
        x1 = min(w, (max_gx + 1) * tile_size)
        y1 = min(h, (max_gy + 1) * tile_size)
        crop = mask.crop((x0, y0, x1, y1))
        rel_box = crop.getbbox()
        if rel_box is None:
            continue
        exact_box = (x0 + rel_box[0], y0 + rel_box[1], x0 + rel_box[2], y0 + rel_box[3])
        px_count = int(crop.histogram()[255])
        clusters.append((exact_box, px_count))
    return clusters


def is_meaningful_frame_change(
    img_a: Image.Image,
    img_b: Image.Image,
    *,
    pixel_delta: int = 15,
    min_changed_pixels: int = 18,
    ignore_top_ratio: float = 0.035,
    ignore_top_min_px: int = 28,
    localized_max_width: int = 6,
    localized_max_height: int = 32,
) -> bool:
    """Return True if two grayscale frames differ beyond localized caret/menu-bar clock noise."""
    changed, mask, raw_diff = _diff_mask_and_count(
        img_a,
        img_b,
        pixel_delta=pixel_delta,
        ignore_top_ratio=ignore_top_ratio,
        ignore_top_min_px=ignore_top_min_px,
    )
    if changed <= min_changed_pixels or mask is None or raw_diff is None:
        return False
    for box, count in _find_diff_clusters(mask):
        if count <= min_changed_pixels:
            continue
        if _is_caret_cluster(
            raw_diff,
            box,
            localized_max_width=localized_max_width,
            localized_max_height=localized_max_height,
        ):
            continue
        return True
    return False


def _ensure_safe_dir(path: Path) -> None:
    """Create directory if missing (mode 0700); never chmod existing dirs and reject symlinks."""
    try:
        if path.is_symlink():
            raise SafetyAbortError(f"Refusing to use symlinked directory: {path}")
        if path.exists():
            if not path.is_dir():
                raise SafetyAbortError(f"Audit path exists and is not a directory: {path}")
            return
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
    except OSError as exc:
        raise SafetyAbortError(f"Failed to prepare directory {path}: {exc}") from exc


def write_private_bytes(path: Path, data: bytes) -> None:
    """Atomically create/overwrite a regular file (mode 0600, refusing symlinks via O_NOFOLLOW)."""
    if path.is_symlink():
        raise SafetyAbortError(f"Refusing to write through symlink: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _O_NOFOLLOW
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise SafetyAbortError(f"Failed to open private file {path}: {exc}") from exc
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    except OSError as exc:
        try:
            os.close(fd)
        except OSError:
            pass
        raise SafetyAbortError(f"Failed to write private file {path}: {exc}") from exc
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _append_private_line(path: Path, line: str) -> None:
    """Create (mode 0600) or append to a regular owner-only file (refusing symlinks via O_NOFOLLOW)."""
    if path.is_symlink():
        raise SafetyAbortError(f"Refusing to append through symlink: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_NOFOLLOW
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise SafetyAbortError(f"Failed to open audit file {path}: {exc}") from exc
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError as exc:
        try:
            os.close(fd)
        except OSError:
            pass
        raise SafetyAbortError(f"Failed to write audit file {path}: {exc}") from exc
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def annotate_action_frame(image_bytes: bytes, action: Action) -> bytes:
    """Render target crosshair / drag arrow and REDACTED action label onto a frame copy."""
    with Image.open(io.BytesIO(image_bytes)) as src:
        img = src.convert("RGB")

    draw = ImageDraw.Draw(img)
    w, h = img.size

    def _px(nx: float, ny: float) -> tuple[int, int]:
        return (
            int(round((clamp_norm(nx) / 1000.0) * (w - 1))),
            int(round((clamp_norm(ny) / 1000.0) * (h - 1))),
        )

    if action.x is not None and action.y is not None:
        px, py = _px(action.x, action.y)
        r = max(10, min(w, h) // 50)
        color = (235, 52, 52) if action.kind != "drag" else (46, 204, 113)
        draw.ellipse([px - r, py - r, px + r, py + r], outline=color, width=3)
        draw.line([px - r - 8, py, px + r + 8, py], fill=color, width=2)
        draw.line([px, py - r - 8, px, py + r + 8], fill=color, width=2)

        if action.kind == "drag" and action.end_x is not None and action.end_y is not None:
            ex, ey = _px(action.end_x, action.end_y)
            draw.line([px, py, ex, ey], fill=(241, 196, 15), width=3)
            draw.ellipse([ex - r, ey - r, ex + r, ey + r], outline=(235, 52, 52), width=3)

    banner_h = 28
    draw.rectangle([0, h - banner_h, w, h], fill=(15, 18, 24))
    draw.text((10, h - banner_h + 7), action.banner_label(140), fill=(245, 245, 250))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def format_approval_prompt(
    action: Action,
    reason: str,
    *,
    confirm_code: str | None = None,
    target_app: tuple[int | None, str | None] | None = None,
) -> str:
    """Format an approval prompt with trusted metadata FIRST and untrusted `Model says:` LAST (N4)."""
    safe_reason = sanitize_intent_for_prompt(reason, max_chars=420)
    lines = [f"\n[Seadive CONFIRM] ({safe_reason})"]
    if target_app is not None and (target_app[0] is not None or target_app[1]):
        t_pid, t_name = target_app
        safe_name = sanitize_intent_for_prompt(t_name or "unknown", max_chars=80)
        label = "Target app" if action.kind in KEYBOARD_ACTION_KINDS else "Frontmost app"
        lines.append(f"  {label}: {safe_name} (pid={t_pid})")
    lines.append(f"  Action: {action.detail_summary()}")
    if action.kind == "type_text":
        full_text = action.text or ""
        safe_text = format_text_for_prompt(full_text)
        lines.append(f"  Full text ({len(full_text)} chars): '{safe_text}'")
        if "\n" in full_text or "\r" in full_text:
            lines.append("  WARNING: text contains embedded newline/carriage-return characters.")
    if action.intent.strip():
        safe_intent = sanitize_intent_for_prompt(action.intent)
        lines.append(f"  Model says: {safe_intent}")
    if confirm_code is not None:
        lines.append(f"  Type code {confirm_code} to approve (anything else denies): ")
    else:
        lines.append("  Approve? ")
    return "\n".join(lines)


def _run_cancellable_dialog_process(
    cmd: list[str],
    *,
    timeout_sec: float = 120.0,
) -> tuple[int, str]:
    """Run an approval dialog subprocess with ONE communicate() call so approvals are never lost (#5)."""
    cancel_token: CancelToken | None = getattr(_THREAD_LOCAL, "cancel_token", None)
    if cancel_token is not None and cancel_token.is_cancelled:
        return (-1, "")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    with _ACTIVE_DIALOG_LOCK:
        _ACTIVE_DIALOG_PROCS.add(proc)

    def _terminate_then_kill() -> None:
        try:
            proc.terminate()
        except Exception:
            pass

        def _escalate() -> None:
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
            except Exception:
                pass

        threading.Thread(target=_escalate, daemon=True).start()

    if cancel_token is not None:
        cancel_token.register(_terminate_then_kill)

    try:
        try:
            stdout, _ = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
            except Exception:
                pass
            try:
                proc.communicate(timeout=0.5)
            except Exception:
                pass
            return (-1, "")
        if cancel_token is not None and cancel_token.is_cancelled:
            return (-1, "")
        return (proc.returncode, stdout)
    finally:
        # Minor Ctrl+C: If KeyboardInterrupt or any BaseException unwinds communicate(),
        # terminate the dialog subprocess BEFORE removing it from _ACTIVE_DIALOG_PROCS.
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=0.3)
                except Exception:
                    pass
            except Exception:
                pass
        with _ACTIVE_DIALOG_LOCK:
            _ACTIVE_DIALOG_PROCS.discard(proc)


def make_confirm_fn(
    backend: ConfirmBackend = "terminal",
    *,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    osascript_cmd: Sequence[str] | None = None,
    code_fn: Callable[[], str] = generate_confirm_code,
    flush_fn: Callable[[int | None], bool] = flush_terminal_input,
    input_fn: Callable[[str], str] | None = None,
) -> Callable[[Action, str], bool]:
    """Build a hardened approval callback (`macos-dialog`, `terminal`, `tty`, or `deny`)."""
    if backend == "deny":

        def _deny(action: Action, reason: str) -> bool:
            del action, reason
            return False

        return _deny

    if backend == "macos-dialog":

        def _macos_dialog(action: Action, reason: str) -> bool:
            if sys.platform != "darwin" and subprocess_runner is None and osascript_cmd is None:
                return False
            message = format_approval_prompt(action, reason, confirm_code=None).strip()
            base_cmd = (
                list(osascript_cmd)
                if osascript_cmd is not None
                else ["/usr/bin/osascript", "-e", _APPLESCRIPT_CONFIRM, "--"]
            )
            full_cmd = [*base_cmd, message]
            if subprocess_runner is not None:
                try:
                    proc = subprocess_runner(
                        full_cmd,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                except Exception:
                    return False
                return proc.returncode == 0 and proc.stdout.strip() == "APPROVED"

            try:
                rc, stdout = _run_cancellable_dialog_process(full_cmd, timeout_sec=120.0)
            except Exception:
                return False
            return rc == 0 and stdout.strip() == "APPROVED"

        return _macos_dialog

    if backend == "terminal":

        def _terminal_prompt(action: Action, reason: str) -> bool:
            code = code_fn().strip().upper()
            flush_fn(None)
            prompt = format_approval_prompt(action, reason, confirm_code=code)
            reader = input_fn or input
            try:
                answer = reader(prompt).strip().upper()
            except EOFError:
                return False
            return bool(code) and answer == code

        return _terminal_prompt

    if backend == "tty":

        def _tty_prompt(action: Action, reason: str) -> bool:
            code = code_fn().strip().upper()
            prompt = format_approval_prompt(action, reason, confirm_code=code)
            try:
                with open("/dev/tty", "r+", encoding="utf-8") as tty:
                    flush_fn(tty.fileno())
                    tty.write(prompt)
                    tty.flush()
                    answer = tty.readline().strip().upper()
            except OSError:
                return False
            return bool(code) and answer == code

        return _tty_prompt

    raise ValueError(f"Unsupported confirm backend: {backend!r}")


def _default_confirm_prompt(action: Action, reason: str) -> bool:
    """Default terminal confirmation prompt: flushes stdin and requires a random code."""
    return make_confirm_fn("terminal")(action, reason)


def _is_typing_action(action: Action) -> bool:
    if action.kind == "type_text":
        return True
    if action.kind == "press_key" and action.key:
        canon = canonicalize_key(action.key)
        return len(action.key) == 1 or len(canon) == 1 or canon in ("space", "backspace")
    return False


def _coords_close(a: float | None, b: float | None, tol: float = 40.0) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def _actions_are_similar(
    prev_actions: Sequence[Action] | None,
    curr_actions: Sequence[Action],
    *,
    coord_tolerance: float = 40.0,
) -> bool:
    """Return True if two mutating action batches are repeated or nearly identical (Item 3)."""
    if not prev_actions or len(prev_actions) != len(curr_actions):
        return False
    for a, b in zip(prev_actions, curr_actions):
        if (
            a.kind != b.kind
            or a.button != b.button
            or a.clicks != b.clicks
            or a.direction != b.direction
            or a.text != b.text
            or a.press_enter != b.press_enter
            or (canonicalize_key(a.key) if a.key else None)
            != (canonicalize_key(b.key) if b.key else None)
            or tuple(canonicalize_key(k) for k in a.keys)
            != tuple(canonicalize_key(k) for k in b.keys)
        ):
            return False
        if not (
            _coords_close(a.x, b.x, coord_tolerance)
            and _coords_close(a.y, b.y, coord_tolerance)
            and _coords_close(a.end_x, b.end_x, coord_tolerance)
            and _coords_close(a.end_y, b.end_y, coord_tolerance)
        ):
            return False
    return True


def _is_non_activating_system_app(app_name: str | None) -> bool:
    """Return True for macOS system UI agents (e.g. Dock) that never take AXFocusedApplication."""
    if not app_name:
        return False
    return app_name.strip().lower() in NON_ACTIVATING_SYSTEM_APPS


def _driver_frontmost_app(driver: ComputerDriver | None) -> tuple[int | None, str | None]:
    if driver is None:
        return (None, None)
    fn = getattr(driver, "get_frontmost_app", None)
    if not callable(fn):
        return (None, None)
    try:
        pid, name = fn()
        return (int(pid) if pid is not None else None, str(name) if name else None)
    except Exception:
        return (None, None)


def _driver_app_at_norm_point(
    driver: ComputerDriver | None,
    x_norm: float | None,
    y_norm: float | None,
) -> tuple[int | None, str | None]:
    """Query the driver for the app owning the UI element under normalized (x_norm, y_norm)."""
    if driver is None or x_norm is None or y_norm is None:
        return (None, None)
    fn = getattr(driver, "get_app_at_norm_point", None)
    if not callable(fn):
        return (None, None)
    try:
        pid, name = fn(float(x_norm), float(y_norm))
        return (int(pid) if pid is not None else None, str(name) if name else None)
    except Exception:
        return (None, None)


def _driver_all_display_origins(driver: ComputerDriver | None) -> list[tuple[float, float]]:
    """Return top-left (origin_x, origin_y) for ALL connected displays (for R3 kill switch)."""
    if driver is None:
        return [(0.0, 0.0)]
    all_fn = getattr(driver, "get_all_display_bounds", None)
    if callable(all_fn):
        try:
            bounds_list = all_fn()
            origins = [(float(b.origin_x), float(b.origin_y)) for b in bounds_list]
            if origins:
                return origins
        except Exception:
            pass
    one_fn = getattr(driver, "get_display_bounds", None)
    if callable(one_fn):
        try:
            b = one_fn()
            return [(float(b.origin_x), float(b.origin_y))]
        except Exception:
            pass
    return [(0.0, 0.0)]


def _segment_intersects_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    box_x0: float,
    box_y0: float,
    box_x1: float,
    box_y1: float,
) -> bool:
    """Exact slab intersection test between a 2D line segment and an axis-aligned box."""
    t_min = 0.0
    t_max = 1.0
    for p0, p1, lo, hi in ((x0, x1, box_x0, box_x1), (y0, y1, box_y0, box_y1)):
        d = p1 - p0
        if abs(d) < 1e-12:
            if p0 < lo or p0 > hi:
                return False
        else:
            t1 = (lo - p0) / d
            t2 = (hi - p0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


@dataclass
class SafetyGate:
    """Enforces mode policies, focus pinning, kill switch, caps, stuck detection, and 0600 logs."""

    policy: SafetyPolicy = field(default_factory=SafetyPolicy)
    confirm_fn: Callable[[Action, str], bool] = _default_confirm_prompt
    clock_fn: Callable[[], float] = time.monotonic
    sleep_fn: Callable[[float], None] = time.sleep
    is_approval_terminal_frontmost_fn: Callable[[], bool] | None = None
    _started_at: float | None = None
    _paused_sec: float = 0.0
    _confirm_prompts: int = 0
    _steps: int = 0
    _last_gray_frame: Image.Image | None = None
    _prev2_gray_frame: Image.Image | None = None
    _unchanged_streak: int = 0
    _last_mutating_actions: tuple[Action, ...] | None = None
    _repeated_action_streak: int = 0
    _unchanged_repeat_streak: int = 0
    _failsafe_tripped: bool = False
    _failsafe_reason: str | None = None
    _held_keys: set[str] = field(default_factory=set)
    _typed_buffer: str = ""
    _audit_log_path: Path | None = None
    _audit_pool: ThreadPoolExecutor | None = None
    _audit_futures: list[Future[None]] = field(default_factory=list)

    def start_session(self) -> Path | None:
        """Initialize timers, counters, stateful trackers, and symlink-safe mode-0600 audit log."""
        self._started_at = self.clock_fn()
        self._paused_sec = 0.0
        self._steps = 0
        self._last_gray_frame = None
        self._prev2_gray_frame = None
        self._unchanged_streak = 0
        self._last_mutating_actions = None
        self._repeated_action_streak = 0
        self._unchanged_repeat_streak = 0
        self._failsafe_tripped = False
        self._failsafe_reason = None
        self._held_keys.clear()
        self._typed_buffer = ""
        if self.policy.audit_dir is not None:
            _ensure_safe_dir(self.policy.audit_dir)
            self._audit_log_path = self.policy.audit_dir / "audit.jsonl"
            _append_private_line(self._audit_log_path, "")
        else:
            self._audit_log_path = None
        return self._audit_log_path

    def make_system_lock(self) -> SystemActionLock:
        """Build a SystemActionLock honoring `policy.lock_path` (or shared per-user default)."""
        return SystemActionLock(self.policy.lock_path)

    def notify_release_all(self) -> None:
        """Reset tracked held keys when driver.release_all() is invoked."""
        self._held_keys.clear()

    def record_dropped_plan(self) -> None:
        """Count a stale plan dropped due to a busy action lock toward max_steps."""
        self._steps += 1

    @property
    def is_failsafe_tripped(self) -> bool:
        return self._failsafe_tripped

    @property
    def step_count(self) -> int:
        return self._steps

    @property
    def confirm_prompt_count(self) -> int:
        """Number of times a human has been asked to approve an action."""
        return self._confirm_prompts

    @property
    def active_elapsed_sec(self) -> float:
        """Elapsed active execution time, excluding time spent waiting on human approval/refocus."""
        if self._started_at is None:
            return 0.0
        return max(0.0, (self.clock_fn() - self._started_at) - self._paused_sec)

    def remaining_wall_time_sec(self) -> float | None:
        """Return remaining active wall time, or None if wall time is unlimited."""
        if self.policy.max_wall_time_sec is None:
            return None
        return max(0.0, self.policy.max_wall_time_sec - self.active_elapsed_sec)

    def clamp_wait_seconds(self, requested_seconds: float) -> float:
        """Cap wait duration at `policy.max_wait_sec` (default 30s) and remaining wall time."""
        req = float(requested_seconds)
        cap = max(0.0, self.policy.max_wait_sec)
        if math.isnan(req) or req <= 0.0:
            capped = 0.0
        elif math.isinf(req):
            capped = cap
        else:
            capped = min(req, cap)
        remaining = self.remaining_wall_time_sec()
        if remaining is not None:
            capped = min(capped, remaining)
        return capped

    def _is_protected_pid(self, pid: int | None) -> bool:
        return pid is not None and int(pid) in self.policy.protected_pids

    def is_self_frontmost(self, driver: ComputerDriver | None) -> bool:
        """Return True if Seadive's own control window currently has focus."""
        return bool(self.policy.protected_pids) and self._is_protected_pid(_driver_frontmost_app(driver)[0])

    def _is_blocked_frontmost(self, driver: ComputerDriver | None) -> bool:
        if self.policy.mode != "super-access" and self._is_approval_terminal_frontmost():
            return True
        if self.policy.protected_pids and driver is not None and callable(
            getattr(driver, "get_frontmost_app", None)
        ):
            front_pid, _ = _driver_frontmost_app(driver)
            if self._is_protected_pid(front_pid):
                return True
        return False

    def wait_for_initial_focus(
        self,
        driver: ComputerDriver | None = None,
        *,
        is_cancelled_fn: Callable[[], bool] | None = None,
    ) -> tuple[bool, str]:
        """Before Turn 1, verify Accessibility focus works (Fix D) and wait to leave terminal/Seadive (R1)."""
        if self.policy.mode == "dry-run":
            return (True, "ok")

        if is_cancelled_fn is not None and is_cancelled_fn():
            return (False, "cancelled before starting")

        # Minor D: Report Accessibility focus failure IMMEDIATELY instead of waiting 15s claiming
        # the terminal is focused (skipped in super-access testing mode).
        if (
            self.policy.mode != "super-access"
            and driver is not None
            and callable(getattr(driver, "get_frontmost_app", None))
        ):
            front_pid, _ = _driver_frontmost_app(driver)
            if front_pid is None:
                focus_err = getattr(driver, "last_focus_error", None)
                detail = (
                    sanitize_intent_for_prompt(str(focus_err), max_chars=160)
                    if focus_err
                    else "could not verify frontmost app via Accessibility API"
                )
                return (
                    False,
                    f"Accessibility focus check failed ({detail}); run `hai doctor` and grant Accessibility permission",
                )

        if self.is_approval_terminal_frontmost_fn is None and not self.policy.protected_pids:
            return (True, "ok")
        if not self._is_blocked_frontmost(driver):
            return (True, "ok")
        if self.policy.startup_focus_wait_sec <= 0.0:
            return (True, "ok")

        wait_started = self.clock_fn()
        deadline = wait_started + self.policy.startup_focus_wait_sec
        print(
            f"[Seadive] Launching terminal/app is currently focused. Switch to the target app "
            f"within {self.policy.startup_focus_wait_sec:.0f}s to begin...",
            file=sys.stderr,
            flush=True,
        )
        try:
            while True:
                if is_cancelled_fn is not None and is_cancelled_fn():
                    return (False, "cancelled while waiting for target app focus")
                if not self._is_blocked_frontmost(driver):
                    return (True, "ok")
                now = self.clock_fn()
                if now >= deadline:
                    focus_err = getattr(driver, "last_focus_error", None) if driver is not None else None
                    if focus_err:
                        detail = sanitize_intent_for_prompt(str(focus_err), max_chars=160)
                        return (
                            False,
                            f"Accessibility focus check failed ({detail}); run `hai doctor` and grant Accessibility permission",
                        )
                    return (
                        False,
                        "approval terminal remained frontmost at startup; focus target app and re-run",
                    )
                step = min(max(0.01, self.policy.refocus_poll_sec), max(0.0, deadline - now))
                self.sleep_fn(step)
        finally:
            self._paused_sec += max(0.0, self.clock_fn() - wait_started)

    def _action_hits_failsafe_corner(
        self, action: Action, driver: ComputerDriver | None
    ) -> tuple[float, float] | None:
        """Return logical (lx, ly) if an action's model coordinates land in ANY kill-switch corner (Fix C)."""
        if not self.policy.enable_failsafe_corner:
            return None
        if action.x is None or action.y is None:
            return None

        # Add a 1-point rounding margin so OS integer-pixel quantization of a model
        # coordinate like (2.04, 1.3) can never round down into [0, failsafe_corner_px].
        px = self.policy.failsafe_corner_px + 1.0
        bounds = None
        if driver is not None:
            one_fn = getattr(driver, "get_display_bounds", None)
            if callable(one_fn):
                try:
                    bounds = one_fn()
                except Exception:
                    bounds = None

        def _to_logical(nx: float, ny: float) -> tuple[float, float]:
            if bounds is not None:
                return norm_to_logical(
                    nx,
                    ny,
                    logical_width=float(bounds.width),
                    logical_height=float(bounds.height),
                    origin_x=float(bounds.origin_x),
                    origin_y=float(bounds.origin_y),
                )
            return (float(nx), float(ny))

        origins = _driver_all_display_origins(driver)
        start_pt = _to_logical(action.x, action.y)
        for ox, oy in origins:
            if ox <= start_pt[0] <= ox + px and oy <= start_pt[1] <= oy + px:
                return start_pt

        if action.end_x is not None and action.end_y is not None:
            end_pt = _to_logical(action.end_x, action.end_y)
            for ox, oy in origins:
                if ox <= end_pt[0] <= ox + px and oy <= end_pt[1] <= oy + px:
                    return end_pt
                if _segment_intersects_box(
                    start_pt[0], start_pt[1], end_pt[0], end_pt[1], ox, oy, ox + px, oy + px
                ):
                    return (ox, oy)
        return None

    def check_failsafe_corner(self, driver: ComputerDriver | None = None) -> None:
        """Raise SafetyAbortError if latched or cursor is in ANY display's top-left corner (#2/#5/R3)."""
        if not self.policy.enable_failsafe_corner:
            return
        if self._failsafe_tripped:
            raise SafetyAbortError(
                self._failsafe_reason
                or "Fail-safe kill switch triggered; restart Seadive to resume"
            )
        if driver is None:
            return
        pos = driver.get_cursor_position()
        if pos is None:
            return
        px = self.policy.failsafe_corner_px
        for ox, oy in _driver_all_display_origins(driver):
            if ox <= pos[0] <= ox + px and oy <= pos[1] <= oy + px:
                self._failsafe_tripped = True
                self._failsafe_reason = (
                    f"Fail-safe kill switch triggered (cursor at {pos[0]:.1f}, {pos[1]:.1f}); "
                    "all further actions refused until restart"
                )
                raise SafetyAbortError(self._failsafe_reason)

    def check_runtime_limits(self, driver: ComputerDriver | None = None) -> None:
        """Verify active wall time, step budget, and top-left fail-safe corner on ANY display (R3)."""
        if self._started_at is None:
            self.start_session()

        if self.policy.max_wall_time_sec is not None:
            elapsed = self.active_elapsed_sec
            if elapsed > self.policy.max_wall_time_sec:
                raise SafetyAbortError(
                    f"Wall time limit exceeded ({elapsed:.1f}s > {self.policy.max_wall_time_sec:.1f}s)"
                )
        if self.policy.max_steps is not None and self._steps >= self.policy.max_steps:
            raise SafetyAbortError(
                f"Maximum step budget reached ({self._steps}/{self.policy.max_steps})"
            )

        self.check_failsafe_corner(driver)

    def _capture_passive_probe_mask(
        self,
        curr_gray: Image.Image,
        probe_frame_fn: Callable[[], ScreenFrame],
    ) -> tuple[Image.Image, Image.Image] | None:
        """Capture one passive probe frame (with no action) and return (binary_mask, raw_diff)."""
        try:
            probe = probe_frame_fn()
            with Image.open(io.BytesIO(probe.image_bytes)) as img:
                probe_gray = img.convert("L").copy()
        except Exception:
            return None
        p_changed, p_mask, p_diff = _diff_mask_and_count(
            curr_gray,
            probe_gray,
            pixel_delta=self.policy.frame_diff_pixel_delta,
            ignore_top_ratio=self.policy.frame_diff_ignore_top_ratio,
            ignore_top_min_px=self.policy.frame_diff_ignore_top_min_px,
        )
        if p_changed <= self.policy.frame_diff_min_changed_pixels or p_mask is None or p_diff is None:
            return None
        return (p_mask, p_diff)

    def _frame_changed_from_recent(
        self,
        curr_gray: Image.Image,
        *,
        probe_frame_fn: Callable[[], ScreenFrame] | None = None,
    ) -> bool:
        if self._last_gray_frame is None:
            return True

        changed_px, mask, raw_diff = _diff_mask_and_count(
            self._last_gray_frame,
            curr_gray,
            pixel_delta=self.policy.frame_diff_pixel_delta,
            ignore_top_ratio=self.policy.frame_diff_ignore_top_ratio,
            ignore_top_min_px=self.policy.frame_diff_ignore_top_min_px,
        )
        if changed_px <= self.policy.frame_diff_min_changed_pixels or mask is None or raw_diff is None:
            return False

        # Cluster changed regions so a blinking cursor + spinner are evaluated independently.
        clusters = _find_diff_clusters(mask)
        significant: list[tuple[tuple[int, int, int, int], int]] = []
        for box, count in clusters:
            if count <= self.policy.frame_diff_min_changed_pixels:
                continue
            # Ignore narrow localized caret noise (including JPEG DCT ringing around 1-3px carets).
            if _is_caret_cluster(
                raw_diff,
                box,
                localized_max_width=self.policy.frame_diff_localized_max_width,
                localized_max_height=self.policy.frame_diff_localized_max_height,
            ):
                continue
            significant.append((box, count))

        if not significant:
            return False

        spinner_max = self.policy.frame_diff_spinner_max_size
        all_small = all(
            (b[2] - b[0]) <= spinner_max and (b[3] - b[1]) <= spinner_max
            for b, _ in significant
        )

        # Stateless per-turn passive spinner verification (never permanently poisons any region,
        # and ignores cursor-sized changes in the passive probe so focused number boxes work!).
        real_clusters = significant
        if all_small and probe_frame_fn is not None:
            probe_res = self._capture_passive_probe_mask(curr_gray, probe_frame_fn)
            if probe_res is not None:
                probe_mask, probe_diff = probe_res
                pw, ph = probe_mask.size
                pad = 12
                real_clusters = []
                for box, count in significant:
                    rx0 = max(0, box[0] - pad)
                    ry0 = max(0, box[1] - pad)
                    rx1 = min(pw, box[2] + pad)
                    ry1 = min(ph, box[3] + pad)
                    p_crop = probe_mask.crop((rx0, ry0, rx1, ry1))
                    rel_p_box = p_crop.getbbox()
                    p_count = int(p_crop.histogram()[255]) if rel_p_box is not None else 0
                    if rel_p_box is not None and p_count > self.policy.frame_diff_min_changed_pixels:
                        abs_p_box = (
                            rx0 + rel_p_box[0],
                            ry0 + rel_p_box[1],
                            rx0 + rel_p_box[2],
                            ry0 + rel_p_box[3],
                        )
                        pbw = abs_p_box[2] - abs_p_box[0]
                        pbh = abs_p_box[3] - abs_p_box[1]
                        # #4: Ignore cursor-sized changes (including JPEG-ringed carets) in passive probe!
                        is_probe_caret = _is_caret_cluster(
                            probe_diff,
                            abs_p_box,
                            localized_max_width=self.policy.frame_diff_localized_max_width,
                            localized_max_height=self.policy.frame_diff_localized_max_height,
                        )
                        if not is_probe_caret and pbw <= spinner_max and pbh <= spinner_max:
                            continue
                    real_clusters.append((box, count))
                if not real_clusters:
                    return False

        # #8 / R4: Apply A-B-A suppression ONLY by bounding-box size of real changes,
        # so switching between two mostly-white documents with 4-8 lines of text succeeds.
        ux0 = min(b[0] for b, _ in real_clusters)
        uy0 = min(b[1] for b, _ in real_clusters)
        ux1 = max(b[2] for b, _ in real_clusters)
        uy1 = max(b[3] for b, _ in real_clusters)
        aba_max = self.policy.frame_diff_aba_max_size
        if (ux1 - ux0) <= aba_max and (uy1 - uy0) <= aba_max and self._prev2_gray_frame is not None:
            prev2_changed, prev2_mask, _ = _diff_mask_and_count(
                self._prev2_gray_frame,
                curr_gray,
                pixel_delta=self.policy.frame_diff_pixel_delta,
                ignore_top_ratio=self.policy.frame_diff_ignore_top_ratio,
                ignore_top_min_px=self.policy.frame_diff_ignore_top_min_px,
            )
            if prev2_changed <= self.policy.frame_diff_min_changed_pixels or prev2_mask is None:
                return False

        return True

    def record_frame(
        self,
        frame: ScreenFrame,
        *,
        count_for_stuck: bool = True,
        probe_frame_fn: Callable[[], ScreenFrame] | None = None,
        raise_on_stuck: bool = True,
    ) -> bool:
        """Update screen baseline and detect stuck UI. Returns True if frame meaningfully changed."""
        with Image.open(io.BytesIO(frame.image_bytes)) as img:
            curr_gray = img.convert("L").copy()

        if not count_for_stuck:
            self._prev2_gray_frame = self._last_gray_frame
            self._last_gray_frame = curr_gray
            return True

        changed = self._frame_changed_from_recent(curr_gray, probe_frame_fn=probe_frame_fn)
        threshold = max(2, self.policy.stuck_threshold)
        if not changed:
            self._unchanged_streak += 1
        else:
            self._unchanged_streak = 0

        self._prev2_gray_frame = self._last_gray_frame
        self._last_gray_frame = curr_gray

        if raise_on_stuck and self._unchanged_streak >= threshold - 1:
            raise SafetyAbortError(
                f"Stuck-loop detected: {threshold} consecutive unchanged screens"
            )
        return changed

    def record_executed_actions(
        self,
        actions: Sequence[Action],
        *,
        screen_changed: bool = False,
        repeat_limit_override: int | None = None,
    ) -> None:
        """Track consecutive repeated/similar mutating actions (Items 3, #2, #3)."""
        mutating = [a for a in actions if a.kind not in STUCK_EXCLUDED_KINDS]
        if not mutating:
            return
        # Fix #3: When the screen changes (e.g. ticking checkboxes 22 units apart), count only
        # clicks within ~10 units as repeats; when unchanged, use 40 units to catch drifting dead clicks.
        tight_match = _actions_are_similar(
            self._last_mutating_actions, mutating, coord_tolerance=10.0
        )
        loose_match = _actions_are_similar(
            self._last_mutating_actions, mutating, coord_tolerance=40.0
        )
        self._repeated_action_streak = (self._repeated_action_streak + 1) if tight_match else 1
        if screen_changed:
            self._unchanged_repeat_streak = 0
        else:
            self._unchanged_repeat_streak = (
                (self._unchanged_repeat_streak + 1) if loose_match else 1
            )
        self._last_mutating_actions = tuple(mutating)

        if repeat_limit_override is not None:
            limit = max(2, int(repeat_limit_override))
            if self._repeated_action_streak >= limit:
                raise SafetyAbortError(
                    f"Stuck-loop detected: repeated identical action {limit} consecutive turns"
                )
            return

        # Item 3: Require `stuck_threshold` (3) consecutive unchanged turns of repeated/nearly-identical actions.
        unchanged_limit = max(2, self.policy.stuck_threshold)
        if self._unchanged_repeat_streak >= unchanged_limit:
            raise SafetyAbortError(
                f"Stuck-loop detected: repeated identical action {unchanged_limit} consecutive unchanged turns"
            )
        changing_limit = max(self.policy.stuck_threshold, self.policy.max_identical_changing_repeats)
        if self._repeated_action_streak >= changing_limit:
            raise SafetyAbortError(
                f"Stuck-loop detected: repeated identical action {changing_limit} consecutive turns"
            )

    def record_turn_progress(
        self,
        actions: Sequence[Action],
        frame: ScreenFrame,
        *,
        probe_frame_fn: Callable[[], ScreenFrame] | None = None,
    ) -> None:
        """Combined screen-diff and action-repetition check for a mutating turn."""
        mutating = [a for a in actions if a.kind not in STUCK_EXCLUDED_KINDS]
        # #7 / B1: Exempt all typing turns (type_text & single-char press_key) from unchanged-screen
        # detection so repeated characters ("1111", "2000000") and press_key typing ("hello") never
        # false-abort, while keeping a repeat limit (~20) to catch runaway loops.
        if mutating and all(_is_typing_action(a) for a in mutating):
            self._unchanged_streak = 0
            self.record_frame(frame, count_for_stuck=False)
            self.record_executed_actions(
                actions,
                screen_changed=True,
                repeat_limit_override=self.policy.max_identical_typing_repeats,
            )
            return

        changed = self.record_frame(
            frame,
            count_for_stuck=True,
            probe_frame_fn=probe_frame_fn,
            raise_on_stuck=False,
        )
        self.record_executed_actions(actions, screen_changed=changed)
        # Fix #2: Also stop after 6 consecutive unchanged actions of ANY kind (e.g. alternating
        # dead clicks at x=200 and x=800), while still allowing normal 2-3 step setup sequences.
        any_unchanged_limit = max(6, self.policy.stuck_threshold * 2)
        if self._unchanged_streak >= any_unchanged_limit:
            raise SafetyAbortError(
                f"Stuck-loop detected: {any_unchanged_limit} consecutive unchanged turns"
            )

    def _is_approval_terminal_frontmost(self) -> bool:
        """Fail CLOSED (return True) if the focus guard raises any error."""
        if self.is_approval_terminal_frontmost_fn is None:
            return False
        try:
            return bool(self.is_approval_terminal_frontmost_fn())
        except Exception:
            return True

    def _verify_point_app(
        self,
        driver: ComputerDriver | None,
        x_norm: float,
        y_norm: float,
        expected_pid: int | None,
        *,
        allowed_when_unknown: set[int],
        extra_allowed_pids: set[int] | None = None,
        label: str,
    ) -> tuple[bool, str]:
        if not callable(getattr(driver, "get_app_at_norm_point", None)):
            return (True, "ok")
        pt_pid, pt_name = _driver_app_at_norm_point(driver, x_norm, y_norm)
        if self._is_protected_pid(pt_pid):
            return (False, f"target under {label} belongs to Seadive itself (protected pid={pt_pid})")
        if expected_pid is not None:
            if pt_pid == expected_pid or (
                pt_pid is not None and extra_allowed_pids and pt_pid in extra_allowed_pids
            ):
                return (True, "ok")
            safe_pt = sanitize_intent_for_prompt(pt_name or "unknown", max_chars=80)
            return (
                False,
                f"app under {label} changed to {safe_pt} (pid={pt_pid}, expected pid={expected_pid})",
            )
        if pt_pid is None or pt_pid in allowed_when_unknown:
            return (True, "ok")
        safe_pt = sanitize_intent_for_prompt(pt_name or "unknown", max_chars=80)
        return (False, f"unexpected app {safe_pt} (pid={pt_pid}) appeared under {label}")

    def _wait_for_target_focus(
        self,
        driver: ComputerDriver | None,
        target_pid: int | None,
        *,
        require_non_terminal: bool = True,
        is_cancelled_fn: Callable[[], bool] | None = None,
        point_checks: Sequence[tuple[float, float, int | None, str]] = (),
    ) -> tuple[bool, str]:
        """Verify focus matches pinned `target_pid` and all pointer/drop-target apps match (Items 1 & 2)."""
        deadline = self.clock_fn() + max(0.0, self.policy.refocus_wait_sec)
        wait_started = self.clock_fn()
        notified = False
        # Poll quickly (<= 25ms when using a short OS dialog refocus wait) so 30ms returns finish fast.
        poll_interval = (
            min(0.025, max(0.01, self.policy.refocus_poll_sec))
            if 0.0 < self.policy.refocus_wait_sec <= 2.5
            else max(0.01, self.policy.refocus_poll_sec)
        )
        allowed_unknown = {target_pid} if target_pid is not None else set()
        try:
            while True:
                if is_cancelled_fn is not None and is_cancelled_fn():
                    return (False, "action was cancelled before execution")
                if require_non_terminal and self._is_approval_terminal_frontmost():
                    reason = "approval terminal is frontmost"
                else:
                    cur_pid, cur_name = _driver_frontmost_app(driver)
                    focus_ok = False
                    if self._is_protected_pid(cur_pid):
                        reason = f"Seadive control window is frontmost (protected pid={cur_pid})"
                    elif target_pid is not None:
                        if cur_pid is None:
                            reason = "could not verify frontmost app PID after approval"
                        elif cur_pid != target_pid:
                            safe_cur = sanitize_intent_for_prompt(cur_name or "unknown", max_chars=80)
                            reason = (
                                f"focus changed during approval to {safe_cur} "
                                f"(pid={cur_pid}, expected pid={target_pid})"
                            )
                        else:
                            focus_ok = True
                    else:
                        focus_ok = True

                    if focus_ok:
                        points_ok = True
                        for ex_x, ex_y, ex_pid, lbl in point_checks:
                            ok_pt, pt_reason = self._verify_point_app(
                                driver,
                                ex_x,
                                ex_y,
                                ex_pid,
                                allowed_when_unknown=allowed_unknown,
                                label=lbl,
                            )
                            if not ok_pt:
                                points_ok = False
                                reason = pt_reason
                                break
                        if points_ok:
                            return (True, "ok")

                now = self.clock_fn()
                if now >= deadline:
                    return (False, reason)
                if not notified and self.policy.refocus_wait_sec > 2.5:
                    notified = True
                    print(
                        f"[Seadive] Approved — switch focus back to the target app within "
                        f"{self.policy.refocus_wait_sec:.0f}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                step = min(poll_interval, max(0.0, deadline - now))
                self.sleep_fn(step)
        finally:
            self._paused_sec += max(0.0, self.clock_fn() - wait_started)

    def make_focus_verifier(
        self,
        driver: ComputerDriver | None,
        decision: SafetyDecision,
        *,
        is_cancelled_fn: Callable[[], bool] | None = None,
        system_lock: SystemActionLock | None = None,
        allow_own_window: bool = False,
    ) -> Callable[[], None]:
        """Build a per-chunk/step abort verifier checking cancel, kill switch, lock, focus, and pointer targets.

        `allow_own_window` is for waits, which send no input: the user may open Seadive's bar meanwhile.

        - For click/scroll (`decision.point_check`), verifies the app under the pointer right before dispatch.
        - Attaches `on_after_mouse_down` using `decision.drag_target_pid`:
          * Frontmost app (or unknown): 0 ms wait, rejects any other app.
          * Non-activating macOS system UI (e.g. Dock): 0 ms wait, accepts initial app staying
            frontmost (or system UI activating) and rejects any third app immediately.
          * Background app (e.g. Slack): polls up to `drag_focus_settle_sec` (500 ms) ONLY for that PID.
        - Attaches `on_before_mouse_up` using `decision.drag_end_check` to recheck the app under
          the drag end point right before releasing the button (Item 2).
        """
        initial_front_pid = decision.target_pid
        expected_pid: list[int | None] = [decision.target_pid]
        drag_target_pid = decision.drag_target_pid
        drag_target_app_name = decision.drag_target_app_name
        point_check = decision.point_check
        drag_end_check = decision.drag_end_check

        def _check_common() -> None:
            if is_cancelled_fn is not None and is_cancelled_fn():
                raise FocusChangedError("Aborted mid-input: action was cancelled")
            # #2/#5: Check fail-safe corner (and latch) on every typed chunk, drag step, and wait slice!
            self.check_failsafe_corner(driver)
            if system_lock is not None and not system_lock.verify_still_held():
                raise SafetyAbortError("Aborted mid-input: action lock file was deleted or replaced")

        def _verify() -> None:
            _check_common()
            if decision.require_non_terminal and self._is_approval_terminal_frontmost():
                raise FocusChangedError("Aborted mid-input: approval terminal became frontmost")
            if expected_pid[0] is not None or self.policy.protected_pids:
                cur_pid, cur_name = _driver_frontmost_app(driver)
                if self._is_protected_pid(cur_pid) and not allow_own_window:
                    raise FocusChangedError(
                        f"Aborted mid-input: Seadive control window became frontmost (protected pid={cur_pid})"
                    )
                if expected_pid[0] is not None and cur_pid != expected_pid[0]:
                    safe_cur = sanitize_intent_for_prompt(cur_name or "unknown", max_chars=80)
                    raise FocusChangedError(
                        f"Aborted mid-input: focus changed to {safe_cur} "
                        f"(pid={cur_pid}, expected pid={expected_pid[0]})"
                    )
            if point_check is not None:
                px, py, ex_pid = point_check
                allowed_unknown = {p for p in (initial_front_pid, expected_pid[0]) if p is not None}
                ok_pt, pt_reason = self._verify_point_app(
                    driver,
                    px,
                    py,
                    ex_pid,
                    allowed_when_unknown=allowed_unknown,
                    label="pointer",
                )
                if not ok_pt:
                    raise FocusChangedError(f"Aborted before dispatch: {pt_reason}")

        def _on_after_mouse_down() -> None:
            _check_common()
            if expected_pid[0] is None:
                return
            initial_pid = expected_pid[0]
            target_pid = drag_target_pid if drag_target_pid is not None else initial_pid

            # Fix B: Already frontmost (or unknown start-point app -> pin strictly to initial_pid).
            # Skip the 500ms settle wait completely (no long-press) and reject any other app!
            if target_pid == initial_pid:
                cur_pid, cur_name = _driver_frontmost_app(driver)
                if cur_pid != initial_pid:
                    safe_cur = sanitize_intent_for_prompt(cur_name or "unknown", max_chars=80)
                    raise FocusChangedError(
                        f"Aborted mid-input: focus changed to {safe_cur} "
                        f"(pid={cur_pid}, expected pid={initial_pid})"
                    )
                return

            # Item 4: Non-activating macOS system UI (e.g. Dock) never becomes AXFocusedApplication.
            # Skip the 500ms wait and allow initial_pid to stay frontmost (or target_pid if it activates),
            # while still rejecting any unexpected third-party app immediately!
            if _is_non_activating_system_app(drag_target_app_name):
                cur_pid, cur_name = _driver_frontmost_app(driver)
                if cur_pid == target_pid:
                    expected_pid[0] = target_pid
                    return
                if cur_pid == initial_pid:
                    return
                safe_cur = sanitize_intent_for_prompt(cur_name or "unknown", max_chars=80)
                raise FocusChangedError(
                    f"Aborted mid-input: unexpected app {safe_cur} (pid={cur_pid}) "
                    f"took focus during {drag_target_app_name} drag"
                )

            # Fix B: Background-app drag — poll up to drag_focus_settle_sec (500ms) ONLY for target_pid.
            settle = max(0.0, self.policy.drag_focus_settle_sec)
            wait_started = self.clock_fn()
            deadline = wait_started + settle
            poll = min(0.01, max(0.005, settle / 20.0)) if settle > 0.0 else 0.01
            try:
                while True:
                    _check_common()
                    cur_pid, cur_name = _driver_frontmost_app(driver)
                    if cur_pid == target_pid:
                        expected_pid[0] = target_pid
                        return
                    if cur_pid is not None and cur_pid != initial_pid:
                        safe_cur = sanitize_intent_for_prompt(cur_name or "unknown", max_chars=80)
                        raise FocusChangedError(
                            f"Aborted mid-input: unexpected app {safe_cur} (pid={cur_pid}) "
                            f"took focus during drag (expected pid={target_pid})"
                        )
                    now = self.clock_fn()
                    if now >= deadline:
                        safe_cur = sanitize_intent_for_prompt(cur_name or "unknown", max_chars=80)
                        raise FocusChangedError(
                            f"Aborted mid-input: drag target app (pid={target_pid}) did not "
                            f"take focus (frontmost: {safe_cur} pid={cur_pid})"
                        )
                    self.sleep_fn(min(poll, max(0.0, deadline - now)))
            finally:
                self._paused_sec += max(0.0, self.clock_fn() - wait_started)

        def _on_before_mouse_up() -> None:
            _verify()
            if drag_end_check is not None:
                ex, ey, ex_pid = drag_end_check
                allowed_unknown = {
                    p for p in (initial_front_pid, expected_pid[0], drag_target_pid) if p is not None
                }
                # Fix #1: Moving a window by its title bar brings the dragged app itself under the
                # pointer at release, so accept either the approved drop target or the drag source app.
                source_pids = {drag_target_pid} if drag_target_pid is not None else set()
                ok_end, end_reason = self._verify_point_app(
                    driver,
                    ex,
                    ey,
                    ex_pid,
                    allowed_when_unknown=allowed_unknown,
                    extra_allowed_pids=source_pids,
                    label="drop target",
                )
                if not ok_end:
                    raise FocusChangedError(f"Aborted before drop: {end_reason}")

        setattr(_verify, "on_after_mouse_down", _on_after_mouse_down)
        setattr(_verify, "on_before_mouse_up", _on_before_mouse_up)
        return _verify

    def _candidate_typed_text(self, action: Action) -> str | None:
        if action.kind == "type_text":
            return (self._typed_buffer + (action.text or ""))[-512:]
        if action.kind == "press_key" and action.key:
            canon = canonicalize_key(action.key)
            if len(canon) == 1:
                return (self._typed_buffer + canon)[-512:]
            if canon == "space":
                return (self._typed_buffer + " ")[-512:]
            if canon == "enter":
                return self._typed_buffer
        return None

    def _effective_key_chord(self, action: Action) -> frozenset[str]:
        if action.kind == "hotkey":
            return frozenset(self._held_keys | {canonicalize_key(k) for k in action.keys})
        if action.kind == "press_key" and action.key:
            return frozenset(self._held_keys | {canonicalize_key(action.key)})
        return frozenset(self._held_keys)

    def _update_input_state(self, action: Action) -> None:
        if action.kind == "type_text":
            text = action.text or ""
            if action.press_enter or "\n" in text:
                self._typed_buffer = text.rsplit("\n", 1)[-1] if not action.press_enter else ""
            else:
                self._typed_buffer = (self._typed_buffer + text)[-512:]
        elif action.kind == "press_key" and action.key:
            canon = canonicalize_key(action.key)
            if canon == "enter":
                self._typed_buffer = ""
            elif canon == "backspace":
                self._typed_buffer = self._typed_buffer[:-1]
            elif canon == "space":
                self._typed_buffer = (self._typed_buffer + " ")[-512:]
            elif len(canon) == 1:
                self._typed_buffer = (self._typed_buffer + canon)[-512:]

    def sensitivity_reason(self, action: Action) -> str | None:
        """Classify why an action requires confirmation in `supervised-auto` mode."""
        if action.require_confirmation:
            return "model requested explicit confirmation"

        if action.kind in AUTO_ALLOWED_KINDS:
            return None

        chord = self._effective_key_chord(action)
        if chord and action.kind in ("hotkey", "press_key"):
            for combo in self.policy.destructive_hotkeys:
                if combo.issubset(chord):
                    # Minor U4: Log ONLY the matched static combo, never raw extra keys like 'hunter2'.
                    return f"destructive key chord {sorted(combo)}"

        candidate_text = self._candidate_typed_text(action)
        if candidate_text and _SENSITIVE_TEXT_PATTERN.search(candidate_text):
            return "potentially destructive shell or command text"

        if action.intent and _DESTRUCTIVE_INTENT_PATTERN.search(action.intent):
            return "sensitive or destructive intent"

        if not action.intent.strip():
            return f"mutating action '{action.kind}' missing intent"

        return f"state-mutating action '{action.kind}' requires confirmation"

    def _ask_confirmation(
        self,
        action: Action,
        reason: str,
        *,
        target_app: tuple[int | None, str | None] = (None, None),
        point_app: tuple[int | None, str | None] = (None, None),
        end_app: tuple[int | None, str | None] = (None, None),
        has_point_lookup: bool = False,
        annotated_path: Path | None = None,
        cancel_token: CancelToken | None = None,
    ) -> bool:
        """Call confirm_fn (including frontmost, pointer/start, and drag drop target) while pausing clock."""
        reason_with_target = reason
        if target_app[0] is not None or target_app[1]:
            t_pid, t_name = target_app
            safe_name = sanitize_intent_for_prompt(t_name or "unknown", max_chars=60)
            label = "target" if action.kind in KEYBOARD_ACTION_KINDS else "frontmost app"
            reason_with_target = f"{reason} | {label}: {safe_name} (pid={t_pid})"

        if action.kind in ("click", "scroll", "drag"):
            pt_label = "under start point" if action.kind == "drag" else "under pointer"
            if point_app[0] is None:
                # Item 5: Show explicitly when pointer lookup failed instead of hiding it.
                if has_point_lookup:
                    reason_with_target = f"{reason_with_target} | {pt_label}: unknown"
            elif point_app[0] != target_app[0]:
                p_pid, p_name = point_app
                safe_pt = sanitize_intent_for_prompt(p_name or "unknown", max_chars=60)
                reason_with_target = f"{reason_with_target} | {pt_label}: {safe_pt} (pid={p_pid})"

        if action.kind == "drag":
            # Item 2: Always display where the drag will be dropped (or unknown if lookup failed).
            if end_app[0] is None:
                if has_point_lookup:
                    reason_with_target = f"{reason_with_target} | drop target: unknown"
            else:
                e_pid, e_name = end_app
                safe_end = sanitize_intent_for_prompt(e_name or "unknown", max_chars=60)
                reason_with_target = f"{reason_with_target} | drop target: {safe_end} (pid={e_pid})"

        prev_token = getattr(_THREAD_LOCAL, "cancel_token", None)
        prev_ctx = getattr(_THREAD_LOCAL, "confirm_context", None)
        _THREAD_LOCAL.cancel_token = cancel_token
        _THREAD_LOCAL.confirm_context = {
            "raw_reason": reason,
            "reason_with_target": reason_with_target,
            "target_app": target_app,
            "point_app": point_app,
            "end_app": end_app,
            "has_point_lookup": has_point_lookup,
            "annotated_path": annotated_path,
        }
        t0 = self.clock_fn()
        self._confirm_prompts += 1
        try:
            return bool(self.confirm_fn(action, reason_with_target))
        finally:
            _THREAD_LOCAL.cancel_token = prev_token
            _THREAD_LOCAL.confirm_context = prev_ctx
            self._paused_sec += max(0.0, self.clock_fn() - t0)

    def _post_approval_decision(
        self,
        *,
        approved: bool,
        reason: str,
        is_pinned: bool,
        is_keyboard: bool,
        driver: ComputerDriver | None,
        front_pid: int | None,
        front_name: str | None,
        annotated_path: Path | None,
        is_cancelled_fn: Callable[[], bool] | None,
        drag_target_pid: int | None = None,
        drag_target_app_name: str | None = None,
        drag_end_pid: int | None = None,
        drag_end_app_name: str | None = None,
        point_checks: Sequence[tuple[float, float, int | None, str]] = (),
        point_check: tuple[float, float, int | None] | None = None,
        drag_end_check: tuple[float, float, int | None] | None = None,
    ) -> SafetyDecision:
        if is_cancelled_fn is not None and is_cancelled_fn():
            return SafetyDecision(
                allowed=False,
                dry_run=False,
                reason="refused: action was cancelled before execution",
                annotated_path=annotated_path,
                target_pid=front_pid if is_pinned else None,
                target_app_name=front_name if is_pinned else None,
                require_non_terminal=is_keyboard,
                drag_target_pid=drag_target_pid,
                drag_target_app_name=drag_target_app_name,
                drag_end_pid=drag_end_pid,
                drag_end_app_name=drag_end_app_name,
                point_check=point_check,
                drag_end_check=drag_end_check,
            )
        if approved and is_pinned:
            ok_focus, focus_reason = self._wait_for_target_focus(
                driver,
                front_pid,
                require_non_terminal=is_keyboard,
                is_cancelled_fn=is_cancelled_fn,
                point_checks=point_checks,
            )
            if not ok_focus:
                return SafetyDecision(
                    allowed=False,
                    dry_run=False,
                    reason=f"refused after approval: {focus_reason}",
                    annotated_path=annotated_path,
                    target_pid=front_pid,
                    target_app_name=front_name,
                    require_non_terminal=is_keyboard,
                    drag_target_pid=drag_target_pid,
                    drag_target_app_name=drag_target_app_name,
                    drag_end_pid=drag_end_pid,
                    drag_end_app_name=drag_end_app_name,
                    point_check=point_check,
                    drag_end_check=drag_end_check,
                )
            return SafetyDecision(
                allowed=True,
                dry_run=False,
                reason=f"approved ({reason})",
                annotated_path=annotated_path,
                target_pid=front_pid,
                target_app_name=front_name,
                require_non_terminal=is_keyboard,
                drag_target_pid=drag_target_pid,
                drag_target_app_name=drag_target_app_name,
                drag_end_pid=drag_end_pid,
                drag_end_app_name=drag_end_app_name,
                point_check=point_check,
                drag_end_check=drag_end_check,
            )
        return SafetyDecision(
            allowed=approved,
            dry_run=False,
            reason=f"approved ({reason})" if approved else f"rejected ({reason})",
            annotated_path=annotated_path,
            target_pid=front_pid if is_pinned else None,
            target_app_name=front_name if is_pinned else None,
            require_non_terminal=is_keyboard,
            drag_target_pid=drag_target_pid,
            drag_target_app_name=drag_target_app_name,
            drag_end_pid=drag_end_pid,
            drag_end_app_name=drag_end_app_name,
            point_check=point_check,
            drag_end_check=drag_end_check,
        )

    def evaluate(
        self,
        action: Action,
        *,
        driver: ComputerDriver | None = None,
        latest_frame: ScreenFrame | None = None,
        is_cancelled_fn: Callable[[], bool] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> SafetyDecision:
        """Evaluate an action against policy, pin target PID (keys + mouse + scroll), and write 0600 audit logs."""
        self.check_runtime_limits(driver)
        self._steps += 1

        annotated_path = self._write_annotated_frame(
            self._steps,
            action,
            latest_frame,
            defer=self.policy.async_audit and self._can_defer_annotation(action),
        )

        def _cancelled() -> bool:
            if cancel_token is not None and cancel_token.is_cancelled:
                return True
            return bool(is_cancelled_fn is not None and is_cancelled_fn())

        if action.kind in ("mouse_down", "mouse_up"):
            # CRITICAL: Separate mouse_down/mouse_up can drag over Trash and drop on denial.
            decision = SafetyDecision(
                allowed=False,
                dry_run=False,
                reason=f"refused: separate '{action.kind}' actions are disabled for safety; use 'drag' instead",
                annotated_path=annotated_path,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        if action.kind in ("key_down", "key_up"):
            # UNSAFE (#4): Separate key_down/key_up can leave Cmd held across approval dialogs.
            decision = SafetyDecision(
                allowed=False,
                dry_run=False,
                reason=(
                    f"refused: separate '{action.kind}' actions are disabled for safety; "
                    "use 'hotkey' or 'press_key' instead"
                ),
                annotated_path=annotated_path,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        if action.kind == "screenshot":
            decision = SafetyDecision(
                allowed=True,
                dry_run=False,
                reason="read-only screenshot",
                annotated_path=annotated_path,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        # Minor C: Reject model coordinates that land in ANY fail-safe kill-switch corner so
        # the model cannot self-trip the kill switch (e.g. via move_mouse(0, 0) in supervised-auto).
        corner_hit = self._action_hits_failsafe_corner(action, driver)
        if corner_hit is not None:
            decision = SafetyDecision(
                allowed=False,
                dry_run=False,
                reason=(
                    f"refused: target coordinates ({corner_hit[0]:.1f}, {corner_hit[1]:.1f}) "
                    "land in a fail-safe kill-switch corner"
                ),
                annotated_path=annotated_path,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        if self.policy.mode == "dry-run":
            decision = SafetyDecision(
                allowed=False,
                dry_run=True,
                reason="dry-run mode (no input injected)",
                annotated_path=annotated_path,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        if _cancelled():
            decision = SafetyDecision(
                allowed=False,
                dry_run=False,
                reason="refused: action was cancelled before evaluation",
                annotated_path=annotated_path,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        is_keyboard = action.kind in KEYBOARD_ACTION_KINDS
        is_pinned = action.kind in TARGET_PINNED_ACTION_KINDS
        is_super_access = self.policy.mode == "super-access"
        front_pid, front_name = _driver_frontmost_app(driver)

        # UNSAFE (#6 / A): Fail CLOSED for ALL pinned input actions (keyboard, click, drag, scroll)
        # if the driver's Accessibility focus check failed (enforced in confirm / supervised-auto).
        if (
            not is_super_access
            and is_pinned
            and driver is not None
            and callable(getattr(driver, "get_frontmost_app", None))
            and front_pid is None
        ):
            focus_err = getattr(driver, "last_focus_error", None)
            detail = (
                f" ({sanitize_intent_for_prompt(str(focus_err), max_chars=160)})"
                if focus_err
                else ""
            )
            decision = SafetyDecision(
                allowed=False,
                dry_run=False,
                reason=f"refused: could not verify frontmost app via Accessibility API{detail}",
                annotated_path=annotated_path,
                require_non_terminal=is_keyboard,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        # CRITICAL: Refuse keyboard input if the approval terminal is frontmost before approval.
        if not is_super_access and is_keyboard and self._is_approval_terminal_frontmost():
            decision = SafetyDecision(
                allowed=False,
                dry_run=False,
                reason="refused: approval terminal is frontmost (focus target app first)",
                annotated_path=annotated_path,
                target_pid=front_pid,
                target_app_name=front_name,
                require_non_terminal=True,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        # Items 1, 2, 4, 5: Inspect the app under the pointer/start point (and drop target for drag).
        has_point_lookup = driver is not None and callable(
            getattr(driver, "get_app_at_norm_point", None)
        )
        point_pid: int | None = None
        point_name: str | None = None
        if action.kind in ("drag", "click", "scroll") and action.x is not None and action.y is not None:
            point_pid, point_name = _driver_app_at_norm_point(driver, action.x, action.y)

        end_pid: int | None = None
        end_name: str | None = None
        if action.kind == "drag" and action.end_x is not None and action.end_y is not None:
            end_pid, end_name = _driver_app_at_norm_point(driver, action.end_x, action.end_y)

        # Desktop self-protection: never allow the model to type, click, scroll, or drag into Seadive itself.
        if is_pinned and (
            self._is_protected_pid(front_pid)
            or self._is_protected_pid(point_pid)
            or self._is_protected_pid(end_pid)
        ):
            decision = SafetyDecision(
                allowed=False,
                dry_run=False,
                reason="refused: target belongs to Seadive control window (protected PID)",
                annotated_path=annotated_path,
                target_pid=front_pid,
                target_app_name=front_name,
                require_non_terminal=is_keyboard,
            )
            self._write_audit(self._steps, action, decision)
            return decision

        if is_super_access:
            # Explicit testing mode: bypass all approval prompts while keeping kill switch,
            # protected_pids self-guard, step/wall limits, and redacted 0600 audit logging.
            decision = SafetyDecision(
                allowed=True,
                dry_run=False,
                reason="super-access mode (no approval required)",
                annotated_path=annotated_path,
                target_pid=None,
                target_app_name=front_name,
                require_non_terminal=False,
            )
            self._update_input_state(action)
            self._write_audit(self._steps, action, decision)
            return decision

        drag_target_pid: int | None = None
        drag_target_app_name: str | None = None
        point_checks: list[tuple[float, float, int | None, str]] = []
        point_check: tuple[float, float, int | None] | None = None
        drag_end_check: tuple[float, float, int | None] | None = None

        if action.kind in ("click", "scroll") and has_point_lookup and action.x is not None and action.y is not None:
            # Item 1: Recheck app under pointer after approval AND right before dispatch!
            point_checks.append((float(action.x), float(action.y), point_pid, "pointer"))
            point_check = (float(action.x), float(action.y), point_pid)
        elif action.kind == "drag":
            if point_pid is not None:
                drag_target_pid = point_pid
                drag_target_app_name = point_name
            else:
                # Unknown start-point app: pin strictly to initially frontmost app (never accept a random app).
                drag_target_pid = front_pid
                drag_target_app_name = front_name
            if has_point_lookup and action.x is not None and action.y is not None:
                point_checks.append((float(action.x), float(action.y), point_pid, "drag start point"))
            if has_point_lookup and action.end_x is not None and action.end_y is not None:
                # Item 2: Recheck drop target both after approval and right before mouse_up release!
                point_checks.append((float(action.end_x), float(action.end_y), end_pid, "drop target"))
                drag_end_check = (float(action.end_x), float(action.end_y), end_pid)

        if self.policy.mode == "confirm":
            reason = self.sensitivity_reason(action) or "confirm mode"
            approved = self._ask_confirmation(
                action,
                reason,
                target_app=(front_pid, front_name),
                point_app=(point_pid, point_name),
                end_app=(end_pid, end_name),
                has_point_lookup=has_point_lookup,
                annotated_path=annotated_path,
                cancel_token=cancel_token,
            )
            decision = self._post_approval_decision(
                approved=approved,
                reason=reason,
                is_pinned=is_pinned,
                is_keyboard=is_keyboard,
                driver=driver,
                front_pid=front_pid,
                front_name=front_name,
                annotated_path=annotated_path,
                is_cancelled_fn=_cancelled,
                drag_target_pid=drag_target_pid,
                drag_target_app_name=drag_target_app_name,
                drag_end_pid=end_pid,
                drag_end_app_name=end_name,
                point_checks=point_checks,
                point_check=point_check,
                drag_end_check=drag_end_check,
            )
            if decision.allowed:
                self._update_input_state(action)
            self._write_audit(self._steps, action, decision)
            return decision

        # supervised-auto mode
        reason = self.sensitivity_reason(action)
        if reason is not None:
            approved = self._ask_confirmation(
                action,
                reason,
                target_app=(front_pid, front_name),
                point_app=(point_pid, point_name),
                end_app=(end_pid, end_name),
                has_point_lookup=has_point_lookup,
                annotated_path=annotated_path,
                cancel_token=cancel_token,
            )
            decision = self._post_approval_decision(
                approved=approved,
                reason=reason,
                is_pinned=is_pinned,
                is_keyboard=is_keyboard,
                driver=driver,
                front_pid=front_pid,
                front_name=front_name,
                annotated_path=annotated_path,
                is_cancelled_fn=_cancelled,
                drag_target_pid=drag_target_pid,
                drag_target_app_name=drag_target_app_name,
                drag_end_pid=end_pid,
                drag_end_app_name=end_name,
                point_checks=point_checks,
                point_check=point_check,
                drag_end_check=drag_end_check,
            )
        else:
            decision = SafetyDecision(
                allowed=True,
                dry_run=False,
                reason="auto-approved non-mutating action",
                annotated_path=annotated_path,
                target_pid=front_pid if is_pinned else None,
                target_app_name=front_name if is_pinned else None,
                require_non_terminal=is_keyboard,
                drag_target_pid=drag_target_pid,
                drag_target_app_name=drag_target_app_name,
                drag_end_pid=end_pid,
                drag_end_app_name=end_name,
                point_check=point_check,
                drag_end_check=drag_end_check,
            )
        if decision.allowed:
            self._update_input_state(action)
        self._write_audit(self._steps, action, decision)
        return decision

    def _can_defer_annotation(self, action: Action) -> bool:
        """Whether the annotated screenshot can be rendered off the critical path (no approval dialog needs it)."""
        mode = self.policy.mode
        if mode in ("super-access", "dry-run"):
            return True
        if mode == "supervised-auto":
            return self.sensitivity_reason(action) is None
        return False

    def flush_audit(self) -> None:
        """Wait for any background annotated-screenshot writes to finish."""
        pending = list(self._audit_futures)
        self._audit_futures.clear()
        for fut in pending:
            try:
                fut.result(timeout=5.0)
            except Exception:
                pass
        if self._audit_pool is not None:
            self._audit_pool.shutdown(wait=False)
            self._audit_pool = None

    def _write_annotated_frame(
        self,
        step_num: int,
        action: Action,
        frame: ScreenFrame | None,
        *,
        defer: bool = False,
    ) -> Path | None:
        if self.policy.audit_dir is None or frame is None:
            return None
        _ensure_safe_dir(self.policy.audit_dir)
        out = self.policy.audit_dir / f"step_{step_num:03d}_{action.kind}.jpg"
        if defer:
            raw = frame.image_bytes
            if self._audit_pool is None:
                self._audit_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hai-audit")

            def _save() -> None:
                write_private_bytes(out, annotate_action_frame(raw, action))

            self._audit_futures.append(self._audit_pool.submit(_save))
            return out
        write_private_bytes(out, annotate_action_frame(frame.image_bytes, action))
        return out

    def _write_audit(self, step_num: int, action: Action, decision: SafetyDecision) -> None:
        if self._audit_log_path is None:
            return
        # Never log typed plaintext, unknown/single-char keys, or raw intent text — log lengths only.
        entry = {
            "step": step_num,
            "timestamp_ms": int(time.time() * 1000),
            "kind": action.kind,
            "summary": action.redacted_summary(),
            "text_length": len(action.text or "") if action.kind == "type_text" else None,
            "intent_length": len(action.intent),
            "target_pid": decision.target_pid,
            "allowed": decision.allowed,
            "dry_run": decision.dry_run,
            "reason": escape_control_chars(decision.reason),
            "annotated_path": str(decision.annotated_path) if decision.annotated_path else None,
        }
        _append_private_line(self._audit_log_path, json.dumps(entry) + "\n")
