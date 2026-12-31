"""UI-agnostic, security-hardened controller for the Seadive desktop application."""

from __future__ import annotations

import base64
import os
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hai.agent.loop import (
    ACTION_SPEED_SETTLE_SEC,
    SHORTHAND_ACTIONS,
    AgentLoop,
    AgentProvider,
    AgentRunSummary,
    ProviderError,
    StepOutcome,
)
from hai.agent.memory import REMEMBERED, PastRequest
from hai.agent.shortcuts import SHORTHAND_WAIT_PREFIX, installed_apps, small_talk
from hai.agent.providers.cloud import (
    CHATGPT_URL,
    GEMINI_URL,
    ChatGPTProvider,
    ClaudeProvider,
    CloudProvider,
    GeminiProvider,
    list_cloud_models,
)
from hai.agent.providers.openai_compat import (
    OpenAICompatibleProvider,
    connect_early,
    list_openai_compatible_models,
    list_server_models,
    redact_url,
)
from hai import __version__
from hai.desktop import keychain, setup
from hai.desktop.config import CLOUD_PROVIDERS, DesktopConfig, default_config_path, default_sessions_dir, sanitize_base_url
from hai.desktop.housekeeping import delete_old_sessions, trim_log
from hai.desktop.updates import RELEASE_PAGE, newer_release
from hai.desktop.voice import MacOSSpeechRecognizer, MacOSVoiceSpeaker, is_voice_stop_command
from hai.driver.base import Action, ComputerDriver, ScreenFrame, escape_control_chars, format_text_for_prompt
from hai.driver.macos_local import (
    MacOSDiagnostics,
    MacOSLocalDriver,
    build_approval_terminal_guard,
    check_macos_environment,
)
from hai.driver.mock import MockDriver
from hai.paths import log_dir
from hai.safety.gate import (
    SafetyAbortError,
    SafetyGate,
    SafetyPolicy,
    current_confirmation_context,
    sanitize_intent_for_prompt,
    terminate_active_dialogs,
)

MAX_PREVIEW_IMAGE_BYTES = 2 * 1024 * 1024
MAX_TIMELINE_ITEMS = 120

MACOS_PRIVACY_PANES: dict[str, str] = {
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "screen_recording": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
    "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
    "speech": "x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition",
}


KEY_PAGES = {
    "claude": "https://platform.claude.com/settings/keys",
    "chatgpt": "https://platform.openai.com/api-keys",
    "gemini": "https://aistudio.google.com/apikey",
}
_KEY_VARIABLES = {
    "claude": ("ANTHROPIC_API_KEY",),
    "chatgpt": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


def _env_key(provider: str) -> str | None:
    return next((key for name in _KEY_VARIABLES[provider] if (key := os.environ.get(name))), None)


def _cloud_key(provider: str) -> str | None:
    if key := _env_key(provider):
        return key
    try:
        return keychain.load_secret(provider)
    except ImportError:
        return None


def _has_cloud_key(provider: str) -> bool:
    if provider not in CLOUD_PROVIDERS:
        return False
    try:
        return bool(_env_key(provider)) or keychain.has_secret(provider)
    except ImportError:
        return False


def _jpeg_bytes_to_data_url(raw: bytes | None) -> str | None:
    if not raw or len(raw) > MAX_PREVIEW_IMAGE_BYTES:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def _file_to_data_url(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        if path.is_symlink() or not path.is_file():
            return None
        size = path.stat().st_size
        if size <= 0 or size > MAX_PREVIEW_IMAGE_BYTES:
            return None
        return _jpeg_bytes_to_data_url(path.read_bytes())
    except OSError:
        return None


def _format_app_info(app_tuple: Any) -> dict[str, Any] | None:
    if not isinstance(app_tuple, tuple) or len(app_tuple) != 2:
        return None
    pid, name = app_tuple
    if pid is None and not name:
        return None
    return {
        "pid": int(pid) if pid is not None else None,
        "name": sanitize_intent_for_prompt(str(name or "unknown"), max_chars=80),
    }


def _diagnostics_to_dict(diag: MacOSDiagnostics) -> dict[str, Any]:
    scale: float | None = None
    if diag.display_bounds and diag.capture_pixel_size and diag.display_bounds.width > 0:
        scale = round(diag.capture_pixel_size[0] / diag.display_bounds.width, 2)
    return {
        "platform": sys.platform,
        "is_macos": diag.is_macos,
        "quartz_available": diag.quartz_available,
        "accessibility_trusted": diag.accessibility_trusted,
        "ax_focus_ok": diag.ax_focus_ok,
        "ax_focus_app": escape_control_chars(diag.ax_focus_app) if diag.ax_focus_app else None,
        "ax_focus_error": escape_control_chars(diag.ax_focus_error) if diag.ax_focus_error else None,
        "screencapture_available": diag.screencapture_available,
        "logical_display": (
            f"{diag.display_bounds.width:.0f}x{diag.display_bounds.height:.0f}"
            if diag.display_bounds is not None
            else None
        ),
        "capture_pixels": (
            f"{diag.capture_pixel_size[0]}x{diag.capture_pixel_size[1]}"
            if diag.capture_pixel_size is not None
            else None
        ),
        "retina_scale": scale,
        "notes": [escape_control_chars(n) for n in diag.notes],
        "ready_for_live_macos": bool(
            diag.is_macos
            and diag.quartz_available
            and diag.accessibility_trusted is True
            and diag.ax_focus_ok is True
            and diag.capture_pixel_size is not None
        ),
    }


@dataclass
class _PendingApproval:
    approval_id: str
    payload: dict[str, Any]
    target_pid: int | None
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool = False


class ApprovalBroker:
    """Single-slot, token-bound approval bridge between SafetyGate and the desktop HUD."""

    def __init__(
        self,
        *,
        timeout_sec: float = 120.0,
        on_change: Callable[[dict[str, Any] | None], None] | None = None,
        on_before_approve: Callable[[int | None], None] | None = None,
    ) -> None:
        self.timeout_sec = max(1.0, float(timeout_sec))
        self._on_change = on_change
        self._on_before_approve = on_before_approve
        self._lock = threading.Lock()
        self._pending: _PendingApproval | None = None

    def get_pending_payload(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._pending.payload) if self._pending is not None else None

    def request_approval(
        self,
        action: Action,
        reason: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Block the worker thread until the user clicks Approve/Deny, cancels, or times out."""
        if cancel_event is not None and cancel_event.is_set():
            return False

        ctx = current_confirmation_context()
        raw_reason = str(ctx.get("raw_reason") or reason)
        target_app = _format_app_info(ctx.get("target_app"))
        point_app = _format_app_info(ctx.get("point_app"))
        drop_target = _format_app_info(ctx.get("end_app"))
        has_point_lookup = bool(ctx.get("has_point_lookup"))
        annotated_path = ctx.get("annotated_path")
        annotated_image = _file_to_data_url(annotated_path if isinstance(annotated_path, Path) else None)

        # Preserve explicit "unknown" pointer / drop-target visibility (Audit Item 5 & 2).
        if action.kind in ("click", "scroll", "drag") and point_app is None and has_point_lookup:
            point_app = {"pid": None, "name": "unknown"}
        if action.kind == "drag" and drop_target is None and has_point_lookup:
            drop_target = {"pid": None, "name": "unknown"}

        approval_id = secrets.token_urlsafe(16)
        payload: dict[str, Any] = {
            "approval_id": approval_id,
            "action_kind": action.kind,
            "action_detail": action.detail_summary(),
            "full_text": format_text_for_prompt(action.text) if action.kind == "type_text" and action.text is not None else None,
            "text_length": len(action.text or "") if action.kind == "type_text" else None,
            "press_enter": bool(action.press_enter) if action.kind == "type_text" else False,
            "reason": escape_control_chars(raw_reason),
            "target_app": target_app,
            "point_app": point_app,
            "drop_target": drop_target,
            "model_intent": sanitize_intent_for_prompt(action.intent) if action.intent else None,
            "annotated_image": annotated_image,
            "created_at_ms": int(time.time() * 1000),
            "timeout_sec": self.timeout_sec,
        }
        target_pid = target_app["pid"] if target_app is not None else None
        pending = _PendingApproval(
            approval_id=approval_id,
            payload=payload,
            target_pid=target_pid,
        )

        with self._lock:
            if self._pending is not None:
                # Never allow overlapping approvals inside the desktop app.
                return False
            self._pending = pending

        self._notify(dict(payload))
        deadline = time.monotonic() + self.timeout_sec
        try:
            while not pending.event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                pending.event.wait(min(0.05, remaining))
            if cancel_event is not None and cancel_event.is_set():
                return False
            return bool(pending.approved)
        finally:
            cleared = False
            with self._lock:
                if self._pending is pending:
                    self._pending = None
                    cleared = True
            if cleared:
                self._notify(None)

    def resolve(self, approval_id: str, approved: bool) -> bool:
        """Resolve the active approval iff `approval_id` matches the pending cryptographic token."""
        if not isinstance(approval_id, str) or not approval_id:
            return False
        before_approve_pid: int | None = None
        should_yield = False
        with self._lock:
            pending = self._pending
            if pending is None:
                return False
            if not secrets.compare_digest(pending.approval_id, approval_id):
                return False
            pending.approved = bool(approved)
            before_approve_pid = pending.target_pid
            should_yield = bool(approved)
            self._pending = None

        # Clear ephemeral text from UI BEFORE waking SafetyGate.
        self._notify(None)
        if should_yield and self._on_before_approve is not None:
            try:
                self._on_before_approve(before_approve_pid)
            except Exception:
                pass
        pending.event.set()
        return True

    def cancel_all(self) -> None:
        with self._lock:
            pending = self._pending
            self._pending = None
        if pending is not None:
            pending.approved = False
            pending.event.set()
            self._notify(None)

    def _notify(self, payload: dict[str, Any] | None) -> None:
        if self._on_change is not None:
            try:
                self._on_change(payload)
            except Exception:
                pass


@dataclass
class DesktopWindowHooks:
    """Optional callbacks connecting DesktopController to the native pywebview window."""

    on_state_change: Callable[[dict[str, Any]], None] | None = None
    on_set_hud_mode: Callable[[bool, bool], None] | None = None
    on_yield_focus: Callable[[int | None], None] | None = None
    on_set_hide_from_capture: Callable[[bool], None] | None = None
    on_hotkey_changed: Callable[[str], None] | None = None
    seconds_since_user_input: Callable[[], float] | None = None
    on_quit: Callable[[], None] | None = None
    on_minimize: Callable[[], None] | None = None
    # A task is done: show the bar with the cursor in its field.
    on_ready: Callable[[], None] | None = None
    # Status text for Seadive's on-screen pointer (None hides it) and the points it is about to use.
    on_pointer: Callable[[str | None, list[tuple[float, float]]], None] | None = None


READY_WAIT_SEC = 10.0  # How long to wait for a pause in the user's typing before the bar takes the focus again.

POINTER_LABELS = {
    "session_started": "Starting…",
    "model_thinking": "Thinking…",
    "waiting_mouse": "Waiting for you…",
    "waiting_lock": "Waiting…",
}
_ACTION_LABELS = {
    "click": "Clicking…", "drag": "Dragging…", "scroll": "Scrolling…", "type_text": "Typing…",
    "press_key": "Pressing a key…", "hotkey": "Using a shortcut…", "menu": "Using a menu…", "open": "Opening…", "wait": "Waiting…",
    "quit_app": "Closing…", "minimize_app": "Minimizing…", "hide_app": "Hiding…",
}  # fmt: skip


def pointer_label(action: Action) -> str:
    """Short status for the pointer. Never shows typed text."""
    if action.raw_name in ("open_app", "open_website"):
        if action.kind == "wait" and not action.intent.startswith(SHORTHAND_WAIT_PREFIX):
            return "Opening…"
        name = action.intent.removeprefix(SHORTHAND_WAIT_PREFIX).removeprefix("Open ").removeprefix("Go to ")
        name = escape_control_chars(name.split(" and searched for ")[0])
        return f"Opening {name if len(name) <= 28 else name[:27] + '…'}" + ("…" if len(name) <= 28 else "")
    return _ACTION_LABELS.get(action.kind, "Working…")


def keep_screen_on() -> Callable[[], None] | None:
    """Keep the screen from going dark while Seadive works. Returns what ends it."""
    if sys.platform != "darwin":
        return None
    try:
        from Foundation import NSProcessInfo

        idle_display_sleep_disabled, user_initiated = 1 << 40, 0x00FFFFFF
        process = NSProcessInfo.processInfo()
        activity = process.beginActivityWithOptions_reason_(idle_display_sleep_disabled | user_initiated, "Seadive is doing a task")
        return lambda: process.endActivity_(activity)
    except Exception:
        return None


def stop_message(reason: str | None, last_step: str | None) -> str:
    """Why a run ended early, in plain words."""
    reason = (reason or "").strip()
    if not reason or "stopped by user" in reason:
        return "Stopped."
    if "mouse takeover" in reason:
        return "Paused because you moved the mouse."
    if "Stuck-loop" in reason and "typing" in reason:
        return "I got stuck: my typing did not show up, so no text field seems to be selected."
    if "Stuck-loop" in reason:
        step = f" The step was: {last_step.strip().rstrip('.')}." if last_step and last_step.strip() else ""
        return f"I got stuck: I repeated the same step and nothing changed.{step}"
    return reason[0].upper() + reason[1:]


class DesktopController:
    """Thread-safe controller backing the Seadive desktop application JS bridge."""

    def __init__(
        self,
        *,
        config_path: Path | None = None,
        sessions_dir: Path | None = None,
        window_hooks: DesktopWindowHooks | None = None,
        driver_factory: Callable[[str, int], ComputerDriver] | None = None,
        provider_factory: Callable[[DesktopConfig, str | None], AgentProvider] | None = None,
        list_models_fn: Callable[..., list[str]] = list_openai_compatible_models,
        diagnostics_fn: Callable[..., MacOSDiagnostics] = check_macos_environment,
        open_cmd_fn: Callable[[list[str]], Any] | None = None,
        speech_recognizer: MacOSSpeechRecognizer | None = None,
        voice_speaker: MacOSVoiceSpeaker | None = None,
        approval_timeout_sec: float = 120.0,
        startup_focus_wait_sec: float = 15.0,
        refocus_wait_sec: float = 2.5,
        protected_pids: frozenset[int] | None = None,
        initial_hud_collapsed: bool = False,
    ) -> None:
        self.config_path = config_path if config_path is not None else default_config_path()
        self.sessions_dir = sessions_dir if sessions_dir is not None else default_sessions_dir()
        self.window_hooks = window_hooks or DesktopWindowHooks()
        self._driver_factory = driver_factory or self._default_driver_factory
        self._provider_factory = provider_factory or self._default_provider_factory
        self._list_models = list_models_fn
        self._list_cloud_models = list_cloud_models
        self._diagnostics_fn = diagnostics_fn
        self._open_cmd = open_cmd_fn or self._default_open_cmd
        self._startup_focus_wait_sec = float(startup_focus_wait_sec)
        self._refocus_wait_sec = float(refocus_wait_sec)
        self._protected_pids = (
            protected_pids if protected_pids is not None else frozenset({os.getpid()})
        )

        self._lock = threading.RLock()
        self._config = DesktopConfig.load(self.config_path)
        self._session_api_key: str | None = None
        self._update: dict[str, str] | None = None  # A newer release.
        self._setup_busy = ""  # The step of the setup that is running.
        self._setup_error = ""
        self._tidied_at = float("-inf")
        self.crash_report: Path | None = None  # Written when Seadive crashed the last time.
        self._running = False
        self._hud_collapsed = bool(initial_hud_collapsed)
        self._hud_pinned = bool(initial_hud_collapsed)
        self._status = "idle"
        self._status_detail = "Ready"
        self._current_goal = ""
        self._current_turn = 0
        self._current_steps = 0
        self._last_result: dict[str, Any] | None = None
        self._latest_image: str | None = None
        self._latest_image_caption: str = ""
        self._timeline: list[dict[str, Any]] = []
        self._chat_messages: list[dict[str, Any]] = []
        self._past_requests: list[PastRequest] = []  # For follow-ups; only kept while Seadive is open.
        self._steering_queue: list[str] = []
        self._audit_dir: Path | None = None
        self._cancel_event: threading.Event | None = None
        self._active_driver: ComputerDriver | None = None
        self._opened_something = False  # Since the pointer last moved to where the work is.
        self._worker_thread: threading.Thread | None = None

        self._recognizer = speech_recognizer or MacOSSpeechRecognizer()
        self._speaker = voice_speaker or MacOSVoiceSpeaker(enabled=self._config.voice_replies)
        self._voice_listening = False
        self._voice_partial = ""
        self._by_voice = False  # The current task was spoken, so the next one probably is too.
        self._voice_epoch = 0  # Counts what the user does, so an older wish to open the microphone is dropped.
        avail_ok, avail_msg = self._recognizer.is_available()
        self._voice_available = bool(avail_ok)
        self._voice_status = avail_msg

        self._broker = ApprovalBroker(
            timeout_sec=approval_timeout_sec,
            on_change=self._on_approval_change,
            on_before_approve=self._on_before_approve,
        )

    @staticmethod
    def _default_driver_factory(driver_name: str, display_index: int) -> ComputerDriver:
        if driver_name == "mock":
            return MockDriver()
        if driver_name == "macos":
            # Without the cursor drawn, one screenshot serves both the model and stuck detection.
            return MacOSLocalDriver(display_index=display_index, include_cursor=False)
        raise ValueError(f"Unknown driver: {driver_name!r}")

    @staticmethod
    def _default_provider_factory(cfg: DesktopConfig, session_api_key: str | None) -> AgentProvider:
        if cfg.provider in ("lmstudio", "openai-compat"):
            api_key = session_api_key if session_api_key else os.environ.get("HAI_LLM_API_KEY")
            return OpenAICompatibleProvider(
                base_url=cfg.base_url,
                model=cfg.model or None,
                api_key=api_key,
                timeout_sec=cfg.timeout_sec,
                thinking=cfg.local_thinking(),
                custom_instructions=cfg.custom_instructions,
            )
        if cfg.provider in CLOUD_PROVIDERS:
            return {"claude": ClaudeProvider, "chatgpt": ChatGPTProvider, "gemini": GeminiProvider}[cfg.provider](
                model=cfg.model or None,
                effort=cfg.cloud_effort(),
                api_key=_cloud_key(cfg.provider),
                timeout_sec=cfg.timeout_sec,
                custom_instructions=cfg.custom_instructions,
            )
        raise ValueError(f"Unsupported provider: {cfg.provider!r}")

    @staticmethod
    def _default_open_cmd(cmd: list[str]) -> None:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _next_session_dir(self, prefix: str) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        suffix = secrets.token_hex(2)
        return self.sessions_dir / f"{prefix}-{stamp}-{suffix}"

    def _append_chat(self, role: str, text: str, *, meta: str | None = None, tone: str = "normal") -> None:
        cleaned = "\n".join(escape_control_chars(line) for line in str(text).splitlines()).strip()
        if not cleaned:
            return
        entry: dict[str, Any] = {
            "id": secrets.token_hex(4),
            "role": role,
            "text": cleaned,
            "meta": escape_control_chars(meta) if meta else None,
            "tone": tone,
            "timestamp_ms": int(time.time() * 1000),
        }
        self._chat_messages.append(entry)
        if len(self._chat_messages) > 80:
            self._chat_messages = self._chat_messages[-80:]

    def _emit_state(self) -> None:
        cb = self.window_hooks.on_state_change
        if cb is not None:
            try:
                cb(self.get_state())
            except Exception:
                pass

    def _update_window_hud(self, collapsed: bool, has_approval: bool) -> None:
        cb = self.window_hooks.on_set_hud_mode
        if cb is not None:
            try:
                cb(collapsed, has_approval)
            except Exception:
                pass

    def _on_approval_change(self, payload: dict[str, Any] | None) -> None:
        should_speak = False
        action_kind = "action"
        with self._lock:
            collapsed = self._hud_collapsed
            if payload is not None:
                action_kind = str(payload.get("action_kind", "action"))
                self._status = "awaiting_approval"
                self._status_detail = f"Approve {action_kind}?"
                should_speak = True
                if payload.get("annotated_image"):
                    self._latest_image = payload["annotated_image"]
                    self._latest_image_caption = f"Pending approval: {action_kind}"
            elif self._running:
                self._status = "running"
                self._status_detail = "Executing approved action..."
        self._update_window_hud(collapsed, payload is not None)
        self._emit_state()
        if should_speak:
            self._speaker.speak(f"Approval required for {action_kind.replace('_', ' ')}")

    def _on_before_approve(self, target_pid: int | None) -> None:
        cb = self.window_hooks.on_yield_focus
        if cb is not None:
            try:
                cb(target_pid)
            except Exception:
                pass

    def get_bootstrap(self) -> dict[str, Any]:
        """Initial payload for the desktop frontend."""
        diag = self.check_environment()
        return {
            "config": self._config.to_dict(),
            "diagnostics": diag,
            "state": self.get_state(),
            "has_env_llm_key": bool(os.environ.get("HAI_LLM_API_KEY")),
            "has_cloud_key": _has_cloud_key(self._config.provider),
            "version": __version__,
            "has_session_api_key": bool(self._session_api_key),
            "pid": os.getpid(),
        }

    def get_state(self) -> dict[str, Any]:
        """Return a thread-safe, redacted UI state snapshot."""
        with self._lock:
            pending = self._broker.get_pending_payload()
            return {
                "running": self._running,
                "update": self._update["version"] if self._update else "",
                "crashed": self.crash_report is not None,
                "mode": self._config.mode,
                "action_speed": self._config.action_speed,
                "voice_replies": self._config.voice_replies,
                "mouse_takeover_stop": self._config.mouse_takeover_stop,
                "summon_hotkey": self._config.summon_hotkey,
                "start_in_pill": self._config.start_in_pill,
                "voice_listening": self._voice_listening,
                "voice_partial": escape_control_chars(self._voice_partial),
                "voice_available": self._voice_available,
                "voice_status": escape_control_chars(self._voice_status),
                "hud_collapsed": self._hud_collapsed,
                "hud_pinned": self._hud_pinned,
                "status": self._status,
                "status_detail": escape_control_chars(self._status_detail),
                "goal": escape_control_chars(self._current_goal),
                "turn": self._current_turn,
                "steps": self._current_steps,
                "last_result": dict(self._last_result) if self._last_result is not None else None,
                "latest_image": self._latest_image,
                "latest_image_caption": escape_control_chars(self._latest_image_caption),
                "timeline": list(self._timeline),
                "chat_messages": list(self._chat_messages),
                "pending_approval": pending,
                "audit_dir": str(self._audit_dir) if self._audit_dir is not None else None,
            }

    def check_environment(self) -> dict[str, Any]:
        try:
            diag = self._diagnostics_fn(test_capture=True)
            return _diagnostics_to_dict(diag)
        except Exception as exc:
            return {
                "platform": sys.platform,
                "is_macos": sys.platform == "darwin",
                "quartz_available": False,
                "accessibility_trusted": None,
                "ax_focus_ok": False,
                "ax_focus_app": None,
                "ax_focus_error": escape_control_chars(str(exc)),
                "screencapture_available": False,
                "logical_display": None,
                "capture_pixels": None,
                "retina_scale": None,
                "notes": [escape_control_chars(f"Diagnostics failed: {exc}")],
                "ready_for_live_macos": False,
            }

    def prepare(self) -> None:
        """Get the text recognition and the local model ready in the background, so the first task starts faster."""
        with self._lock:
            cfg = DesktopConfig.from_dict(self._config.to_dict())
            api_key = self._session_api_key

        def _prepare() -> None:
            try:
                if cfg.driver == "macos" and sys.platform == "darwin":
                    MacOSLocalDriver.prepare_reading()
                if cfg.provider == "lmstudio":  # Never spend anything on a paid service.
                    provider = self._provider_factory(cfg, api_key)
                    if isinstance(provider, OpenAICompatibleProvider):
                        provider.installed_apps_fn = installed_apps
                        provider.warm_up()
                elif cfg.provider in CLOUD_PROVIDERS and (api_key or _has_cloud_key(cfg.provider)):
                    # Free connection + model-list warmup (sends no LLM generation request).
                    provider = self._provider_factory(cfg, api_key)
                    if isinstance(provider, CloudProvider):
                        provider.get_ready()
            except Exception:
                pass  # It is only for speed.

        threading.Thread(target=_prepare, name="hai-prepare", daemon=True).start()

    def get_ready(self) -> dict[str, Any]:
        """The user has begun to type, so connect to the service that will be asked. Nothing is sent to it yet."""
        service = {"chatgpt": (CHATGPT_URL, ChatGPTProvider), "gemini": (GEMINI_URL, GeminiProvider)}.get(self._config.provider)
        if service is not None:
            threading.Thread(target=connect_early, args=(service[0], service[1].connections), name="hai-connect", daemon=True).start()
        return {"ok": True}

    def tidy_up(self) -> None:
        """Delete old screenshots and shorten the log, at most once a day."""
        now = time.monotonic()
        if now - self._tidied_at < 86_400:
            return
        self._tidied_at = now
        keep_days = self._config.keep_days

        def _tidy() -> None:
            delete_old_sessions(self.sessions_dir, keep_days)
            trim_log(log_dir() / "desktop.log")

        threading.Thread(target=_tidy, name="hai-tidy", daemon=True).start()

    def check_for_update(self) -> None:
        if not self._config.check_updates:
            return

        def _check() -> None:
            update = newer_release()
            with self._lock:
                self._update = update
            if update:
                self._emit_state()

        threading.Thread(target=_check, name="hai-update", daemon=True).start()

    def open_update(self) -> dict[str, Any]:
        with self._lock:
            page = self._update["url"] if self._update else RELEASE_PAGE
        self._open_cmd(["open", page])
        return {"ok": True}

    def open_crash_report(self) -> dict[str, Any]:
        if self.crash_report is None or not self.crash_report.is_file():
            return {"ok": False, "error": "There is no crash report."}
        self._open_cmd(["open", "-R", str(self.crash_report)])
        return {"ok": True}

    def setup_status(self) -> dict[str, Any]:
        """What is still missing before Seadive can work: permissions of macOS, and a model."""
        with self._lock:
            cfg, key = self._config, self._session_api_key or os.environ.get("HAI_LLM_API_KEY")
            busy, error = self._setup_busy, self._setup_error
        if name := CLOUD_PROVIDERS.get(cfg.provider):
            step = None if _has_cloud_key(cfg.provider) else {"step": "", "text": f"Enter your {name} key under More.", "button": ""}
        else:
            models = list_server_models(cfg.base_url, api_key=key)
            step = setup.next_model_step(cfg.base_url, models, setup.lms_command() is not None)
        return {"diagnostics": self.check_environment(), "model": step, "busy": busy, "error": error}

    def run_setup_step(self, step: str) -> dict[str, Any]:
        """Start one step of the setup in the background. The page asks for the status until it is done."""
        with self._lock:
            if self._setup_busy:
                return {"ok": False, "error": "This is still running."}
            self._setup_busy, self._setup_error = str(step), ""

        def _run() -> None:
            try:
                error = setup.run_step(str(step), lambda url: self._open_cmd(["open", url]))
            except Exception as exc:
                error = f"That did not work ({type(exc).__name__})."
            with self._lock:
                self._setup_busy, self._setup_error = "", error or ""

        threading.Thread(target=_run, name="hai-setup", daemon=True).start()
        return {"ok": True}

    def reopen_app(self) -> dict[str, Any]:
        """Quit and open Seadive again: macOS lets an app see the screen only after a new start."""
        bundle = Path(sys.executable).parents[2] if getattr(sys, "frozen", False) else Path.home() / "Applications" / "Seadive.app"
        if bundle.suffix != ".app" or not bundle.is_dir():
            return {"ok": False, "error": "Please quit Seadive and open it again."}
        script = 'while /bin/kill -0 "$0" 2>/dev/null; do /bin/sleep 0.2; done; exec /usr/bin/open "$1"'
        self._open_cmd(["/bin/sh", "-c", script, str(os.getpid()), str(bundle)])
        return self.quit_app()

    def save_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist non-secret config; store optional session API key in memory only."""
        if not isinstance(patch, dict):
            return {"ok": False, "error": "Invalid settings payload."}

        with self._lock:
            if "api_key" in patch:
                raw_key = patch.get("api_key")
                if raw_key is None or str(raw_key).strip() == "":
                    self._session_api_key = None
                else:
                    key_str = str(raw_key)
                    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in key_str):
                        return {"ok": False, "error": "API key cannot contain control characters or newlines."}
                    self._session_api_key = key_str.strip()

            if "cloud_key" in patch:
                service = str(patch.get("provider", self._config.provider))
                cloud_key = str(patch.get("cloud_key") or "").strip()
                if service not in CLOUD_PROVIDERS or not (cloud_key.isascii() and cloud_key.isprintable()) or " " in cloud_key or len(cloud_key) > 300:
                    return {"ok": False, "error": "This does not look like a key."}
                try:
                    keychain.save_secret(service, cloud_key)
                except (OSError, ImportError) as exc:
                    return {"ok": False, "error": escape_control_chars(str(exc))}

            clean_patch = {k: v for k, v in patch.items() if k not in ("api_key", "cloud_key")}
            try:
                updated = DesktopConfig.from_dict(
                    clean_patch,
                    base=self._config,
                    strict_url="base_url" in clean_patch,
                )
                updated.save(self.config_path)
            except (ValueError, OSError, SafetyAbortError) as exc:
                return {"ok": False, "error": escape_control_chars(str(exc))}

            self._config = updated
            self._speaker.set_enabled(updated.voice_replies)
            hide_cb = self.window_hooks.on_set_hide_from_capture
            if hide_cb is not None:
                try:
                    hide_cb(updated.hide_from_capture)
                except Exception:
                    pass
            hk_cb = self.window_hooks.on_hotkey_changed
            if hk_cb is not None:
                try:
                    hk_cb(updated.summon_hotkey)
                except Exception:
                    pass

            res = {
                "ok": True,
                "config": updated.to_dict(),
                "has_session_api_key": bool(self._session_api_key),
                "has_cloud_key": _has_cloud_key(updated.provider),
            }
        self._emit_state()
        return res

    def test_connection(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 10.0,
    ) -> dict[str, Any]:
        """Verify reachability of the LAN LM Studio / OpenAI-compatible server and list models."""
        if self._config.provider in CLOUD_PROVIDERS:
            return self._test_cloud(self._config.provider)
        with self._lock:
            raw_url = base_url if base_url is not None else self._config.base_url
            effective_key = (
                api_key.strip()
                if isinstance(api_key, str) and api_key.strip()
                else (self._session_api_key or os.environ.get("HAI_LLM_API_KEY"))
            )
        try:
            clean_url = sanitize_base_url(str(raw_url))
        except ValueError as exc:
            return {"ok": False, "models": [], "error": escape_control_chars(str(exc))}

        safe_url = escape_control_chars(redact_url(clean_url))
        try:
            models = self._list_models(
                clean_url,
                api_key=effective_key,
                timeout_sec=max(2.0, min(30.0, float(timeout_sec))),
            )
        except (ProviderError, ValueError) as exc:
            return {
                "ok": False,
                "models": [],
                "base_url": safe_url,
                "error": escape_control_chars(str(exc)),
            }
        except Exception as exc:
            return {
                "ok": False,
                "models": [],
                "base_url": safe_url,
                "error": escape_control_chars(f"Connection failed: {exc}"),
            }

        return {
            "ok": True,
            "models": [escape_control_chars(m) for m in models],
            "base_url": safe_url,
            "error": None,
        }

    def _test_cloud(self, provider: str) -> dict[str, Any]:
        try:
            models = self._list_cloud_models(provider, _cloud_key(provider))
        except (ProviderError, ValueError) as exc:
            return {"ok": False, "models": [], "error": escape_control_chars(str(exc))}
        except Exception as exc:
            return {"ok": False, "models": [], "error": f"Connection failed ({type(exc).__name__})."}
        note = GeminiProvider.note_about(self._config.model or "") if provider == "gemini" else ""
        return {"ok": True, "models": [escape_control_chars(m) for m in models], "error": None, "note": escape_control_chars(note)}

    def open_key_page(self) -> dict[str, Any]:
        """Open the page where the user can make a key for the chosen service."""
        if (page := KEY_PAGES.get(self._config.provider)) is None:
            return {"ok": False, "error": "A local model needs no key."}
        self._open_cmd(["open", page])
        return {"ok": True}

    def open_privacy_settings(self, pane: str) -> dict[str, Any]:
        """Open an allowlisted macOS Privacy & Security System Settings pane."""
        url = MACOS_PRIVACY_PANES.get(str(pane))
        if not url:
            return {"ok": False, "error": "Unsupported privacy settings pane."}
        if sys.platform != "darwin":
            return {"ok": False, "error": "System Settings shortcuts are only available on macOS."}
        try:
            setup.ask_macos_for(str(pane))
        except Exception:
            pass  # The user can still add Seadive with the + button there.
        try:
            self._open_cmd(["open", url])
            return {"ok": True}
        except OSError as exc:
            return {"ok": False, "error": escape_control_chars(str(exc))}

    def open_audit_folder(self) -> dict[str, Any]:
        """Open the current session's verified audit folder in Finder/file manager."""
        with self._lock:
            audit_dir = self._audit_dir
        if audit_dir is None or audit_dir.is_symlink() or not audit_dir.is_dir():
            return {"ok": False, "error": "No session audit folder available yet."}
        cmd = ["open", str(audit_dir)] if sys.platform == "darwin" else ["xdg-open", str(audit_dir)]
        try:
            self._open_cmd(cmd)
            return {"ok": True, "path": str(audit_dir)}
        except OSError as exc:
            return {"ok": False, "error": escape_control_chars(str(exc))}

    def toggle_hud(self, collapsed: bool) -> dict[str, Any]:
        with self._lock:
            self._hud_collapsed = bool(collapsed)
            self._hud_pinned = bool(collapsed)
            has_approval = self._broker.get_pending_payload() is not None
        self._update_window_hud(self._hud_collapsed, has_approval)
        self._emit_state()
        return {"ok": True, "hud_collapsed": self._hud_collapsed, "hud_pinned": self._hud_pinned}

    def quit_app(self) -> dict[str, Any]:
        """Stop any run, then close the window (the command bar has no title bar to close it with)."""
        self.stop_run()
        if self.window_hooks.on_quit is not None:
            self.window_hooks.on_quit()
        return {"ok": True}

    def minimize_bar(self) -> dict[str, Any]:
        """Hide the command bar behind the pointer again while Seadive works."""
        if self.window_hooks.on_minimize is not None:
            self.window_hooks.on_minimize()
        return {"ok": True}

    def clear_chat(self) -> dict[str, Any]:
        with self._lock:
            self._chat_messages = []
            self._past_requests = []
            collapsed = self._hud_collapsed
            has_approval = self._broker.get_pending_payload() is not None
        if collapsed:
            self._update_window_hud(True, has_approval)
        self._emit_state()
        return {"ok": True}

    def _drain_steering(self) -> list[str]:
        with self._lock:
            if not self._steering_queue:
                return []
            items = list(self._steering_queue)
            self._steering_queue.clear()
            return items

    def steer_run(self, text: str) -> dict[str, Any]:
        """Inject a live mid-run steering instruction without restarting the agent session."""
        cleaned = escape_control_chars(str(text or "")).strip()
        if not cleaned:
            return {"ok": False, "error": "Steering instruction cannot be empty."}
        with self._lock:
            if not self._running:
                return {"ok": False, "error": "No active run to steer."}
            if is_voice_stop_command(cleaned):
                should_stop = True
            else:
                should_stop = False
                self._steering_queue.append(cleaned)
                self._append_chat("user", cleaned, meta="Live steer")
                self._status_detail = f"Steering: {cleaned[:80]}"
        if should_stop:
            self.stop_run()
            return {"ok": True, "stopped": True}
        self._emit_state()
        return {"ok": True, "steered": True}

    def submit_command(
        self,
        text: str,
        *,
        from_hud: bool = True,
        mode: str | None = None,
        by_voice: bool = False,
    ) -> dict[str, Any]:
        """Skydive unified command bar handler: starts a new run when idle, steers live when running."""
        cleaned = str(text or "").strip()
        if not cleaned:
            return {"ok": False, "error": "Please enter or speak a command."}
        with self._lock:
            running = self._running
        if running:
            if is_voice_stop_command(cleaned):
                self.stop_run()
                return {"ok": True, "stopped": True}
            if by_voice:
                with self._lock:
                    self._by_voice = True
            return self.steer_run(cleaned)
        payload: dict[str, Any] = {"goal": cleaned, "from_hud": bool(from_hud), "by_voice": bool(by_voice)}
        if mode:
            payload["mode"] = mode
        return self.start_run(payload)

    def toggle_voice(self) -> dict[str, Any]:
        """Toggle Apple on-device Speech recognition (commits current speech when stopped)."""
        with self._lock:
            self._voice_epoch += 1
        if self._recognizer.is_listening:
            committed = self._recognizer.stop_listening(commit=True)
            return {"ok": True, "listening": False, "transcript": escape_control_chars(committed)}

        self._speaker.stop()
        self.get_ready()

        def _on_partial(text: str) -> None:
            with self._lock:
                self._voice_partial = text
                self._status_detail = f"Listening: {text[:80]}"
            self._emit_state()

        def _on_state(active: bool) -> None:
            with self._lock:
                self._voice_listening = bool(active)
                if not active:
                    self._voice_partial = ""
                    if not self._running and self._status == "listening":
                        self._status = "idle"
                        self._status_detail = "Ready"
                elif not self._running:
                    self._status = "listening"
                    self._status_detail = "Listening (speak now, pause to send)..."
            self._emit_state()

        def _on_error(err: str) -> None:
            with self._lock:
                self._voice_status = err
                self._voice_listening = False
                self._voice_partial = ""
            self._emit_state()

        def _on_final(transcript: str) -> None:
            cleaned = transcript.strip()
            if not cleaned:
                return
            with self._lock:
                in_hud = self._hud_collapsed
                running = self._running
            if running and is_voice_stop_command(cleaned):
                self.stop_run()
                self._speaker.speak("Stopped.")
                return
            res = self.submit_command(cleaned, from_hud=in_hud, by_voice=True)
            if not res.get("ok") and res.get("error"):
                with self._lock:
                    self._voice_status = str(res["error"])
                self._emit_state()

        ok, msg = self._recognizer.start_listening(
            on_partial=_on_partial,
            on_final=_on_final,
            on_error=_on_error,
            on_state=_on_state,
        )
        with self._lock:
            self._voice_status = msg
        self._emit_state()
        return {"ok": ok, "listening": ok, "message": escape_control_chars(msg)}

    def _ready_for_next(self) -> None:
        """Get the bar ready for the next task: cursor in its field, and the microphone open if the last task was spoken."""
        with self._lock:
            epoch, by_voice = self._voice_epoch, self._by_voice

        def _wanted() -> bool:
            with self._lock:
                return epoch == self._voice_epoch and not self._running

        def _get_ready() -> None:
            idle_fn, focus = self.window_hooks.seconds_since_user_input, self.window_hooks.on_ready
            deadline = time.monotonic() + READY_WAIT_SEC
            # Someone who types elsewhere must not find the rest of the word in Seadive.
            while (busy := focus is not None and idle_fn is not None and idle_fn() < 1.0) and _wanted() and time.monotonic() < deadline:
                time.sleep(0.1)
            if focus is not None and not busy and _wanted():
                focus()
            if not by_voice:
                return
            quiet = self._speaker.wait_until_quiet()  # Else Seadive would hear itself.
            time.sleep(0.3)  # The last sound is still in the room.
            if quiet and _wanted() and not self._recognizer.is_listening:
                self.toggle_voice()

        threading.Thread(target=_get_ready, name="hai-ready", daemon=True).start()

    def stop_voice(self, commit: bool = False) -> dict[str, Any]:
        with self._lock:
            self._voice_epoch += 1
        text = self._recognizer.stop_listening(commit=bool(commit))
        with self._lock:
            self._voice_listening = False
            self._voice_partial = ""
        self._emit_state()
        return {"ok": True, "transcript": escape_control_chars(text)}

    def run_demo_dry_run(self) -> dict[str, Any]:
        """Run a zero-input crosshair + drag preview immediately and display the overlays."""
        with self._lock:
            if self._running:
                return {"ok": False, "error": "A run is already active. Stop it before running the demo."}
            cfg = DesktopConfig.from_dict(self._config.to_dict())

        driver_name = cfg.driver if (cfg.driver == "macos" and sys.platform == "darwin") else "mock"
        audit_dir = self._next_session_dir("demo-dry-run")
        try:
            driver = self._driver_factory(driver_name, cfg.display_index)
            gate = SafetyGate(policy=SafetyPolicy(mode="dry-run", audit_dir=audit_dir))
            gate.start_session()
            frame = driver.screenshot(max_width=cfg.screenshot_width())
            demo_actions = [
                Action(kind="click", x=700, y=275, intent="Demo crosshair: Submit button"),
                Action(
                    kind="drag",
                    x=250,
                    y=275,
                    end_x=700,
                    end_y=275,
                    intent="Demo drag arrow: Input box to Submit",
                ),
            ]
            items: list[dict[str, Any]] = []
            latest_img: str | None = _jpeg_bytes_to_data_url(frame.image_bytes)
            for idx, action in enumerate(demo_actions, start=1):
                decision = gate.evaluate(action, driver=driver, latest_frame=frame)
                ann = _file_to_data_url(decision.annotated_path)
                if ann:
                    latest_img = ann
                items.append(
                    {
                        "step": idx,
                        "turn": 1,
                        "kind": action.kind,
                        "summary": action.redacted_summary(),
                        "status": "dry-run",
                        "reason": escape_control_chars(decision.reason),
                        "annotated_image": ann,
                    }
                )
        except Exception as exc:
            return {"ok": False, "error": escape_control_chars(str(exc))}

        with self._lock:
            self._audit_dir = audit_dir
            self._timeline = items
            self._latest_image = latest_img
            self._latest_image_caption = "Demo dry-run overlay (zero input injected)"
            self._status = "completed"
            self._status_detail = "Demo dry-run completed (zero input injected)"
            self._current_steps = len(items)
            self._current_turn = 1
            self._last_result = {
                "completed": True,
                "aborted_reason": None,
                "final_text": "Rendered 2 dry-run overlays without injecting input.",
                "audit_dir": str(audit_dir),
            }
        self._emit_state()
        return {"ok": True, "state": self.get_state()}

    def start_run(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start an Observe -> Reason -> SafetyGate -> Act session on a background worker thread."""
        req = params if isinstance(params, dict) else {}
        goal = str(req.get("goal", "")).strip()
        if not goal:
            return {"ok": False, "error": "Please enter a goal for Seadive before starting."}

        # Apply any inline config updates safely first.
        cfg_patch = {k: v for k, v in req.items() if k not in ("goal", "from_hud", "by_voice")}
        if cfg_patch:
            save_res = self.save_config(cfg_patch)
            if not save_res.get("ok"):
                return save_res

        with self._lock:
            if self._running:
                return {"ok": False, "error": "A session is already running."}
            cfg = DesktopConfig.from_dict(self._config.to_dict())
            api_key = self._session_api_key

            if cfg.driver == "macos" and sys.platform != "darwin":
                return {
                    "ok": False,
                    "error": "macOS driver is unavailable on this OS. Switch Driver to Mock Sandbox to test here.",
                }

            try:
                driver = self._driver_factory(cfg.driver, cfg.display_index)
                provider = self._provider_factory(cfg, api_key)
                if isinstance(provider, OpenAICompatibleProvider):
                    provider.front_app_fn = lambda: self._target_app_name(driver)
                    provider.installed_apps_fn = installed_apps
                    provider.screen_items_fn = getattr(driver, "get_screen_items", None)
                    if prepare := getattr(driver, "prepare_reading", None):
                        threading.Thread(target=prepare, daemon=True).start()
                    provider.focused_field_fn = getattr(driver, "get_focused_field", None)
                    provider.new_command_fn = getattr(driver, "get_new_command", None)
                    provider.menu_commands_fn = getattr(driver, "get_menu_commands", None)
                    provider.make_room_fn = getattr(driver, "make_room", None)
                    provider.running_apps_fn = getattr(driver, "get_running_apps", None)
                    provider.past_requests = list(self._past_requests)
                if isinstance(provider, CloudProvider):
                    threading.Thread(target=provider.get_ready, daemon=True).start()
            except (ProviderError, ValueError, RuntimeError) as exc:
                return {"ok": False, "error": escape_control_chars(str(exc))}

            self.tidy_up()
            audit_dir = self._next_session_dir(cfg.mode)
            cancel_event = threading.Event()
            self._running = True
            self._by_voice = req.get("by_voice") is True
            self._voice_epoch += 1
            self._cancel_event = cancel_event
            self._active_driver = driver
            self._audit_dir = audit_dir
            self._current_goal = goal
            self._current_turn = 0
            self._current_steps = 0
            self._timeline = []
            self._steering_queue = []
            self._last_result = None
            self._status = "starting"
            if cfg.mode == "dry-run":
                self._status_detail = "Capturing dry-run preview..."
            elif cfg.mode == "super-access":
                self._status_detail = "Super Access — Double-Esc, mouse move, or STOP to abort"
            else:
                self._status_detail = "Switch to your target app — starting..."

            raw_from_hud = req.get("from_hud")
            if raw_from_hud is True:
                self._hud_pinned = True
                should_collapse = True
            elif raw_from_hud is False:
                self._hud_pinned = False
                should_collapse = bool(cfg.collapse_to_hud and cfg.mode != "dry-run")
            elif self._hud_collapsed:
                self._hud_pinned = True
                should_collapse = True
            else:
                should_collapse = bool(cfg.collapse_to_hud and cfg.mode != "dry-run")
            self._hud_collapsed = should_collapse
            self._append_chat("user", goal, meta=cfg.mode)

        if should_collapse:
            self._update_window_hud(True, False)
            if cfg.mode != "dry-run":
                yield_cb = self.window_hooks.on_yield_focus
                if yield_cb is not None:
                    try:
                        yield_cb(None)
                    except Exception:
                        pass

        self._emit_state()

        worker = threading.Thread(
            target=self._run_worker,
            name="hai-desktop-agent",
            args=(goal, cfg, driver, provider, audit_dir, cancel_event),
            daemon=True,
        )
        with self._lock:
            self._worker_thread = worker
        worker.start()
        return {"ok": True, "audit_dir": str(audit_dir)}

    def _target_app_name(self, driver: ComputerDriver) -> str | None:
        """Name of the app in front, or None when it is Seadive itself or unknown."""
        pid, name = driver.get_frontmost_app()  # type: ignore[attr-defined]
        return None if pid is None or pid in self._protected_pids else name

    def _release_focus_when_idle(self, cancel_event: threading.Event) -> None:
        """Hand focus back to the target app, first letting the user finish typing in the pill."""
        idle_fn = self.window_hooks.seconds_since_user_input
        deadline = time.monotonic() + 30.0
        while idle_fn is not None and idle_fn() < 2.0 and time.monotonic() < deadline:
            if cancel_event.wait(0.1):
                return
        self._on_before_approve(None)

    def _run_worker(
        self,
        goal: str,
        cfg: DesktopConfig,
        driver: ComputerDriver,
        provider: AgentProvider,
        audit_dir: Path,
        cancel_event: threading.Event,
    ) -> None:
        is_dry_run = cfg.mode == "dry-run"
        is_super_access = cfg.mode == "super-access"
        terminal_guard = None if is_super_access else build_approval_terminal_guard(driver)
        max_wall = None if cfg.max_wall_time <= 0 else float(cfg.max_wall_time)
        settle_delay = ACTION_SPEED_SETTLE_SEC.get(cfg.action_speed, 0.20)
        if isinstance(driver, MacOSLocalDriver):
            glide_profile = {"fast": (4, 0.005), "balanced": (8, 0.009), "deliberate": (16, 0.015)}
            driver.glide_steps, driver.glide_step_sec = glide_profile.get(cfg.action_speed, (8, 0.009))

        def _confirm(action: Action, reason: str) -> bool:
            self._show_pointer(None)  # The approval is in the bar; keep the target visible.
            return self._broker.request_approval(
                action,
                reason,
                cancel_event=cancel_event,
            )

        gate = SafetyGate(
            policy=SafetyPolicy(
                mode=cfg.mode,
                max_steps=cfg.max_steps,
                max_wall_time_sec=max_wall,
                refocus_wait_sec=0.0 if (is_dry_run or is_super_access) else self._refocus_wait_sec,
                startup_focus_wait_sec=0.0 if is_dry_run else self._startup_focus_wait_sec,
                lock_wait_sec=0.0 if is_dry_run else 120.0,
                audit_dir=audit_dir,
                async_audit=True,
                protected_pids=self._protected_pids,
            ),
            confirm_fn=_confirm,
            is_approval_terminal_frontmost_fn=terminal_guard,
        )

        loop = AgentLoop(
            driver=driver,
            provider=provider,
            safety_gate=gate,
            max_width=cfg.screenshot_width(),
            settle_delay_sec=settle_delay,
            cancel_event=cancel_event,
            on_event=self._on_loop_event,
            drain_steering_fn=self._drain_steering,
            mouse_takeover_stop=bool(cfg.mouse_takeover_stop and not is_dry_run),
            release_focus_fn=lambda: self._release_focus_when_idle(cancel_event),
        )

        summary: AgentRunSummary | None = None
        unexpected_error: str | None = None
        spoken_summary: str | None = None
        run_started = time.monotonic()
        awake = keep_screen_on() if cfg.driver == "macos" else None
        try:
            summary = loop.run(goal)
        except Exception as exc:
            unexpected_error = str(exc)
        finally:
            if awake is not None:
                awake()
            self._broker.cancel_all()
            self._show_pointer(None)
            end_reason = unexpected_error or (summary.aborted_reason if summary else None) or "completed"
            print(
                f"[Seadive] {time.strftime('%H:%M:%S')} run {audit_dir.name} ended after "
                f"{time.monotonic() - run_started:.0f}s, {gate.step_count} step(s): "
                f"{escape_control_chars(end_reason)[:300]}",
                file=sys.stderr,
                flush=True,
            )
            with self._lock:
                self._running = False
                self._cancel_event = None
                self._active_driver = None
                self._steering_queue = []
                keep_hud = bool(self._hud_pinned)
                self._hud_collapsed = keep_hud
                steps_meta = f"{self._current_steps} step(s)"
                if unexpected_error is not None:
                    self._status = "error"
                    self._status_detail = unexpected_error
                    self._last_result = {
                        "completed": False,
                        "aborted_reason": escape_control_chars(unexpected_error),
                        "final_text": None,
                        "audit_dir": str(audit_dir),
                    }
                    self._append_chat("assistant", f"Error: {unexpected_error}", meta=steps_meta, tone="err")
                    spoken_summary = "Run stopped due to an error."
                elif summary is not None:
                    self._status = "completed" if summary.completed else "stopped"
                    reply_text = (
                        summary.final_text or "Completed."
                        if summary.completed
                        else stop_message(summary.aborted_reason, summary.final_text)
                    )
                    self._status_detail = reply_text
                    app = self._target_app_name(driver) or ""
                    said = PastRequest(goal, getattr(provider, "request", "") or goal, app, reply_text[:300], getattr(provider, "written_text", ""))
                    if small_talk(goal) is None:  # "It" after a "thank you" still means the task before.
                        self._past_requests = [*self._past_requests, said][-REMEMBERED:]
                    self._last_result = {
                        "completed": summary.completed,
                        "aborted_reason": (
                            escape_control_chars(summary.aborted_reason)
                            if summary.aborted_reason
                            else None
                        ),
                        "final_text": (
                            escape_control_chars(summary.final_text)
                            if summary.final_text
                            else None
                        ),
                        "audit_dir": str(audit_dir),
                    }
                    self._append_chat(
                        "assistant",
                        reply_text,
                        meta=f"{'Done' if summary.completed else 'Stopped'} · {steps_meta}",
                        tone="ok" if summary.completed else "err",
                    )
                    if summary.completed:
                        spoken_summary = summary.final_text or "Done."
                    elif summary.aborted_reason and "mouse takeover" in summary.aborted_reason:
                        spoken_summary = "Paused because you moved the mouse."
                    elif summary.aborted_reason and "stopped by user" not in summary.aborted_reason:
                        spoken_summary = "Stopped."
            self._update_window_hud(keep_hud, False)
            self._emit_state()
            if spoken_summary:
                self._speaker.speak(spoken_summary)
            # Whoever pressed Stop or took the mouse wants Seadive to be quiet.
            stopped = cancel_event.is_set() or (summary is not None and "mouse takeover" in (summary.aborted_reason or ""))
            if not stopped:
                self._ready_for_next()

    def _work_point(self) -> list[tuple[float, float]]:
        with self._lock:
            driver = self._active_driver
        point = driver.get_work_point() if isinstance(driver, MacOSLocalDriver) else None
        return [point] if point is not None else []

    def _show_pointer(self, text: str | None, points: Sequence[tuple[float | None, float | None]] = ()) -> None:
        """Update Seadive's on-screen pointer. `points` are normalized (0-1000) screen positions."""
        cb = self.window_hooks.on_pointer
        with self._lock:
            driver, stopping = self._active_driver, self._status == "stopping"
        if cb is None or not isinstance(driver, MacOSLocalDriver) or (stopping and text is not None):
            return
        try:
            bounds = driver.get_display_bounds()
            cb(
                text,
                [
                    (bounds.origin_x + x / 1000 * bounds.width, bounds.origin_y + y / 1000 * bounds.height)
                    for x, y in points
                    if x is not None and y is not None
                ],
            )
        except Exception:
            pass

    def _on_loop_event(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "action_started":
            action = event["action"]
            points = [(action.x, action.y), (action.end_x, action.end_y)]
            # Go where the work is, also when the mouse itself is not needed.
            follow = action.kind in ("type_text", "press_key", "hotkey", "menu") and action.raw_name not in SHORTHAND_ACTIONS
            self._opened_something = action.raw_name in SHORTHAND_ACTIONS
            self._show_pointer(pointer_label(action), self._work_point() if follow else points)
            return
        if etype in POINTER_LABELS:
            opened, self._opened_something = self._opened_something, False
            self._show_pointer(POINTER_LABELS[etype], self._work_point() if opened else ())
        with self._lock:
            if etype == "waiting_focus":
                secs = float(event.get("seconds", 15.0))
                self._status = "waiting_focus"
                self._status_detail = f"Switch to your target app within {secs:.0f}s..."
            elif etype == "waiting_lock":
                self._status = "waiting_lock"
                self._status_detail = "Waiting for another Seadive approval dialog to finish..."
            elif etype == "waiting_mouse":
                self._status_detail = "Waiting for you to finish with the mouse..."
            elif etype == "steering_applied":
                notes = event.get("notes") or []
                if notes:
                    self._status_detail = f"Redirecting: {notes[-1][:80]}"
            elif etype == "turn_started":
                turn = int(event.get("turn", 0))
                self._current_turn = turn
                self._status = "running"
                self._status_detail = f"Turn {turn}: observing screen"
                frame = event.get("frame")
                if isinstance(frame, ScreenFrame):
                    img = _jpeg_bytes_to_data_url(frame.image_bytes)
                    if img:
                        self._latest_image = img
                        self._latest_image_caption = f"Turn {turn} screen capture ({frame.capture_width}x{frame.capture_height})"
            elif etype == "model_thinking":
                turn = int(event.get("turn", self._current_turn))
                self._status = "thinking"
                self._status_detail = f"Turn {turn}: waiting for LLM response..."
            elif etype == "model_plan":
                turn = int(event.get("turn", self._current_turn))
                count = int(event.get("action_count", 0))
                done = bool(event.get("done"))
                self._status = "running"
                self._status_detail = (
                    f"Turn {turn}: model finished"
                    if done
                    else f"Turn {turn}: evaluating {count} planned action(s)"
                )
            elif etype == "step_outcome":
                outcome = event.get("outcome")
                if isinstance(outcome, StepOutcome):
                    self._current_steps = max(self._current_steps, outcome.step)
                    ann_img = None if self._hud_collapsed else _file_to_data_url(outcome.decision.annotated_path)
                    if ann_img:
                        self._latest_image = ann_img
                        self._latest_image_caption = f"Step {outcome.step}: {outcome.action.redacted_summary()}"
                    elif outcome.frame_after is not None and not self._hud_collapsed:
                        after_img = _jpeg_bytes_to_data_url(outcome.frame_after.image_bytes)
                        if after_img:
                            self._latest_image = after_img
                            self._latest_image_caption = f"After step {outcome.step}"
                    if outcome.decision.dry_run:
                        badge = "dry-run"
                    elif outcome.executed and not outcome.error:
                        badge = "executed"
                    elif outcome.executed and outcome.error:
                        badge = "warning"
                    elif outcome.decision.reason.startswith("rejected"):
                        badge = "denied"
                    else:
                        badge = "blocked"
                    self._timeline.append(
                        {
                            "step": outcome.step,
                            "turn": int(event.get("turn", self._current_turn)),
                            "kind": outcome.action.kind,
                            "summary": outcome.action.redacted_summary(),
                            "status": badge,
                            "reason": escape_control_chars(outcome.error or outcome.decision.reason),
                            "annotated_image": ann_img,
                        }
                    )
                    if len(self._timeline) > MAX_TIMELINE_ITEMS:
                        self._timeline = self._timeline[-MAX_TIMELINE_ITEMS:]
        self._emit_state()

    def resolve_approval(self, approval_id: str, approved: bool) -> dict[str, Any]:
        ok = self._broker.resolve(approval_id, bool(approved))
        return {"ok": ok}

    def stop_run(self) -> dict[str, Any]:
        """Emergency Stop: cancel active loop, deny pending approval, terminate dialogs, release inputs."""
        with self._lock:
            cancel_event = self._cancel_event
            driver = self._active_driver
            was_running = self._running
            self._voice_epoch += 1
            self._steering_queue = []
            if was_running:
                self._status = "stopping"
                self._status_detail = "Emergency stop triggered — releasing inputs..."

        if cancel_event is not None:
            cancel_event.set()
        self._broker.cancel_all()
        self._speaker.stop()
        if self._recognizer.is_listening:
            self._recognizer.stop_listening(commit=False)
        try:
            terminate_active_dialogs()
        except Exception:
            pass
        if driver is not None:
            try:
                driver.release_all()
            except Exception:
                pass
        self._emit_state()
        return {"ok": True, "was_running": was_running}

    def wait_for_worker(self, timeout_sec: float = 5.0) -> bool:
        """Wait for the active worker thread to exit (useful for shutdown and tests)."""
        with self._lock:
            thread = self._worker_thread
        if thread is None:
            return True
        thread.join(timeout=max(0.0, float(timeout_sec)))
        return not thread.is_alive()
