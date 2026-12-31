"""Persistent, non-secret desktop configuration stored with 0600 permissions."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from hai.agent.providers.openai_compat import DEFAULT_LMSTUDIO_BASE_URL
from hai.desktop.housekeeping import DEFAULT_KEEP_DAYS, KEEP_DAYS_CHOICES
from hai.desktop.hotkeys import normalize_summon_hotkey
from hai.driver.base import escape_control_chars
from hai.paths import config_dir, data_dir
from hai.safety.gate import SafetyMode, _ensure_safe_dir, write_private_bytes

CLOUD_PROVIDERS = {"claude": "Claude", "chatgpt": "ChatGPT", "gemini": "Gemini"}
GEMINI_SCREENSHOT_WIDTH = 1440  # As in Google's own examples.
VALID_PROVIDERS = ("lmstudio", "openai-compat", *CLOUD_PROVIDERS)
VALID_MODES: tuple[SafetyMode, ...] = ("dry-run", "confirm", "supervised-auto", "super-access")
VALID_DRIVERS = ("macos", "mock")
MAX_CUSTOM_INSTRUCTIONS = 2000
VALID_SPEEDS = ("fast", "balanced", "deliberate")
VALID_REASONING = ("auto", "off", "low", "medium", "high", "xhigh")


def default_config_path() -> Path:
    """Return `~/.config/seadive/desktop.json` for storing non-secret UI preferences."""
    return config_dir() / "desktop.json"


def default_sessions_dir() -> Path:
    """Return `~/.seadive/sessions` for desktop session audit artifacts (0700)."""
    return data_dir() / "sessions"


def sanitize_base_url(raw: str) -> str:
    """Validate and clean an HTTP(S) base URL, stripping any embedded credentials."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Server URL cannot be empty.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError("Server URL cannot contain control characters.")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https"):
        raise ValueError("Server URL must start with http:// or https://.")
    if not parts.hostname:
        raise ValueError("Server URL must include a valid host.")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in server URL: {exc}") from exc
    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    path = parts.path.rstrip("/") or "/v1"
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def _clamp_int(val: Any, *, default: int, lo: int, hi: int) -> int:
    try:
        num = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


def _clamp_float(val: Any, *, default: float, lo: float, hi: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if num != num or num in (float("inf"), float("-inf")):
        return default
    return max(lo, min(hi, num))


def _default_driver_for_platform(platform: str | None = None) -> str:
    plat = sys.platform if platform is None else platform
    return "macos" if plat == "darwin" else "mock"


@dataclass
class DesktopConfig:
    """Non-secret desktop application preferences persisted to `~/.config/seadive/desktop.json`."""

    provider: str = "lmstudio"
    base_url: str = DEFAULT_LMSTUDIO_BASE_URL
    model: str = ""
    mode: SafetyMode = "confirm"
    driver: str = "macos"
    display_index: int = 1
    max_steps: int = 25
    max_wall_time: float = 300.0
    timeout_sec: float = 120.0
    max_width: int = 1024
    collapse_to_hud: bool = True
    hide_from_capture: bool = True
    start_in_pill: bool = True
    action_speed: str = "balanced"
    voice_replies: bool = True
    mouse_takeover_stop: bool = True
    summon_hotkey: str = "cmd+shift+space"
    custom_instructions: str = ""
    reasoning: str = "auto"
    keep_days: int = DEFAULT_KEEP_DAYS  # Screenshots of old tasks; 0 keeps them forever.
    check_updates: bool = True
    setup_done: bool = False

    @classmethod
    def default(cls, *, platform: str | None = None) -> DesktopConfig:
        env_url = os.environ.get("HAI_LLM_BASE_URL", "").strip()
        base_url = DEFAULT_LMSTUDIO_BASE_URL
        if env_url:
            try:
                base_url = sanitize_base_url(env_url)
            except ValueError:
                base_url = DEFAULT_LMSTUDIO_BASE_URL
        return cls(
            base_url=base_url,
            driver=_default_driver_for_platform(platform),
        )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        base: DesktopConfig | None = None,
        strict_url: bool = False,
    ) -> DesktopConfig:
        ref = base if base is not None else cls.default()
        provider = str(data.get("provider", ref.provider)).strip().lower()
        if provider not in VALID_PROVIDERS:
            provider = ref.provider

        raw_url = str(data.get("base_url", ref.base_url)).strip()
        if strict_url:
            base_url = sanitize_base_url(raw_url)
        else:
            try:
                base_url = sanitize_base_url(raw_url)
            except ValueError:
                base_url = ref.base_url

        model = escape_control_chars(str(data.get("model", ref.model))).strip()[:200]

        raw_mode = str(data.get("mode", ref.mode)).strip().lower()
        mode: SafetyMode = raw_mode if raw_mode in VALID_MODES else ref.mode  # type: ignore[assignment]

        raw_driver = str(data.get("driver", ref.driver)).strip().lower()
        driver = raw_driver if raw_driver in VALID_DRIVERS else ref.driver

        raw_speed = str(data.get("action_speed", ref.action_speed)).strip().lower()
        action_speed = raw_speed if raw_speed in VALID_SPEEDS else ref.action_speed

        raw_reasoning = str(data.get("reasoning", ref.reasoning)).strip().lower()
        reasoning = raw_reasoning if raw_reasoning in VALID_REASONING else ref.reasoning

        raw_keep = data.get("keep_days", ref.keep_days)
        keep_days = raw_keep if type(raw_keep) is int and raw_keep in KEEP_DAYS_CHOICES else ref.keep_days

        summon_hotkey = normalize_summon_hotkey(str(data.get("summon_hotkey", ref.summon_hotkey)))

        return cls(
            provider=provider,
            base_url=base_url,
            model=model,
            mode=mode,
            driver=driver,
            display_index=_clamp_int(data.get("display_index", ref.display_index), default=ref.display_index, lo=1, hi=8),
            max_steps=_clamp_int(data.get("max_steps", ref.max_steps), default=ref.max_steps, lo=1, hi=200),
            max_wall_time=_clamp_float(
                data.get("max_wall_time", ref.max_wall_time), default=ref.max_wall_time, lo=0.0, hi=3600.0
            ),
            timeout_sec=_clamp_float(
                data.get("timeout_sec", ref.timeout_sec), default=ref.timeout_sec, lo=5.0, hi=600.0
            ),
            max_width=_clamp_int(data.get("max_width", ref.max_width), default=ref.max_width, lo=640, hi=2560),
            collapse_to_hud=bool(data.get("collapse_to_hud", ref.collapse_to_hud)),
            hide_from_capture=bool(data.get("hide_from_capture", ref.hide_from_capture)),
            start_in_pill=bool(data.get("start_in_pill", ref.start_in_pill)),
            action_speed=action_speed,
            reasoning=reasoning,
            keep_days=keep_days,
            check_updates=bool(data.get("check_updates", ref.check_updates)),
            setup_done=bool(data.get("setup_done", ref.setup_done)),
            voice_replies=bool(data.get("voice_replies", ref.voice_replies)),
            mouse_takeover_stop=bool(data.get("mouse_takeover_stop", ref.mouse_takeover_stop)),
            summon_hotkey=summon_hotkey,
            custom_instructions=str(data.get("custom_instructions", ref.custom_instructions) or "")[
                :MAX_CUSTOM_INSTRUCTIONS
            ],
        )

    def local_thinking(self) -> str:
        """How much a local model thinks. Automatic keeps it fast, unless the user wants Seadive to be careful."""
        if self.reasoning == "auto":
            return "low" if self.action_speed == "deliberate" else "off"
        return "high" if self.reasoning == "xhigh" else self.reasoning

    def cloud_effort(self) -> str:
        """How much Claude, ChatGPT and Gemini think. They always do, so "off" is the least."""
        least = "minimal" if self.provider == "gemini" else "low"
        if self.reasoning == "auto":
            return "medium" if self.action_speed == "deliberate" else least
        return least if self.reasoning == "off" else self.reasoning

    def screenshot_width(self) -> int:
        """Gemini gets sharper screenshots, so that it can read small text. It takes the same time for either size."""
        return max(self.max_width, GEMINI_SCREENSHOT_WIDTH) if self.provider == "gemini" else self.max_width

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(
        cls,
        path: Path | None = None,
        *,
        platform: str | None = None,
    ) -> DesktopConfig:
        cfg_path = path if path is not None else default_config_path()
        defaults = cls.default(platform=platform)
        if not cfg_path.exists() or cfg_path.is_symlink():
            return defaults
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return defaults
        if not isinstance(raw, dict):
            return defaults
        return cls.from_dict(raw, base=defaults, strict_url=False)

    def save(self, path: Path | None = None) -> Path:
        cfg_path = path if path is not None else default_config_path()
        _ensure_safe_dir(cfg_path.parent)
        # Never persist secrets; ensure base_url is stripped of any credentials.
        payload = self.to_dict()
        payload["base_url"] = sanitize_base_url(self.base_url)
        encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        write_private_bytes(cfg_path, encoded)
        return cfg_path
