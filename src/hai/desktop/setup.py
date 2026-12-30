"""What a new user still has to do before Seadive can work with a local model, and the help Seadive gives with it."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from hai.desktop.bundle import BUNDLE_ID

MODEL_NAME = "Qwen3.5 4B"
MODEL_SIZE = "3 GB"
MODEL_URL = "https://huggingface.co/lmstudio-community/Qwen3.5-4B-MLX-4bit"
LMSTUDIO_PAGE = "https://lmstudio.ai/download"


def lms_command() -> Path | None:
    """LM Studio's own command line tool."""
    path = Path.home() / ".lmstudio" / "bin" / "lms"
    return path if path.is_file() else None


def is_local(base_url: str) -> bool:
    return urlsplit(base_url).hostname in ("localhost", "127.0.0.1", "::1")


def next_model_step(base_url: str, models: list[Mapping[str, str]] | None, has_lms: bool) -> dict[str, str] | None:
    """What is missing for the model, or None if one is ready. `models` is None if the server does not answer."""
    if models is None:
        if not is_local(base_url):
            return {"step": "", "text": f"The server {urlsplit(base_url).hostname} does not answer.", "button": ""}
        if not has_lms:
            return {"step": "get_lmstudio", "text": "Install LM Studio and open it once. It runs the model on this Mac.", "button": "Get LM Studio"}
        return {"step": "start_server", "text": "LM Studio is installed, but its server is off.", "button": "Turn it on"}
    if any(model.get("type") in ("vlm", "") for model in models):
        return None
    if not is_local(base_url) or not has_lms:
        return {"step": "", "text": "The server has no model that can see pictures. Load one there.", "button": ""}
    return {"step": "download_model", "text": f"Seadive needs a model that can see. {MODEL_NAME} works well ({MODEL_SIZE}).", "button": "Download"}


def run_step(step: str, open_url: Callable[[str], Any], run: Callable[..., Any] = subprocess.run) -> str | None:
    """Do one step, and return what went wrong. Only these fixed commands can be run."""
    if step == "get_lmstudio":
        open_url(LMSTUDIO_PAGE)
        return None
    commands = {"start_server": ["server", "start"], "download_model": ["get", MODEL_URL, "--yes"]}
    lms = lms_command()
    if step not in commands or lms is None:
        return "LM Studio is not installed."
    try:
        done = run(
            [str(lms), *commands[step]], capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
            timeout=60 if step == "start_server" else 7200,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return "LM Studio did not answer. Open it and try again."
    if done.returncode != 0:
        return "LM Studio could not turn on its server." if step == "start_server" else "The download failed. Check the connection and the free space."
    return None


_forgotten: set[str] = set()


def forget_old_permission(pane: str, run: Callable[..., Any] = subprocess.run) -> None:
    """Remove Seadive's own switch from the list, for example the one of an earlier version.

    Seadive is not signed by Apple, so macOS ties a permission to one exact build. After an update the old switch still
    says "on", but does nothing. Only once per start: a switch turned on after that counts when Seadive opens again.
    """
    service = {"screen_recording": "ScreenCapture", "accessibility": "Accessibility"}.get(pane)
    if service is None or pane in _forgotten or not getattr(sys, "frozen", False):
        return
    _forgotten.add(pane)
    try:
        run(["/usr/bin/tccutil", "reset", service, BUNDLE_ID], capture_output=True, check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass  # The user can remove it with the - button there.


def ask_macos_for(pane: str) -> None:
    """Put Seadive on the list in System Settings. macOS lists an app only after it asked."""
    if pane == "screen_recording":
        import Quartz

        if Quartz.CGPreflightScreenCaptureAccess():
            return
        forget_old_permission(pane)
        Quartz.CGRequestScreenCaptureAccess()
    elif pane == "accessibility":
        from ApplicationServices import AXIsProcessTrusted, AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

        if AXIsProcessTrusted():
            return
        forget_old_permission(pane)
        AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
