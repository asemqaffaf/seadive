"""Seadive native desktop application package (zero-port WebKit window + floating HUD)."""

from hai.desktop.bundle import build_macos_app_bundle, default_app_bundle_dest
from hai.desktop.config import DesktopConfig, default_config_path, sanitize_base_url
from hai.desktop.controller import ApprovalBroker, DesktopController, DesktopWindowHooks
from hai.desktop.hotkeys import GlobalHotkeyMatcher, MacOSGlobalHotkeyMonitor
from hai.desktop.voice import MacOSSpeechRecognizer, MacOSVoiceSpeaker, is_voice_stop_command
from hai.desktop.window import DesktopJsBridge, launch_desktop_app, load_ui_html

__all__ = [
    "ApprovalBroker",
    "DesktopConfig",
    "DesktopController",
    "DesktopJsBridge",
    "DesktopWindowHooks",
    "GlobalHotkeyMatcher",
    "MacOSGlobalHotkeyMonitor",
    "MacOSSpeechRecognizer",
    "MacOSVoiceSpeaker",
    "build_macos_app_bundle",
    "default_app_bundle_dest",
    "default_config_path",
    "is_voice_stop_command",
    "launch_desktop_app",
    "load_ui_html",
    "sanitize_base_url",
]
