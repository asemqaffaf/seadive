"""User instructions reach every model, and the command bar can close the app."""

from __future__ import annotations

from pathlib import Path

import pytest

from hai.desktop.config import MAX_CUSTOM_INSTRUCTIONS, DesktopConfig
from hai.desktop.controller import DesktopController, DesktopWindowHooks
from hai.desktop.window import BAR_UNFOCUSED_OPACITY, _bar_opacity, load_ui_html


def test_instructions_are_saved_capped_and_kept_when_other_settings_change(tmp_path: Path) -> None:
    path = tmp_path / "desktop.json"
    ctrl = DesktopController(config_path=path, sessions_dir=tmp_path / "sessions")

    assert ctrl.save_config({"custom_instructions": "Use Safari."})["ok"] is True
    assert ctrl.save_config({"action_speed": "fast"})["ok"] is True
    assert DesktopConfig.load(path).custom_instructions == "Use Safari."

    ctrl.save_config({"custom_instructions": "x" * (MAX_CUSTOM_INSTRUCTIONS + 50)})
    assert len(DesktopConfig.load(path).custom_instructions) == MAX_CUSTOM_INSTRUCTIONS


@pytest.mark.parametrize("provider", ["lmstudio", "gemini"])
def test_instructions_reach_the_model(provider: str) -> None:
    cfg = DesktopConfig.from_dict({"provider": provider, "custom_instructions": "Use Safari."})
    built = DesktopController._default_provider_factory(cfg, None)
    prompt = built.system_instruction if provider == "gemini" else built.system_prompt
    assert "Use Safari." in prompt


def test_quit_button_closes_the_window(tmp_path: Path) -> None:
    closed: list[bool] = []
    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        window_hooks=DesktopWindowHooks(on_quit=lambda: closed.append(True)),
    )
    assert ctrl.quit_app() == {"ok": True}
    assert closed == [True]


def test_ui_waits_for_the_bridge_methods_before_loading_settings() -> None:
    # Loading too early once left the bar on its default mode instead of the saved one.
    assert 'typeof api().get_bootstrap !== "function"' in load_ui_html()


def test_bar_fades_only_when_unfocused_and_not_needed() -> None:
    assert _bar_opacity(floating=True, focused=False, attention=False) == BAR_UNFOCUSED_OPACITY < 1
    assert _bar_opacity(floating=True, focused=True, attention=False) == 1
    assert _bar_opacity(floating=True, focused=False, attention=True) == 1
    assert _bar_opacity(floating=False, focused=False, attention=False) == 1


def test_long_speech_keeps_the_newest_words_in_view() -> None:
    # Text set from a script does not scroll the bar, so long speech once showed only its beginning.
    html = load_ui_html()
    assert "input.value = heard;\n        showNewestWords(input);" in html
    assert "input.scrollLeft = " in html
    assert 'id="hud-chat-input" type="text" dir="auto"' in html
