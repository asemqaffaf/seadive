"""Closing, minimizing and hiding apps goes through macOS, never through guessed clicks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hai.agent import AgentLoop
from hai.agent.providers.openai_compat import OpenAICompatibleProvider
from hai.agent.shortcuts import app_command, leading_steps
from hai.driver import MockDriver
from hai.driver.base import Action, validate_action
from hai.safety import SafetyGate, SafetyPolicy

APPS = ["Finder", "GitHub", "GitHub Desktop", "Google Chrome", "LM Studio", "Microsoft Word", "Visual Studio Code"]
RUNNING = ["Finder", "Google Chrome", "LM Studio", "Visual Studio Code"]


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("quit chrome", ("quit_app", ["Google Chrome"])),
        ("please close Chrome, Word and GitHub", ("quit_app", ["Google Chrome", "Microsoft Word", "GitHub"])),
        ("close everything except vs code", ("quit_app", ["Google Chrome", "LM Studio"])),
        ("close all other apps", ("quit_app", ["Google Chrome", "LM Studio"])),
        ("minimize the chrome window", ("minimize_app", ["Google Chrome"])),
        ("hide word", ("hide_app", ["Microsoft Word"])),
        ("close the tab", None),
        ("close all windows", None),
        ("close this document", None),
        ("exit full screen", None),
        ("close everything except my work", None),  # Not understood, so nothing is closed.
        ("close chrome and open word", None),
    ],
)
def test_what_a_request_closes(goal: str, expected: Any) -> None:
    assert app_command(goal, RUNNING, APPS, "Visual Studio Code") == expected


def test_a_site_opened_in_a_browser_is_not_the_app_of_that_name() -> None:
    for goal in ("open chrome and go to github", "open github in chrome"):
        assert [s["kind"] for s in leading_steps(goal, APPS)[0]] == ["open_app", "open_website"]


class _Mac(MockDriver):
    def __init__(self, stays_open: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.running, self.stays_open = list(RUNNING), stays_open
        self.front = "Visual Studio Code"

    def open_target(self, target: str) -> None:
        super().open_target(target)
        self.front, self.frontmost_app = target, (1000, target)

    def quit_app(self, name: str) -> None:
        super().quit_app(name)
        if name not in self.stays_open:
            self.running.remove(name)


def _run(goal: str, tmp_path: Path, stays_open: tuple[str, ...] = (), allow: bool = True, model: Any = None) -> tuple[_Mac, Any, list[Any]]:
    driver, asked = _Mac(stays_open), []

    def _http(url: str, **kwargs: Any) -> dict[str, Any]:
        asked.append(kwargs["payload"])
        return {"choices": [{"message": {"content": json.dumps(model)}}]}

    provider = OpenAICompatibleProvider(model="m", http_fn=_http)
    provider.installed_apps_fn = lambda: APPS
    provider.running_apps_fn = lambda: list(driver.running)
    provider.front_app_fn = lambda: driver.front
    gate = SafetyGate(policy=SafetyPolicy(mode="confirm", audit_dir=tmp_path), confirm_fn=lambda action, reason: allow)
    loop = AgentLoop(driver=driver, provider=provider, safety_gate=gate, settle_delay_sec=0.0, sleep_fn=lambda _: None)
    return driver, loop.run(goal), asked


def test_closing_apps_needs_no_model_and_tells_what_happened(tmp_path: Path) -> None:
    driver, summary, asked = _run("close chrome and github", tmp_path)
    assert [e for e in driver.events if e[0] == "quit_app"] == [("quit_app", {"name": "Google Chrome"})]
    assert summary.completed and summary.final_text == "Closed Google Chrome. GitHub was not open."
    assert asked == []


def test_an_app_that_asks_to_save_is_reported_as_open(tmp_path: Path) -> None:
    _, summary, _ = _run("quit chrome", tmp_path, stays_open=("Google Chrome",))
    assert "did not close yet" in summary.final_text and "Closed" not in summary.final_text


def test_closing_everything_keeps_the_model_running(tmp_path: Path) -> None:
    driver, _, _ = _run("close all apps", tmp_path)
    assert driver.running == ["Finder", "LM Studio"]


def test_a_refused_close_is_not_tried_in_another_way(tmp_path: Path) -> None:
    driver, summary, asked = _run("quit chrome", tmp_path, allow=False)
    assert "Google Chrome" in driver.running and asked == []
    assert not [e for e in driver.events if e[0] in ("click", "quit_app")] and summary.final_text == "I did not close Google Chrome."


def test_closing_as_one_step_of_a_plan(tmp_path: Path) -> None:
    plan = {"steps": [{"kind": "open_app", "name": "Microsoft Word"}, {"kind": "on_screen", "task": "close Google Chrome"}]}
    driver, summary, _ = _run("open word then close chrome", tmp_path, model=plan)
    assert "Google Chrome" not in driver.running and "Closed Google Chrome." in summary.final_text


def test_a_guess_at_a_dock_icon_opens_the_app_by_name() -> None:
    provider = OpenAICompatibleProvider(model="m", http_fn=lambda *a, **k: {})
    provider.installed_apps_fn = lambda: APPS
    icon = Action(kind="click", x=156, y=965, intent="Click Google Chrome")
    assert [(a.kind, a.text) for a in provider._open_instead(icon)][0] == ("open", "Google Chrome")
    for other in (Action(kind="click", x=156, y=965, intent="Click Send"), Action(kind="click", x=156, y=400, intent="Click Google Chrome")):
        assert provider._open_instead(other) == [other]


def test_app_commands_take_only_app_names() -> None:
    validate_action(Action(kind="quit_app", text="Google Chrome", intent="x"))
    for bad in ("", None, "/Applications/X.app", "https://a.com", "-n"):
        with pytest.raises(ValueError):
            validate_action(Action(kind="quit_app", text=bad, intent="x"))


@pytest.mark.parametrize("dark_after", [0, 1])
def test_a_locked_mac_ends_the_task_at_once(tmp_path: Path, dark_after: int) -> None:
    class _Locked(MockDriver):
        looks = 0

        def screen_unusable(self) -> str | None:
            self.looks += 1
            return "Your Mac is locked." if self.looks > dark_after else None

    driver, asked = _Locked(), []

    def _http(url: str, **kwargs: Any) -> dict[str, Any]:
        asked.append(url)
        step = {"done": False, "actions": [{"kind": "click", "x": 500, "y": 500, "intent": "Click the page"}]}
        return {"choices": [{"message": {"content": json.dumps(step)}}]}

    gate = SafetyGate(policy=SafetyPolicy(mode="super-access", audit_dir=tmp_path))
    provider = OpenAICompatibleProvider(model="m", http_fn=_http)
    summary = AgentLoop(driver=driver, provider=provider, safety_gate=gate, settle_delay_sec=0.0, sleep_fn=lambda _: None).run("click the page")
    assert not summary.completed and summary.aborted_reason == "Your Mac is locked."
    assert not [event for event in driver.events if event[0] == "click"] and len(asked) == dark_after
