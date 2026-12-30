"""The check before every release: the same requests each time, with the real model, and results that macOS confirms.

`hai check` looks only at the plans and touches nothing. `hai check --live` also does real tasks on this Mac.
"""

from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hai.agent.shortcuts import is_browser

APPS = (
    "Calculator", "Calendar", "Clock", "Dictionary", "Finder", "GitHub", "Google Chrome", "LM Studio", "Mail", "Maps", "Microsoft Excel",
    "Microsoft Word", "Music", "Numbers", "Pages", "Photos", "Preview", "Reminders", "Safari", "Slack", "System Settings", "TextEdit",
    "Visual Studio Code", "Weather",
)  # fmt: skip
RUNNING = ("Finder", "Google Chrome", "LM Studio", "Microsoft Word", "Visual Studio Code")

# A request, the app in front, and the plan: the kind of every step, and words that have to be in it.
PLANS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("open calculator", "Visual Studio Code", ("open_app calculator",)),
    ("open calculator and work out 12 times 7", "Finder", ("open_app calculator", "on_screen 12", "answer")),
    ("search for apple iphone duo", "Visual Studio Code", ("open_website google.*iphone duo",)),
    ("search for lofi music on youtube", "Google Chrome", ("open_website youtube.*lofi",)),
    ("search for the word budget in this document", "Microsoft Word", ("on_screen budget",)),
    ("open chrome and go to github", "Finder", ("open_app chrome", "open_website github")),
    ("open github", "Finder", ("open_app github",)),
    ("go to apple.com", "Google Chrome", ("open_website apple.com",)),
    ("what is the best offer for a desk lamp on amazon", "Google Chrome", ("open_website amazon.*lamp", "answer")),
    ("open word and write a short text about rain", "Finder", ("open_app word", "new_document", "write rain")),
    ("make a table of the planets in numbers", "Finder", ("open_app numbers", "new_document", "write planets")),
    ("make the title bold", "Microsoft Word", ("on_screen bold",)),
    ("scroll down", "Google Chrome", ("on_screen scroll",)),
    ("open the first result", "Google Chrome", ("on_screen first",)),
    ("what does this page say about storage?", "Google Chrome", ("answer",)),
    ("turn on dark mode", "Visual Studio Code", ("open_app system settings", "on_screen dark")),
    ("remind me to buy milk tomorrow", "Visual Studio Code", ("open_app reminders", "on_screen milk")),
    ("tell slack hello", "Finder", ("open_app slack", "on_screen hello")),
    ("look up the word brisk in the dictionary", "Finder", ("open_app dictionary", "on_screen brisk", "answer")),
    ("play some jazz in music", "Finder", ("open_app music", "on_screen jazz")),
    ("open maps and search for ramen", "Finder", ("open_app maps", "on_screen ramen")),
    ("close chrome and word", "Visual Studio Code", ("on_screen close chrome and word",)),
    ("open chrome and github then close them", "Finder", ("open_app chrome", "open_app github", "on_screen close.*chrome", "on_screen close.*github")),
    ("minimize all windows", "Finder", ("on_screen minimize all windows",)),
    ("what events are happening around me", "Weather", ("open_website google.*events", "answer")),
    ("find a good pizza place near me", "Music", ("open_website google.*pizza", "answer")),
    ("show me the weather in tokyo", "Finder", ("open_app weather", "on_screen tokyo")),
)


@dataclass(frozen=True)
class Result:
    name: str
    passed: bool
    seconds: float
    detail: str


def _as_line(step: dict[str, Any]) -> str:
    return " ".join(str(value) for value in step.values()).lower()


def fits(steps: Sequence[dict[str, Any]], expected: Sequence[str]) -> bool:
    if len(steps) != len(expected):
        return False
    for step, wanted in zip(steps, expected, strict=True):
        kind, _, words = wanted.partition(" ")
        if step["kind"] != kind or not re.search(words, _as_line(step)):
            return False
    return True


def check_plans(config: dict[str, Any], report: Callable[[Result], None]) -> list[Result]:
    from hai.agent.loop import ProviderError
    from hai.agent.providers.openai_compat import OpenAICompatibleProvider
    from hai.desktop.config import DesktopConfig
    from hai.desktop.controller import DesktopController

    results = []
    for request, front, expected in PLANS:
        provider = DesktopController._default_provider_factory(DesktopConfig.from_dict(config), None)
        if not isinstance(provider, OpenAICompatibleProvider):
            raise ProviderError("Gemini makes no plans that can be checked. Use --provider.")
        provider.installed_apps_fn = lambda: list(APPS)
        provider.running_apps_fn = lambda: list(RUNNING)
        provider.front_app_fn = lambda front=front: front  # type: ignore[misc]
        started = time.monotonic()
        steps = provider._make_plan(request)
        result = Result(request, fits(steps, expected), time.monotonic() - started, "; ".join(map(_as_line, steps)))
        report(result)
        results.append(result)
    return results


@dataclass(frozen=True)
class Task:
    request: str
    works: Callable[[str, str, str], bool]  # From Seadive's reply, the app in front and everything in its window.


def shows_weather(place: str, app: str, window: str) -> bool:
    """Whether the forecast itself is open. A place that only stands in a search field or its suggestions does not count."""
    if is_browser(app):
        return place in window and re.search(r"\d\s*\u00b0", window) is not None
    return re.search(rf"\b{place}, -?\d+ (?:degrees|\u00b0)", window) is not None


# Nothing here sends, buys or deletes anything. The text document stays open and unsaved.
TASKS: tuple[Task, ...] = (
    Task("hi", lambda reply, app, window: "What should I do" in reply),
    Task("open calculator and calculate 12 * 7", lambda reply, app, window: app == "Calculator" and "84" in reply),
    Task("close calculator", lambda reply, app, window: "Closed Calculator" in reply and app != "Calculator"),
    Task("open textedit and write a short text about rain", lambda reply, app, window: app == "TextEdit" and "rain" in window),
    Task("open the displays settings", lambda reply, app, window: app == "System Settings" and "displays" in window),
    Task("open finder and show the applications folder", lambda reply, app, window: app == "Finder" and "calculator" in window),
    Task("search for the weather in tokyo", lambda reply, app, window: shows_weather("tokyo", app, window)),
    Task("who won the world cup in 2022", lambda reply, app, window: "Argentina" in reply),
)


def check_live(config: dict[str, Any], report: Callable[[Result], None]) -> list[Result]:
    """Do the tasks as the app does, but without its window. Moving the mouse stops the one that is running."""
    from hai.desktop.controller import DesktopController
    from hai.driver.macos_local import MacOSLocalDriver

    results = []
    with tempfile.TemporaryDirectory(prefix="hai-check-") as folder:
        controller = DesktopController(config_path=Path(folder) / "desktop.json", sessions_dir=Path(folder) / "sessions")
        controller.save_config({**config, "voice_replies": False, "mode": "super-access"})
        driver = MacOSLocalDriver()
        if reason := driver.screen_unusable():
            result = Result("live tasks", False, 0.0, reason)
            report(result)
            return [result]
        for task in TASKS:
            started = time.monotonic()
            answer = controller.start_run({"goal": task.request})
            finished = answer.get("ok") and controller.wait_for_worker(timeout_sec=150.0)
            if not finished:
                controller.stop_run()
                controller.wait_for_worker(timeout_sec=10.0)
            seconds = time.monotonic() - started
            completed = bool(finished and (controller.get_state()["last_result"] or {}).get("completed"))
            messages = [m for m in controller.get_state()["chat_messages"] if m["role"] == "assistant"]
            reply = str(messages[-1]["text"]) if messages else str(answer.get("error", ""))
            app = driver.get_frontmost_app()[1] or ""
            window = " ".join(f"{item.label} {item.state}" for item in driver.get_screen_items()).lower()
            result = Result(task.request, completed and task.works(reply, app, window), seconds, f"[{app}] {reply}")
            report(result)
            results.append(result)
    return results
