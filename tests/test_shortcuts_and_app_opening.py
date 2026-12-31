"""Simple commands skip the model, and an app counts as open only once it is in front."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from hai.agent.loop import AgentLoop, AgentTurnResult, ModelFormatError
from hai.agent.providers.openai_compat import OpenAICompatibleProvider, parse_action_dict
from hai.agent.shortcuts import leading_steps, simple_command
from hai.driver.base import Action, validate_action
from hai.driver.macos_local import MacOSLocalDriver
from hai.driver.mock import MockDriver
from hai.safety.gate import SafetyGate, SafetyPolicy

APPS = ["Calculator", "Google Chrome", "Microsoft Excel", "Notes", "Safari"]


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("Open Notes", {"kind": "open_app", "name": "Notes"}),
        ("please open the calculator app.", {"kind": "open_app", "name": "Calculator"}),
        ("open chrome", {"kind": "open_app", "name": "Google Chrome"}),
        ("Go to youtube.com", {"kind": "open_website", "site": "youtube.com", "search": ""}),
        (
            "Go to Amazon and search for big deal for today",
            {"kind": "open_website", "site": "Amazon", "search": "big deal for today"},
        ),
        (
            "search the web for salt and pepper",
            {"kind": "open_website", "site": "google.com", "search": "salt and pepper"},
        ),
    ],
)
def test_simple_commands(goal: str, expected: dict[str, str]) -> None:
    assert simple_command(goal, APPS) == expected


@pytest.mark.parametrize(
    "goal",
    [
        "Open Notes and write hello",
        "Open the second email",
        "Open Calculator and calculate 25*4",
        "Go to Amazon and search for tea and add it to my cart",
        "Go to Amazon, search for tea, then buy it",
        "Go to amazon.com and click Deals",
        "Search for my report",
        "Send hi to Gemini",
    ],
)
def test_anything_more_goes_to_the_model(goal: str) -> None:
    assert simple_command(goal, APPS) is None


def _app(name: str) -> dict[str, str]:
    return {"kind": "open_app", "name": name}


def _site(site: str, search: str = "") -> dict[str, str]:
    return {"kind": "open_website", "site": site, "search": search}


@pytest.mark.parametrize(
    ("goal", "steps", "rest"),
    [
        ("Open Calculator and calculate 25*4", [_app("Calculator")], "calculate 25*4"),
        ("Go to google.com and click the Images link", [_site("google.com")], "click the Images link"),
        ("Open Chrome, go to Amazon and search for tea", [_app("Google Chrome"), _site("Amazon", "tea")], ""),
        ("Go to Amazon and search for salt and pepper, then add it to my cart", [_site("Amazon", "salt and pepper")], "add it to my cart"),
        ("Open Notes", [_app("Notes")], ""),
        ("Click Save and open Notes", [], "Click Save and open Notes"),
        ("Open the second email and reply", [], "Open the second email and reply"),
        ("", [], ""),
    ],
)
def test_leading_steps(goal: str, steps: list[dict[str, str]], rest: str) -> None:
    assert leading_steps(goal, APPS) == (steps, rest)


def test_model_takes_over_after_the_leading_steps() -> None:
    driver = _SlowApp()
    provider, calls = _provider()
    summary = _loop(driver, provider).run("Open Notes and write hello")
    assert [k for k, _ in driver.events].count("open") == 1  # Opened once, without the model.
    assert calls
    assert summary.final_text == "Already open"


@pytest.mark.parametrize(("key", "text"), [("multiply", "*"), ("Multiply Sign", "*"), ("plus", "+"), ("%", "%")])
def test_symbol_keys_are_typed(key: str, text: str) -> None:
    action = parse_action_dict({"kind": "press_key", "key": key, "intent": "x"})
    assert (action.kind, action.text) == ("type_text", text)


@pytest.mark.parametrize("key", ["enter", "a", "5", "escape", "tab"])
def test_real_keys_stay_keys(key: str) -> None:
    assert parse_action_dict({"kind": "press_key", "key": key, "intent": "x"}).kind == "press_key"


class _SlowApp(MockDriver):
    """The app comes to the front after `polls` checks; never if None."""

    app = "Notes"
    polls: int | None = 5
    entered = False

    def open_target(self, target: str) -> None:
        super().open_target(target)
        self.entered = True

    def get_frontmost_app(self) -> tuple[int | None, str | None]:
        if self.entered and self.polls is not None:
            self.polls -= 1
            if self.polls <= 0:
                return (4242, self.app)
        return (100, "Code")


def _loop(driver: MockDriver, provider: Any) -> AgentLoop:
    return AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="confirm"), confirm_fn=lambda a, r: True),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )


def _provider(**kwargs: Any) -> tuple[OpenAICompatibleProvider, list[str]]:
    calls: list[str] = []

    def _http(url: str, **_: Any) -> dict[str, Any]:
        calls.append(url)
        reply = '{"remaining":"nothing","message":"Already open","actions":[],"done":true}'
        return {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]}

    provider = OpenAICompatibleProvider(base_url="http://localhost:1/v1", model="m", http_fn=_http, **kwargs)
    provider.installed_apps_fn = lambda: APPS
    return provider, calls


def test_open_app_waits_and_finishes_without_the_model() -> None:
    driver = _SlowApp()
    provider, calls = _provider()
    summary = _loop(driver, provider).run("Open Notes")
    assert summary.completed is True
    assert summary.final_text == "Notes is open."
    assert calls == []


def test_app_that_never_opens_is_not_reported_as_done() -> None:
    driver = _SlowApp()
    driver.polls = None
    provider, calls = _provider()
    summary = _loop(driver, provider).run("Open Notes")
    assert summary.completed is False
    assert summary.aborted_reason == "Notes did not open"
    assert calls  # The model was asked and wrongly said "done".


def test_website_finishes_once_a_browser_is_in_front() -> None:
    driver = _SlowApp()
    driver.app = "Google Chrome"
    provider, calls = _provider()
    provider.front_app_fn = lambda: driver.get_frontmost_app()[1]
    summary = _loop(driver, provider).run("Go to youtube.com")
    assert summary.final_text == "Opened youtube.com."
    assert calls == []


def test_website_that_opened_another_app_is_not_reported_as_done() -> None:
    driver = _SlowApp()
    driver.app = "Calculator"
    provider, calls = _provider()
    summary = _loop(driver, provider).run("Go to Amazon and search for tea")
    assert summary.completed is False
    assert summary.aborted_reason == "Amazon did not open"
    assert calls  # The model was asked and wrongly said "done".


def test_failed_website_is_not_listed_as_done() -> None:
    prompts: list[str] = []
    driver = _SlowApp()
    driver.polls = None
    provider, _ = _provider()
    answer = provider._http

    def _http(url: str, **kwargs: Any) -> dict[str, Any]:
        prompts.append(str(kwargs))
        return answer(url, **kwargs)

    provider._http = _http
    _loop(driver, provider).run("Go to Amazon and search for tea")
    assert "Amazon is not open" in prompts[0]
    assert "went to Amazon" not in prompts[0]


@pytest.mark.parametrize(
    "target",
    ["", " ", "/etc/passwd", "file:///etc/passwd", "../x", "-a", "mailto:a@b.c", "javascript:alert(1)", "A\nB", "https:///x", "x-apple:y"],
)
def test_open_refuses_anything_but_websites_and_app_names(target: str) -> None:
    ran: list[Any] = []
    driver = MacOSLocalDriver(subprocess_runner=lambda *a, **k: ran.append(a))
    with pytest.raises(ValueError):
        validate_action(Action(kind="open", text=target, intent="x"))
    with pytest.raises(ValueError):
        driver.open_target(target)
    assert ran == []


def test_open_runs_macos_open_without_a_shell() -> None:
    ran: list[Any] = []

    def _runner(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ran.append(args)
        assert not kwargs.get("shell")
        return subprocess.CompletedProcess(args, 1 if "Nope" in args else 0, "", "")

    driver = MacOSLocalDriver(subprocess_runner=_runner)
    driver.open_target("https://amazon.com/s?k=a;b")
    driver.open_target("Google Chrome")
    assert ran == [["/usr/bin/open", "https://amazon.com/s?k=a;b"], ["/usr/bin/open", "-a", "Google Chrome"]]
    with pytest.raises(RuntimeError, match="Nope"):
        driver.open_target("Nope")


def test_opening_still_needs_approval_and_stays_out_of_logs() -> None:
    action = Action(kind="open", text="https://a.com/s?q=secret", intent="Go to a.com")
    asked: list[str] = []
    gate = SafetyGate(policy=SafetyPolicy(mode="supervised-auto"), confirm_fn=lambda a, r: bool(asked.append(a.summary())))
    gate.start_session()
    assert gate.evaluate(action, driver=MockDriver()).allowed is False
    assert "https://a.com/s?q=secret" in asked[0]
    assert "secret" not in action.redacted_summary()
    assert "secret" not in action.model_history_summary()


def test_model_cannot_ask_for_open_directly() -> None:
    with pytest.raises(ModelFormatError):
        parse_action_dict({"kind": "open", "text": "https://a.com", "intent": "x"})


def test_user_instructions_turn_shortcuts_off() -> None:
    provider, calls = _provider(custom_instructions="Never open Notes.")
    _loop(_SlowApp(), provider).run("Open Notes")
    assert calls


def test_abort_message_names_the_real_problem() -> None:
    class _BadKey(MockDriver):
        def press_key(self, key: str) -> None:
            raise ValueError("Unknown macOS key: 'warp'")

    class _P:
        def next_turn(self, **_: Any) -> AgentTurnResult:
            return AgentTurnResult(actions=[Action(kind="press_key", key="warp", intent="x")])

    summary = _loop(_BadKey(), _P()).run("Press warp")
    assert summary.completed is False
    assert "warp" in str(summary.aborted_reason)


@pytest.mark.parametrize(
    ("text", "events"),
    [("25*4", ["2", "5", "*", "4"]), ("caf\u00e9 \U0001f600 ok", ["caf\u00e9 \U0001f600 ok"])],
)
def test_short_plain_text_is_typed_one_key_at_a_time(text: str, events: list[str]) -> None:
    sent: list[str] = []

    class _Quartz:
        def CGEventCreateKeyboardEvent(self, _src: Any, _code: int, down: bool) -> dict[str, Any]:  # noqa: N802
            return {"down": down}

        def CGEventKeyboardSetUnicodeString(self, event: dict[str, Any], _n: int, chars: str) -> None:  # noqa: N802
            event["chars"] = chars

    driver = MacOSLocalDriver.__new__(MacOSLocalDriver)
    driver._q = lambda: _Quartz()  # type: ignore[method-assign]
    driver._post = lambda event: sent.append(event["chars"]) if event["down"] else None  # type: ignore[method-assign]
    driver._sleep = lambda _s: None  # type: ignore[method-assign]
    driver.type_text(text)
    assert sent == events


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        (
            "search for flights from berlin to rome on 8 january and tell me the cheapest one",
            [{"kind": "open_website", "site": "google.com", "search": "flights from berlin to rome on 8 january"}, {"kind": "answer"}],
        ),
        (
            "go to amazon.com, search for desk lamps and compare the top results",
            [{"kind": "open_website", "site": "amazon.com", "search": "desk lamps"}, {"kind": "answer"}],
        ),
        (
            "search wikipedia for Tokyo and tell me its population",
            [{"kind": "open_website", "site": "wikipedia", "search": "Tokyo"}, {"kind": "answer"}],
        ),
        ("search for desk lamps and buy the cheapest one", None),
        ("search for brisk in Dictionary and tell me the meaning", None),
        ("search for sales in Excel and tell me the total", None),
        ("search for budget in this document and tell me the total", None),
    ],
)
def test_search_and_answer_plans_web_lookups_without_an_llm_call(goal: str, expected: Any) -> None:
    from hai.agent.shortcuts import search_and_answer

    assert search_and_answer(goal, [*APPS, "Dictionary"]) == expected
