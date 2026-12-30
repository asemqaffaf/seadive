"""Seadive looks in the right place, types only into fields, opens what it searched for, and stops when it is lost."""

from __future__ import annotations

from typing import Any

import pytest

from hai.agent import screen_list
from hai.agent.loop import AgentTurnResult, ModelFormatError, StepOutcome, TurnRecord
from hai.agent.planner import clean_plan, is_search_for
from hai.agent.providers import openai_compat
from hai.agent.providers.openai_compat import OpenAICompatibleProvider
from hai.agent.shortcuts import nearby_search
from hai.driver.ax_items import ScreenItem
from hai.driver.base import Action, ScreenFrame
from hai.reliability import shows_weather
from hai.safety.gate import SafetyDecision

FRAME = ScreenFrame(image_bytes=b"", mime_type="image/jpeg", capture_width=1, capture_height=1, native_width=1, native_height=1, timestamp_ms=0)
NOWHERE = ("AXGroup", "")
SEARCH = ScreenItem("search field", "Search", 76, 92, "[empty]")
SIDEBAR = ScreenItem("button", "Sidebar", 135, 52)
RESULTS = [
    ScreenItem("search field", "Search", 76, 92, 'contains "tokyo"'),
    ScreenItem("button", "Tokyo Station Marunouchi, Chiyoda, Tokyo", 76, 129),
    ScreenItem("button", "Tokyo Japan", 76, 158),
    ScreenItem("button", "Wind", 500, 300),
]


def _planned(steps: list[dict[str, str]], goal: str, items: list[ScreenItem], front: str = "Weather") -> OpenAICompatibleProvider:
    provider = OpenAICompatibleProvider(model="m", http_fn=lambda url, **kwargs: pytest.fail("no model is needed"))
    provider.reasoning_effort = "none"
    provider.installed_apps_fn = lambda: ["Weather", "Calendar"]
    provider.front_app_fn = lambda: front
    provider.screen_items_fn = lambda: items
    provider.request = provider._plan_goal = goal
    provider._plan = steps
    return provider


def _typed(text: str) -> tuple[list[TurnRecord], list[StepOutcome]]:
    action = Action(kind="type_text", text=text, press_enter=True, intent="Type into Search")
    outcomes = [StepOutcome(1, action, SafetyDecision(True, False, ""), executed=True)]
    return [TurnRecord(turn=1, model_text=None, outcomes=outcomes)], outcomes


@pytest.mark.parametrize(
    ("goal", "query"),
    [
        ("events around me", "events around me"),
        ("Find me a good pizza place near me, please", "a good pizza place near me"),
        ("what events are happening around me?", "what events are happening around me"),
        ("show me the pharmacies nearby", "pharmacies nearby"),
        ("which bluetooth devices are nearby", None),
        ("remind me to buy milk when I am near here", None),
        ("find a cafe near me and send it to Sam", None),
        ("what is the weather", None),
    ],
)
def test_what_is_nearby_is_looked_up_on_the_web(goal: str, query: str | None) -> None:
    assert nearby_search(goal) == query


def test_the_app_in_front_does_not_matter_for_that() -> None:
    provider = _planned([], "", [])
    web = {"kind": "open_website", "site": "google.com", "search": "events around me"}
    assert provider._make_plan("events around me") == [web, {"kind": "answer"}]


@pytest.mark.parametrize(("where", "kinds"), [("web", ["open_website", "answer"]), ("app", ["on_screen", "answer"])])
def test_a_question_the_app_cannot_answer_goes_to_the_web(where: str, kinds: list[str]) -> None:
    provider = _planned([{"kind": "answer"}], "who won the world cup in 2022", [SEARCH, *RESULTS[1:]])
    provider._sought_table, provider._scrolls = True, openai_compat.MAX_ANSWER_SCROLLS
    provider._answer = lambda *_: (None, "")  # type: ignore[method-assign]
    provider._ask_json = lambda *_a, **_k: {"where": where}  # type: ignore[method-assign]
    provider._do_tasks = lambda *_: AgentTurnResult(actions=[Action(kind="wait", seconds=1)])  # type: ignore[method-assign]
    turn = provider._planned_turn(provider.request, FRAME, [], [])
    assert turn is not None and turn.actions
    assert [step["kind"] for step in provider._plan or []] == kinds


@pytest.mark.parametrize("goal", ["what does this page say", "what is the weather in paris"])
def test_what_is_in_front_or_in_a_named_app_stays_there(goal: str) -> None:
    provider = _planned([{"kind": "answer"}], goal, [SEARCH])
    assert provider._belongs_on_web() is False  # Without asking the model.


def test_this_weekend_is_not_about_the_window() -> None:
    provider = _planned([{"kind": "answer"}], "which concerts are there this weekend", [SEARCH])
    provider._ask_json = lambda *_a, **_k: {"where": "web"}  # type: ignore[method-assign]
    assert provider._belongs_on_web() is True


def test_a_search_for_the_weather_keeps_the_word_weather() -> None:
    steps = [{"kind": "open_website", "site": "weather.com", "search": "tokyo"}, {"kind": "answer"}]
    assert clean_plan(steps, "show me the weather in tokyo", ["Safari"], "Safari")[0]["search"] == "weather tokyo"


def test_typing_that_would_go_nowhere_goes_into_the_only_field() -> None:
    typing = {"kind": "type_text", "item": 0, "text": "tokyo"}
    items = [SIDEBAR, SEARCH]
    assert screen_list.into_a_field([typing], items, NOWHERE) == [{**typing, "item": 2}]
    assert screen_list.into_a_field([typing], items, ("AXTextField", "")) == [typing]
    assert screen_list.into_a_field([typing], items, None) == [typing]  # macOS does not say.
    assert screen_list.into_a_field([typing], [SIDEBAR], NOWHERE) == [typing]  # A calculator has no field.
    for texts, fields in (("tokyo", [SEARCH, SEARCH]), ("open the item that shows the answer to: " * 2, [SEARCH])):
        with pytest.raises(ModelFormatError, match="no text field is selected"):
            screen_list.into_a_field([{**typing, "text": texts}], fields, NOWHERE)


def test_guessed_typing_clicks_the_field_first() -> None:
    provider = _planned([], "tokyo", [])
    provider.screen_items_fn = lambda: [SEARCH, *[ScreenItem("button", f"b{i}", i, i) for i in range(9)]]
    provider.focused_field_fn = lambda: NOWHERE
    provider._ask_from_list = lambda *_: None  # type: ignore[method-assign]
    provider._ask_for_step = lambda *_a, **_k: AgentTurnResult(actions=[Action(kind="type_text", text="tokyo")])  # type: ignore[method-assign]
    actions = provider._ask_on_screen("tokyo", FRAME, [], [], ["tokyo"]).actions
    assert [(a.kind, a.x, a.y) for a in actions] == [("click", 76, 92), ("type_text", None, None)]


def test_a_panel_with_the_search_field_is_not_hidden() -> None:
    shown = [SIDEBAR, SEARCH, ScreenItem("button", "Wind", 1, 1)]
    assert screen_list.without_panel_switches(shown, "find tokyo") == shown[1:]
    assert screen_list.without_panel_switches(shown, "hide the sidebar") == shown
    closed = [SIDEBAR, ScreenItem("button", "Show Sidebar", 1, 1), ScreenItem("button", "Hide Inspector", 1, 1)]
    assert screen_list.without_panel_switches(closed, "find tokyo") == closed[:2]


def test_the_closest_result_of_a_search() -> None:
    assert screen_list.matching_result(RESULTS, "tokyo") is RESULTS[2]
    assert screen_list.matching_result(RESULTS, "paris") is None
    assert screen_list.matching_result(RESULTS[1:], "tokyo") is None  # Nothing is being searched.


@pytest.mark.parametrize(
    ("request_", "typed", "expected"),
    [
        ("show me the weather in tokyo", "tokyo", True),
        ("search for the weather in tokyo", "Tokyo", True),
        ("open tokyo", "tokyo", True),
        ("search for budget", "budget", False),
        ("search for lo-fi in music", "lo-fi", False),
    ],
)
def test_when_a_list_of_results_is_not_enough(request_: str, typed: str, expected: bool) -> None:
    assert screen_list.wants_it_open(request_, typed) is expected


@pytest.mark.parametrize("last", [[], [{"kind": "answer"}]])
def test_the_result_is_opened_after_a_search(last: list[dict[str, str]]) -> None:
    items: list[ScreenItem] = RESULTS[:1]
    provider = _planned([{"kind": "on_screen", "task": "search for the weather in tokyo"}, *last], "show me the weather in tokyo", items)
    provider._sought_table = True
    history, outcomes = _typed("tokyo")
    slow = provider._planned_turn(provider.request, FRAME, history, outcomes)
    assert slow is not None and [a.kind for a in slow.actions] == ["wait"]  # The list is still empty.
    items += RESULTS[1:]
    turn = provider._planned_turn(provider.request, FRAME, history, [])
    assert turn is not None and [(a.kind, a.intent) for a in turn.actions] == [("click", "Open Tokyo Japan"), ("wait", "Wait for the page")]


def test_one_search_is_one_task() -> None:
    assert is_search_for("search for the weather in tokyo", "tokyo")
    assert not is_search_for("search for tokyo and open the first result", "tokyo")
    assert not is_search_for("type tokyo", "tokyo") and not is_search_for("search for paris", "tokyo")


def test_guessing_ends_when_it_leads_nowhere() -> None:
    provider = _planned([], "find it", [])
    provider.screen_items_fn = lambda: [ScreenItem("button", f"b{i}", i, i) for i in range(9)]
    provider._ask_from_list = lambda *_: None  # type: ignore[method-assign]
    provider._ask_for_step = lambda *_a, **_k: AgentTurnResult(actions=[Action(kind="click", x=1, y=1)])  # type: ignore[method-assign]
    turns: list[Any] = [provider._ask_on_screen("find it", FRAME, [], [], ["find it"]) for _ in range(openai_compat.MAX_GUESSES + 1)]
    assert not any(turn.done for turn in turns[:-1])
    assert turns[-1].done and "did not find how to do this in Weather" in turns[-1].final_text


def test_a_suggestion_is_not_the_weather() -> None:
    assert not shows_weather("tokyo", "Weather", "search contains tokyo tokyo japan machida, 9 degrees celsius")
    assert shows_weather("tokyo", "Weather", "search contains tokyo tokyo, 9 degrees celsius, mostly sunny")
    assert shows_weather("tokyo", "Google Chrome", "weather tokyo 9 \u00b0c")
