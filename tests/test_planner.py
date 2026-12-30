"""Seadive finishes every part of a request, answers questions, and shows the mouse at work."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest
from PIL import Image

from hai.agent.loop import AgentLoop, looks_blank, takes_long_text
from hai.agent.planner import clean_plan, is_click_for, is_typing_for, needs_plan, resolve_app
from hai.agent.providers.openai_compat import OpenAICompatibleProvider, website_url
from hai.agent.shortcuts import leading_steps, simple_command
from hai.desktop.controller import stop_message
from hai.driver.base import ScreenFrame
from hai.driver.macos_local import MacOSLocalDriver
from hai.driver.mock import MockDriver
from hai.safety.gate import SafetyGate, SafetyPolicy

APPS = ["Calculator", "Gemini", "Google Chrome", "Microsoft Word", "Passwords", "Safari"]


def _app(name: str) -> dict[str, str]:
    return {"kind": "open_app", "name": name}


def _site(site: str, search: str = "") -> dict[str, str]:
    return {"kind": "open_website", "site": site, "search": search}


def _do(task: str) -> dict[str, str]:
    return {"kind": "on_screen", "task": task}


def _write(what: str) -> dict[str, str]:
    return {"kind": "write", "what": what}


ANSWER = {"kind": "answer"}
NEW = {"kind": "new_document"}


@pytest.mark.parametrize(
    ("goal", "raw", "expected"),
    [
        ("open word and type hi", [_app("Word"), _do("type hi")], [_app("Microsoft Word"), _do("type hi")]),
        ("open word and write a poem", [_app("Word"), _do("write a poem")], [_app("Microsoft Word"), {**NEW, "if_possible": "yes"}, _write("a poem")]),
        ("now write research about LLMs", [_do("type 'research about LLMs' and press Enter")], [_write("research about LLMs")]),
        (
            "create a new document and write in it about LLMs",
            [_do("create a new document and write about LLMs")],
            [NEW, _write("about LLMs")],
        ),
        ("make a new document", [_do("make a new document")], [NEW]),
        ("write hello on the page", [_do("write hello on the page")], [_do("write hello on the page")]),
        ("write an email to Sam about lunch", [_do("write an email to Sam about lunch")], [_do("write an email to Sam about lunch")]),
        ("now write about LLMs", [_app("Code"), NEW, _write("about LLMs")], [_write("about LLMs")]),
        (
            "open gemini and ask it to write a poem about cats",
            [_app("Gemini"), _write("a poem about cats")],
            [_app("Gemini"), _do("write a poem about cats")],
        ),
        (
            "write an email in gmail to Sam about lunch",
            [_site("gmail.com"), NEW, _write("an email to Sam about lunch")],
            [_site("gmail.com"), _do("write an email in gmail to Sam about lunch")],
        ),
        ("check my latest email", [_site("google.com", "latest email"), ANSWER], [_site("gmail.com"), ANSWER]),
        ("open my Gmail", [_app("Mail")], [_site("gmail")]),
        ("play jazz on youtube", [_app("YouTube"), _do("play jazz")], [_site("YouTube"), _do("play jazz")]),
        ("find a lamp on amazon", [_app("Safari"), _site("amazon.com", "lamp"), ANSWER], [_site("amazon.com", "lamp"), ANSWER]),
        ("open safari and go to amazon", [_app("Safari"), _site("amazon.com")], [_app("Safari"), _site("amazon.com")]),
        (
            "open wikipedia, search for fuji and tell me how high it is",
            [_site("wikipedia.org", "fuji"), _do("find the height of fuji and tell me"), ANSWER],
            [_site("wikipedia.org", "fuji"), ANSWER],
        ),
        ("go to google.com and tap Images", [_app("Google Chrome"), _site("google.com"), _do("tap")], [_site("google.com"), _do("tap")]),
        (
            "open calculator, calculate 25*4 and tell me the result",
            [_app("Calculator"), _do("calculate 25*4 and tell me the result"), ANSWER],
            [_app("Calculator"), _do("calculate 25*4"), ANSWER],
        ),
        ("scroll down and click ok", [_app("Code"), _do("scroll")], [_do("scroll")]),
        ("open gemini and say hi", [_site("gemini.com"), _do("type hi")], [_app("Gemini"), _do("type hi")]),
        ("weather in yokohama", [_site("weather.com", "yokohama"), ANSWER], [_site("google.com", "weather yokohama"), ANSWER]),
        ("open google and click images", [_site("google.com", "images"), _do("click images")], [_site("google.com"), _do("click images")]),
        (
            "compare tea on amazon and ebay",
            [_site("amazon.com", "tea"), _site("ebay.com", "tea"), ANSWER],
            [_site("amazon.com", "tea"), ANSWER, _site("ebay.com", "tea"), ANSWER],
        ),
        ("go to amazon and find the best lamp", [_site("amazon.com", "lamp"), _do("find the best lamp")], [_site("amazon.com", "lamp"), ANSWER]),
        ("what is 2+2 in calculator", [_app("Calculator"), _do("type 2+2")], [_app("Calculator"), _do("type 2+2"), ANSWER]),
        (
            "find the cheapest tea on amazon and add it to the cart",
            [_site("amazon.com", "tea"), _do("find the cheapest and add it to the cart")],
            [_site("amazon.com", "tea"), _do("find the cheapest and add it to the cart")],
        ),
    ],
)
def test_plan_repairs(goal: str, raw: list[Any], expected: list[Any]) -> None:
    assert clean_plan(raw, goal, APPS, "Code") == expected


@pytest.mark.parametrize("raw", [None, "x", [1], [{"kind": "run_shell", "cmd": "ls"}], [{"kind": "open_app"}], [_do(" ")]])
def test_unusable_plans_are_refused(raw: Any) -> None:
    assert clean_plan(raw, "do it", APPS, None) == []


def test_app_names() -> None:
    assert resolve_app("word", APPS) == "Microsoft Word"
    assert resolve_app("Safary", APPS) == "Safari"
    assert resolve_app("Photoshop", APPS) is None


def test_single_actions_are_not_planned() -> None:
    assert not needs_plan("Click the Images link")
    assert needs_plan("Click Images and tell me what you see")
    assert needs_plan("find the best offer on amazon")


@pytest.mark.parametrize("goal", ["Can you open Safari for me?", "hey, please open safari", "could you open Safari please"])
def test_polite_wording_still_skips_the_model(goal: str) -> None:
    assert simple_command(goal, APPS) == _app("Safari")


class _Mac(MockDriver):
    """Whatever is opened comes to the front at once."""

    front = "Code"

    def open_target(self, target: str) -> None:
        super().open_target(target)
        self.front = "Safari" if target.startswith("http") else target

    def get_frontmost_app(self) -> tuple[int | None, str | None]:
        return (hash(self.front) % 1000 + 1, self.front)


class _Doc(_Mac):
    """The screen changes with every action, as in a real document."""

    changes = 0

    def _changed(self) -> None:
        self.changes += 1

    def hotkey(self, *args: Any, **kwargs: Any) -> None:
        self._changed()
        super().hotkey(*args, **kwargs)

    def type_text(self, *args: Any, **kwargs: Any) -> None:
        self._changed()
        super().type_text(*args, **kwargs)

    def click(self, *args: Any, **kwargs: Any) -> None:
        self._changed()
        super().click(*args, **kwargs)

    def screenshot(self, *args: Any, **kwargs: Any) -> ScreenFrame:
        image = Image.new("RGB", (400, 250), "white")
        for i in range(self.changes):
            image.paste("black", (20, 20 + 40 * i, 380, 50 + 40 * i))
        return _frame(image)


def _run(goal: str, replies: list[dict[str, Any]], driver: MockDriver | None = None) -> tuple[Any, MockDriver, list[Any]]:
    asked: list[Any] = []

    def _http(url: str, *, payload: Any = None, **_: Any) -> dict[str, Any]:
        asked.append(payload)
        return {"choices": [{"message": {"content": json.dumps(replies.pop(0))}, "finish_reason": "stop"}]}

    driver = driver or _Mac()
    provider = OpenAICompatibleProvider(base_url="http://localhost:1/v1", model="m", http_fn=_http)
    provider.installed_apps_fn = lambda: APPS
    provider.front_app_fn = lambda: driver.get_frontmost_app()[1]
    loop = AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="confirm"), confirm_fn=lambda a, r: True),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    return loop.run(goal), driver, asked


def _step(*actions: dict[str, Any], done: bool = False, message: str = "ok") -> dict[str, Any]:
    return {"remaining": "x", "message": message, "actions": list(actions), "done": done}


def test_search_is_followed_by_an_answer() -> None:
    summary, driver, asked = _run(
        "go to amazon and find the price of a lamp",
        [
            {"steps": [_site("amazon.com", "lamp"), ANSWER]},
            {"seen": "A: 5, B: 9", "answer": "Lamp A is cheapest at $5.", "visible": True},
        ],
    )
    assert summary.completed is True
    assert summary.final_text == "Lamp A is cheapest at $5."
    assert [kind for kind, _ in driver.events].count("open") == 1
    assert "image_url" not in str(asked[0])  # The plan needs no screenshot, so it is quick.


def test_the_best_of_a_list_is_not_picked_from_the_first_screen_alone() -> None:
    summary, driver, asked = _run(
        "find the cheapest lamp on amazon",
        [
            {"steps": [_site("amazon.com", "lamp"), ANSWER]},
            {"seen": "Lamp A: 9", "answer": "Lamp A at $9.", "visible": True},
            {"seen": "Lamp B: 4", "answer": "Lamp B is cheapest at $4.", "visible": True},
        ],
    )
    assert [kind for kind, _ in driver.events].count("scroll") == 1
    assert "Lamp A: 9" in str(asked[2])
    assert summary.final_text == "Lamp B is cheapest at $4."


def test_scrolls_for_an_answer_and_admits_when_there_is_none() -> None:
    missing = {"seen": "", "answer": "maybe 5", "visible": False}
    summary, driver, _ = _run("what does a lamp cost on amazon", [{"steps": [_site("amazon.com", "lamp"), ANSWER]}, *[missing] * 3])
    assert [kind for kind, _ in driver.events].count("scroll") == 2
    assert "could not find" in str(summary.final_text)


def test_done_is_doubted_once_when_nothing_was_done() -> None:
    click = {"kind": "click", "x": 300, "y": 300, "intent": "Click the first video"}
    summary, driver, asked = _run(
        "play jazz on youtube",
        [{"steps": [_site("youtube.com", "jazz"), _do("play the first video")]}, _step(done=True), _step(click, message="Playing jazz")],
    )
    assert [kind for kind, _ in driver.events].count("click") == 1
    assert "not every step was done" in str(asked[2])
    assert summary.completed is True


def test_every_page_of_a_comparison_is_read() -> None:
    summary, _, asked = _run(
        "compare tea on amazon and ebay",
        [
            {"steps": [_site("amazon.com", "tea"), _site("ebay.com", "tea"), ANSWER]},
            {"seen": "Amazon: $4", "answer": "$4", "visible": True},
            {"seen": "", "answer": "$4 on Amazon", "visible": True},
            {"seen": "eBay: $6", "answer": "$6", "visible": True},
            {"seen": "", "answer": "Amazon is cheaper: $4, not $6.", "visible": True},
        ],
    )
    assert "Amazon: $4" in str(asked[-1])
    assert summary.final_text == "Amazon is cheaper: $4, not $6."


def test_typing_that_finishes_the_goal_needs_no_last_look() -> None:
    typed = {"kind": "type_text", "text": "hi", "press_enter": True, "intent": "Send hi"}
    summary, _, asked = _run("open gemini and say hi", [{"steps": [_app("Gemini"), _do("type hi and send it")]}, _step(typed, done=True)])
    assert summary.completed is True
    assert len(asked) == 2


POEM = {"title": "Cats", "text": "Cats sleep all day.\n\nAt night they **run**."}


def test_new_document_and_text_need_no_look_at_the_screen() -> None:
    summary, driver, asked = _run(
        "open word and write about cats", [{"steps": [_app("Word"), _write("a text about cats")]}, POEM], _Doc()
    )
    assert summary.completed is True
    assert ("hotkey", "meta+n") in [(k, "+".join(p.get("keys", []))) for k, p in driver.events]
    typed = [p["text"] for k, p in driver.events if k == "type_text"]
    assert typed == ["Cats\n\nCats sleep all day.\n\nAt night they run."]
    assert "check the facts" in str(summary.final_text)
    assert all("image_url" not in str(payload) for payload in asked)


def test_long_text_never_goes_into_a_search_box() -> None:
    class _Search(_Doc):
        in_search = True

        def get_focused_field(self) -> tuple[str, str]:
            return ("AXTextField", "Search") if self.in_search else ("AXTextArea", "")

        def click(self, *args: Any, **kwargs: Any) -> None:
            self.in_search = False
            super().click(*args, **kwargs)

    page = {"kind": "click", "x": 500, "y": 500, "intent": "Click the empty page of the document"}
    summary, driver, _ = _run("now write about cats", [{"steps": [_write("a text about cats")]}, POEM, _step(page), POEM], _Search())
    assert summary.completed is True
    assert [k for k, _ in driver.events if k in ("click", "type_text")] == ["click", "type_text"]


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        (("AXSplitGroup", ""), True),
        (("AXTextArea", "Research about cats"), True),
        (("AXTextArea", "Search"), False),
        (("AXSearchField", ""), False),
        (("AXTextField", "Subject"), False),
    ],
)
def test_which_fields_take_long_text(field: tuple[str, str], expected: bool) -> None:
    assert takes_long_text(field) is expected


def test_item_that_was_only_selected_is_double_clicked() -> None:
    class _Gallery(_Mac):
        def screenshot(self, *args: Any, **kwargs: Any) -> ScreenFrame:
            return _frame(Image.new("RGB", (400, 250), "white"))  # Nothing ever changes.

        def get_labels_near(self, x: float, y: float) -> list[tuple[str, float, float]]:
            return [("Blank Document", 250.0, 200.0)]

    pick = {"kind": "click", "x": 246, "y": 200, "intent": "Select Blank Document"}
    _, driver, _ = _run("click it and go on", [{"steps": [_do("set up a page")]}, _step(pick), _step(pick), _step(done=True)], _Gallery())
    assert [p["clicks"] for k, p in driver.events if k == "click"] == [1, 2]


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("stopped by user", "Stopped."),
        ("Stuck-loop detected: repeated identical action 3 consecutive unchanged turns", "The step was: Create new document."),
        ("There is no app named 'X' on this Mac", "There is no app named 'X' on this Mac"),
    ],
)
def test_bar_says_why_a_run_ended(reason: str, expected: str) -> None:
    assert expected in stop_message(reason, "Create new document")


def test_site_in_a_named_browser_needs_no_model() -> None:
    assert leading_steps("Open my Gmail from chrome", APPS) == ([_app("Google Chrome"), _site("Gmail")], "")


def test_missing_app_stops_at_once_with_the_reason() -> None:
    class _NoApp(_Mac):
        def open_target(self, target: str) -> None:
            raise RuntimeError(f"There is no app named {target!r} on this Mac")

    summary, _, asked = _run("open photoshop and draw a cat", [{"steps": [_app("Photoshop"), _do("draw a cat")]}], _NoApp())
    assert summary.completed is False
    assert "no app named 'Photoshop'" in str(summary.aborted_reason)
    assert len(asked) == 1


def test_opening_and_one_click_needs_no_plan() -> None:
    click = {"kind": "click", "x": 300, "y": 300, "intent": "Click Images"}
    summary, driver, asked = _run("go to google.com and click the Images link", [_step(click)])
    assert summary.completed is True  # The click worked, so the model is not asked again.
    assert [kind for kind, _ in driver.events].count("open") == 1
    assert all("image_url" in str(payload) for payload in asked)


@pytest.mark.parametrize("site", ["wikipedia", "wikipedia.org", "en.wikipedia.org", "Wikipedia.com"])
def test_wikipedia_search_goes_to_the_article(site: str) -> None:
    assert website_url(site, "mount fuji") == "https://en.wikipedia.org/w/index.php?search=mount+fuji"


@pytest.mark.parametrize(
    ("task", "intent", "expected"),
    [
        ("click the Images link", "Click the Images link", True),
        ("play the first video", "Click the first video", True),
        ("start a new chat", "Click New chat", True),
        ("play the first video", "Close the cookie popup", False),
        ("click the Images link", "Click the Gmail link", False),
        ("find the cheapest lamp", "Click the cheapest lamp", False),
        ("click Save and close the window", "Click Save", False),
    ],
)
def test_which_click_finishes_a_task(task: str, intent: str, expected: bool) -> None:
    assert is_click_for(task, intent) is expected


@pytest.mark.parametrize(
    ("task", "text", "submitted", "expected"),
    [
        ("type 25*4 and calculate", "25*4", True, True),
        ("type 25*4 and calculate", "25*4", False, False),
        ("calculate 25 times 4", "25*4", True, True),
        ("type hello world", "hello world", False, True),
        ("type hi and send it", "hi", False, False),
        ("write a poem about the sea", "The sea is blue", False, False),
        ("enter sam@example.com as the recipient and type I am late", "sam@example.com", False, False),
        ("type hello", "", False, False),
    ],
)
def test_which_typing_finishes_a_task(task: str, text: str, submitted: bool, expected: bool) -> None:
    assert is_typing_for(task, text, submitted) is expected


def test_calculation_is_typed_once_and_then_answered() -> None:
    typed = {"kind": "type_text", "text": "25*4", "press_enter": True, "intent": "Calculate"}
    summary, _, asked = _run(
        "open calculator, calculate 25*4 and tell me the result",
        [
            {"steps": [_app("Calculator"), _do("type 25*4 and calculate"), ANSWER]},
            _step(typed),
            {"seen": "100", "answer": "25*4 is 100.", "visible": True},
        ],
    )
    assert summary.final_text == "25*4 is 100."
    assert len(asked) == 3


def test_closing_a_popup_does_not_finish_the_task() -> None:
    popup = {"kind": "click", "x": 300, "y": 300, "intent": "Close the popup"}
    video = {"kind": "click", "x": 600, "y": 600, "intent": "Click the first video"}
    _, driver, _ = _run(
        "play jazz on youtube",
        [{"steps": [_site("youtube.com", "jazz"), _do("play the first video")]}, _step(popup), _step(video)],
    )
    assert [kind for kind, _ in driver.events].count("click") == 2


@pytest.mark.parametrize("intent", ["Click the I am human checkbox", "Tick I'm not a robot", "Solve the CAPTCHA"])
def test_human_checks_are_left_to_the_user(intent: str) -> None:
    tick = {"kind": "click", "x": 440, "y": 330, "intent": intent}
    summary, driver, asked = _run(
        "play jazz on youtube", [{"steps": [_site("youtube.com", "jazz"), _do("play the first video")]}, _step(tick)]
    )
    assert "click" not in [kind for kind, _ in driver.events]
    assert "prove you are human" in str(summary.final_text)
    assert len(asked) == 2


def _frame(image: Image.Image) -> ScreenFrame:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return ScreenFrame(buffer.getvalue(), "image/png", *image.size, *image.size, 0)


def test_blank_pages_are_recognized() -> None:
    page = Image.new("RGB", (200, 120), (60, 85, 95))
    page.paste("white", (0, 0, 200, 15))  # The browser's own toolbar does not count.
    assert looks_blank(_frame(page))
    page.paste("white", (80, 50, 120, 60))
    assert not looks_blank(_frame(page))


def test_mouse_glides_to_its_target_before_the_safety_check() -> None:
    order: list[str] = []

    class _Glider(_Mac):
        def glide_to(self, x: float, y: float) -> None:
            order.append(f"glide {x:.0f},{y:.0f}")

        def click(self, *args: Any, **kwargs: Any) -> None:
            order.append("click")
            super().click(*args, **kwargs)

    click = {"kind": "click", "x": 300, "y": 200, "intent": "Click it"}
    _run("click it", [_step(click), _step(done=True)], _Glider())
    assert order == ["glide 300,200", "click"]


def test_glide_moves_in_small_steps_and_ends_on_target() -> None:
    spots: list[tuple[float, float]] = []

    class _Quartz:
        kCGEventMouseMoved = kCGMouseButtonLeft = 0  # noqa: N815

        def CGEventCreateMouseEvent(self, _src: Any, _kind: int, spot: Any, _button: int) -> Any:  # noqa: N802
            return spot

    driver = MacOSLocalDriver.__new__(MacOSLocalDriver)
    driver._q = lambda: _Quartz()  # type: ignore[method-assign]
    driver._post = spots.append  # type: ignore[method-assign]
    driver._sleep = lambda _s: None  # type: ignore[method-assign]
    driver._norm_to_point = lambda x, y: (x, y)  # type: ignore[method-assign]
    driver.get_cursor_position = lambda: (0.0, 0.0)  # type: ignore[method-assign]
    driver.glide_to(800, 400)
    assert len(spots) > 10
    assert spots[-1] == (800, 400)
    assert all(b[0] > a[0] for a, b in zip(spots, spots[1:], strict=False))
