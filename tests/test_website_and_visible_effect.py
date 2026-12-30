"""Websites open in one step, and "done" is not believed when typing never appeared."""

from __future__ import annotations

import json
from typing import Any

import pytest
from PIL import Image, ImageDraw

from hai.agent.loop import NO_EFFECT_CLICK_ERROR, NO_FIELD_ERROR, AgentLoop, AgentTurnResult, ModelFormatError
from hai.agent.loop import screen_changed
from hai.agent.providers.openai_compat import (
    NEXT_STEP_RESPONSE_FORMAT,
    OpenAICompatibleProvider,
    website_url,
)
from hai.driver.base import Action, encode_image_to_frame
from hai.driver.mock import MockDriver
from hai.safety.gate import SafetyGate, SafetyPolicy


@pytest.mark.parametrize(
    ("site", "search", "url"),
    [
        ("amazon.com", "big deal", "https://amazon.com/s?k=big+deal"),
        ("Amazon", "", "https://amazon.com"),
        ("www.amazon.co.jp", "tea", "https://www.amazon.co.jp/s?k=tea"),
        ("https://github.com/a/b", "", "https://github.com/a/b"),
        ("example.org", "x & y", "https://www.google.com/search?q=x+%26+y+site%3Aexample.org"),
        ("best ramen", "", "https://google.com/search?q=best+ramen"),
        ("javascript:alert(1)", "", "https://google.com/search?q=javascript%3Aalert%281%29"),
        ("file:///etc/passwd", "", "https://google.com/search?q=file%3A%2F%2F%2Fetc%2Fpasswd"),
    ],
)
def test_website_url(site: str, search: str, url: str) -> None:
    assert website_url(site, search) == url


def test_website_url_rejects_control_characters() -> None:
    with pytest.raises(ModelFormatError):
        website_url("amazon.com", "tea\nrm -rf")


@pytest.mark.parametrize("front", ["Google Chrome", "Notes", None])
def test_open_website_uses_the_address_bar_or_the_default_browser(front: str | None) -> None:
    provider = OpenAICompatibleProvider(base_url="http://localhost:1/v1", model="m")
    provider.front_app_fn = lambda: front
    reply = {"done": False, "message": "", "actions": [{"kind": "open_website", "site": "amazon.com", "search": "tea"}]}
    actions = provider._parse_response({"choices": [{"message": {"content": json.dumps(reply)}}]}).actions
    if front == "Google Chrome":
        assert [a.kind for a in actions] == ["hotkey", "type_text", "press_key", "wait"]
        assert actions[0].keys == ("meta", "l")
        assert actions[1].text == "https://amazon.com/s?k=tea"
    else:
        assert [a.kind for a in actions] == ["open", "wait"]
        assert actions[0].text == "https://amazon.com/s?k=tea"


class _FieldDriver(MockDriver):
    """Typed text shows up only after a click has selected the field."""

    selected = False
    shown = ""

    def click(self, *args: Any, **kwargs: Any) -> None:
        super().click(*args, **kwargs)
        self.selected = True

    def type_text(self, text: str, *args: Any, **kwargs: Any) -> None:
        super().type_text(text, *args, **kwargs)
        if self.selected:
            self.shown += text

    def screenshot(self, max_width: int = 1280, quality: int = 80) -> Any:
        img = Image.new("RGB", (640, 400), (30, 30, 30))
        ImageDraw.Draw(img).text((50, 200), self.shown, fill=(255, 255, 255))
        return encode_image_to_frame(img, native_width=640, native_height=400, max_width=640)


def _run(driver: MockDriver, turns: list[AgentTurnResult]) -> tuple[Any, list[list[str | None]]]:
    seen: list[list[str | None]] = []
    replies = iter(turns)

    class _P:
        def next_turn(self, *, previous_outcomes: Any, **_: Any) -> AgentTurnResult:
            seen.append([o.error for o in previous_outcomes])
            return next(replies)

    loop = AgentLoop(
        driver=driver,
        provider=_P(),
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="confirm"), confirm_fn=lambda a, r: True),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    return loop.run("Type big deal"), seen


# raw_name is set the way real providers set it.
_TYPE = AgentTurnResult(actions=[Action(kind="type_text", text="big deal", intent="Type", raw_name="type_text")])
_CLICK = AgentTurnResult(actions=[Action(kind="click", x=500, y=500, intent="Click field", raw_name="click")])
_DONE = AgentTurnResult(done=True, final_text="Done")


def test_model_is_told_when_typing_did_not_appear_and_can_retry() -> None:
    driver = _FieldDriver()
    summary, seen = _run(driver, [_TYPE, _CLICK, _TYPE, _DONE])
    assert summary.completed is True
    assert driver.shown == "big deal"
    assert seen[1] == [NO_FIELD_ERROR]
    assert seen[2] == [NO_EFFECT_CLICK_ERROR]
    assert seen[3] == [None]


def test_done_is_refused_when_the_text_never_appeared() -> None:
    summary, _ = _run(_FieldDriver(), [_TYPE, _DONE, _DONE])
    assert summary.completed is False
    assert "no text field" in str(summary.aborted_reason)


def test_blinking_cursor_and_menu_bar_clock_are_not_a_change() -> None:
    def frame(caret: bool, clock: str) -> Any:
        img = Image.new("RGB", (1280, 800), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((1200, 5), clock, fill=(0, 0, 0))
        if caret:
            draw.rectangle((300, 300, 301, 318), fill=(0, 0, 0))
        return encode_image_to_frame(img, native_width=1280, native_height=800, max_width=1280)

    assert screen_changed(frame(False, "3:30"), frame(True, "3:31")) is False


def test_reply_filed_as_reasoning_is_still_read_and_still_strict() -> None:
    provider = OpenAICompatibleProvider(base_url="http://localhost:1/v1", model="m")
    reply = '{"remaining":"x","message":"","actions":[{"kind":"wait","seconds":1,"intent":"w"}],"done":false}'
    result = provider._parse_response({"choices": [{"message": {"content": "", "reasoning_content": reply}}]})
    assert [a.kind for a in result.actions] == ["wait"]
    with pytest.raises(ModelFormatError):
        provider._parse_response({"choices": [{"message": {"content": "", "reasoning_content": "I should click"}}]})


def test_done_is_asked_after_the_actions() -> None:
    schema = NEXT_STEP_RESPONSE_FORMAT["json_schema"]["schema"]
    assert list(schema["properties"]) == schema["required"] == ["remaining", "message", "actions", "done"]
