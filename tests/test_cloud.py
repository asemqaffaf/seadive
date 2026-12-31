"""Claude, ChatGPT and Gemini, against small servers that answer in the format of the real services."""

from __future__ import annotations

import io
import json
import math
import re
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from hai.agent.checking import CHECK_RESPONSE_FORMAT
from hai.agent.loop import AgentLoop, ModelFormatError, ProviderError
from hai.agent.memory import FOLLOW_UP_RESPONSE_FORMAT, PastRequest
from hai.agent.planner import PLAN_RESPONSE_FORMAT
from hai.agent.providers import cloud
from hai.agent.providers import openai_compat as base
from hai.agent.providers.cloud import ChatGPTProvider, ClaudeProvider, GeminiProvider, portable_schema, seen_size, without_nulls
from hai.agent.screen_list import list_response_format
from hai.agent.writing import LIST_FORMAT, table_format
from hai.desktop.config import DesktopConfig
from hai.desktop.controller import DesktopController
from hai.driver.base import ScreenFrame
from hai.driver.mock import MockDriver
from hai.safety.gate import SafetyGate, SafetyPolicy

FORMATS = [
    base.NEXT_STEP_RESPONSE_FORMAT, base.STAY_RESPONSE_FORMAT, base.ANSWER_RESPONSE_FORMAT, base.WRITE_RESPONSE_FORMAT,
    CHECK_RESPONSE_FORMAT, FOLLOW_UP_RESPONSE_FORMAT, PLAN_RESPONSE_FORMAT, LIST_FORMAT, base.FOLLOW_UP_AND_PLAN_FORMAT,
    list_response_format(5, True), table_format("a table with 3 rows"),
]  # fmt: skip


class Service:
    """Remembers the requests and answers each one with the next reply; the last one is repeated."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.replies: list[tuple[int, Any]] = []
        self.reply_to: Callable[[dict[str, Any]], tuple[int, Any]] | None = None  # By the request, instead of `replies`.
        self.wait = 0.0
        self.retired = ""  # Google's page about the models it retires.
        self.connections = 0
        self.hangs_up = False  # After each reply, without saying so before.
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                service.connections += 1

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if "deprecations" in self.path:
                    self.send_response(200 if service.retired else 404)
                    self.send_header("Content-Length", str(len(service.retired)))
                    self.end_headers()
                    self.wfile.write(service.retired.encode())
                else:
                    self._answer()

            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                service.requests.append(request)
                self._answer(request)

            def _answer(self, request: dict[str, Any] | None = None) -> None:
                service.headers.append(dict(self.headers))
                if service.reply_to and request:
                    status, body = service.reply_to(request)
                else:
                    status, body = service.replies.pop(0) if len(service.replies) > 1 else service.replies[0]
                time.sleep(service.wait)
                stream = isinstance(body, list) and "type" in body[0]  # Google sends its errors in a list.
                data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in body) if stream else json.dumps(body)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
                    self.send_header("Content-Length", str(len(data.encode())))
                    self.end_headers()
                    self.wfile.write(data.encode())
                    self.close_connection = self.close_connection or service.hangs_up
                except OSError:
                    pass  # The request was dropped, as it should be.

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[Service]:
    monkeypatch.setattr(GeminiProvider, "_rests", {})
    monkeypatch.setattr(GeminiProvider, "_refused", set())
    monkeypatch.setattr(GeminiProvider, "_lites", ("", FLASH))
    monkeypatch.setattr(GeminiProvider, "_listed_at", -math.inf)
    monkeypatch.setattr(cloud, "_retired", (-math.inf, frozenset()))
    monkeypatch.setattr(base, "_kept", {})
    made = Service()
    monkeypatch.setattr(cloud, "GEMINI_RETIRED_URL", f"{made.url}/deprecations.md")
    yield made
    made.server.shutdown()
    made.server.server_close()


def claude_reply(text: str, stop: str = "end_turn") -> tuple[int, Any]:
    usage = {"input_tokens": 5, "output_tokens": 5}
    message = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
        "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage,
    }  # fmt: skip
    return 200, [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": usage},
        {"type": "message_stop"},
    ]


def chatgpt_reply(text: str, finish: str = "stop") -> tuple[int, Any]:
    return 200, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}]}


REPLY = {"claude": claude_reply, "chatgpt": chatgpt_reply, "gemini": chatgpt_reply}
LITE, FLASH = cloud.GEMINI_MODELS
ITEMS = chatgpt_reply('{"items": ["a"]}')
CLICK = {"kind": "click", "x": 800, "y": 125, "button": None, "clicks": None, "intent": "the button"}
STEP = json.dumps({"remaining": "", "message": "click", "actions": [CLICK], "done": False})


def make(name: str, service: Service, **options: Any) -> Any:
    options = {"api_key": "test-key", "timeout_sec": 10.0, **options}
    if name == "claude":
        return ClaudeProvider(base_url=service.url, **options)
    return (ChatGPTProvider if name == "chatgpt" else GeminiProvider)(base_url=f"{service.url}/v1", **options)


def frame(width: int = 1600, height: int = 1000) -> ScreenFrame:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, "JPEG")
    return ScreenFrame(
        image_bytes=buffer.getvalue(), mime_type="image/jpeg", capture_width=width, capture_height=height,
        native_width=width, native_height=height, timestamp_ms=0,
    )  # fmt: skip


def step(provider: Any, picture: ScreenFrame) -> Any:
    return provider.next_turn(
        goal="click the button", latest_frame=picture, history=[], previous_outcomes=[], previous_interaction_id=None
    )


@pytest.mark.parametrize("name", ["claude", "chatgpt"])
def test_a_click_in_pixels_lands_at_the_right_place(name: str, service: Service) -> None:
    service.replies = [REPLY[name](STEP)]
    turn = step(make(name, service), frame())
    assert [(a.kind, a.x, a.y, a.button, a.clicks) for a in turn.actions] == [("click", 500.0, 125.0, "left", 1)]
    sent = json.dumps(service.requests[0])
    assert "1600 wide and 1000 high" in sent and "1000,1000" not in sent


@pytest.mark.parametrize("name", ["claude", "chatgpt"])
def test_a_click_outside_the_picture_is_refused(name: str, service: Service) -> None:
    service.replies = [REPLY[name](STEP.replace("800", "1700"))]
    with pytest.raises(ModelFormatError, match="outside the screenshot"):
        step(make(name, service), frame())


def test_what_claude_is_sent(service: Service) -> None:
    service.replies = [claude_reply(STEP)]
    step(make("claude", service, effort="high"), frame())
    request, headers = service.requests[0], {k.lower(): v for k, v in service.headers[0].items()}
    assert request["model"] == "claude-opus-5-6" and request["output_config"]["effort"] == "high"
    assert request["output_config"]["format"]["type"] == "json_schema" and request["fallbacks"] == "default"
    assert [part["type"] for part in request["messages"][0]["content"]] == ["image", "text"]
    assert not {"temperature", "reasoning_effort", "response_format", "tool_choice", "thinking"} & set(request)
    assert headers["authorization"] == "Bearer test-key" and "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    make("claude", service, model="claude-haiku-5-5")._ask_json("s", "t", LIST_FORMAT)
    assert "fallbacks" not in service.requests[1]


def test_what_chatgpt_is_sent(service: Service) -> None:
    service.replies = [chatgpt_reply(STEP)]
    step(make("chatgpt", service), frame())
    request = service.requests[0]
    assert request["model"] == "gpt-6.2-sol" and request["reasoning_effort"] == "low" and request["store"] is False
    assert request["max_completion_tokens"] == cloud.MAX_TOKENS
    assert not {"temperature", "max_tokens"} & set(request)
    picture = next(p for p in request["messages"][1]["content"] if p["type"] == "image_url")
    assert picture["image_url"]["detail"] == "original" and service.headers[0]["Authorization"] == "Bearer test-key"


def test_what_gemini_is_sent(service: Service) -> None:
    service.replies = [chatgpt_reply(STEP)]
    turn = step(make("gemini", service), frame())
    assert [(a.kind, a.x, a.y) for a in turn.actions] == [("click", 800.0, 125.0)]  # From 0 to 1000, not in pixels.
    request = service.requests[0]
    assert (request["model"], request["reasoning_effort"]) == ("gemini-flash-lite-latest", "minimal")
    assert set(request) == {"model", "messages", "reasoning_effort", "max_tokens", "response_format"}
    assert request["response_format"]["json_schema"]["strict"] is True
    picture = next(p for p in request["messages"][1]["content"] if p["type"] == "image_url")
    assert list(picture["image_url"]) == ["url"] and picture["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "(1000,1000) the bottom-right" in request["messages"][0]["content"]
    assert service.headers[0]["Authorization"] == "Bearer test-key"


def soon(happened: Callable[[], bool]) -> bool:
    """Whether something in the background happens within two seconds."""
    deadline = time.monotonic() + 2.0
    while not happened() and time.monotonic() < deadline:
        time.sleep(0.01)
    return happened()


def by_model(**answers: tuple[float, tuple[int, Any]]) -> Callable[[dict[str, Any]], tuple[int, Any]]:
    """How long each model needs, and its answer. The names are without dashes; the others answer at once."""

    def _reply(request: dict[str, Any]) -> tuple[int, Any]:
        seconds, answer = answers.get(re.sub(r"[-.]", "_", request["model"].removeprefix("gemini-")), (0.0, ITEMS))
        time.sleep(seconds)
        return answer

    return _reply


def ask(service: Service, model: str | None = None) -> tuple[Any, float, list[str]]:
    """The answer to one question, how long it took, and the models that were asked."""
    before, started = len(service.requests), time.monotonic()
    answer = make("gemini", service, model=model)._ask_json("s", "t", LIST_FORMAT)["items"]
    took = time.monotonic() - started
    return answer, took, [request["model"] for request in service.requests[before:]]


BUSY = 503, [{"error": {"message": "overloaded"}}]
OTHER_ITEMS = chatgpt_reply('{"items": ["b"]}')


def test_a_busy_gemini_model_is_replaced_at_once_and_for_a_while(service: Service) -> None:
    service.reply_to = by_model(flash_lite_latest=(0.0, BUSY))
    answer, took, asked = ask(service)
    assert (answer, asked) == (["a"], [LITE, FLASH]) and took < 0.9
    assert ask(service)[2] == [FLASH]  # The next task does not try it first either.


def test_the_chosen_gemini_model_and_a_quick_one_are_asked_at_the_same_time(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(cloud.PATIENCE_SEC, "minimal", 0.8)
    service.reply_to = by_model(chosen=(0.3, OTHER_ITEMS))
    answer, took, asked = ask(service, "gemini-chosen")
    assert answer == ["b"] and took < 0.8 and sorted(asked) == ["gemini-chosen", LITE]  # It has a moment to be the first.
    assert GeminiProvider.note_about("gemini-chosen") == ""

    service.reply_to = by_model(chosen=(3.0, OTHER_ITEMS))
    answer, took, _ = ask(service, "gemini-chosen")
    assert answer == ["a"] and 0.8 <= took < 1.5  # The quick one had answered long ago.
    assert GeminiProvider.note_about("gemini-chosen") == "gemini-chosen is slow, so a quicker model answers for now."
    answer, took, asked = ask(service, "gemini-chosen")
    assert (answer, asked) == (["a"], [LITE]) and took < 0.5  # So it is not even asked for a while.


def test_the_two_quick_gemini_models_race(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(cloud.PATIENCE_SEC, "minimal", 1.0)
    GeminiProvider.learn_models(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite", "gemini-4-flash-lite-preview"])
    older = "gemini-3.1-flash-lite"
    both_slow = {"3_1_flash_lite": (3.0, ITEMS), "flash_lite_latest": (3.0, ITEMS)}
    service.reply_to = by_model(**{**both_slow, "3_1_flash_lite": (0.1, ITEMS), "3_5_flash_lite": (0.1, ITEMS)})
    for _ in range(2):  # Bad luck is no reason to leave one out the next time.
        answer, took, asked = ask(service)
        assert (answer, sorted(asked)) == (["a"], [older, LITE]) and took < 0.5
    # The alias stands for the newest one, so that is not asked twice.
    assert sorted(ask(service, "gemini-3.5-flash-lite")[2]) == [older, "gemini-3.5-flash-lite"]

    service.reply_to = by_model(flash_lite_latest=(0.0, BUSY), **{"3_1_flash_lite": (0.3, ITEMS)})
    answer, took, asked = ask(service)
    assert (answer, sorted(asked)) == (["a"], [older, LITE]) and took < 0.5  # The big model is not needed.

    GeminiProvider._rests.clear()
    service.reply_to = by_model(**both_slow)
    answer, took, asked = ask(service)
    assert (answer, asked[2:]) == (["a"], [FLASH]) and 1.0 <= took < 1.5  # It is bigger, so it only helps out.
    assert ask(service)[2] == [FLASH]  # Both had much more time and were still not there.


def test_the_first_question_takes_in_a_model_that_is_listed_meanwhile(service: Service) -> None:
    service.reply_to = by_model(flash_lite_latest=(3.0, ITEMS))
    lites = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    threading.Timer(0.3, GeminiProvider.learn_models, [lites]).start()
    answer, took, asked = ask(service)
    assert (answer, asked) == (["a"], [LITE, "gemini-3.1-flash-lite"]) and 0.3 <= took < 1.0


def test_a_gemini_model_rests_longer_each_time_until_it_answers(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, now = make("gemini", service), [1000.0]
    monkeypatch.setattr(cloud.time, "monotonic", lambda: now[0])
    for pause in (60.0, 120.0, 240.0):
        assert provider._line() == [LITE, FLASH]
        provider._rest(LITE, "is slow")
        provider._rest(LITE, "is slow")  # Two questions at once found it out.
        assert provider._line() == [FLASH, LITE]
        now[0] += pause - 1.0
        assert provider._line() == [FLASH, LITE]
        now[0] += 2.0
    provider._rest(LITE, "has reached its limit for today", cloud.HOUR)
    now[0] += cloud.HOUR - 1.0
    assert provider._line() == [FLASH, LITE]


@pytest.mark.parametrize(
    ("status", "body", "why", "at_least"),
    [
        (503, "overloaded", "is overloaded", 0.0),
        (0, "", "cannot be reached", 0.0),
        (404, "not found", "is not available", cloud.DAY),
        (429, "* Quota exceeded for metric: free_tier_requests, limit: 0", "is not free", cloud.DAY),
        (429, '{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}', "limit for today", cloud.HOUR),
        (429, 'limit: 10, "retryDelay": "31s"', "too many requests", 31.0),
    ],
)
def test_how_long_a_gemini_model_is_no_use(status: int, body: str, why: str, at_least: float) -> None:
    said, seconds = cloud._why_not(status, body)
    assert why in said and seconds == at_least


def test_gemini_does_not_wait_for_ever(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(cloud.PATIENCE_SEC, "minimal", 0.05)
    service.replies, service.wait = [chatgpt_reply("{}")], 3.0
    started = time.monotonic()
    with pytest.raises(ProviderError, match="did not answer"):
        make("gemini", service)._ask_json("s", "t", LIST_FORMAT)
    assert time.monotonic() - started < 1.5


def test_all_gemini_models_are_asked_again_when_they_are_busy(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cloud, "ALL_BUSY_SEC", 0.2)
    service.replies = [(429, {"error": {"message": "You exceeded your current quota, check your billing details"}})]
    started = time.monotonic()
    with pytest.raises(ProviderError, match="too many requests"):
        make("gemini", service)._ask_json("s", "t", LIST_FORMAT)
    assert len(service.requests) == 6 and 0.4 <= time.monotonic() - started < 1.2  # Two pauses


TOO_LITTLE = "Thinking level MINIMAL is not supported for this model."
TOO_COMPLEX = "Request contains an invalid argument."  # All that Google says about it.


@pytest.mark.parametrize(
    ("refuses_effort", "refuses_schema", "ways"),
    [
        (True, False, [("minimal", True), ("low", True)]),
        (False, True, [("minimal", True), ("low", True), ("minimal", False)]),
        (True, True, [("minimal", True), ("low", True), ("minimal", False), ("low", False)]),
    ],
)
def test_gemini_is_asked_in_another_way_if_it_refuses_one(
    refuses_effort: bool, refuses_schema: bool, ways: list[tuple[str, bool]], service: Service
) -> None:
    """Most models refuse to think as little as the quickest one does, and any of them may find a schema too complex."""

    def _reply(request: dict[str, Any]) -> tuple[int, Any]:
        if refuses_effort and request["reasoning_effort"] == "minimal":
            return 400, [{"error": {"code": 400, "message": TOO_LITTLE}}]
        if refuses_schema and "response_format" in request:
            return 400, [{"error": {"code": 400, "message": TOO_COMPLEX}}]
        in_words = '"items":{"type":"array"' in request["messages"][0]["content"]
        assert in_words is refuses_schema
        return chatgpt_reply('```json\n{"items": ["a"], "other": null}\n```') if in_words else ITEMS

    service.reply_to = _reply
    for _ in range(2):  # The next task knows it already.
        assert make("gemini", service)._ask_json("s", "t", LIST_FORMAT) == {"items": ["a"]}
        time.sleep(0.1)
    assert [(request["reasoning_effort"], "response_format" in request) for request in service.requests] == [*ways, ways[-1]]
    assert {request["model"] for request in service.requests} == {LITE}
    assert service.connections <= GeminiProvider.connections + 1  # They stay open after an error.


def test_a_schema_that_gemini_refuses_does_not_spoil_the_others(service: Service) -> None:
    def _reply(request: dict[str, Any]) -> tuple[int, Any]:
        if "actions" in json.dumps(request.get("response_format", "")):
            return 400, [{"error": {"code": 400, "message": TOO_COMPLEX}}]
        return chatgpt_reply(STEP) if "actions" in request["messages"][0]["content"] else ITEMS

    service.reply_to = _reply
    assert [action.kind for action in step(make("gemini", service), frame()).actions] == ["click"]
    make("gemini", service)._ask_json("s", "t", LIST_FORMAT)
    assert "response_format" in service.requests[-1]


GEMINI_ERRORS = [
    (400, "API key not valid. Please pass a valid API key.", "", "did not accept your key"),
    (400, "Invalid JSON payload", "", "refused the request: Invalid JSON payload"),
    (404, "models/gemini-old is not found", "", "has no model 'gemini-old'"),
    (429, "You exceeded your current quota", "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "for today"),
    (429, "Quota exceeded for metric: free_tier_requests, limit: 0, model: gemini-old", "", "does not offer this model for free"),
    (429, "Your prepayment credits are depleted", "", "no credit left"),
    (503, "This model is overloaded", "", "has a problem right now"),
]


@pytest.mark.parametrize(("status", "said", "quota", "shown"), GEMINI_ERRORS)
def test_errors_of_gemini_say_what_to_do(
    status: int, said: str, quota: str, shown: str, service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cloud, "ALL_BUSY_SEC", 0.0)
    service.replies = [(status, [{"error": {"code": status, "message": said, "details": ["x" * 400, {"quotaId": quota}]}}])]
    with pytest.raises(ProviderError, match=shown):
        make("gemini", service, model="gemini-old")._ask_json("s", "t", LIST_FORMAT)
    asked = [request["model"] for request in service.requests]
    assert set(asked) <= {"gemini-old", LITE, FLASH}
    if status != 400:  # One that will not answer today is not asked again.
        assert asked.count("gemini-old") == (1 if status == 404 or quota or "limit: 0" in said else 3)


def test_an_error_does_not_end_the_wait_for_another_answer(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    def _reply(request: dict[str, Any]) -> tuple[int, Any]:
        if request["model"] == LITE:
            return 400, [{"error": {"code": 400, "message": "Unknown field"}}]
        time.sleep(0.6)
        return ITEMS

    monkeypatch.setitem(cloud.PATIENCE_SEC, "minimal", 0.2)
    service.reply_to = _reply
    assert make("gemini", service, model="gemini-chosen")._ask_json("s", "t", LIST_FORMAT) == {"items": ["a"]}


class Mac(MockDriver):
    """Whatever is opened comes to the front at once, and the screen changes with every action."""

    def __init__(self, front: str = "Code") -> None:
        super().__init__()
        self.front = front
        self.when_looked: list[float] = []

    def get_frontmost_app(self) -> tuple[int | None, str | None]:
        return (len(self.front), self.front)

    def open_target(self, target: str) -> None:
        super().open_target(target)
        self.front = target

    def screenshot(self, *args: Any, **kwargs: Any) -> ScreenFrame:
        self.when_looked.append(time.monotonic())
        time.sleep(0.02)
        return frame(800 + 10 * len(self.events), 500)


def do_task(
    name: str, service: Service, goal: str, past: list[PastRequest], front: str = "Code", notes: str = "",
    answers: dict[str, Any] | None = None, **replies: Any,
) -> tuple[Any, list[tuple[str, float]], str | None]:  # fmt: skip
    """Runs a task with a service that needs a moment for each reply. Also gives what it was asked and when, and the
    last words of Seadive. The notes are what the user adds at once."""
    asked: list[tuple[str, float]] = []

    def _reply(request: dict[str, Any]) -> tuple[int, Any]:
        about = request["response_format"]["json_schema"]["name"]
        asked.append((about, time.monotonic()))
        time.sleep(0.3)
        return chatgpt_reply(json.dumps((replies if answers is None else answers)[about]))

    service.reply_to = _reply
    provider, driver, added = make(name, service), Mac(front), [notes] if notes else []
    provider.installed_apps_fn = lambda: ["Notes", "TextEdit"]
    provider.front_app_fn = lambda: driver.front
    provider.past_requests = past
    gate = SafetyGate(policy=SafetyPolicy(mode="super-access"), confirm_fn=lambda action, reason: True)
    summary = AgentLoop(
        driver=driver, provider=provider, safety_gate=gate, settle_delay_sec=0.0, sleep_fn=lambda _: None,
        drain_steering_fn=lambda: [added.pop()] if added else [],
    ).run(goal)  # fmt: skip
    return driver, asked, summary.final_text


RAIN = [{"kind": "open_app", "name": "TextEdit"}, {"kind": "new_document"}, {"kind": "write", "what": "a text about rain"}]


@pytest.mark.parametrize("name", ["chatgpt", "gemini"])
def test_a_text_is_written_only_once(name: str, service: Service) -> None:
    replies = {"plan": {"steps": RAIN}, "text": {"title": "Rain", "text": "Rain falls on the hills."}, "check": {"evidence": "Rain", "result": "yes"}}
    driver, asked, _ = do_task(name, service, "open textedit and write a text about rain", [], **replies)
    assert [about for about, _ in asked] == ["plan", "text"]
    assert "Rain falls on the hills." in str(driver.events)


NOTES = [PastRequest("open notes", "open notes", "Notes", "done")]


@pytest.mark.parametrize("name", ["chatgpt", "gemini"])
def test_gemini_plans_while_it_finds_out_what_a_message_is_about(name: str, service: Service) -> None:
    about = {"kind": "new", "earlier": 1, "request": "x"}
    text = {"title": "", "text": "Rain falls on the hills."}
    replies = {"request": about, "plan": {"steps": RAIN}, "request_and_plan": {**about, "steps": RAIN}, "text": text}
    driver, asked, _ = do_task(name, service, "open textedit and write a text about rain", NOTES, **replies)
    assert [about for about, _ in asked] == ["request_and_plan", "text"]
    assert "Rain falls on the hills." in str(driver.events)


@pytest.mark.parametrize(
    ("message", "meant", "questions"),
    [
        ("and one about rain", "open textedit and write a text about rain", ["request_and_plan", "text"]),
        # The model made up a number, so the steps would be for something that the user did not say.
        ("and one about rain", "open textedit and write a text about rain in 50 words", ["request_and_plan", "plan", "text"]),
        # This is about the app in front, and not about the earlier request as the model thinks.
        ("write one about rain here", "open textedit and write a text about rain", ["request_and_plan", "plan", "text"]),
    ],
)
def test_steps_count_only_for_the_request_they_were_made_for(message: str, meant: str, questions: list[str], service: Service) -> None:
    both = {"kind": "next", "earlier": 1, "request": meant, "steps": RAIN}
    text = {"title": "", "text": "Rain falls on the hills."}
    past = [PastRequest("write a text about cats", "open textedit and write a text about cats", "TextEdit", "done")]
    _, asked, _ = do_task("gemini", service, message, past, request_and_plan=both, plan={"steps": RAIN}, text=text)
    assert [about for about, _ in asked] == questions


@pytest.mark.parametrize("name", ["chatgpt", "gemini"])
def test_gemini_compares_what_is_on_a_page_with_one_question(name: str, service: Service) -> None:
    steps = [{"kind": "open_website", "site": "amazon.com", "search": "lamp"}, {"kind": "answer"}]
    answer = {"visible": True, "seen": "A 10, B 12", "answer": "Lamp A is the cheapest."}
    goal = "go to amazon.com, search for lamps and tell me which one is the cheapest"
    driver, _, said = do_task(name, service, goal, [], front="Safari", plan={"steps": steps}, answer=answer)
    questions = [r["messages"][1]["content"] for r in service.requests if r["response_format"]["json_schema"]["name"] == "answer"]
    assert [sum(part["type"] == "image_url" for part in question) for question in questions] == [2]
    assert "from top to bottom" in questions[0][0]["text"]
    assert [kind for kind, _ in driver.events].count("scroll") == 1 and said == "Lamp A is the cheapest."


def test_the_plan_is_made_while_the_first_screenshot_is_taken(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = {"plan": {"steps": RAIN}, "text": {"title": "", "text": "Rain falls on the hills."}}
    look = Mac.screenshot
    monkeypatch.setattr(Mac, "screenshot", lambda self, **size: (look(self, **size), time.sleep(0.1 if len(self.when_looked) == 1 else 0))[0])
    driver, asked, _ = do_task("gemini", service, "open textedit and write a text about rain", [], **replies)
    assert [about for about, _ in asked] == ["plan", "text"] and asked[0][1] < driver.when_looked[0] + 0.1


ANSWERED = {"visible": True, "seen": "EUR 88", "answer": "It costs EUR 88."}
FLIGHT = [PastRequest("find a flight to rome", "find a cheap flight to Rome", "Safari", "Delta Vento is the cheapest.")]


@pytest.mark.parametrize(
    ("goal", "past", "front", "looks_at_once"),
    [
        ("how much is it?", FLIGHT, "Safari", True),
        ("what does this page say about luggage?", [], "Safari", True),
        ("how much is it?", FLIGHT, "Code", False),  # The flight is in another app.
        ("how much is it?", [], "Safari", False),  # There is nothing that "it" could be.
        ("how much is a train to rome?", FLIGHT, "Safari", False),
        ("open the second one and tell me how much it is", FLIGHT, "Safari", False),
    ],
)
def test_a_question_about_the_screen_does_not_wait_for_a_plan(
    goal: str, past: list[PastRequest], front: str, looks_at_once: bool, service: Service
) -> None:
    both = {"kind": "new", "earlier": 1, "request": goal, "steps": [{"kind": "answer"}]}
    driver, asked, said = do_task("gemini", service, goal, past, front=front, request_and_plan=both, plan=both, answer=ANSWERED)
    assert said == "It costs EUR 88." and sorted(about for about, _ in asked)[0] == "answer"
    if not past and looks_at_once:
        # Pure on-screen questions without follow-up need no planning call at all.
        assert [about for about, _ in asked] == ["answer"]
    else:
        assert len(asked) == 2
        assert (abs(asked[1][1] - asked[0][1]) < 0.2) is looks_at_once
    question = next(r for r in service.requests if r["response_format"]["json_schema"]["name"] == "answer")
    assert ("find a cheap flight to Rome" in json.dumps(question)) is (looks_at_once and bool(past))


def test_the_plan_goes_on_if_the_screen_does_not_have_the_answer(service: Service) -> None:
    steps = [{"kind": "open_website", "site": "google.com", "search": "delta vento price"}, {"kind": "answer"}]
    both = {"kind": "next", "earlier": 1, "request": "find out the price of the Delta Vento flight to Rome", "steps": steps}
    replies = [{"visible": False, "seen": "", "answer": ""}, ANSWERED]

    class Answers(dict):  # type: ignore[type-arg]
        def __missing__(self, about: str) -> Any:
            return replies.pop(0)

    monkey = Answers(request_and_plan=both)
    driver, asked, said = do_task("gemini", service, "how much is it?", FLIGHT, "Safari", "", monkey)
    assert [about for about, _ in asked].count("answer") == 2 and said == "It costs EUR 88."
    assert "delta+vento+price" in str(driver.events)


def test_the_same_picture_is_not_asked_about_twice(service: Service) -> None:
    both = {"kind": "next", "earlier": 1, "request": "tell the price of the flight", "steps": [{"kind": "answer"}]}
    not_there = {"visible": False, "seen": "", "answer": ""}
    driver, asked, _ = do_task("gemini", service, "how much is it?", FLIGHT, front="Safari", request_and_plan=both, answer=not_there)
    pictures = [json.dumps(r["messages"][1]["content"][1:]) for r in service.requests if isinstance(r["messages"][1]["content"], list)]
    assert len(pictures) == len(set(pictures)) == 3 and [kind for kind, _ in driver.events].count("scroll") == 2


def test_the_plan_is_made_again_if_the_user_adds_something_at_once(service: Service) -> None:
    replies = {"plan": {"steps": RAIN}, "text": {"title": "", "text": "Rain falls on the hills."}}
    driver, asked, _ = do_task("gemini", service, "open textedit and write a text about rain", [], notes="in Spanish", **replies)
    assert [about for about, _ in asked] == ["plan", "plan", "text"]
    assert "in Spanish" in service.requests[1]["messages"][1]["content"] and str(driver.events).count("Rain falls") == 1


@pytest.mark.parametrize(("name", "connections"), [("chatgpt", 2), ("gemini", 4)])
def test_the_connections_serve_all_requests(name: str, connections: int, service: Service) -> None:
    service.replies = [REPLY[name]('{"items": ["a"]}')]
    make(name, service).get_ready()  # Connects before there is anything to ask.
    assert soon(lambda: service.connections == connections) and not service.requests
    for _ in range(2):  # Also for the next task.
        provider = make(name, service)
        for _ in range(2):
            assert soon(lambda: len(next(iter(base._kept.values()))) == connections)
            assert provider._ask_json("s", "t", LIST_FORMAT) == {"items": ["a"]}
    assert len(service.requests) == 4 and service.connections == connections


def test_the_connection_of_the_slower_gemini_model_is_replaced_before_the_next_question(service: Service) -> None:
    GeminiProvider.learn_models(["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])
    service.reply_to = by_model(flash_lite_latest=(1.0, ITEMS), **{"3_1_flash_lite": (0.1, ITEMS)})
    base.connect_early(service.url, GeminiProvider.connections)
    assert ask(service)[0] == ["a"]
    assert soon(
        lambda: service.connections == GeminiProvider.connections + 1
        and [len(kept) for kept in base._kept.values()] == [GeminiProvider.connections]
    )


@pytest.mark.parametrize("name", ["chatgpt", "gemini"])
def test_a_connection_that_the_service_closed_is_replaced(name: str, service: Service) -> None:
    service.replies, service.hangs_up = [REPLY[name]('{"items": ["a"]}')], True
    provider = make(name, service)
    for _ in range(3):
        assert provider._ask_json("s", "t", LIST_FORMAT) == {"items": ["a"]}
    assert len(service.requests) == 3 and service.connections >= 3


def test_an_old_connection_is_not_used_again(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "KEEP_CONNECTION_SEC", 0.0)
    service.replies = [ITEMS]
    for _ in range(2):
        make("chatgpt", service)._ask_json("s", "t", LIST_FORMAT)
    assert soon(lambda: service.connections == 2)
    base.connect_early(service.url)
    assert [len(kept) for kept in base._kept.values()] == [1]  # The old one is closed and forgotten.


@pytest.mark.parametrize(("provider", "connections"), [("lmstudio", 0), ("claude", 0), ("chatgpt", 2), ("gemini", 4)])
def test_seadive_connects_when_the_user_begins_to_type(
    provider: str, connections: int, service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for url in ("GEMINI_URL", "CHATGPT_URL"):
        monkeypatch.setattr(f"hai.desktop.controller.{url}", f"{service.url}/v1")
    ctrl = DesktopController(config_path=tmp_path / "d.json", sessions_dir=tmp_path / "s")
    ctrl.save_config({"provider": provider})
    assert ctrl.get_ready() == {"ok": True}
    assert soon(lambda: service.connections == connections)
    time.sleep(0.1)
    assert service.connections == connections and not service.headers  # Nothing is sent.


def _check_schema(schema: Any) -> None:
    if isinstance(schema, list):
        for part in schema:
            _check_schema(part)
    elif isinstance(schema, dict):
        if schema.get("type") == "object":
            assert schema["additionalProperties"] is False and set(schema["required"]) == set(schema["properties"])
            for part in schema["properties"].values():
                _check_schema(part)
            return
        assert not set(schema) - {"type", "enum", "anyOf", "items", "description"}, schema
        assert ("type" in schema) != ("anyOf" in schema)
        _check_schema(schema.get("anyOf", []))
        _check_schema(schema.get("items"))


@pytest.mark.parametrize("number", range(len(FORMATS)))
def test_every_schema_is_one_that_all_services_accept(number: int) -> None:
    _check_schema(portable_schema(FORMATS[number]["json_schema"]["schema"]))


def test_the_schema_does_not_change_with_the_length_of_the_list() -> None:
    first, second = (portable_schema(list_response_format(n)["json_schema"]["schema"]) for n in (3, 90))
    assert first == second


def test_values_left_out_are_not_there() -> None:
    assert without_nulls({"a": None, "b": [{"c": None, "d": 0}]}) == {"b": [{"d": 0}]}


def test_the_size_at_which_claude_sees_a_picture() -> None:
    assert seen_size(1024, 640) == (1024, 640)
    assert seen_size(1920, 1080, 1568, 1568) == (1456, 819)  # From Anthropic's documentation.
    assert seen_size(1075, 1520, 1568, 1568) == (924, 1307)


ERRORS = [
    (401, "Incorrect API key provided: sk-secret", "did not accept your key"),
    (400, "Your credit balance is too low", "no credit left"),
    (404, "model not found", "has no model"),
    (400, "bad schema", "refused the request: bad schema"),
]


@pytest.mark.parametrize("name", ["claude", "chatgpt"])
@pytest.mark.parametrize(("status", "said", "shown"), ERRORS)
def test_errors_say_what_to_do(name: str, status: int, said: str, shown: str, service: Service) -> None:
    service.replies = [(status, {"type": "error", "error": {"type": "x", "message": said}})]
    with pytest.raises(ProviderError, match=shown) as caught:
        make(name, service)._ask_json("s", "t", LIST_FORMAT)
    assert "secret" not in str(caught.value) and len(service.requests) == 1


@pytest.mark.parametrize("name", ["claude", "chatgpt"])
def test_a_busy_service_is_asked_again(name: str, service: Service) -> None:
    busy = (503, {"type": "error", "error": {"type": "x", "message": "busy"}})
    service.replies = [busy, REPLY[name]('{"items": ["a"]}')]
    assert make(name, service)._ask_json("s", "t", LIST_FORMAT) == {"items": ["a"]}
    assert len(service.requests) == 2


@pytest.mark.parametrize("name", ["claude", "chatgpt", "gemini"])
def test_a_reply_that_was_cut_off_is_refused(name: str, service: Service) -> None:
    service.replies = [REPLY[name]('{"items": ["a', "max_tokens" if name == "claude" else "length")]
    with pytest.raises(ModelFormatError):
        make(name, service)._ask_json("s", "t", LIST_FORMAT)


def test_claude_can_decline_or_miss_the_form(service: Service) -> None:
    service.replies = [claude_reply("", "refusal"), claude_reply("", "schema_enforcement_failed")]
    with pytest.raises(ProviderError, match="declined"):
        make("claude", service)._ask_json("s", "t", LIST_FORMAT)
    with pytest.raises(ModelFormatError):
        make("claude", service)._ask_json("s", "t", LIST_FORMAT)


@pytest.mark.parametrize("name", ["claude", "chatgpt", "gemini"])
def test_stop_works_while_the_service_thinks(name: str, service: Service) -> None:
    service.replies, service.wait = [REPLY[name](STEP)], 3.0
    provider = make(name, service)
    threading.Timer(0.3, provider.cancel).start()
    started = time.monotonic()
    with pytest.raises(ProviderError):
        provider._ask_json("s", "t", LIST_FORMAT)
    assert time.monotonic() - started < 2.0


@pytest.mark.parametrize("name", ["claude", "chatgpt", "gemini"])
def test_without_a_key_nothing_is_sent(name: str, service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAI_LLM_API_KEY", "for-the-local-server")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "other")
    with pytest.raises(ProviderError, match="Enter your"):
        make(name, service, api_key=None)._ask_json("s", "t", LIST_FORMAT)
    assert not service.headers


def test_the_models_that_are_offered(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    names = ("gpt-6.2-sol", "gpt-6.3-astra", "gpt-image-2.6", "gpt-4o", "gpt-6-audio", "text-embedding-3", "gpt-6-luna")
    service.replies = [(200, {"data": [{"id": name} for name in names]})]
    monkeypatch.setattr(cloud, "CHATGPT_URL", f"{service.url}/v1")
    assert cloud.list_cloud_models("chatgpt", "k") == ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna"]

    def _claude(name: str, effort: bool) -> dict[str, Any]:
        yes = {"supported": True}
        can = {"image_input": yes, "structured_outputs": yes, "effort": {"supported": effort}}
        return {"id": name, "type": "model", "display_name": name, "created_at": "2026-01-01T00:00:00Z", "capabilities": can}

    models = [_claude("claude-opus-5-6", True), _claude("claude-haiku-4-5", False)]
    service.replies = [(200, {"data": models, "has_more": False, "first_id": None, "last_id": None})]
    monkeypatch.setattr(cloud, "CLAUDE_URL", service.url)
    assert cloud.list_cloud_models("claude", "k") == ["claude-opus-5-6"]
    service.replies = [(401, {"error": {"message": "invalid"}})]
    for provider in ("claude", "chatgpt"):
        with pytest.raises(ProviderError, match="did not accept your key"):
            cloud.list_cloud_models(provider, "k")


GEMINI_NAMES = [
    "gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-3.1-pro-preview", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash",
    "gemini-3.8-flash-001", "gemini-4-argon", "gemini-4-hydrogen", "gemini-helium", "gemini-flash-latest", "gemini-flash-lite-latest",
    "gemini-live-1", "gemini-3.1-flash-image", "gemini-3.8-flash-tts", "gemini-embedding-2", "gemini-decision-2", "veo-4", "gemma-4-26b",
]  # fmt: skip


@pytest.mark.parametrize(
    ("more", "retired", "added", "gone"),
    [
        ([], [], [], []),
        ([], ["gemini-4-argon", "gemini-3.5-flash"], [], ["gemini-4-argon"]),
        (["gemini-5-xenon", "gemini-5-flash"], [], ["gemini-5-flash", "gemini-5-xenon"], ["gemini-3.8-flash"]),  # Not known yet.
        (["gemini-5-xenon-preview"], [], ["gemini-5-xenon-preview"], []),
        (["gemini-5-xenon", "gemini-5-argon-preview"], [], ["gemini-5-xenon"], []),  # The preview is not ahead of the others.
    ],
)
def test_the_gemini_models_worth_offering(more: list[str], retired: list[str], added: list[str], gone: list[str]) -> None:
    usual = ["gemini-helium", "gemini-4-argon", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    offered = cloud.gemini_models([*GEMINI_NAMES, *more], retired)
    assert sorted(offered) == sorted([*added, *(name for name in usual if name not in gone)]) and offered[0] == "gemini-helium"


def test_the_settings_list_the_gemini_models(service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [("gemini-4-argon", "gemini-4-hydrogen"), ("gemini-3.8-flash", ""), ("gemini-helium", "")]
    cells = "".join(
        f"<tr>\n<td>\n\n`{name}`\n\n</td>\n<td>May 2026</td>\n<td>No date</td>\n<td>\n\n`{new}`\n\n</td>\n</tr>" for name, new in rows
    )
    service.retired = f"<table>\n<tr><th>Model</th><th>Release</th><th>Shutdown</th><th>Replacement</th></tr>{cells}</table>"
    service.replies = [(200, {"data": [{"id": f"models/{name}"} for name in GEMINI_NAMES]})]
    monkeypatch.setattr(cloud, "GEMINI_URL", f"{service.url}/v1")
    monkeypatch.setattr("hai.desktop.controller._cloud_key", lambda provider: "k")
    ctrl = DesktopController(config_path=tmp_path / "d.json", sessions_dir=tmp_path / "s")
    ctrl.save_config({"provider": "gemini", "model": "gemini-helium"})
    offered = ["gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert ctrl.test_connection() == {"ok": True, "models": offered, "error": None, "note": ""}
    assert GeminiProvider._lites == ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")

    service.retired = ""
    assert ctrl.test_connection()["models"] == offered  # The table is read only once a day.
    monkeypatch.setattr(cloud, "_retired", (-math.inf, frozenset()))
    assert "gemini-4-argon" in ctrl.test_connection()["models"]  # Without it, the list is a bit longer.
    monkeypatch.setattr(cloud, "GEMINI_RETIRED_URL", "http://127.0.0.1:x/")  # Not an OSError, like an answer that breaks off.
    assert "gemini-4-argon" in ctrl.test_connection()["models"]

    make("gemini", service, model="gemini-helium")._rest("gemini-helium", "is slow")
    assert ctrl.test_connection()["note"] == "gemini-helium is slow, so a quicker model answers for now."
    service.replies = [(400, {"error": {"message": "Please pass a valid API key"}})]  # Google's answer to a wrong key.
    assert "did not accept your key" in ctrl.test_connection()["error"]
    with pytest.raises(ProviderError, match="Enter your Gemini key"):
        cloud.list_cloud_models("gemini", None)


def test_the_app_uses_the_chosen_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hai.desktop.controller._cloud_key", lambda provider: f"key-{provider}")
    monkeypatch.setattr("hai.desktop.controller._has_cloud_key", lambda provider: True)
    opened: list[list[str]] = []
    ctrl = DesktopController(config_path=tmp_path / "d.json", sessions_dir=tmp_path / "s", open_cmd_fn=opened.append)
    ctrl._list_cloud_models = lambda provider, key: [provider, str(key)]
    for name, kind in (("claude", ClaudeProvider), ("chatgpt", ChatGPTProvider), ("gemini", GeminiProvider)):
        ctrl.save_config({"provider": name, "reasoning": "high"})
        made = ctrl._default_provider_factory(ctrl._config, "key-for-the-local-server")
        assert type(made) is kind and made.api_key == f"key-{name}" and made.effort == "high"
        assert ctrl.test_connection()["models"] == [name, f"key-{name}"]
        assert ctrl.setup_status()["model"] is None
        assert ctrl.open_key_page()["ok"] and opened[-1][1].startswith(("https://platform.", "https://aistudio.google.com/"))
    ctrl.save_config({"provider": "lmstudio"})
    assert not ctrl.open_key_page()["ok"]


@pytest.mark.parametrize(
    ("reasoning", "speed", "effort"),
    [("auto", "fast", "low"), ("auto", "deliberate", "medium"), ("off", "fast", "low"), ("xhigh", "fast", "xhigh")],
)
def test_the_effort(reasoning: str, speed: str, effort: str) -> None:
    assert DesktopConfig(reasoning=reasoning, action_speed=speed).cloud_effort() == effort
