"""Claude and ChatGPT, against small servers that answer in the format of the real services."""

from __future__ import annotations

import io
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from hai.agent.checking import CHECK_RESPONSE_FORMAT
from hai.agent.loop import ModelFormatError, ProviderError
from hai.agent.memory import FOLLOW_UP_RESPONSE_FORMAT
from hai.agent.planner import PLAN_RESPONSE_FORMAT
from hai.agent.providers import cloud
from hai.agent.providers import openai_compat as base
from hai.agent.providers.cloud import ChatGPTProvider, ClaudeProvider, portable_schema, seen_size, without_nulls
from hai.agent.screen_list import list_response_format
from hai.agent.writing import LIST_FORMAT, table_format
from hai.desktop.config import DesktopConfig
from hai.desktop.controller import DesktopController
from hai.driver.base import ScreenFrame

FORMATS = [
    base.NEXT_STEP_RESPONSE_FORMAT, base.STAY_RESPONSE_FORMAT, base.ANSWER_RESPONSE_FORMAT, base.WRITE_RESPONSE_FORMAT,
    CHECK_RESPONSE_FORMAT, FOLLOW_UP_RESPONSE_FORMAT, PLAN_RESPONSE_FORMAT, LIST_FORMAT,
    list_response_format(5, True), table_format("a table with 3 rows"),
]  # fmt: skip


class Service:
    """Remembers the requests and answers each one with the next reply; the last one is repeated."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.replies: list[tuple[int, Any]] = []
        self.wait = 0.0
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                self._answer()

            def do_POST(self) -> None:
                service.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self._answer()

            def _answer(self) -> None:
                service.headers.append(dict(self.headers))
                status, body = service.replies.pop(0) if len(service.replies) > 1 else service.replies[0]
                time.sleep(service.wait)
                stream = isinstance(body, list)
                data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in body) if stream else json.dumps(body)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
                    self.send_header("Content-Length", str(len(data.encode())))
                    self.end_headers()
                    self.wfile.write(data.encode())
                except OSError:
                    pass  # The request was dropped, as it should be.

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def service() -> Iterator[Service]:
    made = Service()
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


REPLY = {"claude": claude_reply, "chatgpt": chatgpt_reply}
CLICK = {"kind": "click", "x": 800, "y": 125, "button": None, "clicks": None, "intent": "the button"}
STEP = json.dumps({"remaining": "", "message": "click", "actions": [CLICK], "done": False})


def make(name: str, service: Service, **options: Any) -> Any:
    options = {"api_key": "test-key", "timeout_sec": 10.0, **options}
    if name == "claude":
        return ClaudeProvider(base_url=service.url, **options)
    return ChatGPTProvider(base_url=f"{service.url}/v1", **options)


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
def test_every_schema_is_one_that_both_services_accept(number: int) -> None:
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


@pytest.mark.parametrize("name", ["claude", "chatgpt"])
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


@pytest.mark.parametrize("name", ["claude", "chatgpt"])
def test_stop_works_while_the_service_thinks(name: str, service: Service) -> None:
    service.replies, service.wait = [REPLY[name](STEP)], 3.0
    provider = make(name, service)
    threading.Timer(0.3, provider.cancel).start()
    started = time.monotonic()
    with pytest.raises(ProviderError):
        provider._ask_json("s", "t", LIST_FORMAT)
    assert time.monotonic() - started < 2.0


@pytest.mark.parametrize("name", ["claude", "chatgpt"])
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


def test_the_gemini_models_that_can_control_a_computer(
    service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = (
        "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-5-not-known-yet", "gemini-helium", "gemini-2.0-flash",
        "gemini-live-1", "gemini-3.1-flash-image", "gemini-3.8-flash-tts", "gemini-embedding-2", "gemini-decision-2", "veo-4", "gemma-4",
    )  # fmt: skip
    service.replies = [(200, {"data": [{"id": f"models/{name}"} for name in names]})]
    monkeypatch.setattr(cloud, "GEMINI_URL", f"{service.url}/v1")
    monkeypatch.setattr("hai.desktop.controller._cloud_key", lambda provider: "k")
    ctrl = DesktopController(config_path=tmp_path / "d.json", sessions_dir=tmp_path / "s")
    ctrl.save_config({"provider": "gemini"})
    assert ctrl.test_connection()["models"] == [
        "gemini-helium", "gemini-5-not-known-yet", "gemini-4-hydrogen", "gemini-3.8-flash",
    ]  # fmt: skip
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
    for name, kind in (("claude", ClaudeProvider), ("chatgpt", ChatGPTProvider)):
        ctrl.save_config({"provider": name, "reasoning": "high"})
        made = ctrl._default_provider_factory(ctrl._config, "key-for-the-local-server")
        assert type(made) is kind and made.api_key == f"key-{name}" and made.effort == "high"
        assert ctrl.test_connection()["models"] == [name, f"key-{name}"]
        assert ctrl.setup_status()["model"] is None
        assert ctrl.open_key_page()["ok"] and opened[-1][1].startswith("https://platform.")
    ctrl.save_config({"provider": "lmstudio"})
    assert not ctrl.open_key_page()["ok"]


@pytest.mark.parametrize(
    ("reasoning", "speed", "effort"),
    [("auto", "fast", "low"), ("auto", "deliberate", "medium"), ("off", "fast", "low"), ("xhigh", "fast", "xhigh")],
)
def test_the_effort(reasoning: str, speed: str, effort: str) -> None:
    assert DesktopConfig(reasoning=reasoning, action_speed=speed).cloud_effort() == effort
