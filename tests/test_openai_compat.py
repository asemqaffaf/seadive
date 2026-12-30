"""Tests for LM Studio / OpenAI-compatible LAN vision provider and `hai models` CLI."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from hai.agent import AgentLoop, ProviderError
from hai.agent.providers.openai_compat import (
    OpenAICompatibleProvider,
    list_openai_compatible_models,
    parse_action_dict,
    validate_base_url,
)
from hai.cli import build_parser
from hai.cli import main as cli_main
from hai.driver import MockDriver
from hai.safety import SafetyGate, SafetyPolicy


def test_validate_base_url_allows_http_https_and_rejects_file_scheme() -> None:
    assert validate_base_url("http://192.168.1.50:1234/v1/") == "http://192.168.1.50:1234/v1"
    assert validate_base_url("https://llm.local/v1") == "https://llm.local/v1"

    for bad in ("file:///etc/passwd", "ftp://192.168.1.50/v1", "not-a-url", "http://"):
        with pytest.raises(ProviderError, match="Invalid LLM server URL"):
            validate_base_url(bad)


def test_parse_action_dict_validates_aliases_and_rejects_bad_inputs() -> None:
    dbl = parse_action_dict({"kind": "double_click", "x": 500, "y": 300, "intent": "Open icon"})
    assert dbl.kind == "click"
    assert dbl.clicks == 2
    assert dbl.button == "left"

    right = parse_action_dict({"kind": "right_click", "x": 100, "y": 200, "intent": "Context menu"})
    assert right.kind == "click"
    assert right.button == "right"

    drag = parse_action_dict(
        {"kind": "drag_and_drop", "start_x": 10, "start_y": 20, "end_x": 300, "end_y": 400, "intent": "Drag"}
    )
    assert drag.kind == "drag"
    assert (drag.x, drag.y, drag.end_x, drag.end_y) == (10.0, 20.0, 300.0, 400.0)

    with pytest.raises(ProviderError, match="Unsupported LLM action kind"):
        parse_action_dict({"kind": "shell_exec", "cmd": "rm -rf /"})
    with pytest.raises(ProviderError, match="must be finite"):
        parse_action_dict({"kind": "click", "x": float("nan"), "y": 100})
    with pytest.raises(ProviderError, match="Invalid mouse button"):
        parse_action_dict({"kind": "click", "x": 100, "y": 100, "button": "side"})
    with pytest.raises(ProviderError, match="Invalid scroll direction"):
        parse_action_dict({"kind": "scroll", "x": 100, "y": 100, "direction": "diagonal"})


def test_lmstudio_provider_auto_discovers_model_and_completes_loop(tmp_path: Path) -> None:
    requests_seen: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_http(
        url: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        api_key: str | None = None,
        timeout_sec: float = 120.0,
    ) -> dict[str, Any]:
        requests_seen.append((method, url, payload))
        if method == "GET" and url.endswith("/models"):
            return {"data": [{"id": "qwen2.5-vl-7b-instruct"}]}
        # Turn 1: return fenced JSON with click + type_text
        chat_calls = [r for r in requests_seen if r[0] == "POST"]
        if len(chat_calls) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>Focusing the input field first, then typing.</think>\n```json\n"
                                '{"done": false, "actions": ['
                                '{"kind": "click", "x": 400, "y": 275, "intent": "Focus input"}, '
                                '{"kind": "type_text", "text": "hello lan", "press_enter": true, "intent": "Type greeting"}'
                                "]}\n```"
                            ),
                        }
                    }
                ]
            }
        # Turn 2: done
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"done": true, "message": "Typed hello lan via LM Studio.", "actions": []}',
                    }
                }
            ]
        }

    provider = OpenAICompatibleProvider(
        base_url="http://192.168.1.50:1234/v1",
        model=None,  # Auto-discover from /v1/models
        http_fn=fake_http,
    )
    driver = MockDriver()
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", audit_dir=tmp_path),
        confirm_fn=lambda action, reason: True,
    )
    loop = AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Fill the greeting box")

    assert summary.completed is True
    assert summary.aborted_reason is None
    assert summary.final_text == "Typed hello lan via LM Studio."
    assert "".join(driver.typed_buffer) == "hello lan\n"
    assert provider.model == "qwen2.5-vl-7b-instruct"

    # Verify image_url base64 JPEG sent and redacted summary used in turn-2 history
    post_calls = [r[2] for r in requests_seen if r[0] == "POST"]
    assert len(post_calls) == 2
    assert post_calls[0] is not None and post_calls[1] is not None
    user_parts_t1 = post_calls[0]["messages"][1]["content"]
    assert user_parts_t1[1]["type"] == "image_url"
    assert user_parts_t1[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # Typed text from Turn 1 is redacted in Turn 2's history summary
    user_text_t2 = post_calls[1]["messages"][1]["content"][0]["text"]
    assert "hello lan" not in user_text_t2
    assert "<redacted, len=9>" in user_text_t2


def test_lmstudio_provider_parses_native_tool_calls() -> None:
    def fake_http(url: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": "hotkey",
                                    "arguments": '{"keys": ["meta", "space"], "intent": "Open Spotlight"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }

    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:1234/v1",
        model="qwen3-vl",
        http_fn=fake_http,
    )
    driver = MockDriver()
    res = provider.next_turn(
        goal="Open Spotlight",
        latest_frame=driver.screenshot(),
        history=[],
        previous_outcomes=[],
        previous_interaction_id=None,
    )
    assert res.done is False
    assert len(res.actions) == 1
    assert res.actions[0].kind == "hotkey"
    assert res.actions[0].keys == ("meta", "space")


def test_lmstudio_errors_and_bad_json_abort_cleanly() -> None:
    # 1. Server unreachable / connection error
    def fail_http(url: str, **kwargs: Any) -> dict[str, Any]:
        raise ProviderError("Could not reach LLM server at http://192.168.1.99:1234/v1")

    driver = MockDriver()
    driver.key_down("meta")
    loop = AgentLoop(
        driver=driver,
        provider=OpenAICompatibleProvider(
            base_url="http://192.168.1.99:1234/v1",
            model="vlm",
            http_fn=fail_http,
        ),
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="supervised-auto")),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Check screen")
    assert summary.completed is False
    assert summary.aborted_reason is not None and "Could not reach LLM server" in summary.aborted_reason
    assert not driver.held_keys

    # 2. Malformed non-JSON model output
    def bad_json_http(url: str, **kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"role": "assistant", "content": "I am just chatting, no JSON!"}}]}

    loop2 = AgentLoop(
        driver=MockDriver(),
        provider=OpenAICompatibleProvider(
            base_url="http://127.0.0.1:1234/v1",
            model="vlm",
            http_fn=bad_json_http,
        ),
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="supervised-auto")),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary2 = loop2.run("Do something")
    assert summary2.completed is False
    assert summary2.aborted_reason is not None and "Could not parse JSON" in summary2.aborted_reason


def test_real_loopback_http_lmstudio_models_and_cli() -> None:
    """Spin up a tiny local loopback HTTP server mimicking LM Studio's /v1/models endpoint."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "qwen2.5-vl-7b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        assert list_openai_compatible_models(base_url) == ["qwen2.5-vl-7b"]
        assert cli_main(["models", "--base-url", base_url]) == 0

        parsed = build_parser(platform="darwin").parse_args(
            ["run", "Open Calculator", "--provider", "lmstudio", "--base-url", base_url]
        )
        assert parsed.provider == "lmstudio"
        assert parsed.base_url == base_url
        assert parsed.confirm_backend == "macos-dialog"
    finally:
        server.shutdown()
        server.server_close()
