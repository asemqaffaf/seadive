"""Tests for fast local-model turns, one-step app opening, and focus hand-back during a run."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from hai.agent import AgentLoop, AgentTurnResult
from hai.agent.loop import ModelFormatError, ProviderError
from hai.agent.providers.openai_compat import OpenAICompatibleProvider
from hai.desktop.config import DesktopConfig
from hai.desktop.controller import DesktopController, DesktopWindowHooks
from hai.driver import Action, MockDriver
from hai.safety import SafetyGate, SafetyPolicy

HAI_PID = 900


def _reply(obj: dict[str, Any]) -> dict[str, Any]:
    return {"choices": [{"message": {"content": json.dumps(obj)}, "finish_reason": "stop"}]}


def _turn(provider: OpenAICompatibleProvider) -> AgentTurnResult:
    return provider.next_turn(
        goal="Open Notes",
        latest_frame=MockDriver().screenshot(),
        history=[],
        previous_outcomes=[],
        previous_interaction_id=None,
    )


def _provider(responses: list[Any], **kwargs: Any) -> tuple[OpenAICompatibleProvider, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    def _http(_url: str, *, payload: Any = None, **_kw: Any) -> dict[str, Any]:
        sent.append(dict(payload))
        res = responses.pop(0)
        if isinstance(res, Exception):
            raise res
        return res

    return OpenAICompatibleProvider(model="m", http_fn=_http, **kwargs), sent


DONE = _reply({"done": True, "message": "ok", "actions": []})


def test_hidden_reasoning_is_off_by_default_and_can_be_kept() -> None:
    provider, sent = _provider([DONE])
    _turn(provider)
    assert sent[0]["reasoning_effort"] == "none"
    assert sent[0]["response_format"]["type"] == "json_schema"

    provider, sent = _provider([DONE], reasoning_effort=None)
    _turn(provider)
    assert not {"reasoning_effort", "response_format"} & set(sent[0])


def test_server_rejecting_reasoning_field_is_retried_once_then_remembered() -> None:
    provider, sent = _provider([ProviderError("LLM server HTTP 400: unknown field"), DONE, DONE])
    assert _turn(provider).done is True
    _turn(provider)
    assert ["reasoning_effort" in p for p in sent] == [True, False, False]
    assert ["response_format" in p for p in sent] == [True, False, False]


@pytest.mark.parametrize("error", ["LLM server HTTP 500: crashed", "LLM server request timed out"])
def test_other_server_errors_are_not_retried(error: str) -> None:
    provider, sent = _provider([ProviderError(error)])
    with pytest.raises(ProviderError):
        _turn(provider)
    assert len(sent) == 1


def test_open_app_expands_to_individually_gated_steps() -> None:
    reply = {"message": "x", "done": False, "actions": [{"kind": "open_app", "name": " Notes ", "intent": "go"}]}
    provider, _ = _provider([_reply(reply)])
    actions = _turn(provider).actions
    assert [a.kind for a in actions] == ["open", "wait"]
    assert actions[0].text == "Notes"
    assert all(a.intent for a in actions)


@pytest.mark.parametrize("name", [None, "", "  ", 5])
def test_open_app_requires_a_name(name: Any) -> None:
    provider, _ = _provider([_reply({"done": False, "actions": [{"kind": "open_app", "name": name}]})])
    with pytest.raises(ModelFormatError):
        _turn(provider)


class _TypeOnce:
    def __init__(self) -> None:
        self.calls = 0

    def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
        self.calls += 1
        if self.calls == 1:
            return AgentTurnResult(actions=[Action(kind="type_text", text="hi", intent="Type")], done=False)
        return AgentTurnResult(done=True, final_text="ok")


@pytest.mark.parametrize("hand_back_works", [True, False])
def test_hai_in_front_gives_focus_back_but_never_types_into_itself(
    tmp_path: Path, hand_back_works: bool
) -> None:
    driver = MockDriver(frontmost_app=(HAI_PID, "Seadive"))
    released: list[bool] = []
    now = [0.0]

    def _sleep(seconds: float) -> None:
        now[0] += seconds

    def _release() -> None:
        released.append(True)
        if hand_back_works:
            driver.frontmost_app = (303, "TextEdit")

    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="super-access", audit_dir=tmp_path, protected_pids=frozenset({HAI_PID}), startup_focus_wait_sec=0.0
        ),
        clock_fn=lambda: now[0],
        sleep_fn=_sleep,
    )
    summary = AgentLoop(
        driver=driver,
        provider=_TypeOnce(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _s: None,
        release_focus_fn=_release,
    ).run("Type hi")

    assert released == [True]
    assert "".join(driver.typed_buffer) == ("hi" if hand_back_works else "")
    outcome = summary.turns[0].outcomes[0]
    assert outcome.executed is hand_back_works
    if not hand_back_works:
        assert "Seadive control window" in outcome.decision.reason


def test_focus_is_not_taken_while_user_is_typing_and_stop_reason_is_logged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idle = [0.0, 0.5, 2.5]
    order: list[str] = []

    def _idle() -> float:
        order.append("idle")
        return idle.pop(0)

    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        window_hooks=DesktopWindowHooks(
            on_yield_focus=lambda _pid: order.append("yield"), seconds_since_user_input=_idle
        ),
        driver_factory=lambda _n, _d: MockDriver(frontmost_app=(303, "TextEdit")),
        provider_factory=lambda _c, _k: _TypeOnce(),
        protected_pids=frozenset({HAI_PID}),
    )
    ctrl._release_focus_when_idle(threading.Event())
    assert order == ["idle", "idle", "idle", "yield"]

    ctrl.start_run({"goal": "secret goal", "mode": "super-access", "driver": "mock", "voice_replies": False})
    assert ctrl.wait_for_worker(timeout_sec=5.0) is True
    err = capsys.readouterr().err
    assert "ended after" in err and "1 step(s): completed" in err
    assert "secret goal" not in err


@pytest.mark.parametrize(
    ("speed", "reasoning", "expected"),
    [
        ("fast", "auto", "off"),
        ("balanced", "auto", "off"),
        ("deliberate", "auto", "low"),
        ("deliberate", "off", "off"),
        ("balanced", "medium", "medium"),
        ("balanced", "xhigh", "high"),  # Only Gemini has it.
    ],
)
def test_reasoning_setting_reaches_a_local_model(tmp_path: Path, speed: str, reasoning: str, expected: str) -> None:
    ctrl = DesktopController(config_path=tmp_path / "desktop.json", sessions_dir=tmp_path / "sessions")
    ctrl.save_config({"action_speed": speed, "reasoning": reasoning, "provider": "lmstudio"})
    provider = ctrl._default_provider_factory(ctrl._config, None)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.thinking == expected
    assert provider.reasoning_effort == "none"  # The planner and the checks stay on at every speed.


@pytest.mark.parametrize(
    ("speed", "reasoning", "expected"),
    [
        ("fast", "auto", "minimal"),  # Gemini's own default is high, which took 10 seconds for each step.
        ("deliberate", "auto", "medium"),
        ("fast", "off", "minimal"),
        ("fast", "high", "high"),
        ("fast", "xhigh", "xhigh"),
        ("fast", "bogus", "minimal"),
    ],
)
def test_reasoning_and_screenshots_for_gemini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speed: str, reasoning: str, expected: str
) -> None:
    monkeypatch.setattr("hai.desktop.controller._cloud_key", lambda provider: "k")
    ctrl = DesktopController(config_path=tmp_path / "desktop.json", sessions_dir=tmp_path / "sessions")
    ctrl.save_config({"action_speed": speed, "reasoning": reasoning, "provider": "gemini"})
    assert ctrl._default_provider_factory(ctrl._config, None).effort == expected
    assert ctrl._config.screenshot_width() == 1440  # Small text could not be read at 1024.
    ctrl.save_config({"provider": "lmstudio"})
    assert ctrl._config.screenshot_width() == 1024  # A local model reads larger pictures more slowly.


FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "a", "schema": {"type": "object", "properties": {"n": {"enum": ["1", "2"]}}, "required": ["n"]}},
}


def _said(content: str, finish: str = "stop") -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


def test_a_thinking_model_is_not_forced_into_a_schema() -> None:
    provider, sent = _provider([_said('It is two.\n```json\n{"n": "2"}\n```')], thinking="medium")
    assert provider._ask_json("s", "q", FORMAT, think=True) == {"n": "2"}
    assert "response_format" not in sent[0] and sent[0]["reasoning_effort"] == "medium"


@pytest.mark.parametrize("bad", [_said("hmm", "length"), _said("no idea"), _said('{"n": "7"}'), _said("{}")])
def test_a_useless_thought_is_dropped_and_hai_asks_directly(bad: dict[str, Any]) -> None:
    provider, sent = _provider([bad, _reply({"n": "1"})], thinking="low")
    assert provider._ask_json("s", "q", FORMAT, think=True) == {"n": "1"}
    assert ["response_format" in p for p in sent] == [False, True]


def test_without_reasoning_there_is_one_quick_call() -> None:
    provider, sent = _provider([_reply({"n": "1"})])
    provider._ask_json("s", "q", FORMAT, think=True)
    assert len(sent) == 1 and "response_format" in sent[0]
