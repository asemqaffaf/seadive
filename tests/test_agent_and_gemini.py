"""Tests for AgentLoop, GeminiComputerUseProvider, stuck exclusions, wait capping, and clean aborts."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hai.agent import AgentLoop, AgentTurnResult, TurnRecord, prune_history_screenshots
from hai.agent.loop import ProviderError
from hai.agent.providers.gemini import GeminiComputerUseProvider, parse_gemini_function_call
from hai.cli import main as cli_main
from hai.driver import Action, MockDriver, ScreenFrame
from hai.safety import SafetyGate, SafetyPolicy


def test_parse_gemini_function_calls_and_safety_decision() -> None:
    click = parse_gemini_function_call(
        "double_click",
        {
            "x": 450,
            "y": 320,
            "intent": "Open folder",
            "safety_decision": {"decision": "require_confirmation"},
        },
        call_id="call_1",
    )
    assert click.kind == "click"
    assert click.clicks == 2
    assert click.x == 450.0
    assert click.y == 320.0
    assert click.require_confirmation is True
    assert click.call_id == "call_1"

    drag = parse_gemini_function_call(
        "drag_and_drop",
        {"start_x": 100, "start_y": 200, "end_x": 600, "end_y": 700, "intent": "Move file"},
    )
    assert drag.kind == "drag"
    assert (drag.x, drag.y, drag.end_x, drag.end_y) == (100.0, 200.0, 600.0, 700.0)

    hotkey = parse_gemini_function_call("hotkey", {"keys": ["Command", "Space"], "intent": "Spotlight"})
    assert hotkey.kind == "hotkey"
    assert hotkey.keys == ("Command", "Space")

    typed = parse_gemini_function_call("type", {"text": "Safari", "press_enter": True, "intent": "Launch"})
    assert typed.kind == "type_text"
    assert typed.text == "Safari"
    assert typed.press_enter is True


class _FakeGeminiInteractionsClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.interactions = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        resp = self._responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


def test_gemini_provider_and_agent_loop_end_to_end(tmp_path: Path) -> None:
    turn1_resp = SimpleNamespace(
        id="inter_1",
        steps=[
            SimpleNamespace(
                type="function_call",
                id="fc_1",
                name="click",
                arguments={"x": 400, "y": 275, "intent": "Focus mock input box"},
            ),
            SimpleNamespace(
                type="function_call",
                id="fc_2",
                name="type",
                arguments={"text": "hello mac", "press_enter": True, "intent": "Type greeting"},
            ),
        ],
        output_text=None,
    )
    turn2_resp = SimpleNamespace(
        id="inter_2",
        steps=[
            SimpleNamespace(
                type="model_output",
                content=[SimpleNamespace(type="text", text="Typed hello mac into the box.")],
            )
        ],
        output_text="Typed hello mac into the box.",
    )

    fake_client = _FakeGeminiInteractionsClient([turn1_resp, turn2_resp])
    provider = GeminiComputerUseProvider(client=fake_client, thinking_level="low")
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
    summary = loop.run("Type hello mac into the input box")

    assert summary.completed is True
    assert summary.aborted_reason is None
    assert summary.final_text == "Typed hello mac into the box."
    assert "".join(driver.typed_buffer) == "hello mac\n"
    assert driver.events[-1][0] == "release_all"

    assert len(fake_client.calls) == 2
    assert fake_client.calls[0]["generation_config"] == {"thinking_level": "low"}
    assert fake_client.calls[0]["tools"][0]["type"] == "computer_use"
    assert fake_client.calls[0]["tools"][0]["environment"] == "desktop"
    assert fake_client.calls[1]["previous_interaction_id"] == "inter_1"
    assert len(fake_client.calls[1]["input"]) == 2
    assert fake_client.calls[1]["input"][0]["type"] == "function_result"
    assert fake_client.calls[1]["input"][0]["call_id"] == "fc_1"
    # Gemini refuses the result of an action with a JPEG: "requires function response to contain an image of mime_type image/png".
    for part in (fake_client.calls[0]["input"][1], fake_client.calls[1]["input"][0]["result"][1]):
        assert part["mime_type"] == "image/png"
        assert base64.b64decode(part["data"]).startswith(b"\x89PNG")


def test_req4_wait_move_mouse_and_screenshot_turns_excluded_from_stuck_detection() -> None:
    """Req 4: Consecutive wait, move_mouse, and screenshot turns must NOT trigger stuck abort."""
    plan = [
        [Action(kind="wait", seconds=0.5, intent="Wait for load")],
        [Action(kind="wait", seconds=0.5, intent="Still loading")],
        [Action(kind="wait", seconds=0.5, intent="Almost ready")],
        [Action(kind="move_mouse", x=500, y=500, intent="Hover")],
        [Action(kind="move_mouse", x=500, y=500, intent="Hover again")],
        [Action(kind="screenshot", intent="Check state")],
        [Action(kind="screenshot", intent="Check state again")],
    ]

    class _PassiveProvider:
        def __init__(self) -> None:
            self.idx = 0

        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            if self.idx < len(plan):
                acts = plan[self.idx]
                self.idx += 1
                return AgentTurnResult(actions=acts, done=False)
            return AgentTurnResult(actions=[], final_text="Ready!", done=True)

    driver = MockDriver()
    gate = SafetyGate(policy=SafetyPolicy(mode="supervised-auto", stuck_threshold=3))
    loop = AgentLoop(
        driver=driver,
        provider=_PassiveProvider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Wait until ready")
    assert summary.completed is True
    assert summary.aborted_reason is None
    assert summary.final_text == "Ready!"


def test_req6_agent_loop_caps_wait_at_30s_and_remaining_wall_time() -> None:
    """Req 6: AgentLoop caps wait at 30s and at remaining active wall time."""
    now = [0.0]
    turn_slept: dict[int, float] = {}
    current_turn = [0]

    def fake_sleep(sec: float) -> None:
        turn_slept[current_turn[0]] = turn_slept.get(current_turn[0], 0.0) + sec
        now[0] += sec

    class _LongWaitProvider:
        def __init__(self) -> None:
            self.turn = 0

        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            self.turn += 1
            current_turn[0] = self.turn
            if self.turn == 1:
                return AgentTurnResult(actions=[Action(kind="wait", seconds=999.0)], done=False)
            if self.turn == 2:
                now[0] = 290.0  # Only 10s left in 300s budget
                return AgentTurnResult(actions=[Action(kind="wait", seconds=25.0)], done=False)
            return AgentTurnResult(actions=[], final_text="Done waiting", done=True)

    driver = MockDriver()
    gate = SafetyGate(
        policy=SafetyPolicy(mode="supervised-auto", max_wall_time_sec=300.0),
        clock_fn=lambda: now[0],
    )
    loop = AgentLoop(
        driver=driver,
        provider=_LongWaitProvider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=fake_sleep,
    )
    summary = loop.run("Wait twice")
    assert summary.completed is True
    assert turn_slept == {1: pytest.approx(30.0), 2: pytest.approx(10.0)}


def test_req7_unknown_gemini_command_returns_clean_aborted_run() -> None:
    """Req 7: Unknown Gemini computer_use command aborts cleanly and releases keys."""
    bad_resp = SimpleNamespace(
        id="inter_bad",
        steps=[
            SimpleNamespace(
                type="function_call",
                id="fc_bad",
                name="teleport_window",
                arguments={"intent": "Magic"},
            )
        ],
        output_text=None,
    )
    fake_client = _FakeGeminiInteractionsClient([bad_resp])
    provider = GeminiComputerUseProvider(client=fake_client)
    driver = MockDriver()
    driver.key_down("shift")
    gate = SafetyGate(policy=SafetyPolicy(mode="supervised-auto"))

    loop = AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Try unknown command")
    assert summary.completed is False
    assert summary.aborted_reason is not None
    assert "teleport_window" in summary.aborted_reason
    assert not driver.held_keys  # release_all guaranteed


def test_req7_gemini_api_error_returns_clean_aborted_run() -> None:
    """Req 7: Gemini API exception returns a clean aborted run and releases keys."""
    fake_client = _FakeGeminiInteractionsClient([RuntimeError("429 Resource Exhausted")])
    provider = GeminiComputerUseProvider(client=fake_client)
    driver = MockDriver()
    driver.key_down("meta")
    gate = SafetyGate(policy=SafetyPolicy(mode="supervised-auto"))

    loop = AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Hit rate limit")
    assert summary.completed is False
    assert summary.aborted_reason is not None
    assert "429 Resource Exhausted" in summary.aborted_reason
    assert not driver.held_keys


def test_batch_aborts_remaining_actions_after_failed_click() -> None:
    class _FailingClickDriver(MockDriver):
        def click(self, x_norm: float, y_norm: float, button: Any = "left", clicks: int = 1) -> None:
            raise RuntimeError("target display lost")

    class _TwoStepProvider:
        def __init__(self) -> None:
            self.turn = 0
            self.received_outcomes: list[Any] = []

        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            self.turn += 1
            if self.turn == 1:
                return AgentTurnResult(
                    actions=[
                        Action(kind="click", x=400, y=275, intent="Focus input", call_id="c1"),
                        Action(kind="type_text", text="secret", press_enter=True, intent="Type", call_id="c2"),
                    ],
                    done=False,
                )
            self.received_outcomes = list(kwargs["previous_outcomes"])
            return AgentTurnResult(actions=[], final_text="Aborted after failed click.", done=True)

    driver = _FailingClickDriver()
    provider = _TwoStepProvider()
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm"),
        confirm_fn=lambda action, reason: True,
    )
    loop = AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Click and type")
    assert summary.completed is True
    assert driver.typed_buffer == []
    assert len(provider.received_outcomes) == 2
    assert provider.received_outcomes[0].executed is False
    assert "target display lost" in (provider.received_outcomes[0].error or "")
    assert provider.received_outcomes[1].executed is False
    assert "skipped" in provider.received_outcomes[1].decision.reason


def test_batch_aborts_remaining_actions_after_rejected_click() -> None:
    prompted_actions: list[str] = []

    class _Provider:
        def __init__(self) -> None:
            self.calls = 0

        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            self.calls += 1
            if self.calls == 1:
                return AgentTurnResult(
                    actions=[
                        Action(kind="click", x=400, y=275, intent="Focus box", call_id="c1"),
                        Action(kind="type_text", text="should not run", intent="Type", call_id="c2"),
                    ],
                    done=False,
                )
            return AgentTurnResult(actions=[], final_text="Stopped.", done=True)

    driver = MockDriver()
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm"),
        confirm_fn=lambda action, reason: (prompted_actions.append(action.kind), False)[1],
    )
    loop = AgentLoop(
        driver=driver,
        provider=_Provider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Click and type")
    assert summary.completed is True
    assert driver.typed_buffer == []
    assert prompted_actions == ["click"]


def test_agent_loop_typing_one_word_per_turn_completes_without_false_stuck() -> None:
    words = ["hello ", "world ", "from ", "mac ", "agent"]

    class _WordByWordProvider:
        def __init__(self) -> None:
            self.idx = 0

        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            if self.idx < len(words):
                w = words[self.idx]
                self.idx += 1
                return AgentTurnResult(
                    actions=[Action(kind="type_text", text=w, intent=f"Type word {self.idx}")],
                    done=False,
                )
            return AgentTurnResult(actions=[], final_text="Finished typing all words.", done=True)

    driver = MockDriver()
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", stuck_threshold=3),
        confirm_fn=lambda action, reason: True,
    )
    loop = AgentLoop(
        driver=driver,
        provider=_WordByWordProvider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Type 5 words")
    assert summary.completed is True
    assert summary.aborted_reason is None
    assert "".join(driver.typed_buffer) == "".join(words)


def test_agent_loop_releases_keys_on_safety_abort() -> None:
    class _LoopProvider:
        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            return AgentTurnResult(
                actions=[Action(kind="click", x=500, y=500, intent="Click")],
                done=False,
            )

    driver = MockDriver(cursor_pos=(0.0, 0.0))
    driver.key_down("meta")
    gate = SafetyGate(policy=SafetyPolicy(mode="supervised-auto", enable_failsafe_corner=True))

    loop = AgentLoop(
        driver=driver,
        provider=_LoopProvider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    )
    summary = loop.run("Click forever")
    assert summary.completed is False
    assert summary.aborted_reason is not None and "Fail-safe" in summary.aborted_reason
    assert not driver.held_keys


def test_prune_history_screenshots() -> None:
    dummy = ScreenFrame(b"jpg", "image/jpeg", 10, 10, 10, 10, 1)
    history = [TurnRecord(turn=i, model_text=None, screenshot_frame=dummy) for i in range(5)]
    prune_history_screenshots(history, keep_last=2)
    assert [h.screenshot_frame is not None for h in history] == [False, False, False, True, True]


def test_cli_smoke_commands(tmp_path: Path) -> None:
    assert cli_main(["doctor", "--no-capture"]) == 0

    shot_path = tmp_path / "shot.jpg"
    assert cli_main(["screenshot", "--driver", "mock", "--output", str(shot_path)]) == 0
    assert shot_path.exists() and shot_path.stat().st_size > 0

    audit_dir = tmp_path / "dry"
    assert cli_main(["demo-dry-run", "--driver", "mock", "--audit-dir", str(audit_dir)]) == 0
    lines = (audit_dir / "audit.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["dry_run"] is True


def test_a_gemini_model_that_cannot_control_a_computer_says_so() -> None:
    def _refuse(**_: Any) -> None:
        raise RuntimeError("Error code: 400 - {'error': {'message': 'Computer Use is not enabled for this model'}}")

    client = SimpleNamespace(interactions=SimpleNamespace(create=_refuse))
    provider = GeminiComputerUseProvider(client=client, model="gemini-9-poet")
    with pytest.raises(ProviderError, match="gemini-9-poet cannot control a computer. Choose another"):
        provider.next_turn(
            goal="g", latest_frame=MockDriver().screenshot(), history=[], previous_outcomes=[], previous_interaction_id=None
        )
