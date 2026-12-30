"""Regression tests for approval vs. mouse-takeover detection and Gemini live steering."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hai.agent import AgentLoop, AgentRunSummary, AgentTurnResult
from hai.agent.providers.gemini import GeminiComputerUseProvider
from hai.driver import Action, MockDriver
from hai.safety import SafetyGate, SafetyPolicy

STEER = "Use the blue button"


class _ScriptedProvider:
    def __init__(self, turns: list[list[Action]], on_turn: Callable[[int], None] | None = None) -> None:
        self._turns = list(turns)
        self._on_turn = on_turn
        self.calls = 0

    def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
        self.calls += 1
        if self._on_turn is not None:
            self._on_turn(self.calls)
        if self._turns:
            return AgentTurnResult(actions=self._turns.pop(0), done=False)
        return AgentTurnResult(done=True, final_text="ok")


def _run(
    provider: Any,
    driver: MockDriver,
    tmp_path: Path,
    *,
    mode: Any = "confirm",
    confirm: Callable[[Action, str], bool] = lambda _a, _r: True,
    drain: Callable[[], Sequence[str]] | None = None,
) -> AgentRunSummary:
    gate = SafetyGate(
        policy=SafetyPolicy(mode=mode, audit_dir=tmp_path / "audit"),
        confirm_fn=confirm,
        is_approval_terminal_frontmost_fn=lambda: False,
    )
    return AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _s: None,
        drain_steering_fn=drain,
        mouse_takeover_stop=True,
    ).run("Fill in the form")


def _type(text: str) -> Action:
    return Action(kind="type_text", text=text, intent="Type")


# --- Approving or denying an action moves the mouse, which is not a takeover ---


def test_moving_mouse_to_approve_does_not_abort_typing(tmp_path: Path) -> None:
    driver = MockDriver(frontmost_app=(303, "TextEdit"), cursor_pos=(500.0, 500.0))

    def _confirm(_action: Action, _reason: str) -> bool:
        driver.cursor_pos = (driver.cursor_pos[0] + 200.0, 90.0)
        return True

    summary = _run(_ScriptedProvider([[_type("hello"), _type(" world")]]), driver, tmp_path, confirm=_confirm)

    assert summary.completed is True, summary.aborted_reason
    assert "".join(driver.typed_buffer) == "hello world"


def test_moving_mouse_to_deny_lets_model_continue(tmp_path: Path) -> None:
    driver = MockDriver(frontmost_app=(303, "TextEdit"), cursor_pos=(500.0, 500.0))

    def _confirm(_action: Action, _reason: str) -> bool:
        driver.cursor_pos = (720.0, 90.0)
        return False

    provider = _ScriptedProvider([[_type("hello")]])
    summary = _run(provider, driver, tmp_path, confirm=_confirm)

    assert summary.completed is True, summary.aborted_reason
    assert provider.calls == 2
    assert driver.typed_buffer == []


def test_grabbing_mouse_between_actions_drops_the_rest_after_approval(tmp_path: Path) -> None:
    driver = MockDriver(frontmost_app=(303, "TextEdit"), cursor_pos=(500.0, 500.0))
    take_screenshot = driver.screenshot

    def _confirm(_action: Action, _reason: str) -> bool:
        driver.cursor_pos = (720.0, 90.0)
        return True

    def _screenshot(*args: Any, **kwargs: Any) -> Any:
        if driver.typed_buffer:
            driver.cursor_pos = (100.0, 700.0)
        return take_screenshot(*args, **kwargs)

    driver.screenshot = _screenshot  # type: ignore[method-assign]
    summary = _run(_ScriptedProvider([[_type("first"), _type("second")]]), driver, tmp_path, confirm=_confirm)

    assert summary.completed is True
    assert "".join(driver.typed_buffer) == "first"


# --- Moving the mouse while Seadive is not using it is ordinary use, not a takeover ---


def test_moving_mouse_while_model_thinks_does_not_stop_run(tmp_path: Path) -> None:
    driver = MockDriver(frontmost_app=(303, "TextEdit"), cursor_pos=(500.0, 500.0))

    def _move(turn: int) -> None:
        driver.cursor_pos = (100.0 + 300.0 * (turn % 2), 700.0)

    provider = _ScriptedProvider([[_type("one")], [_type("two")]], on_turn=_move)
    summary = _run(provider, driver, tmp_path, mode="super-access")

    assert summary.completed is True, summary.aborted_reason
    assert "".join(driver.typed_buffer) == "onetwo"


def test_moving_mouse_during_wait_step_does_not_stop_run(tmp_path: Path) -> None:
    driver = MockDriver(frontmost_app=(303, "TextEdit"), cursor_pos=(500.0, 500.0))
    take_screenshot = driver.screenshot
    captures = [0]

    def _screenshot(*args: Any, **kwargs: Any) -> Any:
        captures[0] += 1
        if captures[0] == 2:  # the capture taken after the wait step
            driver.cursor_pos = (100.0, 700.0)
        return take_screenshot(*args, **kwargs)

    driver.screenshot = _screenshot  # type: ignore[method-assign]
    plan = [Action(kind="wait", seconds=0.01, intent="Load"), _type("done")]
    summary = _run(_ScriptedProvider([plan]), driver, tmp_path, mode="super-access")

    assert summary.completed is True, summary.aborted_reason
    assert "".join(driver.typed_buffer) == "done"


@pytest.mark.parametrize("moves", [40, None])
def test_hai_waits_for_mouse_to_rest_and_gives_up_if_it_never_does(tmp_path: Path, moves: int | None) -> None:
    """Fake clock: Seadive must not act mid-movement, and must not wait forever."""
    now = [0.0]
    stopped_at: list[float] = []
    typed_at: list[float] = []
    driver = MockDriver(frontmost_app=(303, "TextEdit"), cursor_pos=(500.0, 500.0))
    type_text = driver.type_text

    def _sleep(seconds: float) -> None:
        now[0] += seconds
        if provider.calls == 1 and (moves is None or len(stopped_at) < moves):
            stopped_at.append(now[0])
            driver.cursor_pos = (300.0 + 20.0 * (len(stopped_at) % 9), 400.0)

    def _type_text(*args: Any, **kwargs: Any) -> Any:
        typed_at.append(now[0])
        return type_text(*args, **kwargs)

    def _grab(_turn: int) -> None:
        if provider.calls == 1:
            driver.cursor_pos = (300.0, 400.0)

    driver.type_text = _type_text  # type: ignore[method-assign]
    provider = _ScriptedProvider([[_type("ok")]], on_turn=_grab)
    gate = SafetyGate(
        policy=SafetyPolicy(mode="super-access", audit_dir=tmp_path / "audit"),
        clock_fn=lambda: now[0],
        sleep_fn=_sleep,
    )
    summary = AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _s: None,
        mouse_takeover_stop=True,
    ).run("Type ok")

    if moves is None:
        assert "human mouse takeover" in str(summary.aborted_reason)
        assert typed_at == []
        assert now[0] <= 61.0
    else:
        assert summary.completed is True, summary.aborted_reason
        assert typed_at[0] - stopped_at[-1] >= 0.75


# --- Gemini steering: chain integrity and delivery ---


class _FakeGemini:
    """Fake Interactions client that queues steering during or after a chosen call."""

    def __init__(self, action_calls: Sequence[int], steer_during: int | None = None) -> None:
        self._action_calls = set(action_calls)
        self._steer_during = steer_during
        self.pending: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.interactions = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        n = len(self.calls)
        if n == self._steer_during:
            self.pending.append(STEER)
        steps = (
            [SimpleNamespace(type="function_call", name="wait", id=f"fc_{n}", arguments={"seconds": 0.01})]
            if n in self._action_calls
            else []
        )
        return SimpleNamespace(id=f"inter_{n}", steps=steps, output_text="done")

    def drain(self) -> list[str]:
        out, self.pending = self.pending, []
        return out


def _answered(call: dict[str, Any]) -> list[str]:
    return [item["call_id"] for item in call["input"] if item["type"] == "function_result"]


def _user_steps(call: dict[str, Any]) -> list[str]:
    return [
        part["text"]
        for item in call["input"]
        if item["type"] == "user_input"
        for part in item["content"]
    ]


def _assert_chain_is_consistent(client: _FakeGemini, action_calls: Sequence[int]) -> None:
    """Each request chains to the preceding response and answers exactly its function calls."""
    for n, call in enumerate(client.calls[1:], start=1):
        assert call["previous_interaction_id"] == f"inter_{n}"
        assert _answered(call) == ([f"fc_{n}"] if n in action_calls else [])


@pytest.mark.parametrize("steer_during", [1, 2])
def test_gemini_steering_during_think_keeps_chain_and_reaches_model(
    tmp_path: Path, steer_during: int
) -> None:
    client = _FakeGemini(action_calls=[1, 2], steer_during=steer_during)
    summary = _run(
        GeminiComputerUseProvider(client=client),
        MockDriver(frontmost_app=(303, "TextEdit")),
        tmp_path,
        mode="super-access",
        drain=client.drain,
    )

    assert summary.completed is True, summary.aborted_reason
    assert len(client.calls) == 3
    _assert_chain_is_consistent(client, [1, 2])
    delivered = [n for n, call in enumerate(client.calls, start=1) if any(STEER in t for t in _user_steps(call))]
    assert delivered == [steer_during + 1]


def test_gemini_steering_between_turns_is_sent_once(tmp_path: Path) -> None:
    client = _FakeGemini(action_calls=[1, 2])
    driver = MockDriver(frontmost_app=(303, "TextEdit"))
    original_screenshot = driver.screenshot

    def _screenshot(*args: Any, **kwargs: Any) -> Any:
        # The post-action capture of turn 1 runs after that turn's last steering check.
        if len(client.calls) == 1 and not steered:
            steered.append(True)
            client.pending.append(STEER)
        return original_screenshot(*args, **kwargs)

    steered: list[bool] = []
    driver.screenshot = _screenshot  # type: ignore[method-assign]
    summary = _run(
        GeminiComputerUseProvider(client=client), driver, tmp_path, mode="super-access", drain=client.drain
    )

    assert summary.completed is True, summary.aborted_reason
    _assert_chain_is_consistent(client, [1, 2])
    assert [len(_user_steps(call)) for call in client.calls] == [0, 1, 0]
    assert STEER in _user_steps(client.calls[1])[0]
    # Chained input must be all steps: bare text content cannot be mixed with function results.
    assert {item["type"] for item in client.calls[1]["input"]} == {"function_result", "user_input"}


def test_gemini_steering_as_model_finishes_does_not_reanswer_old_calls(tmp_path: Path) -> None:
    client = _FakeGemini(action_calls=[1], steer_during=2)
    summary = _run(
        GeminiComputerUseProvider(client=client),
        MockDriver(frontmost_app=(303, "TextEdit")),
        tmp_path,
        mode="super-access",
        drain=client.drain,
    )

    assert summary.completed is True, summary.aborted_reason
    assert len(client.calls) == 3
    _assert_chain_is_consistent(client, [1])
    assert STEER in client.calls[2]["input"][0]["text"]
