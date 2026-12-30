"""Regression tests: Seadive must not retype text that is already on screen."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hai.agent import AgentLoop, AgentRunSummary, AgentTurnResult, TurnRecord
from hai.agent.loop import StepOutcome
from hai.agent.providers.openai_compat import OpenAICompatibleProvider
from hai.desktop.config import MAX_CUSTOM_INSTRUCTIONS, DesktopConfig
from hai.driver import Action, MockDriver
from hai.safety import SafetyGate, SafetyPolicy
from hai.safety.gate import SafetyDecision


def _type(text: str, enter: bool = False) -> Action:
    return Action(kind="type_text", text=text, press_enter=enter, intent="Type")


def _click(x: float, y: float) -> Action:
    return Action(kind="click", x=x, y=y, intent="Click")


ENTER = Action(kind="press_key", key="enter", intent="Send")


class _Script:
    """Replays turns, then repeats the last one forever like a stuck model."""

    def __init__(self, *turns: list[Action], then_done: bool = False) -> None:
        self.turns = list(turns)
        self.then_done = then_done
        self.calls = 0

    def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
        self.calls += 1
        if self.calls > len(self.turns) and self.then_done:
            return AgentTurnResult(done=True, final_text="ok")
        return AgentTurnResult(actions=self.turns[min(self.calls, len(self.turns)) - 1], done=False)


def _run(provider: Any, tmp_path: Path, **kwargs: Any) -> tuple[AgentRunSummary, MockDriver]:
    driver = MockDriver(frontmost_app=(303, "Gemini"))
    gate = SafetyGate(policy=SafetyPolicy(mode="super-access", audit_dir=tmp_path))
    summary = AgentLoop(
        driver=driver, provider=provider, safety_gate=gate, settle_delay_sec=0.0, sleep_fn=lambda _s: None, **kwargs
    ).run("Type how are you")
    return summary, driver


def _typed(driver: MockDriver) -> str:
    return "".join(driver.typed_buffer)


def test_stuck_model_types_once_and_run_finishes(tmp_path: Path) -> None:
    provider = _Script([_type("How are you?")], [_type("how are you")])
    summary, driver = _run(provider, tmp_path)
    assert _typed(driver) == "How are you?"
    assert summary.completed is True
    assert "already" in summary.turns[1].outcomes[0].decision.reason
    assert provider.calls == 3


def test_clicking_the_same_field_again_does_not_allow_retyping(tmp_path: Path) -> None:
    _, driver = _run(_Script([_click(500, 480), _type("hello")], [_click(510, 485), _type("hello")]), tmp_path)
    assert _typed(driver) == "hello"


def test_sent_text_is_not_sent_again(tmp_path: Path) -> None:
    summary, driver = _run(_Script([_type("hello", enter=True)]), tmp_path)
    assert _typed(driver) == "hello\n"
    assert summary.completed is True


def test_retyping_with_enter_only_submits_unsent_text(tmp_path: Path) -> None:
    _, driver = _run(_Script([_type("hello")], [_type("hello", enter=True)]), tmp_path)
    assert _typed(driver).startswith("hello") and _typed(driver).count("hello") == 1
    presses = [e for e in driver.events if e[0] == "press_key"]
    assert len(presses) == 1


def test_rest_of_the_step_still_runs_when_repeat_is_dropped(tmp_path: Path) -> None:
    _, driver = _run(_Script([_type("hello")], [_type("hello"), ENTER], then_done=True), tmp_path)
    assert _typed(driver).count("hello") == 1
    assert [e[0] for e in driver.events].count("press_key") == 1


def test_same_text_is_allowed_in_another_field(tmp_path: Path) -> None:
    turns = [[_click(300, 200), _type("Asem")], [_click(300, 600), _type("Asem")]]
    summary, driver = _run(_Script(*turns, then_done=True), tmp_path)
    assert _typed(driver) == "AsemAsem"
    assert summary.completed is True


@pytest.mark.parametrize("text", ["1", "11", "----", "0000"])
def test_repeated_characters_are_still_allowed(tmp_path: Path, text: str) -> None:
    _, driver = _run(_Script([_type(text)], [_type(text)], [_type(text)], then_done=True), tmp_path)
    assert _typed(driver) == text * 3


def test_new_user_instruction_allows_typing_again(tmp_path: Path) -> None:
    provider = _Script([_type("hello")], [_type("hello")], then_done=True)
    drains_after_first_turn = [0]

    def _drain() -> list[str]:
        # The first check after turn 1's reply is mid-think; steer on the next, once "hello" is typed.
        drains_after_first_turn[0] += provider.calls == 1
        return ["type hello again"] if drains_after_first_turn[0] == 2 and provider.calls == 1 else []

    _, driver = _run(provider, tmp_path, drain_steering_fn=_drain)
    assert _typed(driver) == "hellohello"


# --- What the model is told ---


def _outcome(action: Action, executed: bool = True, reason: str = "ok") -> StepOutcome:
    return StepOutcome(
        step=1, action=action, decision=SafetyDecision(allowed=executed, dry_run=False, reason=reason), executed=executed
    )


def _prompt(goal: str, *outcomes: StepOutcome, **kwargs: Any) -> tuple[str, str]:
    provider = OpenAICompatibleProvider(model="m", **kwargs)
    messages = provider._build_messages(
        goal=goal,
        latest_frame=MockDriver().screenshot(),
        history=[TurnRecord(turn=1, model_text=None, outcomes=list(outcomes))] if outcomes else [],
        previous_outcomes=list(outcomes),
    )
    return messages[0]["content"], messages[1]["content"][0]["text"]


def test_model_is_told_what_is_done_without_leaking_other_text() -> None:
    _, text = _prompt(
        "Open Gemini and type how are you",
        _outcome(Action(kind="hotkey", keys=("meta", "space"), intent="Open Gemini", raw_name="open_app")),
        _outcome(Action(kind="type_text", text="Gemini", intent="Open Gemini", raw_name="open_app")),
        _outcome(_type("How are you?")),
        _outcome(_type("hunter2secret")),
        _outcome(_click(1, 2), executed=False, reason="refused: nope"),
        front_app_fn=lambda: "Gemini",
    )
    assert "App in front: Gemini" in text
    assert text.count("opened the app Gemini") == 1
    assert 'typed "How are you?" - complete' in text
    assert "hunter2secret" not in text and "<redacted, len=13>" in text
    assert "not executed (refused: nope)" in text


def test_first_turn_and_failing_app_lookup() -> None:
    def _boom() -> str:
        raise RuntimeError("ax")

    _, text = _prompt("Open Notes", front_app_fn=_boom)
    assert "Already done: nothing yet" in text
    assert "App in front" not in text


def test_custom_instructions_reach_the_model_and_are_capped() -> None:
    system, _ = _prompt("x", custom_instructions=" Always use Safari. ")
    assert "Always use Safari." in system and "SECURITY RULE" in system
    cfg = DesktopConfig.from_dict({"custom_instructions": "a" * 9000})
    assert len(cfg.custom_instructions) == MAX_CUSTOM_INSTRUCTIONS
    assert DesktopConfig.from_dict({"custom_instructions": None}).custom_instructions == ""
