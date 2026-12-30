"""Stop takes effect at once, even while the model is still thinking."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

import pytest

from hai.agent.loop import AgentLoop, AgentTurnResult, ProviderError
from hai.agent.providers.openai_compat import OpenAICompatibleProvider
from hai.driver.base import Action
from hai.driver.mock import MockDriver
from hai.safety.gate import SafetyGate, SafetyPolicy


def _loop(driver: MockDriver, provider: Any, stop: threading.Event) -> AgentLoop:
    return AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="super-access")),
        settle_delay_sec=0.0,
        cancel_event=stop,
    )


def test_stop_does_not_wait_for_the_reply_and_ignores_it() -> None:
    driver, stop = MockDriver(), threading.Event()
    asked, answer, answered = threading.Event(), threading.Event(), threading.Event()

    class _Slow:
        cancelled = False

        def next_turn(self, **_: Any) -> AgentTurnResult:
            asked.set()
            answer.wait(10)
            answered.set()
            return AgentTurnResult(actions=[Action(kind="click", x=5, y=5, intent="late")])

        def cancel(self) -> None:
            self.cancelled = True

    provider = _Slow()
    summaries: list[Any] = []
    run = threading.Thread(target=lambda: summaries.append(_loop(driver, provider, stop).run("x")))
    run.start()
    assert asked.wait(5)
    started = time.monotonic()
    stop.set()
    run.join(5)
    assert time.monotonic() - started < 1.0
    assert summaries[0].aborted_reason == "stopped by user"
    assert provider.cancelled
    answer.set()
    assert answered.wait(5)
    assert not [name for name, _ in driver.events if name == "click"]


def test_provider_errors_still_reach_the_loop() -> None:
    class _Broken:
        def next_turn(self, **_: Any) -> AgentTurnResult:
            raise ProviderError("no server")

    summary = _loop(MockDriver(), _Broken(), threading.Event()).run("x")
    assert summary.aborted_reason == "provider error: no server"


@pytest.mark.parametrize("cancel_first", [False, True])
def test_cancel_closes_the_connection_so_the_server_can_stop(cancel_first: bool) -> None:
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(5)
    provider = OpenAICompatibleProvider(base_url=f"http://127.0.0.1:{server.getsockname()[1]}/v1", model="m")
    errors: list[Exception] = []

    def _ask() -> None:
        try:
            provider._post_chat({})
        except Exception as exc:
            errors.append(exc)

    if cancel_first:
        provider.cancel()
    request = threading.Thread(target=_ask)
    request.start()
    if not cancel_first:
        connection, _ = server.accept()
        connection.settimeout(5)
        assert connection.recv(65536)
        provider.cancel()
        while connection.recv(65536):  # Ends only when the other side closes.
            pass
        connection.close()
    request.join(5)
    server.close()
    assert not request.is_alive()
    assert isinstance(errors[0], ProviderError)


def test_stop_during_an_action_is_reported_as_stopped_by_user() -> None:
    cancel = threading.Event()

    class _Wait:
        def next_turn(self, **_: Any) -> AgentTurnResult:
            return AgentTurnResult(actions=[Action(kind="wait", seconds=0.2, intent="Wait")] * 2)

    class _StopsMidway(MockDriver):
        def screenshot(self, *args: Any, **kwargs: Any) -> Any:
            frame = super().screenshot(*args, **kwargs)
            if self.shots:
                cancel.set()
            self.shots += 1
            return frame

        shots = 0

    summary = AgentLoop(
        driver=_StopsMidway(),
        provider=_Wait(),
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="super-access")),
        cancel_event=cancel,
        settle_delay_sec=0.0,
    ).run("Wait")
    assert summary.aborted_reason == "stopped by user"
