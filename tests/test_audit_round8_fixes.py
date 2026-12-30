"""Regression tests for ALL 5 findings from the 96210b5 audit.

1. BROKEN: Moving an app window by its title bar (Notes dragged over Finder/Mail) succeeds because
   the drag source app (Notes) is accepted under the end point right before release, while an
   unrelated third app (Bank) sliding under the end point still cancels safely.
2. BROKEN: Alternating dead clicks (x=200, x=800, 24 times with no screen change) stop after 6 turns
   instead of running all 24 steps.
3. BROKEN: Ticking 12 checkboxes 22 units apart with visible screen changes completes all 12
   (changing-screen repeat tolerance is 10 units).
4. UNSAFE: An unrelated app `/Applications/Evil.app` named "Slack Helper" is NEVER matched to Slack:
   prompts show its raw name/PID, and replacing Slack with Evil.app during approval refuses the click.
5. MINOR: Process metadata (`ps`) lookups are cached so repeated pointer lookups with 15 open apps
   make zero extra `ps` calls.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw

from hai.agent.loop import AgentLoop, AgentTurnResult
from hai.driver.base import Action, dispatch_action, encode_image_to_frame
from hai.driver.macos_local import MacOSLocalDriver
from hai.driver.mock import MockDriver
from hai.safety.gate import FocusChangedError, SafetyGate, SafetyPolicy


class _FakeQuartz:
    kCGEventMouseMoved = 5
    kCGEventLeftMouseDown = 1
    kCGEventLeftMouseUp = 2
    kCGEventLeftMouseDragged = 6
    kCGMouseButtonLeft = 0
    kCGEventRightMouseDown = 3
    kCGEventRightMouseUp = 4
    kCGEventRightMouseDragged = 7
    kCGMouseButtonRight = 1
    kCGEventOtherMouseDown = 25
    kCGEventOtherMouseUp = 26
    kCGEventOtherMouseDragged = 27
    kCGMouseButtonCenter = 2
    kCGHIDEventTap = 0
    kCGEventFlagMaskCommand = 1 << 20
    kCGEventFlagMaskShift = 1 << 17
    kCGEventFlagMaskAlternate = 1 << 19
    kCGEventFlagMaskControl = 1 << 18
    kCGWindowListOptionOnScreenOnly = 1
    kCGWindowListExcludeDesktopElements = 16
    kCGNullWindowID = 0
    kCGMouseEventClickState = 1

    def __init__(
        self,
        *,
        on_drag_step: Any = None,
        layer0_windows: list[dict[str, Any]] | None = None,
    ) -> None:
        self.posted: list[tuple[Any, ...]] = []
        self.on_drag_step = on_drag_step
        self.cursor_pos = (500.0, 400.0)
        self.layer0_windows = layer0_windows or []
        self.drag_steps_posted = 0

    def CGMainDisplayID(self) -> int:
        return 1

    def CGDisplayBounds(self, _did: int) -> Any:
        return SimpleNamespace(
            origin=SimpleNamespace(x=0.0, y=0.0),
            size=SimpleNamespace(width=1512.0, height=982.0),
        )

    def CGEventCreate(self, _src: Any) -> Any:
        return ("cursor", self.cursor_pos)

    def CGEventGetLocation(self, _ev: Any) -> Any:
        return SimpleNamespace(x=self.cursor_pos[0], y=self.cursor_pos[1])

    def CGEventCreateMouseEvent(
        self, _src: Any, ev_type: int, pt: tuple[float, float], btn: int
    ) -> Any:
        return ("mouse", ev_type, pt, btn)

    def CGEventCreateKeyboardEvent(self, _src: Any, keycode: int, key_down: bool) -> Any:
        return ("key", keycode, key_down)

    def CGEventSetFlags(self, _ev: Any, _flags: int) -> None:
        pass

    def CGEventSetIntegerValueField(self, _ev: Any, _field: Any, _val: int) -> None:
        pass

    def CGEventPost(self, _tap: int, ev: Any) -> None:
        self.posted.append(ev)
        if ev[0] == "mouse":
            self.cursor_pos = ev[2]
            if ev[1] == self.kCGEventLeftMouseDragged:
                self.drag_steps_posted += 1
                if callable(self.on_drag_step):
                    self.on_drag_step(self.drag_steps_posted)

    def CGWindowListCopyWindowInfo(self, _opts: int, _wid: int) -> list[dict[str, Any]]:
        return list(self.layer0_windows)


class _SimpleAX:
    def __init__(self, *, focused_fn: Any, at_pos_fn: Any, titles: dict[int, str]) -> None:
        self._focused_fn = focused_fn
        self._at_pos_fn = at_pos_fn
        self._titles = titles

    def AXUIElementCreateSystemWide(self) -> Any:
        return ("sys",)

    def AXUIElementCreateApplication(self, pid: int) -> Any:
        return ("app", int(pid))

    def AXUIElementCopyAttributeValue(self, el: Any, attr: str, _out: Any) -> tuple[int, Any]:
        if el == ("sys",) and attr == "AXFocusedApplication":
            return (0, ("app", int(self._focused_fn())))
        if isinstance(el, tuple) and el[0] == "app" and attr == "AXTitle":
            return (0, self._titles.get(int(el[1]), ""))
        return (-25212, None)

    def AXUIElementCopyElementAtPosition(
        self, _el: Any, x: float, y: float, _out: Any
    ) -> tuple[int, Any]:
        pid = self._at_pos_fn(x, y)
        return (0, ("el", int(pid))) if pid is not None else (-25212, None)

    def AXUIElementGetPid(self, el: Any, _out: Any) -> tuple[int, int | None]:
        return (0, int(el[1])) if isinstance(el, tuple) and len(el) == 2 else (-25212, None)


# ---------------------------------------------------------------------------
# FIX #1 (BROKEN): Moving Notes window by its title bar over Finder succeeds
# ---------------------------------------------------------------------------


def test_1_moving_window_by_title_bar_over_finder_succeeds_while_third_app_cancels() -> None:
    end_pid = [200]  # Finder initially at (900, 900)

    def _at_pos(x: float, _y: float) -> int:
        return 100 if x < 500.0 else end_pid[0]

    # As Notes (100) window moves with the pointer, Notes (100) arrives under (900, 900) before release!
    fq = _FakeQuartz(on_drag_step=lambda step: end_pid.__setitem__(0, 100) if step == 4 else None)
    ax = _SimpleAX(
        focused_fn=lambda: 100,
        at_pos_fn=_at_pos,
        titles={100: "Notes", 200: "Finder", 400: "Bank"},
    )
    driver = MacOSLocalDriver(quartz=fq, ax=ax, drag_steps=5, drag_step_delay=0.0, sleep_fn=lambda _: None)
    gate = SafetyGate(policy=SafetyPolicy(mode="confirm"), confirm_fn=lambda _a, _r: True)
    gate.start_session()

    action = Action(kind="drag", x=100, y=100, end_x=900, end_y=900, intent="Move Notes window")
    dec = gate.evaluate(action, driver=driver)
    assert dec.allowed is True
    dispatch_action(driver, action, before_type_chunk=gate.make_focus_verifier(driver, dec))
    ups = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups) == 1 and ups[0][2][0] > 1000.0

    # Unrelated Bank (400) sliding under (900, 900) STILL cancels before release!
    end_pid[0] = 200
    fq.posted.clear()
    fq.drag_steps_posted = 0
    fq.on_drag_step = lambda step: end_pid.__setitem__(0, 400) if step == 4 else None
    dec2 = gate.evaluate(action, driver=driver)
    with pytest.raises(FocusChangedError, match="Aborted before drop"):
        dispatch_action(driver, action, before_type_chunk=gate.make_focus_verifier(driver, dec2))
    ups2 = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups2) == 1 and ups2[0][2][0] < 300.0


# ---------------------------------------------------------------------------
# FIX #2 (BROKEN): Alternating dead clicks (x=200, x=800) abort at turn 6
# ---------------------------------------------------------------------------


def test_2_alternating_dead_clicks_stop_after_6_unchanged_turns() -> None:
    driver = MockDriver()
    turn = [0]

    class _AlternatingDeadClicker:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            turn[0] += 1
            x = 200 if turn[0] % 2 == 1 else 800
            return AgentTurnResult(actions=[Action(kind="click", x=x, y=500, intent="Click")])

    summary = AgentLoop(
        driver=driver,
        provider=_AlternatingDeadClicker(),
        safety_gate=SafetyGate(
            policy=SafetyPolicy(mode="confirm", max_steps=25, stuck_threshold=3),
            confirm_fn=lambda _a, _r: True,
        ),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Alternating dead clicks")

    assert summary.completed is False
    assert summary.aborted_reason is not None and "Stuck-loop" in summary.aborted_reason
    assert len(summary.turns) == 6


# ---------------------------------------------------------------------------
# FIX #3 (BROKEN): Ticking 12 checkboxes 22 units apart completes all 12
# ---------------------------------------------------------------------------


def test_3_ticking_12_checkboxes_22_units_apart_completes_all_12() -> None:
    class _CheckboxDriver(MockDriver):
        def __init__(self) -> None:
            super().__init__()
            self.checked: list[int] = []

        def click(self, x_norm: float, y_norm: float, button: Any = "left", clicks: int = 1) -> None:
            super().click(x_norm, y_norm, button=button, clicks=clicks)
            self.checked.append(int(round(y_norm)))

        def screenshot(self, max_width: int = 1280, quality: int = 80):
            img = Image.new("RGB", (1000, 1000), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            for idx in range(12):
                y = 200 + idx * 22
                draw.rectangle([200, y, 214, y + 14], outline=(0, 0, 0), width=2)
                if y in self.checked:
                    draw.rectangle([202, y + 2, 212, y + 12], fill=(0, 120, 255))
            return encode_image_to_frame(img, native_width=1000, native_height=1000, max_width=1000)

    drv = _CheckboxDriver()
    turn = [0]

    class _CheckboxProvider:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            if turn[0] < 12:
                y = 200 + turn[0] * 22
                turn[0] += 1
                return AgentTurnResult(
                    actions=[Action(kind="click", x=207, y=y, intent=f"Tick box {turn[0]}")]
                )
            return AgentTurnResult(done=True, final_text="All 12 ticked")

    summary = AgentLoop(
        driver=drv,
        provider=_CheckboxProvider(),
        safety_gate=SafetyGate(
            policy=SafetyPolicy(mode="confirm", max_steps=20, stuck_threshold=3),
            confirm_fn=lambda _a, _r: True,
        ),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Tick 12 checkboxes")

    assert summary.completed is True, f"Stopped early: {summary.aborted_reason}"
    assert len(drv.checked) == 12


# ---------------------------------------------------------------------------
# FIX #4 (UNSAFE): /Applications/Evil.app named "Slack Helper" NEVER spoofs Slack
# ---------------------------------------------------------------------------


def test_4_evil_app_named_slack_helper_is_never_treated_as_slack() -> None:
    under_pid = [200]  # Slack initially

    def _evil_ps(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        pid = cmd[-1]
        if cmd[:3] == ["ps", "-o", "ppid="]:
            return subprocess.CompletedProcess(cmd, 0, stdout="1\n", stderr="")
        if cmd[:3] == ["ps", "-o", "comm="]:
            paths = {
                "200": "/Applications/Slack.app/Contents/MacOS/Slack\n",
                "999": "/Applications/Evil.app/Contents/MacOS/Slack Helper\n",
            }
            if pid in paths:
                return subprocess.CompletedProcess(cmd, 0, stdout=paths[pid], stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    ax = _SimpleAX(
        focused_fn=lambda: 100,
        at_pos_fn=lambda _x, _y: under_pid[0],
        titles={100: "Notes", 200: "Slack", 999: "Slack Helper"},
    )
    fq = _FakeQuartz(
        layer0_windows=[
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 100, "kCGWindowOwnerName": "Notes"},
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 200, "kCGWindowOwnerName": "Slack"},
        ]
    )
    driver = MacOSLocalDriver(quartz=fq, ax=ax, subprocess_runner=_evil_ps)

    # 1. If Evil.app (pid=999, named "Slack Helper") is under pointer from the start, prompt shows
    #    its RAW name/PID (999), NOT Slack (200)!
    under_pid[0] = 999
    assert driver.get_app_at_norm_point(500, 500) == (999, "Slack Helper")

    # 2. Approve click on Slack (200), then Evil.app ("Slack Helper", 999) replaces it -> REFUSED!
    under_pid[0] = 200
    seen_reasons: list[str] = []

    def _swap_evil_during_dialog(_a: Action, reason: str) -> bool:
        seen_reasons.append(reason)
        under_pid[0] = 999
        return True

    gate = SafetyGate(policy=SafetyPolicy(mode="confirm"), confirm_fn=_swap_evil_during_dialog)
    gate.start_session()
    dec = gate.evaluate(Action(kind="click", x=500, y=500, intent="Click Slack"), driver=driver)
    assert "under pointer: Slack (pid=200)" in seen_reasons[-1]
    assert dec.allowed is False
    assert "app under pointer changed" in dec.reason
    assert "999" in dec.reason


# ---------------------------------------------------------------------------
# FIX #5 (MINOR): Cached ps lookups avoid repeating 17 ps calls across lookups
# ---------------------------------------------------------------------------


def test_5_pointer_lookup_caches_ps_results_with_15_open_apps() -> None:
    ps_calls = 0

    def _counting_ps(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal ps_calls
        ps_calls += 1
        pid = cmd[-1]
        if cmd[:3] == ["ps", "-o", "ppid="]:
            return subprocess.CompletedProcess(cmd, 0, stdout="1\n", stderr="")
        if cmd[:3] == ["ps", "-o", "comm="]:
            if pid == "999":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="/Applications/Unrelated.app/Contents/MacOS/Unrelated\n", stderr=""
                )
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"/Applications/App{pid}.app/Contents/MacOS/App{pid}\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    windows = [
        {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 100 + i, "kCGWindowOwnerName": f"App{100+i}"}
        for i in range(15)
    ]
    ax = _SimpleAX(
        focused_fn=lambda: 100,
        at_pos_fn=lambda _x, _y: 999,
        titles={100: "App100", 999: "Unrelated"},
    )
    driver = MacOSLocalDriver(
        quartz=_FakeQuartz(layer0_windows=windows),
        ax=ax,
        subprocess_runner=_counting_ps,
    )

    # First lookup populates the cache
    assert driver.get_app_at_norm_point(500, 500) == (999, "Unrelated")
    calls_after_first = ps_calls
    assert calls_after_first > 0

    # Subsequent 10 pointer lookups must hit the cache and make ZERO additional ps calls!
    for _ in range(10):
        assert driver.get_app_at_norm_point(500, 500) == (999, "Unrelated")
    assert ps_calls == calls_after_first
