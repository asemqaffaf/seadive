"""Regression tests for ALL 5 findings from the e3887ce security & reliability audit.

UNSAFE:
A. If Accessibility (`AXFocusedApplication`) fails, click, drag, and scroll fail CLOSED too
   (not only keyboard actions), in both `confirm` and `supervised-auto` modes.
B. Before `mouse_down` on a drag, query `AXUIElementCopyElementAtPosition`:
   - If the app under the start point is already frontmost, skip the 500 ms settle wait (0 ms,
     avoiding macOS long-press) and cancel immediately if Mail steals focus at 50/200/450 ms.
   - If dragging from a visible background app (Slack while Notes is frontmost), show Slack's
     name in the prompt, accept ONLY Slack, reject Mail if Mail appears instead, and refuse
     after approval if the app under the start point changed while the dialog was open.

MINOR:
C. Model coordinates landing in ANY display's kill-switch corner (move_mouse, click, scroll,
   drag start/end/diagonal crossing) are refused WITHOUT tripping the latched kill switch.
D. If Accessibility fails at startup, `hai run` reports the Accessibility error immediately
   (0 s wait) instead of claiming the terminal is focused and waiting 15 seconds.
E. Stuck-loop comparison screenshots omit the mouse pointer (no `-C` on macOS, no cursor dot
   on MockDriver), so 24 dead clicks 5 units apart abort immediately as stuck instead of burning
   all 25 steps.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw

from hai.agent.loop import AgentLoop, AgentTurnResult
from hai.driver.base import Action, dispatch_action
from hai.driver.macos_local import DisplayBounds, MacOSLocalDriver, build_approval_terminal_guard
from hai.driver.mock import MockDriver
from hai.mcp_server import build_mcp_server
from hai.safety.gate import (
    FocusChangedError,
    SafetyGate,
    SafetyPolicy,
)


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.now += max(0.0, float(sec))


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

    def __init__(
        self,
        *,
        on_mouse_down: Any = None,
        cursor_pos: tuple[float, float] = (500.0, 400.0),
        layer0_windows: list[dict[str, Any]] | None = None,
    ) -> None:
        self.posted: list[tuple[Any, ...]] = []
        self.on_mouse_down = on_mouse_down
        self.cursor_pos = cursor_pos
        self.layer0_windows = layer0_windows or []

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

    kCGMouseEventClickState = 1

    def CGEventPost(self, _tap: int, ev: Any) -> None:
        self.posted.append(ev)
        if ev[0] == "mouse":
            self.cursor_pos = ev[2]
            if ev[1] == self.kCGEventLeftMouseDown and callable(self.on_mouse_down):
                self.on_mouse_down()

    def CGWindowListCopyWindowInfo(self, _opts: int, _wid: int) -> list[dict[str, Any]]:
        return list(self.layer0_windows)


class _BrokenAX:
    def AXUIElementCreateSystemWide(self) -> object:
        return object()

    def AXUIElementCopyAttributeValue(self, _el: Any, _attr: str, _out: Any) -> tuple[int, Any]:
        return (-25211, None)

    def AXUIElementCopyElementAtPosition(
        self, _el: Any, _x: float, _y: float, _out: Any
    ) -> tuple[int, Any]:
        return (-25211, None)


class _ProgrammableAX:
    """Fake macOS Accessibility API supporting AXFocusedApplication + AXUIElementCopyElementAtPosition."""

    def __init__(
        self,
        *,
        focused_fn: Any,
        at_pos_fn: Any,
        titles: dict[int, str],
    ) -> None:
        self._focused_fn = focused_fn
        self._at_pos_fn = at_pos_fn
        self._titles = titles

    def AXUIElementCreateSystemWide(self) -> Any:
        return ("system_wide",)

    def AXUIElementCreateApplication(self, pid: int) -> Any:
        return ("app", int(pid))

    def AXUIElementCopyAttributeValue(self, el: Any, attr: str, _out: Any) -> tuple[int, Any]:
        if el == ("system_wide",) and attr == "AXFocusedApplication":
            pid = self._focused_fn()
            if pid is None:
                return (-25212, None)
            return (0, ("app", int(pid)))
        if isinstance(el, tuple) and el[0] == "app" and attr == "AXTitle":
            return (0, self._titles.get(int(el[1]), ""))
        return (-25212, None)

    def AXUIElementCopyElementAtPosition(
        self, _el: Any, x: float, y: float, _out: Any
    ) -> tuple[int, Any]:
        pid = self._at_pos_fn(x, y)
        if pid is None:
            return (-25212, None)
        return (0, ("element", int(pid)))

    def AXUIElementGetPid(self, el: Any, _out: Any) -> tuple[int, int | None]:
        if isinstance(el, tuple) and len(el) == 2 and el[0] in ("app", "element"):
            return (0, int(el[1]))
        return (-25212, None)


# ---------------------------------------------------------------------------
# UNSAFE A: Accessibility failure refuses click, drag, and scroll too
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["confirm", "supervised-auto"])
def test_a_ax_focus_failure_refuses_click_drag_and_scroll(mode: str) -> None:
    fq = _FakeQuartz(
        layer0_windows=[
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 100, "kCGWindowOwnerName": "Notes"},
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 200, "kCGWindowOwnerName": "Slack"},
        ]
    )
    driver = MacOSLocalDriver(quartz=fq, ax=_BrokenAX())
    prompts: list[str] = []
    gate = SafetyGate(
        policy=SafetyPolicy(mode=mode),  # type: ignore[arg-type]
        confirm_fn=lambda _a, r: (prompts.append(r), True)[1],
    )
    gate.start_session()

    for act in (
        Action(kind="click", x=500, y=500, intent="Click in Notes"),
        Action(kind="drag", x=200, y=200, end_x=600, end_y=600, intent="Drag in Notes"),
        Action(kind="scroll", x=500, y=500, direction="down", magnitude=200, intent="Scroll Notes"),
        Action(kind="type_text", text="hi", intent="Type in Notes"),
    ):
        dec = gate.evaluate(act, driver=driver)
        assert dec.allowed is False, f"{act.kind} was allowed in {mode} when AX failed!"
        assert "Accessibility API" in dec.reason
        assert "-25211" in dec.reason
    assert prompts == [], "Broken Accessibility must fail closed before prompting"


# ---------------------------------------------------------------------------
# UNSAFE B: AXUIElementCopyElementAtPosition pins drag target & skips 500ms wait
# ---------------------------------------------------------------------------


def test_b_frontmost_drag_skips_500ms_wait_no_long_press() -> None:
    clock = _FakeClock(start=0.0)
    ax = _ProgrammableAX(
        focused_fn=lambda: 100,
        at_pos_fn=lambda _x, _y: 100,
        titles={100: "Notes"},
    )
    fq = _FakeQuartz()
    driver = MacOSLocalDriver(
        quartz=fq,
        ax=ax,
        sleep_fn=clock.sleep,
        drag_steps=5,
        drag_step_delay=0.01,
    )
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", drag_focus_settle_sec=0.5),
        confirm_fn=lambda _a, _r: True,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    )
    gate.start_session()

    action = Action(kind="drag", x=200, y=200, end_x=700, end_y=700, intent="Drag inside Notes")
    dec = gate.evaluate(action, driver=driver)
    assert dec.allowed is True
    assert dec.drag_target_pid == 100

    t0 = clock.now
    verifier = gate.make_focus_verifier(driver, dec)
    dispatch_action(driver, action, before_type_chunk=verifier)
    elapsed = clock.now - t0
    # Must NOT wait 500 ms when Notes is already frontmost (only 5 * 0.01s = 0.05s)!
    assert elapsed < 0.15, f"Frontmost drag stalled for {elapsed:.3f}s (long-press risk)!"


@pytest.mark.parametrize("mail_steal_delay", [0.05, 0.20, 0.45])
def test_b_frontmost_drag_cancels_when_mail_steals_focus_at_50_200_450ms(
    mail_steal_delay: float,
) -> None:
    """Reproduces Claude's exact B attack: drag inside Notes, bring Mail forward at 50/200/450ms."""
    clock = _FakeClock(start=0.0)
    mouse_down_at: list[float] = []

    def _focused() -> int:
        if mouse_down_at and (clock.now - mouse_down_at[0]) >= mail_steal_delay:
            return 300  # Mail popped up!
        return 100  # Notes

    ax = _ProgrammableAX(
        focused_fn=_focused,
        at_pos_fn=lambda _x, _y: 100,  # start point is inside Notes
        titles={100: "Notes", 300: "Mail"},
    )
    fq = _FakeQuartz(on_mouse_down=lambda: mouse_down_at.append(clock.now))
    driver = MacOSLocalDriver(
        quartz=fq,
        ax=ax,
        sleep_fn=clock.sleep,
        drag_steps=12,
        drag_step_delay=0.05,  # 600ms total drag so 50/200/450ms all land mid-drag
    )
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", drag_focus_settle_sec=0.5),
        confirm_fn=lambda _a, _r: True,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    )
    gate.start_session()

    action = Action(kind="drag", x=200, y=200, end_x=800, end_y=800, intent="Drag inside Notes")
    dec = gate.evaluate(action, driver=driver)
    assert dec.allowed is True
    verifier = gate.make_focus_verifier(driver, dec)

    with pytest.raises(FocusChangedError, match="Mail"):
        dispatch_action(driver, action, before_type_chunk=verifier)

    # Must press Escape and release back at start_pt, NEVER over destination!
    assert any(ev[0] == "key" for ev in fq.posted)
    ups = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups) == 1
    assert ups[0][2][0] < 400.0 and ups[0][2][1] < 300.0


def test_b_background_drag_names_start_app_accepts_slack_and_rejects_mail_or_bait_switch() -> None:
    clock = _FakeClock(start=0.0)
    mouse_down_at: list[float] = []
    scenario = ["slack_at_60ms"]

    def _focused() -> int:
        if not mouse_down_at:
            return 100  # Notes frontmost
        dt = clock.now - mouse_down_at[0]
        if scenario[0] == "slack_at_60ms":
            return 200 if dt >= 0.06 else 100
        if scenario[0] == "mail_at_30ms":
            return 300 if dt >= 0.03 else 100
        return 100

    point_owner = [200]  # Slack under start point
    ax = _ProgrammableAX(
        focused_fn=_focused,
        at_pos_fn=lambda _x, _y: point_owner[0],
        titles={100: "Notes", 200: "Slack", 300: "Mail"},
    )
    fq = _FakeQuartz(on_mouse_down=lambda: mouse_down_at.append(clock.now))
    driver = MacOSLocalDriver(
        quartz=fq,
        ax=ax,
        sleep_fn=clock.sleep,
        drag_steps=6,
        drag_step_delay=0.01,
    )
    seen_reasons: list[str] = []
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", drag_focus_settle_sec=0.5),
        confirm_fn=lambda _a, r: (seen_reasons.append(r), True)[1],
        clock_fn=clock,
        sleep_fn=clock.sleep,
    )
    gate.start_session()

    action = Action(kind="drag", x=200, y=200, end_x=700, end_y=700, intent="Drag item in Slack")

    # 1. Prompt names Slack ("under start point: Slack (pid=200)") AND drag succeeds when Slack activates at 60ms!
    dec = gate.evaluate(action, driver=driver)
    assert dec.allowed is True
    assert dec.drag_target_pid == 200
    assert "frontmost app: Notes (pid=100)" in seen_reasons[-1]
    assert "under start point: Slack (pid=200)" in seen_reasons[-1]
    dispatch_action(driver, action, before_type_chunk=gate.make_focus_verifier(driver, dec))
    ups = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert ups[-1][2][0] > 900.0

    # 2. If Mail (300) pops up at 30ms during the settle window instead of Slack (200), abort immediately!
    scenario[0] = "mail_at_30ms"
    mouse_down_at.clear()
    fq.posted.clear()
    dec2 = gate.evaluate(action, driver=driver)
    assert dec2.allowed is True
    with pytest.raises(FocusChangedError, match="unexpected app Mail"):
        dispatch_action(driver, action, before_type_chunk=gate.make_focus_verifier(driver, dec2))
    ups2 = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups2) == 1 and ups2[0][2][0] < 400.0

    # 3. Bait-and-switch during approval: Mail moves over start point while dialog is open -> refuse before mouse_down!
    def _bait_switch_confirm(_a: Action, _r: str) -> bool:
        point_owner[0] = 300  # Mail slides over Slack's start point during dialog!
        return True

    gate.confirm_fn = _bait_switch_confirm
    point_owner[0] = 200
    dec3 = gate.evaluate(action, driver=driver)
    assert dec3.allowed is False
    assert "app under drag start point changed" in dec3.reason


# ---------------------------------------------------------------------------
# MINOR C: Model coordinates in kill-switch corner refused without latching
# ---------------------------------------------------------------------------


def test_c_model_cannot_self_trip_kill_switch_via_corner_coords_in_mcp(tmp_path: Path) -> None:
    driver = MockDriver(cursor_pos=(720.0, 450.0))
    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="supervised-auto",
            lock_path=tmp_path / "mcp_c.lock",
        ),
        confirm_fn=lambda _a, _r: True,
    )
    mcp = build_mcp_server(driver, gate)

    def _extract(res: Any) -> dict[str, Any]:
        if hasattr(res, "content"):
            return json.loads(res.content[0].text)
        return json.loads(res[0].text)

    async def _run() -> list[dict[str, Any]]:
        results = [
            _extract(await mcp.call_tool("move_mouse", {"x": 0, "y": 0, "intent": "Corner"})),
            _extract(await mcp.call_tool("click", {"x": 0, "y": 0, "intent": "Corner click"})),
            _extract(await mcp.call_tool("scroll", {"x": 1, "y": 1, "direction": "down", "intent": "Corner scroll"})),
            _extract(
                await mcp.call_tool(
                    "drag",
                    {"start_x": 0, "start_y": 1, "end_x": 1, "end_y": 0, "intent": "Corner cross"},
                )
            ),
            # Valid subsequent move_mouse and scroll MUST STILL SUCCEED!
            _extract(await mcp.call_tool("move_mouse", {"x": 500, "y": 500, "intent": "Center"})),
            _extract(await mcp.call_tool("scroll", {"x": 500, "y": 500, "direction": "down", "intent": "Scroll"})),
        ]
        return results

    out = asyncio.run(_run())
    for bad in out[:4]:
        assert bad["ok"] is False and bad["executed"] is False
        assert "kill-switch corner" in bad["reason"]

    assert gate.is_failsafe_tripped is False
    assert out[4]["ok"] is True and out[4]["executed"] is True
    assert out[5]["ok"] is True and out[5]["executed"] is True

    # Also verify left secondary display (-1512, 0) corner is rejected when targeting that display
    left_bounds = DisplayBounds(origin_x=-1512.0, origin_y=0.0, width=1512.0, height=982.0)
    main_bounds = DisplayBounds(origin_x=0.0, origin_y=0.0, width=1512.0, height=982.0)
    left_drv = MockDriver(
        logical_width=1512,
        logical_height=982,
        origin_x=-1512.0,
        origin_y=0.0,
        cursor_pos=(-700.0, 400.0),
        all_display_bounds=[left_bounds, main_bounds],
    )
    gate2 = SafetyGate(policy=SafetyPolicy(mode="supervised-auto"))
    gate2.start_session()
    dec_left = gate2.evaluate(Action(kind="move_mouse", x=0, y=0, intent="Left corner"), driver=left_drv)
    assert dec_left.allowed is False
    assert "kill-switch corner" in dec_left.reason
    assert gate2.is_failsafe_tripped is False


# ---------------------------------------------------------------------------
# MINOR D: Broken Accessibility reports AX error immediately (no 15s wait)
# ---------------------------------------------------------------------------


def test_d_startup_reports_ax_error_immediately_without_waiting_15s(tmp_path: Path) -> None:
    clock = _FakeClock(start=0.0)
    fq = _FakeQuartz(
        layer0_windows=[
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 420, "kCGWindowOwnerName": "TextEdit"},
        ]
    )
    driver = MacOSLocalDriver(quartz=fq, ax=_BrokenAX())
    terminal_guard = build_approval_terminal_guard(driver, ancestor_pids={999}, term_program="Terminal")

    class _NeverCalledProvider:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            raise AssertionError("Provider must not be called when Accessibility fails at startup")

    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="confirm",
            startup_focus_wait_sec=15.0,
            lock_path=tmp_path / "d.lock",
        ),
        confirm_fn=lambda _a, _r: True,
        clock_fn=clock,
        sleep_fn=clock.sleep,
        is_approval_terminal_frontmost_fn=terminal_guard,
    )
    summary = AgentLoop(
        driver=driver,
        provider=_NeverCalledProvider(),
        safety_gate=gate,
        sleep_fn=clock.sleep,
    ).run("Type hello")

    assert summary.completed is False
    assert clock.now == pytest.approx(0.0), f"Should abort immediately, but waited {clock.now}s!"
    assert summary.aborted_reason is not None
    assert "Accessibility focus check failed" in summary.aborted_reason
    assert "-25211" in summary.aborted_reason
    assert "approval terminal remained frontmost" not in summary.aborted_reason


# ---------------------------------------------------------------------------
# MINOR E: Dead clicks 5 units apart abort as stuck (cursor-free comparison)
# ---------------------------------------------------------------------------


def test_e_dead_clicks_5_units_apart_on_mock_driver_abort_as_stuck() -> None:
    """Reproduces Claude's exact E attack: 24 clicks 5 units apart with nothing changing on screen."""
    driver = MockDriver()
    turn = [0]

    class _DriftingDeadClickProvider:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            turn[0] += 1
            return AgentTurnResult(
                actions=[
                    Action(
                        kind="click",
                        x=300 + (turn[0] * 5),
                        y=500,
                        intent=f"Click dead area {turn[0]}",
                    )
                ]
            )

    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", max_steps=25, stuck_threshold=3),
        confirm_fn=lambda _a, _r: True,
    )
    summary = AgentLoop(
        driver=driver,
        provider=_DriftingDeadClickProvider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _s: None,
    ).run("Click dead area")

    assert summary.completed is False
    assert summary.aborted_reason is not None
    assert "Stuck-loop detected" in summary.aborted_reason
    assert len(summary.turns) <= 3, f"Expected early stuck abort, ran {len(summary.turns)} turns!"


def test_e_macos_driver_omits_cursor_flag_for_comparison_screenshots(tmp_path: Path) -> None:
    """Verify MacOSLocalDriver runs screencapture WITH -C for LLM and WITHOUT -C for stuck diffing."""
    fq = _FakeQuartz(cursor_pos=(500.0, 500.0))
    seen_cmds: list[list[str]] = []

    def _fake_screencapture(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        out_path = cmd[-1]
        img = Image.new("RGB", (1512, 982), (240, 240, 240))
        if "-C" in cmd:
            # Draw moving cursor arrow ONLY when -C is requested!
            draw = ImageDraw.Draw(img)
            cx, cy = int(fq.cursor_pos[0]), int(fq.cursor_pos[1])
            draw.polygon([(cx, cy), (cx + 14, cy + 20), (cx, cy + 24)], fill=(0, 0, 0))
        img.save(out_path, format="PNG")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    ax = _ProgrammableAX(
        focused_fn=lambda: 100,
        at_pos_fn=lambda _x, _y: 100,
        titles={100: "Notes"},
    )
    driver = MacOSLocalDriver(
        quartz=fq,
        ax=ax,
        subprocess_runner=_fake_screencapture,
        sleep_fn=lambda _s: None,
    )
    turn = [0]

    class _DriftingClickProvider:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            turn[0] += 1
            return AgentTurnResult(
                actions=[
                    Action(
                        kind="click",
                        x=300 + (turn[0] * 5),
                        y=500,
                        intent=f"Click dead macOS point {turn[0]}",
                    )
                ]
            )

    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="confirm",
            max_steps=25,
            stuck_threshold=3,
            lock_path=tmp_path / "e_mac.lock",
        ),
        confirm_fn=lambda _a, _r: True,
    )
    summary = AgentLoop(
        driver=driver,
        provider=_DriftingClickProvider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _s: None,
    ).run("Click dead spot on macOS")

    assert summary.completed is False
    assert summary.aborted_reason is not None
    assert "Stuck-loop detected" in summary.aborted_reason
    assert len(summary.turns) <= 3
    # Confirm model frames included -C while comparison frames omitted -C
    assert any("-C" in cmd for cmd in seen_cmds)
    assert any("-C" not in cmd for cmd in seen_cmds)
