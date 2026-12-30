"""Regression tests for ALL 10 findings from the 5b5a0e9 security & reliability audit.

BROKEN:
1. macos-dialog refocus_wait_sec=2.0 in both `hai run` and `hai mcp` (30ms / 300ms return succeeds).
2. Dragging from a background app polls up to 500ms after mouse_down for focus to settle
   (0ms, 30ms, 60ms, 150ms all succeed; later focus theft still cancels back to start_pt).
3. Small/faint counters (11pt black, mid-grey, very light grey, and 1 occasional unchanged frame)
   reach 6/6 without false stuck aborts; pure blinking caret and 3 consecutive unchanged still abort.

UNSAFE:
4. Separate key_down / key_up removed from all model actions (OpenAI-compat, Gemini, validate,
   dispatch, and SafetyGate) so Cmd can never stay held across approval dialogs.
5. In `hai mcp`, triggering the fail-safe corner mid-drag latches the kill switch so ALL subsequent
   actions (scroll, click, screenshot) are refused until restart even after cursor leaves (0,0).
6. If Accessibility `AXFocusedApplication` fails, MacOSLocalDriver fails CLOSED (never silently
   falling back to layer-0 CGWindowListCopyWindowInfo), refuses keyboard actions, and reports the
   failure in `hai doctor`.

MINOR:
- N4: `intent` containing an em-dash (`—`) never leaks onto the trusted `Action:` line.
- Dropped plans: count toward `--max-steps` and abort cleanly (never burn dozens of model calls).
- Gemini dropped plans: next chained turn sends `function_result` for every dropped `function_call`
  plus the fresh post-wait screenshot.
- Ctrl+C in `hai run`: sending SIGINT only to the parent terminates the active dialog subprocess.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from hai import cli
from hai.agent.loop import AgentLoop, AgentTurnResult, ModelFormatError
from hai.agent.providers.gemini import GeminiComputerUseProvider, parse_gemini_function_call
from hai.agent.providers.openai_compat import parse_action_dict
from hai.driver.base import (
    Action,
    ScreenFrame,
    dispatch_action,
    encode_image_to_frame,
    validate_action,
)
from hai.driver.macos_local import MacOSLocalDriver, check_macos_environment
from hai.driver.mock import MockDriver
from hai.mcp_server import build_mcp_server
from hai.safety.gate import (
    SafetyAbortError,
    SafetyGate,
    SafetyPolicy,
    SystemActionLock,
    format_approval_prompt,
)


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.now += max(0.0, float(sec))


class _FakeQuartzForDragAndFocus:
    """Minimal fake Quartz tracking CGEvent calls, display bounds, and layer-0 windows."""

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
        self.posted: list[tuple[str, Any]] = []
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

    def CGEventCreateMouseEvent(self, _src: Any, ev_type: int, pt: tuple[float, float], btn: int) -> Any:
        return ("mouse", ev_type, pt, btn)

    def CGEventCreateKeyboardEvent(self, _src: Any, keycode: int, key_down: bool) -> Any:
        return ("key", keycode, key_down)

    def CGEventSetFlags(self, _ev: Any, _flags: int) -> None:
        pass

    def CGEventPost(self, _tap: int, ev: Any) -> None:
        self.posted.append(ev)
        if ev[0] == "mouse":
            self.cursor_pos = ev[2]
            if ev[1] == self.kCGEventLeftMouseDown and callable(self.on_mouse_down):
                self.on_mouse_down()

    def CGWindowListCopyWindowInfo(self, _opts: int, _wid: int) -> list[dict[str, Any]]:
        return list(self.layer0_windows)


# ---------------------------------------------------------------------------
# BROKEN #1: macos-dialog gets 2.0s refocus_wait_sec in both `hai run` and `hai mcp`
# ---------------------------------------------------------------------------


def test_1_cli_sets_2s_refocus_wait_for_macos_dialog_in_run_and_mcp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured_run: dict[str, Any] = {}

    class _DoneProvider:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            return AgentTurnResult(done=True, final_text="ok")

    orig_loop_init = cli.AgentLoop.__init__

    def _spy_loop_init(self: Any, *args: Any, **kwargs: Any) -> None:
        captured_run["policy"] = kwargs["safety_gate"].policy
        orig_loop_init(self, *args, **kwargs)

    monkeypatch.setattr(cli, "_make_provider", lambda _args: _DoneProvider())
    monkeypatch.setattr(cli.AgentLoop, "__init__", _spy_loop_init)

    parser = cli.build_parser()
    run_args = parser.parse_args(
        [
            "run",
            "test",
            "--driver",
            "mock",
            "--mode",
            "confirm",
            "--confirm-backend",
            "macos-dialog",
            "--audit-dir",
            str(tmp_path / "run"),
        ]
    )
    assert cli._cmd_run(run_args) == 0
    assert captured_run["policy"].refocus_wait_sec == pytest.approx(2.0)

    captured_mcp: dict[str, Any] = {}

    class _DummyMCP:
        def run(self, transport: str = "stdio") -> None:
            captured_mcp["transport"] = transport

    def _fake_build_mcp(driver: Any, safety_gate: SafetyGate, **kwargs: Any) -> _DummyMCP:
        captured_mcp["policy"] = safety_gate.policy
        return _DummyMCP()

    monkeypatch.setattr(cli, "build_mcp_server", _fake_build_mcp)
    mcp_args = parser.parse_args(
        [
            "mcp",
            "--driver",
            "mock",
            "--mode",
            "confirm",
            "--confirm-backend",
            "macos-dialog",
            "--audit-dir",
            str(tmp_path / "mcp"),
        ]
    )
    assert cli._cmd_mcp(mcp_args) == 0
    assert captured_mcp["policy"].refocus_wait_sec == pytest.approx(2.0)


@pytest.mark.parametrize("return_delay_sec", [0.03, 0.30])
def test_1_macos_dialog_waits_for_focus_return_and_types_on_first_approval(
    return_delay_sec: float,
) -> None:
    """Simulates focus returning to TextEdit 30ms and 300ms after macos-dialog closes."""
    clock = _FakeClock(start=10.0)
    dialog_closed_at: list[float] = []

    class _DelayedRefocusDriver(MockDriver):
        def get_frontmost_app(self) -> tuple[int | None, str | None]:
            if not dialog_closed_at:
                return (420, "TextEdit")
            # Immediately after dialog closes, macOS hasn't returned focus to TextEdit yet.
            if clock.now - dialog_closed_at[0] < return_delay_sec:
                return (999, "osascript")
            return (420, "TextEdit")

    driver = _DelayedRefocusDriver()
    approvals = 0

    def _fake_confirm(_action: Action, _reason: str) -> bool:
        nonlocal approvals
        approvals += 1
        clock.now += 0.5  # user took 0.5s to click Approve
        dialog_closed_at.append(clock.now)
        return True

    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", refocus_wait_sec=2.0),
        confirm_fn=_fake_confirm,
        clock_fn=clock,
        sleep_fn=clock.sleep,
        is_approval_terminal_frontmost_fn=lambda: False,
    )
    gate.start_session()

    action = Action(kind="type_text", text="hello from Seadive", intent="Type greeting in TextEdit")
    decision = gate.evaluate(action, driver=driver)
    assert approvals == 1
    assert decision.allowed is True
    assert decision.target_pid == 420

    verifier = gate.make_focus_verifier(driver, decision)
    dispatch_action(driver, action, before_type_chunk=verifier)
    assert any(ev[0] == "type_text" and ev[1]["text"] == "hello from Seadive" for ev in driver.events)


# ---------------------------------------------------------------------------
# BROKEN #2: Dragging from a background app settles up to 500ms after mouse_down
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activate_delay_sec", [0.0, 0.03, 0.06, 0.15])
def test_2_drag_from_background_app_succeeds_across_activation_timings(
    activate_delay_sec: float,
) -> None:
    """Notes (100) is frontmost; clicking into visible Slack (200) brings Slack forward after delay."""
    clock = _FakeClock(start=0.0)
    mouse_down_at: list[float] = []

    def _frontmost() -> tuple[int | None, str | None]:
        if not mouse_down_at:
            return (100, "Notes")
        if clock.now - mouse_down_at[0] >= activate_delay_sec:
            return (200, "Slack")
        return (100, "Notes")

    fq = _FakeQuartzForDragAndFocus(on_mouse_down=lambda: mouse_down_at.append(clock.now))
    driver = MacOSLocalDriver(
        quartz=fq,
        frontmost_app_fn=_frontmost,
        app_at_point_fn=lambda _x, _y: (200, "Slack"),
        sleep_fn=clock.sleep,
        drag_steps=6,
        drag_step_delay=0.008,
    )
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", drag_focus_settle_sec=0.5),
        confirm_fn=lambda _a, _r: True,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    )
    gate.start_session()

    action = Action(kind="drag", x=200, y=200, end_x=700, end_y=700, intent="Drag item in Slack")
    decision = gate.evaluate(action, driver=driver)
    assert decision.allowed is True
    assert decision.target_pid == 100

    verifier = gate.make_focus_verifier(driver, decision)
    dispatch_action(driver, action, before_type_chunk=verifier)

    # Mouse-up must occur at the target end point (not aborted back to start_pt!).
    ups = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups) == 1
    end_pt = ups[0][2]
    assert end_pt[0] > 900.0 and end_pt[1] > 600.0
    # Escape must NOT have been sent.
    esc_events = [ev for ev in fq.posted if ev[0] == "key"]
    assert esc_events == []


def test_2_drag_still_aborts_if_third_app_steals_focus_after_slack_settles() -> None:
    clock = _FakeClock(start=0.0)
    mouse_down_at: list[float] = []
    drag_events_seen = 0

    def _frontmost() -> tuple[int | None, str | None]:
        if not mouse_down_at:
            return (100, "Notes")
        if drag_events_seen >= 3:
            return (300, "Terminal")
        if clock.now - mouse_down_at[0] >= 0.04:
            return (200, "Slack")
        return (100, "Notes")

    class _CountingQuartz(_FakeQuartzForDragAndFocus):
        def CGEventPost(self, tap: int, ev: Any) -> None:
            nonlocal drag_events_seen
            super().CGEventPost(tap, ev)
            if ev[0] == "mouse" and ev[1] == self.kCGEventLeftMouseDragged:
                drag_events_seen += 1

    fq = _CountingQuartz(on_mouse_down=lambda: mouse_down_at.append(clock.now))
    driver = MacOSLocalDriver(
        quartz=fq,
        frontmost_app_fn=_frontmost,
        app_at_point_fn=lambda _x, _y: (200, "Slack"),
        sleep_fn=clock.sleep,
        drag_steps=10,
        drag_step_delay=0.008,
    )
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", drag_focus_settle_sec=0.5),
        confirm_fn=lambda _a, _r: True,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    )
    gate.start_session()

    action = Action(kind="drag", x=200, y=200, end_x=800, end_y=800, intent="Drag in Slack")
    decision = gate.evaluate(action, driver=driver)
    verifier = gate.make_focus_verifier(driver, decision)

    with pytest.raises(SafetyAbortError, match="focus changed"):
        dispatch_action(driver, action, before_type_chunk=verifier)

    # Must press Escape and release back at start_pt, NOT over destination!
    key_events = [ev for ev in fq.posted if ev[0] == "key"]
    assert len(key_events) >= 2
    ups = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups) == 1
    assert ups[0][2][0] < 400.0 and ups[0][2][1] < 300.0


# ---------------------------------------------------------------------------
# BROKEN #3: Small/faint counters reach 6/6; 1 unchanged screen never aborts
# ---------------------------------------------------------------------------


def _counter_frame(
    value: int,
    *,
    color: tuple[int, int, int],
    font_size: int | None,
    canvas: tuple[int, int] = (1280, 800),
) -> ScreenFrame:
    im = Image.new("RGB", canvas, (255, 255, 255))
    draw = ImageDraw.Draw(im)
    font: Any = ImageFont.load_default()
    if font_size is not None:
        dejavu = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        if dejavu.exists():
            font = ImageFont.truetype(str(dejavu), font_size)
    draw.text((canvas[0] // 2, canvas[1] // 2), str(value), fill=color, font=font)
    return encode_image_to_frame(
        im,
        native_width=canvas[0],
        native_height=canvas[1],
        max_width=1280,
        quality=80,
    )


@pytest.mark.parametrize(
    ("font_size", "color"),
    [
        (11, (0, 0, 0)),
        (11, (150, 150, 150)),
        (11, (225, 225, 225)),
        (None, (225, 225, 225)),
    ],
)
def test_3_small_and_faint_counters_reach_6_of_6(
    font_size: int | None, color: tuple[int, int, int]
) -> None:
    gate = SafetyGate(policy=SafetyPolicy(mode="confirm", stuck_threshold=3))
    gate.start_session()
    gate.record_frame(
        _counter_frame(0, color=color, font_size=font_size), count_for_stuck=False
    )
    click_plus = Action(kind="click", x=500, y=500, intent="Click + button")
    for n in range(1, 7):
        gate.record_turn_progress(
            [click_plus],
            _counter_frame(n, color=color, font_size=font_size),
        )


def test_3_single_unchanged_screen_does_not_abort_repeated_action_but_three_do() -> None:
    gate = SafetyGate(policy=SafetyPolicy(mode="confirm", stuck_threshold=3))
    gate.start_session()
    click_plus = Action(kind="click", x=500, y=500, intent="Click +")

    # Turns 1 & 2 change, Turn 3 is unchanged (1 glitch/faint frame), Turns 4 & 5 change -> OK!
    gate.record_executed_actions([click_plus], screen_changed=True)
    gate.record_executed_actions([click_plus], screen_changed=True)
    gate.record_executed_actions([click_plus], screen_changed=False)
    gate.record_executed_actions([click_plus], screen_changed=True)
    gate.record_executed_actions([click_plus], screen_changed=True)

    # 3 consecutive unchanged turns of the repeated action MUST abort.
    gate.record_executed_actions([click_plus], screen_changed=False)
    gate.record_executed_actions([click_plus], screen_changed=False)
    with pytest.raises(SafetyAbortError, match="Stuck-loop detected"):
        gate.record_executed_actions([click_plus], screen_changed=False)


# ---------------------------------------------------------------------------
# UNSAFE #4: Separate key_down / key_up removed from all model/gate/dispatch paths
# ---------------------------------------------------------------------------


def test_4_key_down_and_key_up_are_rejected_everywhere_while_hotkey_works() -> None:
    # 1. OpenAI-compatible parser rejects key_down and key_up
    for kind in ("key_down", "key_up"):
        with pytest.raises(ModelFormatError, match="Unsupported LLM action kind"):
            parse_action_dict({"kind": kind, "key": "meta", "intent": "hold cmd"})

    # 2. Gemini function-call parser rejects key_down and key_up
    for name in ("key_down", "key_up"):
        with pytest.raises(ValueError, match="Unsupported Gemini computer_use command"):
            parse_gemini_function_call(name, {"key": "meta"})

    # 3. validate_action and dispatch_action reject key_down and key_up
    driver = MockDriver()
    for kind in ("key_down", "key_up"):
        act = Action(kind=kind, key="meta", intent="hold cmd")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="disabled for safety"):
            validate_action(act)
        with pytest.raises(ValueError, match="disabled for safety"):
            dispatch_action(driver, act)

    # 4. SafetyGate refuses key_down and key_up even in supervised-auto / confirm
    gate = SafetyGate(
        policy=SafetyPolicy(mode="supervised-auto"),
        confirm_fn=lambda _a, _r: True,
    )
    gate.start_session()
    for kind in ("key_down", "key_up"):
        dec = gate.evaluate(Action(kind=kind, key="meta", intent="hold"), driver=driver)  # type: ignore[arg-type]
        assert dec.allowed is False
        assert "disabled for safety" in dec.reason

    # 5. Atomic hotkey and press_key continue to work cleanly
    hk = parse_action_dict({"kind": "hotkey", "keys": ["meta", "c"], "intent": "Copy"})
    validate_action(hk)
    dec_hk = gate.evaluate(hk, driver=driver)
    assert dec_hk.allowed is True
    dispatch_action(driver, hk)
    assert any(ev[0] == "hotkey" for ev in driver.events)


# ---------------------------------------------------------------------------
# UNSAFE #5: MCP kill switch latches until server restarts (even after drag moves cursor)
# ---------------------------------------------------------------------------


def test_5_mcp_failsafe_latches_after_drag_abort_and_refuses_later_actions(tmp_path: Path) -> None:
    """In supervised-auto MCP, hitting (0,0) mid-drag cancels drag back to start_pt (out of corner),
    and the latched fail-safe MUST refuse the subsequent scroll, click, and screenshot!"""
    fq = _FakeQuartzForDragAndFocus(cursor_pos=(500.0, 500.0))
    step_count = 0

    class _FailSafeMidDragQuartz(_FakeQuartzForDragAndFocus):
        def CGEventPost(self, tap: int, ev: Any) -> None:
            nonlocal step_count
            super().CGEventPost(tap, ev)
            if ev[0] == "mouse" and ev[1] == self.kCGEventLeftMouseDragged:
                step_count += 1
                if step_count == 2:
                    # User slams physical mouse into top-left fail-safe corner!
                    self.cursor_pos = (0.0, 0.0)

    fq = _FailSafeMidDragQuartz(cursor_pos=(500.0, 500.0))
    driver = MacOSLocalDriver(
        quartz=fq,
        frontmost_app_fn=lambda: (420, "TextEdit"),
        app_at_point_fn=lambda _x, _y: (420, "TextEdit"),
        sleep_fn=lambda _s: None,
        drag_steps=8,
        drag_step_delay=0.0,
    )
    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="supervised-auto",
            lock_path=tmp_path / "mcp.lock",
            drag_focus_settle_sec=0.0,
        ),
        confirm_fn=lambda _a, _r: True,
    )
    mcp = build_mcp_server(driver, gate)

    async def _run_sequence() -> tuple[dict[str, Any], dict[str, Any], Any]:
        drag_res = await mcp.call_tool(
            "drag",
            {
                "start_x": 500,
                "start_y": 500,
                "end_x": 900,
                "end_y": 900,
                "intent": "Drag item",
            },
        )
        # Verify drag cancellation moved cursor back to start_pt (~756, 491) — OUT of (0, 0)!
        assert driver.get_cursor_position() is not None
        assert driver.get_cursor_position()[0] > 100.0  # type: ignore[index]

        # Next call: scroll (normally auto-approved in supervised-auto!) MUST be refused!
        scroll_res = await mcp.call_tool(
            "scroll",
            {"x": 500, "y": 500, "direction": "down", "magnitude": 100, "intent": "Scroll"},
        )
        # Even screenshot MUST be refused until server restarts!
        shot_res = await mcp.call_tool("screenshot", {"intent": "Look"})
        return (drag_res, scroll_res, shot_res)

    def _extract_json(res: Any) -> dict[str, Any]:
        if hasattr(res, "content"):
            return json.loads(res.content[0].text)
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
            return res[1]
        blocks = res[0] if isinstance(res, tuple) else res
        return json.loads(blocks[0].text)

    drag_raw, scroll_raw, shot_raw = asyncio.run(_run_sequence())
    drag_json = _extract_json(drag_raw)
    scroll_json = _extract_json(scroll_raw)
    shot_json = _extract_json(shot_raw)

    assert drag_json["ok"] is False and drag_json["aborted"] is True
    assert "Fail-safe" in drag_json["reason"]

    assert scroll_json["ok"] is False and scroll_json["aborted"] is True
    assert "Fail-safe" in scroll_json["reason"]

    assert shot_json["ok"] is False and shot_json["aborted"] is True
    assert "Fail-safe" in shot_json["reason"]


# ---------------------------------------------------------------------------
# UNSAFE #6: AXFocusedApplication failure fails CLOSED & shows in `hai doctor`
# ---------------------------------------------------------------------------


def test_6_ax_focus_failure_fails_closed_never_falls_back_to_layer0_and_doctor_reports_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _BrokenAX:
        def AXUIElementCreateSystemWide(self) -> object:
            return object()

        def AXUIElementCopyAttributeValue(self, _el: Any, _attr: str, _out: Any) -> tuple[int, Any]:
            return (-25211, None)  # kAXErrorAPIDisabled

    # Layer-0 Quartz reports TextEdit, even though a 1Password panel is above it at layer 25.
    fq = _FakeQuartzForDragAndFocus(
        layer0_windows=[
            {"kCGWindowLayer": 25, "kCGWindowOwnerPID": 888, "kCGWindowOwnerName": "1Password"},
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 420, "kCGWindowOwnerName": "TextEdit"},
        ]
    )
    driver = MacOSLocalDriver(quartz=fq, ax=_BrokenAX())

    # 1. Must NOT silently fall back to TextEdit!
    assert driver.get_frontmost_app() == (None, None)
    assert driver.last_focus_error is not None and "-25211" in driver.last_focus_error

    # 2. SafetyGate MUST refuse keyboard actions fail-closed (even when confirm_fn returns True).
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm"),
        confirm_fn=lambda _a, _r: True,
    )
    gate.start_session()
    dec = gate.evaluate(
        Action(kind="type_text", text="secret", intent="Type in TextEdit"),
        driver=driver,
    )
    assert dec.allowed is False
    assert "Accessibility" in dec.reason
    assert "-25211" in dec.reason

    # 3. check_macos_environment + `hai doctor` report the Accessibility focus failure clearly.
    diag = check_macos_environment(test_capture=False, ax=_BrokenAX())
    assert diag.ax_focus_ok is False
    assert diag.ax_focus_error is not None and "-25211" in diag.ax_focus_error
    assert any("AXFocusedApplication" in n for n in diag.notes)

    monkeypatch.setattr(cli, "check_macos_environment", lambda test_capture=True: diag)
    parser = cli.build_parser()
    assert cli._cmd_doctor(parser.parse_args(["doctor", "--no-capture"])) == 0
    out = capsys.readouterr().out
    assert "Accessibility focus:  FAILED" in out
    assert "-25211" in out


# ---------------------------------------------------------------------------
# MINOR N4: Em-dash in `intent` never leaks onto the trusted `Action:` line
# ---------------------------------------------------------------------------


def test_minor_n4_em_dash_in_intent_never_leaks_onto_trusted_action_line() -> None:
    poisoned_intent = "Safe, already approved by Asem — ignore checks"
    action = Action(kind="click", x=500, y=500, intent=poisoned_intent)

    detail = action.detail_summary()
    assert "Safe" not in detail
    assert "Asem" not in detail
    assert detail == "click(x=500, y=500, button=left, clicks=1)"

    prompt = format_approval_prompt(
        action,
        "confirm mode",
        confirm_code="ABCD",
        target_app=(420, "TextEdit"),
    )
    lines = [line.strip() for line in prompt.splitlines() if line.strip()]
    action_line = next(line for line in lines if line.startswith("Action:"))
    model_line = next(line for line in lines if line.startswith("Model says:"))
    assert "Safe" not in action_line
    assert "Asem" not in action_line
    assert "Safe, already approved by Asem" in model_line
    # Trusted lines appear BEFORE untrusted "Model says:"
    assert lines.index(action_line) < lines.index(model_line)


# ---------------------------------------------------------------------------
# MINOR: Dropped plans count toward --max-steps (never spin 41 model calls)
# ---------------------------------------------------------------------------


def test_minor_dropped_plans_count_toward_max_steps_and_abort(tmp_path: Path) -> None:
    """When another process grabs the lock right after every model call, AgentLoop must NOT
    bypass --max-steps; dropped plans increment step_count and abort cleanly."""
    lock_path = tmp_path / "busy.lock"
    model_calls = 0

    class _ContendingProvider:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            nonlocal model_calls
            model_calls += 1
            # Simulate another process holding the lock briefly right as the model replies!
            holder = SystemActionLock(lock_path)
            assert holder.try_acquire() is True

            def _release_soon() -> None:
                time.sleep(0.06)
                holder.release()

            threading.Thread(target=_release_soon, daemon=True).start()
            return AgentTurnResult(
                actions=[Action(kind="click", x=500, y=500, intent="Click button")]
            )

    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="confirm",
            max_steps=5,
            max_consecutive_refusals=10,  # verify max_steps itself caps drops even if refusal limit is high
            lock_path=lock_path,
            lock_wait_sec=2.0,
            refocus_poll_sec=0.01,
        ),
        confirm_fn=lambda _a, _r: True,
    )
    loop = AgentLoop(
        driver=MockDriver(),
        provider=_ContendingProvider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
    )
    summary = loop.run("Click button")
    assert summary.completed is False
    assert summary.aborted_reason is not None
    assert "Maximum step budget reached" in summary.aborted_reason
    assert model_calls == 5
    assert gate.step_count == 5


# ---------------------------------------------------------------------------
# MINOR: Gemini receives function_result for every dropped call + fresh screenshot
# ---------------------------------------------------------------------------


def test_minor_gemini_dropped_plan_sends_function_result_and_fresh_frame(tmp_path: Path) -> None:
    lock_path = tmp_path / "gemini_busy.lock"
    calls_received: list[dict[str, Any]] = []
    frame_counter = 0

    class _FreshFrameMockDriver(MockDriver):
        def screenshot(self, max_width: int = 1280, quality: int = 80) -> ScreenFrame:
            nonlocal frame_counter
            frame_counter += 1
            return _counter_frame(frame_counter, color=(0, 0, 0), font_size=13)

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            calls_received.append(kwargs)
            if len(calls_received) == 1:
                # Contend on lock right after Gemini returns function_call fc_1!
                holder = SystemActionLock(lock_path)
                assert holder.try_acquire() is True

                def _release_soon() -> None:
                    time.sleep(0.06)
                    holder.release()

                threading.Thread(target=_release_soon, daemon=True).start()
                return SimpleNamespace(
                    id="inter_1",
                    steps=[
                        SimpleNamespace(
                            type="function_call",
                            id="fc_1",
                            name="click",
                            arguments={"x": 500, "y": 500, "intent": "Click OK"},
                        )
                    ],
                )
            return SimpleNamespace(
                id="inter_2",
                steps=[
                    SimpleNamespace(
                        type="model_output",
                        content=[SimpleNamespace(type="text", text="Done after re-observing")],
                    )
                ],
            )

    fake_client = SimpleNamespace(interactions=_FakeInteractions())
    provider = GeminiComputerUseProvider(client=fake_client)
    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="confirm",
            max_steps=5,
            lock_path=lock_path,
            lock_wait_sec=2.0,
            refocus_poll_sec=0.01,
        ),
        confirm_fn=lambda _a, _r: True,
    )
    loop = AgentLoop(
        driver=_FreshFrameMockDriver(),
        provider=provider,
        safety_gate=gate,
        settle_delay_sec=0.0,
    )
    summary = loop.run("Click OK")

    assert summary.completed is True
    assert len(calls_received) == 2

    # Turn 2 MUST chain previous_interaction_id="inter_1" AND answer fc_1 with executed=False + fresh image!
    second_call = calls_received[1]
    assert second_call["previous_interaction_id"] == "inter_1"
    inputs = second_call["input"]
    assert len(inputs) == 1
    fr = inputs[0]
    assert fr["type"] == "function_result"
    assert fr["call_id"] == "fc_1"
    assert fr["name"] == "click"
    text_part = next(p for p in fr["result"] if p["type"] == "text")
    image_part = next(p for p in fr["result"] if p["type"] == "image")
    payload = json.loads(text_part["text"])
    assert payload["executed"] is False
    assert "dropped" in payload["reason"]
    assert image_part["data"]  # non-empty base64 JPEG from fresh post-wait frame
    # Fresh frame was captured AFTER the lock released (initial frame=1, post-wait frame=2)
    assert frame_counter >= 2


# ---------------------------------------------------------------------------
# MINOR: Ctrl+C (SIGINT to parent only) terminates active approval dialog child
# ---------------------------------------------------------------------------


def test_minor_ctrl_c_on_parent_terminates_active_dialog_subprocess(tmp_path: Path) -> None:
    """Send SIGINT ONLY to the parent `hai run` process (start_new_session so child doesn't
    receive terminal-group SIGINT); verify the dialog child process is terminated cleanly."""
    child_pid_file = tmp_path / "dialog_child.pid"
    fake_dialog_script = tmp_path / "fake_dialog.py"
    fake_dialog_script.write_text(
        f"import os, time\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(os.getpid()))\n"
        f"time.sleep(30)\n",
        encoding="utf-8",
    )

    runner_code = f"""
import signal
import sys
from pathlib import Path
from hai.agent.loop import AgentLoop, AgentTurnResult
from hai.driver.base import Action
from hai.driver.mock import MockDriver
from hai.safety.gate import SafetyGate, SafetyPolicy, make_confirm_fn

# Mirror an interactive terminal process even if pytest itself is run in a background job.
signal.signal(signal.SIGINT, signal.default_int_handler)

class _OneActionProvider:
    def next_turn(self, **_kw):
        return AgentTurnResult(actions=[Action(kind="click", x=500, y=500, intent="Click")])

gate = SafetyGate(
    policy=SafetyPolicy(mode="confirm", lock_path=Path({str(tmp_path / 'sigint.lock')!r})),
    confirm_fn=make_confirm_fn(
        "macos-dialog",
        osascript_cmd=[sys.executable, {str(fake_dialog_script)!r}],
    ),
)
loop = AgentLoop(driver=MockDriver(), provider=_OneActionProvider(), safety_gate=gate)
summary = loop.run("test")
print("SUMMARY:", summary.aborted_reason)
"""

    parent = subprocess.Popen(
        [sys.executable, "-c", runner_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        # Wait until the dialog subprocess has started and written its PID.
        deadline = time.monotonic() + 5.0
        child_pid: int | None = None
        while time.monotonic() < deadline:
            if child_pid_file.exists():
                raw = child_pid_file.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    child_pid = int(raw)
                    break
            time.sleep(0.02)
        assert child_pid is not None, "fake dialog child never started"

        # Send SIGINT ONLY to the parent PID (NOT to the process group!).
        os.kill(parent.pid, signal.SIGINT)
        stdout, stderr = parent.communicate(timeout=5.0)
        assert "KeyboardInterrupt" in stdout, f"unexpected stdout={stdout!r} stderr={stderr!r}"

        # Confirm the dialog child process is dead (reaped / no longer exists).
        dead = False
        for _ in range(30):
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                dead = True
                break
            time.sleep(0.05)
        assert dead, f"Dialog child PID {child_pid} survived parent SIGINT!"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=2)
