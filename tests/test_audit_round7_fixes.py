"""Regression tests for ALL 5 remaining items from the fbab93e audit.

1. UNSAFE: Clicks and scrolls recheck the app under the pointer after approval AND before dispatch
   (e.g. prompt said Slack, Bank slid under pointer -> refused!).
2. UNSAFE: Drag prompt displays the app under the end/drop point (`drop target: ...`) and rechecks
   it both after approval and right before mouse_up release (cancelling safely back to start_pt
   with Escape if another app slides under the drop point mid-drag).
3. BROKEN: Normal multi-step sequences with unchanged frames (e.g. empty TextEdit: click -> cmd+a
   -> backspace -> type_text) no longer false-abort as stuck; only repeated or nearly identical
   actions (3 consecutive unchanged turns) abort.
4. BROKEN: Drags on macOS Dock (non-activating system UI) and elements owned by helper processes
   (Slack Helper (Renderer), child processes, same .app bundle, AXParent remote view) succeed
   while still rejecting unrelated apps like Mail.
5. MINOR: A failed pointer lookup explicitly displays `under pointer: unknown` (and
   `under start point: unknown` / `drop target: unknown` for drags).
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from hai.agent.loop import AgentLoop, AgentTurnResult
from hai.driver.base import Action, dispatch_action
from hai.driver.macos_local import MacOSLocalDriver
from hai.driver.mock import MockDriver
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
    kCGMouseEventClickState = 1

    def __init__(
        self,
        *,
        on_mouse_down: Any = None,
        on_drag_step: Any = None,
        cursor_pos: tuple[float, float] = (500.0, 400.0),
        layer0_windows: list[dict[str, Any]] | None = None,
    ) -> None:
        self.posted: list[tuple[Any, ...]] = []
        self.on_mouse_down = on_mouse_down
        self.on_drag_step = on_drag_step
        self.cursor_pos = cursor_pos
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
            if ev[1] == self.kCGEventLeftMouseDown and callable(self.on_mouse_down):
                self.on_mouse_down()
            elif ev[1] == self.kCGEventLeftMouseDragged:
                self.drag_steps_posted += 1
                if callable(self.on_drag_step):
                    self.on_drag_step(self.drag_steps_posted)

    def CGWindowListCopyWindowInfo(self, _opts: int, _wid: int) -> list[dict[str, Any]]:
        return list(self.layer0_windows)


class _ProgrammableAX:
    def __init__(
        self,
        *,
        focused_fn: Any,
        at_pos_fn: Any,
        titles: dict[int, str],
        ax_parent_pid: dict[int, int] | None = None,
    ) -> None:
        self._focused_fn = focused_fn
        self._at_pos_fn = at_pos_fn
        self._titles = titles
        self._ax_parent_pid = ax_parent_pid or {}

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
        if isinstance(el, tuple) and el[0] == "element" and attr == "AXParent":
            parent_pid = self._ax_parent_pid.get(int(el[1]))
            if parent_pid is not None:
                return (0, ("element", int(parent_pid)))
            return (-25212, None)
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
# ITEM 1 (UNSAFE): Clicks and scrolls recheck app under pointer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "action",
    [
        Action(kind="click", x=500, y=500, intent="Click Slack message"),
        Action(kind="scroll", x=500, y=500, direction="down", magnitude=300, intent="Scroll Slack"),
    ],
)
def test_1_click_and_scroll_refuse_when_bank_replaces_slack_under_pointer(action: Action) -> None:
    """Notes stays frontmost; prompt names Slack under pointer; Bank slides under pointer -> refused!"""
    under_pointer = [(200, "Slack")]
    driver = MockDriver(
        frontmost_app=(100, "Notes"),
        app_at_point_fn=lambda _x, _y: under_pointer[0],
    )
    seen_reasons: list[str] = []

    def _approve_while_bank_slides_in(_act: Action, reason: str) -> bool:
        seen_reasons.append(reason)
        # Bank moves under (500, 500) during approval while Notes STILL stays frontmost!
        under_pointer[0] = (400, "Bank")
        return True

    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm"),
        confirm_fn=_approve_while_bank_slides_in,
    )
    gate.start_session()

    dec = gate.evaluate(action, driver=driver)
    assert "under pointer: Slack (pid=200)" in seen_reasons[-1]
    assert dec.allowed is False
    assert "app under pointer changed" in dec.reason
    assert "Bank" in dec.reason

    # Also verify pre-dispatch recheck catches Bank sliding in right between evaluate() and dispatch_action()
    under_pointer[0] = (200, "Slack")
    gate.confirm_fn = lambda _a, _r: True
    dec_ok = gate.evaluate(action, driver=driver)
    assert dec_ok.allowed is True
    under_pointer[0] = (400, "Bank")
    verifier = gate.make_focus_verifier(driver, dec_ok)
    with pytest.raises(FocusChangedError, match="app under pointer changed"):
        dispatch_action(driver, action, before_type_chunk=verifier)
    assert not any(ev[0] in ("click", "scroll") for ev in driver.events)


# ---------------------------------------------------------------------------
# ITEM 2 (UNSAFE): Drag shows drop target and rechecks before release
# ---------------------------------------------------------------------------


def test_2_drag_prompt_names_drop_target_and_cancels_before_release_if_changed() -> None:
    """Finder drag into Mail names Mail; if Mail slides under end point mid-drag, cancel before release!"""
    clock = _FakeClock(start=0.0)
    end_owner = [300]  # Mail under end point (800, 800)

    def _at_pos(x: float, _y: float) -> int:
        # Start point (~302px) is Finder (100); end point (~1209px) is end_owner[0]
        return 100 if x < 700.0 else end_owner[0]

    ax = _ProgrammableAX(
        focused_fn=lambda: 100,
        at_pos_fn=_at_pos,
        titles={100: "Finder", 300: "Mail", 400: "Bank"},
    )
    fq = _FakeQuartz()
    driver = MacOSLocalDriver(
        quartz=fq,
        ax=ax,
        sleep_fn=clock.sleep,
        drag_steps=6,
        drag_step_delay=0.01,
    )
    seen_reasons: list[str] = []
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm"),
        confirm_fn=lambda _a, r: (seen_reasons.append(r), True)[1],
        clock_fn=clock,
        sleep_fn=clock.sleep,
    )
    gate.start_session()

    action = Action(kind="drag", x=200, y=200, end_x=800, end_y=800, intent="Move file")

    # 1. Prompt explicitly shows drop target: Mail (pid=300) when dragging Finder -> Mail!
    dec = gate.evaluate(action, driver=driver)
    assert dec.allowed is True
    assert "frontmost app: Finder (pid=100)" in seen_reasons[-1]
    assert "drop target: Mail (pid=300)" in seen_reasons[-1]
    dispatch_action(driver, action, before_type_chunk=gate.make_focus_verifier(driver, dec))
    ups = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups) == 1 and ups[0][2][0] > 1000.0

    # 2. Approved Finder -> Finder, then Mail slides under end point MID-DRAG right before release!
    end_owner[0] = 100  # Finder at both start & end when approved
    fq.posted.clear()
    fq.drag_steps_posted = 0

    def _slide_mail_under_drop(step_num: int) -> None:
        if step_num == 5:
            end_owner[0] = 300  # Mail slides under end point right before mouse_up!

    fq.on_drag_step = _slide_mail_under_drop
    dec2 = gate.evaluate(action, driver=driver)
    assert dec2.allowed is True
    assert "drop target: Finder (pid=100)" in seen_reasons[-1]

    with pytest.raises(FocusChangedError, match="Aborted before drop"):
        dispatch_action(driver, action, before_type_chunk=gate.make_focus_verifier(driver, dec2))

    # Must press Escape and release back at start_pt (~302, 196), NEVER over Mail (~1209, 785)!
    assert any(ev[0] == "key" for ev in fq.posted)
    ups2 = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups2) == 1
    assert ups2[0][2][0] < 400.0 and ups2[0][2][1] < 300.0

    # 3. Approved Finder -> Finder, then Bank slides under drop target DURING approval -> refused before mouse_down!
    end_owner[0] = 100
    fq.on_drag_step = None
    fq.posted.clear()

    def _bank_during_dialog(_a: Action, _r: str) -> bool:
        end_owner[0] = 400  # Bank
        return True

    gate.confirm_fn = _bank_during_dialog
    dec3 = gate.evaluate(action, driver=driver)
    assert dec3.allowed is False
    assert "drop target" in dec3.reason and "Bank" in dec3.reason


# ---------------------------------------------------------------------------
# ITEM 3 (BROKEN): Empty TextEdit click -> cmd+a -> type_text succeeds
# ---------------------------------------------------------------------------


def test_3_empty_textedit_click_then_cmd_a_then_type_text_succeeds() -> None:
    """In an empty TextEdit page, click + cmd+a + backspace produce 0 screen change and MUST NOT abort."""
    driver = MockDriver()
    plan = iter(
        [
            AgentTurnResult(actions=[Action(kind="click", x=500, y=500, intent="Focus empty page")]),
            AgentTurnResult(actions=[Action(kind="hotkey", keys=("meta", "a"), intent="Select all")]),
            AgentTurnResult(actions=[Action(kind="press_key", key="backspace", intent="Clear empty")]),
            AgentTurnResult(
                actions=[Action(kind="type_text", text="hello from Seadive", intent="Type greeting")]
            ),
            AgentTurnResult(done=True, final_text="Typed hello from Seadive"),
        ]
    )

    class _TextEditProvider:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            return next(plan)

    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm", stuck_threshold=3),
        confirm_fn=lambda _a, _r: True,
    )
    summary = AgentLoop(
        driver=driver,
        provider=_TextEditProvider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _s: None,
    ).run("Type hello from Seadive")

    assert summary.completed is True, f"Stopped early: {summary.aborted_reason}"
    assert "".join(driver.typed_buffer) == "hello from Seadive"


def test_3_three_repeated_or_nearly_identical_unchanged_actions_still_abort() -> None:
    driver = MockDriver()
    turn = [0]

    class _RepeatHotkeyProvider:
        def next_turn(self, **_kwargs: Any) -> AgentTurnResult:
            turn[0] += 1
            return AgentTurnResult(
                actions=[Action(kind="hotkey", keys=("meta", "a"), intent="Select all again")]
            )

    summary = AgentLoop(
        driver=driver,
        provider=_RepeatHotkeyProvider(),
        safety_gate=SafetyGate(
            policy=SafetyPolicy(mode="confirm", stuck_threshold=3),
            confirm_fn=lambda _a, _r: True,
        ),
        settle_delay_sec=0.0,
        sleep_fn=lambda _s: None,
    ).run("Loop cmd+a")

    assert summary.completed is False
    assert summary.aborted_reason is not None and "Stuck-loop" in summary.aborted_reason
    assert len(summary.turns) == 3


# ---------------------------------------------------------------------------
# ITEM 4 (BROKEN): Helper-owned elements and macOS Dock drags succeed
# ---------------------------------------------------------------------------


def test_4_helper_owned_drags_match_main_app_by_ancestor_bundle_and_axparent() -> None:
    clock = _FakeClock(start=0.0)

    def _slack_ps(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["ps", "-o", "ppid="]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="200\n" if cmd[-1] == "201" else "1\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    # (a) Frontmost Slack (200), child helper 'Slack Helper (Renderer)' (201, ppid=200) -> 0ms wait, succeeds!
    ax_helper = _ProgrammableAX(
        focused_fn=lambda: 200,
        at_pos_fn=lambda _x, _y: 201,
        titles={200: "Slack", 201: "Slack Helper (Renderer)"},
    )
    fq = _FakeQuartz(
        layer0_windows=[
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 200, "kCGWindowOwnerName": "Slack"},
        ]
    )
    drv = MacOSLocalDriver(
        quartz=fq,
        ax=ax_helper,
        subprocess_runner=_slack_ps,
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
    act = Action(kind="drag", x=200, y=200, end_x=700, end_y=700, intent="Drag inside Slack webview")
    dec = gate.evaluate(act, driver=drv)
    assert dec.allowed is True
    assert dec.drag_target_pid == 200  # Resolved from helper 201 -> main app Slack 200!
    t0 = clock.now
    dispatch_action(drv, act, before_type_chunk=gate.make_focus_verifier(drv, dec))
    assert (clock.now - t0) < 0.15  # 0ms settle wait (no 500ms stall)
    ups = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups) == 1 and ups[0][2][0] > 900.0

    # (b) Background Slack (200) while Notes (100) is frontmost, child Slack Helper (201, ppid=200)!
    mouse_down_at: list[float] = []

    def _focused_bg() -> int:
        if mouse_down_at and (clock.now - mouse_down_at[0]) >= 0.04:
            return 200
        return 100

    ax_bg = _ProgrammableAX(
        focused_fn=_focused_bg,
        at_pos_fn=lambda _x, _y: 201,
        titles={100: "Notes", 200: "Slack", 201: "Slack Helper (Renderer)"},
    )
    fq_bg = _FakeQuartz(
        on_mouse_down=lambda: mouse_down_at.append(clock.now),
        layer0_windows=[
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 100, "kCGWindowOwnerName": "Notes"},
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 200, "kCGWindowOwnerName": "Slack"},
        ],
    )
    drv_bg = MacOSLocalDriver(
        quartz=fq_bg,
        ax=ax_bg,
        subprocess_runner=_slack_ps,
        sleep_fn=clock.sleep,
        drag_steps=5,
        drag_step_delay=0.01,
    )
    dec_bg = gate.evaluate(act, driver=drv_bg)
    assert dec_bg.allowed is True and dec_bg.drag_target_pid == 200
    dispatch_action(drv_bg, act, before_type_chunk=gate.make_focus_verifier(drv_bg, dec_bg))
    ups_bg = [ev for ev in fq_bg.posted if ev[0] == "mouse" and ev[1] == fq_bg.kCGEventLeftMouseUp]
    assert len(ups_bg) == 1 and ups_bg[0][2][0] > 900.0

    # (c) Generic XPC helper matched by .app bundle path (ps -o comm=) -> resolves to Safari (500)!
    def _fake_ps(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["ps", "-o", "ppid="]:
            return subprocess.CompletedProcess(cmd, 0, stdout="1\n", stderr="")
        if cmd[:3] == ["ps", "-o", "comm="]:
            pid = cmd[-1]
            if pid == "501":
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="/Applications/Safari.app/Contents/XPCServices/com.apple.WebKit.WebContent.xpc/Contents/MacOS/WebContent\n",
                    stderr="",
                )
            if pid == "500":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="/Applications/Safari.app/Contents/MacOS/Safari\n", stderr=""
                )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    ax_xpc = _ProgrammableAX(
        focused_fn=lambda: 500,
        at_pos_fn=lambda _x, _y: 501,
        titles={500: "Safari", 501: "com.apple.WebKit.WebContent"},
    )
    drv_xpc = MacOSLocalDriver(
        quartz=_FakeQuartz(),
        ax=ax_xpc,
        subprocess_runner=_fake_ps,
        sleep_fn=clock.sleep,
    )
    assert drv_xpc.get_app_at_norm_point(500, 500) == (500, "Safari")

    # (d) Remote XPC view matched via AXParent hop -> resolves to Safari (500)!
    ax_parent = _ProgrammableAX(
        focused_fn=lambda: 500,
        at_pos_fn=lambda _x, _y: 502,
        titles={500: "Safari", 502: ""},
        ax_parent_pid={502: 500},
    )
    drv_parent = MacOSLocalDriver(
        quartz=_FakeQuartz(),
        ax=ax_parent,
        subprocess_runner=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, "", ""),
        sleep_fn=clock.sleep,
    )
    assert drv_parent.get_app_at_norm_point(500, 500) == (500, "Safari")


def test_4_dock_drag_succeeds_while_notes_stays_frontmost_and_cancels_if_mail_steals_focus() -> None:
    clock = _FakeClock(start=0.0)
    focused_pid = [100]  # Notes stays frontmost throughout a Dock drag!
    ax = _ProgrammableAX(
        focused_fn=lambda: focused_pid[0],
        at_pos_fn=lambda _x, _y: 55,  # Dock owns both start & end points
        titles={100: "Notes", 55: "Dock", 300: "Mail"},
    )
    fq = _FakeQuartz()
    driver = MacOSLocalDriver(
        quartz=fq,
        ax=ax,
        sleep_fn=clock.sleep,
        drag_steps=5,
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

    action = Action(kind="drag", x=200, y=950, end_x=400, end_y=950, intent="Reorder Dock icon")
    dec = gate.evaluate(action, driver=driver)
    assert dec.allowed is True
    assert "frontmost app: Notes (pid=100)" in seen_reasons[-1]
    assert "under start point: Dock (pid=55)" in seen_reasons[-1]
    assert "drop target: Dock (pid=55)" in seen_reasons[-1]

    t0 = clock.now
    dispatch_action(driver, action, before_type_chunk=gate.make_focus_verifier(driver, dec))
    assert (clock.now - t0) < 0.15  # Did NOT wait 500ms or fail!
    ups = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups) == 1 and ups[0][2][0] > 500.0

    # If Mail (300) steals focus mid-Dock-drag -> cancels immediately back to start_pt!
    fq.posted.clear()
    fq.drag_steps_posted = 0
    fq.on_drag_step = lambda step: focused_pid.__setitem__(0, 300) if step == 2 else None
    focused_pid[0] = 100
    dec2 = gate.evaluate(action, driver=driver)
    with pytest.raises(FocusChangedError, match="Mail"):
        dispatch_action(driver, action, before_type_chunk=gate.make_focus_verifier(driver, dec2))
    ups2 = [ev for ev in fq.posted if ev[0] == "mouse" and ev[1] == fq.kCGEventLeftMouseUp]
    assert len(ups2) == 1 and ups2[0][2][0] < 400.0


# ---------------------------------------------------------------------------
# ITEM 5 (MINOR): Failed pointer lookup displays `under pointer: unknown`
# ---------------------------------------------------------------------------


def test_5_failed_pointer_lookup_displays_unknown_in_prompts() -> None:
    ax = _ProgrammableAX(
        focused_fn=lambda: 100,
        at_pos_fn=lambda _x, _y: None,  # AXUIElementCopyElementAtPosition fails (-25212)
        titles={100: "Notes"},
    )
    driver = MacOSLocalDriver(quartz=_FakeQuartz(), ax=ax)
    seen_reasons: list[str] = []
    gate = SafetyGate(
        policy=SafetyPolicy(mode="confirm"),
        confirm_fn=lambda _a, r: (seen_reasons.append(r), True)[1],
    )
    gate.start_session()

    gate.evaluate(Action(kind="click", x=500, y=500, intent="Click unknown area"), driver=driver)
    assert "under pointer: unknown" in seen_reasons[-1]

    gate.evaluate(
        Action(kind="scroll", x=500, y=500, direction="down", magnitude=200, intent="Scroll unknown"),
        driver=driver,
    )
    assert "under pointer: unknown" in seen_reasons[-1]

    gate.evaluate(
        Action(kind="drag", x=200, y=200, end_x=700, end_y=700, intent="Drag unknown"),
        driver=driver,
    )
    assert "under start point: unknown" in seen_reasons[-1]
    assert "drop target: unknown" in seen_reasons[-1]
