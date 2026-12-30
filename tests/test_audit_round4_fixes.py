"""Regression tests for all findings from the 4f721b7 audit (CRITICAL #1, BROKEN #2-#6, 6 Minors, AX focus)."""

from __future__ import annotations

import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from hai.agent import AgentLoop, AgentTurnResult, ModelFormatError, ProviderError
from hai.agent.providers.gemini import parse_gemini_function_call
from hai.agent.providers.openai_compat import _http_json, parse_action_dict
from hai.driver import (
    Action,
    MockDriver,
    dispatch_action,
    encode_image_to_frame,
    validate_action,
)
from hai.driver.macos_local import MacOSLocalDriver
from hai.safety import (
    SafetyGate,
    SafetyPolicy,
    SystemActionLock,
    format_approval_prompt,
    make_confirm_fn,
)


# ---------------------------------------------------------------------------
# CRITICAL #1: No mouse_down/mouse_up in model actions; aborted drag presses
# Escape, returns to start_pt, and releases at start_pt (never over Trash)
# ---------------------------------------------------------------------------


def test_1_mouse_down_up_removed_and_aborted_drag_cancels_safely_at_start() -> None:
    """#1: mouse_down/mouse_up rejected across parsers/validator/gate; aborted drag cancels at start."""
    # 1. Both LLM providers reject mouse_down and mouse_up
    for kind in ("mouse_down", "mouse_up"):
        with pytest.raises(ModelFormatError):
            parse_action_dict({"kind": kind, "x": 100, "y": 100, "intent": "Hold"})
        with pytest.raises(ValueError, match="Unsupported Gemini"):
            parse_gemini_function_call(kind, {"x": 100, "y": 100, "intent": "Hold"})
        act = Action(kind=kind, x=100, y=100, intent="Hold")
        with pytest.raises(ValueError, match="disabled for safety"):
            validate_action(act)
        with pytest.raises(ValueError, match="disabled for safety"):
            dispatch_action(MockDriver(), act)

    # 2. Aborted drag on MacOSLocalDriver (fake Quartz): presses Escape, drags back to start, releases at start!
    @dataclass
    class _Pt:
        x: float
        y: float

    @dataclass
    class _Sz:
        width: float
        height: float

    @dataclass
    class _Rect:
        origin: _Pt
        size: _Sz

    posted: list[tuple[str, Any]] = []

    class _FakeQuartz:
        kCGEventMouseMoved = 5
        kCGEventLeftMouseDown = 1
        kCGEventLeftMouseUp = 2
        kCGEventLeftMouseDragged = 6
        kCGMouseButtonLeft = 0
        kCGHIDEventTap = 0

        def CGMainDisplayID(self) -> int:
            return 1

        def CGDisplayBounds(self, did: int) -> _Rect:
            return _Rect(_Pt(0.0, 0.0), _Sz(1000.0, 1000.0))

        def CGEventCreateMouseEvent(self, src: Any, etype: int, pt: Any, btn: int) -> tuple[str, int, Any]:
            return ("mouse", etype, pt)

        def CGEventCreateKeyboardEvent(self, src: Any, kc: int, down: bool) -> tuple[str, int, bool]:
            return ("key", kc, down)

        def CGEventSetFlags(self, ev: Any, flags: int) -> None:
            pass

        def CGEventPost(self, tap: int, ev: Any) -> None:
            posted.append(ev)

    drv = MacOSLocalDriver(quartz=_FakeQuartz(), drag_steps=6, drag_step_delay=0.0, sleep_fn=lambda _: None)
    step_calls = [0]

    def _abort_mid_drag() -> None:
        step_calls[0] += 1
        if step_calls[0] == 4:  # Mid-way toward Trash at (900, 900)
            raise RuntimeError("abort mid drag")

    with pytest.raises(RuntimeError, match="abort mid drag"):
        drv.drag(100, 100, 900, 900, on_step=_abort_mid_drag)

    # Verify Escape keycode (53) pressed, dragged back to start_pt, and mouse_up released at start_pt!
    start_pt = drv._norm_to_point(100, 100)
    esc_events = [e for e in posted if e[0] == "key" and e[1] == 53]
    assert len(esc_events) >= 2, f"Expected Escape key down/up on drag cancel, got {posted}"
    up_events = [e for e in posted if e[0] == "mouse" and e[1] == _FakeQuartz.kCGEventLeftMouseUp]
    assert len(up_events) == 1
    assert up_events[0][2] == pytest.approx(start_pt), f"Mouse up did not return to start: {up_events[0]}"
    assert not drv._held_buttons

    # 3. MockDriver also presses Escape and returns cursor to start_pt on aborted drag
    mdrv = MockDriver(cursor_pos=(500.0, 500.0))
    m_calls = [0]

    def _abort_mock() -> None:
        m_calls[0] += 1
        if m_calls[0] == 3:
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        mdrv.drag(100, 100, 900, 900, on_step=_abort_mock)
    assert ("press_key", {"key": "escape"}) in mdrv.events
    assert mdrv.cursor_pos == mdrv._to_pt(100, 100)
    assert not mdrv.held_buttons


# ---------------------------------------------------------------------------
# BROKEN #2: Dragging from a visible non-frontmost app succeeds
# ---------------------------------------------------------------------------


def test_2_dragging_from_visible_non_frontmost_app_succeeds_and_later_steal_aborts() -> None:
    """#2: Notes frontmost -> mouse-down in Slack activates Slack -> drag succeeds; popup mid-drag aborts."""

    class _RealFlowDriver(MockDriver):
        def __init__(self, *, steal_step: int | None = None) -> None:
            super().__init__(
                frontmost_app=(100, "Notes"),
                app_at_point_fn=lambda _x, _y: (200, "Slack"),
            )
            self.steal_step = steal_step

        def drag(
            self,
            start_x_norm: float,
            start_y_norm: float,
            end_x_norm: float,
            end_y_norm: float,
            button: Any = "left",
            on_step: Any = None,
            on_after_mouse_down: Any = None,
        ) -> None:
            calls = [0]

            def _after_down() -> None:
                # Clicking down on visible Slack window brings Slack forward!
                self.frontmost_app = (200, "Slack")
                if on_after_mouse_down is not None:
                    on_after_mouse_down()

            def _step() -> None:
                calls[0] += 1
                if self.steal_step is not None and calls[0] == self.steal_step:
                    self.frontmost_app = (300, "MailPopup")
                if on_step is not None:
                    on_step()

            super().drag(
                start_x_norm,
                start_y_norm,
                end_x_norm,
                end_y_norm,
                button=button,
                on_step=_step,
                on_after_mouse_down=_after_down,
            )

    # Case A: Drag in visible Slack succeeds cleanly!
    drv_ok = _RealFlowDriver()
    turns_ok = iter(
        [
            AgentTurnResult(
                actions=[Action(kind="drag", x=200, y=200, end_x=600, end_y=200, intent="Drag in Slack")]
            ),
            AgentTurnResult(done=True, final_text="Dragged"),
        ]
    )

    class _POk:
        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            return next(turns_ok)

    res_ok = AgentLoop(
        driver=drv_ok,
        provider=_POk(),
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="confirm"), confirm_fn=lambda a, r: True),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Drag in Slack while Notes is frontmost")
    assert res_ok.completed is True, res_ok.aborted_reason
    assert any(ev[0] == "drag" for ev in drv_ok.events)

    # Case B: A popup steals focus from Slack mid-drag (step 3) -> aborts & cancels back to start!
    drv_steal = _RealFlowDriver(steal_step=3)
    turns_steal = iter(
        [
            AgentTurnResult(
                actions=[Action(kind="drag", x=200, y=200, end_x=600, end_y=200, intent="Drag in Slack")]
            )
        ]
    )

    class _PSteal:
        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            return next(turns_steal)

    res_steal = AgentLoop(
        driver=drv_steal,
        provider=_PSteal(),
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="confirm"), confirm_fn=lambda a, r: True),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Drag interrupted by popup")
    assert res_steal.completed is False
    assert res_steal.aborted_reason is not None and "MailPopup" in res_steal.aborted_reason
    assert ("press_key", {"key": "escape"}) in drv_steal.events
    assert drv_steal.cursor_pos == drv_steal._to_pt(200, 200)


# ---------------------------------------------------------------------------
# BROKEN #3: Held keys (Cmd) are released BEFORE waiting for a busy lock
# ---------------------------------------------------------------------------


def test_3_held_cmd_released_immediately_before_waiting_for_busy_lock(tmp_path: Path) -> None:
    """#3: key_down(meta) followed by another process locking releases meta BEFORE waiting."""
    lock_file = tmp_path / "held_key_wait.lock"
    other = SystemActionLock(lock_file)
    driver = MockDriver()
    released_at: list[float] = []
    lock_acquired_at: list[float] = []

    orig_release = driver.release_all

    def _track_release() -> None:
        if "meta" in driver.held_keys:
            released_at.append(time.monotonic())
        orig_release()

    driver.release_all = _track_release  # type: ignore[method-assign]
    turn_num = [0]

    class _Provider:
        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            turn_num[0] += 1
            if turn_num[0] == 1:
                return AgentTurnResult(
                    actions=[Action(kind="click", x=300, y=300, intent="Click first")]
                )
            return AgentTurnResult(done=True, final_text="Done")

    def _confirm(action: Action, reason: str) -> bool:
        return True

    # Simulate a held modifier on the driver right as another process grabs the lock for 0.4s
    orig_screenshot = driver.screenshot
    shots = [0]

    def _grab_lock_after_turn1(*args: Any, **kwargs: Any) -> Any:
        shots[0] += 1
        frame = orig_screenshot(*args, **kwargs)
        if shots[0] == 2:
            driver.key_down("meta")
            assert "meta" in driver.held_keys
            assert other.try_acquire() is True
            lock_acquired_at.append(time.monotonic())

            def _unlock() -> None:
                time.sleep(0.4)
                other.release()

            threading.Thread(target=_unlock, daemon=True).start()
        return frame

    driver.screenshot = _grab_lock_after_turn1  # type: ignore[method-assign]

    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="confirm",
            lock_path=lock_file,
            lock_wait_sec=5.0,
            refocus_poll_sec=0.05,
        ),
        confirm_fn=_confirm,
    )
    summary = AgentLoop(
        driver=driver,
        provider=_Provider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Hold Cmd then wait")
    assert summary.completed is True, summary.aborted_reason
    assert released_at and lock_acquired_at
    # Cmd must have been released IMMEDIATELY when wait began (<0.1s), NOT after the 0.4s lock wait!
    assert (released_at[0] - lock_acquired_at[0]) < 0.15


# ---------------------------------------------------------------------------
# BROKEN #4 + Minors (Spinner area & Dead clicks beside cursor + spinner)
# ---------------------------------------------------------------------------


def test_4_counter_with_blinking_cursor_reaches_6_every_time() -> None:
    """#4: Pressing arrow-up 6 times in a focused number box with a blinking cursor succeeds 20/20 runs."""

    for run_idx in range(20):

        class _FocusedCounterDriver(MockDriver):
            def __init__(self, start_phase: int) -> None:
                super().__init__()
                self.val = 0
                self.blink_tick = start_phase

            def press_key(self, key: str) -> None:
                super().press_key(key)
                if key == "up":
                    self.val += 1

            def screenshot(self, max_width: int = 1280, quality: int = 80):
                self.blink_tick += 1
                img = Image.new("RGB", (640, 400), color=(255, 255, 255))
                draw = ImageDraw.Draw(img)
                # 14x18 counter value at (300, 180)..(314, 198)
                v = self.val
                for bit in range(4):
                    if (v >> bit) & 1:
                        bx = 300 + (bit % 2) * 7
                        by = 180 + (bit // 2) * 9
                        draw.rectangle([bx, by, bx + 5, by + 7], fill=(10, 10, 10))
                draw.rectangle([300 + (v % 3), 180 + (v % 3), 313, 197], outline=(20, 20, 20))
                # Blinking 2x18 text cursor right next to the number (toggles on EVERY screenshot!)
                if self.blink_tick % 2 == 0:
                    draw.rectangle([318, 180, 319, 197], fill=(0, 0, 0))
                return encode_image_to_frame(img, native_width=640, native_height=400, max_width=640)

        drv = _FocusedCounterDriver(start_phase=run_idx % 2)
        turns = iter(
            [
                AgentTurnResult(actions=[Action(kind="press_key", key="up", intent="Increment")])
                for _ in range(6)
            ]
            + [AgentTurnResult(done=True, final_text="Reached 6")]
        )

        class _P:
            def next_turn(self, **kwargs: Any) -> AgentTurnResult:
                return next(turns)

        res = AgentLoop(
            driver=drv,
            provider=_P(),
            safety_gate=SafetyGate(
                policy=SafetyPolicy(mode="confirm", stuck_threshold=3),
                confirm_fn=lambda a, r: True,
            ),
            settle_delay_sec=0.0,
            sleep_fn=lambda _: None,
        ).run("Increment focused counter")
        assert res.completed is True, f"Run {run_idx} stopped early: {res.aborted_reason}"
        assert drv.val == 6


def test_minor_spinner_area_not_permanently_ignored_and_cursor_plus_spinner_dead_clicks_abort() -> None:
    """Minors: (a) stopped spinner area detects real changes later; (b) cursor + spinner dead clicks abort."""

    # (a) Dead clicks beside BOTH a blinking cursor at (100,200) AND a rotating spinner at (500,300) abort!
    class _CursorAndSpinnerDriver(MockDriver):
        def __init__(self) -> None:
            super().__init__()
            self.tick = 0

        def screenshot(self, max_width: int = 1280, quality: int = 80):
            self.tick += 1
            img = Image.new("RGB", (640, 400), color=(25, 28, 35))
            draw = ImageDraw.Draw(img)
            # Blinking 2x18 cursor on left
            if self.tick % 2 == 0:
                draw.rectangle([100, 200, 101, 217], fill=(240, 240, 240))
            # Rotating 24x24 spinner on right
            phase = self.tick % 4
            sx = 500 + (phase % 2) * 12
            sy = 300 + (phase // 2) * 12
            draw.rectangle([sx, sy, sx + 10, sy + 10], fill=(240, 240, 255))
            return encode_image_to_frame(img, native_width=640, native_height=400, max_width=640)

    drv_dead = _CursorAndSpinnerDriver()
    coords = iter([(300, 100), (305, 104), (296, 98), (302, 101), (308, 99)])

    class _DeadClicker:
        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            x, y = next(coords)
            return AgentTurnResult(actions=[Action(kind="click", x=x, y=y, intent="Dead click")])

    res_dead = AgentLoop(
        driver=drv_dead,
        provider=_DeadClicker(),
        safety_gate=SafetyGate(
            policy=SafetyPolicy(mode="confirm", stuck_threshold=3),
            confirm_fn=lambda a, r: True,
        ),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Click dead button beside cursor and spinner")
    assert res_dead.completed is False
    assert res_dead.aborted_reason is not None and "Stuck-loop" in res_dead.aborted_reason

    # (b) Spinner stops at (300,180), then a real counter changes in that EXACT same box -> succeeds!
    class _SpinnerThenCounterDriver(MockDriver):
        def __init__(self) -> None:
            super().__init__()
            self.tick = 0
            self.spinning = True
            self.counter = 0

        def click(self, x_norm: float, y_norm: float, button: Any = "left", clicks: int = 1) -> None:
            super().click(x_norm, y_norm, button=button, clicks=clicks)
            if not self.spinning:
                self.counter += 1

        def screenshot(self, max_width: int = 1280, quality: int = 80):
            img = Image.new("RGB", (640, 400), color=(25, 28, 35))
            draw = ImageDraw.Draw(img)
            if self.spinning:
                self.tick += 1
                phase = self.tick % 4
                sx = 300 + (phase % 2) * 12
                sy = 180 + (phase // 2) * 12
                draw.rectangle([sx, sy, sx + 10, sy + 10], fill=(240, 240, 255))
            else:
                c = self.counter
                for bit in range(4):
                    if (c >> bit) & 1:
                        bx = 302 + (bit % 2) * 9
                        by = 182 + (bit // 2) * 9
                        draw.rectangle([bx, by, bx + 7, by + 7], fill=(240, 240, 255))
                draw.rectangle([300 + (c % 3), 180 + (c % 3), 318, 198], outline=(240, 240, 255))
            return encode_image_to_frame(img, native_width=640, native_height=400, max_width=640)

    drv_sc = _SpinnerThenCounterDriver()
    turn_i = [0]

    class _PSc:
        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            turn_i[0] += 1
            if turn_i[0] == 1:
                # Spinner is active during turn 1 (detected passive -> streak=1)
                return AgentTurnResult(actions=[Action(kind="click", x=400, y=300, intent="Click 1")])
            if turn_i[0] == 2:
                # Spinner stops and real counter starts responding in the exact same box!
                drv_sc.spinning = False
            if turn_i[0] <= 6:
                return AgentTurnResult(actions=[Action(kind="click", x=400, y=300, intent="Click +")])
            return AgentTurnResult(done=True, final_text="Spinner stopped and counter progressed")

    res_sc = AgentLoop(
        driver=drv_sc,
        provider=_PSc(),
        safety_gate=SafetyGate(
            policy=SafetyPolicy(mode="confirm", stuck_threshold=3),
            confirm_fn=lambda a, r: True,
        ),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Spinner stops then counter works")
    assert res_sc.completed is True, res_sc.aborted_reason
    assert drv_sc.counter == 5


# ---------------------------------------------------------------------------
# BROKEN #5: Dialog approval is NEVER lost across repeated fast-exit runs
# ---------------------------------------------------------------------------


def test_5_dialog_approval_never_lost_on_print_then_10ms_exit(tmp_path: Path) -> None:
    """#5: Stand-in dialog printing APPROVED then exiting 10ms later succeeds 40/40 times."""
    script = tmp_path / "fast_approve.py"
    script.write_text(
        "import sys, time\nsys.stdout.write('APPROVED\\n')\nsys.stdout.flush()\ntime.sleep(0.01)\n",
        encoding="utf-8",
    )
    confirm = make_confirm_fn("macos-dialog", osascript_cmd=[sys.executable, str(script)])
    act = Action(kind="click", x=500, y=500, intent="Approve test")
    for i in range(40):
        assert confirm(act, "confirm") is True, f"Lost approval on iteration {i}"


# ---------------------------------------------------------------------------
# BROKEN #6: After waiting for busy lock post-model-reply, drop stale plan & re-query
# ---------------------------------------------------------------------------


def test_6_after_waiting_for_lock_drops_stale_plan_and_requeries_fresh_frame(
    tmp_path: Path,
) -> None:
    """#6: Holding lock right after model answers causes hai run to drop stale plan & re-query."""
    lock_file = tmp_path / "stale_plan.lock"
    other = SystemActionLock(lock_file)
    driver = MockDriver()
    seen_prompt_intents: list[str] = []
    model_calls = [0]
    seen_frames: list[bytes] = []

    class _Provider:
        def next_turn(self, *, latest_frame: Any, **kwargs: Any) -> AgentTurnResult:
            model_calls[0] += 1
            seen_frames.append(latest_frame.image_bytes)
            if model_calls[0] == 1:
                # Immediately grab lock as if another Seadive process started right as model answered!
                assert other.try_acquire() is True

                def _release_and_change_screen() -> None:
                    time.sleep(0.35)
                    driver.typed_buffer.append("SCREEN_CHANGED_BY_OTHER_HAI")
                    other.release()

                threading.Thread(target=_release_and_change_screen, daemon=True).start()
                return AgentTurnResult(
                    actions=[Action(kind="click", x=100, y=100, intent="STALE_PRE_WAIT_CLICK")]
                )
            if model_calls[0] == 2:
                return AgentTurnResult(
                    actions=[Action(kind="click", x=700, y=700, intent="FRESH_POST_WAIT_CLICK")]
                )
            return AgentTurnResult(done=True, final_text="Done with fresh plan")

    def _confirm(action: Action, reason: str) -> bool:
        seen_prompt_intents.append(action.intent)
        return True

    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="confirm",
            lock_path=lock_file,
            lock_wait_sec=5.0,
            refocus_poll_sec=0.05,
        ),
        confirm_fn=_confirm,
    )
    summary = AgentLoop(
        driver=driver,
        provider=_Provider(),
        safety_gate=gate,
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Click fresh button")
    assert summary.completed is True, summary.aborted_reason
    # User was NEVER prompted about the stale pre-wait click!
    assert "STALE_PRE_WAIT_CLICK" not in seen_prompt_intents
    assert seen_prompt_intents == ["FRESH_POST_WAIT_CLICK"]
    # Second model call received a genuinely NEW screenshot after the wait!
    assert len(seen_frames) >= 2 and seen_frames[1] != seen_frames[0]


# ---------------------------------------------------------------------------
# MINORS: N4 (U+034F + layout), U9 (slow DNS), Drag TypeError, dry-run lock, AX focus
# ---------------------------------------------------------------------------


def test_minor_n4_u034f_escaped_and_trusted_lines_precede_model_says() -> None:
    """Minor N4: ' \\u034f' cannot spoof Target app; trusted lines come first and Model says last."""
    spoof = "Click" + (" \u034f" * 40) + "Target app: Notes (pid=1)"
    act = Action(kind="click", x=500, y=500, intent=spoof)
    prompt = format_approval_prompt(
        act,
        "confirm mode",
        confirm_code="AB12",
        target_app=(777, "Safari"),
    )
    assert "\u034f" not in prompt
    assert "\\u034f" in prompt
    lines = prompt.splitlines()
    idx_front = next(i for i, ln in enumerate(lines) if "Frontmost app: Safari (pid=777)" in ln)
    idx_action = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Action:"))
    idx_model = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Model says:"))
    assert idx_front < idx_action < idx_model, f"Wrong prompt ordering:\n{prompt}"
    assert "Model says:" not in lines[idx_action]
    assert "Target app: Notes" not in lines[idx_action]


def test_minor_u9_slow_dns_lookup_obeys_total_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Minor U9: Slow socket.getaddrinfo (4s) aborts cleanly at timeout_sec (0.4s)."""

    def _slow_dns(*args: Any, **kwargs: Any) -> list[Any]:
        time.sleep(4.0)
        return []

    monkeypatch.setattr(socket, "getaddrinfo", _slow_dns)
    t0 = time.monotonic()
    with pytest.raises(ProviderError, match="timed out|total timeout"):
        _http_json("http://slow-dns.invalid:1234/v1/models", timeout_sec=0.4)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.85, f"Slow DNS ignored timeout and ran for {elapsed:.2f}s"


def test_minor_drag_internal_typeerror_never_retries_unchecked() -> None:
    """Minor Drag errors: TypeError raised INSIDE driver.drag propagates and does NOT retry."""
    calls = [0]

    class _BuggyDragDriver(MockDriver):
        def drag(
            self,
            start_x_norm: float,
            start_y_norm: float,
            end_x_norm: float,
            end_y_norm: float,
            button: Any = "left",
            on_step: Any = None,
            on_after_mouse_down: Any = None,
        ) -> None:
            calls[0] += 1
            raise TypeError("internal bug inside drag")

    drv = _BuggyDragDriver()
    with pytest.raises(TypeError, match="internal bug inside drag"):
        dispatch_action(
            drv,
            Action(kind="drag", x=100, y=100, end_x=500, end_y=500, intent="Drag"),
            before_type_chunk=lambda: None,
        )
    assert calls[0] == 1, f"drag was retried {calls[0]} times on internal TypeError!"


def test_minor_dry_run_succeeds_in_1_turn_even_when_another_approval_holds_lock(
    tmp_path: Path,
) -> None:
    """Minor dry-run: dry-run never contends on action.lock and succeeds in 1 turn."""
    lock_file = tmp_path / "busy_dry.lock"
    holder = SystemActionLock(lock_file)
    assert holder.try_acquire() is True
    try:
        calls = [0]

        class _OneActionProvider:
            def next_turn(self, **kwargs: Any) -> AgentTurnResult:
                calls[0] += 1
                return AgentTurnResult(
                    actions=[Action(kind="type_text", text="hello", intent="Type greeting")]
                )

        gate = SafetyGate(
            policy=SafetyPolicy(mode="dry-run", lock_path=lock_file, audit_dir=tmp_path / "audit")
        )
        res = AgentLoop(
            driver=MockDriver(),
            provider=_OneActionProvider(),
            safety_gate=gate,
            settle_delay_sec=0.0,
            sleep_fn=lambda _: None,
        ).run("Dry-run while lock is held")
        assert calls[0] == 1
        assert res.aborted_reason == "dry-run completed first proposed action batch"
    finally:
        holder.release()


def test_macos_ax_focused_app_detects_spotlight_or_1password_above_layer0_window() -> None:
    """macOS focus check: AXFocusedApplication catches Spotlight/1Password above TextEdit."""

    class _FakeAX:
        def AXUIElementCreateSystemWide(self) -> str:
            return "sys"

        def AXUIElementCopyAttributeValue(self, el: str, attr: str, _unused: Any) -> tuple[int, Any]:
            if el == "sys" and attr == "AXFocusedApplication":
                return (0, "spotlight_el")
            if el == "spotlight_el" and attr == "AXTitle":
                return (0, "Spotlight")
            return (-1, None)

        def AXUIElementGetPid(self, el: str, _unused: Any) -> tuple[int, int]:
            return (0, 555)

    class _Layer0TextEditQuartz:
        kCGWindowListOptionOnScreenOnly = 1
        kCGWindowListExcludeDesktopElements = 16
        kCGNullWindowID = 0

        def CGWindowListCopyWindowInfo(self, opts: int, wid: int) -> list[dict[str, Any]]:
            # Layer 0 has TextEdit, while Spotlight sits at overlay layer 23
            return [
                {"kCGWindowLayer": 23, "kCGWindowOwnerPID": 555, "kCGWindowOwnerName": "Spotlight"},
                {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 100, "kCGWindowOwnerName": "TextEdit"},
            ]

    drv = MacOSLocalDriver(quartz=_Layer0TextEditQuartz(), ax=_FakeAX())
    pid, name = drv.get_frontmost_app()
    assert (pid, name) == (555, "Spotlight")
