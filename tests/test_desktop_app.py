"""Unit and security tests for the Seadive native desktop application."""

from __future__ import annotations

import json
import os
import plistlib
import stat
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from hai.agent.loop import AgentTurnResult
from hai.cli import main as cli_main
from hai.desktop.bundle import BUNDLE_ID, build_macos_app_bundle
from hai.desktop.config import DesktopConfig, sanitize_base_url
from hai.desktop.controller import ApprovalBroker, DesktopController, DesktopWindowHooks
from hai.desktop.window import HUD_HEIGHT_COMPACT, DesktopJsBridge, chat_bar_height, load_ui_html
from hai.driver.base import Action
from hai.driver.mock import MockDriver
from hai.safety.gate import SafetyAbortError, SafetyGate, SafetyPolicy


class _ScriptedProvider:
    def __init__(self, turns: list[AgentTurnResult]) -> None:
        self._turns = list(turns)
        self.calls = 0

    def next_turn(self, **kwargs: Any) -> AgentTurnResult:
        self.calls += 1
        if self._turns:
            return self._turns.pop(0)
        return AgentTurnResult(done=True, final_text="All done.")


def test_desktop_config_permissions_credential_stripping_and_validation(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg" / "desktop.json"
    cfg = DesktopConfig.from_dict(
        {
            "base_url": "http://user:SuperSecretPass@192.168.1.50:1234/v1/",
            "mode": "confirm",
            "max_steps": 15,
            "collapse_to_hud": True,
        },
        strict_url=True,
    )
    saved = cfg.save(cfg_path)
    assert saved == cfg_path
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(cfg_path.parent.stat().st_mode) == 0o700

    raw_text = cfg_path.read_text(encoding="utf-8")
    assert "SuperSecretPass" not in raw_text
    assert "http://192.168.1.50:1234/v1" in raw_text

    loaded = DesktopConfig.load(cfg_path)
    assert loaded.base_url == "http://192.168.1.50:1234/v1"
    assert loaded.max_steps == 15

    with pytest.raises(ValueError):
        sanitize_base_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        sanitize_base_url("javascript:alert(1)")

    # Symlinked config must be refused on save
    target = tmp_path / "victim.json"
    target.write_text("safe", encoding="utf-8")
    sym = tmp_path / "sym.json"
    sym.symlink_to(target)
    with pytest.raises(SafetyAbortError):
        cfg.save(sym)
    assert target.read_text(encoding="utf-8") == "safe"


def test_desktop_session_api_key_never_persisted_to_disk(tmp_path: Path) -> None:
    cfg_path = tmp_path / "desktop.json"
    ctrl = DesktopController(config_path=cfg_path, sessions_dir=tmp_path / "sessions")
    res = ctrl.save_config(
        {
            "base_url": "http://192.168.1.50:1234/v1",
            "api_key": "tok_ephemeral_secret_999",
        }
    )
    assert res["ok"] is True
    assert res["has_session_api_key"] is True
    on_disk = cfg_path.read_text(encoding="utf-8")
    assert "tok_ephemeral_secret_999" not in on_disk
    assert "api_key" not in json.loads(on_disk)


def test_protected_pids_block_self_targeting_for_keyboard_and_mouse_even_in_auto(tmp_path: Path) -> None:
    hai_pid = 424242
    driver = MockDriver(frontmost_app=(100, "TextEdit"))
    # Pointer lands on Seadive's own HUD window!
    driver.app_at_point_fn = lambda x, y: (hai_pid, "Seadive") if x > 500 else (100, "TextEdit")

    for mode in ("confirm", "supervised-auto"):
        gate = SafetyGate(
            policy=SafetyPolicy(
                mode=mode,
                audit_dir=tmp_path / f"audit_{mode}",
                protected_pids=frozenset({hai_pid}),
            ),
            confirm_fn=lambda _a, _r: True,
        )
        gate.start_session()

        # Click on Seadive's own HUD must be refused immediately without prompting
        d_click = gate.evaluate(
            Action(kind="click", x=800, y=50, intent="Click Approve button"),
            driver=driver,
        )
        assert d_click.allowed is False
        assert "protected PID" in d_click.reason

        # Drag starting in TextEdit and dropping onto Seadive's HUD must be refused
        d_drag = gate.evaluate(
            Action(kind="drag", x=200, y=200, end_x=800, end_y=50, intent="Drag to HUD"),
            driver=driver,
        )
        assert d_drag.allowed is False
        assert "protected PID" in d_drag.reason

        # Scroll over Seadive's HUD must be refused
        d_scroll = gate.evaluate(
            Action(kind="scroll", x=800, y=50, direction="down", magnitude=100, intent="Scroll HUD"),
            driver=driver,
        )
        assert d_scroll.allowed is False
        assert "protected PID" in d_scroll.reason

        # Typing while Seadive is frontmost must be refused
        driver.frontmost_app = (hai_pid, "Seadive")
        d_type = gate.evaluate(
            Action(kind="type_text", text="evil", intent="Type into Seadive"),
            driver=driver,
        )
        assert d_type.allowed is False
        assert "protected PID" in d_type.reason
        driver.frontmost_app = (100, "TextEdit")


def test_desktop_confirm_flow_token_binding_focus_yield_hud_and_redaction(tmp_path: Path) -> None:
    hud_events: list[tuple[bool, bool]] = []
    yield_events: list[int | None] = []
    seen_approvals: list[dict[str, Any]] = []
    approval_ready = threading.Event()

    def _on_state(state: dict[str, Any]) -> None:
        pending = state.get("pending_approval")
        if pending is not None and not approval_ready.is_set():
            seen_approvals.append(pending)
            approval_ready.set()

    driver = MockDriver(frontmost_app=(303, "TextEdit"))
    provider = _ScriptedProvider(
        [
            AgentTurnResult(
                actions=[
                    Action(
                        kind="type_text",
                        text="hello from Seadive",
                        press_enter=False,
                        intent="Type greeting into TextEdit",
                    )
                ],
                done=False,
            ),
            AgentTurnResult(done=True, final_text="Typed greeting cleanly."),
        ]
    )

    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        window_hooks=DesktopWindowHooks(
            on_state_change=_on_state,
            on_set_hud_mode=lambda c, a: hud_events.append((c, a)),
            on_yield_focus=lambda pid: yield_events.append(pid),
        ),
        driver_factory=lambda _name, _disp: driver,
        provider_factory=lambda _cfg, _key: provider,
        protected_pids=frozenset({999001}),
        startup_focus_wait_sec=1.0,
        refocus_wait_sec=0.5,
    )

    res = ctrl.start_run(
        {
            "goal": "Type hello from Seadive in TextEdit",
            "mode": "confirm",
            "driver": "mock",
            "collapse_to_hud": True,
        }
    )
    assert res["ok"] is True
    assert approval_ready.wait(timeout=5.0), "Approval prompt never appeared"

    pending = seen_approvals[0]
    assert pending["action_kind"] == "type_text"
    assert pending["full_text"] == "hello from Seadive"
    assert pending["target_app"] == {"pid": 303, "name": "TextEdit"}
    assert pending["model_intent"] == "Type greeting into TextEdit"
    assert str(pending["annotated_image"]).startswith("data:image/jpeg;base64,")

    # Wrong token must NEVER approve
    bad_res = ctrl.resolve_approval("wrong-token", True)
    assert bad_res["ok"] is False

    # Right token approves, yields focus to TextEdit (pid=303), and completes cleanly
    ok_res = ctrl.resolve_approval(pending["approval_id"], True)
    assert ok_res["ok"] is True
    assert ctrl.wait_for_worker(timeout_sec=5.0) is True

    # Focus was yielded to TextEdit PID=303 on approval
    assert 303 in yield_events
    # HUD collapsed during run and restored on finish
    assert (True, False) in hud_events
    assert (True, True) in hud_events
    assert hud_events[-1] == (False, False)

    # MockDriver received exact text
    assert "".join(driver.typed_buffer) == "hello from Seadive"

    # State timeline & audit.jsonl must NEVER contain raw typed text
    final_state = ctrl.get_state()
    assert final_state["running"] is False
    assert final_state["pending_approval"] is None
    assert final_state["last_result"]["completed"] is True
    assert len(final_state["timeline"]) == 1
    assert "hello from Seadive" not in json.dumps(final_state["timeline"])
    assert "<redacted, len=18>" in final_state["timeline"][0]["summary"]

    audit_log = Path(final_state["audit_dir"]) / "audit.jsonl"
    assert audit_log.exists()
    assert "hello from Seadive" not in audit_log.read_text(encoding="utf-8")


def test_desktop_emergency_stop_unblocks_approval_and_releases_inputs(tmp_path: Path) -> None:
    approval_ready = threading.Event()
    released = threading.Event()

    class _TrackingDriver(MockDriver):
        def release_all(self) -> None:
            released.set()
            super().release_all()

    driver = _TrackingDriver(frontmost_app=(303, "TextEdit"))
    provider = _ScriptedProvider(
        [
            AgentTurnResult(
                actions=[Action(kind="type_text", text="should never type", intent="Test")],
                done=False,
            )
        ]
    )

    def _on_state(state: dict[str, Any]) -> None:
        if state.get("pending_approval") is not None:
            approval_ready.set()

    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        window_hooks=DesktopWindowHooks(on_state_change=_on_state),
        driver_factory=lambda _name, _disp: driver,
        provider_factory=lambda _cfg, _key: provider,
        protected_pids=frozenset({999001}),
    )

    res = ctrl.start_run({"goal": "Stop test", "mode": "confirm", "driver": "mock"})
    assert res["ok"] is True
    assert approval_ready.wait(timeout=5.0)

    stop_res = ctrl.stop_run()
    assert stop_res["ok"] is True
    assert stop_res["was_running"] is True
    assert ctrl.wait_for_worker(timeout_sec=5.0) is True
    assert released.is_set()
    assert driver.typed_buffer == []
    assert ctrl.get_state()["pending_approval"] is None


def test_approval_broker_rejects_overlapping_requests() -> None:
    broker = ApprovalBroker(timeout_sec=5.0)
    entered = threading.Event()
    first_result: list[bool] = []

    def _first() -> None:
        entered.set()
        first_result.append(broker.request_approval(Action(kind="click", x=100, y=100), "first"))

    t = threading.Thread(target=_first)
    t.start()
    deadline = time.monotonic() + 2.0
    while broker.get_pending_payload() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert broker.get_pending_payload() is not None

    # Second concurrent request must be refused immediately
    second_ok = broker.request_approval(Action(kind="type_text", text="evil"), "second")
    assert second_ok is False

    broker.cancel_all()
    t.join(timeout=2.0)
    assert first_result == [False]


def test_demo_dry_run_and_privacy_pane_allowlist(tmp_path: Path) -> None:
    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        driver_factory=lambda _n, _d: MockDriver(),
        list_models_fn=lambda url, **kw: ["qwen2.5-vl-7b"],
    )

    conn = ctrl.test_connection("http://192.168.1.50:1234/v1")
    assert conn["ok"] is True
    assert conn["models"] == ["qwen2.5-vl-7b"]

    demo = ctrl.run_demo_dry_run()
    assert demo["ok"] is True
    st = demo["state"]
    assert len(st["timeline"]) == 2
    assert all(item["status"] == "dry-run" for item in st["timeline"])
    assert str(st["latest_image"]).startswith("data:image/jpeg;base64,")

    # Arbitrary privacy pane must be rejected
    bad_pane = ctrl.open_privacy_settings("file:///etc/passwd")
    assert bad_pane["ok"] is False


def test_macos_app_bundle_builder_and_cli_install_app(tmp_path: Path) -> None:
    # Include a space in destination path to test safe shlex quoting
    dest_dir = tmp_path / "My Apps"
    cfg_path = tmp_path / "desktop.json"

    rc = cli_main(
        [
            "install-app",
            "--dest",
            str(dest_dir),
            "--base-url",
            "http://192.168.1.50:1234/v1",
            "--config",
            str(cfg_path),
        ]
    )
    assert rc == 0

    bundle = dest_dir / "Seadive.app"
    plist_path = bundle / "Contents" / "Info.plist"
    launcher = bundle / "Contents" / "MacOS" / "Seadive"
    icon_png = bundle / "Contents" / "Resources" / "AppIcon.png"

    assert plist_path.is_file()
    assert launcher.is_file()
    assert icon_png.is_file()
    assert os.access(launcher, os.X_OK)

    plist = plistlib.loads(plist_path.read_bytes())
    assert plist["CFBundleIdentifier"] == BUNDLE_ID
    assert plist["CFBundleExecutable"] == "Seadive"
    assert plist["NSHighResolutionCapable"] is True
    assert "NSScreenCaptureUsageDescription" in plist
    assert "NSMicrophoneUsageDescription" in plist
    assert "NSSpeechRecognitionUsageDescription" in plist

    script_text = launcher.read_text(encoding="utf-8")
    assert "-m hai.desktop" in script_text
    assert "umask 077" in script_text

    with Image.open(icon_png) as img:
        assert img.size == (1024, 1024)

    assert DesktopConfig.load(cfg_path).base_url == "http://192.168.1.50:1234/v1"

    # Symlinked venv python must NOT be dereferenced to base interpreter
    base_py = tmp_path / "base_python3"
    base_py.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_py = tmp_path / "fake_venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.symlink_to(base_py)
    venv_bundle = build_macos_app_bundle(tmp_path / "VenvHAI.app", python_executable=venv_py)
    venv_launcher = (venv_bundle / "Contents" / "MacOS" / "Seadive").read_text(encoding="utf-8")
    assert str(venv_py) in venv_launcher
    assert str(base_py) not in venv_launcher

    # Symlink destination must be refused
    sym_bundle = tmp_path / "Link.app"
    sym_bundle.symlink_to(bundle)
    with pytest.raises(SafetyAbortError):
        build_macos_app_bundle(sym_bundle)


def test_ui_bundle_is_offline_and_xss_safe_and_bridge_allowlisted(tmp_path: Path) -> None:
    html = load_ui_html()
    assert "/*__HAI_STYLES__*/" not in html
    assert "/*__HAI_SCRIPT__*/" not in html
    assert "https://" not in html
    assert "http://" not in html or "placeholder=\"http://192.168.1.50:1234/v1\"" in html
    assert "innerHTML" not in html
    assert "btn-hud-mic" in html
    assert "btn-hud-erase" in html
    assert "hud-speed-select" in html

    ctrl = DesktopController(config_path=tmp_path / "desktop.json", sessions_dir=tmp_path / "sessions")
    bridge = DesktopJsBridge(ctrl)
    public_methods = sorted(m for m in dir(bridge) if not m.startswith("_"))
    assert public_methods == [
        "check_environment",
        "clear_chat",
        "drag_window",
        "fit_chat",
        "get_bootstrap",
        "get_ready",
        "get_state",
        "minimize_bar",
        "open_audit_folder",
        "open_crash_report",
        "open_key_page",
        "open_privacy_settings",
        "open_update",
        "quit_app",
        "reopen_app",
        "resolve_approval",
        "run_demo_dry_run",
        "run_setup_step",
        "save_config",
        "setup_status",
        "start_run",
        "steer_run",
        "stop_run",
        "stop_voice",
        "submit_command",
        "test_connection",
        "toggle_hud",
        "toggle_voice",
    ]


def test_super_access_skips_all_approvals_while_keeping_kill_switch_self_guard_and_redaction(
    tmp_path: Path,
) -> None:
    hai_pid = 888888
    confirm_calls = 0

    def _never_called(_action: Action, _reason: str) -> bool:
        nonlocal confirm_calls
        confirm_calls += 1
        return False

    driver = MockDriver(frontmost_app=(100, "TextEdit"))
    driver.app_at_point_fn = lambda x, y: (hai_pid, "Seadive") if x > 900 else (100, "TextEdit")
    audit_dir = tmp_path / "super_audit"

    gate = SafetyGate(
        policy=SafetyPolicy(
            mode="super-access",
            audit_dir=audit_dir,
            protected_pids=frozenset({hai_pid}),
            enable_failsafe_corner=True,
        ),
        confirm_fn=_never_called,
    )
    gate.start_session()

    for act in (
        Action(kind="click", x=200, y=200, intent="Click button"),
        Action(kind="drag", x=200, y=200, end_x=500, end_y=300, intent="Drag item"),
        Action(kind="scroll", x=300, y=300, direction="down", magnitude=120, intent="Scroll"),
        Action(kind="type_text", text="rm -rf /tmp/test_super_secret", press_enter=True, intent=""),
        Action(kind="hotkey", keys=["cmd", "q"], intent="Quit app"),
    ):
        d = gate.evaluate(act, driver=driver)
        assert d.allowed is True, f"super-access unexpectedly blocked {act.kind}: {d.reason}"
        assert d.dry_run is False

    # Works cleanly even when AX frontmost app is None (e.g., macOS Spotlight overlay)
    driver.frontmost_app = (None, None)
    d_spot = gate.evaluate(Action(kind="type_text", text="Calculator", press_enter=True), driver=driver)
    assert d_spot.allowed is True
    assert confirm_calls == 0

    # Still blocks targeting Seadive's own desktop HUD PID
    driver.frontmost_app = (100, "TextEdit")
    d_self = gate.evaluate(Action(kind="click", x=950, y=50, intent="Click Seadive HUD"), driver=driver)
    assert d_self.allowed is False
    assert "protected PID" in d_self.reason

    # Still disables separate key_down / mouse_down
    assert gate.evaluate(Action(kind="key_down", key="cmd"), driver=driver).allowed is False
    assert gate.evaluate(Action(kind="mouse_down", x=200, y=200), driver=driver).allowed is False

    # Still writes redacted 0600 audit log (typed text never written to disk)
    audit_log = audit_dir / "audit.jsonl"
    assert audit_log.exists()
    assert "test_super_secret" not in audit_log.read_text(encoding="utf-8")

    # Still enforces top-left (0, 0) emergency kill switch
    driver.cursor_pos = (0.0, 0.0)
    with pytest.raises(SafetyAbortError):
        gate.evaluate(Action(kind="click", x=200, y=200), driver=driver)


def test_desktop_controller_super_access_runs_without_approval_dialog(tmp_path: Path) -> None:
    from hai.cli import build_parser

    seen_approvals: list[dict[str, Any]] = []

    def _on_state(state: dict[str, Any]) -> None:
        if state.get("pending_approval") is not None:
            seen_approvals.append(state["pending_approval"])

    driver = MockDriver(frontmost_app=(303, "TextEdit"))
    provider = _ScriptedProvider(
        [
            AgentTurnResult(
                actions=[
                    Action(kind="click", x=300, y=250, intent="Focus editor"),
                    Action(kind="type_text", text="hello super-access", press_enter=False, intent="Type"),
                ],
                done=False,
            ),
            AgentTurnResult(done=True, final_text="Done with zero approvals."),
        ]
    )

    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        window_hooks=DesktopWindowHooks(on_state_change=_on_state),
        driver_factory=lambda _n, _d: driver,
        provider_factory=lambda _cfg, _key: provider,
        protected_pids=frozenset({999001}),
    )

    res = ctrl.start_run(
        {
            "goal": "Click and type without approvals",
            "mode": "super-access",
            "driver": "mock",
            "collapse_to_hud": True,
        }
    )
    assert res["ok"] is True
    assert ctrl.wait_for_worker(timeout_sec=5.0) is True
    assert seen_approvals == []
    assert "".join(driver.typed_buffer) == "hello super-access"

    st = ctrl.get_state()
    assert st["last_result"]["completed"] is True
    assert len(st["timeline"]) == 2
    assert all(item["status"] == "executed" for item in st["timeline"])
    assert "hello super-access" not in json.dumps(st["timeline"])

    # CLI parser accepts super-access while keeping safe defaults
    parser = build_parser(platform="darwin")
    assert parser.parse_args(["run", "goal", "--mode", "super-access"]).mode == "super-access"
    assert parser.parse_args(["run", "goal"]).mode == "confirm"
    assert parser.parse_args(["mcp", "--mode", "super-access"]).mode == "super-access"
    assert parser.parse_args(["mcp"]).mode == "dry-run"
    assert parser.parse_args(["app", "--mode", "super-access"]).mode == "super-access"
    assert "mode-super-access" in load_ui_html()


def test_mini_hud_chat_pins_hud_records_messages_and_clears(tmp_path: Path) -> None:
    hud_events: list[tuple[bool, bool]] = []
    yield_calls: list[int | None] = []
    driver = MockDriver(frontmost_app=(303, "TextEdit"))
    provider = _ScriptedProvider(
        [
            AgentTurnResult(
                actions=[Action(kind="type_text", text="mini secret 42", press_enter=False, intent="Type")],
                done=False,
            ),
            AgentTurnResult(done=True, final_text="Finished task from mini chat."),
        ]
    )

    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        window_hooks=DesktopWindowHooks(
            on_set_hud_mode=lambda c, a: hud_events.append((c, a)),
            on_yield_focus=lambda pid: yield_calls.append(pid),
        ),
        driver_factory=lambda _n, _d: driver,
        provider_factory=lambda _cfg, _key: provider,
        protected_pids=frozenset({999001}),
    )

    # Start a run directly from mini HUD chat in super-access mode
    res = ctrl.start_run(
        {
            "goal": "Type a note from mini mode",
            "mode": "super-access",
            "driver": "mock",
            "from_hud": True,
        }
    )
    assert res["ok"] is True
    assert ctrl.wait_for_worker(timeout_sec=5.0) is True

    # Must stay collapsed/pinned in mini HUD after finishing (does NOT pop full window back up)
    st = ctrl.get_state()
    assert st["hud_collapsed"] is True
    assert st["hud_pinned"] is True
    assert hud_events[-1] == (True, False)
    assert None in yield_calls

    # Chat transcript has user prompt + assistant reply and never leaks raw typed text
    msgs = st["chat_messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["text"] == "Type a note from mini mode"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["text"] == "Finished task from mini chat."
    assert "mini secret 42" not in json.dumps(msgs)

    # Clear chat works cleanly
    assert ctrl.clear_chat()["ok"] is True
    assert ctrl.get_state()["chat_messages"] == []

    # Expanding unpins mini HUD back to full window
    ctrl.toggle_hud(False)
    assert ctrl.get_state()["hud_collapsed"] is False
    assert ctrl.get_state()["hud_pinned"] is False
    assert "hud-chat-input" in load_ui_html()
    assert "hud-mode-select" in load_ui_html()


def test_global_hotkey_matcher_summon_and_double_esc() -> None:
    from hai.desktop.hotkeys import (
        KEYCODE_ESCAPE,
        KEYCODE_SPACE,
        MOD_ALT,
        MOD_CMD,
        MOD_CTRL,
        MOD_SHIFT,
        GlobalHotkeyMatcher,
    )

    now = [10.0]
    matcher = GlobalHotkeyMatcher(
        summon_hotkey="cmd+shift+space",
        double_esc_window_sec=0.8,
        clock_fn=lambda: now[0],
    )

    # Exact Cmd+Shift+Space matches summon; plain Space or Cmd+Space does not
    assert matcher.handle_key_down(KEYCODE_SPACE, 0) is None
    assert matcher.handle_key_down(KEYCODE_SPACE, MOD_CMD) is None
    assert matcher.handle_key_down(KEYCODE_SPACE, MOD_CMD | MOD_SHIFT) == "summon"

    # Switching hotkey preset works live
    matcher.set_summon_hotkey("opt+space")
    assert matcher.handle_key_down(KEYCODE_SPACE, MOD_ALT) == "summon"
    matcher.set_summon_hotkey("ctrl+space")
    assert matcher.handle_key_down(KEYCODE_SPACE, MOD_CTRL) == "summon"

    # Double-tap Esc within 0.8s fires double_esc
    assert matcher.handle_key_down(KEYCODE_ESCAPE, 0) is None
    now[0] += 0.35
    assert matcher.handle_key_down(KEYCODE_ESCAPE, 0) == "double_esc"

    # Slow Esc taps (>0.8s) or modified Esc must NOT fire
    now[0] += 1.0
    assert matcher.handle_key_down(KEYCODE_ESCAPE, 0) is None
    now[0] += 1.2
    assert matcher.handle_key_down(KEYCODE_ESCAPE, 0) is None
    assert matcher.handle_key_down(KEYCODE_ESCAPE, MOD_CMD) is None


def test_voice_stop_commands_and_local_tts_speaker() -> None:
    from hai.desktop.voice import MacOSVoiceSpeaker, is_voice_stop_command

    assert is_voice_stop_command("Stop!") is True
    assert is_voice_stop_command("  stop hai  ") is True
    assert is_voice_stop_command("Cancel") is True
    assert is_voice_stop_command("abort") is True
    assert is_voice_stop_command("stop at the second link and click it") is False

    calls: list[list[str]] = []
    terminated: list[bool] = []

    class _FakeProc:
        def terminate(self) -> None:
            terminated.append(True)

    speaker = MacOSVoiceSpeaker(
        enabled=True,
        say_path="/usr/bin/say",
        popen_fn=lambda cmd, **kw: (calls.append(list(cmd)) or _FakeProc()),
    )
    assert speaker.speak("Done\x1b[31m!\nNext") is True
    assert calls[0][0] == "/usr/bin/say"
    assert "\x1b" not in calls[0][-1]
    assert "\n" not in calls[0][-1]

    # Speaking again interrupts previous utterance
    assert speaker.speak("Second") is True
    assert len(terminated) == 1

    # Disabled speaker stays silent
    speaker.set_enabled(False)
    assert speaker.speak("Muted") is False
    assert len(calls) == 2


def test_live_mid_run_steering_preempts_stale_plan_and_updates_next_turn(tmp_path: Path) -> None:
    turn1_entered = threading.Event()
    turn1_release = threading.Event()
    seen_goals: list[str] = []

    class _BlockingSteerProvider:
        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            seen_goals.append(str(kwargs["goal"]))
            if len(seen_goals) == 1:
                turn1_entered.set()
                turn1_release.wait(timeout=5.0)
                # Stale action that must be skipped because steering arrived during think!
                return AgentTurnResult(
                    actions=[Action(kind="type_text", text="WRONG_STALE_TEXT", intent="Old plan")],
                    done=False,
                )
            return AgentTurnResult(
                actions=[Action(kind="type_text", text="RIGHT_STEERED_TEXT", intent="Steered plan")],
                done=False,
            ) if len(seen_goals) == 2 else AgentTurnResult(done=True, final_text="Steered successfully.")

    driver = MockDriver(frontmost_app=(303, "TextEdit"))
    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        driver_factory=lambda _n, _d: driver,
        provider_factory=lambda _cfg, _key: _BlockingSteerProvider(),
        protected_pids=frozenset({999001}),
    )

    res = ctrl.submit_command("Type the first draft", from_hud=True, mode="super-access")
    assert res["ok"] is True
    assert turn1_entered.wait(timeout=5.0)

    # Steer live while Turn 1 is still thinking!
    steer_res = ctrl.submit_command("Actually type RIGHT_STEERED_TEXT instead", from_hud=True)
    assert steer_res["ok"] is True
    assert steer_res.get("steered") is True
    turn1_release.set()

    assert ctrl.wait_for_worker(timeout_sec=5.0) is True
    assert "".join(driver.typed_buffer) == "RIGHT_STEERED_TEXT"
    assert "WRONG_STALE_TEXT" not in "".join(driver.typed_buffer)
    assert any("LIVE USER STEERING UPDATES" in g and "RIGHT_STEERED_TEXT" in g for g in seen_goals[1:])


def test_mouse_takeover_drops_the_old_plan_and_continues(tmp_path: Path) -> None:
    driver = MockDriver(frontmost_app=(303, "TextEdit"), cursor_pos=(500.0, 500.0))
    turns_seen = [0]

    class _TakeoverProvider:
        def next_turn(self, **kwargs: Any) -> AgentTurnResult:
            turns_seen[0] += 1
            if turns_seen[0] == 1:
                # Seadive clicks far away (200, 200) -> Seadive's own move must NOT trigger takeover
                return AgentTurnResult(
                    actions=[Action(kind="click", x=200, y=200, intent="Click button")],
                    done=False,
                )
            if turns_seen[0] == 3:
                return AgentTurnResult(done=True, final_text="ok")
            return AgentTurnResult(
                actions=[
                    Action(kind="click", x=300, y=300, intent="Click field"),
                    Action(kind="type_text", text="MUST_NOT_RUN", intent="After human move"),
                ],
                done=False,
            )

    take_screenshot = driver.screenshot
    grabbed: list[bool] = []

    def _screenshot(*args: Any, **kwargs: Any) -> Any:
        # Human grabs the mouse right after Seadive's second click, before it can type.
        if turns_seen[0] == 2 and not grabbed:
            grabbed.append(True)
            driver.cursor_pos = (driver.cursor_pos[0] + 200.0, driver.cursor_pos[1] + 100.0)
        return take_screenshot(*args, **kwargs)

    driver.screenshot = _screenshot  # type: ignore[method-assign]
    spoken: list[str] = []

    class _FakeSpeaker:
        def set_enabled(self, _v: bool) -> None:
            pass

        def stop(self) -> None:
            pass

        def speak(self, text: str) -> bool:
            spoken.append(text)
            return True

    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        driver_factory=lambda _n, _d: driver,
        provider_factory=lambda _cfg, _key: _TakeoverProvider(),
        voice_speaker=_FakeSpeaker(),  # type: ignore[arg-type]
        protected_pids=frozenset({999001}),
    )
    ctrl.save_config({"mouse_takeover_stop": True, "action_speed": "fast", "mode": "super-access"})
    res = ctrl.start_run({"goal": "Click then type", "driver": "mock", "mode": "super-access"})
    assert res["ok"] is True
    assert ctrl.wait_for_worker(timeout_sec=5.0) is True

    # The user stepped in before the typing, so it is dropped and the model looks again.
    assert turns_seen[0] == 3
    assert driver.typed_buffer == []
    st = ctrl.get_state()
    assert st["last_result"]["completed"] is True
    assert not any("moved the mouse" in s for s in spoken)


def test_voice_recognizer_integration_streams_partial_and_submits_or_stops(tmp_path: Path) -> None:
    class _FakeRecognizer:
        def __init__(self) -> None:
            self.is_listening = False
            self.cbs: dict[str, Any] = {}

        @staticmethod
        def is_available() -> tuple[bool, str]:
            return (True, "Mock Speech Ready")

        def start_listening(self, **cbs: Any) -> tuple[bool, str]:
            self.is_listening = True
            self.cbs = cbs
            if cbs.get("on_state"):
                cbs["on_state"](True)
            return (True, "Listening...")

        def stop_listening(self, *, commit: bool = True) -> str:
            self.is_listening = False
            if self.cbs.get("on_state"):
                self.cbs["on_state"](False)
            return ""

    rec = _FakeRecognizer()
    driver = MockDriver(frontmost_app=(303, "TextEdit"))
    provider = _ScriptedProvider([AgentTurnResult(done=True, final_text="Voice command handled.")])

    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        driver_factory=lambda _n, _d: driver,
        provider_factory=lambda _cfg, _key: provider,
        speech_recognizer=rec,  # type: ignore[arg-type]
        protected_pids=frozenset({999001}),
        initial_hud_collapsed=True,
    )
    ctrl.save_config({"driver": "mock", "mode": "super-access"})

    # Toggle mic on -> streams partial transcript -> final transcript starts run!
    res = ctrl.toggle_voice()
    assert res["ok"] is True
    assert ctrl.get_state()["voice_listening"] is True
    rec.cbs["on_partial"]("open notes")
    assert ctrl.get_state()["voice_partial"] == "open notes"

    rec.cbs["on_final"]("open notes and summarize")
    assert ctrl.wait_for_worker(timeout_sec=5.0) is True
    st = ctrl.get_state()
    assert st["last_result"]["completed"] is True
    assert st["chat_messages"][0]["text"] == "open notes and summarize"
    assert st["chat_messages"][1]["text"] == "Voice command handled."

    # Skydive config defaults
    defaults = DesktopConfig.default()
    assert defaults.start_in_pill is True
    assert defaults.action_speed == "balanced"
    assert defaults.voice_replies is True
    assert defaults.mouse_takeover_stop is True
    assert defaults.summon_hotkey == "cmd+shift+space"


class _Mic:
    def __init__(self) -> None:
        self.is_listening, self.cbs, self.opened = False, {}, 0

    @staticmethod
    def is_available() -> tuple[bool, str]:
        return (True, "ready")

    def start_listening(self, **cbs: Any) -> tuple[bool, str]:
        self.is_listening, self.cbs = True, cbs
        self.opened += 1
        return (True, "Listening...")

    def stop_listening(self, *, commit: bool = True) -> str:
        self.is_listening = False
        return ""

    def say(self, text: str) -> None:
        self.is_listening = False  # As the real one: it closes before it hands over the text.
        self.cbs["on_final"](text)


class _Voice:
    def __init__(self) -> None:
        self.said: list[str] = []
        self.quiet = threading.Event()

    def set_enabled(self, _on: bool) -> None: ...

    def stop(self) -> None: ...

    def speak(self, text: str) -> bool:
        self.said.append(text)
        return True

    def wait_until_quiet(self, timeout_sec: float = 30.0) -> bool:
        return self.quiet.wait(5)


def _voice_controller(tmp_path: Path) -> tuple[DesktopController, _Mic, _Voice]:
    mic, voice = _Mic(), _Voice()
    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        driver_factory=lambda _n, _d: MockDriver(frontmost_app=(303, "TextEdit")),
        provider_factory=lambda _cfg, _key: _ScriptedProvider([AgentTurnResult(done=True, final_text="Handled.")]),
        speech_recognizer=mic,  # type: ignore[arg-type]
        voice_speaker=voice,  # type: ignore[arg-type]
        protected_pids=frozenset({999001}),
        initial_hud_collapsed=True,
    )
    ctrl.save_config({"driver": "mock", "mode": "super-access"})
    return ctrl, mic, voice


def _opens(mic: _Mic, times: int, within: float = 3.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end and mic.opened < times:
        time.sleep(0.02)
    return mic.opened >= times


def test_the_microphone_opens_again_after_a_spoken_task(tmp_path: Path) -> None:
    ctrl, mic, voice = _voice_controller(tmp_path)
    ctrl.toggle_voice()
    mic.say("open notes")
    assert ctrl.wait_for_worker(timeout_sec=5.0)
    assert voice.said == ["Handled."]
    assert not _opens(mic, 2, within=0.6)  # Not while Seadive still speaks: it would hear itself.
    voice.quiet.set()
    assert _opens(mic, 2) and mic.is_listening


def test_the_microphone_stays_closed_after_a_typed_task(tmp_path: Path) -> None:
    ctrl, mic, voice = _voice_controller(tmp_path)
    voice.quiet.set()
    assert ctrl.submit_command("open notes")["ok"]
    assert ctrl.wait_for_worker(timeout_sec=5.0)
    assert not _opens(mic, 1, within=0.8)


@pytest.mark.parametrize(("typing", "stop", "focused"), [(False, False, True), (True, False, False), (False, True, False)])
def test_the_bar_is_ready_for_the_next_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typing: bool, stop: bool, focused: bool) -> None:
    monkeypatch.setattr("hai.desktop.controller.READY_WAIT_SEC", 0.3)
    ctrl, _mic, voice = _voice_controller(tmp_path)
    voice.quiet.set()
    ready, idle = threading.Event(), [0.0 if typing or stop else 60.0]
    ctrl.window_hooks.on_ready = ready.set
    ctrl.window_hooks.seconds_since_user_input = lambda: idle[0]
    assert ctrl.start_run({"goal": "open notes", "from_hud": True})["ok"]
    assert ctrl.wait_for_worker(timeout_sec=5.0)
    if stop:
        ctrl.stop_run()
        idle[0] = 60.0
    assert ready.wait(0.8) is focused


def test_the_microphone_stays_closed_if_the_user_stops_hai_while_it_speaks(tmp_path: Path) -> None:
    ctrl, mic, voice = _voice_controller(tmp_path)
    ctrl.toggle_voice()
    mic.say("open notes")
    assert ctrl.wait_for_worker(timeout_sec=5.0)
    ctrl.stop_run()
    voice.quiet.set()
    assert not _opens(mic, 2, within=0.8)


@pytest.mark.parametrize(
    ("content", "expected"),
    [(80.2, HUD_HEIGHT_COMPACT + 81), (5000, 700), (0, None), (-3, None), (float("nan"), None), ("80", None), (True, None), (None, None)],
)
def test_the_bar_is_as_high_as_its_chat(content: object, expected: int | None) -> None:
    assert chat_bar_height(content, 1000) == expected


def test_replies_keep_their_lines_but_no_other_control_characters(tmp_path: Path) -> None:
    ctrl = DesktopController(config_path=tmp_path / "desktop.json", sessions_dir=tmp_path / "sessions")
    ctrl._append_chat("assistant", "one\ntwo\x1b[2J")
    text = ctrl.get_state()["chat_messages"][-1]["text"]
    assert text.startswith("one\ntwo") and "\x1b" not in text
