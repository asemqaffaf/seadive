"""Command-line interface for Seadive computer-use diagnostics, dry-run, agent loop, and MCP."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from hai.agent.loop import (
    AgentLoop,
    AgentProvider,
    ProviderError,
    SignalAbortError,
    install_signal_abort_handlers,
)
from hai.agent.providers.cloud import (
    DEFAULT_CHATGPT_MODEL,
    DEFAULT_CLAUDE_MODEL,
    GEMINI_MODELS,
    ChatGPTProvider,
    ClaudeProvider,
    GeminiProvider,
)
from hai.agent.providers.openai_compat import (
    DEFAULT_LMSTUDIO_BASE_URL,
    OpenAICompatibleProvider,
    list_openai_compatible_models,
    redact_url,
)
from hai.driver.base import Action, ComputerDriver, escape_control_chars
from hai.driver.macos_local import (
    MacOSLocalDriver,
    build_approval_terminal_guard,
    check_macos_environment,
)
from hai.driver.mock import MockDriver
from hai.mcp_server import build_mcp_server
from hai.safety.gate import (
    SafetyAbortError,
    SafetyGate,
    SafetyMode,
    SafetyPolicy,
    make_confirm_fn,
    terminate_active_dialogs,
    write_private_bytes,
)


def _make_driver(driver_name: str, *, display_index: int = 1) -> ComputerDriver:
    if driver_name == "mock":
        return MockDriver()
    if driver_name == "macos":
        return MacOSLocalDriver(display_index=display_index)
    raise ValueError(f"Unknown driver: {driver_name!r}")


def _default_session_dir(prefix: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return Path("sessions") / f"{prefix}-{stamp}"


def default_run_confirm_backend(platform: str | None = None) -> str:
    """Default to native out-of-band macOS dialog on darwin, terminal code prompt elsewhere."""
    plat = sys.platform if platform is None else platform
    return "macos-dialog" if plat == "darwin" else "terminal"


def _make_provider(args: argparse.Namespace) -> AgentProvider:
    provider_name = args.provider
    if provider_name in ("lmstudio", "openai-compat"):
        base_url = args.base_url or os.environ.get("HAI_LLM_BASE_URL") or DEFAULT_LMSTUDIO_BASE_URL
        return OpenAICompatibleProvider(
            base_url=base_url,
            model=args.model,
            timeout_sec=args.timeout,
        )
    if provider_name == "claude":
        return ClaudeProvider(model=args.model, api_key=os.environ.get("ANTHROPIC_API_KEY"), timeout_sec=args.timeout)
    if provider_name == "chatgpt":
        return ChatGPTProvider(model=args.model, api_key=os.environ.get("OPENAI_API_KEY"), timeout_sec=args.timeout)
    if provider_name == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        return GeminiProvider(model=args.model, api_key=api_key, timeout_sec=args.timeout)
    raise ValueError(f"Unknown provider: {provider_name!r}")


def _cmd_doctor(args: argparse.Namespace) -> int:
    diag = check_macos_environment(test_capture=not args.no_capture)
    print(f"Platform:             {sys.platform} (macOS={diag.is_macos})")
    print(f"Python:               {sys.version.split()[0]}")
    print(f"Quartz available:     {diag.quartz_available}")
    print(f"Accessibility trust:  {diag.accessibility_trusted}")
    if diag.ax_focus_ok is True:
        print(f"Accessibility focus:  OK ({escape_control_chars(diag.ax_focus_app or 'unknown')})")
    elif diag.ax_focus_ok is False:
        err = escape_control_chars(diag.ax_focus_error or "unavailable")
        print(f"Accessibility focus:  FAILED ({err})")
    print(f"screencapture CLI:    {diag.screencapture_available}")
    if diag.display_bounds is not None:
        b = diag.display_bounds
        print(f"Logical display:      {b.width:.0f}x{b.height:.0f} (origin {b.origin_x:.0f},{b.origin_y:.0f})")
    if diag.capture_pixel_size is not None:
        cw, ch = diag.capture_pixel_size
        print(f"Capture pixels:       {cw}x{ch}")
        if diag.display_bounds and diag.display_bounds.width > 0:
            scale = cw / diag.display_bounds.width
            print(f"Retina scale factor:  {scale:.2f}x")
    has_gemini_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    raw_base_url = os.environ.get("HAI_LLM_BASE_URL")
    safe_base_url = escape_control_chars(redact_url(raw_base_url)) if raw_base_url else "(unset)"
    print(f"GEMINI_API_KEY set:   {has_gemini_key}")
    print(f"HAI_LLM_BASE_URL:     {safe_base_url}")
    if diag.notes:
        print("\nNotes:")
        for note in diag.notes:
            print(f"  - {escape_control_chars(note)}")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    base_url = args.base_url or os.environ.get("HAI_LLM_BASE_URL") or DEFAULT_LMSTUDIO_BASE_URL
    safe_base_url = escape_control_chars(redact_url(base_url))
    api_key = os.environ.get("HAI_LLM_API_KEY")
    try:
        models = list_openai_compatible_models(
            base_url,
            api_key=api_key,
            timeout_sec=args.timeout,
        )
    except ProviderError as exc:
        print(f"Error: {escape_control_chars(str(exc))}", file=sys.stderr)
        return 1
    if not models:
        print(f"Connected to {safe_base_url}, but no models are currently loaded.")
        return 0
    print(f"Loaded models at {safe_base_url}:")
    for m in models:
        print(f"  - {escape_control_chars(m)}")
    return 0


def _cmd_screenshot(args: argparse.Namespace) -> int:
    driver = _make_driver(args.driver, display_index=args.display)
    try:
        frame = driver.screenshot(max_width=args.max_width, quality=args.quality)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_private_bytes(out, frame.image_bytes)
    except (OSError, RuntimeError, SafetyAbortError) as exc:
        print(f"Error: {escape_control_chars(str(exc))}", file=sys.stderr)
        return 1
    print(
        f"Saved {out} ({len(frame.image_bytes)} bytes, "
        f"encoded={frame.capture_width}x{frame.capture_height}, "
        f"native={frame.native_width}x{frame.native_height})"
    )
    return 0


def _cmd_demo_dry_run(args: argparse.Namespace) -> int:
    driver = _make_driver(args.driver, display_index=args.display)
    audit_dir = Path(args.audit_dir) if args.audit_dir else _default_session_dir("dry-run")
    gate = SafetyGate(policy=SafetyPolicy(mode="dry-run", audit_dir=audit_dir))
    try:
        gate.start_session()
        frame = driver.screenshot(max_width=1280)
        demo_actions = [
            Action(kind="click", x=700, y=275, intent="Demo crosshair: Submit button"),
            Action(
                kind="drag",
                x=250,
                y=275,
                end_x=700,
                end_y=275,
                intent="Demo drag arrow: Input box to Submit",
            ),
        ]
        for action in demo_actions:
            decision = gate.evaluate(action, driver=driver, latest_frame=frame)
            print(
                f"[{escape_control_chars(decision.reason)}] {action.redacted_summary()} -> {decision.annotated_path}"
            )
    except (SafetyAbortError, OSError, RuntimeError) as exc:
        print(f"Error: {escape_control_chars(str(exc))}", file=sys.stderr)
        return 1
    print(f"Audit log written to: {audit_dir / 'audit.jsonl'}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    driver = _make_driver(args.driver, display_index=args.display)
    audit_dir = Path(args.audit_dir) if args.audit_dir else _default_session_dir("run")
    mode: SafetyMode = args.mode
    if mode == "super-access":
        print(
            "[Seadive] WARNING: super-access mode active — all approval prompts are disabled. "
            "Move cursor to top-left corner (0,0) or press Ctrl+C to abort.",
            file=sys.stderr,
            flush=True,
        )
    confirm_backend = args.confirm_backend
    # CRITICAL (C2): Always build the approval-terminal guard for EVERY confirm backend
    # (including macos-dialog) so approved text can never execute in the launching shell.
    terminal_guard = None if mode == "super-access" else build_approval_terminal_guard(driver)
    # B3 & #1: terminal/tty needs 5s for user refocus; macos-dialog needs 2s for macOS focus return.
    if confirm_backend in ("terminal", "tty"):
        refocus_wait_sec = 5.0
    elif confirm_backend == "macos-dialog":
        refocus_wait_sec = 2.0
    else:
        refocus_wait_sec = 0.0
    # R1: Prompt user to switch away from the launching terminal before Turn 1.
    startup_focus_wait_sec = 15.0 if mode not in ("dry-run", "super-access") else 0.0
    # #5: Wait up to 120s for another Seadive approval dialog / action lock without burning LLM calls.
    lock_wait_sec = 120.0 if mode != "dry-run" else 0.0
    max_wall_time = (
        None
        if args.max_wall_time is None or args.max_wall_time <= 0
        else float(args.max_wall_time)
    )
    gate = SafetyGate(
        policy=SafetyPolicy(
            mode=mode,
            max_steps=args.max_steps,
            max_wall_time_sec=max_wall_time,
            refocus_wait_sec=refocus_wait_sec,
            startup_focus_wait_sec=startup_focus_wait_sec,
            lock_wait_sec=lock_wait_sec,
            audit_dir=audit_dir,
        ),
        confirm_fn=make_confirm_fn(confirm_backend),
        is_approval_terminal_frontmost_fn=terminal_guard,
    )
    try:
        provider = _make_provider(args)
    except (ProviderError, ValueError) as exc:
        print(f"Error: {escape_control_chars(str(exc))}", file=sys.stderr)
        return 1

    loop = AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=gate,
        max_width=args.max_width,
        settle_delay_sec=args.settle_delay,
    )
    summary = loop.run(args.goal)
    print(f"\nCompleted: {summary.completed}")
    if summary.aborted_reason:
        print(f"Stopped:   {escape_control_chars(summary.aborted_reason)}")
    if summary.final_text:
        print(f"Response:  {escape_control_chars(summary.final_text)}")
    print(f"Audit dir: {audit_dir}")
    return 0 if summary.completed else 1


def _cmd_mcp(args: argparse.Namespace) -> int:
    driver = _make_driver(args.driver, display_index=args.display)
    audit_dir = Path(args.audit_dir) if args.audit_dir else _default_session_dir("mcp")
    mode: SafetyMode = args.mode
    if mode == "super-access":
        print(
            "[Seadive] WARNING: MCP super-access mode active — all approval prompts are disabled.",
            file=sys.stderr,
            flush=True,
        )
    # C2: Always attach the launching-terminal guard on every MCP backend (except super-access).
    terminal_guard = None if mode == "super-access" else build_approval_terminal_guard(driver)
    if args.confirm_backend == "tty":
        refocus_wait_sec = 5.0
    elif args.confirm_backend == "macos-dialog":
        refocus_wait_sec = 2.0
    else:
        refocus_wait_sec = 0.0
    shutdown_event = threading.Event()
    gate = SafetyGate(
        policy=SafetyPolicy(
            mode=mode,
            max_steps=args.max_steps,
            max_wall_time_sec=args.max_wall_time,
            refocus_wait_sec=refocus_wait_sec,
            audit_dir=audit_dir,
        ),
        is_approval_terminal_frontmost_fn=terminal_guard,
    )
    try:
        server = build_mcp_server(
            driver,
            gate,
            confirm_backend=args.confirm_backend,
            shutdown_event=shutdown_event,
        )
    except (SafetyAbortError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {escape_control_chars(str(exc))}", file=sys.stderr)
        return 1

    try:
        with install_signal_abort_handlers(
            driver=driver,
            safety_gate=gate,
            shutdown_event=shutdown_event,
            force_exit_on_signal=True,
        ):
            server.run()
    except (SignalAbortError, KeyboardInterrupt):
        return 0
    finally:
        shutdown_event.set()
        terminate_active_dialogs()
        try:
            driver.release_all()
        finally:
            gate.notify_release_all()
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    from hai.desktop.window import launch_desktop_app

    return launch_desktop_app(
        base_url=args.base_url,
        driver=args.driver,
        mode=args.mode,
        config_path=Path(args.config) if args.config else None,
    )


def _cmd_install_app(args: argparse.Namespace) -> int:
    from hai.desktop.bundle import build_macos_app_bundle, default_app_bundle_dest
    from hai.desktop.config import DesktopConfig, default_config_path

    dest = Path(args.dest) if args.dest else default_app_bundle_dest()
    try:
        if args.base_url:
            cfg_path = Path(args.config) if args.config else default_config_path()
            cfg = DesktopConfig.load(cfg_path)
            updated = DesktopConfig.from_dict({"base_url": args.base_url}, base=cfg, strict_url=True)
            updated.save(cfg_path)
        bundle = build_macos_app_bundle(dest)
    except (OSError, ValueError, SafetyAbortError) as exc:
        print(f"Error: {escape_control_chars(str(exc))}", file=sys.stderr)
        return 1
    print(f"Installed macOS desktop app: {bundle}")
    print(f"Launch it from Spotlight ('Seadive') or run: open {bundle}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from hai.desktop.config import DesktopConfig
    from hai.reliability import Result, check_live, check_plans

    cfg = DesktopConfig.load()
    provider = args.provider or cfg.provider
    chosen = {
        "provider": provider,
        "base_url": args.base_url or cfg.base_url,
        "model": args.model or (cfg.model if provider == cfg.provider else ""),  # Model names belong to one provider.
    }

    def _report(result: Result) -> None:
        mark = "ok  " if result.passed else "FAIL"
        print(f"{mark} {result.seconds:5.1f}s  {result.name}" + ("" if result.passed else f"\n        got: {escape_control_chars(result.detail)[:400]}"), flush=True)

    try:
        results = check_plans(chosen, _report)
        if args.live:
            results += check_live(chosen, _report)
    except ProviderError as exc:
        print(f"Error: {escape_control_chars(str(exc))}", file=sys.stderr)
        return 1
    failed = sum(not result.passed for result in results)
    print(f"{len(results) - failed} of {len(results)} passed")
    return 1 if failed else 0


def build_parser(*, platform: str | None = None) -> argparse.ArgumentParser:
    plat = sys.platform if platform is None else platform
    parser = argparse.ArgumentParser(
        prog="seadive",
        description="Seadive: Software-first, IP-KVM-ready computer-use agent & safety gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check macOS Quartz, TCC permissions, and Retina bounds.")
    p_doc.add_argument("--no-capture", action="store_true", help="Skip test screencapture invocation.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_models = sub.add_parser("models", help="List loaded models from LM Studio / OpenAI-compatible LAN server.")
    p_models.add_argument(
        "--base-url",
        default=None,
        help=f"Server base URL (default: $HAI_LLM_BASE_URL or {DEFAULT_LMSTUDIO_BASE_URL}).",
    )
    p_models.add_argument("--timeout", type=float, default=15.0)
    p_models.set_defaults(func=_cmd_models)

    p_shot = sub.add_parser("screenshot", help="Capture a resized JPEG screenshot via a driver.")
    p_shot.add_argument("--driver", choices=("macos", "mock"), default="macos" if plat == "darwin" else "mock")
    p_shot.add_argument("--display", type=int, default=1)
    p_shot.add_argument("--max-width", type=int, default=1280)
    p_shot.add_argument("--quality", type=int, default=80)
    p_shot.add_argument("--output", default="sessions/screenshot.jpg")
    p_shot.set_defaults(func=_cmd_screenshot)

    p_demo = sub.add_parser("demo-dry-run", help="Render dry-run crosshair overlays without injecting input.")
    p_demo.add_argument("--driver", choices=("macos", "mock"), default="mock")
    p_demo.add_argument("--display", type=int, default=1)
    p_demo.add_argument("--audit-dir", default=None)
    p_demo.set_defaults(func=_cmd_demo_dry_run)

    p_run = sub.add_parser("run", help="Run the Observe -> Reason -> SafetyGate -> Act LLM loop.")
    p_run.add_argument("goal", help="Natural-language goal for the agent.")
    p_run.add_argument(
        "--provider",
        choices=("lmstudio", "openai-compat", "claude", "chatgpt", "gemini"),
        default="lmstudio",
        help="LLM backend: lmstudio / openai-compat (local LAN server), or claude (ANTHROPIC_API_KEY), "
        "chatgpt (OPENAI_API_KEY) or gemini (GEMINI_API_KEY).",
    )
    p_run.add_argument(
        "--base-url",
        default=None,
        help=f"LM Studio / OpenAI-compatible URL (e.g. http://192.168.1.50:1234/v1; default: $HAI_LLM_BASE_URL or {DEFAULT_LMSTUDIO_BASE_URL}).",
    )
    p_run.add_argument("--driver", choices=("macos", "mock"), default="macos" if plat == "darwin" else "mock")
    p_run.add_argument("--display", type=int, default=1)
    p_run.add_argument(
        "--mode",
        choices=("dry-run", "confirm", "supervised-auto", "super-access"),
        default="confirm",
    )
    p_run.add_argument(
        "--confirm-backend",
        choices=("macos-dialog", "terminal", "tty", "deny"),
        default=default_run_confirm_backend(plat),
        help="Approval UI backend (defaults to macos-dialog on macOS so injected keys cannot hit stdin).",
    )
    p_run.add_argument(
        "--model",
        default=None,
        help=f"Model ID (auto-detected when unambiguous for LM Studio; defaults to {DEFAULT_CLAUDE_MODEL}, {DEFAULT_CHATGPT_MODEL} or {GEMINI_MODELS[0]} for the cloud services).",
    )
    p_run.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds for LAN LLM calls.")
    p_run.add_argument("--max-steps", type=int, default=25)
    p_run.add_argument(
        "--max-wall-time",
        type=float,
        default=300.0,
        help="Maximum active wall time in seconds (<= 0 disables the limit for slow local models).",
    )
    p_run.add_argument("--max-width", type=int, default=1280)
    p_run.add_argument("--settle-delay", type=float, default=0.25)
    p_run.add_argument("--audit-dir", default=None)
    p_run.set_defaults(func=_cmd_run)

    p_mcp = sub.add_parser("mcp", help="Launch the guarded MCP server over stdio.")
    p_mcp.add_argument("--driver", choices=("macos", "mock"), default="macos" if plat == "darwin" else "mock")
    p_mcp.add_argument("--display", type=int, default=1)
    p_mcp.add_argument(
        "--mode",
        choices=("dry-run", "confirm", "supervised-auto", "super-access"),
        default="dry-run",
    )
    p_mcp.add_argument(
        "--confirm-backend",
        choices=("deny", "macos-dialog", "tty"),
        default="macos-dialog" if plat == "darwin" else "deny",
        help="Out-of-band approval handler that never touches MCP stdio.",
    )
    p_mcp.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional lifetime tool call limit (default: unlimited for long-running MCP server).",
    )
    p_mcp.add_argument(
        "--max-wall-time",
        type=float,
        default=None,
        help="Optional lifetime active wall-time limit in seconds (default: unlimited for MCP).",
    )
    p_mcp.add_argument("--audit-dir", default=None)
    p_mcp.set_defaults(func=_cmd_mcp)

    p_app = sub.add_parser("app", help="Launch the native Seadive desktop application (WebKit + floating HUD).")
    p_app.add_argument("--base-url", default=None, help="Override and save LM Studio / LAN LLM server URL.")
    p_app.add_argument("--driver", choices=("macos", "mock"), default=None)
    p_app.add_argument(
        "--mode",
        choices=("dry-run", "confirm", "supervised-auto", "super-access"),
        default=None,
    )
    p_app.add_argument("--config", default=None, help="Optional custom path for desktop.json.")
    p_app.set_defaults(func=_cmd_app)

    p_check = sub.add_parser("check", help="Check Seadive with the real model before a release.")
    p_check.add_argument("--live", action="store_true", help="Also do real tasks on this Mac. Takes over mouse and keyboard.")
    p_check.add_argument(
        "--provider",
        choices=("lmstudio", "claude", "chatgpt", "gemini"),
        default=None,
        help="As in the settings of the app if left out. Claude, ChatGPT and Gemini cost money for each request.",
    )
    p_check.add_argument("--base-url", default=None)
    p_check.add_argument("--model", default=None)
    p_check.set_defaults(func=_cmd_check)

    p_install = sub.add_parser(
        "install-app",
        help="Build and install a double-clickable macOS Seadive.app bundle in ~/Applications/Seadive.app.",
    )
    p_install.add_argument(
        "--dest",
        default=None,
        help="Destination path (default: ~/Applications/Seadive.app; e.g. /Applications/Seadive.app).",
    )
    p_install.add_argument(
        "--base-url",
        default=None,
        help="Optional LM Studio / LAN server URL to pre-save into ~/.config/seadive/desktop.json.",
    )
    p_install.add_argument("--config", default=None, help="Optional custom path for desktop.json.")
    p_install.set_defaults(func=_cmd_install_app)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
