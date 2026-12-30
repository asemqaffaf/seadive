"""MCP server wrapping ComputerDriver + SafetyGate for external AI clients.

Supports both `mcp >= 2.0` (`MCPServer`) and `mcp 1.x` (`FastMCP`), returns native MCP
`ImageContent` blocks for screenshots, and strictly prevents stdin/stdout confirmation
prompts from corrupting the stdio JSON-RPC transport.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import threading
from collections.abc import Callable, Sequence
from typing import Any, Literal

from hai.driver.base import (
    Action,
    ComputerDriver,
    MouseButton,
    ScrollDirection,
    dispatch_action,
    validate_action,
)
from hai.safety.gate import (
    CancelToken,
    SafetyAbortError,
    SafetyGate,
    _default_confirm_prompt,
    make_confirm_fn,
)

MCPConfirmBackend = Literal["deny", "macos-dialog", "tty"]
ConfirmBackend = MCPConfirmBackend


def _load_mcp_primitives() -> tuple[Any, Any, Any]:
    """Load (ServerClass, ImageClass, TextContentClass) across mcp 2.x and 1.x."""
    if importlib.util.find_spec("mcp") is None:
        raise RuntimeError(
            "The optional `mcp` package is not installed. Run `uv sync --extra mcp`."
        )

    from mcp import types as mcp_types  # type: ignore[import-not-found]

    try:
        from mcp.server.mcpserver import Image as MCPImage  # type: ignore[import-not-found]
        from mcp.server.mcpserver import MCPServer as ServerClass  # type: ignore[import-not-found]

        return ServerClass, MCPImage, mcp_types.TextContent
    except ImportError:
        pass

    try:
        from mcp.server.fastmcp import FastMCP as ServerClass  # type: ignore[import-not-found]
        from mcp.server.fastmcp import Image as MCPImage  # type: ignore[import-not-found]

        return ServerClass, MCPImage, mcp_types.TextContent
    except ImportError as exc:
        raise RuntimeError(
            f"Installed `mcp` package does not expose MCPServer or FastMCP: {exc}"
        ) from exc


def make_mcp_confirm_fn(
    backend: MCPConfirmBackend = "deny",
    *,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    osascript_cmd: Sequence[str] | None = None,
) -> Callable[[Action, str], bool]:
    """Create a stdio-safe confirmation callback that never reads sys.stdin or writes sys.stdout."""
    if backend not in ("deny", "macos-dialog", "tty"):
        raise ValueError(f"Unsupported MCP confirm backend: {backend!r}")
    return make_confirm_fn(
        backend,
        subprocess_runner=subprocess_runner,
        osascript_cmd=osascript_cmd,
    )


def build_mcp_server(
    driver: ComputerDriver,
    safety_gate: SafetyGate,
    *,
    name: str = "hai-computer-use",
    max_width: int = 1280,
    jpeg_quality: int = 80,
    confirm_backend: ConfirmBackend | None = None,
    shutdown_event: threading.Event | None = None,
) -> Any:
    """Create an MCP server exposing guarded screenshot, mouse, and keyboard tools.

    Automatically guards against stdin/stdout corruption: if `safety_gate.confirm_fn`
    is the default interactive stdin prompt, it is replaced with a stdio-safe handler
    (`confirm_backend`, defaulting to fail-closed `"deny"`).

    Uses a system-wide non-blocking `flock` lock shared across all `hai mcp` and `hai run`
    processes so overlapping confirmation dialogs can never appear simultaneously, kills
    open `osascript` dialogs immediately on MCP cancellation, and releases the lock cleanly.
    """
    ServerClass, MCPImage, TextContent = _load_mcp_primitives()
    import anyio  # Installed alongside mcp

    if confirm_backend is not None:
        safety_gate.confirm_fn = make_mcp_confirm_fn(confirm_backend)
    elif safety_gate.confirm_fn is _default_confirm_prompt:
        safety_gate.confirm_fn = make_mcp_confirm_fn("deny")

    mcp = ServerClass(name)
    safety_gate.start_session()
    latest_frame_box: list[Any] = [None]
    system_lock = safety_gate.make_system_lock()
    shutdown_flag = shutdown_event if shutdown_event is not None else threading.Event()
    setattr(mcp, "_hai_shutdown_event", shutdown_flag)

    def _run_guarded_sync(
        action: Action,
        cancel_token: CancelToken,
        worker_done: threading.Event,
    ) -> dict[str, Any]:
        def _is_cancelled() -> bool:
            return cancel_token.is_cancelled or shutdown_flag.is_set()

        try:
            if _is_cancelled():
                return {
                    "ok": False,
                    "executed": False,
                    "cancelled": True,
                    "reason": "refused: action was cancelled before starting",
                }
            try:
                acquired = system_lock.try_acquire()
            except SafetyAbortError as exc:
                return {
                    "ok": False,
                    "executed": False,
                    "aborted": True,
                    "reason": str(exc),
                }
            if not acquired:
                return {
                    "ok": False,
                    "executed": False,
                    "busy": True,
                    "reason": "refused: another Seadive action or approval dialog is already in progress",
                }
            try:
                try:
                    validate_action(action)
                except ValueError as exc:
                    return {"ok": False, "executed": False, "error": str(exc)}

                try:
                    decision = safety_gate.evaluate(
                        action,
                        driver=driver,
                        latest_frame=latest_frame_box[0],
                        is_cancelled_fn=_is_cancelled,
                        cancel_token=cancel_token,
                    )
                except SafetyAbortError as exc:
                    driver.release_all()
                    safety_gate.notify_release_all()
                    return {
                        "ok": False,
                        "executed": False,
                        "aborted": True,
                        "reason": str(exc),
                    }

                if _is_cancelled():
                    return {
                        "ok": False,
                        "executed": False,
                        "cancelled": True,
                        "reason": "refused: action was cancelled before dispatch",
                    }

                if not decision.allowed:
                    return {
                        "ok": False,
                        "executed": False,
                        "dry_run": decision.dry_run,
                        "reason": decision.reason,
                        "annotated_path": str(decision.annotated_path) if decision.annotated_path else None,
                    }

                if not system_lock.verify_still_held():
                    return {
                        "ok": False,
                        "executed": False,
                        "aborted": True,
                        "reason": "refused: action lock file was deleted or replaced during approval",
                    }

                try:
                    focus_verifier = safety_gate.make_focus_verifier(
                        driver,
                        decision,
                        is_cancelled_fn=_is_cancelled,
                        system_lock=system_lock,
                    )
                    frame = dispatch_action(
                        driver,
                        action,
                        max_width=max_width,
                        quality=jpeg_quality,
                        before_type_chunk=focus_verifier,
                    )
                except SafetyAbortError as exc:
                    driver.release_all()
                    safety_gate.notify_release_all()
                    return {
                        "ok": False,
                        "executed": False,
                        "aborted": True,
                        "reason": str(exc),
                    }
                except Exception as exc:
                    driver.release_all()
                    safety_gate.notify_release_all()
                    return {"ok": False, "executed": False, "error": str(exc)}

                if frame is not None:
                    latest_frame_box[0] = frame
                    return {"ok": True, "executed": True, "frame": frame}
                return {"ok": True, "executed": True, "reason": decision.reason}
            finally:
                system_lock.release()
        finally:
            worker_done.set()

    async def _run_guarded(action: Action) -> dict[str, Any]:
        cancel_token = CancelToken()
        worker_done = threading.Event()
        try:
            return await anyio.to_thread.run_sync(
                _run_guarded_sync,
                action,
                cancel_token,
                worker_done,
                abandon_on_cancel=True,
            )
        except BaseException:
            # #6: Immediately kill any open osascript dialog and wait briefly for lock release.
            cancel_token.cancel()
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(worker_done.wait, 0.8)
            raise

    @mcp.tool()
    async def screenshot(intent: str = "Inspect current screen") -> list[Any]:
        """Capture the target screen and return metadata plus a native MCP ImageContent block."""
        result = await _run_guarded(Action(kind="screenshot", intent=intent))
        if not result.get("ok") or "frame" not in result:
            return [TextContent(type="text", text=json.dumps(result))]
        frame = result["frame"]
        meta = {
            "ok": True,
            "mime_type": frame.mime_type,
            "capture_width": frame.capture_width,
            "capture_height": frame.capture_height,
            "native_width": frame.native_width,
            "native_height": frame.native_height,
            "timestamp_ms": frame.timestamp_ms,
        }
        image_block = MCPImage(data=frame.image_bytes, format="jpeg").to_image_content()
        return [TextContent(type="text", text=json.dumps(meta)), image_block]

    @mcp.tool()
    async def click(
        x: float,
        y: float,
        button: MouseButton = "left",
        clicks: int = 1,
        intent: str = "",
    ) -> dict[str, Any]:
        """Click at normalized screen coordinates (0..1000, top-left origin)."""
        return await _run_guarded(
            Action(kind="click", x=x, y=y, button=button, clicks=clicks, intent=intent)
        )

    @mcp.tool()
    async def move_mouse(x: float, y: float, intent: str = "") -> dict[str, Any]:
        """Move the mouse cursor to normalized coordinates (0..1000)."""
        return await _run_guarded(Action(kind="move_mouse", x=x, y=y, intent=intent))

    @mcp.tool()
    async def drag(
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        button: MouseButton = "left",
        intent: str = "",
    ) -> dict[str, Any]:
        """Drag from (start_x, start_y) to (end_x, end_y) in normalized [0, 1000] coordinates."""
        return await _run_guarded(
            Action(
                kind="drag",
                x=start_x,
                y=start_y,
                end_x=end_x,
                end_y=end_y,
                button=button,
                intent=intent,
            )
        )

    @mcp.tool()
    async def scroll(
        x: float,
        y: float,
        direction: ScrollDirection = "down",
        magnitude: int = 300,
        intent: str = "",
    ) -> dict[str, Any]:
        """Scroll up/down/left/right at normalized coordinates (0..1000)."""
        return await _run_guarded(
            Action(
                kind="scroll",
                x=x,
                y=y,
                direction=direction,
                magnitude=magnitude,
                intent=intent,
            )
        )

    @mcp.tool()
    async def type_text(text: str, press_enter: bool = False, intent: str = "") -> dict[str, Any]:
        """Type Unicode text into the active window, optionally pressing Enter."""
        return await _run_guarded(
            Action(kind="type_text", text=text, press_enter=press_enter, intent=intent)
        )

    @mcp.tool()
    async def press_key(key: str, intent: str = "") -> dict[str, Any]:
        """Press and release a single canonical key (e.g., enter, escape, tab, down)."""
        return await _run_guarded(Action(kind="press_key", key=key, intent=intent))

    @mcp.tool()
    async def hotkey(keys: list[str], intent: str = "") -> dict[str, Any]:
        """Press a key combination (e.g., ['meta', 'space'] or ['meta', 'c'])."""
        return await _run_guarded(Action(kind="hotkey", keys=tuple(keys), intent=intent))

    @mcp.tool()
    async def release_all() -> dict[str, Any]:
        """Release any held keys or mouse buttons when no action is actively executing."""
        try:
            acquired = system_lock.try_acquire()
        except SafetyAbortError as exc:
            return {"ok": False, "released": False, "error": str(exc)}
        if not acquired:
            return {
                "ok": False,
                "released": False,
                "busy": True,
                "reason": "refused: another Seadive action is currently in progress",
            }
        try:
            driver.release_all()
            safety_gate.notify_release_all()
            return {"ok": True, "released": True}
        finally:
            system_lock.release()

    return mcp
