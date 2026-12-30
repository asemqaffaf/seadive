# System Architecture

This document defines the software and hardware-abstraction architecture for Seadive. The primary design goal is **write the LLM agent and safety controls once**, run them immediately on macOS for `$0`, and later swap in an out-of-band IP-KVM (or custom USB-C HID board) with zero changes to the agent logic.

---

## 1. High-Level Execution Loop

Every task runs through a strict **Observe → Plan/Reason → Safety Gate → Act → Verify** loop:

```mermaid
flowchart LR
    Target["Target Machine (MacBook / PC)"] -->|"Screenshot (ScreenCaptureKit or HDMI)"| Driver["ComputerDriver"]
    Driver -->|"Downscaled JPEG + Display Metadata"| Agent["LLM Computer-Use Agent"]
    Agent -->|"Normalized Action (0..1000)"| Safety["Safety Gate & HITL Policy"]
    Safety -->|"Approved Action"| Driver
    Safety -.->|"Blocked / Kill Switch"| Stop["Abort & Release All Keys"]
    Driver -->|"CGEvent (Phase 1) or USB-C HID (Phase 2)"| Target
```

### Design Principles
1. **Strict Driver Boundary:** The LLM agent never calls macOS APIs (`Quartz`, `screencapture`) or KVM endpoints (`/api/ws`, `/api/streamer/snapshot`) directly. It only talks to `ComputerDriver`.
2. **Normalized Coordinates Everywhere:** All actions crossing the driver boundary use a single resolution-independent `[0, 1000]` grid (`0` = top/left edge, `1000` = bottom/right edge), eliminating Retina scale bugs and HDMI resolution mismatches.
3. **Fail-Safe Input Cleanup:** On any exception, timeout, or user abort, the driver guarantees `release_all()` (releasing held modifier keys like `Command`, `Shift`, `Control`, `Option` and mouse buttons) so the target machine is never left with stuck keys.
4. **Dual Exposure (CLI Agent + MCP Server):** The same `ComputerDriver` + `SafetyGate` powers both a standalone agent loop and an [MCP (Model Context Protocol)](https://modelcontextprotocol.io/) server so external coding/chat agents can also operate the machine safely.

---

## 2. The `ComputerDriver` Interface

Every backend (`MacOSLocalDriver`, `KVMDDriver`, `JetKVMDriver`, `MockDriver`) implements the same minimal contract:

```python
from dataclasses import dataclass
from typing import Literal, Protocol

MouseButton = Literal["left", "right", "middle"]
ScrollDirection = Literal["up", "down", "left", "right"]

@dataclass(frozen=True)
class ScreenFrame:
    image_bytes: bytes          # JPEG/PNG payload already resized for the LLM
    mime_type: str              # e.g. "image/jpeg"
    capture_width: int          # width of the encoded image sent to the LLM
    capture_height: int         # height of the encoded image sent to the LLM
    native_width: int           # logical width (macOS) or HDMI width (KVM)
    native_height: int          # logical height (macOS) or HDMI height (KVM)
    timestamp_ms: int

class ComputerDriver(Protocol):
    def screenshot(self, max_width: int = 1280) -> ScreenFrame: ...
    def move_mouse(self, x_norm: float, y_norm: float) -> None: ...
    def click(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
        clicks: int = 1,
    ) -> None: ...
    def mouse_down(self, x_norm: float, y_norm: float, button: MouseButton = "left") -> None: ...
    def mouse_up(self, x_norm: float, y_norm: float, button: MouseButton = "left") -> None: ...
    def drag(
        self,
        start_x_norm: float,
        start_y_norm: float,
        end_x_norm: float,
        end_y_norm: float,
        button: MouseButton = "left",
    ) -> None: ...
    def scroll(
        self,
        x_norm: float,
        y_norm: float,
        direction: ScrollDirection,
        magnitude: int = 300,
    ) -> None: ...
    def type_text(self, text: str, press_enter: bool = False) -> None: ...
    def press_key(self, key: str) -> None: ...
    def hotkey(self, keys: list[str]) -> None: ...
    def release_all(self) -> None: ...
```

### Canonical Key Naming
To avoid OS-specific vs. USB-HID-specific key string bugs, the driver interface should accept canonical web-style / lowercase key names (for example: `enter`, `escape`, `tab`, `backspace`, `delete`, `space`, `up`, `down`, `left`, `right`, `meta` / `command`, `ctrl`, `alt` / `option`, `shift`, `f1`..`f12`), and each driver translates them internally:
- **`MacOSLocalDriver`:** Maps canonical names to macOS virtual keycodes (`CGKeyCode`) and `CGEventFlags`.
- **`KVMDDriver` (PiKVM / GL.iNet Comet):** Maps canonical names to Web `KeyboardEvent.code` identifiers (`MetaLeft`, `KeyC`, `Enter`, `ArrowDown`, etc.) expected by `kvmd`.

---

## 3. Coordinate System Normalization

Coordinate mismatch is the #1 source of missed clicks in GUI agents. Four different coordinate spaces exist across this stack:

| Layer | Coordinate Space | Origin | Example Value (Center of Screen) |
| :--- | :--- | :--- | :--- |
| **Canonical / Gemini Computer Use** | Normalized `0..999` (or `0.0..1000.0`) | Top-left `(0, 0)` | `(500, 500)` |
| **macOS Quartz (`CGEvent`)** | Logical display points (NOT Retina 2× backing pixels!) | Top-left `(0, 0)` | `(756, 491)` on a `1512×982` MacBook Pro |
| **PiKVM / GL.iNet Comet (`kvmd`)** | Signed 16-bit integer `[-32768, 32767]` | Top-left `(-32768, -32768)` | `(0, 0)` |
| **NanoKVM / Standard USB HID Digitizer** | Unsigned 15-bit integer `[0, 32767]` (or `[1, 32767]`) | Top-left `(0, 0)` | `(16383, 16383)` |

### Exact Conversion Formulas

Given normalized `(x_norm, y_norm)` clamped to `[0.0, 1000.0]`:

- **To macOS Logical Points (`MacOSLocalDriver`):**
  ```python
  nx = max(0.0, min(1000.0, x_norm)) / 1000.0
  ny = max(0.0, min(1000.0, y_norm)) / 1000.0
  pt_x = display_origin_x + nx * logical_width
  pt_y = display_origin_y + ny * logical_height
  ```
  > Always query **logical bounds** (`CGDisplayBounds`), never the Retina pixel size of the captured PNG/JPEG.

- **To PiKVM / GL.iNet Comet (`KVMDDriver`):**
  ```python
  to_x = int(round((nx * 65535.0) - 32768.0))
  to_y = int(round((ny * 65535.0) - 32768.0))
  # Clamped to [-32768, 32767]
  ```

- **To Unsigned USB HID Absolute Pointer (`0..32767`):**
  ```python
  hid_x = int(round(nx * 32767.0))
  hid_y = int(round(ny * 32767.0))
  ```

- **Multi-Monitor Handling (MacBook + External / Virtual Display):**
  Each driver binds to a **single target display ID** (for example, the MacBook built-in display in Phase 1, or a dedicated extended virtual/HDMI display in Phase 2) so coordinates never drift across monitors.

---

## 4. Safety & Human-in-the-Loop (HITL) Architecture

Because an agent with keyboard and mouse control can delete files, send messages, or fall victim to **prompt injection embedded inside web pages or emails**, safety must sit **outside the LLM** in a deterministic `SafetyGate`:

### Guardrail Layers
1. **Execution Modes:**
   - `dry-run`: Captures screenshots and saves annotated images showing a crosshair where the LLM *would* click, without injecting any input.
   - `confirm` *(default for development)*: Prints the planned action + model `intent` and waits for human `[y/n]` approval before executing.
   - `supervised-auto`: Runs low-risk actions (screenshot, scroll, move) automatically, but pauses for human confirmation on sensitive actions (clicking buttons marked destructive, typing into auth/payment/terminal windows, or when the model's safety checker returns `require_confirmation`).
2. **Hard Kill Switches:**
   - **Phase 1 (Software):** Global hotkey abort (e.g., `Ctrl+Option+Esc`) **and** mouse fail-safe corner (moving the physical trackpad/mouse to top-left `(0, 0)` aborts the loop immediately, similar to `pyautogui.FAILSAFE`), plus `Ctrl+C` signal handler calling `release_all()`.
   - **Phase 2 (Hardware):** Physical unplug of the KVM's USB-C target cable (or hardware toggle switch / KVM HID disconnect API).
3. **Budget & Loop Limits:**
   - Hard cap on `max_steps` per task (e.g., `25` steps) and `max_wall_time_sec`.
   - Stuck-loop detector: if 3 consecutive screenshots have near-identical perceptual hashes (`dhash`/`phash`), pause and ask the user instead of clicking blindly.
4. **Audit Trail:**
   - Every run writes a local session log (`sessions/<timestamp>/`) containing resized screenshots, the model's stated `intent`, executed coordinates (with visual click-dot overlays), and timestamps for easy debugging.

---

## 5. Planned Repository Layout (Next Phase)

Once research is signed off, the codebase will follow a clean Python (`uv` / `pyproject.toml`) layout:

```text
seadive/
├── README.md
├── docs/
│   ├── 01-architecture.md
│   ├── 02-macos-software-driver.md
│   ├── 03-kvm-hardware-research.md
│   └── 04-llm-computer-use-research.md
└── src/hai/                      # (Phase 1 implementation)
    ├── driver/
    │   ├── base.py               # ComputerDriver protocol & coordinate helpers
    │   ├── macos_local.py        # Phase 1: ScreenCaptureKit/screencapture + Quartz CGEvent
    │   ├── kvmd.py               # Phase 2: PiKVM / GL.iNet Comet HTTP+WS backend
    │   └── mock.py               # Offline test backend with annotated overlay output
    ├── safety/
    │   └── gate.py               # HITL confirmation, kill switch, step caps, audit log
    ├── agent/
    │   ├── loop.py               # Observe -> Reason -> SafetyGate -> Act loop
    │   └── providers/            # Gemini / Claude / OpenAI / Local MLX adapters
    └── mcp_server.py             # MCP tool wrapper around ComputerDriver + SafetyGate
```
