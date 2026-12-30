# Phase 1 Research: macOS Local Software Driver ($0)

This document captures the technical research for `MacOSLocalDriver`—allowing Seadive to capture screenshots and inject keyboard/mouse events natively on a MacBook with **$0 hardware cost** and **zero electrical risk**, while respecting modern macOS (Sequoia 15.x / Tahoe 26.x) API changes and security boundaries.

---

## 1. Screen Capture on Modern macOS (15.x / 26.x)

### Critical API Change: Avoid `CGWindowListCreateImage`
Older Python tutorials and libraries (including legacy versions of `mss` and Core Graphics wrappers) relied on `CGWindowListCreateImage` / `CGDisplayCreateImage`. Starting in **macOS 15 (Sequoia)** and continuing in **macOS 26 (Tahoe)**:
- `CGWindowListCreateImage` is **deprecated/obsoleted**.
- Apps invoking the legacy Core Graphics capture path trigger repeated macOS privacy nag dialogs ("bypassing private window picker") or capture blank wallpaper-only frames without app windows.

### Recommended Capture Options

| Method | Latency | Setup Complexity | macOS 15/26 Reliability | Recommendation |
| :--- | :---: | :---: | :---: | :--- |
| **`/usr/sbin/screencapture -x -t jpg -D <display>`** (Apple CLI) | ~120–250 ms | **Zero dependencies** (built into macOS) | **High** (Apple-signed system path) | **Best for v0.1 prototype** — simple, fast enough for a 1–3 s LLM loop |
| **`ScreenCaptureKit` (`SCScreenshotManager` / `SCStream`)** via `pyobjc-framework-ScreenCaptureKit` or tiny Swift helper | ~15–40 ms | Medium (PyObjC or Swift binary) | **Highest** (Apple's official modern API) | **Best upgrade for v0.2** if lower latency or continuous diffing is needed |
| `mss` / `PIL.ImageGrab` | ~30–100 ms | Low | **Risky** unless updated to a `ScreenCaptureKit` backend | Avoid as primary backend on macOS 15+ |

#### Practical `screencapture` Details
- `-x`: Mute the camera shutter sound.
- `-C`: Optionally include the cursor in the screenshot (helpful so the LLM can verify where the cursor landed after a `move_mouse` call!).
- `-D <1|2|...>`: Lock capture to a single display ID (prevents multi-monitor coordinate confusion).
- `-t jpg` (or `-t png` piped / written to `/tmp` RAM-backed file, then resized with Pillow to `max_width=1280` JPEG quality ~80 before sending to the LLM).

---

## 2. Keyboard & Mouse Input Injection on macOS

### Comparison of Input Backends

| Library / API | Underlying Mechanism | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **`pyobjc-framework-Quartz` (`CGEvent`)** | Direct Apple Core Graphics C API | Full control over logical coordinates, double/triple clicks, drag, scroll wheel, modifier flags, and Unicode text injection; no external binary needed | Requires mapping key names to macOS `CGKeyCode` constants |
| **`cliclick`** (`brew install cliclick`) | Compiled Objective-C CLI over `CGEvent` | Very easy to test from shell | Extra subprocess overhead per click; less flexible for held keys/custom Unicode |
| **`pyautogui` / `pynput`** | Wrapper around `pyobjc-framework-Quartz` | Quick to start | Known quirks with macOS shortcuts (`hotkey`), Retina coordinate assumptions, and non-ASCII typing |

**Recommendation:** Use **`pyobjc-framework-Quartz` (`CGEvent`) directly** in `MacOSLocalDriver`. It eliminates third-party wrapper bugs while staying pure Python.

### Key Implementation Details (`Quartz` / `CGEvent`)

1. **Retina Logical Points vs. Backing Pixels (Critical Trap):**
   - `screencapture` outputs **physical backing pixels** (e.g., `3024 × 1964` at 2× Retina scale).
   - `CGEventCreateMouseEvent` expects **logical display points** (e.g., `1512 × 982`).
   - Query logical bounds via `Quartz.CGDisplayBounds(display_id)` and convert normalized `[0, 1000]` LLM coordinates directly into logical bounds. Never multiply by backing scale factor.

2. **Double-Click & Drag Events:**
   - macOS apps ignore two rapid single-click events unless `CGEventSetIntegerValueField(event, kCGMouseEventClickState, click_count)` is set (`1` on first click, `2` on second click, `3` on triple click).
   - Dragging requires `kCGEventLeftMouseDown` → interpolated `kCGEventLeftMouseDragged` steps (small 5–10 ms sleeps so macOS UI animations register the drag) → `kCGEventLeftMouseUp`.

3. **Typing Arbitrary Text vs. Keyboard Shortcuts:**
   - **Shortcuts (`Cmd+C`, `Cmd+Space`, `Ctrl+Tab`):** Use `CGEventCreateKeyboardEvent(source, virtual_keycode, key_down)` with `CGEventSetFlags(event, modifier_mask)` (`kCGEventFlagMaskCommand`, `kCGEventFlagMaskShift`, `kCGEventFlagMaskAlternate`, `kCGEventFlagMaskControl`).
   - **Arbitrary Text (including symbols, punctuation, or non-US/Japanese IME text):** Use `CGEventKeyboardSetUnicodeString` in small chunks (or clipboard paste via `pbcopy` + `Cmd+V` for long paragraphs), avoiding US-keyboard layout assumptions.

4. **Window Focus Behavior:**
   - macOS does not use focus-follows-mouse; clicking an inactive window often activates the window first. For background apps, clicking once focuses and a brief delay (or `NSRunningApplication` activation) ensures subsequent keystrokes land in the right app.

---

## 3. Required macOS Permissions (TCC)

Running `MacOSLocalDriver` requires granting two macOS Privacy & Security permissions to the host process (e.g., Terminal, iTerm2, VS Code, or the packaged Python app):

1. **Screen & System Audio Recording:**
   `System Settings → Privacy & Security → Screen & System Audio Recording`
2. **Accessibility:**
   `System Settings → Privacy & Security → Accessibility`

> **Gotcha:** After toggling either permission in System Settings, macOS requires **fully quitting and restarting** the terminal/host app before the permission takes effect. Also note that on macOS 15+, Screen Recording permissions periodically prompt for re-confirmation unless using modern `ScreenCaptureKit` flows.

---

## 4. Exact Limits of Software Mode (When to Switch to Phase 2 Hardware KVM)

macOS intentionally restricts synthetic software capture and input for security. You will hit these exact walls in Phase 1—which serves as a clear trigger to plug in a Phase 2 hardware IP-KVM:

| Scenario | Phase 1 (`MacOSLocalDriver`) | Phase 2 (IP-KVM Hardware) |
| :--- | :--- | :--- |
| **Lock Screen / Login Window / FileVault** | Blocked (no user session capture or `CGEvent`) | Works fully |
| **macOS Auth Dialogs (Touch ID / Admin Password / TCC Prompts)** | macOS blocks synthetic clicks on security dialogs | Works (USB HID keyboard/mouse accepted) |
| **Secure Input Mode** (password managers, Terminal with Secure Keyboard Entry, `sudo` prompts) | `CGEvent` keystrokes may be suppressed or ignored | Works fully |
| **macOS Recovery / Boot Picker / BIOS (non-Mac targets)** | Impossible (OS not booted) | Works fully |
| **Locked-Down Corporate / Client Machine** | Cannot install Python or grant TCC permissions | Zero software on target machine |
| **Apps Filtering Synthetic Input** (anti-cheat, some VDI/remote desktop clients) | `CGEvent` carries software-injected event source flags | Indistinguishable from physical USB HID |
| **Emergency Stop if OS Freezes** | Software hotkey cannot fire if WindowServer hangs | Physically unplug USB-C cable |

---

## 5. Quality-of-Life Tip: Dedicated Workspace / Virtual Display

When running a local agent on your own MacBook, it shares your active mouse cursor and keyboard focus. Two clean ways to stay productive while testing:
- **Short term (Phase 1):** Use `confirm` or `dry-run` mode + hot-corner fail-safe so the agent only touches the cursor while you watch.
- **Background testing (optional):** Pair with a virtual display (e.g., [BetterDisplay](https://github.com/waydabber/BetterDisplay)) or a lightweight macOS VM (e.g., [Tart](https://github.com/cirruslabs/tart) / [Lume](https://github.com/trycua/cua)) so the agent can practice clicking freely inside a sandboxed macOS desktop before touching your real workspace.
