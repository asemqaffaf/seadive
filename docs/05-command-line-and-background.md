# Command line and background

## Background: software first, hardware ready

Building custom USB-C HID + HDMI video capture hardware right away introduces unnecessary cost and electrical risk (especially when connecting to a MacBook). Instead, Seadive decouples the **LLM Vision-Action Agent** from the **Execution Driver**:

```text
                     ┌──────────────────────────────────────┐
                     │     LLM Vision-Action Agent / MCP    │
                     │  (Gemini / Claude / OpenAI / Local)  │
                     └──────────────────┬───────────────────┘
                                        │ Normalized actions (0..1000)
                                        │ + Safety / HITL Approval Layer
                     ┌──────────────────▼───────────────────┐
                     │      ComputerDriver Interface        │
                     │  capture() · click() · type() · ...  │
                     └───────┬──────────────────────┬───────┘
                             │                      │
               Phase 1 ($0)  ▼                      ▼  Phase 2 (Out-of-Band Hardware)
              ┌──────────────────────────┐   ┌───────────────────────────────┐
              │    MacOSLocalDriver      │   │  KVMDDriver / JetKVMDriver    │
              │  ScreenCaptureKit / CLI  │   │  HDMI Video In + USB-C HID    │
              │  Quartz CGEvent Input    │   │  (GL.iNet Comet / PiKVM /     │
              │  (Zero hardware cost)    │   │   JetKVM Mini / Custom PCB)   │
              └──────────────────────────┘   └───────────────────────────────┘
```

### When to Stay on Software vs. Move to Hardware KVM

| Capability | Phase 1: macOS Software ($0) | Phase 2: IP-KVM Hardware ($42–$275) |
| :--- | :---: | :---: |
| Control normal macOS apps & browsers | Yes | Yes |
| Native Retina crispness & zero extra cables | Yes | Depends on HDMI EDID (1080p–4K30) |
| Electrical risk to MacBook USB-C ports | **None** | Low *only* with proper power isolation |
| Zero software/permissions on target machine | No (needs TCC permissions) | **Yes** |
| Lock screen, FileVault, Recovery/BIOS, password dialogs | **Blocked by macOS** | **Yes** |
| Indistinguishable from physical keyboard/mouse | No (synthetic `CGEvent`) | **Yes** (real USB HID device) |
| Physical unplug kill switch | Software hotkey only | **Yes** |

## Research & Architecture Documents

| Document | Focus |
| :--- | :--- |
| [docs/01-architecture.md](01-architecture.md) | End-to-end architecture, pluggable `ComputerDriver` contract, normalized coordinate math across macOS/KVM/LLMs, and safety guardrails. |
| [docs/02-macos-software-driver.md](02-macos-software-driver.md) | Phase 1 macOS research: `ScreenCaptureKit` / `screencapture` (avoiding deprecated `CGWindowListCreateImage`), Quartz `CGEvent` input, Retina scaling, and TCC permissions. |
| [docs/03-kvm-hardware-research.md](03-kvm-hardware-research.md) | Phase 2 hardware research: USB-C HID MCU basics, why standalone AI boxes are IP-KVMs, MacBook electrical safety & galvanic isolation, live-verified KVM comparison, and API protocols. |
| [docs/04-llm-computer-use-research.md](04-llm-computer-use-research.md) | 2026 LLM Computer Use landscape (Gemini Computer Use GA, Claude Computer Use, OpenAI Responses CUA, local Apple Silicon MLX/Ollama VLMs), MCP integration, and token/latency optimization. |

## Phase 1 Quickstart (macOS `$0` Desktop App & CLI)

Install with [`uv`](https://docs.astral.sh/uv/) (Python 3.11+):

```bash
# Desktop app (native macOS WebKit window + floating HUD) + MCP + dev tools
uv sync --extra desktop --extra mcp --extra dev

# Launch the Seadive Desktop App directly:
uv run seadive app

# Or install a double-clickable Seadive.app into ~/Applications/Seadive.app (Spotlight-ready):
uv run seadive install-app --base-url "http://<lm-studio-ip>:1234/v1"
open ~/Applications/Seadive.app
```

You can also use the CLI directly (core driver + SafetyGate + optional Gemini/MCP):

```bash
uv sync --extra gemini --extra mcp
```

Verify permissions and Retina display scaling on your MacBook:

```bash
# 1. Check macOS Quartz, Accessibility, Screen Recording, and Retina scale factor
uv run seadive doctor

# 2. Test screenshot capture (works on macOS or with --driver mock on Linux)
uv run seadive screenshot --output sessions/test.jpg

# 3. Preview SafetyGate dry-run crosshair overlays without moving your real mouse
uv run seadive demo-dry-run --driver macos --audit-dir sessions/demo

# 4a. Run against LM Studio on your local network (zero extra deps, auto-detects loaded vision model)
export HAI_LLM_BASE_URL="http://<lm-studio-ip>:1234/v1"
uv run seadive models
uv run seadive run "Open Spotlight and launch Calculator" --provider lmstudio --mode dry-run
uv run seadive run "Open Spotlight and launch Calculator" --provider lmstudio --mode confirm

# 4b. Or run against Gemini Computer Use (requires `uv sync --extra gemini`)
export GEMINI_API_KEY="your-api-key"
uv run seadive run "Open Spotlight and launch Calculator" --provider gemini --mode confirm

# 5. Or expose the guarded driver as an MCP server over stdio
#    (defaults to dry-run; on macOS use --mode confirm --confirm-backend macos-dialog for out-of-band GUI approvals)
uv run seadive mcp --mode dry-run
uv run seadive mcp --mode confirm --confirm-backend macos-dialog
```

> **macOS Permissions:** Grant **Screen & System Audio Recording** and **Accessibility** to your terminal app in *System Settings → Privacy & Security*, then fully quit and reopen the terminal. Move your mouse to the top-left corner `(0, 0)` at any time to trigger the fail-safe abort.

## Phased Roadmap

- **Phase 0 — Research & Design (Done):** Documented architecture, driver contract, macOS caveats, MacBook-safe KVM hardware options, and 2026 LLM computer-use APIs.
- **Phase 1 — `$0` macOS Local Prototype (Implemented):** `ComputerDriver`, `MacOSLocalDriver` (`screencapture` + Quartz `CGEvent`), `MockDriver`, `SafetyGate` (`dry-run` crosshair overlays, `confirm`, `supervised-auto`, dHash stuck-loop detection, top-left fail-safe), `AgentLoop`, Gemini Computer Use provider, `hai` CLI, and MCP server.
- **Phase 2 — Hardware IP-KVM Adapter (Next):** Implement `KVMDDriver` (compatible with GL.iNet Comet / Comet Pro and PiKVM) and/or `JetKVMDriver` so the exact same agent can operate locked-down or headless machines out-of-band.
- **Phase 3 — Optional Custom Hardware / Enclosure:** Evaluate a dedicated USB-C DP Alt-Mode + HID hardware appliance once the agent workflow and safety requirements are proven.
