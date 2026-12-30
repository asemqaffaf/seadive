# Phase 2 Research: Out-of-Band IP-KVM & USB-C HID Hardware

This document consolidates our hardware research for graduating Seadive from a local macOS script to a **safe, zero-target-software hardware device** that sees the screen and emulates a real USB-C keyboard and mouse.

---

## 1. Hardware Fundamentals: From Bare USB-C HID to IP-KVM

### Why Flash Memory Alone Cannot Act as a Keyboard/Mouse
Flash memory is passive storage and cannot speak the USB protocol. Any USB-C keyboard/mouse emulator requires an active **microcontroller (MCU) with a native USB peripheral** running firmware (even ordinary USB flash drives have a controller chip inside).

- **Flash memory actually needed:**
  - Pure C/C++ USB Composite HID firmware (TinyUSB): **16 KB – 128 KB** (fits inside an MCU's internal flash—no separate flash IC required).
  - Wi-Fi / BLE stacks (e.g., ESP32-S3) or CircuitPython: **2 MB – 4 MB**.
- **Minimal custom USB-C HID PCB BOM:**
  1. USB-C connector + **two `5.1 kΩ` pull-down resistors** (`CC1` and `CC2` to GND so USB-C hosts supply 5 V).
  2. Native-USB MCU with internal flash (e.g., `STM32F072`, `CH32X035`, `RP2354`, `nRF52840`, or `ESP32-S3FH4R2`).
  3. 3.3 V LDO regulator (unless integrated) + decoupling capacitors + USB ESD diode (`USBLC6-2SC6`) + `BOOT` recovery pad.
- **Why Absolute Mouse HID is Essential for LLMs:**
  Relative mouse reports (`dx, dy`) suffer from OS pointer acceleration drift. A USB HID **Absolute Pointer** maps screen coordinates linearly (`[-32768, 32767]` in PiKVM/KVMD or `[0, 32767]` in standard HID digitizers), letting an LLM click exact coordinates reliably.

### Why a Standalone Screen-Reading Box Is an IP-KVM
A bare microcontroller cannot ingest HDMI or DisplayPort video (hundreds of MB/s). Capturing a target computer's display out-of-band requires:
1. **Video Capture ("Eyes"):** HDMI-to-CSI bridge (`TC358743`) or USB UVC HDMI capture (`MS2130` / `MS2131`), or a single-cable USB-C DisplayPort Alt-Mode bridge.
2. **Compute + Networking:** A compact Linux SoC/SBC with Wi-Fi or Ethernet to grab frames and talk to an LLM API.
3. **USB HID Output ("Hands"):** USB OTG gadget mode emulating Keyboard + Absolute Mouse.

Together, **Keyboard + Video + Mouse over IP** is an **IP-KVM**. Rather than designing a custom high-speed PCB for v1, starting with an open-source, electrically safe IP-KVM lets us build and validate the LLM agent immediately.

---

## 2. MacBook Electrical Safety Guide (Critical)

MacBook USB-C / Thunderbolt ports are tightly integrated with the logic board's USB-C PD controllers. Protecting the MacBook is a hard requirement:

1. **Prevent USB 5 V Back-Powering (#1 Hazard):**
   - Many bare DIY SBCs (e.g., Raspberry Pi Zero 2 W, Radxa ZERO 3W) tie their USB OTG 5 V (`VBUS`) pin directly to the board's 5 V power rail.
   - Plugging an external 5 V power adapter *and* a MacBook into the board simultaneously can back-feed power into the MacBook's USB-C port.
2. **Safe Ways to Connect to a MacBook:**
   - **Best Turnkey Option:** Use an enclosed commercial IP-KVM with **physically separated dedicated Power USB-C and Target HID USB-C ports** (e.g., GL.iNet Comet / Comet Pro, PiKVM V4).
   - **Galvanic USB Isolator (Gold Standard for DIY HID):** Place an isolator such as the [Adafruit USB Isolator (#2107, $34.95)](https://www.adafruit.com/product/2107) (Analog Devices `ADuM`-based) inline on the HID cable between the DIY board and the MacBook.
     - Electrically isolates both ground and 5 V power (blocks back-powering, ground loops, and surges).
     - **Speed caveat:** Supports Low Speed (1.5 Mbps) and Full Speed (**12 Mbps**) only—ideal for **Keyboard + Mouse HID**, *never* put it on 480 Mbps High-Speed USB video capture or virtual storage drives.
   - **Data/Power Splitter for Raspberry Pi:** Use the official [PiKVM USB PowerData Splitter (~$14–$15)](https://pikvm.org/buy/) so external 5 V powers the Pi while only `D+/D-/GND` reach the MacBook.
3. **Video Connection to MacBook:**
   - Use a reputable **USB-C to HDMI adapter/cable** (Apple, Anker, UGREEN) into the KVM's HDMI input.
   - **Extend vs. Mirror:** Because a MacBook has its own built-in screen, setting macOS Display preferences to **Extend Display** gives the AI agent its own dedicated virtual monitor without hijacking your primary desktop; **Mirror** lets the AI see and operate your main desktop directly.
4. **Network Security Rule:**
   - **Never expose an IP-KVM directly to the public internet.** Keep it on a local LAN or private **Tailscale** tailnet, change default passwords immediately, and disable optional vendor cloud relays if not needed.

---

## 3. Verified Hardware Comparison (Checked Dec 2026)

### Enclosed / Turnkey IP-KVMs (Recommended for MacBook Safety)

| Device | Verified Price | Video & Pass-Through | Connectivity & OS | Programmatic API for LLM | MacBook / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[GL.iNet Comet Pro (GL-RM10)](https://www.gl-inet.com/en-us/products/gl-rm10)** | **$179.99** | 4K@30fps + **HDMI pass-through** (30–60 ms) | Dual-band **Wi-Fi 6** *(Japan Giteki certified)* + 1 GbE, Linux 6.1, 32 GB eMMC, 2.22" touchscreen w/ PIN lock | **PiKVM-compatible `kvmd`** REST + WebSocket (`/api/streamer/snapshot`, `/api/ws`) | Dedicated 5 V/2 A PD Power port separated from Target USB-C HID port; 2-year warranty. |
| **[GL.iNet Comet (GL-RM1)](https://www.gl-inet.com/en-us/products/gl-rm1)** | **~$90** *(~¥17,099 Amazon JP)* | 4K@30fps (no pass-through) | 1 GbE Ethernet *(no Wi-Fi)*, Linux + `kvmd` | **PiKVM-compatible `kvmd`** REST + WebSocket | Best budget polished hardware if Ethernet is fine. (`GL-RM1PE` adds PoE for ~$130.) |
| **[JetKVM Mini W](https://jetkvm.com/jetkvm-mini)** *(Wi-Fi)* / Mini *(Eth)* | **$42** *(Wi-Fi)* / **$39** *(Eth)* | 1080p@30fps or 720p@60fps (`ESP32-P4X`) | Wi-Fi 6 (`ESP32-C5`) or RJ45, aluminum body + tiny display, Tailscale | **MIT Open-Source** (`jetkvm/mini` ESP-IDF, WebRTC / local web UI / MQTT) | Note: both USB-C ports accept power—power from one side only or isolate if using external USB-C power. |
| **[PiKVM V4 Mini](https://pikvm.org/products/)** / V4 Plus ([Buy](https://pikvm.org/buy/)) | **$234–$275** *(Mini)* / **$326–$385** *(Plus)* | 1920×1200@60fps *(Plus adds HDMI pass-through)* | Raspberry Pi CM4, Wi-Fi + 1 GbE, hardware watchdog, display | **Official PiKVM `kvmd` HTTP + WebSocket API** (gold standard) | Most mature open-source KVM API & documentation; industrial-grade reliability. |
| **[Sipeed NanoKVM-Go](https://sipeed.com/nanokvm-go)** *(Reference)* | **$79** pre-order *(Go+ $109; currently Coming Soon)* | Up to 4K@30–45fps over **single USB-C cable** (DP Alt-Mode + HID) | Dual-band Wi-Fi 6, 1.83" touchscreen, NPU, PD pass-through | Open platform + MCP / AI API | Great architectural reference for a future v3 single-cable custom USB-C product. (Classic [NanoKVM Wiki](https://wiki.sipeed.com/hardware/en/kvm/NanoKVM/introduction.html) / [GitHub](https://github.com/sipeed/NanoKVM).) |

### DIY SBC Reference Builds (Use Only with Power Isolation on MacBook)

| Build | Core Parts (Live-Verified) | Approx. Cost (w/o Isolator) | Key Gotcha |
| :--- | :--- | :--- | :--- |
| **Dual-USB-C Loop-Through Build** | [Radxa ZERO 3W](https://arace.tech/products/radxa-zero-3w) ($25.90 in stock, 1 GB/no eMMC, dual USB-C: USB 2.0 OTG + USB 3.0 Host, Wi-Fi 6) + `MS2130` / `MS2131` USB 3.0 HDMI capture ($10–$25) | ~$45–$55 *(+ $35 isolator)* | Must block/isolate `VBUS` on USB 2.0 OTG port when connecting to a MacBook. |
| **Compact Pi Zero + CSI Build** | [Raspberry Pi Zero 2 W](https://www.raspberrypi.com/products/raspberry-pi-zero-2-w/) ([Adafruit](https://www.adafruit.com/product/5291) / [Switch Science](https://www.switch-science.com/products/7600)) + [Waveshare HDMI-to-CSI (`TC358743XBG`, $24.99)](https://www.waveshare.com/hdmi-to-csi-adapter.htm) | ~$45–$50 *(+ $15–$35 splitter/isolator)* | Requires the [Pi Zero specific FFC camera cable](https://www.waveshare.com/raspberry-pi-zero-v1.3-camera-cable.htm); CSI keeps the single USB OTG port free for HID. |

---

## 4. Target Phase 2 Control Protocol: PiKVM / GL.iNet `kvmd` API

Because **PiKVM V4**, **GL.iNet Comet (`GL-RM1`)**, **GL.iNet Comet Pro (`GL-RM10`)**, and **DIY Raspberry Pi + PiKVM OS** all speak the same `kvmd` API ([PiKVM HTTP API Reference](https://docs.pikvm.org/api/)), implementing a single `KVMDDriver` unlocks the entire ecosystem:

### Core Endpoints Mapped to `ComputerDriver`
- **Authentication:** `POST /api/auth/login` (`user`, `passwd`) → returns `auth_token` cookie (or per-request headers `X-KVMD-User` / `X-KVMD-Passwd`).
- **Screenshot (`screenshot()`):** `GET /api/streamer/snapshot` → returns JPEG frame directly.
- **Absolute Mouse Move (`move_mouse()`):**
  - HTTP: `POST /api/hid/events/send_mouse_move?to_x=<int>&to_y=<int>`
  - Range: **signed 16-bit `[-32768, 32767]`** (`(-32768, -32768)` = top-left, `(0, 0)` = center, `(32767, 32767)` = bottom-right).
- **Mouse Click (`click()`):** `POST /api/hid/events/send_mouse_button?button=left&state=1` (then `state=0`).
- **Scroll (`scroll()`):** `POST /api/hid/events/send_mouse_wheel?delta_x=0&delta_y=<int>`.
- **Single Key / Shortcuts (`press_key()`, `hotkey()`):** `POST /api/hid/events/send_key?key=<WebKeyCode>&state=<1|0>` (uses W3C `KeyboardEvent.code` strings such as `MetaLeft`, `KeyC`, `Enter`; supports `finish=1` to auto-release safely).
- **Text Typing (`type_text()`):** `POST /api/hid/print` (body = plain text; supports `keymap`, `slow`, `delay`).
- **Low-Latency Session & Reset:** WebSocket `/api/ws` keeps the video streamer warm and accepts real-time HID JSON events; `POST /api/hid/reset` acts as `release_all()`.

### Hardware Recommendation When Graduating to Phase 2
1. **Best Overall MacBook-Safe Choice (Wi-Fi + Japan Giteki + Pass-Through + `kvmd` API):** **GL.iNet Comet Pro (`GL-RM10`, $179.99)** — or **GL.iNet Comet (`GL-RM1`, ~$90)** if Ethernet is fine.
2. **Lowest-Cost Open-Source Hardware:** **JetKVM Mini W ($42)** (requires writing a `JetKVMDriver` adapter and careful single-port power wiring).
3. **Most Mature Open-Source API / Server-Grade:** **PiKVM V4 Mini ($234–$275)**.
