"""Build a native double-clickable macOS `Seadive.app` bundle for Spotlight & Applications."""

from __future__ import annotations

import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

from hai import __version__
from hai.desktop.brand import app_icon
from hai.safety.gate import SafetyAbortError

BUNDLE_ID = "io.github.asemqaffaf.seadive"
BUNDLE_VERSION = __version__


def default_app_bundle_dest() -> Path:
    """Default per-user macOS Applications location (`~/Applications/Seadive.app`)."""
    return Path.home() / "Applications" / "Seadive.app"


def _build_icns(resources_dir: Path) -> Path:
    """Write AppIcon.png and, on macOS when `iconutil` is available, compile AppIcon.icns."""
    png_path = resources_dir / "AppIcon.png"
    base_icon = app_icon(1024)
    base_icon.save(png_path, format="PNG")

    iconutil = shutil.which("iconutil")
    if sys.platform != "darwin" or not iconutil:
        return png_path

    icns_path = resources_dir / "AppIcon.icns"
    with tempfile.TemporaryDirectory(prefix="hai_icon_") as tmp:
        iconset = Path(tmp) / "AppIcon.iconset"
        iconset.mkdir(parents=True, exist_ok=True)
        for sz in (16, 32, 128, 256, 512):
            resized = base_icon.resize((sz, sz), Image.Resampling.LANCZOS)
            resized.save(iconset / f"icon_{sz}x{sz}.png", format="PNG")
            if sz <= 512:
                hi = base_icon.resize((sz * 2, sz * 2), Image.Resampling.LANCZOS)
                hi.save(iconset / f"icon_{sz}x{sz}@2x.png", format="PNG")
        proc = subprocess.run(
            [iconutil, "-c", "icns", str(iconset), "-o", str(icns_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and icns_path.exists():
            return icns_path
    return png_path


def _resolve_bundle_path(dest: Path) -> Path:
    expanded = dest.expanduser()
    if expanded.is_symlink():
        raise SafetyAbortError(f"Refusing to install into symlinked path: {expanded}")
    if expanded.suffix.lower() != ".app":
        expanded = expanded / "Seadive.app"
    if expanded.is_symlink():
        raise SafetyAbortError(f"Refusing to overwrite symlinked app bundle: {expanded}")
    return expanded


def app_info() -> dict[str, object]:
    """What macOS has to know about Seadive, for the development app and the standalone one."""
    return {
        "CFBundleName": "Seadive",
        "CFBundleDisplayName": "Seadive",
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleVersion": BUNDLE_VERSION,
        "CFBundleShortVersionString": BUNDLE_VERSION,
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "Seadive",
        "NSHumanReadableCopyright": "© 2026 Asem Qaffaf. Free software under the GPL-3.0 license.",
        "LSMinimumSystemVersion": "14.5",
        "NSHighResolutionCapable": True,
        "NSScreenCaptureUsageDescription": "Seadive looks at the screen to do what you ask.",
        "NSAppleEventsUsageDescription": "Seadive works with other apps to do what you ask.",
        "NSMicrophoneUsageDescription": "Seadive listens while the microphone in its bar is on, so you can speak your request.",
        "NSSpeechRecognitionUsageDescription": "Seadive turns your speech into text on this Mac.",
    }


def build_macos_app_bundle(
    dest: Path | None = None,
    *,
    python_executable: Path | None = None,
    working_dir: Path | None = None,
    overwrite: bool = True,
) -> Path:
    """Create a self-contained macOS `.app` bundle launching `python -m hai.desktop`."""
    bundle_dir = _resolve_bundle_path(dest if dest is not None else default_app_bundle_dest())
    if bundle_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Bundle already exists: {bundle_dir}")
        shutil.rmtree(bundle_dir)

    contents = bundle_dir / "Contents"
    macos_dir = contents / "MacOS"
    resources_dir = contents / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    icon_file = _build_icns(resources_dir)

    plist_data = {**app_info(), "CFBundleIconFile": icon_file.stem}
    with open(contents / "Info.plist", "wb") as fp:
        plistlib.dump(plist_data, fp)

    # Preserve virtualenv symlink path (do NOT call .resolve() on sys.executable, which dereferences
    # `.venv/bin/python` out of the venv to the base interpreter where `hai` / `pywebview` aren't installed).
    raw_py = python_executable if python_executable is not None else Path(sys.executable)
    py_exe = Path(os.path.abspath(os.path.expanduser(str(raw_py))))
    venv_bin = py_exe.parent
    cwd_path = (working_dir if working_dir is not None else Path.cwd()).resolve()

    launcher_script = "\n".join(
        [
            "#!/bin/sh",
            "set -eu",
            "umask 077",
            'LOG_DIR="$HOME/Library/Logs/Seadive"',
            'mkdir -p "$LOG_DIR"',
            'chmod 700 "$LOG_DIR" 2>/dev/null || true',
            f'export PATH={shlex.quote(f"/opt/homebrew/bin:/usr/local/bin:{venv_bin}:/usr/bin:/bin:/usr/sbin:/sbin")}',
            f"cd {shlex.quote(str(cwd_path))} 2>/dev/null || true",
            f'exec {shlex.quote(str(py_exe))} -m hai.desktop >> "$LOG_DIR/desktop.log" 2>&1',
            "",
        ]
    )
    launcher_path = macos_dir / "Seadive"
    launcher_path.write_text(launcher_script, encoding="utf-8")
    os.chmod(launcher_path, 0o755)
    return bundle_dir
