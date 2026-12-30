# Builds dist/Seadive.app with PyInstaller. Run packaging/build.sh instead of using this directly.
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT / "src"))
from hai.desktop.bundle import BUNDLE_ID, BUNDLE_VERSION, app_info  # noqa: E402

analysis = Analysis(
    [str(ROOT / "packaging" / "seadive_app.py")],
    pathex=[str(ROOT / "src")],
    datas=[
        (str(ROOT / "src" / "hai" / "desktop" / "ui"), "hai/desktop/ui"),
        (str(ROOT / "build" / "licenses.txt"), "."),
        *copy_metadata("google-genai"),
        *copy_metadata("anthropic"),
    ],
    hiddenimports=["google.genai", "anthropic", "webview.platforms.cocoa", "Speech", "AVFoundation", "Security", *collect_submodules("hai")],
    excludes=["tkinter", "test", "pytest", "numpy", "mcp"],
)
exe = EXE(PYZ(analysis.pure), analysis.scripts, [], exclude_binaries=True, name="Seadive", console=False, target_arch=None,
    codesign_identity=os.environ.get("SIGN_ID"), entitlements_file=str(ROOT / "packaging" / "entitlements.plist") if os.environ.get("SIGN_ID") else None)
collected = COLLECT(exe, analysis.binaries, analysis.datas, name="Seadive")
app = BUNDLE(
    collected,
    name="Seadive.app",
    icon=str(ROOT / "build" / "AppIcon.icns"),
    bundle_identifier=BUNDLE_ID,
    version=BUNDLE_VERSION,
    info_plist={**app_info(), "CFBundleIconFile": "AppIcon.icns"},
)
