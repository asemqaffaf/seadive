"""Start of the standalone Seadive.app: what the shell script of the development app does, and a self-test."""

from __future__ import annotations

import importlib
import json
import os
import sys


def _self_test() -> int:
    """Check that everything Seadive loads later is inside the app. Used before every release."""
    from hai import __version__
    from hai.desktop.window import load_ui_html

    needed = (
        "ApplicationServices", "AVFoundation", "Quartz", "Security", "Speech", "WebKit",
        "PIL.Image", "google.genai", "anthropic", "webview.platforms.cocoa",
    )  # fmt: skip
    missing = []
    for name in needed:
        try:
            importlib.import_module(name)
        except Exception as exc:
            missing.append(f"{name}: {type(exc).__name__}: {exc}")
    page = load_ui_html()
    result = {"version": __version__, "missing": missing, "page": "__HAI_" not in page and len(page) > 10_000}
    print(json.dumps(result))
    return 0 if not missing and result["page"] else 1


def _log_to_file() -> None:
    from hai.paths import log_dir

    folder = log_dir()
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    log = os.open(folder / "desktop.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(log, 1)
    os.dup2(log, 2)
    sys.stdout = open(1, "w", buffering=1, closefd=False)
    sys.stderr = open(2, "w", buffering=1, closefd=False)


if __name__ == "__main__":
    os.umask(0o077)
    if "--self-test" in sys.argv:
        raise SystemExit(_self_test())
    _log_to_file()
    from hai.desktop.window import main

    raise SystemExit(main())
