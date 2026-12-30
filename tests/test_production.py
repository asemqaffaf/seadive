"""What a released app needs: old records are deleted, crashes are noted, and a new user is guided."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hai.desktop import setup
from hai.desktop.config import DesktopConfig
from hai.desktop.controller import DesktopController
from hai.desktop.crash import CrashReports
from hai.desktop.housekeeping import delete_old_sessions, trim_log
from hai.desktop.updates import RELEASE_PAGE, newer_release

NOW = time.mktime((2026, 12, 29, 12, 0, 0, 0, 0, -1))


def _session(root: Path, name: str, *files: str) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    for file in files:
        (folder / file).write_text("x")
    return folder


def test_only_old_records_of_hai_are_deleted(tmp_path: Path) -> None:
    old = _session(tmp_path, "super-access-20261201-100000-ab12", "audit.jsonl", "step_001_open.jpg")
    new = _session(tmp_path, "super-access-20261228-100000-ab12", "audit.jsonl")
    others = [
        _session(tmp_path, "my holiday", "step_001_open.jpg"),
        _session(tmp_path, "confirm-20261201-100000-ab12-copy", "audit.jsonl"),
        _session(tmp_path, "confirm-20261201-100000-cd34", "audit.jsonl", "notes.txt"),
    ]
    outside = _session(tmp_path / "elsewhere", "x", "audit.jsonl")
    link = tmp_path / "confirm-20261201-100000-ffff"
    link.symlink_to(outside)

    assert delete_old_sessions(tmp_path, 7, now=NOW) == 1
    assert not old.exists() and new.exists() and link.is_symlink()
    assert all(folder.exists() for folder in others)
    assert (others[2] / "notes.txt").exists() and (outside / "audit.jsonl").exists()


def test_records_can_be_kept_forever(tmp_path: Path) -> None:
    old = _session(tmp_path, "confirm-20200101-100000-ab12", "audit.jsonl")
    assert delete_old_sessions(tmp_path, 0, now=NOW) == 0 and old.exists()


@pytest.mark.parametrize(("raw", "expected"), [(1, 1), (0, 0), (30, 30), (5, 7), (-1, 7), (True, 7), ("0", 7), (None, 7)])
def test_only_the_offered_times_are_accepted(raw: Any, expected: int) -> None:
    assert DesktopConfig.from_dict({"keep_days": raw}).keep_days == expected


def test_a_long_log_keeps_its_newest_lines(tmp_path: Path) -> None:
    log = tmp_path / "desktop.log"
    log.write_text("".join(f"line {i}\n" for i in range(1000)))
    assert trim_log(log, max_bytes=1000)
    lines = log.read_text().splitlines()
    assert lines[-1] == "line 999" and lines[0].startswith("line ") and log.stat().st_size <= 500
    assert not trim_log(log, max_bytes=1000)


def test_a_crash_leaves_a_report_without_what_the_user_typed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "excepthook", lambda *a: None)
    monkeypatch.setattr("faulthandler.enable", lambda file: None)
    first = CrashReports(tmp_path)
    first.start()
    try:
        raise ValueError(" ".join(("secret", "request")))
    except ValueError as exc:
        sys.excepthook(ValueError, exc, exc.__traceback__)
    second = CrashReports(tmp_path)
    second.start()
    assert second.last is not None
    report = second.last.read_text()
    assert "ValueError" in report and "Seadive " in report and "secret request" not in report
    assert (os.stat(second.current).st_mode & 0o077) == 0
    third = CrashReports(tmp_path)
    third.start()
    assert third.last is None  # Told once.


@pytest.mark.parametrize(
    ("tag", "url", "expected"),
    [
        ("v0.3.0", RELEASE_PAGE + "tag/v0.3.0", "0.3.0"),
        ("v0.10.0", RELEASE_PAGE + "tag/v0.10.0", "0.10.0"),
        ("v0.2.0", RELEASE_PAGE + "tag/v0.2.0", None),
        ("v0.1.9", RELEASE_PAGE + "tag/v0.1.9", None),
        ("nightly", RELEASE_PAGE, None),
        ("v9.0.0", "https://example.com/Seadive.zip", None),
    ],
)
def test_only_a_newer_release_of_this_project_is_offered(tag: str, url: str, expected: str | None) -> None:
    release = newer_release("0.2.0", fetch=lambda _: {"tag_name": tag, "html_url": url})
    assert (release or {}).get("version") == expected


def test_no_connection_is_no_update() -> None:
    def _offline(_: str) -> Any:
        raise OSError

    assert newer_release("0.2.0", fetch=_offline) is None


LOCAL = "http://localhost:1234/v1"


@pytest.mark.parametrize(
    ("url", "models", "has_lms", "step"),
    [
        (LOCAL, None, False, "get_lmstudio"),
        (LOCAL, None, True, "start_server"),
        (LOCAL, [], True, "download_model"),
        (LOCAL, [{"id": "x", "type": "embeddings"}, {"id": "y", "type": "llm"}], True, "download_model"),
        (LOCAL, [{"id": "x", "type": "vlm"}], True, None),
        ("http://192.168.0.5:8000/v1", [{"id": "x", "type": ""}], False, None),
        ("http://192.168.0.5:8000/v1", None, True, ""),
    ],
)
def test_the_next_step_for_the_model(url: str, models: Any, has_lms: bool, step: str | None) -> None:
    found = setup.next_model_step(url, models, has_lms)
    assert (found or {}).get("step") == step


def test_the_setup_runs_only_its_own_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup, "lms_command", lambda: Path("/x/lms"))
    ran: list[list[str]] = []

    def _run(command: list[str], **_: Any) -> Any:
        ran.append(command)
        return SimpleNamespace(returncode=0)

    assert setup.run_step("start_server", print, _run) is None
    assert setup.run_step("download_model", print, _run) is None
    assert setup.run_step("rm -rf /", print, _run) is not None
    assert ran == [["/x/lms", "server", "start"], ["/x/lms", "get", setup.MODEL_URL, "--yes"]]


def test_a_failed_step_is_told_and_can_be_tried_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup, "run_step", lambda step, open_url: "The download failed.")
    monkeypatch.setattr("hai.desktop.controller.list_server_models", lambda *a, **k: [])
    ctrl = DesktopController(config_path=tmp_path / "desktop.json", sessions_dir=tmp_path / "sessions")
    assert ctrl.run_setup_step("download_model")["ok"]
    for _ in range(100):
        status = ctrl.setup_status()
        if not status["busy"]:
            break
        time.sleep(0.01)
    assert status["error"] == "The download failed." and status["busy"] == ""


def test_cloud_keys_go_to_the_keychain_and_never_into_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stored: dict[str, str] = {}
    monkeypatch.setattr("hai.desktop.keychain.save_secret", lambda account, secret: stored.update({account: secret}))
    monkeypatch.setattr("hai.desktop.keychain.has_secret", lambda account: bool(stored.get(account)))
    ctrl = DesktopController(config_path=tmp_path / "desktop.json", sessions_dir=tmp_path / "sessions")
    for provider in ("claude", "chatgpt", "gemini"):
        result = ctrl.save_config({"cloud_key": f" key-{provider} ", "provider": provider})
        assert result["ok"] and result["has_cloud_key"] and stored[provider] == f"key-{provider}"
        assert "key-" not in (tmp_path / "desktop.json").read_text() and "key-" not in str(result)
    assert not ctrl.save_config({"cloud_key": "a\nb"})["ok"]
    # "Delete key" sends an empty key: only the key of that service goes away.
    result = ctrl.save_config({"cloud_key": "", "provider": "gemini"})
    assert result["ok"] and not result["has_cloud_key"]
    assert stored == {"claude": "key-claude", "chatgpt": "key-chatgpt", "gemini": ""}
    assert not ctrl.save_config({"cloud_key": "abc", "provider": "lmstudio"})["ok"]


def test_the_version_is_the_same_everywhere() -> None:
    import tomllib

    from hai import __version__

    root = Path(__file__).resolve().parents[1]
    assert tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"] == __version__
    locked = tomllib.loads((root / "uv.lock").read_text())["package"]
    assert next(p["version"] for p in locked if p["name"] == "seadive") == __version__
    assert f"## {__version__}" in (root / "CHANGELOG.md").read_text()


def test_the_release_check_compares_kinds_and_words() -> None:
    from hai.reliability import fits

    plan = [{"kind": "open_app", "name": "Google Chrome"}, {"kind": "answer"}]
    assert fits(plan, ("open_app chrome", "answer"))
    assert not fits(plan, ("open_app word", "answer")) and not fits(plan, ("open_app chrome",))
