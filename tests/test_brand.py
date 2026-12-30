"""The app was called HAI before 0.3.0: files and keys from then stay in use."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from hai import paths
from hai.agent.shortcuts import small_talk
from hai.desktop import brand, keychain
from hai.desktop.bundle import BUNDLE_ID, app_info
from hai.desktop.window import SHOWN_BY_MACOS


def test_a_new_mac_gets_the_new_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert (paths.data_dir(), paths.config_dir()) == (tmp_path / ".seadive", tmp_path / ".config" / "seadive")


def test_folders_from_before_stay_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".hai").mkdir()
    (tmp_path / ".config" / "hai").mkdir(parents=True)
    assert (paths.data_dir(), paths.config_dir()) == (tmp_path / ".hai", tmp_path / ".config" / "hai")
    (tmp_path / ".seadive").mkdir()
    assert paths.data_dir() == tmp_path / ".seadive"


class _Security:
    kSecClass, kSecClassGenericPassword, kSecAttrService, kSecAttrAccount = "class", "password", "service", "account"
    kSecReturnData, kSecMatchLimit, kSecMatchLimitOne, kSecValueData = "return", "limit", "one", "value"

    def __init__(self) -> None:
        self.items: dict[tuple[str, str], bytes] = {("HAI", "claude"): b"old key"}

    def SecItemCopyMatching(self, query: dict[str, Any], _: None) -> tuple[int, bytes | None]:
        data = self.items.get((query["service"], query["account"]))
        return (0, data) if data is not None else (-25300, None)

    def SecItemDelete(self, query: dict[str, Any]) -> int:
        return 0 if self.items.pop((query["service"], query["account"]), None) else -25300

    def SecItemAdd(self, item: dict[str, Any], _: None) -> tuple[int, None]:
        self.items[item["service"], item["account"]] = item["value"]
        return 0, None


def test_a_key_from_before_still_works_until_it_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _Security()
    monkeypatch.setitem(sys.modules, "Security", fake)
    assert keychain.has_secret("claude") and keychain.load_secret("claude") == "old key"
    assert not keychain.has_secret("chatgpt") and keychain.load_secret("chatgpt") is None
    keychain.save_secret("claude", "new key")
    assert fake.items == {("Seadive", "claude"): b"new key"} and keychain.load_secret("claude") == "new key"
    keychain.save_secret("claude", "")
    assert not keychain.has_secret("claude")


def test_the_name_and_the_icon() -> None:
    info = app_info()
    assert info["CFBundleName"] == info["CFBundleExecutable"] == "Seadive" and BUNDLE_ID.endswith(".seadive")
    icon = brand.app_icon(128)
    assert icon.size == (128, 128) and icon.getpixel((0, 0))[3] == 0  # Transparent around the shape.
    red, _green, blue, alpha = icon.getpixel((72, 76))
    assert alpha == 255 and red > 200 > blue  # The orange arrow.


@pytest.mark.parametrize("said", ["hi Seadive", "thanks sea dive", "bye hai"])
def test_it_listens_to_its_name(said: str) -> None:
    assert small_talk(said)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_the_menu_bar_says_seadive_when_python_runs_the_app() -> None:
    code = (
        "from hai.desktop.window import SHOWN_BY_MACOS, _name_macos_app; _name_macos_app();"
        "from Foundation import NSBundle, NSProcessInfo; import json;"
        "info = NSBundle.mainBundle().infoDictionary();"
        "print(json.dumps([{key: info[key] for key in SHOWN_BY_MACOS}, NSProcessInfo.processInfo().processName()]))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    shown, process = json.loads(done.stdout)
    assert shown == {key: app_info()[key] for key in SHOWN_BY_MACOS}
    assert process == "Seadive"
    assert "Python" not in done.stdout
