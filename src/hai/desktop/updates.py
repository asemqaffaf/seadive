"""Look for a newer release of Seadive. It only tells the user; it never downloads or installs anything."""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable
from typing import Any

from hai import __version__

RELEASES_API = "https://api.github.com/repos/asemqaffaf/seadive/releases/latest"
RELEASE_PAGE = "https://github.com/asemqaffaf/seadive/releases/"


def _parts(version: str) -> tuple[int, ...] | None:
    match = re.fullmatch(r"v?(\d{1,4})\.(\d{1,4})\.(\d{1,4})", version.strip())
    return tuple(int(part) for part in match.groups()) if match else None


def _fetch(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "Seadive", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=10) as reply:
        return json.loads(reply.read(1_000_000))


def newer_release(current: str = __version__, fetch: Callable[[str], Any] = _fetch) -> dict[str, str] | None:
    """The version and page of a newer release, or None if there is none or it cannot be read."""
    try:
        release = fetch(RELEASES_API)
        version, page = str(release["tag_name"]), str(release["html_url"])
    except Exception:
        return None  # Offline, or no release yet.
    latest, own = _parts(version), _parts(current)
    if latest is None or own is None or latest <= own or not page.startswith(RELEASE_PAGE):
        return None
    return {"version": version.lstrip("v"), "url": page}
