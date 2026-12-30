"""Make the icon and the list of licenses that the app needs, in build/."""

from __future__ import annotations

import sys
from importlib.metadata import distributions
from pathlib import Path

from hai.desktop.bundle import _build_icns

_NOT_IN_THE_APP = {"seadive", "pip", "pyinstaller", "pyinstaller-hooks-contrib", "pytest", "setuptools", "wheel"}


def _licenses() -> str:
    own = (Path(__file__).resolve().parents[1] / "LICENSE").read_text(encoding="utf-8")
    source = "Seadive, Copyright (c) 2026 Asem Qaffaf. The source code is at https://github.com/asemqaffaf/seadive."
    parts = [f"{source}\n\n{own}\n{'=' * 70}\nSeadive uses the software below.\n"]
    for dist in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = dist.metadata["Name"]
        if name.lower() in _NOT_IN_THE_APP:
            continue
        kind = dist.metadata.get("License-Expression") or dist.metadata.get("License") or ""
        parts.append(f"{'=' * 70}\n{name} {dist.version}  {kind.splitlines()[0] if kind else ''}\n{dist.metadata.get('Home-page') or ''}\n")
        for file in dist.files or []:
            if "dist-info" in str(file) and any(word in file.name.upper() for word in ("LICENSE", "LICENCE", "COPYING", "NOTICE")):
                parts.append(Path(str(file.locate())).read_text(encoding="utf-8", errors="replace"))
    python = Path(sys.base_prefix) / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt"
    if python.is_file():
        parts.append(f"{'=' * 70}\nPython {sys.version.split()[0]}\n{python.read_text(encoding='utf-8', errors='replace')}")
    return "\n".join(parts)


if __name__ == "__main__":
    build = Path(sys.argv[1])
    build.mkdir(parents=True, exist_ok=True)
    if _build_icns(build).suffix != ".icns":
        raise SystemExit("The icon could not be made.")
    (build / "licenses.txt").write_text(_licenses(), encoding="utf-8")
