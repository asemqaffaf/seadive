"""Module entrypoint for `python -m hai.desktop` (used by Seadive.app bundle)."""

from __future__ import annotations

from hai.desktop.window import main

if __name__ == "__main__":
    raise SystemExit(main())
