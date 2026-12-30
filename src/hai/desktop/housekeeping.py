"""Keep Seadive's own records small: screenshots of old tasks, and the log."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

DEFAULT_KEEP_DAYS = 7
KEEP_DAYS_CHOICES = (1, 7, 30, 0)  # 0 keeps everything.
MAX_LOG_BYTES = 2_000_000
_SESSION = re.compile(r"(?:confirm|demo-dry-run|dry-run|super-access|supervised-auto)-(\d{8}-\d{6})-[0-9a-f]{4}")
_OWN_FILE = re.compile(r"audit\.jsonl|step_\d+_[a-z_]+\.(?:jpg|png)")


def delete_old_sessions(sessions_dir: Path, keep_days: int, now: float | None = None) -> int:
    """Delete the records of tasks older than this many days, and return how many.

    Only folders and files that Seadive named itself are touched. A folder with anything else in it stays.
    """
    if keep_days <= 0 or sessions_dir.is_symlink() or not sessions_dir.is_dir():
        return 0
    limit = (time.time() if now is None else now) - keep_days * 86_400
    deleted = 0
    for folder in sessions_dir.iterdir():
        match = _SESSION.fullmatch(folder.name)
        if match is None or folder.is_symlink() or not folder.is_dir():
            continue
        try:
            started = time.mktime(time.strptime(match[1], "%Y%m%d-%H%M%S"))
            if started >= limit:
                continue
            for file in folder.iterdir():
                if _OWN_FILE.fullmatch(file.name) and file.is_file() and not file.is_symlink():
                    file.unlink()
            folder.rmdir()  # Fails if anything else is in it.
            deleted += 1
        except (OSError, ValueError, OverflowError):
            continue
    return deleted


def trim_log(path: Path, max_bytes: int = MAX_LOG_BYTES) -> bool:
    """Keep only the newest half of a log that has become too long."""
    try:
        if path.is_symlink() or path.stat().st_size <= max_bytes:
            return False
        with open(path, "r+b") as log:
            log.seek(-max_bytes // 2, os.SEEK_END)
            log.readline()  # The rest of a line that was cut.
            newest = log.read()
            log.seek(0)
            log.write(newest)
            log.truncate()
        return True
    except OSError:
        return False
