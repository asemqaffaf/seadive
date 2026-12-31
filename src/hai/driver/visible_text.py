"""Read the text in a screenshot with the text recognition built into macOS. It runs on this Mac only.

Some apps do not report their content to macOS, e.g. the page in Word, games or remote screens.
What is written there can still be read and clicked this way.
"""

from __future__ import annotations

import re
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hai.driver.ax_items import ScreenItem

_VISION = "/System/Library/Frameworks/Vision.framework"
MIN_CONFIDENCE = 0.4
MAX_LINE_CHARS = 100
# An item this near (of the 1000 units down the screen) can be the same text.
SAME_LINE = 16.0

_lock = threading.Lock()
_classes: dict[str, Any] = {}


@dataclass(frozen=True)
class TextLine:
    """A line of text; the position is its middle, as a fraction of the picture from the top left."""

    text: str
    x: float
    y: float
    height: float = 0.0


def _vision() -> dict[str, Any]:
    with _lock:
        if not _classes:
            import objc  # type: ignore[import-not-found]

            found: dict[str, Any] = {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                objc.loadBundle("Vision", found, bundle_path=_VISION)
            _classes.update({name: found[name] for name in ("VNRecognizeTextRequest", "VNImageRequestHandler")})
        return _classes


def _run_text_request(handler: Any, vision: dict[str, Any]) -> list[TextLine]:
    request = vision["VNRecognizeTextRequest"].alloc().init()
    request.setRecognitionLevel_(0)  # Accurate; the fast level cannot read small text.
    request.setUsesLanguageCorrection_(False)
    done = handler.performRequests_error_([request], None)
    if not (done[0] if isinstance(done, tuple) else done):
        return []
    lines = []
    for result in request.results() or ():
        best = result.topCandidates_(1)[0]
        text = " ".join(str(best.string()).split())[:MAX_LINE_CHARS]
        if text and best.confidence() >= MIN_CONFIDENCE:
            box = result.boundingBox()  # Measured from the bottom left.
            x = box.origin.x + box.size.width / 2
            lines.append(TextLine(text, x, 1 - box.origin.y - box.size.height / 2, box.size.height))
    return without_thumbnails(lines)


def read_lines(image: bytes) -> list[TextLine]:
    """The lines of text in a picture, or an empty list if this Mac cannot read them."""
    try:
        from Foundation import NSData  # type: ignore[import-not-found]

        vision = _vision()
        data = NSData.dataWithBytes_length_(image, len(image))
        handler = vision["VNImageRequestHandler"].alloc().initWithData_options_(data, None)
        return _run_text_request(handler, vision)
    except Exception:
        return []


def read_lines_from_cgimage(cg_image: Any) -> list[TextLine]:
    """Read text directly from a Quartz CGImage with zero JPEG encode/decode overhead."""
    if cg_image is None:
        return []
    try:
        vision = _vision()
        handler = vision["VNImageRequestHandler"].alloc().initWithCGImage_options_(cg_image, None)
        return _run_text_request(handler, vision)
    except Exception:
        return []


def without_thumbnails(lines: Sequence[TextLine]) -> list[TextLine]:
    """Leave out a text that is there again much larger: the small one is a preview of the page, not the page."""
    largest: dict[str, float] = {}
    for line in lines:
        largest[_plain(line.text)] = max(line.height, largest.get(_plain(line.text), 0.0))
    return [line for line in lines if line.height * 1.8 >= largest[_plain(line.text)]]


def _plain(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def add_visible_text(items: Sequence[ScreenItem], lines: Sequence[ScreenItem]) -> list[ScreenItem]:
    """The items plus the lines of text that no item near them already mentions, top to bottom."""
    known = [(item.y, _plain(item.label + (item.state if item.is_field else ""))) for item in items]

    def _is_new(line: ScreenItem) -> bool:
        text = _plain(line.label)
        if len(text) < 2:
            return False  # Icons are often read as single letters.
        return not any(abs(y - line.y) <= SAME_LINE and label and (text in label or label in text) for y, label in known)

    return [*items, *sorted((line for line in lines if _is_new(line)), key=lambda line: (round(line.y / 6), line.x))]
