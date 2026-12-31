"""List the buttons, fields and texts of the window in front, as macOS Accessibility reports them.

This works the same way in almost every app, so Seadive needs no knowledge of a particular one. The
model picks an item from the list instead of guessing its position on a screenshot.
"""

from __future__ import annotations

import os
import re
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

from hai.driver.front_app import focused_app

SCAN_LIMIT_SEC = 1.2
MAX_DEPTH = 45
MAX_LABEL_CHARS = 80
MAX_ROW_CHARS = 140
MAX_CELLS = 60  # Per row
MAX_HIDDEN = 150
MAX_COUNTED_ROWS = 20000  # A spreadsheet reports a million.
MAX_ROWS = 400  # A longer list only tells what is visible.
# An app with fewer items than this may be built on web technology that reports nothing until asked.
FEW_ITEMS = 8

_FIELDS = {"AXTextField": "field", "AXTextArea": "text area", "AXComboBox": "field", "AXSearchField": "search field"}
_CLICKABLE = {
    "AXButton": "button", "AXLink": "link", "AXCheckBox": "checkbox", "AXRadioButton": "option",
    "AXPopUpButton": "popup menu", "AXMenuButton": "menu button", "AXTab": "tab", "AXCell": "cell", "AXRow": "row",
    "AXMenuItem": "menu item", "AXMenuBarItem": "menu", "AXDisclosureTriangle": "expander", "AXSwitch": "switch",
    "AXSlider": "slider", "AXIncrementor": "stepper", "AXColorWell": "color", **_FIELDS,
}  # fmt: skip
_READABLE = {"AXStaticText": "text", "AXHeading": "heading", "AXImage": "image"}
_ATTRIBUTES = (
    "AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXValue", "AXPlaceholderValue", "AXHelp", "AXPosition",
    "AXSize", "AXEnabled", "AXFocused", "AXSelected", "AXVisibleChildren", "AXChildren", "AXVisibleRows",
)  # fmt: skip


@dataclass(frozen=True)
class ScreenItem:
    """One item of the window in front. The position is its middle, normalized to 0-1000.

    An item that is scrolled out of view has the position to scroll at, and in `scroll` how far (down is positive).
    """

    kind: str
    label: str
    x: float
    y: float
    state: str = ""
    scroll: int = 0
    from_picture: bool = False
    width: float = field(default=0.0, compare=False)

    @property
    def is_field(self) -> bool:
        return self.kind in _FIELDS.values()

    @property
    def is_clickable(self) -> bool:
        return self.kind not in _READABLE.values() and self.kind != "window title"


def _clean(value: Any) -> str:
    return " ".join(value.split())[:MAX_LABEL_CHARS] if isinstance(value, str) else ""


@dataclass
class _Table:
    """What is known about a table while its rows are read, top to bottom."""

    width: int = 0  # Number of columns in use
    ended: bool = False  # An empty row was listed, for adding something
    columns: tuple[str, ...] = ()  # Names such as A, B, C, if the first row holds only names


def _state(role: str, values: dict[str, Any], label: str) -> str:
    parts = []
    value = values.get("AXValue")
    if role in ("AXCheckBox", "AXSwitch", "AXRadioButton") and isinstance(value, (bool, int, float)):
        parts.append("on" if value else "off")
    elif role in _FIELDS or role in ("AXPopUpButton", "AXSlider", "AXIncrementor"):
        text = _clean(value) if isinstance(value, str) else ("" if value is None else str(value))
        if text and text != label:
            parts.append(f'contains "{text}"')
        elif not text and role in _FIELDS:
            parts.append("empty")
    if values.get("AXSelected") is True:
        parts.append("selected")
    if values.get("AXFocused") is True:
        parts.append("focused")
    # Spreadsheets say this of every cell, and PowerPoint of the texts on a slide.
    if values.get("AXEnabled") is False and role not in ("AXCell", "AXRow", "AXTextArea"):
        parts.append("disabled")
    return ", ".join(parts)


class _Reader:
    def __init__(self, ax: Any, bounds: Any, deadline: float) -> None:
        self.ax, self.bounds, self.deadline = ax, bounds, deadline
        self._error_type = getattr(ax, "kAXValueAXErrorType", 5)

    def one(self, element: Any, attribute: str) -> Any:
        err, value = self.ax.AXUIElementCopyAttributeValue(element, attribute, None)
        return value if err == 0 else None

    def many(self, element: Any) -> dict[str, Any]:
        err, values = self.ax.AXUIElementCopyMultipleAttributeValues(element, _ATTRIBUTES, 0, None)
        if err != 0 or values is None:
            return {}
        return {name: value for name, value in zip(_ATTRIBUTES, values, strict=False) if not self._is_error(value)}

    def count(self, element: Any, attribute: str) -> int:
        try:
            err, number = self.ax.AXUIElementGetAttributeValueCount(element, attribute, None)
            return int(number) if err == 0 else 0
        except Exception:
            return 0

    def _is_error(self, value: Any) -> bool:
        if value is None:
            return True
        try:
            return self.ax.AXValueGetType(value) == self._error_type
        except Exception:
            return False

    def rect(self, values: dict[str, Any]) -> tuple[float, float, float, float] | None:
        """Left, top, width and height in screen points."""
        position, size = values.get("AXPosition"), values.get("AXSize")
        if position is None or size is None:
            return None
        ok, point = self.ax.AXValueGetValue(position, self.ax.kAXValueCGPointType, None)
        ok2, extent = self.ax.AXValueGetValue(size, self.ax.kAXValueCGSizeType, None)
        return (point.x, point.y, extent.width, extent.height) if ok and ok2 else None

    def content(self, values: dict[str, Any], depth: int = 0) -> tuple[str, str, bool]:
        """The text shown in a cell, its name, and whether it is selected."""
        value = values.get("AXValue")
        text = _clean(value) or (str(value) if type(value) in (int, float) else "")
        name = _clean(values.get("AXTitle")) or _clean(values.get("AXDescription"))
        selected = values.get("AXSelected") is True
        if values.get("AXRole") in ("AXStaticText", "AXTextField", "AXHeading"):
            text = text or name
        if text or values.get("AXRole") in ("AXButton", "AXImage", "AXCheckBox") or depth > 4:
            return text, name, selected
        parts: list[str] = []
        for child in list(values.get("AXChildren") or ())[:12]:
            if time.monotonic() > self.deadline:
                break
            inner, inner_name, inner_selected = self.content(self.many(child), depth + 1)
            name, selected = name or inner_name, selected or inner_selected
            if inner and inner not in parts:
                parts.append(inner)
        return " ".join(parts), name, selected

    def row(self, values: dict[str, Any], clip: tuple[float, float, float, float], table: _Table) -> list[ScreenItem]:
        """A row as one item with the text of its cells, and the cells themselves if there are several."""
        cells: list[tuple[str, str, bool, float, float]] = []
        for cell in list(values.get("AXChildren") or ())[: table.width if table.ended else MAX_CELLS]:
            if time.monotonic() > self.deadline:
                break
            inside = self.many(cell)
            if shown := _overlap(rect, clip) if (rect := self.rect(inside)) else None:
                cells.append((*self.content(inside), *self.middle(shown)))
        if not cells:
            return []
        filled = [i for i, cell in enumerate(cells) if cell[0]]
        selected = values.get("AXSelected") is True
        items: list[ScreenItem] = []
        if filled:
            table.width = max(table.width, filled[-1] + 1)
            texts = [text or (name if i == 0 else "") for i, (text, name, *_) in enumerate(cells[: table.width])]
            label = " | ".join(texts).strip(" |")[:MAX_ROW_CHARS]
            items.append(ScreenItem("row", label, cells[0][3], cells[0][4], "selected" if selected else ""))
        elif table.width and table.ended:
            return []
        elif table.width:
            table.ended = True
        if not filled and not table.width and len(cells) > 1:
            table.columns = tuple(name for _, name, *_ in cells)
            return [ScreenItem("column", cell[1], cell[3], cell[4]) for cell in cells[1:] if cell[1]]
        if len(cells) > 1:
            row_name = "" if cells[0][0] else cells[0][1]
            for i, (text, name, marked, x, y) in enumerate(cells[: table.width or MAX_CELLS]):
                if i == 0 and row_name and table.width:
                    continue  # The number of the row, which is what the row item clicks.
                if not name and row_name and i < len(table.columns):
                    name = f"{table.columns[i]}{row_name}"
                state = ", ".join(s for s, on in (("empty", table.width and not text), ("selected", marked)) if on)
                both = f"{name} = {text}" if name and text and name != text else text or name
                if both or (state == "empty" and filled):
                    items.append(ScreenItem("cell", both[:MAX_LABEL_CHARS], x, y, state))
        return items

    def middle(self, rect: tuple[float, float, float, float]) -> tuple[float, float]:
        """The middle of a rectangle, normalized to 0-1000."""
        x = (rect[0] + rect[2] / 2 - self.bounds.origin_x) / self.bounds.width * 1000
        y = (rect[1] + rect[3] / 2 - self.bounds.origin_y) / self.bounds.height * 1000
        return x, y

    def walk(self, root: Any, area: tuple[float, float, float, float]) -> list[ScreenItem]:
        """Items under `root` whose visible middle lies inside `area`."""
        items: list[ScreenItem] = []
        hidden: deque[tuple[Any, tuple[float, float, float, float]]] = deque()
        seen: set[tuple[str, int, int]] = set()
        tables: dict[int, _Table] = {}
        longest: tuple[int, int, tuple[float, float, float, float]] | None = None
        window_title = _clean(self.one(root, "AXTitle"))
        queue: deque[tuple[Any, int, tuple[float, float, float, float], bool, int]] = deque([(root, 0, area, False, 0)])
        count = 0
        while queue and time.monotonic() < self.deadline:
            element, depth, clip, in_item, parent = queue.popleft()
            count += 1
            values = self.many(element)
            role = values.get("AXRole")
            if role == "AXColumn":
                continue  # The same cells as in the rows.
            rect = self.rect(values)
            shown = _overlap(rect, clip) if rect else None
            labelled = False
            if role == "AXRow" and shown and (cells := self.row(values, clip, tables.setdefault(parent, _Table()))):
                items.extend(cells)
                if len(cells) > 1:
                    continue  # A table of plain cells.
                in_item = True  # The text is listed; what is left are buttons and fields inside.
            kind = _CLICKABLE.get(role) or _READABLE.get(role)
            if role == "AXStaticText" and window_title and window_title in (values.get("AXValue"), values.get("AXTitle")):
                kind = "window title"  # Else "the title" of a text is taken for the name of the file.
            if values.get("AXSubrole") == "AXSearchField":
                kind = "search field"
            if kind and shown and role not in ("AXRow", "AXCell"):
                label = next(
                    (
                        text
                        for name in ("AXTitle", "AXDescription", "AXPlaceholderValue", "AXValue", "AXHelp")
                        if not (name == "AXValue" and role in _FIELDS)  # What is in a field is not its name.
                        if (text := _clean(values.get(name)))
                    ),
                    "",
                )
                labelled = bool(label)
                if not label and role == "AXTextArea" and len(lines := str(values.get("AXValue") or "").strip().splitlines()) == 1:
                    label = _clean(lines[0])  # E.g. the title on a slide, which has no other name.
                clickable = role in _CLICKABLE
                if kind in ("button", "image") and label.lower() in ("button", "image"):
                    label = ""  # Says nothing about what it does.
                if (label or role in _FIELDS or kind in ("checkbox", "switch")) and not (in_item and not clickable):
                    x, y = self.middle(shown)
                    key = (label, round(x / 4), round(y / 4))
                    if 0 <= x <= 1000 and 0 <= y <= 1000 and key not in seen:
                        seen.add(key)
                        width = shown[2] / self.bounds.width * 1000
                        items.append(ScreenItem(kind, label, x, y, _state(role, values, label), width=width))
            if rect and rect[2] > 0 and rect[3] > 0 and shown is None:
                if clip != area:
                    hidden.append((element, clip))
                continue  # Scrolled out of view, like everything inside it.
            if depth >= MAX_DEPTH:
                continue
            if values.get("AXVisibleRows") and len(rows := values.get("AXChildren") or ()) <= MAX_ROWS:
                visible = values["AXVisibleRows"]
                hidden.extend((row, shown or clip) for row in rows if not any(row == other for other in visible))
            if role in ("AXTable", "AXOutline") and shown and (visible_rows := values.get("AXVisibleRows")):
                total = self.count(element, "AXRows")
                if total > len(visible_rows) and (longest is None or shown[2] > longest[2][2]):
                    longest = (len(visible_rows), total, shown)  # The widest one, not the sidebar.
            children = values.get("AXVisibleRows") or values.get("AXVisibleChildren") or values.get("AXChildren") or ()
            scrolls = role in ("AXScrollArea", "AXWebArea") and shown is not None
            inside = in_item or (labelled and role in ("AXButton", "AXLink", "AXMenuItem", "AXCheckBox", "AXRadioButton"))
            queue.extend((child, depth + 1, shown if scrolls and shown else clip, inside, count) for child in children)
        if longest is not None and longest[1] <= MAX_COUNTED_ROWS:
            items.append(ScreenItem("text", f"Number of rows in this list, also out of view: {longest[1]}", *self.middle(longest[2])))
        used = max((table.width for table in tables.values()), default=0)
        columns = [item for item in items if item.kind == "column"]
        for item in columns[used:]:  # One free column is enough to add something.
            items.remove(item)
        return _name_switches(items) + self.scrolled_out(hidden)

    def scrolled_out(self, hidden: deque[tuple[Any, tuple[float, float, float, float]]]) -> list[ScreenItem]:
        """What can be clicked after scrolling, with the way there."""
        items: list[ScreenItem] = []
        while hidden and len(items) < MAX_HIDDEN and time.monotonic() < self.deadline:
            element, clip = hidden.popleft()
            values = self.many(element)
            role, rect = values.get("AXRole"), self.rect(values)
            if rect is None or rect[3] <= 0 or _overlap(rect, clip):
                continue
            kind = _CLICKABLE.get(role) or ("heading" if role == "AXHeading" else None)
            label = _clean(values.get("AXTitle")) or _clean(values.get("AXDescription"))
            if role == "AXRow":
                label = self.content(values)[0][:MAX_ROW_CHARS]
            distance = round(rect[1] + rect[3] / 2 - clip[1] - clip[3] / 2)
            if kind and label and distance:
                x, y = self.middle(clip)
                items.append(ScreenItem(kind, label, x, y, "further down" if distance > 0 else "further up", distance))
            else:
                hidden.extend((child, clip) for child in values.get("AXChildren") or ())
        return items


def _name_switches(items: list[ScreenItem]) -> list[ScreenItem]:
    """Settings show the name of a switch as a text at its left. A switch without any name is left out."""
    result = []
    for item in items:
        if item.kind in ("checkbox", "switch") and not item.label:
            beside = [i for i in items if i.kind in (*_READABLE.values(), "window title") and abs(i.y - item.y) < 14 and i.x < item.x]
            if not beside:
                continue
            item = replace(item, label=min(beside, key=lambda i: (round(abs(i.y - item.y) / 4), item.x - i.x)).label)
        result.append(item)
    return result


def _overlap(
    rect: tuple[float, float, float, float], clip: tuple[float, float, float, float]
) -> tuple[float, float, float, float] | None:
    left, top = max(rect[0], clip[0]), max(rect[1], clip[1])
    right, bottom = min(rect[0] + rect[2], clip[0] + clip[2]), min(rect[1] + rect[3], clip[1] + clip[3])
    return (left, top, right - left, bottom - top) if right - left > 2 and bottom - top > 2 else None


def read_items(ax: Any, app: Any, bounds: Any, *, limit_sec: float = SCAN_LIMIT_SEC) -> list[ScreenItem]:
    """The items of the front window of `app`, its menu bar, and a menu that is open."""
    reader = _Reader(ax, bounds, time.monotonic() + limit_sec)
    ax.AXUIElementSetMessagingTimeout(app, 0.3)
    screen = (bounds.origin_x, bounds.origin_y, bounds.width, bounds.height)
    menus: list[ScreenItem] = []
    bar = reader.one(app, "AXMenuBar")
    for menu in (reader.one(bar, "AXChildren") or [])[1:] if bar is not None else []:  # The first is the Apple menu.
        menu_vals = reader.many(menu)
        if menu_vals.get("AXSelected") is True:
            opened = [item for child in (menu_vals.get("AXChildren") or []) for item in reader.walk(child, screen)]
            if opened:
                return opened  # Only this menu can be used while it is open.
        rect = reader.rect(menu_vals)
        title = _clean(menu_vals.get("AXTitle"))
        if rect and title:
            menus.append(ScreenItem("menu", title, *reader.middle(rect)))
    window = reader.one(app, "AXFocusedWindow") or next(iter(reader.one(app, "AXWindows") or []), None)
    if window is None:
        return menus
    area = reader.rect(reader.many(window))
    return menus + reader.walk(window, area or screen)


def front_app_and_window_area(ax: Any, bounds: Any) -> tuple[Any | None, tuple[float, float, float, float] | None]:
    """Return (focused_app_element, clipped_window_area) in a single Accessibility roundtrip."""
    app, _ = focused_app(ax)
    if app is None or ax.AXUIElementGetPid(app, None)[1] == os.getpid():
        return None, None
    ax.AXUIElementSetMessagingTimeout(app, 0.3)
    reader = _Reader(ax, bounds, time.monotonic() + 0.5)
    window = reader.one(app, "AXFocusedWindow")
    rect = reader.rect(reader.many(window)) if window is not None else None
    area = _overlap(rect, (bounds.origin_x, bounds.origin_y, bounds.width, bounds.height)) if rect else None
    return app, area


def front_window_area(ax: Any, bounds: Any) -> tuple[float, float, float, float] | None:
    """Left, top, width and height of the window in front, cut off at the edges of the screen."""
    return front_app_and_window_area(ax, bounds)[1]


def _holds_more(reader: _Reader, values: dict[str, Any], rect: tuple[float, float, float, float]) -> bool:
    """Whether the content is much longer than its box: a list on a web page, which does not say that it scrolls."""
    children = values.get("AXChildren") or ()
    if len(children) < 2:
        return False
    first, last = (reader.rect(reader.many(child)) for child in (children[0], children[-1]))
    return bool(first and last) and last[1] + last[3] - first[1] > 1.5 * rect[3]


def scroll_area(ax: Any, bounds: Any, x: float, y: float) -> tuple[float, float] | None:
    """Visible width and height of what scrolls at this point of the screen: a page, a list, or else the window."""
    system = ax.AXUIElementCreateSystemWide()
    ax.AXUIElementSetMessagingTimeout(system, 0.3)
    err, element = ax.AXUIElementCopyElementAtPosition(system, float(x), float(y), None)
    if err != 0 or element is None or ax.AXUIElementGetPid(element, None)[1] == os.getpid():
        return None
    reader = _Reader(ax, bounds, time.monotonic() + 0.5)
    area = None
    while element is not None and time.monotonic() < reader.deadline:
        values = reader.many(element)
        role, rect = values.get("AXRole"), reader.rect(values)
        # A page can report its full length, so it is cut off at what is around it. Tiny areas are ads and buttons.
        if rect and rect[3] >= MIN_SCROLL_AREA:
            if role in ("AXScrollArea", "AXWebArea", "AXWindow") or (area is None and _holds_more(reader, values, rect)):
                area = _overlap(rect, area or (bounds.origin_x, bounds.origin_y, bounds.width, bounds.height)) or area
        if role == "AXWindow":
            break
        element = reader.one(element, "AXParent")
    return (area[2], area[3]) if area else None


MIN_SCROLL_AREA = 100
LOW_WINDOW = 0.4  # Of the height of the screen. Some apps open each new window a bit smaller than the last one.


def name_empty_cells(items: Sequence[ScreenItem]) -> list[ScreenItem]:
    """In a dialog, call an empty cell after the text above it: it is a choice that has to be made. Elsewhere leave it out."""
    in_dialog = any(item.kind == "button" and item.label == "Cancel" for item in items)
    result = []
    for item in items:
        if item.kind == "cell" and not item.label:
            above = [t for t in items if t.kind == "text" and 0 < item.y - t.y < 60 and abs(item.x - t.x) < 45]
            if not in_dialog or not above:
                continue
            item = replace(item, label=max(above, key=lambda t: (t.y, -abs(t.x - item.x))).label)
        result.append(item)
    return result


def enlarge_low_window(ax: Any, bounds: Any) -> bool:
    app, _ = focused_app(ax)
    if app is None or ax.AXUIElementGetPid(app, None)[1] == os.getpid():
        return False
    reader = _Reader(ax, bounds, time.monotonic() + 0.5)
    window = reader.one(app, "AXFocusedWindow")
    rect = reader.rect(reader.many(window)) if window is not None else None
    if rect is None or rect[3] >= LOW_WINDOW * bounds.height or reader.one(window, "AXSubrole") != "AXStandardWindow":
        return False
    width = max(rect[2], 0.6 * bounds.width)
    left = min(max(rect[0], bounds.origin_x), bounds.origin_x + bounds.width - width)
    place = ax.AXValueCreate(ax.kAXValueCGPointType, (left, bounds.origin_y + 0.08 * bounds.height))
    size = ax.AXValueCreate(ax.kAXValueCGSizeType, (width, 0.75 * bounds.height))
    moved = ax.AXUIElementSetAttributeValue(window, "AXPosition", place) == 0
    return ax.AXUIElementSetAttributeValue(window, "AXSize", size) == 0 and moved


def selected_cells(ax: Any, bounds: Any) -> dict[str, str]:
    """Names such as "A7" of the selected cells of the table in front and what is in them; empty if the app does not tell."""
    cells = [item.label.partition(" = ") for item in read_front_items(ax, bounds) if item.kind == "cell" and "selected" in item.state]
    return {name: text for name, _, text in cells if re.fullmatch(r"[A-Z]{1,2}\d+", name)}


_manual_ax_pids: set[int] = set()


def read_front_items(ax: Any, bounds: Any, *, app: Any = None) -> list[ScreenItem]:
    if app is None:
        app, _ = focused_app(ax)
        if app is None or ax.AXUIElementGetPid(app, None)[1] == os.getpid():
            return []
    items = read_items(ax, app, bounds)
    if sum(item.kind != "menu" for item in items) < FEW_ITEMS:
        pid = ax.AXUIElementGetPid(app, None)[1]
        # Electron apps report their page only after an assistive app asks for it.
        # Set AXManualAccessibility at most once per PID so apps with few items do not sleep on every step.
        if pid not in _manual_ax_pids and ax.AXUIElementSetAttributeValue(app, "AXManualAccessibility", True) == 0:
            _manual_ax_pids.add(pid)
            for _ in range(5):
                time.sleep(0.09)
                items = read_items(ax, app, bounds)
                if sum(item.kind != "menu" for item in items) >= FEW_ITEMS:
                    break
    return items
