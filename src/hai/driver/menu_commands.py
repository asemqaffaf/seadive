"""Read and run the commands in the menu bar of any app, without opening the menus.

Every Mac app has a menu bar and describes it completely, also the commands whose buttons are hidden
in a toolbar, so this finds "Insert > New Slide" where a picture of the window does not show it.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

SEPARATOR = " > "
READ_LIMIT_SEC = 1.5
MAX_COMMANDS = 1500
MAX_OFFERED = 14
# Names of the user's files, other apps, and the Apple menu (restart, log out) are no commands of the app.
_SKIPPED = re.compile(r"^(?:Services|Open Recent|Recent\b.*|Apple)$", re.I)
_NAMES = ("AXRole", "AXTitle", "AXChildren", "AXMenuItemMarkChar")
_BUSY = -25204  # The command opened a dialog, so the app answers only when that is closed.
_PLAIN = frozenset(
    "a all an and app as at button by click command doc document file for from in into is it item make menu of on open option page "
    "press select set text that the this to turn use window with word align".split()
)

_CREATING = frozenset({"add", "another", "create", "insert", "make", "new"})
_SHOWING = frozenset({"display", "open", "show", "view"})
_CREATES = re.compile(r"\b(?:add|another|create|insert|new|put (?:a|an|some)|make (?:me )?(?:a|an|some|\d+))\b", re.I)
# Only offered if the task says so.
_ASKED_ONLY = frozenset(
    "clear close delete enter exit hide show discard duplicate empty erase help undo redo repeat remove move print quit rename revert send share trash window".split()
)
_CHARTS = frozenset("chart charts diagram graph graphs plot".split())
_ABOUT_TEXT = re.compile(r"\b(?:make|turn|change|set)\b.*\b(?:heading|headline|line|paragraph|sentence|text|title|words?)\b", re.I)
_TURNS_OFF = re.compile(r"\b(?:disable|hide|not|off|remove|stop|toggle|un\w+|without)\b", re.I)


@dataclass(frozen=True)
class MenuCommand:
    path: str
    is_on: bool = False

    @property
    def name(self) -> str:
        return self.path.split(SEPARATOR)[-1]


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def _values(ax: Any, element: Any) -> dict[str, Any]:
    err, values = ax.AXUIElementCopyMultipleAttributeValues(element, _NAMES, 0, None)
    return dict(zip(_NAMES, values, strict=False)) if err == 0 and values is not None else {}


def _children(values: dict[str, Any]) -> list[Any]:
    found = values.get("AXChildren")
    return list(found) if found is not None and not isinstance(found, str) and hasattr(found, "__iter__") else []


def _title(values: dict[str, Any]) -> str:
    title = values.get("AXTitle")
    return " ".join(title.split()) if isinstance(title, str) else ""


def _menus(ax: Any, app: Any) -> list[Any]:
    err, bar = ax.AXUIElementCopyAttributeValue(app, "AXMenuBar", None)
    return _children(_values(ax, bar))[1:] if err == 0 and bar is not None else []  # Without the Apple menu


def read_commands(ax: Any, app: Any) -> list[MenuCommand]:
    deadline = time.monotonic() + READ_LIMIT_SEC
    found: list[MenuCommand] = []

    def _walk(element: Any, path: tuple[str, ...]) -> None:
        if time.monotonic() > deadline or len(found) >= MAX_COMMANDS:
            return
        values = _values(ax, element)
        title = _title(values)
        if _SKIPPED.match(title):
            return
        if title and values.get("AXRole") != "AXMenu":
            path = (*path, title)
        children = _children(values)
        for child in children:
            _walk(child, path)
        if not children and title and values.get("AXRole") == "AXMenuItem":
            mark = values.get("AXMenuItemMarkChar")
            found.append(MenuCommand(SEPARATOR.join(path), isinstance(mark, str) and bool(mark.strip())))

    for menu in _menus(ax, app):
        _walk(menu, ())
    return found


def close_open_menu(ax: Any, app: Any) -> bool:
    """Close a menu that was left open. While one is open, the app ignores shortcuts and most commands."""
    err, bar = ax.AXUIElementCopyAttributeValue(app, "AXMenuBar", None)
    if err != 0 or bar is None:
        return False
    err, chosen = ax.AXUIElementCopyAttributeValue(bar, "AXSelectedChildren", None)
    if err != 0 or not chosen:
        return False
    for menu in _children(_values(ax, chosen[0])) or [chosen[0]]:
        ax.AXUIElementPerformAction(menu, "AXCancel")
    return True


def press_command(ax: Any, app: Any, path: str) -> None:
    """Run a command by its full path. Raises LookupError if the app does not have it (any more)."""

    def _find(elements: Sequence[Any], titles: list[str]) -> Any | None:
        for element in elements:
            values = _values(ax, element)
            children = _children(values)
            if values.get("AXRole") == "AXMenu":
                if (found := _find(children, titles)) is not None:
                    return found
            elif _title(values) == titles[0]:
                if len(titles) == 1:
                    return element if not children else None
                if (found := _find(children, titles[1:])) is not None:
                    return found
        return None

    element = _find(_menus(ax, app), path.split(SEPARATOR))
    if element is None:
        raise LookupError(f"the app has no menu command {path!r}")
    err = ax.AXUIElementPerformAction(element, "AXPress")
    if err not in (0, _BUSY):
        raise RuntimeError(f"the menu command {path!r} cannot be used now")


_NEW_THING = re.compile(r"\b(?:add|another|create|insert|new|make (?:me )?(?:a|an|some|\d+))\s+(.*)", re.I | re.S)


_AFTER_THING = re.compile(
    r"[,;.:(]|'(?!s\b)|\b(?:about|above|after|and|at|before|below|button|by|command|for|from|here|in|into|menu|named|of|on|option|or|called|showing"
    r"|that|then|to|under|where|with)\b", re.I
)


def _new_thing(task: str) -> str | None:
    """What a task adds: "chart" in "add a pie chart of the table"."""
    match = _NEW_THING.search(task)
    phrase = _AFTER_THING.split(match.group(1), maxsplit=1)[0] if match else ""
    words = [word for word in _words(phrase) if word not in _PLAIN | _CREATING and not word.isdigit()]
    return words[-1] if words else None


def asks_for_new(message: str) -> bool:
    return _CREATES.search(message) is not None


def _nouns(path: str) -> set[str]:
    """The words of a command, in singular and plural."""
    return set(_words(path)) | {word[:-1] for word in _words(path) if word.endswith("s")} | {f"{word}s" for word in _words(path)}


_USUAL_CHART = re.compile(r"(?:2-?d )?(?:clustered )?columns?", re.I)


def commands_for(commands: Sequence[MenuCommand], task: str) -> list[MenuCommand]:
    """The few commands whose name fits the task, best first."""
    wanted, turns_off = set(_words(task)), _TURNS_OFF.search(task)
    if creates := asks_for_new(task):
        wanted |= _CREATING
    thing = _new_thing(task)
    if wanted & _SHOWING:
        wanted |= _SHOWING
    ranked = []
    for index, command in enumerate(commands):
        if command.is_on and not turns_off:
            continue  # Choosing it again would turn it off, e.g. hide a column that is shown.
        titles = command.path.split(SEPARATOR)
        name, every = _words(command.name), _words(command.path)
        if (_ASKED_ONLY & {*name[:1], *_words(titles[0])}) - wanted:
            continue
        if "chart" in every[:-1] and not wanted & _CHARTS:
            continue  # "Add a column" is not about a column chart.
        if {"object", "objects"} & set(every) - wanted and not {"object", "objects"} & wanted:
            continue  # "Center the title" is about a text, not about shapes.
        if titles[0] == "View" and _ABOUT_TEXT.search(task):
            continue  # That menu never changes what is in the document.
        hits = [word for word in name if word in wanted]
        if _CREATING & {name[0], *_words(titles[0])} and not creates:
            continue  # "Make the first row of the table bold" inserts nothing.
        if thing and _CREATING & {name[0], *_words(titles[0])} and thing not in _nouns(command.path):
            continue  # "Add a chart of the table" does not insert a table.
        telling = [word for i, word in enumerate(name) if word not in _PLAIN | _CREATING and (i or word not in _SHOWING)]  # But "Slide Show"
        # "Real Memory" is not "Memory", and "Title Case" is not "title".
        fits = bool(telling) and sum(word in wanted for word in telling) * 3 > len(telling) * 2
        share = len(hits) / len(name) if fits else 0.0
        above = sum(word in wanted for word in every) - len(hits)
        if not fits:
            # "Insert a table" with the menu Insert > Table > Headers, Basic, ...
            submenu = set(_words(titles[-2])) if len(titles) > 2 else set()
            if not submenu - _PLAIN - _CREATING - _SHOWING or not submenu <= wanted:
                continue
            share = 0.1
        ranked.append((-share, -len(hits), -above, index))
    found = [commands[entry[-1]] for entry in sorted(ranked)]
    if thing in ("chart", "charts", "graph") and (usual := [c for c in found if _USUAL_CHART.fullmatch(c.name)]):
        # Only the word before "chart" names a type. "A table with price and stock" does not ask for a stock chart.
        kinds = {word for pair in re.findall(r"(\w+)[ -](\w+)\s+(?:chart|graph)s?\b", f"a {task.lower()}") for word in pair}
        named = [c for c in found if set(_words(c.name)) - _PLAIN & kinds]
        if not named:
            return usual[:1]  # No type was named, and a small model picks an odd one, e.g. Box and Whisker.
        found = named
    return found[:MAX_OFFERED]


_PLAIN_CHART = re.compile(
    r"(?:please )?(?:add|insert|make|create|draw)(?: me)? (?:an?|the) (?:column )?(?:chart|graph)(?: (?:of|for|from|with|showing) [^,;]+)?[.!]?", re.I
)


def usual_chart(commands: Sequence[MenuCommand], request: str) -> str | None:
    """The command for a request that is nothing but "add a chart of the prices"."""
    if not _PLAIN_CHART.fullmatch(request.strip()) or re.search(r"\b(?:and|then|but)\b", request, re.I):
        return None
    found = commands_for(commands, request)
    return found[0].path if len(found) == 1 and _USUAL_CHART.fullmatch(found[0].name) else None


def starts_another(path: str) -> bool:
    """Whether a command makes one more document, slide or page."""
    return re.match(r"new\b|(?:blank )?(?:slide|page|sheet)$", path.split(SEPARATOR)[-1], re.I) is not None


def opens_a_dialog(path: str) -> bool:
    """Whether a command only opens a window that asks for more, as its dots say on every Mac."""
    return path.rstrip().endswith(("...", "\u2026"))


def is_command_for(path: str, task: str) -> bool:
    """Whether the task names this very command, so nothing else is left to do for it."""
    titles, wanted = path.split(SEPARATOR), set(_words(task))
    if len(titles) > 2 and asks_for_new(titles[0]) and asks_for_new(task) and _new_thing(task) in _nouns(titles[-2]):
        return True  # "Add a chart" is done by Insert > Chart > Column.
    name = set(_words(titles[-1]))
    return bool(name - _PLAIN) and name <= wanted
