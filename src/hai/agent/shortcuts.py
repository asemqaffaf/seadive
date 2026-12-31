"""Recognise simple commands that need no model call, e.g. "Open Notes"."""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

_BROWSERS = (
    "chrome", "safari", "firefox", "edge", "brave", "arc", "helium", "opera", "vivaldi", "chromium",
    "orion", "duckduckgo", "librewolf",
)  # fmt: skip
# Intent of the last step of open_app and open_website, followed by the app or site name.
SHORTHAND_WAIT_PREFIX = "Wait for "


def is_browser(app_name: str | None) -> bool:
    return app_name is not None and any(b in app_name.lower() for b in _BROWSERS)


APP_FOLDERS = (
    Path("/Applications"),
    Path("/Applications/Utilities"),
    Path("/System/Applications"),
    Path("/System/Applications/Utilities"),
    Path.home() / "Applications",
)
KNOWN_SITES = frozenset(
    {"amazon", "bing", "duckduckgo", "ebay", "github", "gmail", "google", "reddit", "wikipedia", "youtube"}
)

NEW_DOCUMENT = re.compile(
    r"(?:open|create|make|start)\s+(?:me\s+)?(?:an?\s+)?(?:(?:new|blank|empty)\s+)+(?:word\s+)?(?:document|doc)", re.I
)
# "Open my Gmail from Chrome" means: open Chrome, then go to Gmail.
_SITE_IN_BROWSER = re.compile(
    r"^(?P<lead>.*?)\b(?:open|go to|visit)\s+(?:my\s+|the\s+)?(?P<site>\S+)\s+(?:from|in|on|using|with|through)\s+(?:my\s+|the\s+)?"
    r"(?P<browser>(?:google\s+)?chrome|safari|firefox|(?:microsoft\s+)?edge|brave|arc)\b",
    re.I,
)

_GO_TO_SITE = re.compile(r"(?:go to|visit)\s+(?:my\s+|the\s+)?(?P<site>\S+)", re.I)
_OPEN = re.compile(r"(?:open|launch|start|go to|visit)\s+(?:(?:the|my)\s+)?(?P<name>.+?)(?:\s+(?:app|website))?", re.I)
_SITE_SEARCH = re.compile(
    r"(?:open|go to|visit)\s+(?P<site>\S+?),?\s+(?:and\s+)?search\s+(?:it\s+)?(?:for\s+)?(?P<query>.+)", re.I
)
_WEB_SEARCH = re.compile(
    r"(?:search\s+(?:the\s+web|the\s+internet|google|online)\s+(?:for\s+)?|google\s+)(?P<query>.+)", re.I
)
# Anything that sounds like a further step is left to the model.
_MORE_STEPS = re.compile(
    r"[,;\n]|\bthen\b|\band\s+(?:add|buy|check|choose|click|close|compare|copy|delete|download|find|get|give|go|make|open|order|pick|play|press|put|read|"
    r"save|scroll|select|send|show|sort|summari[sz]e|tell|type|write)\b",
    re.I,
)
_POLITE = re.compile(r"^(?:(?:hey|hi|ok|please|hai|sea ?dive|can you|could you|would you|will you|i want you to|i want to|just|now|well|so|and|then)\b[,\s]*)+", re.I)
_POLITE_END = re.compile(r"[,\s]+(?:please|for me|now|thanks|thank you)$", re.I)
_LINK = re.compile(r"\s*[,;.]?\s+(?:and\s+then|then|and)\s+|\s*[,;]\s+", re.I)
DOMAIN = re.compile(r"(?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?", re.I)


_GREETING = re.compile(r"(?:hi|hello|hey|hiya|good (?:morning|afternoon|evening))(?: there| hai| sea ?dive)?", re.I)
_HOW_ARE_YOU = re.compile(r"(?:(?:hi|hello|hey)[, ]+)?(?:how are you(?: doing)?|how is it going|how's it going|what's up)(?: today)?", re.I)
_THANKS = re.compile(r"(?:ok(?:ay)?[, ]+)?(?:thanks|thank you|thx|cheers)(?: a lot| so much| very much| hai| sea ?dive)?", re.I)
_BYE = re.compile(r"(?:good ?bye|bye|bye bye|see you|good night)(?: hai| sea ?dive)?", re.I)


def small_talk(message: str) -> str | None:
    """The reply to a message that is no task, e.g. "hi". Else Seadive would describe the screen."""
    text = message.strip().rstrip(".!? ")
    for pattern, reply in (
        (_GREETING, "Hi! What should I do on your Mac?"),
        (_HOW_ARE_YOU, "I'm ready. What should I do on your Mac?"),
        (_THANKS, "You're welcome!"),
        (_BYE, "Bye!"),
    ):
        if pattern.fullmatch(text):
            return reply
    return None


_PLAIN_SEARCH = re.compile(r"(?:search(?:\s+for)?|look\s+up)\s+(?P<query>.+)", re.I)
_IN_A_PLACE = re.compile(r"^(?:in|on|this|these|here|my|the (?:word|text|phrase|button|file|folder|document|page))\b|\b(?:in|on|inside|within)\s+(?:here|this|these|my|the (?:app|code|document|file|folder|list|page|project|sheet|table|text))\b", re.I)


_SEARCH_HERE = re.compile(
    r"(?:search|look)\s+(?:(?:for|up)\s+)?.+\s(?:in|on|inside|within)\s+(?:here|(?:this|the|my)\s+(?:code|document|file|list|page|project|sheet|table|text))", re.I
)


def searches_here(goal: str) -> bool:
    """Whether to look for something in what is open, as in "search for budget in this document"."""
    return _SEARCH_HERE.fullmatch(_POLITE_END.sub("", _POLITE.sub("", goal.strip().rstrip(".!?").strip()))) is not None


def plain_search(goal: str) -> str | None:
    """What "search for X" looks for, if it names no place and no further step."""
    text = _POLITE_END.sub("", _POLITE.sub("", goal.strip().rstrip(".!?").strip()))
    match = _PLAIN_SEARCH.fullmatch(text)
    if match is None or _MORE_STEPS.search(match["query"]) or _IN_A_PLACE.search(match["query"]):
        return None
    return match["query"].strip()


_NEARBY = re.compile(r"\b(?:around|close to|near)\s+(?:me|here)\b|\bnearby\b|\bin my (?:area|city|neighbou?rhood|town)\b", re.I)
_DEVICES = re.compile(r"\b(?:air ?drop|air ?pods|bluetooth|devices?|find my|networks?|printers?|wi-?fi)\b", re.I)
_ASKS_FOR = re.compile(r"(?:(?:search(?:\s+for)?|look\s+(?:up|for)|find|get|give|show|tell)\s+(?:me\s+)?(?:about\s+)?)+(?:(?:some|the)\s+)?", re.I)


def nearby_search(goal: str) -> str | None:
    """What to search the web for if the user asks for something around them, e.g. "find events near me"."""
    text = _POLITE_END.sub("", _POLITE.sub("", goal.strip().rstrip(".!?").strip()))
    if not _NEARBY.search(text) or _DEVICES.search(text) or _MORE_STEPS.search(text):
        return None
    asked = _ASKS_FOR.match(text)
    if asked is None and re.match(r"(?:add|book|call|create|delete|make|open|play|remind|send|set|share|type|write)\b", text, re.I):
        return None  # Something to do, which may need an app.
    return text[asked.end() :] if asked else text


_INSTALLED_CACHE_TTL_SEC = 60.0
_installed_cache: tuple[float, list[str]] = (-1e9, [])


def installed_apps(folders: Iterable[Path] = APP_FOLDERS) -> list[str]:
    """Names of the apps installed in the usual folders."""
    global _installed_cache
    if folders is APP_FOLDERS:
        now = time.monotonic()
        if now - _installed_cache[0] < _INSTALLED_CACHE_TTL_SEC and _installed_cache[1]:
            return list(_installed_cache[1])
    names: set[str] = {"Finder"}  # Lives in a system folder of its own.
    for folder in folders:
        try:
            names.update(path.stem for path in folder.glob("*.app"))
        except OSError:
            continue
    result = sorted(names)
    if folders is APP_FOLDERS:
        _installed_cache = (time.monotonic(), result)
    return list(result)


def find_app(name: str, apps: Iterable[str]) -> str | None:
    """The one app called `name`, allowing a missing maker ("Chrome" for "Google Chrome")."""
    wanted = name.lower()
    apps = list(apps)
    exact = [app for app in apps if app.lower() == wanted]
    matches = exact or [app for app in apps if app.lower().endswith(f" {wanted}")]
    return matches[0] if len(matches) == 1 else None


_APP_COMMAND = re.compile(r"(?P<verb>close|quit|exit|shut down|minimi[sz]e|hide)\s+(?:down\s+)?(?P<what>.+)", re.I)
_KEPT = re.compile(r"\s*,?\s+(?:except|but not|but|other than|besides|apart from)\s+(?:for\s+)?(?P<kept>.+)$", re.I)
_ALL_APPS = re.compile(
    r"(?:everything|(?:all|every)(?:\s+(?:of|the|my|other|open|opened|running|single))*\s+(?P<noun>apps?|applications?|programs?|windows?))"
    r"(?:\s+(?:that\s+(?:is|are)\s+)?(?:open|opened|running))?",
    re.I,
)
_APP_NAME = re.compile(r"(?:(?:the|my)\s+)?(?P<name>.+?)(?:\s+(?:app|application))?", re.I)


def _app_called(name: str, apps: Sequence[str]) -> str | None:
    """Like find_app, but also "VS Code". Nothing that only sounds alike: a wrong app would be closed."""
    if app := find_app(name, apps):
        return app
    short = name.lower().split()
    for app in apps:
        words = app.lower().split()
        if len(words) > 2 and len(short) == 2 and short == ["".join(word[0] for word in words[:-1]), words[-1]]:
            return app
    longer = [app for app in apps if app.lower().startswith(f"{name.lower()} ")]
    return longer[0] if len(longer) == 1 else None


def app_command(goal: str, running: Sequence[str], apps: Iterable[str], front: str | None = None) -> tuple[str, list[str]] | None:
    """What "close Chrome and Word" does with which apps, or None if it is about anything else, such as a tab."""
    text = _POLITE_END.sub("", _POLITE.sub("", goal.strip().rstrip(".!?").strip()))
    match = _APP_COMMAND.fullmatch(text)
    if match is None:
        return None
    verb = match["verb"].lower()
    kind = "hide_app" if verb == "hide" else "minimize_app" if verb.startswith("minimi") else "quit_app"
    known = list(dict.fromkeys([*running, *apps]))
    what, kept = match["what"].strip(), []
    if exception := _KEPT.search(what):
        what = what[: exception.start()]
        if (kept_apps := _named_apps(exception["kept"], known)) is None:
            return None  # Never close an app because its name was not understood.
        kept = kept_apps
    if every := _ALL_APPS.fullmatch(what):
        if kind == "quit_app" and (every["noun"] or "").lower().startswith("window"):
            return None  # The apps stay open then.
        if re.search(r"\bother\b", what, re.I):
            if front is None:
                return None
            kept.append(front)
        return kind, [app for app in running if app not in kept and app != "Finder"]
    if kept:
        return None
    if kind != "quit_app":
        what = re.sub(r"\s+windows?$", "", what, flags=re.I)
    names = _named_apps(what, known)
    return (kind, names) if names else None


def _named_apps(text: str, apps: Sequence[str]) -> list[str] | None:
    """The apps in "Chrome, Word and Excel", or None if any of them is no app."""
    found = []
    for part in re.split(r"\s*,\s*(?:and\s+)?|\s+(?:and|&)\s+", text.strip()):
        name = _APP_NAME.fullmatch(part.strip())
        app = _app_called(name["name"], apps) if name else None
        if app is None:
            return None
        found.append(app)
    return list(dict.fromkeys(found))


def leading_steps(goal: str, apps: Iterable[str]) -> tuple[list[dict[str, Any]], str]:
    """The open_app/open_website steps a goal starts with, and the rest of the goal ("" if they are all of it).

    "Open Calculator and add 2 and 3" gives the Calculator step and "add 2 and 3".
    """
    apps = list(apps)
    steps: list[dict[str, Any]] = []
    rest = goal.strip()
    match = _SITE_IN_BROWSER.match(rest)
    if match and (match["site"].lower() in KNOWN_SITES or DOMAIN.fullmatch(match["site"])):
        rest = f"{match['lead']}open {match['browser']} and go to {match['site']}{rest[match.end() :]}"
    while rest:
        in_browser = _GO_TO_SITE.fullmatch(rest.rstrip(".!? ")) if steps and is_browser(steps[-1].get("name")) else None
        if in_browser and in_browser["site"].lower() in KNOWN_SITES:  # Not the app of the same name, e.g. GitHub.
            return [*steps, {"kind": "open_website", "site": in_browser["site"], "search": ""}], ""
        if step := simple_command(rest, apps):
            return [*steps, step], ""
        # The longest start that is a command on its own, so a search keeps all its words.
        for link in reversed(list(_LINK.finditer(rest))):
            if step := simple_command(rest[: link.start()], apps):
                steps.append(step)
                rest = rest[link.end() :]
                break
        else:
            break
    return steps, rest


_ANSWER_TAIL = re.compile(
    r"^(?:(?:and\s+)?(?:then\s+)?)?(?:tell me|let me know|find(?: out)?|check|compare|show me|give me|read|what|which|who|when|where|why|how)\b",
    re.I,
)
_TAIL_ACTION = re.compile(
    r"\b(?:add|book|buy|click|close|create|delete|download|e-?mail|mail|make|message|open|order|pay|pick|play|post|press|quit|reply|save|scroll|select|send|sign in|type|write)\b",
    re.I,
)
_NAMED_SITE_SEARCH = re.compile(r"search\s+(?P<site>\S+)\s+for\s+(?P<query>.+)", re.I)


def search_and_answer(goal: str, apps: Iterable[str]) -> list[dict[str, str]] | None:
    """Fast deterministic plan for '<search a site or the web> and <answer/compare>' requests."""
    text = _POLITE_END.sub("", _POLITE.sub("", goal.strip().rstrip(".!?").strip()))
    apps_list = list(apps)
    for link in reversed(list(_LINK.finditer(text))):
        left = text[: link.start()].strip()
        tail = text[link.end() :].strip()
        if not left or not tail or not _ANSWER_TAIL.match(tail) or _TAIL_ACTION.search(tail):
            continue
        # Ensure neither the query nor the tail names a non-browser installed app (full or short name).
        def _app_mentioned(app: str) -> bool:
            if is_browser(app):
                return False
            if re.search(rf"\b{re.escape(app)}\b", text, re.I):
                return True
            parts = [w for w in re.findall(r"[^\W_]+", app) if not w.isdigit()]
            return len(parts) > 1 and re.search(rf"\b{re.escape(parts[-1])}\b", text, re.I) is not None

        if any(_app_mentioned(app) for app in apps_list):
            return None
        if match := _SITE_SEARCH.fullmatch(left):
            site, query = match["site"], match["query"].strip()
            if (site.lower() in KNOWN_SITES or DOMAIN.fullmatch(site)) and not _MORE_STEPS.search(query):
                return [{"kind": "open_website", "site": site, "search": query}, {"kind": "answer"}]
        if match := _NAMED_SITE_SEARCH.fullmatch(left):
            site, query = match["site"], match["query"].strip()
            if (site.lower() in KNOWN_SITES or DOMAIN.fullmatch(site)) and not _MORE_STEPS.search(query):
                return [{"kind": "open_website", "site": site, "search": query}, {"kind": "answer"}]
        if match := _WEB_SEARCH.fullmatch(left):
            query = match["query"].strip()
            if query and not _MORE_STEPS.search(query):
                return [{"kind": "open_website", "site": "google.com", "search": query}, {"kind": "answer"}]
        if match := _PLAIN_SEARCH.fullmatch(left):
            query = match["query"].strip()
            if query and not _MORE_STEPS.search(query) and not _IN_A_PLACE.search(query):
                return [{"kind": "open_website", "site": "google.com", "search": query}, {"kind": "answer"}]
    return None


def simple_command(goal: str, apps: Iterable[str]) -> dict[str, Any] | None:
    """Return the single open_app/open_website step that is the whole goal, or None."""
    text = _POLITE.sub("", goal.strip().rstrip(".!?").strip())
    text = _POLITE_END.sub("", text)

    if NEW_DOCUMENT.fullmatch(text):
        return {"kind": "new_document"}
    if match := _SITE_SEARCH.fullmatch(text):
        site, query = match["site"], match["query"].strip()
        is_site = site.lower() in KNOWN_SITES or DOMAIN.fullmatch(site)
        if is_site and not _MORE_STEPS.search(query):
            return {"kind": "open_website", "site": site, "search": query}
        return None
    if match := _WEB_SEARCH.fullmatch(text):
        if not _MORE_STEPS.search(match["query"]):
            return {"kind": "open_website", "site": "google.com", "search": match["query"].strip()}
        return None
    if match := _OPEN.fullmatch(text):
        name = match["name"].strip()
        if app := find_app(name, apps):
            return {"kind": "open_app", "name": app}
        if name.lower() in KNOWN_SITES or DOMAIN.fullmatch(name):
            return {"kind": "open_website", "site": name, "search": ""}
    return None
