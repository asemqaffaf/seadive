"""Split a request into steps with one quick text-only model call.

Small models looking at a screenshot tend to do the first part of a request and call it done.
With the steps written down first, Seadive opens apps and sites itself, keeps the model on the part
that needs the screen, and always answers when the user asked for something.
"""

from __future__ import annotations

import ast
import difflib
import operator
import re
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from hai.driver.menu_commands import is_command_for, opens_a_dialog
from hai.agent.shortcuts import DOMAIN, KNOWN_SITES, NEW_DOCUMENT, find_app, is_browser, leading_steps

MAX_PLAN_STEPS = 8

PLAN_PROMPT = """Split what the user wants on a Mac into a short list of steps, in order. Cover every part of the request, and add nothing else: "show the alarms" does not add an alarm.

Steps:
{"kind":"open_app","name":"Safari"} opens an app: the one the request names, or else the installed app made for it (a reminder: Reminders, an event: Calendar, a timer or alarm: Clock, files and folders: Finder, Mac settings such as Bluetooth or dark mode: System Settings). Leave it out if the app in front is the right one.
{"kind":"open_website","site":"youtube.com","search":"lofi music"} opens a site and searches it, all in one step ("search":"" if there is nothing to search for). YouTube, Amazon, Gmail and Wikipedia are websites, not apps. If the request names no site, use google.com.
{"kind":"on_screen","task":"play the first video"} is one thing done inside the open app or page: click, type, play, choose, write, send. Include the exact words or items to use.
{"kind":"new_document"} creates a new empty document.
{"kind":"write","what":"a short poem about the sea"} makes up new content (research, essay, poem, story, letter, notes, list, table, budget, spreadsheet) and types it. Copy the topic and length the user asked for. If the user gives the exact words, use on_screen "type ..." instead.
{"kind":"answer"} tells the user something read from the screen. Use it when the user asks a question, or asks to find, check, compare or tell something.

Examples:
"open safari and go to youtube and play lofi music" -> [{"kind":"open_app","name":"Safari"},{"kind":"open_website","site":"youtube.com","search":"lofi music"},{"kind":"on_screen","task":"play the first video"}]
"what is the best offer for a desk lamp on amazon" -> [{"kind":"open_website","site":"amazon.com","search":"desk lamp"},{"kind":"answer"}]
"tell Slack hello" with the installed app Slack -> [{"kind":"open_app","name":"Slack"},{"kind":"on_screen","task":"type hello and send it"}]
"open pages and write about cats" -> [{"kind":"open_app","name":"Pages"},{"kind":"new_document"},{"kind":"write","what":"a text about cats"}]
"make a table of the planets in numbers" -> [{"kind":"open_app","name":"Numbers"},{"kind":"new_document"},{"kind":"write","what":"a table of the planets"}]
"open calculator and work out 12 times 7" -> [{"kind":"open_app","name":"Calculator"},{"kind":"on_screen","task":"type 12*7 and press enter"},{"kind":"answer"}]
"look up the word brisk in the dictionary" -> [{"kind":"open_app","name":"Dictionary"},{"kind":"on_screen","task":"type brisk into the search field and press enter"},{"kind":"answer"}]
"click the blue button" -> [{"kind":"on_screen","task":"click the blue button"}]
"""


def _step_schema(kind: str, *fields: str) -> dict[str, Any]:
    # Bounded, because a small model can get stuck repeating itself in free text.
    text = {"type": "string", "maxLength": 300}
    return {
        "type": "object",
        "properties": {"kind": {"const": kind}, **dict.fromkeys(fields, text)},
        "required": ["kind", *fields],
        "additionalProperties": False,
    }


_STEP_FIELDS: dict[str, tuple[str, ...]] = {
    "open_app": ("name",),
    "open_website": ("site", "search"),
    "on_screen": ("task",),
    "new_document": (),
    "write": ("what",),
    "answer": (),
}
PLAN_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "plan",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_PLAN_STEPS,
                    "items": {"anyOf": [_step_schema(kind, *fields) for kind, fields in _STEP_FIELDS.items()]},
                }
            },
            "required": ["steps"],
            "additionalProperties": False,
        },
    },
}

# One action on the current screen. Planning it would only cost time.
_SINGLE_ACTION = re.compile(r"(?:please\s+)?(?:click|press|scroll|close|type|double[- ]click|right[- ]click)\b", re.I)
_JOINED = re.compile(r"[,;\n]|\b(?:and|then|after)\b", re.I)


def needs_plan(goal: str) -> bool:
    return not _SINGLE_ACTION.match(goal.strip()) or _JOINED.search(goal) is not None


# Requests that end with telling the user something.
_QUESTION = re.compile(
    r"^(?:what|which|who|when|where|why|how|is|are|does|do|did)\b|\b(?:tell me|let me know|compare|find out|show me what|calculate|work out|look up)\b"
    r"|[,.;]\s*(?:and\s+)?(?:what|which|who|when|where|why|how)\b[^?]*\?\s*$",
    re.I,
)
_LOOK_UP = re.compile(r"(?:find|check|compare|tell|see|look up|read|get|show)\b", re.I)
_SEARCHES = re.compile(r"(?:find|look up|show)\b", re.I)
_DOES_MORE = re.compile(r"\b(?:add|book|buy|choose|click|open|order|pick|play|reply|select|send|type|write)\b", re.I)


# "The weather in Tokyo" does not name the site weather.com.
_TOPICS = frozenset({"weather", "news", "maps", "translate", "sports"})


def _words(text: str) -> str:
    return " " + " ".join(re.findall(r"[^\W_]+", text.lower())) + " "


def _mentions(goal: str, name: str) -> bool:
    """Whether the goal names an app, with or without its maker ("Word" for "Microsoft Word")."""
    words, name_words = _words(goal), _words(name)
    # "A table with 4 columns" does not mean "pgAdmin 4".
    parts = [word for word in name_words.split() if not word.isdigit()]
    return name_words in words or (len(name_words.split()) > 1 and bool(parts) and f" {parts[-1]} " in words)


def apps_named_in(goal: str, apps: Iterable[str]) -> list[str]:
    return [app for app in apps if _mentions(goal, app)][:10]


def resolve_app(name: str, apps: Sequence[str]) -> str | None:
    """The installed app that `name` means, e.g. "Word" -> "Microsoft Word"; None if there is none."""
    if app := find_app(name.strip().removesuffix(".app"), apps):
        return app
    longer = [a for a in apps if a.lower().startswith(f"{name.strip().lower()} ")]
    if len(longer) == 1:
        return longer[0]  # "Numbers" is "Numbers Creator Studio" on some Macs.
    close = difflib.get_close_matches(name.strip().lower(), [app.lower() for app in apps], n=1, cutoff=0.8)
    return next((app for app in apps if close and app.lower() == close[0]), None)


def is_site(name: str) -> bool:
    return name.strip().lower() in KNOWN_SITES or DOMAIN.fullmatch(name.strip()) is not None


_CLICK_TASK = re.compile(r"(?:please\s+)?(?:click|tap|press|play|choose|select|start|open|go to)\b", re.I)
_FILLER = frozenset(
    "a an and at button choose click first go icon in it link new of on open play press right select start tab tap the to top".split()
)


_SELECT_FIRST = re.compile(r"^\s*(?:select|highlight|mark)\b[^,;]*?(?:,| and| then)+\s+(?=(?:add|insert|create)\b)", re.I)


# "A table with price and stock" is one thing to do; "add a slide and type Tokyo" is two.
_JOINED_ACTION = re.compile(
    r"[;\n]|(?:,|\b(?:and|then|after))\s+(?:then\s+|also\s+)*(?:add|align|apply|ask|cent(?:er|re)|change|choose|click|colou?r|copy|create|delete"
    r"|draw|enter|fill|format|give|highlight|insert|label|make|move|name|open|paste|play|press|put|remove|rename|save|select|send|set|show|sort"
    r"|start|tell|title|turn|type|use|write)\b", re.I
)  # fmt: skip
_OPENS = re.compile(r"\s*(?:please\s+)?(?:open|show|bring up)\b", re.I)


def is_command_done(task: str, path: str) -> bool:
    """Whether running this menu command was all that the task asks for."""
    if opens_a_dialog(path) and not _OPENS.match(task):
        return False
    task = _SELECT_FIRST.sub("", task)
    return _JOINED_ACTION.search(task) is None and is_command_for(path, task)


def is_click_for(task: str, intent: str) -> bool:
    """Whether a click with this intent is what the task asks for, rather than, say, closing a popup."""
    if not _CLICK_TASK.match(task.strip()) or _JOINED.search(task):
        return False
    wanted, meant = set(_words(task).split()), set(_words(intent).split())
    return bool((wanted - _FILLER) & meant) if wanted - _FILLER else wanted <= meant


_OPENING_WORDS = frozenset("app application can could for i launch mac me my now please program run show switch then up want would you".split())
_SUBMIT = frozenset("ask calculate compute enter go post search send solve submit".split())
_TYPING_FILLER = _FILLER | _SUBMIT | frozenset(
    "box by calculator chat divided field for into message minus multiplied multiply plus question result text times "
    "type write".split()
)


def is_typing_for(task: str, text: str, submitted: bool) -> bool:
    """Whether typing `text` is all that the task asks for, e.g. "type hi and send it"."""
    wanted, typed = set(_words(task).split()), set(_words(text).split())
    if not typed or not typed <= wanted or not wanted - typed <= _TYPING_FILLER:
        return False
    return submitted or not (wanted - typed) & _SUBMIT


_SEARCH_TASK = re.compile(r"(?:please\s+)?(?:check|find|look (?:for|up)|search|see|show)\b", re.I)


def is_search_for(task: str, text: str) -> bool:
    """Whether a task is one search, and `text` is what it is about: "search for the weather in tokyo", "tokyo"."""
    typed = set(_words(text).split())
    return bool(typed) and _SEARCH_TASK.match(task) is not None and not _JOINED.search(task) and typed <= set(_words(task).split())


_TELLING = re.compile(r"[,;]?\s+(?:and\s+)?(?:then\s+)?(?:(?:tell|show|give|let) me|(?<=and )(?:count|note|read|report))\b.*$", re.I)
# "Select Tokyo and read the time" changes nothing: it is what the answer step does.
_THEN_ENTER = re.compile(r",?\s+(?:and|then)\s+(?:press|hit)\s+(?:enter|return)\.?\s*$", re.I)
_ASKS = re.compile(r"\s*(?:and\s+)?(?:what|which|who|when|where|why|how|is|are|does|do|did|was|were|tell me)\b", re.I)


def only_asks(goal: str) -> bool:
    """Whether the user only wants to know something, so nothing may be written into a document for it."""
    return _ASKS.match(goal) is not None and _JOINED_ACTION.search(goal) is None


_USES_FORMULA = re.compile(r"\b(?:auto ?sum|calculate|formula|functions?|press sum|sum|total)\b", re.I)
_WORKS_OUT = re.compile(r"(?:add up|calculate|compute|count|sum(?: up)?|work out)\b", re.I)
_ONLY_READS = re.compile(r"(?:select|find|locate|look at|look for)\b(?:(?!\b(?:and|then)\b).)*(?:\band|,(?:\s+(?:and|then))?|\bthen)\s+(?:add up|calculate|compute|count|note|read|report|sum|work out)\b", re.I)


_RANKING = re.compile(r"\b(?:best|better|cheapest|cheaper|lowest|highest|top|most|least|fastest|compare)\b", re.I)


def needs_wide_look(goal: str) -> bool:
    """Whether one screenful is too little to answer, e.g. "the cheapest lamp" in a list of results."""
    return _RANKING.search(goal) is not None


# "Write about cats": the text has to be made up, unlike "type hello".
_COMPOSE = re.compile(
    r"\b(?:write|draft|compose)\b(?:(?!\b(?:e-?mail|mail|message|reply)\b).)*"
    r"\b(?:about|article|essay|letter|list of|paragraph|poem|report|research|story|summary)\b"
    r"|\b(?:write|draft|compose)\s+(?:me\s+)?(?:an?|some)\s+(?:[\w-]+\s+){0,3}?"
    r"(?:agenda|biography|checklist|description|guide|instructions|invitation|list|recipe|review|speech|text)\b"
    r"|\b(?:make|create|write|build|prepare)\s+(?:me\s+)?(?:an?\s+|the\s+)?(?:\w+\s+){0,3}?"
    r"(?:sheet|spreadsheet|table|budget)\s+(?:of|for|to|about|with|showing)\b"
    r"|\b(?:make|create|write|build|prepare)\s+(?:me\s+)?(?:an?\s+|the\s+)?(?!new\b|blank\b|empty\b)(?:\w+\s+){1,3}?"
    r"(?:sheet|spreadsheet|table|budget)\b",
    re.I,
)
_INBOX = re.compile(r"\b(?:last|latest|new|newest|recent|unread)\s+(?:e-?)?mails?\b|\binbox\b", re.I)


_THIS_DOCUMENT = re.compile(r"\b(?:this|my|the (?:open|current|same)) (?:doc|document|file)\b|\bhere\b", re.I)


def _write_steps(task: str, goal: str) -> list[dict[str, str]] | None:
    """The steps of an on-screen task that is really about making up a text, or None."""
    source = task if _COMPOSE.search(task) else goal
    match = _COMPOSE.search(source)
    if match is None or not (_COMPOSE.search(task) or re.match(r"(?:type|write)\b", task, re.I)):
        return None
    what = _TELLING.sub("", source[match.start() :].split(None, 1)[1])
    steps = [{"kind": "write", "what": re.sub(r"^(?:in(?:side)?|on)?\s*it\s+", "", what, flags=re.I)}]
    before = _POLITE_AND.sub("", source[: match.start()]).strip()
    return [{"kind": "new_document"}, *steps] if before and NEW_DOCUMENT.search(before) else steps


_POLITE_AND = re.compile(r"[,;]?\s*\b(?:and|then)\b\s*$", re.I)


def _place_writing(steps: list[dict[str, str]], goal: str, front_app: str | None) -> list[dict[str, str]]:
    """Make up texts only for documents. In a chat, an email or a web page the model has to see the screen."""
    where, opened = front_app, False
    if not _COMPOSE.search(goal) and any(s["kind"] == "write" and not _COMPOSE.search(s["what"]) for s in steps):
        # A reminder or an event is filled in on screen; only texts and tables are made up.
        steps = [s for s in steps if s["kind"] != "new_document" or NEW_DOCUMENT.search(goal)]
        steps = [{"kind": "on_screen", "task": goal.strip()} if s["kind"] == "write" else s for s in steps]
    result: list[dict[str, str]] = []
    for step in steps:
        if step["kind"] in ("open_app", "open_website"):
            where, opened = step.get("name"), True  # A website has no app name.
        no_document = where is None or is_browser(where) or _TO_SOMEONE.search(goal) is not None
        if step["kind"] == "write" and no_document:
            step = {"kind": "on_screen", "task": f"write {step['what']}"}
        elif step["kind"] == "new_document" and not NEW_DOCUMENT.search(goal) and (no_document or not opened):
            continue  # "Now write about cats" goes into the document in front.
        result.append(step)
    return result


_TO_SOMEONE = re.compile(r"\b(?:ask|e-?mail|mail|message|reply|send|tell (?!me\b))\b", re.I)


_SUM = re.compile(r"(?:please\s+)?(?:calculate|compute|work out|what is|what's|how much is)\s+([\d\s.,+*/()x\u00d7\u00f7^%-]+?)\s*[=?.]*", re.I)
_OPERATOR = re.compile(r"\d\s*[-+*/x\u00d7\u00f7^]\s*[\d(]")


def sum_steps(goal: str, front_app: str | None) -> list[dict[str, str]] | None:
    """The steps of a plain sum such as "calculate 30 / 4" if a calculator is in front."""
    match = _SUM.fullmatch(goal.strip())
    if match is None or not _OPERATOR.search(match.group(1)) or "calc" not in (front_app or "").lower():
        return None
    text = re.sub(r"\s+", "", match.group(1)).translate(str.maketrans({"x": "*", "\u00d7": "*", "\u00f7": "/"}))
    return [{"kind": "on_screen", "task": f"type {text} and press enter"}, {"kind": "answer"}]


def sum_result(text: str) -> str | None:
    """The result of a typed sum such as "240*0.15", to compare with what a calculator shows."""

    def _value(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -_value(node.operand) if isinstance(node.op, ast.USub) else _value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _SUM_SIGNS:
            return _SUM_SIGNS[type(node.op)](_value(node.left), _value(node.right))
        raise ValueError("not a plain sum")

    if len(text) > 100 or "%" in text or "//" in text:
        return None
    try:
        return f"{float(_value(ast.parse(text.strip(), mode='eval').body)):.10g}"
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
        return None


_SUM_SIGNS: dict[type, Any] = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_CHANGES = {
    "add": "add|new|create|insert|make|put|remind|schedule|set|book|save",
    "create": "create|make|new|add|build|start|write|draft|remind|schedule|set|insert",
    "delete": "delete|remove|clear|erase|empty|trash|get rid|clean",
    "remove": "delete|remove|clear|erase|empty|trash|get rid|clean",
    "send": "send|tell|ask|e-?mail|mail|message|reply|answer|text|say|write|share",
    "buy": "buy|order|purchase|get me|book",
    "save": "save|store|keep|export|download",
    "share": "share|send|post|publish",
    "post": "post|publish|share|send|tweet|comment",
    "close": "close|quit|exit|shut",
}


def invented_change(task: str, goal: str) -> str | None:
    """The change that a task or a button makes although the request does not ask for it, e.g. "delete"."""
    for verb, asked in _CHANGES.items():
        if re.search(rf"\b{verb}\b", task, re.I) and not re.search(rf"\b(?:{asked})", goal, re.I):
            return verb
    return None


def _site_name(site: str) -> str:
    host = re.sub(r"^https?://", "", site.strip().lower()).split("/")[0]
    parts = [part for part in host.split(".") if part not in ("www", "m", "en")]
    return parts[0] if parts else ""


# "Make a title slide" is a new presentation; "make the title bold" is not.
_MAKES_DOCUMENT = re.compile(
    r"\b(?:make|create|start|build|draft|design|write|prepare)\s+(?:me\s+)?(?:a|an|some|new)\s+(?:[\w-]+\s+){0,3}?"
    r"(?:presentation|slide ?show|slides?|deck|document|spreadsheet|workbook|table|poster|flyer|letter|invoice|resume|report)\b",
    re.I,
)


_ADDS = re.compile(r"\b(?:add|create|insert)\b", re.I)


def _adds_again(step: Mapping[str, str], earlier: Sequence[Mapping[str, str]]) -> bool:
    """Whether a step adds the very thing that an earlier one adds: "add a chart of the table", "insert a chart"."""
    task = _SELECT_FIRST.sub("", step.get("task", ""))
    if not _ADDS.search(task) or re.search(r"\b(?:another|second|two|more|\d+)\b", task, re.I):
        return False
    wanted = set(_words(_ADDS.sub(" ", task)).split()) - _FILLER - {"a", "an", "the", "select", "it", "and"}
    return bool(wanted) and any(_ADDS.search(s.get("task", "")) and wanted <= set(_words(s["task"]).split()) for s in earlier)


_FORMATTING = re.compile(r"\b(?:bold|italic|underlined?|bigger|smaller|larger|cent(?:er|re)(?:ed)?|colou?r|highlight(?:ed)?)\b", re.I)


def _names_site(goal: str, site: str) -> bool:
    return _site_name(site) in goal.lower().replace(" ", "") or re.search(r"\b(?:web|website|internet|online)\b", goal, re.I) is not None


_ONLY_CHANGES = re.compile(
    r"(?:please\s+|now\s+|then\s+)*(?:add|align|cent(?:er|re)|change|delete|format|highlight|insert|make|move|remove|rename|replace|set|underline)\b", re.I
)
_WANTS_TO_KNOW = re.compile(
    r"\?|\b(?:tell|show me|let me know|what|which|who|when|where|why|how|find|check|compare|look|read|search|calculate|result)\b", re.I
)


def _split_openings(raw_steps: Sequence[Any], apps: Sequence[str]) -> list[Any]:
    """Opening an app is a step of its own, also if the model hid it in "open System Settings and enable dark mode"."""
    result: list[Any] = []
    for raw in raw_steps:
        task = raw.get("task") if isinstance(raw, Mapping) and raw.get("kind") == "on_screen" else None
        opened, rest = leading_steps(task, apps) if isinstance(task, str) else ([], "")
        if rest and opened and all(step["kind"] == "open_app" for step in opened):
            result += [*opened, {**raw, "task": rest}]
        else:
            result.append(raw)
    return result


def clean_plan(raw_steps: Any, goal: str, apps: Sequence[str], front_app: str | None) -> list[dict[str, str]]:
    """Check the model's steps and repair the mistakes small models make. Empty if unusable."""
    if not isinstance(raw_steps, list):
        return []
    steps: list[dict[str, str]] = []
    asks = _QUESTION.search(goal.strip()) is not None
    wants_answer = asks or any(isinstance(raw, Mapping) and raw.get("kind") == "answer" for raw in raw_steps)
    for raw in _split_openings(raw_steps, apps)[:MAX_PLAN_STEPS]:
        fields = _STEP_FIELDS.get(str(raw.get("kind"))) if isinstance(raw, Mapping) else None
        if fields is None or not all(isinstance(raw.get(name), str) for name in fields):
            return []
        step = {"kind": str(raw["kind"]), **{name: raw[name].strip() for name in fields}}
        if step["kind"] == "open_website":
            app = next((a for a in apps_named_in(goal, apps) if a.lower() == _site_name(step["site"])), None)
            if app and not step["search"] and _words(step["site"]).strip() not in _words(goal):
                step = {"kind": "open_app", "name": app}  # "Open Gemini" means the installed app.
            elif step["search"] and (
                _site_name(step["site"]) in _TOPICS or _site_name(step["site"]) not in goal.lower().replace(" ", "")
            ):
                topic = _site_name(step["site"])
                if topic in _TOPICS and topic in _words(goal).split() and topic not in _words(step["search"]).split():
                    step["search"] = f"{topic} {step['search']}"  # "Tokyo" alone does not find its weather.
                step["site"] = "google.com"  # The model made the site up.
        if step["kind"] == "open_app":
            app = resolve_app(step["name"], apps)
            site = next((s for s in KNOWN_SITES if f" {s} " in _words(goal)), None)
            if site and not _mentions(goal, app or step["name"]) and step["name"].lower() in site:
                app, step["name"] = None, site  # "Gmail" is not the Mail app.
            if app is None and is_site(step["name"]):
                step = {"kind": "open_website", "site": step["name"], "search": ""}
            else:
                step["name"] = app or step["name"]
        searches = _SEARCHES.match(step.get("task", "")) and any(s["kind"] == "open_app" for s in steps[-1:])
        if searches:
            pass  # An app that was just opened does not show it yet, unlike a website with the results.
        elif step["kind"] == "on_screen" and _LOOK_UP.match(step["task"]) and not _DOES_MORE.search(step["task"]):
            step = {"kind": "answer"}  # "Find the best offer": the user wants to know it.
        elif step["kind"] == "on_screen" and wants_answer and (
            _ONLY_READS.match(step["task"]) or (_WORKS_OUT.match(step["task"]) and "calc" not in f"{front_app} {steps}".lower())
        ):
            step = {"kind": "answer"}
        if step["kind"] == "open_website" and step["search"] and steps and steps[-1]["kind"] == "open_app":
            if not is_browser(steps[-1]["name"]) and _mentions(goal, steps[-1]["name"]) and not _names_site(goal, step["site"]):
                step = {"kind": "on_screen", "task": f"search for {step['search']}"}  # In that app, not on the web.
        formats = _FORMATTING.search(goal) and re.match(r"(?:enter|type|write)\b", step.get("task", ""), re.I)
        if formats and not re.search(r"\b(?:enter|type|write)\b", goal, re.I):
            step["task"] = goal.strip()  # The text is there already.
        if step["kind"] == "on_screen" and invented_change(step["task"], goal):
            step["task"] = goal.strip()
            if step in steps:
                continue
        if step["kind"] == "on_screen" and wants_answer:
            step["task"] = _TELLING.sub("", step["task"])  # The answer step does that part.
            if "?" in step["task"] or re.match(r"(?:what|which|who|when|where|why|how)\b", step["task"], re.I):
                # Asked a question here, a small model types its own answer into the app.
                step["task"] = f"open what shows the answer to: {step['task']}"
        if any(not step[name] for name in ("name", "site", "task", "what") if name in step):
            return []
        if step["kind"] == "on_screen" and (writing := _write_steps(step["task"], goal)):
            steps += [s for s in writing if s not in steps]
        elif step["kind"] == "on_screen" and NEW_DOCUMENT.fullmatch(step["task"]):
            steps.append({"kind": "new_document"})
        else:
            steps.append(step)

    if _INBOX.search(goal):
        if is_browser(front_app):
            gmail = {"kind": "open_website", "site": "gmail.com", "search": ""}
            steps = [gmail if s["kind"] == "open_app" and not _mentions(goal, s["name"]) else s for s in steps]
        for step in steps:
            if step["kind"] == "open_website" and _site_name(step["site"]) == "google":
                step.update(site="gmail.com", search="")  # Emails are not found by searching the web.
    in_front = resolve_app(front_app, apps) or front_app if front_app else None
    # "Open numbers" also names an app that is really called "Numbers Creator Studio".
    named = {resolve_app(word, apps) for word in _words(goal).split() if word not in _FILLER} if in_front else set()
    steps = [s for s in steps if s["kind"] != "open_app" or s["name"] != in_front or s["name"] in named or _mentions(goal, s["name"])]
    steps = _place_writing(steps, goal, front_app)
    if steps and all(step["kind"] == "open_app" for step in steps):
        names = " ".join(step["name"] for step in steps)
        if set(_words(goal).split()) - set(_words(names).split()) - _FILLER - _OPENING_WORDS:
            # "Open the wallpaper settings" is more than opening System Settings.
            steps.append({"kind": "on_screen", "task": goal.strip()})
    for index, step in enumerate(steps):
        if step["kind"] in ("open_app", "open_website"):
            where = step["name"] if step["kind"] == "open_app" else "chrome"
            following = steps[index + 1]["kind"] if index + 1 < len(steps) else ""
            makes_one = following == "on_screen" and _MAKES_DOCUMENT.search(goal) and all(s["kind"] != "new_document" for s in steps)
            if (following == "write" or makes_one) and not is_browser(where) and not _THIS_DOCUMENT.search(goal):
                # Never write into a document that happens to be open.
                steps.insert(index + 1, {"kind": "new_document", "if_possible": "yes"})
    if is_browser(front_app) and _INBOX.search(goal) and all(step["kind"] == "answer" for step in steps):
        # The open page may show one old email instead of the inbox.
        steps.insert(0, {"kind": "open_website", "site": "gmail.com", "search": ""})

    if steps and steps[-1]["kind"] == "answer" and "calc" not in f"{front_app} {[s.get('name') for s in steps]}".lower():
        # The answer step works it out from what is on screen, without writing into the document.
        steps = [s for s in steps if s["kind"] != "on_screen" or not _WORKS_OUT.match(s["task"])]
    if any(s["kind"] == "new_document" for s in steps) and not re.search(r"\b(?:enter|return)\b", goal, re.I):
        steps = [{**s, "task": _THEN_ENTER.sub("", s["task"])} if s["kind"] == "on_screen" else s for s in steps]
    if steps and steps[-1]["kind"] == "answer" and _ONLY_CHANGES.match(goal.strip()) and not _WANTS_TO_KNOW.search(goal):
        if len(steps) == 1:
            steps.append({"kind": "on_screen", "task": goal.strip()})  # Not to be told how to do it.
            steps.reverse()
        steps.pop()  # Whoever says "add a chart" wants the chart, not a description of the screen.
    if steps and steps[-1]["kind"] != "answer" and asks:
        steps.append({"kind": "answer"})
    if only_asks(goal) and len(steps) > 1 and steps[-1]["kind"] == "answer" and "calc" not in f"{front_app} {[s.get('name') for s in steps]}".lower():
        # "Select the table and press sum": the answer step adds up what it sees, and nothing gets changed.
        steps = [s for s in steps if s["kind"] != "on_screen" or not _USES_FORMULA.search(s["task"])]

    steps = [step for index, step in enumerate(steps) if not _adds_again(step, steps[:index])]
    result: list[dict[str, str]] = []
    wants_answer = any(step["kind"] == "answer" for step in steps)
    for index, step in enumerate(steps):
        following = steps[index + 1] if index + 1 < len(steps) else None
        if step["kind"] == "open_app" and not _mentions(goal, step["name"]):
            if following and is_browser(step["name"]):
                continue  # Nobody asked for it: websites open in the default browser.
        if step["kind"] == "open_website" and following and following["kind"] == "on_screen":
            if step["search"] and following["task"].lower().startswith("click") and _words(step["search"]) in _words(following["task"]):
                step = {**step, "search": ""}  # The word is something to click, not to search for.
        if step["kind"] == "open_website" and wants_answer and result and result[-1]["kind"] == "open_website":
            result.append({"kind": "answer"})  # Read each page before leaving it.
        if not result or result[-1] != step:
            result.append(step)
    return result
