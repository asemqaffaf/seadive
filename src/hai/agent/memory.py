"""Remember the last requests, so "still wrong" or "make it shorter" make sense."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

REMEMBERED = 4

FOLLOW_UP_PROMPT = """The user gives requests to an assistant that controls their Mac. Turn the new message into one complete request that makes sense without the earlier ones.

Reply with one JSON object: {"kind":"new","earlier":1,"request":"..."}
- "kind":"new": a request of its own that has nothing to do with the earlier ones. "request": copy the message.
- "kind":"redo": the user says that a result is wrong or wants the text or table different, e.g. "shorter". "request": ask for the whole thing again, in which app, in a new document if it was a document, and what must be different.
- "kind":"next": a further step on the result that is open now, e.g. "make it bold", "add a chart", "save it". "request": only this further step, with "it" replaced by what it means. Do not repeat the earlier request. "It" after a calculation is its result.
- "earlier": the number of the earlier request that the new message is about. Usually the last one.
- Never add wishes the user did not state.

Example: earlier "open pages and write a text about cats", done, result "wrote 200 words". New message "too long" -> {"kind":"redo","earlier":1,"request":"open pages, create a new document and write a short text about cats, much shorter than 200 words"}. New message "make the title bold" -> {"kind":"next","earlier":1,"request":"make the title of the text about cats bold"}
Example: earlier "calculate 5 times 6", result "30". New message "now divide it by 4" -> {"kind":"next","earlier":1,"request":"calculate 30 / 4"}
"""
FOLLOW_UP_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "request",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "kind": {"enum": ["new", "redo", "next"]},
                "earlier": {"type": "integer", "minimum": 1, "maximum": REMEMBERED},
                "request": {"type": "string", "maxLength": 500},
            },
            "required": ["kind", "earlier", "request"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class PastRequest:
    said: str  # What the user typed or said.
    meant: str  # The complete request Seadive worked on.
    app: str  # The app in front at the end.
    result: str
    text: str = ""  # What Seadive wrote into a document.

    def describe(self) -> str:
        meant = f" (meaning: {self.meant})" if self.meant != self.said else ""
        return f'"{self.said}"{meant}; app in front afterwards: {self.app or "unknown"}; result: {self.result}'


_POINTS_HERE = re.compile(r"\b(?:this|these|here|current|selected|selection|in front|on (?:the|my) screen)\b", re.I)


def points_here(message: str) -> bool:
    """Whether the message is about what the user looks at now, e.g. "summarize this page", and not about an earlier task."""
    return _POINTS_HERE.search(message) is not None


_MEANS_RESULT = re.compile(r"\b(?:it|its|they|them|their|that|those|he|him|his|she|her|ones?)\b", re.I)


def means_result(message: str) -> bool:
    """Whether the message is about something that was mentioned before, e.g. "how much is it?"."""
    return _MEANS_RESULT.search(message) is not None


_SMALL_WORDS = frozenset("add and for from how into make much new open put some that the then with write".split())


def names_task(message: str, past: PastRequest) -> bool:
    """Whether the message names an earlier task, e.g. "the title of the poem"."""
    said, task = (
        {word.removesuffix("s") for word in re.findall(r"\w{3,}", text.lower())} - _SMALL_WORDS for text in (message, f"{past.said} {past.meant} {past.app}")
    )
    return bool(said & task)


def is_open_already(search: str, message: str, past: PastRequest) -> bool:
    """Whether a planned search is the one of the earlier task, so "open the first result" does not need it again."""
    words = set(re.findall(r"\w+", search.lower()))
    return bool(words) and words <= set(re.findall(r"\w+", f"{past.said} {past.meant}".lower())) and not words & set(re.findall(r"\w+", message.lower()))


def with_own_words(message: str, request: str, past: PastRequest) -> str:
    """The completed request, or the two tasks put together if the model made up a number, e.g. another phone."""
    known = re.findall(r"\d+", f"{message} {past.said} {past.meant} {past.result}")
    invented = [number for number in re.findall(r"\d+", request) if number not in known]
    return f"{message.strip().rstrip('.')} (this is about the earlier request: {past.meant})" if invented else request


_REVISE = re.compile(
    r"(?!.*\b(?:bold|italic|underlined?|colou?r|cent(?:er|re)|font|size|bigger|larger|row|column|cell|title|save|print|send|e-?mail)\b)"
    r"(?:(?:please|now|and|can you|could you)\s+)*"
    r"(?:(?:make|write|rewrite|say|translate|shorten|simplify|improve|turn|change)\b.*\b(?:it|this|that|the (?:text|poem|story|letter|essay|article))\b"
    r"|(?:too|much|more|less|a bit|even)\b).*",
    re.I | re.S,
)


_CALCULATES_ON = re.compile(
    r"(?:(?:please|now|and|then)\s+)*(?P<verb>add|plus|subtract|minus|take away|multiply|times|divide)\b\s*(?:(?:it|that|this|the result)\s+)?"
    r"(?:(?:by|with)\s+)?(?P<number>\d+(?:\.\d+)?)(?:\s+(?:to|from)\s+(?:it|that|this|the result))?[.!]?",
    re.I,
)
_SIGNS = {"add": "+", "plus": "+", "subtract": "-", "minus": "-", "take away": "-", "multiply": "*", "times": "*", "divide": "/"}


def next_sum(past: Sequence[PastRequest], message: str) -> str | None:
    """ "Now divide it by 4" after the result 36 in a calculator is the sum 36 / 4."""
    match = _CALCULATES_ON.fullmatch(message.strip())
    if match is None or not past or "calc" not in past[-1].app.lower():
        return None
    numbers = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", past[-1].result))
    return f"calculate {numbers[-1]} {_SIGNS[match['verb'].lower()]} {match['number']}" if numbers else None


def revised_text(past: Sequence[PastRequest], message: str) -> str | None:
    """The text Seadive wrote last, if the message asks for another version of it, e.g. "make it shorter"."""
    if not past or _REVISE.fullmatch(message.strip()) is None:
        return None
    # The title may have been made bold since then, but nothing else was written and the app is the same.
    for request in reversed(past):
        if request.app != past[-1].app:
            return None
        if request.text:
            # A table is not a text, and neither is the title of a slide.
            return request.text if "\t" not in request.text and re.search(r"[.!?,\n]", request.text) else None
    return None


_SHORTER = re.compile(r"\b(?:short(?:er|en)?|less|brief(?:er)?|too long|cut|trim|condense|summari[sz]e)\b", re.I)
_LONGER = re.compile(r"\b(?:longer|more|expand|extend|too short)\b", re.I)


def words_wanted(message: str, text: str) -> int | None:
    """How many words the new version should have, because small models do not get "shorter" right alone."""
    count = len(text.split())
    if re.search(r"\btoo short\b", message, re.I) or (_LONGER.search(message) and not _SHORTER.search(message)):
        return round(count * 1.6)
    return max(round(count * 0.45), 15) if _SHORTER.search(message) else None


def length_wish(words: int, like: str = "") -> str:
    """The length as something a small model can count. It writes the usual length if it is told only the words."""
    lines = [line for line in like.splitlines() if line.strip()]
    more = words - len(like.split())
    if like and more > 0:
        if len(lines) > 3 and len(like) / len(lines) < 60:
            return f"Keep every line and add {max(2, round(more * len(lines) / len(like.split())))} new lines, each on a line of its own."
        return f"Keep everything and add {max(1, round(more / 60))} new paragraphs of 4 sentences each."
    if len(lines) > 3 and len(like) / len(lines) < 60:  # A poem or a list
        count = max(2, round(words / (len(like.split()) / len(lines))))
        return f"Write only {count} lines in all, each on a line of its own."
    if like and words < 80:
        return f"Leave out the details and sum it up in only {max(2, round(words / 16))} sentences."
    paragraphs = max(1, round(words / 60))
    sentences = max(2, round(words / 15 / paragraphs))
    return f"Write only {paragraphs} paragraph{'s' * (paragraphs > 1)} with {sentences} sentences each, about {words} words in all."


def follow_up_message(past: Sequence[PastRequest], message: str) -> str:
    earlier = "\n".join(f"{i}. {request.describe()}" for i, request in enumerate(past[-REMEMBERED:], 1))
    return f"Earlier requests, oldest first:\n{earlier}\n\nNew message: {message}"
