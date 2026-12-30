"""Check the result against the request before Seadive says that it is done.

The model gets what changed in the window, which Seadive works out itself, so it does not have to
remember how the window looked before.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from hai.driver.ax_items import ScreenItem

MAX_CHANGES = 25

# Asked below the list of items, which the model has read already for the last step, so it takes only a moment.
CHECK_QUESTION = """Do not act now. Check the work of the assistant that did the steps above. A click can hit the wrong thing or do nothing, so a step proves nothing: only the items and changes count. Reply with one JSON object: {"evidence":"the item or change that shows the result, or what is there instead, under 20 words","result":"yes"}
- "result":"yes": the items or changes show what the request asked for.
- "result":"no": something else happened, e.g. a window or dialog is open that has nothing to do with the request, another page is open, the wrong item or only a part of it is selected or changed, an entry is missing or in the wrong place.
- "result":"unclear": the lists cannot show it.
Something that was already right before counts as "yes". Do not ask for more than the request says.
"""
CHECK_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "check",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "evidence": {"type": "string", "maxLength": 200},
                "result": {"enum": ["yes", "no", "unclear"]},
            },
            "required": ["evidence", "result"],
            "additionalProperties": False,
        },
    },
}


def changes(before: Sequence[ScreenItem], after: Sequence[ScreenItem]) -> list[str]:
    """What is new, gone or different in the window, in plain words."""
    old, new = [i for i in before if not i.scroll], [i for i in after if not i.scroll]
    gone = Counter((i.kind, i.label) for i in old)
    gone.subtract((i.kind, i.label) for i in new)
    states = {(i.kind, i.label): i.state for i in old}
    lines: list[str] = []
    left = {key: count for key, count in gone.items() if count > 0}
    for item in new:
        key = (item.kind, item.label)
        if gone[key] < 0:
            gone[key] += 1
            lines.append(f"new {item.kind}: {item.label}" + (f" [{item.state}]" if item.state else ""))
        elif key in states and states[key] != item.state and gone[key] == 0:
            lines.append(f"{item.kind} {item.label}: was [{states[key]}], now [{item.state}]")
    lines += [f"gone {kind}: {label}" for kind, label in left]
    return lines


def check_lines(request: str, steps: Sequence[str], before: Sequence[ScreenItem], after: Sequence[ScreenItem]) -> list[str]:
    changed = changes(before, after) if before else []
    if len(changed) > MAX_CHANGES:
        changed = [*changed[:MAX_CHANGES], "and more"]
    opened = [line.removeprefix("new window title: ") for line in changed if line.startswith("new window title: ")]
    return [
        "The assistant tried:\n" + ("\n".join(f"- {step}" for step in steps) or "- nothing"),
        "Changed since the start:\n" + ("\n".join(changed) or "nothing that the list shows"),
        f"Now in front is the window: {', '.join(opened)}" if opened else "The same window as at the start is in front.",
        f"User request: {request}",
        CHECK_QUESTION,
    ]
