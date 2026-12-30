"""Make up the content of a document: prose, or a table with numbers for a spreadsheet."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from hai.agent.loop import ModelFormatError

MAX_ROWS = 40
MAX_COLUMNS = 14

TABLE_PROMPT = """You fill spreadsheets. Make the table the user asks for, ready to use.

Reply with one JSON object. Separate the cells of a row with " | ":
{"columns":["Item","Price (USD)"],"rows":["Desk | 120","Chair | 45","Lamp | 30"],"total":true} with every row in one string
- "columns": short headers, first for the names, then only for what the request asks about them. Put the unit or currency in the header.
- "rows": 6 to 15 rows. If the request says how many things, e.g. "5 countries", make exactly that many. Every row has one cell per column.
- Numbers are plain digits without currency signs, commas or units: 85000.
- Use realistic example numbers if the user gives none. Never leave number cells empty.
- "total": true if it makes sense to add up the number columns. Do not add a total row yourself.
"""
_TABLE_WORDS = re.compile(r"\b(?:sheet|spreadsheet|table|workbook|columns?|budget|csv)\b", re.I)
_SPREADSHEET_APPS = re.compile(r"\b(?:excel|numbers|sheets|calc|csv)\b", re.I)
_NUMBERS = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _object(**properties: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_ROW = {"type": "string", "maxLength": 300}
def table_format(what: str) -> dict[str, Any]:
    """The reply format, with no more columns than the request needs: a small model never stops adding some."""
    columns = {"type": "array", "minItems": 1, "maxItems": columns_wanted(what), "items": {"type": "string", "maxLength": 40}}
    rows = {"type": "array", "minItems": 1 if entries_wanted(what) else 4, "maxItems": MAX_ROWS, "items": _ROW}
    schema = _object(columns=columns, rows=rows, total={"type": "boolean"})
    return {"type": "json_schema", "json_schema": {"name": "table", "strict": True, "schema": schema}}


_COLUMN_COUNT = re.compile(r"\b(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten)\s+columns?\b", re.I)


def columns_wanted(what: str) -> int:
    """At most this many columns: the names, and one for each thing the request lists about them."""
    if match := _COLUMN_COUNT.search(what):
        number = match.group(1).lower()
        return min(MAX_COLUMNS, max(1, int(number) if number.isdigit() else _NUMBERS.index(number) + 2))
    listed = len(re.findall(r",(?:\s*and\b)?|\band\b|&|\+", what))
    least = 3 if re.search(r"\b(?:budget|invoice|plan|schedule|trip|tracker|agenda|calendar)\b", what, re.I) else 2
    return min(MAX_COLUMNS, max(least, 2 + listed))


def wants_table(what: str, app: str | None) -> bool:
    """Whether the content is a table: the app is made for them, or the user asked for one."""
    return _SPREADSHEET_APPS.search(app or "") is not None or _TABLE_WORDS.search(what) is not None


LIST_PROMPT = """You write lists. Write the list the user asks for, ready to use.

Reply with one JSON object: {"title":"...","items":["...","..."]}
- "title": a short title.
- "items": 5 to 15 different entries of a few words each, without numbers or dashes in front. If the request says how many, exactly that many.
"""
LIST_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "list",
        "strict": True,
        "schema": _object(
            title={"type": "string", "maxLength": 80},
            items={"type": "array", "minItems": 1, "maxItems": 30, "items": {"type": "string", "maxLength": 90}},
        ),
    },
}
_LISTS = re.compile(r"^(?:me\s+)?(?:an?|the|some|my)?\s*(?:(?!about|for|of|with)[\w-]+\s+){0,3}?(?:check)?list\b", re.I)


def wants_list(what: str) -> bool:
    return _LISTS.search(what.strip()) is not None


def list_text(reply: Mapping[str, Any]) -> str:
    raw = reply.get("items")
    entries = [re.sub(r"^[-*\u2022\s]+", "", " ".join(str(entry).split())) for entry in raw] if isinstance(raw, list) else []
    first: dict[str, str] = {}
    for entry in filter(None, entries):
        first.setdefault(entry.lower(), entry)  # Each one once.
    entries = list(first.values())
    if not entries:
        raise ModelFormatError("the model made no list")
    title = " ".join(str(reply.get("title") or "").split())
    return "\n".join([*([title, ""] if title else []), *(f"- {entry}" for entry in entries)])


def without_repeats(text: str) -> str:
    """The text without lines and paragraphs that are there already. Small models can get stuck in a list."""
    paragraphs: list[str] = []
    seen: set[str] = set()
    entries: set[str] = set()
    for paragraph in re.split(r"\n\s*\n", text):
        lines = []
        for line in paragraph.split("\n"):
            entry = line.strip().lower()
            if entry.startswith(("- ", "* ", "\u2022")):
                if entry in entries:
                    continue
                entries.add(entry)
            lines.append(line)
        plain = " ".join("\n".join(lines).split()).lower()
        if plain and not (plain in seen and len(plain) > 60):  # A poem may repeat a short line.
            seen.add(plain)
            paragraphs.append("\n".join(lines))
    return "\n\n".join(paragraphs)


def _cell(value: Any) -> str:
    text = " ".join(str(value).split())
    plain = re.sub(r"[,\u00a5$\u20ac\u00a3\s]", "", text)
    if _NUMBER.fullmatch(plain):
        return plain
    # The model only fills in values. A cell starting like this would run as a formula.
    return text.lstrip("=+@-").strip() if text[:1] in "=+@-" else text


_ENTRIES = re.compile(
    rf"\b(?:of|for|with|listing|comparing)\s+(?:the\s+|my\s+)?(?:\w+\s+)?(\d{{1,2}}|{'|'.join(_NUMBERS)})\s+(?!columns?\b|people\b|persons?\b|%)(?:\w+\s+)?\w+s\b"
    r"|\b(\d{1,2})\s+(?:rows|entries|items|lines)\b",
    re.I,
)


def entries_wanted(what: str) -> int | None:
    """How many rows "a table of 4 planets" has. Small models list all eight."""
    match = _ENTRIES.search(what)
    if match is None or re.search(r"\b(?:budget|plan|schedule|trip)\b", what[: match.start() + 1], re.I):
        return None  # "A budget for 2 kids" has more rows than kids.
    number = match.group(2) or match.group(1).lower()
    return int(number) if number.isdigit() else _NUMBERS.index(number) + 2


def lacks_cells(reply: Mapping[str, Any], wanted: int | None = None) -> str | None:
    """What to tell the model if its table is broken or lacks the last column of every row."""
    columns, rows = reply.get("columns"), reply.get("rows")
    if not isinstance(columns, list) or not isinstance(rows, list) or not columns:
        return None
    # The model sometimes loses track of the quotes and writes "], " or "true" into the rows.
    broken = any(isinstance(row, str) and (not re.search(r"\w", row) or row.strip().lower() in ("true", "false")) for row in rows)
    if broken or (wanted is None and len(rows) < 2):
        return f"Make 8 rows. Every row is one string with {len(columns)} values: {' | '.join(map(str, columns))}"
    if len(columns) < 3:
        return None
    short = [row for row in rows if isinstance(row, str) and "|" in row and row.strip(" |").count("|") + 1 < len(columns)]
    if len(short) * 2 <= len(rows):
        return None
    return f"Every row needs {len(columns)} values, in this order: {' | '.join(map(str, columns))}"


def table_text(reply: Mapping[str, Any], formulas: bool, limit: int = MAX_ROWS) -> tuple[str, int]:
    """The table as text with tabs between the cells, and its number of rows without header and total."""
    raw_header, raw_rows = reply.get("columns"), reply.get("rows")
    columns = raw_header.strip(" |").split("|") if isinstance(raw_header, str) else raw_header
    if not isinstance(columns, list) or not any(str(name).strip() for name in columns) or not isinstance(raw_rows, list):
        raise ModelFormatError("the model made no table")
    header = [_cell(name) or f"Column {i}" for i, name in enumerate(columns[:MAX_COLUMNS], 1)]
    width = len(columns)
    if width > 1 and not len(raw_rows) % width and not any("|" in str(raw) for raw in raw_rows):
        # Every cell came as a row of its own.
        raw_rows = [" | ".join(map(str, raw_rows[i : i + width])) for i in range(0, len(raw_rows), width)]
    rows: list[list[str]] = []
    for raw in raw_rows[: min(limit, MAX_ROWS)]:
        cells = [_cell(value) for value in raw.strip().strip("|").split("|")][: len(header)] if isinstance(raw, str) else []
        if any(cells) and not (reply.get("total") is True and cells[0].lower() in ("total", "sum")):
            rows.append(cells + [""] * (len(header) - len(cells)))
    if not rows:
        raise ModelFormatError("the model made an empty table")
    lines = [header, *rows]
    if reply.get("total") is True and len(header) > 1:
        lines.append(_total_row(rows, len(header), formulas))
    return "\n".join("\t".join(line) for line in lines), len(rows)


def _total_row(rows: Sequence[Sequence[str]], width: int, formulas: bool) -> list[str]:
    total = ["Total"]
    for column in range(1, width):
        values = [row[column] for row in rows]
        if not all(_NUMBER.fullmatch(value) for value in values):
            total.append("")
        elif formulas:
            letter = chr(ord("A") + column)
            total.append(f"=SUM({letter}2:{letter}{len(rows) + 1})")
        else:
            total.append(f"{sum(float(value) for value in values):g}")
    return total
