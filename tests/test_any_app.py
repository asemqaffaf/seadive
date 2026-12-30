"""Seadive reads the items of any app from macOS, makes tables, and understands follow-ups."""

from __future__ import annotations

import io
import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw

from hai.agent import checking, memory, planner, screen_list, writing
from hai.agent.loop import ModelFormatError, RetypeGuard, StepOutcome, TurnRecord
from hai.agent.memory import PastRequest
from hai.agent.planner import clean_plan, sum_result, sum_steps
from hai.agent.providers import openai_compat
from hai.agent.providers.openai_compat import OpenAICompatibleProvider
from hai.agent.shortcuts import plain_search, searches_here, small_talk
from hai.desktop import hotkeys
from hai.driver import ax_items, front_app, menu_commands, visible_text
from hai.driver.ax_items import ScreenItem
from hai.driver.base import Action, ScreenFrame, dispatch_action, validate_action
from hai.driver.macos_local import MacOSLocalDriver
from hai.driver.mock import MockDriver
from hai.safety.gate import KEYBOARD_ACTION_KINDS, SafetyDecision

BOUNDS = SimpleNamespace(origin_x=0.0, origin_y=0.0, width=1000.0, height=1000.0)


class _Ax:
    """The few Accessibility calls the reader uses, on elements made of dicts."""

    kAXValueCGPointType, kAXValueCGSizeType, kAXValueAXErrorType = 1, 2, 5

    def __init__(self, front: dict[str, Any] | None = None) -> None:
        self.front = front
        self.woken = False

    def AXUIElementCreateSystemWide(self) -> dict[str, Any]:
        return {"AXFocusedApplication": self.front}

    def AXUIElementGetPid(self, element: Any, _: None) -> tuple[int, int]:
        return 0, 12345678

    def AXUIElementSetMessagingTimeout(self, element: Any, seconds: float) -> int:
        return 0

    def AXUIElementSetAttributeValue(self, element: Any, name: str, value: Any) -> int:
        self.woken = True
        return 0

    def AXUIElementCopyAttributeValue(self, element: Any, name: str, _: None) -> tuple[int, Any]:
        return (0, element[name]) if element.get(name) is not None else (-25212, None)

    def AXUIElementCopyMultipleAttributeValues(self, element: Any, names: Any, *_: Any) -> tuple[int, list[Any]]:
        return 0, [element.get(name, "missing!") for name in names]

    def AXValueGetType(self, value: Any) -> int:
        return 5 if value == "missing!" else 0

    def AXValueGetValue(self, value: Any, kind: int, _: None) -> tuple[bool, Any]:
        point = kind == self.kAXValueCGPointType
        return True, SimpleNamespace(x=value[0], y=value[1]) if point else SimpleNamespace(width=value[0], height=value[1])


def _el(role: str, x: float, y: float, w: float, h: float, *children: Any, **values: Any) -> dict[str, Any]:
    names = {f"AX{name}": value for name, value in values.items()}
    return {"AXRole": role, "AXPosition": (x, y), "AXSize": (w, h), "AXChildren": list(children), **names}


def _app(*children: Any, menus: tuple[Any, ...] = ()) -> dict[str, Any]:
    window = _el("AXWindow", 0, 0, 1000, 1000, *children)
    apple = _el("AXMenuBarItem", 0, 0, 20, 20, Title="Apple")
    return {"AXFocusedWindow": window, "AXMenuBar": {"AXChildren": [apple, *menus]}}


def _read(app: dict[str, Any]) -> list[ScreenItem]:
    return ax_items.read_items(_Ax(), app, BOUNDS)


def test_buttons_fields_and_texts_are_listed_with_their_middle_and_state() -> None:
    items = _read(
        _app(
            _el("AXButton", 100, 100, 50, 20, _el("AXStaticText", 105, 105, 20, 10, Value="Save"), Title="Save"),
            _el("AXTextField", 200, 100, 100, 20, Description="Name", Value="Kim", Focused=True),
            _el("AXCheckBox", 300, 100, 20, 20, Title="Bold", Value=1),
            _el("AXButton", 400, 100, 20, 20, Title="Undo", Enabled=False),
            _el("AXStaticText", 500, 100, 50, 20, Value="Ready"),
        )
    )
    assert [(i.kind, i.label, i.state) for i in items] == [
        ("button", "Save", ""),
        ("field", "Name", 'contains "Kim", focused'),
        ("checkbox", "Bold", "on"),
        ("button", "Undo", "disabled"),
        ("text", "Ready", ""),
    ]
    assert (items[0].x, items[0].y) == (125, 110)


def test_items_that_are_scrolled_out_of_view_tell_how_far_to_scroll() -> None:
    items = _read(
        _app(
            _el(
                "AXScrollArea", 0, 100, 500, 200,
                _el("AXButton", 10, 150, 50, 20, Title="Seen"),
                _el("AXButton", 10, 600, 50, 20, Title="Below"),
            )  # fmt: skip
        )
    )
    assert [(i.label, i.state, i.scroll, i.y) for i in items] == [("Seen", "", 0, 160), ("Below", "further down", 410, 200)]
    assert [i.label for i in screen_list.shortlist(items, "click Seen")] == ["Seen"]
    assert [i.label for i in screen_list.shortlist(items, "click below")] == ["Seen", "Below"]
    raw = [{"kind": "click", "item": 2}, {"kind": "press_key", "key": "enter"}]
    assert screen_list.needs_scroll(raw, items) and not screen_list.needs_scroll(raw[1:], items)
    (scroll,) = screen_list.to_raw_actions(raw[0], items)
    assert (scroll["kind"], scroll["direction"], scroll["magnitude"], scroll["y"]) == ("scroll", "down", 410, 200)


def test_a_switch_is_not_flipped_back() -> None:
    row, bold, button = _click(2), _click(1), {"kind": "press_key", "key": "enter"}
    assert screen_list.without_switching_back([row, bold], TABLE, set()) == [row, bold]
    assert screen_list.without_switching_back([row, bold], TABLE, {"bold"}) == []  # Selecting alone does nothing.
    assert screen_list.without_switching_back([bold, button], TABLE, {"bold"}) == [button]


def test_what_is_in_a_field_is_not_its_name() -> None:
    items = _read(_app(_el("AXTextField", 1, 1, 90, 20, Value="old word")))
    assert [(i.label, i.state) for i in items] == [("", 'contains "old word"')]


@pytest.mark.parametrize(
    ("goal", "app", "typed"),
    [
        ("calculate 84 + 16", "Calculator", "84+16"),
        ("what is 6 x (7-2)?", "Calculator", "6*(7-2)"),
        ("calculate 30 / 4", "Safari", None),
        ("calculate my taxes", "Calculator", None),
        ("what is 2026", "Calculator", None),
    ],
)
def test_plain_sums_need_no_model(goal: str, app: str, typed: str | None) -> None:
    steps = sum_steps(goal, app)
    assert (steps and steps[0]["task"]) == (typed and f"type {typed} and press enter")


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("The screenshot does not show the current weather for Paris.", True),
        ("It isn't visible on this page", True),
        ("It is 12 degrees in Paris.", False),
        ("The cheapest lamp is 20 dollars", False),
    ],
)
def test_answers_that_admit_to_see_nothing(answer: str, expected: bool) -> None:
    assert (openai_compat._NOT_SHOWN.search(answer) is not None) is expected


def test_a_shortcut_that_worked_is_not_used_again_at_once() -> None:
    guard = RetypeGuard()
    bold = Action(kind="hotkey", keys=("meta", "b"))
    guard.record(bold)
    assert guard.is_repeat_shortcut(bold)
    guard.record(Action(kind="click", x=1, y=1))
    assert not guard.is_repeat_shortcut(bold)
    undo = Action(kind="hotkey", keys=("meta", "z"))
    guard.record(undo)
    assert not guard.is_repeat_shortcut(undo)


def test_the_same_value_can_go_into_several_cells() -> None:
    guard = RetypeGuard()
    for cell in ("B2", "B3", "B4"):
        action = Action(kind="type_text", text="120", intent=f"Type into {cell}")
        assert not guard.is_repeat(action)
        guard.record(action)
    assert guard.is_repeat(action)


def test_only_an_open_menu_can_be_used() -> None:
    copy = _el("AXMenuItem", 100, 40, 80, 20, Title="Copy")
    menu = _el("AXMenuBarItem", 100, 0, 40, 20, _el("AXMenu", 100, 20, 100, 200, copy), Title="Edit", Selected=True)
    button = _el("AXButton", 100, 500, 50, 20, Title="Save")
    assert [(i.kind, i.label) for i in _read(_app(button, menus=(menu,)))] == [("menu item", "Copy")]
    menu["AXSelected"] = False
    assert [(i.kind, i.label) for i in _read(_app(button, menus=(menu,)))] == [("menu", "Edit"), ("button", "Save")]


def _grid(rows: list[list[str]]) -> dict[str, Any]:
    """A spreadsheet as Excel reports it: A, B, C above, numbers on the left, empty cells around the content."""
    names = _el("AXRow", 0, 100, 400, 20, *(_el("AXCell", 100 * i, 100, 100, 20, Description=n) for i, n in enumerate(["All", "A", "B", "C"])))
    lines = [names]
    for number, row in enumerate(rows, 1):
        y = 100 + 20 * number
        cells = [_el("AXCell", 0, y, 100, 20, Description=str(number), Enabled=False)]
        for i, text in enumerate(row, 1):
            inner = _el("AXGroup", 100 * i, y, 100, 20, Value=text)
            cells.append(_el("AXCell", 100 * i, y, 100, 20, inner, Enabled=False, Selected=number == 1))
        lines.append(_el("AXRow", 0, y, 400, 20, *cells))
    return _el("AXTable", 0, 100, 400, 800, *lines)


def test_tables_are_listed_by_row_and_empty_cells_do_not_crowd_the_list() -> None:
    items = _read(_app(_grid([["Item", "Price", ""], ["Desk", "120", ""], ["", "", ""], ["", "", ""], ["", "", ""]])))
    rows = [i for i in items if i.kind == "row"]
    assert [(i.label, i.x, i.y) for i in rows] == [("1 | Item | Price", 50, 130), ("2 | Desk | 120", 50, 150)]
    cells = [(i.label, i.state) for i in items if i.kind == "cell"]
    assert [i.label for i in items if i.kind == "column"] == ["A", "B", "C"]
    assert cells == [
        ("A1 = Item", "selected"),
        ("B1 = Price", "selected"),
        ("A2 = Desk", ""),
        ("B2 = 120", ""),
        ("A3", "empty"),  # The next free row, for adding something.
        ("B3", "empty"),
    ]


def test_list_rows_carry_the_text_inside_them() -> None:
    row = _el("AXRow", 0, 100, 200, 30, _el("AXCell", 0, 100, 200, 30, _el("AXStaticText", 10, 105, 90, 20, Value="Bluetooth")), Selected=True)
    items = _read(_app(_el("AXOutline", 0, 100, 200, 500, row)))
    assert items == [ScreenItem("row", "Bluetooth", 100, 115, "selected")]


def test_web_based_apps_are_asked_to_report_their_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ax_items.time, "sleep", lambda _: None)
    ax = _Ax(_app())
    assert ax_items.read_front_items(ax, BOUNDS) == []
    assert ax.woken


ITEMS = [
    ScreenItem("field", "Search", 100, 50, "empty"),
    ScreenItem("field", "Name", 200, 50, 'contains "Kim"'),
    ScreenItem("row", "1 | Item | Price", 10, 100),
    ScreenItem("cell", "B2 = 120", 60, 120),
    ScreenItem("checkbox", "Bold", 300, 20, "off"),
]


def test_list_numbers_become_clicks_at_the_item() -> None:
    (click,) = screen_list.to_raw_actions({"kind": "click", "item": 3}, ITEMS)
    assert (click["x"], click["y"], click["intent"]) == (10, 100, "Click 1 | Item | Price")


def test_typing_replaces_what_a_field_contains_and_finishes_a_cell() -> None:
    def _kinds(item: int) -> list[str]:
        raw = {"kind": "type_text", "item": item, "text": "60", "press_enter": False}
        return [a["kind"] + ("+enter" if a.get("press_enter") else "") for a in screen_list.to_raw_actions(raw, ITEMS)]

    assert _kinds(0) == ["type_text"]
    assert _kinds(1) == ["click", "type_text"]
    assert _kinds(2) == ["click", "hotkey", "type_text"]
    assert _kinds(4) == ["click", "type_text+enter"]


@pytest.mark.parametrize("item", [6, -1, None, True, "3"])
def test_items_that_do_not_exist_are_refused(item: Any) -> None:
    with pytest.raises(ModelFormatError):
        screen_list.to_raw_actions({"kind": "click", "item": item}, ITEMS)


def test_the_shortlist_keeps_what_the_task_names() -> None:
    items = [ScreenItem("cell", f"C{i} = {i}", 5, i) for i in range(300)]
    items += [ScreenItem("text", f"text {i}", 5, i) for i in range(100)] + [ScreenItem("button", "Wallpaper", 1, 1)]
    short = screen_list.shortlist(items, "open the wallpaper, then change C250")
    assert len(short) <= screen_list.MAX_LISTED
    assert {"Wallpaper", "C250 = 250"} <= {i.label for i in short}


def test_table_has_a_total_that_the_spreadsheet_adds_up() -> None:
    reply = {"columns": "Item | Price (USD) | Note", "rows": ["Desk | $1,200 | oak", "Chair | 45", "Total | 1245"], "total": True}
    text, rows = writing.table_text(reply, formulas=True)
    assert rows == 2
    assert text == "Item\tPrice (USD)\tNote\nDesk\t1200\toak\nChair\t45\t\nTotal\t=SUM(B2:B3)\t"
    assert writing.table_text(reply, formulas=False)[0].endswith("Total\t1245\t")


def test_the_model_cannot_put_formulas_into_a_table() -> None:
    reply = {"columns": "A | B", "rows": ['=HYPERLINK("http://x") | +1+1'], "total": False}
    assert writing.table_text(reply, formulas=True)[0] == 'A\tB\nHYPERLINK("http://x")\t1+1'


@pytest.mark.parametrize("reply", [{}, {"columns": "A", "rows": []}, {"columns": " | ", "rows": ["x"]}])
def test_a_broken_table_is_refused(reply: dict[str, Any]) -> None:
    with pytest.raises(ModelFormatError):
        writing.table_text(reply, formulas=True)


@pytest.mark.parametrize(
    ("what", "app", "expected"),
    [
        ("monthly spending", "Microsoft Excel", True),
        ("the planets", "Numbers Creator Studio", True),
        ("a table of the planets", "Pages", True),
        ("a poem about rain", "TextEdit", False),
    ],
)
def test_the_content_fits_the_app(what: str, app: str, expected: bool) -> None:
    assert writing.wants_table(what, app) is expected


def _provider(reply: dict[str, Any], past: list[PastRequest]) -> tuple[OpenAICompatibleProvider, list[str]]:
    asked: list[str] = []

    def _http(url: str, **kwargs: Any) -> dict[str, Any]:
        asked.append(kwargs["payload"]["messages"][1]["content"])
        return {"choices": [{"message": {"content": json.dumps(reply)}}]}

    provider = OpenAICompatibleProvider(model="m", http_fn=_http)
    provider.installed_apps_fn = lambda: ["Safari"]
    provider.past_requests = past
    return provider, asked


@pytest.mark.parametrize("said", ["hi", "Hello!", "thank you", "ok thanks", "how are you?", "good morning"])
def test_small_talk_needs_no_model(said: str) -> None:
    provider, asked = _provider({}, [])
    result = provider.next_turn(goal=said, latest_frame=MockDriver().screenshot(), history=[], previous_outcomes=[], previous_interaction_id=None)
    assert result.done and result.final_text and not result.actions and asked == []


def test_a_task_after_a_greeting_is_no_small_talk() -> None:
    assert small_talk("hi, open Safari") is None and small_talk("thank Sam for the mail") is None


@pytest.mark.parametrize(
    ("goal", "query"),
    [
        ("search for apple iphone duo", "apple iphone duo"),
        ("please search samsung fold", "samsung fold"),
        ("look up the height of the eiffel tower", "the height of the eiffel tower"),
        ("search for foo in this file", None),
        ("search this page for prices", None),
        ("search for the word budget", None),
        ("look for the save button", None),
        ("search for shoes and open the first result", None),
    ],
)
def test_a_plain_search_is_for_the_web(goal: str, query: str | None) -> None:
    assert plain_search(goal) == query


@pytest.mark.parametrize(
    ("front", "command", "web"), [("Code", "New Text File", True), ("Maps", None, False), ("Finder", "New Finder Window", False)]
)
def test_a_search_stays_in_apps_that_have_their_own(front: str, command: str | None, web: bool) -> None:
    provider, _ = _provider({"steps": [{"kind": "on_screen", "task": "x"}]}, [])
    provider.front_app_fn = lambda: front
    provider.new_command_fn = lambda: command
    assert (provider._make_plan("search for coffee")[0]["kind"] == "open_website") is web


PAST = [PastRequest("make a budget", "make a budget", "Microsoft Excel", "I made a table with 10 rows")]


def test_a_follow_up_is_completed_from_the_earlier_request() -> None:
    provider, asked = _provider({"kind": "redo", "request": "make the budget again with yen"}, PAST)
    assert provider._complete_request("still wrong") == "make the budget again with yen"
    assert "make a budget" in asked[0] and "I made a table" in asked[0] and "Microsoft Excel" in asked[0]


def test_a_new_request_is_not_changed() -> None:
    provider, asked = _provider({"kind": "new", "request": "something else"}, PAST)
    assert provider._complete_request("play some music and relax") == "play some music and relax"
    assert provider._complete_request("open Safari") == "open Safari"
    assert len(asked) == 1  # Opening an app needs no look at earlier requests.
    provider, asked = _provider({"kind": "redo", "request": "x"}, [])
    assert provider._complete_request("still wrong") == "still wrong"
    assert asked == []


def test_only_the_last_requests_are_remembered() -> None:
    past = [PastRequest(f"request {i}", f"request {i}", "", "done") for i in range(9)]
    text = memory.follow_up_message(past, "again")
    assert "request 8" in text and "request 4" not in text


def _line(text: str, y: float) -> ScreenItem:
    return ScreenItem("text", text, 500, y)


def test_text_that_only_a_picture_shows_is_added_once() -> None:
    items = [ScreenItem("cell", "B1 = Monthly Spending", 100, 100), ScreenItem("field", "Name", 1, 300, 'contains "Kim Lee"')]
    lines = [_line("Below", 500), _line("Monthly Spe", 104), _line("Kim Lee", 301), _line("A title", 200), _line("x", 250)]
    merged = visible_text.add_visible_text(items, lines)
    assert [i.label for i in merged[2:]] == ["A title", "Below"]
    assert len(visible_text.add_visible_text(items, [_line("Monthly Spe", 400)])) == 3  # The same words elsewhere.


def test_a_page_that_macos_does_not_describe_can_still_be_used() -> None:
    assert not screen_list.is_usable([ScreenItem("menu", "File", 1, 1)] * 9)
    assert screen_list.is_usable([_line(f"line {i}", i) for i in range(8)])


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the text recognition of macOS")
def test_text_in_a_picture_is_read_with_its_position() -> None:
    picture = Image.new("RGB", (800, 400), "white")
    ImageDraw.Draw(picture).text((40, 300), "Hello Japan", fill="black", font_size=40)
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    (line,) = visible_text.read_lines(buffer.getvalue())
    assert line.text == "Hello Japan"
    assert line.x == pytest.approx(0.19, abs=0.04) and line.y == pytest.approx(0.81, abs=0.03)
    assert visible_text.read_lines(b"no picture") == []


@pytest.mark.parametrize(
    ("goal", "raw", "expected"),
    [
        (
            "open the wallpaper settings",
            [{"kind": "open_app", "name": "System Settings"}],
            [{"kind": "open_app", "name": "System Settings"}, {"kind": "on_screen", "task": "open the wallpaper settings"}],
        ),
        ("please open the dictionary app for me", [{"kind": "open_app", "name": "Dictionary"}], [{"kind": "open_app", "name": "Dictionary"}]),
        (
            "show kyoto station in maps",
            [{"kind": "open_app", "name": "Maps"}, {"kind": "on_screen", "task": "show kyoto station"}],
            [{"kind": "open_app", "name": "Maps"}, {"kind": "on_screen", "task": "show kyoto station"}],
        ),
        (
            "open numbers and make a weekly workout table",
            [{"kind": "open_app", "name": "Numbers"}, {"kind": "on_screen", "task": "make a weekly workout table"}],
            [
                {"kind": "open_app", "name": "Numbers"},
                {"kind": "new_document", "if_possible": "yes"},
                {"kind": "write", "what": "a weekly workout table"},
            ],
        ),
    ],
)
def test_no_part_of_a_request_is_lost(goal: str, raw: list[Any], expected: list[Any]) -> None:
    assert clean_plan(raw, goal, ["Dictionary", "Maps", "Numbers", "System Settings"], "Safari") == expected


@pytest.mark.parametrize(
    ("task", "state", "expected"),
    [
        ("open the wallpaper settings", "selected", True),
        ("open the wallpaper settings", "", False),
        ("open the wallpaper settings and choose a blue one", "selected", False),
        ("change the picture", "selected", False),
    ],
)
def test_a_section_that_is_open_is_not_opened_again(task: str, state: str, expected: bool) -> None:
    items = [ScreenItem("row", "Wallpaper", 1, 1, state)]
    assert screen_list.is_there_already([{"kind": "click", "item": 1}], items, task) is expected


@pytest.mark.parametrize(
    ("goal", "task", "expected"),
    [
        ("show the world clock", "select the World Clock tab and click + to add a clock", "show the world clock"),
        ("write to Sam that I am late", "type 'I am late' and send it", "type 'I am late' and send it"),
        ("remind me to call Ali", "create a reminder to call Ali", "create a reminder to call Ali"),
        ("open my newest file", "delete the newest file", "open my newest file"),
    ],
)
def test_plans_do_not_change_things_nobody_asked_for(goal: str, task: str, expected: str) -> None:
    (step,) = clean_plan([{"kind": "on_screen", "task": task}], goal, ["Clock"], "Clock")
    assert step == {"kind": "on_screen", "task": expected}


def test_the_same_step_on_an_unchanged_window_ends_the_task() -> None:
    """Pressing Enter in a search field again and again leads nowhere new."""
    items = [ScreenItem("search field", "Maps", 5, 5, 'contains "Kyoto"')] + [ScreenItem("button", f"b{i}", i, 9) for i in range(5)]
    reply = {"thought": "search", "actions": [{"kind": "press_key", "key": "enter"}], "done": False}
    provider, asked = _provider(reply, [])
    provider.screen_items_fn = lambda: [*items, ScreenItem("text", f"read {len(asked)}", 1, 1, from_picture=True)]
    first = provider._ask_from_list("search Kyoto", [], [], ["search Kyoto"], False)
    assert first is not None and not first.done
    worked = StepOutcome(step=1, action=first.actions[0], decision=SafetyDecision(True, False, ""), executed=True)
    second = provider._ask_from_list("search Kyoto", [], [worked], ["search Kyoto"], False)
    assert second is not None and second.done
    items[0] = ScreenItem("search field", "Maps", 5, 5, "empty")
    third = provider._ask_from_list("search Kyoto", [], [worked], ["search Kyoto"], False)
    assert third is not None and not third.done


TABLE = [
    ScreenItem("checkbox", "Bold", 300, 20, "off"),
    ScreenItem("row", "1 | Item | Price", 10, 100),
    ScreenItem("cell", "B1 = Price", 60, 100),
    ScreenItem("row", "2 | Desk | 120", 10, 120),
    ScreenItem("cell", "B2 = 120", 60, 120),
    ScreenItem("row", "3 | Chair | 45", 10, 140),
    ScreenItem("cell", "A4", 30, 160, "empty"),
    ScreenItem("cell", "B4", 60, 160, "empty"),
]


def _click(item: int) -> dict[str, Any]:
    return {"kind": "click", "item": item}


@pytest.mark.parametrize(
    ("task", "actions", "last", "expected"),
    [
        ("make the first row bold", [_click(1)], None, [2, 1]),
        ("make the first row bold", [_click(2), _click(1)], None, [2, 1]),
        ("make the first row bold", [_click(1)], "Click 1 | Item | Price", [1]),
        ("delete the chair row", [_click(3)], None, [6]),  # Item 3 is not row 3.
        ("make row 2 bold", [_click(6), _click(1)], None, [4, 1]),
        ("change the desk to 130", [_click(5)], None, [5]),
        ("insert a chart", [_click(1)], None, [1]),
        ("delete the row below the desk", [_click(6)], None, [6]),
    ],
)
def test_a_command_hits_the_row_that_the_task_names(task: str, actions: list[Any], last: str | None, expected: list[int]) -> None:
    assert [a["item"] for a in screen_list.correct_rows(actions, TABLE, task, last)] == expected


def test_a_new_row_goes_into_the_empty_cells_below_the_table() -> None:
    steps = screen_list.to_raw_actions({"kind": "add_row", "cells": "Lamp | 30 | new"}, TABLE)
    assert [(s["kind"], s.get("text"), s.get("x"), s.get("press_enter")) for s in steps] == [
        ("click", None, 30, None),
        ("type_text", "Lamp", None, True),
        ("click", None, 60, None),
        ("type_text", "30", None, True),
    ]
    with pytest.raises(ModelFormatError):
        screen_list.to_raw_actions({"kind": "add_row", "cells": "Lamp | 30"}, TABLE[:6])


def test_the_value_to_change_is_listed_with_the_row_it_belongs_to() -> None:
    crowd = [ScreenItem("button", f"button {i}", 1, 1) for i in range(200)]
    assert "B2 = 120" in [i.label for i in screen_list.shortlist([*crowd, *TABLE], "change the desk to 130")]


def test_an_empty_document_is_picked_when_the_app_offers_templates() -> None:
    items = [ScreenItem("text", "Blank", 100, 100), ScreenItem("button", "Cancel", 1, 1), ScreenItem("button", "Create", 9, 9)]
    assert [i.label for i in screen_list.blank_template(items)] == ["Blank", "Create"]
    assert screen_list.blank_template(items[:2]) == []


def test_an_impossible_reply_gets_one_more_try_with_the_reason() -> None:
    bad = {"thought": "", "actions": [{"kind": "type_text", "item": 4, "text": "5", "press_enter": False}], "done": True}
    provider, asked = _provider(bad, [])
    provider.screen_items_fn = lambda: TABLE
    assert provider._ask_from_list("change the desk to 5", [], [], ["change the desk to 5"], False) is None
    assert len(asked) == 2 and "whole row" in asked[1]


def test_buttons_that_change_something_unasked_are_not_pressed() -> None:
    items = [ScreenItem("button", label, i, i) for i, label in enumerate(["Delete All", "Add a clock", "World Clock", "Back"], 1)]
    reply = {"thought": "", "actions": [_click(1)], "done": False}
    provider, asked = _provider(reply, [])
    provider.screen_items_fn = lambda: items
    provider._plan = []
    result = provider._ask_from_list("show the clocks", [], [], ["show the clocks"], False)
    assert result is not None and result.done and "Delete All" in str(result.final_text)
    assert "did not ask to delete" in asked[1]
    result = provider._ask_from_list("delete all clocks", [], [], ["delete all clocks"], False)
    assert result is not None and [a.intent for a in result.actions] == ["Click Delete All"]

    reply["actions"] = [_click(2)]
    worked = StepOutcome(step=1, action=Action(kind="click", x=1, y=1, intent="Click World Clock"), decision=SafetyDecision(True, False, ""), executed=True)
    result = provider._ask_from_list("show the clocks", [], [worked], ["show the clocks"], False)
    assert result is not None and result.done and not result.actions


def test_going_in_circles_ends_the_task() -> None:
    window = frozenset(range(100))
    earlier = [("click", window), ("enter", window), ("click", frozenset(range(3, 100)))]
    assert screen_list.leads_nowhere(("enter", window), earlier)
    assert screen_list.leads_nowhere(("click", frozenset(range(1, 100))), earlier)  # Twice on nearly the same window.
    assert not screen_list.leads_nowhere(("enter", frozenset(range(1, 100))), earlier)
    assert not screen_list.leads_nowhere(("scroll", window), earlier)


def test_only_changes_are_listed_after_the_first_look() -> None:
    listing = screen_list.Listing()
    first = [*TABLE, ScreenItem("text", "Kyoto", 500, 500, from_picture=True)]
    items, text = listing.update(first, first, "Excel")
    assert (items, text) == (first, screen_list.describe(first))
    later = [
        ScreenItem("checkbox", "Bold", 300, 20, "on"),
        *TABLE[1:6],
        ScreenItem("text", "Kvoto", 501, 500, from_picture=True),
        ScreenItem("cell", "A4 = Lamp", 30, 160),
    ]
    items, second = listing.update(later, later, "Excel")
    assert second.startswith(text)  # What the model has read already stays the same.
    assert second[len(text) :].strip().splitlines() == [
        "Changed since then:",
        "1 checkbox: Bold [on]",
        "10 cell: A4 = Lamp",
        "No longer there: 7, 8",
    ]
    assert items[0].state == "on" and items[9].label == "A4 = Lamp"
    with pytest.raises(ModelFormatError, match="no longer"):
        screen_list.to_raw_actions(_click(7), items)
    _, third = listing.update(later, later, "Word")
    assert third == screen_list.describe(later)


def test_what_changed_is_told_in_plain_words() -> None:
    before = [ScreenItem("checkbox", "Bold", 1, 1, "off"), ScreenItem("cell", "B2 = 1", 1, 1), ScreenItem("text", "Same", 1, 1)]
    after = [ScreenItem("checkbox", "Bold", 1, 1, "on"), ScreenItem("cell", "B2 = 5", 1, 1), ScreenItem("text", "Same", 1, 1)]
    assert checking.changes(before, after) == ["checkbox Bold: was [off], now [on]", "new cell: B2 = 5", "gone cell: B2 = 1"]


def _checked(goal: str, verdicts: list[str]) -> tuple[Any, list[str]]:
    """Run the end of a task whose click worked, with these verdicts of the check."""
    asked: list[str] = []

    def _http(url: str, **kwargs: Any) -> dict[str, Any]:
        text = kwargs["payload"]["messages"][1]["content"]
        checks = "Check the work" in text
        asked.append("check" if checks else "step")
        verdict = verdicts.pop(0) if checks else ""
        reply = {"evidence": "B2 is still 120", "result": verdict} if checks else {"thought": "", "actions": [_click(5)], "done": True}
        return {"choices": [{"message": {"content": json.dumps(reply)}}]}

    provider = OpenAICompatibleProvider(model="m", http_fn=_http)
    provider.installed_apps_fn = lambda: ["Excel"]
    provider.screen_items_fn = lambda: TABLE + [ScreenItem("button", "x", 1, len(asked))]
    provider.request = goal
    provider._plan, provider._plan_goal = [{"kind": "on_screen", "task": goal}], goal
    provider._finishing = True
    worked = StepOutcome(step=1, action=Action(kind="click", x=1, y=1, intent="Click B2"), decision=SafetyDecision(True, False, ""), executed=True)
    frame = ScreenFrame(image_bytes=b"", mime_type="image/jpeg", capture_width=1, capture_height=1, native_width=1, native_height=1, timestamp_ms=0)
    return provider._planned_turn(goal, frame, [], [worked]), asked


def test_a_right_result_is_done_after_one_quick_check() -> None:
    result, asked = _checked("change the desk to 130", ["yes"])
    assert (result.done, result.final_text, asked) == (True, "Done.", ["check"])


def test_a_wrong_result_is_corrected_once() -> None:
    result, asked = _checked("change the desk to 130", ["no"])
    assert not result.done and result.actions and asked == ["check", "step"]


def test_sending_is_never_repeated_and_the_doubt_is_told() -> None:
    result, asked = _checked("send the desk price to Sam", ["no"])
    assert result.done and asked == ["check"]
    assert result.final_text == "I am not sure that this worked. B2 is still 120"


def test_warm_up_reads_the_fixed_instructions_of_the_first_task() -> None:
    sent: list[dict[str, Any]] = []

    def _http(url: str, **kwargs: Any) -> dict[str, Any]:
        sent.append(kwargs["payload"])
        steps = json.dumps({"steps": [{"kind": "on_screen", "task": "x"}]})
        return {"choices": [{"message": {"content": steps}}]}

    provider = OpenAICompatibleProvider(model="m", http_fn=_http)
    provider.installed_apps_fn = lambda: ["Safari"]
    provider.warm_up()
    assert [p["max_tokens"] for p in sent] == [1, 1]
    provider._make_plan("sort my photos by date and tell me how many there are")
    assert sent[2]["messages"][0] == sent[0]["messages"][0]  # The server has read exactly this before.
    assert sent[1]["messages"][0]["content"] == screen_list.LIST_PROMPT


class _StuckAx(_Ax):
    """macOS does not say which app has the focus; the apps themselves still answer."""

    def __init__(self, apps: dict[int, dict[str, Any] | None]) -> None:
        super().__init__()
        self.apps = apps

    def AXUIElementCreateApplication(self, pid: int) -> dict[str, Any]:
        return self.apps[pid] if self.apps[pid] is not None else {"silent": True}  # type: ignore[return-value]

    def AXUIElementCopyAttributeValue(self, element: Any, name: str, _: None) -> tuple[int, Any]:
        return (-25204, None) if element.get("silent") else super().AXUIElementCopyAttributeValue(element, name, None)


_WINDOW = {"AXRole": "AXWindow"}
_FRONT = {"AXFrontmost": True, "AXFocusedWindow": _WINDOW}


@pytest.mark.parametrize(
    ("apps", "found"),
    [
        ({1: {"AXFrontmost": False, "AXFocusedWindow": _WINDOW}, 2: _FRONT}, 2),
        ({1: {"AXFrontmost": True}, 2: _FRONT}, 2),  # E.g. Notification Center, which has no focused window
        ({1: dict(_FRONT), 2: _FRONT}, None),  # E.g. Spotlight in front of an app
        ({1: None, 2: _FRONT}, None),  # A silent app could be the one that has the focus.
        ({1: {"AXFrontmost": False}}, None),
    ],
)
def test_the_app_with_the_focus_is_found_only_if_it_is_certain(apps: dict[int, Any], found: int | None) -> None:
    app, reason = front_app.focused_app(_StuckAx(apps), lambda: [(pid, True) for pid in apps])
    assert app is (apps[found] if found else None)
    assert (reason is None) is (found is not None)


def test_helpers_that_never_get_the_focus_are_not_asked() -> None:
    app, _ = front_app.focused_app(_StuckAx({1: None, 2: _FRONT}), lambda: [(1, False), (2, True)])
    assert app is _FRONT


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("make it shorter", True),
        ("translate it to German", True),
        ("please rewrite the poem", True),
        ("too long", True),
        ("make it bold", False),
        ("make the title bigger", False),
        ("make a table of fruits", False),
        ("open Safari", False),
    ],
)
def test_the_last_text_is_only_rewritten_when_asked(message: str, expected: bool) -> None:
    past = [PastRequest("write a poem", "write a poem", "TextEdit", "wrote 50 words", "Rain falls.")]
    assert memory.revised_text(past, message) == ("Rain falls." if expected else None)
    assert memory.revised_text([PastRequest("a", "a", "TextEdit", "b")], message) is None


FRAME = ScreenFrame(image_bytes=b"", mime_type="image/jpeg", capture_width=1, capture_height=1, native_width=1, native_height=1, timestamp_ms=0)


def _planned(steps: list[dict[str, str]], goal: str) -> OpenAICompatibleProvider:
    provider = OpenAICompatibleProvider(model="m", http_fn=lambda url, **kwargs: pytest.fail("no model is needed"))
    provider.installed_apps_fn = lambda: ["Calculator"]
    provider.request = provider._plan_goal = goal
    provider._plan = steps
    return provider


def test_a_sum_starts_from_an_empty_calculator() -> None:
    provider = _planned([{"kind": "on_screen", "task": "type 12*7 and press enter"}, {"kind": "answer"}], "12 x 7")
    turn = provider._planned_turn("12 x 7", FRAME, [], [])
    assert [(a.kind, a.key or a.text) for a in turn.actions] == [("press_key", "escape")] * 2 + [("type_text", "12*7")]


def test_an_app_that_comes_up_slowly_is_opened_once_more() -> None:
    provider = _planned([{"kind": "open_app", "name": "Calculator"}], "open it")
    first = provider._planned_turn("open it", FRAME, [], [])
    failed = [StepOutcome(1, first.actions[0], SafetyDecision(True, False, ""), executed=False, error="Calculator is not in front")]
    assert provider._planned_turn("open it", FRAME, [], failed).actions == first.actions
    assert provider._planned_turn("open it", FRAME, [], failed) is None


def test_another_version_of_a_text_goes_into_a_new_document() -> None:
    provider, asked = _provider({"title": "", "text": "Rain falls softly, and it stops."}, [])
    provider.past_requests = [PastRequest("write a poem", "write a poem", "TextEdit", "wrote 50 words", "Rain falls. It never ends.")]
    provider.front_app_fn = lambda: "TextEdit"
    provider.request = provider._complete_request("make it shorter")
    assert [step["kind"] for step in provider._make_plan(provider.request)] == ["new_document", "write"]
    assert provider._compose("the text again") == "Rain falls softly, and it stops."
    assert len(asked) == 1 and "It never ends." in asked[0] and "make it shorter" in asked[0]
    provider.front_app_fn, provider._app_names = lambda: "Code", ["TextEdit"]  # The user is somewhere else now.
    provider._complete_request("make it shorter")
    assert (provider._old_text, provider._return_to) == ("Rain falls. It never ends.", "TextEdit")
    provider._old_text = None
    provider._complete_request("make this shorter")  # What they look at, not the poem.
    assert (provider._old_text, provider._return_to) == (None, None)


def test_positions_from_macos_are_not_corrected() -> None:
    """A row was selected at its number; its text also names cells, and the click moved onto one of them."""
    row = ScreenItem("row", "1 | Fruit | Price", 170, 392)
    provider = _planned([{"kind": "on_screen", "task": "select row 1"}], "select row 1")
    provider.screen_items_fn = lambda: [row, *[ScreenItem("button", f"b{i}", i, i) for i in range(9)]]
    number = 1
    provider._ask_json = lambda *a, **k: {"thought": "", "actions": [{**_click(number), "clicks": 3}], "done": True}  # type: ignore[method-assign]
    actions = provider._ask_from_list("select row 1", [], [], ["select row 1"], False).actions
    assert [(a.x, a.y, a.clicks, a.exact) for a in actions] == [(170, 392, 1, True)]


def test_searching_presses_enter() -> None:
    items = [ScreenItem("search field", "Search", 5, 5), ScreenItem("field", "Name", 6, 6)]
    typed = {"kind": "type_text", "text": "sudoku", "press_enter": False}
    assert screen_list.to_raw_actions({**typed, "item": 1}, items)[-1]["press_enter"] is True
    assert screen_list.to_raw_actions({**typed, "item": 2}, items)[-1]["press_enter"] is False


@pytest.mark.parametrize(
    ("role_at_start", "corner"),
    [("AXMenuBarItem", (10.0, 400.0)), ("AXMenuItem", (300.0, 5.0)), ("AXButton", (10.0, 400.0))],
)
def test_the_way_to_a_menu_item_does_not_cross_the_next_menu(role_at_start: str, corner: tuple[float, float]) -> None:
    class _Roles(_Ax):
        def AXUIElementCopyElementAtPosition(self, _system: Any, x: float, y: float, _: None) -> tuple[int, Any]:
            return 0, {"AXRole": role_at_start if (x, y) == (10.0, 5.0) else "AXMenuItem"}

    spots: list[tuple[float, float]] = []
    quartz = SimpleNamespace(kCGEventMouseMoved=0, kCGMouseButtonLeft=0, CGEventCreateMouseEvent=lambda *a: a[2])
    driver = MacOSLocalDriver.__new__(MacOSLocalDriver)
    driver.__dict__.update(
        _q=lambda: quartz, _post=spots.append, _sleep=lambda _s: None, _norm_to_point=lambda x, y: (x, y),
        get_cursor_position=lambda: (10.0, 5.0), _load_ax=lambda: (_Roles(), None),
    )  # fmt: skip
    driver.glide_to(300.0, 400.0)
    assert spots[-1] == (300.0, 400.0)
    assert all(x == pytest.approx(corner[0]) or y == pytest.approx(corner[1]) for x, y in spots)


@pytest.mark.parametrize(
    ("message", "words"), [("make it shorter", 45), ("too long", 45), ("make it longer", 160), ("too short", 160), ("translate it", None)]
)
def test_shorter_and_longer_are_given_as_a_number_of_words(message: str, words: int | None) -> None:
    assert memory.words_wanted(message, "word " * 100) == words


def test_a_question_is_looked_up_and_not_typed_into_the_app() -> None:
    goal = "how much memory does this mac have? look in system information"
    raw = [{"kind": "open_app", "name": "System Information"}, {"kind": "on_screen", "task": goal}, {"kind": "answer"}]
    steps = clean_plan(raw, goal, ["System Information"], "Finder")
    assert [s["kind"] for s in steps] == ["open_app", "on_screen", "answer"]
    assert steps[1]["task"].startswith("open what shows the answer to: ")


def test_a_new_presentation_does_not_change_the_open_one() -> None:
    goal = "open powerpoint and make a title slide that says Hello"
    apps = ["Microsoft PowerPoint"]
    opened = {"kind": "open_app", "name": "Microsoft PowerPoint"}
    for raw in ([opened], [opened, {"kind": "on_screen", "task": "type Hello as the title"}]):
        assert [s["kind"] for s in clean_plan(raw, goal, apps, "Finder")] == ["open_app", "new_document", "on_screen"]
    bold = clean_plan([opened, {"kind": "on_screen", "task": "make the title bold"}], "open powerpoint and make the title bold", apps, "Finder")
    assert [s["kind"] for s in bold] == ["open_app", "on_screen"]


def _menu(title: str, *children: Any, role: str = "AXMenuItem", mark: str | None = None) -> dict[str, Any]:
    inside = [{"AXRole": "AXMenu", "AXChildren": list(children)}] if children else []
    return {"AXRole": role, "AXTitle": title, "AXChildren": inside, "AXMenuItemMarkChar": mark}


class _MenuAx(_Ax):
    def __init__(self, result: int = 0) -> None:
        super().__init__()
        self.pressed: list[str] = []
        self.result = result

    def AXUIElementPerformAction(self, element: Any, action: str) -> int:
        self.pressed.append(element["AXTitle"])
        return self.result


MENU_APP = {
    "AXMenuBar": {
        "AXChildren": [
            _menu("Apple", _menu("Restart…")),
            _menu("File", _menu("New"), _menu("Open Recent", _menu("diary.txt")), _menu("Delete Slide")),
            _menu("Insert", _menu("New Slide"), _menu("Table", _menu("Headers"), _menu("Basic"))),
            _menu("Format", _menu("Font", _menu("Bold", mark="✓"))),
            _menu("Window", _menu("Center")),
        ]
    }
}


def test_menu_commands_are_read_without_the_apple_menu_and_private_names() -> None:
    commands = menu_commands.read_commands(_MenuAx(), MENU_APP)
    assert [c.path for c in commands] == [
        "File > New", "File > Delete Slide", "Insert > New Slide", "Insert > Table > Headers", "Insert > Table > Basic",
        "Format > Font > Bold", "Window > Center",
    ]  # fmt: skip
    assert [c.name for c in commands if c.is_on] == ["Bold"]


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("add a new slide", ["Insert > New Slide"]),
        ("make the title bold", []),  # It is on already; choosing it again turns it off.
        ("make it not bold", ["Format > Font > Bold"]),
        ("insert a table", ["Insert > Table > Headers", "Insert > Table > Basic"]),
        ("center the title", []),  # Not the window
        ("delete this slide", ["File > Delete Slide"]),
        ("play some music", []),
    ],
)
def test_only_commands_that_fit_the_task_are_offered(task: str, expected: list[str]) -> None:
    offered = [c.path for c in menu_commands.commands_for(menu_commands.read_commands(_MenuAx(), MENU_APP), task)]
    assert offered[: len(expected)] == expected and (offered == expected or "slide" in task)
    assert "delete" in task or "File > Delete Slide" not in offered


def test_a_menu_command_is_run_by_its_whole_path() -> None:
    ax = _MenuAx()
    menu_commands.press_command(ax, MENU_APP, "Insert > New Slide")
    menu_commands.press_command(_MenuAx(-25204), MENU_APP, "File > New")  # It opened a dialog.
    assert ax.pressed == ["New Slide"]
    with pytest.raises(LookupError):
        menu_commands.press_command(ax, MENU_APP, "Insert > Nothing")
    with pytest.raises(RuntimeError, match="cannot be used now"):
        menu_commands.press_command(_MenuAx(-25200), MENU_APP, "File > New")


def test_the_model_picks_a_menu_command_from_the_list() -> None:
    provider = _planned([{"kind": "on_screen", "task": "add a new slide"}], "add a new slide")
    provider.screen_items_fn = lambda: [ScreenItem("button", f"b{i}", i, i) for i in range(9)]
    provider.menu_commands_fn = lambda: [menu_commands.MenuCommand("Insert > New Slide"), menu_commands.MenuCommand("Help > Tips")]
    seen: list[str] = []

    def _reply(_system: str, message: str, *_: Any, **__: Any) -> dict[str, Any]:
        seen.append(message)
        return {"thought": "", "actions": [_click(10)], "done": False}

    provider._ask_json = _reply  # type: ignore[method-assign]
    action = provider._ask_from_list("add a new slide", [], [], ["add a new slide"], False).actions[0]
    assert "10 menu command: Insert > New Slide" in seen[0] and "Help > Tips" not in seen[0]
    assert (action.kind, action.text, action.intent) == ("menu", "Insert > New Slide", "Choose Insert > New Slide")
    done = StepOutcome(1, action, SafetyDecision(True, False, ""), executed=True)
    assert provider._did_task("add a new slide", [done])
    driver = MockDriver()
    dispatch_action(driver, action)
    assert ("menu", {"path": "Insert > New Slide"}) in driver.events


def test_menu_commands_are_guarded_like_keys() -> None:
    assert "menu" in KEYBOARD_ACTION_KINDS
    with pytest.raises(ValueError, match="menu requires"):
        validate_action(Action(kind="menu", text=""))
    assert "New Slide" not in Action(kind="menu", text="Insert > New Slide").redacted_summary()


def test_keys_that_hai_presses_do_not_stop_it() -> None:
    quartz = pytest.importorskip("Quartz")
    event = quartz.CGEventCreateKeyboardEvent(None, 53, True)
    wrapped = SimpleNamespace(CGEvent=lambda: event)
    assert not hotkeys.is_own_key(wrapped)
    posted: list[Any] = []
    driver = MacOSLocalDriver()
    driver._post = posted.append  # type: ignore[method-assign]
    driver._post_key(53, True)
    assert hotkeys.is_own_key(SimpleNamespace(CGEvent=lambda: posted[0]))


def test_a_typed_text_that_is_nowhere_to_be_seen_is_told_to_the_check() -> None:
    typed = [TurnRecord(1, None, [StepOutcome(1, Action(kind="type_text", text="y = x^2"), SafetyDecision(True, False, ""), executed=True)])]
    assert openai_compat._not_shown(typed, [ScreenItem("field", "Equation", 1, 1, 'contains "y ="')]) == "y = x^2"
    assert openai_compat._not_shown(typed, [ScreenItem("field", "Equation", 1, 1, 'contains "y=x^2"')]) is None


def test_the_switch_that_the_task_names_is_clicked_and_not_its_neighbor() -> None:
    items = [ScreenItem("checkbox", "strikethrough", 1, 1), ScreenItem("checkbox", "underline", 2, 1), ScreenItem("text", "Rain", 3, 1)]
    actions = [_click(3), _click(1)]
    assert [a["item"] for a in screen_list.correct_switch(actions, items, "underline the last line")] == [3, 2]
    assert screen_list.correct_switch(actions, items, "format the last line") == actions
    assert screen_list.correct_switch(actions, items, "strikethrough and underline it") == actions


def test_a_menu_that_was_left_open_is_closed_first() -> None:
    ax, menu = _MenuAx(), {"AXRole": "AXMenu", "AXTitle": "the open menu"}
    assert not menu_commands.close_open_menu(ax, {"AXMenuBar": {"AXSelectedChildren": []}})
    assert menu_commands.close_open_menu(ax, {"AXMenuBar": {"AXSelectedChildren": [{"AXChildren": [menu]}]}})
    assert ax.pressed == ["the open menu"]


def test_the_length_is_given_as_something_to_count() -> None:
    poem = "\n".join(["Soft rain falls on the roof"] * 8)
    assert memory.length_wish(100) == "Write only 2 paragraphs with 3 sentences each, about 100 words in all."
    assert "only 2 sentences" in memory.length_wish(40, "word " * 90)
    assert memory.length_wish(22, poem).startswith("Write only 4 lines")
    assert memory.length_wish(77, poem).startswith("Keep every line and add 5 new lines")


def test_a_copy_is_not_accepted_as_the_shorter_version() -> None:
    texts = ["word " * 60, "Only a few words are left here now."]
    provider, _ = _provider({}, [])
    provider._ask_json = lambda *a, **k: {"title": "", "text": texts.pop(0)}  # type: ignore[method-assign]
    provider._old_text, provider._change = "word " * 60, "make it shorter"
    assert provider._compose("it again") == "Only a few words are left here now."


def test_a_command_like_the_wanted_one_is_not_offered() -> None:
    commands = [menu_commands.MenuCommand(p) for p in ("View > Columns > Real Memory", "Format > Title Case", "Edit > Make Table")]
    assert menu_commands.commands_for(commands, "click the Memory tab") == []
    assert menu_commands.commands_for(commands, "make the title bold") == []
    assert [c.name for c in menu_commands.commands_for(commands, "insert a table")] == ["Make Table"]


def test_this_slide_does_not_become_a_new_slide() -> None:
    provider = _planned([], "type Tokyo as the title of this slide")
    provider.menu_commands_fn = lambda: [menu_commands.MenuCommand("Insert > New Slide")]
    assert provider._menu_items("type Tokyo as the title of the new slide", "PowerPoint") == []
    provider._plan_goal = "add a slide and type Tokyo as its title"
    provider._commands = (None, "", [])
    assert [i.label for i in provider._menu_items("add a new slide", "PowerPoint")] == ["Insert > New Slide"]


def test_the_answer_gets_the_exact_rows_of_a_table() -> None:
    provider, asked = _provider({"seen": "", "answer": "node, 4.23 GB", "visible": True}, [])
    provider.screen_items_fn = lambda: [ScreenItem("row", "node | 4.23 GB", 1, 1), ScreenItem("row", "WindowServer | 2.02 GB", 1, 2)]
    asked.clear()
    seen: list[str] = []
    provider._ask_json = lambda _s, message, *a, **k: seen.append(message) or {"seen": "", "answer": "node", "visible": True}  # type: ignore[method-assign,func-returns-value]
    assert provider._answer("which app uses the most memory", FRAME)[0] == "node"
    assert "node | 4.23 GB\nWindowServer | 2.02 GB" in seen[0]


def _worked(*actions: Action) -> list[TurnRecord]:
    return [TurnRecord(1, None, [StepOutcome(1, a, SafetyDecision(True, False, ""), executed=True) for a in actions])]


def test_what_worked_is_not_done_a_second_time() -> None:
    provider = _planned([{"kind": "on_screen", "task": "x"}], "add a slide and type Tokyo as its title")
    items = [ScreenItem("text area", "", 1, 1), ScreenItem("text", "Tokyo", 2, 2), ScreenItem("menu command", "Format > Font > Bigger", 0, 0)]
    again = {"kind": "type_text", "item": 1, "text": "Tokyo"}
    typed = _worked(Action(kind="type_text", text="Tokyo"))
    assert provider._repeats([again], items, typed)
    assert not provider._repeats([again], items[:1], typed)  # It is not visible, so it went nowhere.
    assert not provider._repeats([{**again, "text": "Kyoto"}], items, typed)
    assert provider._repeats([{**again, "text": "tokyo."}], items, typed)
    bigger = Action(kind="menu", text="Format > Font > Bigger")
    title = Action(kind="click", x=2, y=2, intent="Click Tokyo")
    assert provider._repeats([_click(2), _click(3)], items, _worked(title, bigger))
    assert not provider._repeats([_click(2), _click(3)], items, _worked(Action(kind="click", x=1, y=1, intent="Click Kyoto"), bigger))
    provider.request = "make it bigger twice"
    assert not provider._repeats([_click(2), _click(3)], items, _worked(title, bigger))


def test_a_command_is_used_instead_of_opening_its_menu() -> None:
    items = [ScreenItem("menu", "View", 1, 1), ScreenItem("checkbox", "Format", 2, 1), ScreenItem("menu command", "View > By Week", 0, 0),
             ScreenItem("menu command", "Format > Font > Bold", 0, 0)]  # fmt: skip
    assert screen_list.use_command([_click(1)], items, "show the week view") == [_click(3)]
    assert screen_list.use_command([_click(2)], items, "make the title bold") == [_click(4)]
    assert screen_list.use_command([_click(2)], items, "open the format sidebar") == [_click(2)]
    assert screen_list.opens_a_menu([_click(1)], items) and not screen_list.opens_a_menu([_click(3)], items)


def test_an_open_menu_is_not_a_finished_task() -> None:
    provider = _planned([{"kind": "on_screen", "task": "show the week view"}], "show the week view")
    provider.screen_items_fn = lambda: [ScreenItem("menu item", f"By {name}", 1, 1) for name in ("Day", "Week", "Month", "Year")]
    assert provider._check_result([]) == "A menu is still open."


def test_the_same_thing_is_not_added_twice_by_two_steps() -> None:
    raw = [{"kind": "on_screen", "task": "add a chart of the table of the rent"}, {"kind": "on_screen", "task": "select the table and insert a chart"}]
    assert len(clean_plan(raw, "add a chart of the table of the rent", [], "Microsoft Excel")) == 1
    raw[1] = {"kind": "on_screen", "task": "insert another chart"}
    assert len(clean_plan(raw, "add a chart of the rent and insert another chart", [], "Microsoft Excel")) == 2


@pytest.mark.parametrize(
    ("what", "count"),
    [("a table of 4 planets with their size", 4), ("a list of ten good books", 10), ("a budget for a family with 2 kids", None),
     ("a table with 3 columns", None), ("a table of the rent from January to April", None)],
)  # fmt: skip
def test_a_table_has_as_many_rows_as_asked_for(what: str, count: int | None) -> None:
    assert writing.entries_wanted(what) == count
    rows = [f"planet {i} | {i}" for i in range(8)]
    assert writing.table_text({"columns": "Planet | Size", "rows": rows, "total": False}, False, count or 50)[1] == min(count or 50, 8)


def test_a_preview_of_the_page_is_not_taken_for_the_page() -> None:
    small, big = visible_text.TextLine("Hello Japan", 0.05, 0.1, 0.01), visible_text.TextLine("Hello Japan", 0.5, 0.5, 0.05)
    other = visible_text.TextLine("Notes", 0.5, 0.9, 0.01)
    assert visible_text.without_thumbnails([small, big, other]) == [big, other]


def test_a_text_can_be_rewritten_after_it_was_formatted() -> None:
    wrote = PastRequest("write a poem", "write a poem", "TextEdit", "wrote", "Rain falls.")
    bold = PastRequest("make the title bold", "make the title bold", "TextEdit", "Done.")
    assert memory.revised_text([wrote, bold], "make it shorter") == "Rain falls."
    assert memory.revised_text([wrote, PastRequest("open Safari", "open Safari", "Safari", "Done.")], "make it shorter") is None


@pytest.mark.parametrize(
    ("message", "expected"),
    [("now divide it by 4", "calculate 1036 / 4"), ("add 16 to it", "calculate 1036 + 16"), ("times 3", "calculate 1036 * 3"),
     ("subtract 6 from that", "calculate 1036 - 6"), ("add 3 rows", None), ("divide the room", None)],
)  # fmt: skip
def test_a_calculation_goes_on_with_the_last_result(message: str, expected: str | None) -> None:
    past = [PastRequest("sum", "sum", "Calculator", "The calculator shows 240 x 4.3 = 1,036.")]
    assert memory.next_sum(past, message) == expected
    assert memory.next_sum([PastRequest("a", "a", "Safari", "36")], message) is None


def test_formatting_is_no_rewriting() -> None:
    past = [PastRequest("write a poem", "write a poem", "TextEdit", "wrote", "Rain falls.")]
    for message in ("make the title bold and center it", "make the title bigger and underline it", "change the color of it"):
        assert memory.revised_text(past, message) is None


def test_adding_a_chart_is_done_after_one_command() -> None:
    assert menu_commands.is_command_for("Insert > Chart > Column", "add a chart of the rent")
    assert not menu_commands.is_command_for("Insert > Chart > Column", "make the chart blue")
    assert not menu_commands.is_command_for("Insert > Table > Basic", "add a chart of the rent")


@pytest.mark.parametrize(
    ("text", "result"), [("240*0.15", "36"), ("0.1+0.2", "0.3"), ("(7-2)*6", "30"), ("10/4", "2.5"), ("1/0", None), ("2**99999", None), ("x+1", None)]
)
def test_sums_are_worked_out_to_check_the_calculator(text: str, result: str | None) -> None:
    assert sum_result(text) == result


def test_the_result_of_a_sum_is_only_told_if_the_calculator_shows_it() -> None:
    provider = _planned([{"kind": "answer"}], "15% of 240")
    provider._sum = "1200*3"
    provider.screen_items_fn = lambda: [ScreenItem("text", "1,200×3", 1, 1), ScreenItem("text", "3,600", 1, 2)]
    assert provider._sum_on_screen() == ("1200*3 = 3600", "3600")
    provider.screen_items_fn = lambda: [ScreenItem("text", "13,600", 1, 2)]
    assert provider._sum_on_screen() is None


def test_a_chart_of_a_table_is_a_chart() -> None:
    commands = [menu_commands.MenuCommand(p) for p in ("Insert > Table", "Insert > Chart > Column", "Insert > Break > Page Break")]
    assert [c.name for c in menu_commands.commands_for(commands, "add a chart of the table of the rent")] == ["Column"]
    assert [c.name for c in menu_commands.commands_for(commands, "insert a table")] == ["Table"]
    assert [c.name for c in menu_commands.commands_for(commands, "insert a page break")][0] == "Page Break"


def test_bold_has_a_shortcut_where_the_menu_has_no_command() -> None:
    provider = _planned([], "make the title bold")
    provider.menu_commands_fn = lambda: []
    offered = provider._menu_items("make the title bold", "PowerPoint")
    assert [i.label for i in offered] == ["Bold"]
    assert screen_list.to_raw_actions(_click(1), offered)[0]["keys"] == ["meta", "b"]
    provider.menu_commands_fn = lambda: [menu_commands.MenuCommand("Format > Font > Bold")]
    assert [i.label for i in provider._menu_items("make the title bold", "Pages")] == ["Format > Font > Bold"]


def _sheet(*rows: str, selected: str = "A1") -> list[ScreenItem]:
    cells = [(f"{'ABCDE'[c]}{r}", text, c, r) for r, row in enumerate(rows, 1) for c, text in enumerate(row.split("|"))]
    return [
        ScreenItem("cell", f"{name} = {text}" if text else name, 100 + 50 * c, 10 * r, "selected" if name in selected.split() else "")
        for name, text, c, r in cells
    ]


@pytest.mark.parametrize(
    ("rows", "selected", "area"),
    [
        (("Month|Rent|Note", "January|1200|Base", "February|1,250|Base", "Total|2450|"), "A1", ("A1", "B3")),
        (("Month|Rent|Food", "January|$1200|300", "February|1250|310"), "A1", ("A1", "C3")),
        (("Month|Rent", "January|1200", "February|1250"), "A1 B1 A2 B2 A3 B3", None),  # The user chose what to show.
        (("Name|City", "Ann|Paris", "Ben|Rome"), "A1", None),  # No numbers.
        (("Name|Team|Pay", "Ann|HR|900", "Ben|IT|800", "Total||1700"), "C1", ("A1", "C3")),
        (("Name|Team|Pay", "Ann|HR|900", "Ben|IT|800", "Total||1700", "||"), "C1 C2 C3 C4 C5", ("A1", "C3")),  # The whole column.
        (("Month|Rent", "January|1200", "February|"), "A1", None),
    ],
)
def test_a_chart_shows_the_numbers_without_the_total(rows: tuple[str, ...], selected: str, area: tuple[str, str] | None) -> None:
    found = screen_list.chart_area(_sheet(*rows, selected=selected))
    assert (found and tuple(cell.label.split(" ")[0] for cell in found)) == area


def test_the_table_is_selected_right_before_its_chart_is_added() -> None:
    items = _sheet("Month|Rent", "January|1200", "February|1250")
    menu = {"kind": "menu", "text": "Insert > Chart > Column", "intent": "Choose"}
    drag, last = screen_list.with_chart_area([menu], items)
    assert (drag["kind"], drag["x"], drag["y"], drag["end_x"], drag["end_y"], last) == ("drag", 100, 10, 150, 30, menu)
    other = {"kind": "menu", "text": "Insert > Row", "intent": "Choose"}
    assert screen_list.with_chart_area([other], items) == [other]


@pytest.mark.parametrize(
    ("answer", "goal", "shown", "made_up"),
    [
        ("90% battery is left.", "how much battery is left?", "Wallpaper 10-6-6k SN", True),
        ("80% battery is left.", "how much battery is left?", "Battery 80%", False),
        ("It costs 1299 dollars.", "what does it cost?", "Total $1,299", False),
        ("There are 12 files.", "how many files are here?", "a.txt b.txt", False),
        ("It is Tuesday.", "which day is it?", "", False),
        ("The meeting is on 29 December 2026.", "when is the meeting?", "12/29/26", False),
    ],
)
def test_numbers_that_the_window_does_not_show_are_no_answer(answer: str, goal: str, shown: str, made_up: bool) -> None:
    assert openai_compat._is_made_up(answer, goal, [ScreenItem("text", shown, 1, 1)]) is made_up


def test_a_made_up_answer_leads_to_the_page_with_the_right_one() -> None:
    provider = _planned([{"kind": "answer"}], "how much battery is left?")
    provider.screen_items_fn = lambda: [ScreenItem("row", "Battery", 1, 1), ScreenItem("row", "Wallpaper", 1, 2)]
    provider._ask_json = lambda *a, **k: {"seen": "", "answer": "90% is left.", "visible": True}  # type: ignore[method-assign]
    assert provider._answer("how much battery is left?", FRAME) == (None, "")
    assert provider._scrolls == openai_compat.MAX_ANSWER_SCROLLS


def test_the_title_on_a_slide_is_listed_with_its_text() -> None:
    values = {"AXRole": "AXTextArea", "AXValue": "Hello Japan", "AXEnabled": False}
    assert ax_items._state("AXTextArea", values, "Hello Japan") == ""
    assert ax_items._state("AXTextArea", {**values, "AXValue": ""}, "") == "empty"
    assert ax_items._state("AXButton", {"AXEnabled": False}, "Save") == "disabled"


def test_a_row_that_hai_clicked_itself_is_not_the_choice_of_the_user() -> None:
    rows = ("Month|Rent", "January|1200", "February|1250")
    before, now = _sheet(*rows), _sheet(*rows, selected="A1 B1")
    click = {"kind": "click", "x": 1, "y": 10, "intent": "Click 1 | Month"}
    menu = {"kind": "menu", "text": "Insert > Chart > Column", "intent": "Choose"}
    assert [r["kind"] for r in screen_list.with_chart_area([click, menu], now, before)] == ["drag", "menu"]
    assert [r["kind"] for r in screen_list.with_chart_area([click, menu], now, now)] == ["drag", "menu"]  # Headings only.
    chosen = _sheet(*rows, selected="A1 B1 A2 B2 A3 B3")
    assert screen_list.with_chart_area([click, menu], chosen, chosen) == [click, menu]


def test_selecting_something_first_does_not_hide_that_the_chart_was_added() -> None:
    provider = _planned([], "add a chart")
    chart = Action(kind="menu", text="Insert > Chart > Column", intent="Choose")
    drag = Action(kind="drag", x=1, y=1, end_x=2, end_y=2, intent="Select")
    click = Action(kind="click", x=1, y=1, intent="Click 1 | Month")
    for first in ([], [drag], [click]):
        assert provider._did_task("add a chart of the rent", _worked(*first, chart)[0].outcomes)
    assert not provider._did_task("make the title bold", _worked(click, chart)[0].outcomes)


@pytest.mark.parametrize(
    ("goal", "kinds"),
    [
        ("add a chart of the rent", ["on_screen"]),
        ("add 5 and 7 and tell me the result", ["on_screen", "answer"]),
        ("find the cheapest lamp", ["on_screen", "answer"]),
    ],
)
def test_a_change_needs_no_answer(goal: str, kinds: list[str]) -> None:
    raw = [{"kind": "on_screen", "task": "use the menu"}, {"kind": "answer"}]
    assert [s["kind"] for s in clean_plan(raw, goal, ["Excel"], "Excel")] == kinds


def test_a_chart_without_a_named_type_is_a_column_chart() -> None:
    names = ("Box and Whisker", "Pie", "Column", "Line")
    commands = [menu_commands.MenuCommand(f"Insert > Chart > {name}") for name in names]
    assert [c.name for c in menu_commands.commands_for(commands, "add a chart of the rent")] == ["Column"]
    assert menu_commands.commands_for(commands, "add a pie chart of the rent")[0].name == "Pie"


def test_selecting_and_adding_is_one_step() -> None:
    assert planner.is_command_done("select the data and insert a chart", "Insert > Chart > Column")
    raw = [{"kind": "on_screen", "task": t} for t in ("add a chart of the rent table", "select the data and insert a chart")]
    assert len(clean_plan(raw, "add a chart of the rent table", ["Excel"], "Excel")) == 1


def test_the_answer_gets_the_texts_of_the_window_line_by_line() -> None:
    items = [
        ScreenItem("text", "Version 26.7.5", 683, 589), ScreenItem("text", "macOS Tahoe", 489, 589.5), ScreenItem("row", "Wi-Fi", 3, 348),
        ScreenItem("text", "Name", 463, 357), ScreenItem("field", "", 592, 356, 'contains "My Mac"'), ScreenItem("text", "Storage", 1, 700, "", 90),
        ScreenItem("row", "node | 4.2 GB", 1, 800), ScreenItem("row", "Dock | 1 GB", 1, 803),
    ]  # fmt: skip
    assert screen_list.text_lines(items) == ["Name | My Mac", "macOS Tahoe | Version 26.7.5", "node | 4.2 GB", "Dock | 1 GB"]


def test_a_page_that_is_still_loading_gets_a_moment() -> None:
    provider = _planned([{"kind": "answer"}], "which version is it?")
    provider.screen_items_fn = lambda: []
    replies = iter([(None, ""), ("Version 26.7.5", "")])
    provider._answer = lambda *a: next(replies)  # type: ignore[method-assign]
    history = _worked(Action(kind="click", x=1, y=1, intent="Click About"))
    provider._scrolls = openai_compat.MAX_ANSWER_SCROLLS
    turn = provider._planned_turn(provider._plan_goal or "", FRAME, history, history[0].outcomes)
    assert turn is not None and [a.kind for a in turn.actions] == ["wait"]
    turn = provider._planned_turn(provider._plan_goal or "", FRAME, history, ())
    assert turn is not None and turn.done and turn.final_text == "Version 26.7.5"


@pytest.mark.parametrize(
    ("what", "count"),
    [("a table of the monthly rent from January to April", 2), ("a table of 4 planets with distance and size", 3), ("a budget for a trip", 3),
     ("a table with name, phone, email and city of 5 customers", 5), ("a table with three columns", 3), ("a table of 4 cities with their population", 2)],
)  # fmt: skip
def test_a_table_has_only_the_columns_that_were_asked_for(what: str, count: int) -> None:
    assert writing.columns_wanted(what) == count
    schema = writing.table_format(what)["json_schema"]["schema"]
    assert schema["properties"]["columns"]["maxItems"] == count
    assert writing.table_text({"columns": ["A", "B"], "rows": ["x | 1"], "total": False}, False)[0] == "A\tB\nx\t1"


def test_the_rows_are_ranked_with_their_units() -> None:
    rows = ["Activity Monitor", "node | 4.23 GB | 40", "Excel | 827.3 MB | 28", "Word | 1.2 GB | 42", "Total: | n/a"]
    assert screen_list.rankings(rows) == [
        "Column 2, highest first: node 4.23 GB, Word 1.2 GB, Excel 827.3 MB; lowest: Excel 827.3 MB",
        "Column 3, highest first: Word 42, node 40, Excel 28; lowest: Excel 28",
    ]
    assert screen_list.rankings(["Name | Ann", "City | Rome"]) == []


def test_a_table_is_found_by_its_texts_where_the_app_reports_no_cells() -> None:
    texts = {"City": (1, 1), "Population": (2, 1), "Rome": (1, 2), "2800000": (2, 2), "Oslo": (1, 3), "700000": (2, 3)}
    items = [ScreenItem("text", label, x, y) for label, (x, y) in texts.items()]
    table = "City\tPopulation\nRome\t2800000\nOslo\t700000\nTotal\t=SUM(B2:B3)"
    area = screen_list.written_area(items, table)
    assert area is not None and [i.label for i in area] == ["City", "700000"]
    assert screen_list.written_area(items, "City\tCountry\nRome\tItaly\nOslo\tNorway") is None
    menu = {"kind": "menu", "text": "Insert > Chart > 2D Column", "intent": "Choose"}
    assert [r["kind"] for r in screen_list.with_chart_area([menu], items, None, table)] == ["drag", "menu"]


def test_a_second_chart_is_not_the_correction_of_the_first() -> None:
    provider = _planned([], "add a chart of it")
    items = [ScreenItem("menu command", "Insert > Chart > Column", 0, 0)]
    history = _worked(Action(kind="menu", text="Insert > Chart > Column", intent="Choose"))
    provider.request, provider._task_start = "add a chart of it", 1
    assert provider._repeats([_click(1)], items, history)


def test_cells_that_come_one_by_one_make_rows() -> None:
    reply = {"columns": ["Item", "Cost"], "rows": ["Hotel", "300", "Food", "100"], "total": False}
    assert writing.table_text(reply, False) == ("Item\tCost\nHotel\t300\nFood\t100", 2)


def test_a_command_that_the_model_gives_twice_runs_once() -> None:
    items = [ScreenItem("menu command", "Insert > Chart > Column", 0, 0), ScreenItem("cell", "A1", 1, 1)]
    assert screen_list.use_command([_click(1), _click(1)], items, "add a chart") == [_click(1)]
    assert len(screen_list.use_command([_click(1), _click(1)], items, "add two charts")) == 2


def test_formatting_a_table_inserts_none() -> None:
    commands = [menu_commands.MenuCommand("Insert > Table")]
    assert not menu_commands.commands_for(commands, "make the first row of the table bold")
    assert menu_commands.commands_for(commands, "put a table here")


@pytest.mark.parametrize(("clicked", "asks_the_model"), [("1 | Month | Rent", False), ("2 | January | 1200", True)])
def test_the_named_row_and_the_named_shortcut_need_no_second_look(clicked: str, asks_the_model: bool) -> None:
    provider = _planned([{"kind": "on_screen", "task": "make the first row bold"}], "make the first row bold")
    items = [ScreenItem("row", "1 | Month | Rent", 1, 1), ScreenItem("row", "2 | January | 1200", 1, 2)]
    provider.screen_items_fn, provider._items_before, provider.reasoning_effort = (lambda: items), items, "none"
    provider._row_clicked, provider._finishing = "Click 1 | Month | Rent", True
    asked: list[str] = []
    provider._ask_json = lambda *a, **k: asked.append("") or {"result": "yes", "evidence": ""}  # type: ignore[method-assign,func-returns-value]
    provider._window_lines = lambda *a: ([], [])  # type: ignore[method-assign]
    history = _worked(Action(kind="click", x=1, y=1, intent=f"Click {clicked}"), Action(kind="hotkey", keys=["meta", "b"], intent="Use the shortcut for Bold"))
    turn = provider._planned_turn("make the first row bold", FRAME, history, history[0].outcomes)
    assert turn is not None and turn.done
    # The items are too few for the model to judge, so look at the decision itself.
    assert provider._sure is not asks_the_model


def test_a_number_in_the_request_is_not_the_name_of_an_app() -> None:
    apps = ["pgAdmin 4", "Microsoft Word", "Calculator"]
    assert planner.apps_named_in("add a table with 4 columns", apps) == []
    assert planner.apps_named_in("open pgadmin", apps) == ["pgAdmin 4"]
    assert planner.apps_named_in("open word", apps) == ["Microsoft Word"]


@pytest.mark.parametrize("raw", [[], [{"kind": "on_screen", "task": "open textedit and write a shopping list for a pasta dinner"}]])
def test_a_list_is_made_up_and_never_typed_into_an_open_document(raw: list[dict[str, str]]) -> None:
    goal = "open textedit and write a shopping list for a pasta dinner"
    steps = clean_plan([{"kind": "open_app", "name": "TextEdit"}, *raw, *([] if raw else [{"kind": "write", "what": "a shopping list"}])], goal, ["TextEdit"], "Finder")
    assert [s["kind"] for s in steps] == ["open_app", "new_document", "write"]


def test_an_entry_in_a_list_is_not_a_new_text() -> None:
    steps = clean_plan([{"kind": "on_screen", "task": "write milk on my shopping list"}], "write milk on my shopping list", [], "Reminders")
    assert [s["kind"] for s in steps] == ["on_screen"]


def test_every_name_in_the_package_is_defined() -> None:
    import builtins
    import pathlib
    import symtable

    import hai

    missing = []
    for path in pathlib.Path(hai.__file__).parent.rglob("*.py"):
        top = symtable.symtable(path.read_text(), str(path), "exec")
        known = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
        known |= {*dir(builtins), "__file__"}
        tables = [top]
        while tables:
            table = tables.pop()
            tables += table.get_children()
            missing += [
                f"{path.name}: {s.get_name()} in {table.get_name()}"
                for s in table.get_symbols()
                if s.is_referenced() and s.is_global() and s.get_name() not in known
            ]
    assert missing == []


def test_a_switch_gets_the_name_beside_it() -> None:
    items = [
        ScreenItem("text", "Bluetooth", 490, 168), ScreenItem("checkbox", "", 700, 170, "on"),
        ScreenItem("text", "Sounds", 490, 268), ScreenItem("switch", "", 700, 500, "off"),
    ]  # fmt: skip
    named = ax_items._name_switches(items)
    assert [(i.label, i.state) for i in named if i.kind in screen_list.SWITCHES] == [("Bluetooth", "on")]
    assert screen_list.text_lines(named)[0] == "Bluetooth | Bluetooth: on"


def test_a_state_is_only_told_where_it_can_be_seen() -> None:
    sidebar = [ScreenItem("row", "Bluetooth", 1, 1), ScreenItem("window title", "Wallpaper", 1, 1)]
    assert openai_compat._is_unseen_state("is bluetooth on?", sidebar)
    assert not openai_compat._is_unseen_state("is bluetooth on?", [*sidebar, ScreenItem("checkbox", "Bluetooth", 1, 1, "on")])
    assert not openai_compat._is_unseen_state("is wi-fi on?".replace("-", ""), [ScreenItem("window title", "Wi\u2011Fi", 1, 1)])
    assert not openai_compat._is_unseen_state("what is on the list?", sidebar)


def test_a_list_that_repeats_itself_is_cut() -> None:
    entries = "- Pasta\n- Garlic\n- Basil"
    assert writing.without_repeats(f"{entries}\n\n{entries}\n- Oil") == f"{entries}\n\n- Oil"
    assert writing.without_repeats("La la\n\nOne\n\nLa la") == "La la\n\nOne\n\nLa la"
    long = "This is a whole paragraph that the model has written twice by mistake, word for word."
    assert writing.without_repeats(f"{long}\n\n{long}") == long


def test_four_columns_are_no_four_tables() -> None:
    assert not screen_list.SEVERAL.search("add a table with 4 columns to the text")
    assert screen_list.SEVERAL.search("add 4 slides") and screen_list.SEVERAL.search("insert two charts")


def test_a_list_is_written_entry_by_entry() -> None:
    assert writing.wants_list("a shopping list for a pasta dinner") and writing.wants_list("a checklist")
    assert not writing.wants_list("an essay about a list of kings") and not writing.wants_list("a poem")
    assert writing.list_text({"title": "Pasta", "items": ["- Basil", "Oil", "basil"]}) == "Pasta\n\n- Basil\n- Oil"
    with pytest.raises(ModelFormatError):
        writing.list_text({"title": "x", "items": []})


def test_a_dialog_that_is_not_there_is_no_reason_to_doubt() -> None:
    provider = _planned([{"kind": "on_screen", "task": "add a table"}], "add a table")
    before = [ScreenItem("window title", "Document1", 1, 1), *(ScreenItem("button", f"b{i}", 1, i) for i in range(12))]
    provider._items_before, provider.reasoning_effort, now = before, "none", list(before)
    provider.screen_items_fn = lambda: now
    provider._ask_json = lambda *a, **k: {"result": "no", "evidence": "The Insert Table dialog is open."}  # type: ignore[method-assign]
    assert provider._check_result([]) is None
    now += [ScreenItem("button", "Cancel", 1, 1)]
    assert provider._check_result([]) == "The Insert Table dialog is open."


def test_the_words_of_the_check_are_not_the_words_of_the_user() -> None:
    task = "add a table (a check of the window says: The size is not set, so undo it.)"
    assert openai_compat._CHECKED.sub("", task) == "add a table"


@pytest.mark.parametrize(
    ("task", "goal", "kinds"),
    [
        ("select Tokyo and read the time", "tell me what time it is in Tokyo", ["answer"]),
        ("open the Applications folder and count the items", "show my applications folder, how many items are there?", ["on_screen", "answer"]),
    ],
)
def test_reading_is_part_of_the_answer(task: str, goal: str, kinds: list[str]) -> None:
    raw = [{"kind": "on_screen", "task": task}, {"kind": "answer"}][: 2 if "tell" in goal else 1]
    steps = clean_plan(raw, goal, [], "Finder")
    assert [s["kind"] for s in steps] == kinds
    assert all("count" not in s.get("task", "") for s in steps)


def test_the_search_for_an_answer_ends() -> None:
    provider = _planned([{"kind": "on_screen", "task": f"{openai_compat.LOOK_DEEPER}time in Tokyo"}, {"kind": "answer"}], "time in Tokyo?")
    provider._looked_deeper = provider._waited = True
    provider._scrolls = openai_compat.MAX_ANSWER_SCROLLS
    provider.screen_items_fn = lambda: []
    provider._answer = lambda *a: (None, "")  # type: ignore[method-assign]
    turn = provider._planned_turn("time in Tokyo?", FRAME, _worked(Action(kind="click", x=1, y=1)) * openai_compat.MAX_DEEPER_TURNS, ())
    assert turn is not None and turn.done and "could not find" in str(turn.final_text)


def test_a_search_in_an_app_stays_in_the_app() -> None:
    raw = [{"kind": "open_app", "name": "Maps"}, {"kind": "open_website", "site": "google.com", "search": "Osaka Castle"}]
    steps = clean_plan(raw, "open maps and search for Osaka Castle", ["Maps"], "Finder")
    assert steps == [{"kind": "open_app", "name": "Maps"}, {"kind": "on_screen", "task": "search for Osaka Castle"}]
    raw[0]["name"] = "Safari"
    assert clean_plan(raw, "open safari and search for Osaka Castle", ["Safari"], "Finder")[-1]["kind"] == "open_website"


def test_formatting_types_nothing() -> None:
    raw = [{"kind": "on_screen", "task": "type the first line of the list and make it bold"}]
    assert clean_plan(raw, "make the first line bold", [], "TextEdit") == [{"kind": "on_screen", "task": "make the first line bold"}]


def test_a_column_called_stock_does_not_ask_for_a_stock_chart() -> None:
    commands = [menu_commands.MenuCommand(f"Insert > Chart > {name}") for name in ("Column", "Stock", "Pie")]
    assert [c.name for c in menu_commands.commands_for(commands, "add a chart of the fruits with price and stock")] == ["Column"]
    assert [c.name for c in menu_commands.commands_for(commands, "add a stock chart of the prices")] == ["Stock"]


def test_a_command_that_opens_a_dialog_is_not_the_end() -> None:
    assert not planner.is_command_done("sort the table", "Data > Sort...")
    assert planner.is_command_done("sort the table", "Data > Sort")
    provider = _planned([{"kind": "on_screen", "task": "sort it"}], "sort it by price")
    rest = [ScreenItem("button", f"b{i}", 1, i) for i in range(12)]
    provider._items_before, provider.reasoning_effort = [ScreenItem("window title", "Book1", 1, 1), *rest], "none"
    provider.screen_items_fn = lambda: [ScreenItem("window title", "Sort", 1, 1), *rest]
    doubt = provider._check_result(_worked(Action(kind="menu", text="Data > Sort...", intent="Choose")))
    assert doubt is not None and "Sort" in doubt


def test_and_between_two_columns_is_no_second_step() -> None:
    chart = "Insert > Chart > Column"
    assert planner.is_command_done("add a chart of the table with price and stock", chart)
    assert not planner.is_command_done("add a chart and make it blue", chart)
    assert not planner.is_command_done("add a new slide, then type Tokyo", "Insert > New Slide")


def test_the_same_number_twice_does_not_hide_the_end_of_a_table() -> None:
    texts = [("Cost", 2, 1), ("Item", 1, 1), ("Food", 1, 12), ("100", 2, 12), ("Cake", 1, 24), ("100", 2, 24)]
    items = [ScreenItem("text", label, x, y) for label, x, y in texts]
    area = screen_list.written_area(items, "Item\tCost\nFood\t100\nCake\t100")
    assert area is not None and (area[0].label, area[1].y) == ("Item", 24)


def test_a_total_is_added_up_exactly() -> None:
    rows = ["1 | Fruit | Price (USD) | Stock", "2 | Apple | 1.5 | 500", "3 | Kiwi | 2.25 | 1,300", "4 | Total | 3.75 | 1800"]
    assert screen_list.sums(rows) == ["Price (USD): sum 3.75, average 1.875, 2 rows", "Stock: sum 1800, average 900, 2 rows"]
    assert openai_compat._is_made_up("The total is 1500.", "what is the total stock?", [rows[1], "Stock: sum 1800"])
    assert not openai_compat._is_made_up("The total is 1,800.", "what is the total stock?", ["Stock: sum 1800"])
    steps = clean_plan([{"kind": "on_screen", "task": "calculate the total stock"}, {"kind": "answer"}], "what is the total stock?", [], "Excel")
    assert [s["kind"] for s in steps] == ["answer"]


def test_the_text_that_says_what_belongs_there_is_clicked_and_not_the_empty_box() -> None:
    items = [ScreenItem("text area", "", 1, 1, "empty"), ScreenItem("text", "Click to add title", 1, 2), ScreenItem("text area", "Notes", 1, 3, "empty")]
    assert [i.label for i in screen_list.shortlist(items, "type Tokyo")] == ["Click to add title", "Notes"]


def test_done_is_not_said_while_a_dialog_waits() -> None:
    provider = _planned([{"kind": "on_screen", "task": "make it red"}], "make the title red")
    rest = [ScreenItem("button", f"b{i}", 1, i) for i in range(12)]
    provider._items_before, provider.reasoning_effort = [ScreenItem("window title", "Talk", 1, 1), *rest], "none"
    provider.screen_items_fn = lambda: [ScreenItem("window title", "Font", 1, 1), ScreenItem("button", "Cancel", 1, 1), *rest]
    doubt = provider._check_result(_worked(Action(kind="type_text", text="red", intent="Type")))
    assert doubt is not None and "Font" in doubt


@pytest.mark.parametrize(
    ("task", "thing"),
    [("add a pie chart of the budget for a party", "chart"), ("add a new slide with the title Food", "slide"), ("insert 2 rows below", "rows"),
     ("add a chart title", "title"), ("add a table with 4 columns", "table"), ("make it bold", None)],
)  # fmt: skip
def test_what_is_added_is_the_noun_and_not_its_kind(task: str, thing: str | None) -> None:
    assert menu_commands._new_thing(task) == thing


def test_a_pie_chart_is_done_after_its_command() -> None:
    assert planner.is_command_done("add a pie chart of the budget for a birthday party", "Insert > Chart > 2D Pie")


def _list_turn(goal: str, item: ScreenItem) -> tuple[Any, list[str]]:
    """What Seadive does when the model wants to type into `item`, and what it tells the model."""
    items = [item, *(ScreenItem("button", f"b{i}", 1, i) for i in range(12))]
    provider = _planned([{"kind": "on_screen", "task": goal}], goal)
    provider.screen_items_fn = lambda: items
    told: list[str] = []

    def _ask(_system: str, message: str, *_a: Any, **_k: Any) -> dict[str, Any]:
        told.append(message)
        return {"thought": "", "actions": [{"kind": "type_text", "item": 1, "text": "50"}], "done": True}

    provider._ask_json = _ask  # type: ignore[method-assign]
    return provider._ask_from_list(goal, [], [], [goal], False), told


def test_a_question_never_writes_into_a_document() -> None:
    turn, told = _list_turn("what is the total stock?", ScreenItem("cell", "A7", 1, 1, "empty"))
    assert turn.done and not turn.actions and len(told) == 1


@pytest.mark.parametrize("item", [ScreenItem("cell", "B3 = 100", 1, 1), ScreenItem("text", "100", 1, 1, from_picture=True)])
def test_adding_something_never_writes_over_what_is_there(item: ScreenItem) -> None:
    turn, told = _list_turn("add a pie chart of it", item)
    assert turn.done and not turn.actions
    assert "did not ask to change" in told[-1]


@pytest.mark.parametrize(
    ("goal", "item"),
    [
        ("add a row for Gifts with 50", ScreenItem("cell", "A7", 1, 1, "empty")),
        ("add a slide with the title 50", ScreenItem("text", "Click to add title", 1, 1)),
        ("change the food to 50", ScreenItem("cell", "B3 = 100", 1, 1)),
    ],
)
def test_what_was_asked_for_is_still_written(goal: str, item: ScreenItem) -> None:
    turn, _ = _list_turn(goal, item)
    assert [a.text for a in turn.actions if a.kind == "type_text"] == ["50"]


def test_no_extra_enter_goes_into_a_new_document() -> None:
    raw = [{"kind": "open_app", "name": "PowerPoint"}, {"kind": "new_document"}, {"kind": "on_screen", "task": "type Hello Japan and press enter"}]
    steps = clean_plan(raw, "open powerpoint and make a title slide that says Hello Japan", ["PowerPoint"], "Finder")
    assert steps[-1] == {"kind": "on_screen", "task": "type Hello Japan"}


def test_the_page_count_is_not_offered_as_a_title() -> None:
    items = [ScreenItem("text", "Slide 1 of 1", 1, 1), ScreenItem("text area", "Hello", 1, 2)]
    assert [i.label for i in screen_list.shortlist(items, "make the title bold")] == ["Hello"]


def test_a_row_is_filled_with_tab_because_the_table_can_scroll() -> None:
    items = [ScreenItem("cell", f"{c}7", 100 + 50 * i, 70, "empty") for i, c in enumerate("ABC")]
    items += [ScreenItem("cell", "A8", 100, 80, "empty")]

    def _fill(name: str, text: str) -> list[dict[str, Any]]:
        number = next(n for n, item in enumerate(items, 1) if item.label == name)
        return screen_list.to_raw_actions({"kind": "type_text", "item": number, "text": text}, items)

    steps = screen_list.along_the_row([*_fill("A7", "Mango"), *_fill("C7", "80")], items)
    assert [s.get("text") or s.get("key") or s["kind"] for s in steps] == ["click", "Mango", "tab", "tab", "80"]
    assert [s["press_enter"] for s in steps if s["kind"] == "type_text"] == [False, True]
    below = [*_fill("A7", "x"), *_fill("A8", "y")]
    assert screen_list.along_the_row(below, items) == below


def test_a_value_in_the_wrong_cell_is_noticed() -> None:
    items = [ScreenItem("cell", "B7", 1, 1, "empty"), ScreenItem("cell", "C7 = 1,250.50", 1, 1), ScreenItem("cell", "D7 = 9", 1, 1)]
    assert screen_list.misplaced([("C7", "1250.5"), ("Z9", "1"), ("D7", "=3*3")], items) is None
    assert screen_list.misplaced([("B7", "2")], items) == "B7 shows nothing instead of 2"


def test_a_new_slide_is_no_slide_show() -> None:
    commands = [menu_commands.MenuCommand(p) for p in ("View > Slide Show", "Insert > New Slide")]
    task = "click the 'New Slide' button or menu item, then type 'Food' as the title"
    assert [c.name for c in menu_commands.commands_for(commands, task)] == ["New Slide"]
    assert [c.name for c in menu_commands.commands_for(commands, "start the slide show")] == ["Slide Show"]


def test_a_new_presentation_has_its_first_slide() -> None:
    goal = "make a title slide that says Hello"
    provider = _planned([{"kind": "new_document"}, {"kind": "on_screen", "task": goal}], goal)
    provider._position = 1
    provider.menu_commands_fn = lambda: [menu_commands.MenuCommand("Insert > New Slide")]
    assert provider._menu_items(goal, "PowerPoint") == []
    assert menu_commands.starts_another("Insert > New Slide") and not menu_commands.starts_another("Insert > Chart > Column")


def _fruit() -> list[ScreenItem]:
    return _sheet("Fruit|Price (USD)|Stock (Units)", "Apple|1.5|500", "Grape|2.5|150")


def test_the_cell_is_where_the_named_row_and_column_meet() -> None:
    items = _fruit()
    number = {item.label.split(" ")[0]: n for n, item in enumerate(items, 1)}
    wrong = {"kind": "type_text", "item": number["C3"], "text": "9"}
    fixed = screen_list.correct_cell([wrong], items, "change the price of the grape to 9")
    assert fixed == [{**wrong, "item": number["B3"]}]
    assert screen_list.correct_cell([wrong], items, "change the stock of grapes to 9") == [wrong]
    assert screen_list.correct_cell([wrong], items, "change the grape to 9") == [wrong]


def test_bigger_uses_the_button_for_it() -> None:
    items = [ScreenItem("text", "My Cat", 1, 1), ScreenItem("menu command", "Format > Font...", 0, 0), ScreenItem("button", "Grow Font", 1, 2), ScreenItem("button", "Shrink Font", 1, 3)]
    select = {**_click(1), "clicks": 3}
    assert screen_list.size_command([select, _click(2)], items, "make the title bigger") == [select, *[_click(3)] * 3]
    assert screen_list.size_command([select, _click(2)], items, "make the title smaller") == [select, *[_click(4)] * 3]
    assert screen_list.size_command([select, _click(2)], items, "make the title 20 points bigger") == [select, _click(2)]


def test_a_text_that_a_step_names_has_to_be_typed() -> None:
    steps = ["click the 'New Slide' button, then type 'Food' as the title"]
    assert openai_compat._not_typed(steps, [], [ScreenItem("text", "Click to add title", 1, 1)]) == "Food"
    assert openai_compat._not_typed(steps, [Action(kind="type_text", text="Food")], []) is None
    assert openai_compat._not_typed(steps, [], [ScreenItem("text area", "Food", 1, 1)]) is None


def test_a_missing_text_is_typed_without_doing_the_rest_again() -> None:
    goal = "add a new slide with the title Food"
    provider = _planned([{"kind": "on_screen", "task": "click the 'New Slide' button, then type 'Food' as the title"}], goal)
    provider._position = 1
    provider._check_result = lambda history: f"{openai_compat.NOT_TYPED}Food"  # type: ignore[method-assign]
    tasks: list[str] = []
    provider._do_tasks = lambda *a: tasks.extend(provider._tasks()) or openai_compat.AgentTurnResult(actions=[])  # type: ignore[method-assign,func-returns-value]
    provider._planned_turn(goal, FRAME, _worked(Action(kind="menu", text="Insert > New Slide")), ())
    assert tasks == ["type 'Food' as the title"]


def test_nothing_is_typed_if_the_click_selected_another_cell() -> None:
    from hai.agent.loop import FILLED_CELL_ERROR, WRONG_CELL_ERROR, AgentLoop, AgentTurnResult
    from hai.safety.gate import SafetyGate, SafetyPolicy

    cases = [({"A1": "x"}, WRONG_CELL_ERROR), ({"A7": ""}, None), ({}, None), ({"A7": "Kiwi"}, FILLED_CELL_ERROR)]
    for selected, error in cases:
        typed = [] if error else ["Mango"]
        driver = MockDriver()
        driver.get_selected_cells = lambda s=selected: s  # type: ignore[attr-defined]
        actions = [Action(kind="click", x=500, y=500, intent="Click A7", exact=True), Action(kind="type_text", text="Mango", intent="Type into A7", only_empty=True)]
        turns = iter([AgentTurnResult(actions=actions), AgentTurnResult(done=True)])
        provider = SimpleNamespace(next_turn=lambda **_: next(turns), cancel=lambda: None)
        gate = SafetyGate(policy=SafetyPolicy(mode="super-access", max_steps=5), confirm_fn=lambda *_: True)
        summary = AgentLoop(driver=driver, provider=provider, safety_gate=gate, settle_delay_sec=0).run("add Mango")  # type: ignore[arg-type]
        outcomes = [o for t in summary.turns for o in t.outcomes]
        assert [text for kind, text in _typed(driver)] == typed
        assert outcomes[-1].error == error


def _typed(driver: MockDriver) -> list[tuple[str, str]]:
    return [(kind, str(args.get("text"))) for kind, args in driver.events if kind == "type_text"]


def test_the_end_of_a_long_table_is_scrolled_to_before_a_row_is_added() -> None:
    items = _fruit()
    assert screen_list.needs_free_row(items, "add a row for Mango with 2 and 80")
    assert not screen_list.needs_free_row(items, "make the first row bold")
    assert not screen_list.needs_free_row([*items, ScreenItem("cell", "A4", 100, 40, "empty")], "add a row for Mango")
    assert screen_list.scroll_table(items) is not None and screen_list.scroll_table([]) is None
    provider = _planned([{"kind": "on_screen", "task": "add a row for Mango"}], "add a row for Mango")
    provider.screen_items_fn = lambda: items
    asked: list[int] = []
    provider._ask_on_screen = lambda *a, **k: asked.append(1) or openai_compat.AgentTurnResult(done=True)  # type: ignore[method-assign,func-returns-value]
    assert [a.kind for a in provider._do_tasks("add a row for Mango", FRAME, [], ()).actions] == ["scroll"] and not asked
    provider._do_tasks("add a row for Mango", FRAME, [], ())
    assert asked  # Scrolling changed nothing, so this is the end.


def test_the_title_that_hai_wrote_is_the_title() -> None:
    items = [ScreenItem("text area", "Page 1 content", 1, 1), ScreenItem("text", "The Midnight Cat", 1, 2), ScreenItem("button", "Bold", 1, 3)]
    fixed = screen_list.correct_title([_click(1), _click(3)], items, "make the title bold", "The Midnight Cat\n\nOnce")
    assert fixed == [{**_click(2), "clicks": 3}, _click(3)]
    assert screen_list.correct_title([_click(1)], items, "make it bold", "The Midnight Cat\n\nOnce") == [_click(1)]
    assert screen_list.correct_title([_click(1)], items, "make the title bold", "Other") == [_click(1)]


def test_bold_does_not_change_the_color() -> None:
    items = [ScreenItem("text", "My Cat", 1, 1), ScreenItem("menu button", "Font Color", 1, 1), ScreenItem("checkbox", "Bold", 1, 1), ScreenItem("text", "Bold", 1, 1)]
    kept = screen_list.without_other_looks
    assert kept([_click(1), _click(2), _click(3)], items, "make the title bold") == [_click(1), _click(3)]
    assert kept([_click(1), _click(2)], items, "make it bold and change the color to red") == [_click(1), _click(2)]
    assert kept([_click(2)], items, "make the title red") == [_click(2)]
    assert kept([_click(4)], items, "underline the last line") == [_click(4)]


def test_ranked_columns_are_called_by_their_headings() -> None:
    table = ["Fruit | Price | Stock", "Kiwi | 2 | 90", "Fig | 5 | 10", "Lime | 1 | 250"]
    wanted = ['"Price", highest first: Fig 5, Kiwi 2, Lime 1; lowest: Lime 1', '"Stock", highest first: Lime 250, Kiwi 90, Fig 10; lowest: Fig 10']
    assert screen_list.rankings(table) == wanted
    # The heading is scrolled out of view, but Seadive wrote it.
    written = "Fruit\tPrice\tStock\nKiwi\t2\t90\nFig\t5\t10\nLime\t1\t250"
    assert screen_list.rankings(table[1:], written=written) == wanted
    assert screen_list.rankings(table[1:], written="City\tCountry\tSize\nRome\tItaly\t3")[0].startswith("Column 2")


def test_a_named_part_is_selected_before_it_is_formatted() -> None:
    items = [ScreenItem("text", "The Midnight Cat", 1, 1), ScreenItem("menu button", "Underline", 1, 2), ScreenItem("cell", "A1 = Fruit", 1, 3)]
    assert screen_list.formats_nothing([_click(2)], items, "underline the title")
    assert not screen_list.formats_nothing([_click(1), _click(2)], items, "underline the title")
    assert not screen_list.formats_nothing([_click(2)], items, "underline")
    # Seadive knows the title that it wrote itself.
    chosen = screen_list.correct_title([_click(2)], items, "underline the title", "The Midnight Cat\n\nOnce")
    assert [a["item"] for a in chosen] == [1, 2] and chosen[0]["clicks"] == 3


def test_formatting_is_not_a_request_to_write() -> None:
    assert screen_list.only_formats("make the first row bold")
    assert not screen_list.only_formats("make a table with a bold title")
    assert not screen_list.only_formats("change the title to Food and make it bold")


def test_a_table_that_is_scrolled_away_is_brought_back() -> None:
    empty = [ScreenItem("cell", "A8", 100, 900, "empty"), ScreenItem("cell", "B8", 200, 900, "empty")]
    assert screen_list.seeks_table(empty)
    assert screen_list.scroll_to_top(empty)["direction"] == "up"
    assert not screen_list.seeks_table([*empty, ScreenItem("cell", "A7 = Kiwi", 100, 880)])
    assert not screen_list.seeks_table([ScreenItem("button", "OK", 1, 1)])


def test_the_formula_bar_is_not_a_place_to_type() -> None:
    assert screen_list.is_formula_bar(ScreenItem("text area", "Formula Bar. C,8", 1, 1))
    assert not screen_list.is_formula_bar(ScreenItem("text area", "Page 1 content", 1, 1))


def test_a_change_is_made_and_not_explained() -> None:
    plan = planner.clean_plan([{"kind": "answer"}], "change the price of the grape to 9", [], "Microsoft Excel")
    assert plan == [{"kind": "on_screen", "task": "change the price of the grape to 9"}]
    assert planner.clean_plan([{"kind": "answer"}], "what is the price of the grape?", [], "Microsoft Excel") == [{"kind": "answer"}]


def test_a_text_gets_the_color_that_was_asked_for() -> None:
    assert screen_list.text_color("make the title red") == "red"
    assert screen_list.text_color("change the color of the title to dark blue") == "dark blue"
    assert screen_list.text_color("make the background blue") is None
    assert screen_list.text_color("add a row for the red car") is None
    button = ScreenItem("menu button", "Font Color", 200, 100, width=20.0)
    assert screen_list.shows_colors([button])["x"] == 207
    assert screen_list.shows_colors([ScreenItem("button", "OK", 1, 1)]) is None
    named = [ScreenItem("option", "Dark Red", 1, 1, "off"), ScreenItem("option", "Red", 2, 1, "off")]
    assert screen_list.color_choice(named, "red")["x"] == 2
    mixed = [ScreenItem("button", "rgb 0 0.976805 0 1", 1, 1), ScreenItem("button", "rgb 0.0168042 0.198351 1 1", 2, 1)]
    assert screen_list.color_choice(mixed, "blue")["x"] == 2
    assert screen_list.color_choice(mixed, "yellow") is None


def test_the_second_city_is_the_second_row_below_the_heading() -> None:
    labels = ["A1 = City", "B1 = Population", "A2 = Rome", "B2 = 3", "A3 = Oslo", "B3 = 1"]
    items = [ScreenItem("cell", label, 100 * (i % 2 + 1), 10 * (i // 2 + 1)) for i, label in enumerate(labels)]
    typing = {"kind": "type_text", "item": 4, "text": "5"}
    assert screen_list.correct_cell([typing], items, "change the population of the second city to 5") == [{**typing, "item": 6}]


def test_a_new_column_goes_right_of_the_last_one() -> None:
    labels = ["A1 = City", "B1 = Population", "A2 = Rome", "B2 = 3"]
    items = [ScreenItem("cell", label, 100 * (i % 2 + 1), 10 * (i // 2 + 1)) for i, label in enumerate(labels)]
    click, typing = screen_list.new_column(items, "add a column called Country")
    assert (click["intent"], click["y"], typing["text"], typing["intent"]) == ("Click C1", 10, "Country", "Type into C1")
    assert screen_list.new_column(items, "add a column called Country and fill it in") == []
    offered = menu_commands.commands_for([menu_commands.MenuCommand("Insert > Chart > Column")], "add a column called Country")
    assert offered == []


def test_an_empty_choice_in_a_dialog_is_called_after_the_text_above_it() -> None:
    items = [ScreenItem("text", "Column", 293, 204), ScreenItem("cell", "", 300, 238, "empty")]
    assert ax_items.name_empty_cells(items) == items[:1]
    dialog = [*items, ScreenItem("button", "Cancel", 500, 400)]
    assert ax_items.name_empty_cells(dialog)[1] == ScreenItem("cell", "Column", 300, 238, "empty")


def test_a_row_without_all_its_values_is_noticed() -> None:
    columns = ["City", "Population", "Area"]
    assert "3 values" in str(writing.lacks_cells({"columns": columns, "rows": ["Rome | 3", "Oslo | 1"]}))
    assert writing.lacks_cells({"columns": columns, "rows": ["Rome | 3 | 5", "Oslo | 1 | 4"]}) is None


def test_a_window_that_asks_how_to_sort_is_filled_in() -> None:
    ask, ok = "sort it by population", ScreenItem("button", "OK", 500, 400)
    dialog = [ScreenItem("window title", "Sort", 400, 100), ok, ScreenItem("cell", "Sort by", 200, 238)]
    empty = [*dialog, ScreenItem("cell", "Column", 300, 238, "empty"), ScreenItem("cell", "A to Z", 470, 238)]
    click, last = screen_list.fill_sort_dialog(empty, ask)
    assert (click["x"], last) == (300, False)
    click, last = screen_list.fill_sort_dialog([*empty, ScreenItem("menu item", "City", 300, 240), ScreenItem("menu item", "Population", 300, 260)], ask)
    assert (click["y"], last) == (260, False)
    chosen = [*dialog, ScreenItem("cell", "Population", 300, 238), ScreenItem("cell", "Smallest to Largest", 470, 238)]
    click, last = screen_list.fill_sort_dialog(chosen, ask)
    assert (click["intent"], last) == ("Click OK", True)
    click, last = screen_list.fill_sort_dialog(chosen, "sort the table by population, highest first")
    assert (click["x"], last) == (470, False)
    # An open list that only the picture shows.
    seen = [ScreenItem("text", "Population", 300, 260, from_picture=True), ScreenItem("text", "City", 300, 240, from_picture=True)]
    click, last = screen_list.fill_sort_dialog([*empty, *seen], ask)
    assert (click["y"], last) == (260, False)
    assert screen_list.fill_sort_dialog(chosen, "what is the population?") is None
    assert screen_list.fill_sort_dialog(chosen[1:], ask) is None


def test_a_cell_of_the_column_is_selected_before_sorting() -> None:
    labels = ["A1 = City", "B1 = Population", "A2 = Rome", "B2 = 3"]
    items = [ScreenItem("cell", label, 100 * (i % 2 + 1), 10 * (i // 2 + 1)) for i, label in enumerate(labels)]
    assert screen_list.cell_to_sort(items, "sort it by population") == items[3]
    assert screen_list.cell_to_sort(items, "sort it by price") is None


def test_rows_in_the_wrong_order_are_noticed() -> None:
    def _sheet(*numbers: str) -> list[ScreenItem]:
        texts = [("City", "Population"), *((f"Town {n}", n) for n in numbers), ("Total", "99")]
        return [ScreenItem("cell", f"{'AB'[c]}{r} = {t}", 100 * c, 10 * r) for r, row in enumerate(texts, 1) for c, t in enumerate(row)]

    assert screen_list.not_sorted(_sheet("5", "30", "4"), "sort it by population") == "population"
    assert screen_list.not_sorted(_sheet("4", "5", "30"), "sort it by population") is None
    assert screen_list.not_sorted(_sheet("4", "5", "30"), "sort it by population, highest first") == "population"
    assert screen_list.not_sorted(_sheet("5", "30", "4"), "add a chart") is None


def test_the_tools_for_text_are_on_the_tab_home() -> None:
    tabs = [ScreenItem("option", "Home", 65, 138, "off"), ScreenItem("option", "Insert", 101, 138, "off")]
    assert screen_list.home_tab(tabs)["x"] == 65
    assert screen_list.home_tab([ScreenItem("option", "Home", 65, 138, "on"), tabs[1]]) is None
    assert screen_list.home_tab(tabs[:1]) is None


def test_a_text_that_was_just_typed_is_not_typed_over() -> None:
    items = [ScreenItem("text area", "Coffee", 1, 1), ScreenItem("text", "Click to add subtitle", 1, 2)]
    typing = {"kind": "type_text", "item": 1, "text": "A cup"}
    assert screen_list.refills([typing], items, {"Coffee"}) == "Coffee"
    assert screen_list.refills([{**typing, "item": 2}], items, {"Coffee"}) is None


def test_sorting_starts_with_the_command_and_ends_with_ok() -> None:
    provider, asked = _provider({"actions": [], "done": True}, [])
    labels = ["A1 = City", "B1 = Population", "A2 = Rome", "B2 = 3", "A3 = Oslo", "B3 = 1"]
    sheet = [ScreenItem("cell", label, 100 * (i % 2 + 1), 10 * (i // 2 + 1)) for i, label in enumerate(labels)]
    sheet += [ScreenItem("button", f"b{i}", i, i) for i in range(9)]
    dialog = [ScreenItem("window title", "Sort", 1, 1), ScreenItem("button", "OK", 5, 5), ScreenItem("cell", "Population", 3, 3)]
    ask = "sort it by population"
    provider._plan, provider._plan_goal = [{"kind": "on_screen", "task": ask}], ask
    provider.menu_commands_fn = lambda: [menu_commands.MenuCommand("Data > Sort...")]
    provider.screen_items_fn = lambda: sheet
    first = provider._ask_from_list(ask, [], (), [ask], False)
    assert first is not None and [(a.kind, a.text or a.intent) for a in first.actions] == [("click", "Click B2 = 3"), ("menu", "Data > Sort...")]
    provider.screen_items_fn = lambda: [*dialog, *(ScreenItem("button", f"b{i}", i, i) for i in range(9))]
    last = provider._ask_from_list(ask, [], (), [ask], False)
    assert last is not None and last.finishes and [a.intent for a in last.actions] == ["Click OK"]


def test_the_steps_for_a_color_are_clicked_exactly_where_they_are() -> None:
    provider, _ = _provider({"actions": [_click(1)], "done": False}, [])
    ask = "make the first row blue"
    provider._plan, provider._plan_goal = [{"kind": "on_screen", "task": ask}], ask
    items = [ScreenItem("row", "1 | City | Population", 40, 24), ScreenItem("cell", "B1 = Population", 47, 24), ScreenItem("menu button", "Font Color", 58, 17)]
    provider.screen_items_fn = lambda: [*items, *(ScreenItem("button", f"b{i}", i, i) for i in range(9))]
    turn = provider._ask_from_list(ask, [], (), [ask], False)
    listed = openai_compat._listed_action({"kind": "click", "x": 1, "y": 1, "intent": "Click"})
    assert turn is not None and [a.intent for a in turn.actions] == ["Click 1 | City | Population", screen_list.SHOW_COLORS]
    assert listed.exact and all(a.exact for a in turn.actions)


def test_a_question_never_types_where_the_cursor_is() -> None:
    items = [ScreenItem("cell", "A1 = Fruit", 1, 1, "selected")]
    typing = {"kind": "type_text", "text": "=SUM(C2:C6)"}
    assert screen_list.overwrites([typing], items, True) == "the document"
    assert screen_list.overwrites([typing], items, False) is None
    raw = [{"kind": "on_screen", "task": "select the fruit table and calculate the total stock"}, {"kind": "answer"}]
    assert planner.clean_plan(raw, "what is the total stock?", [], "Microsoft Excel") == [{"kind": "answer"}]


@pytest.mark.parametrize(
    ("request_", "title"),
    [
        ("make a title slide about coffee", "Coffee"),
        ("add a new slide with the title Beans", "Beans"),
        ("create a presentation called \u201cOur Year\u201d", "Our Year"),
        ("add a slide with the title Beans and a picture", None),
        ("make the title bold", None),
    ],
)
def test_the_title_goes_into_the_empty_title_of_the_slide(request_: str, title: str | None) -> None:
    items = [ScreenItem("text", "Click to add title", 396, 252), ScreenItem("text", "\u2022 Click to add text", 362, 348)]
    steps = screen_list.title_to_fill(items, request_)
    assert [s.get("text") for s in steps] == ([None, title] if title else [])
    assert screen_list.title_to_fill(items[1:], request_) == []


@pytest.mark.parametrize(
    ("question", "count"),
    [
        ("how many employees are there?", "2 employees"),
        ("how many employees are in the table?", "2 employees"),
        ("how many employees earn more than 850?", None),
        ("how many employees are in HR?", None),
        ("how many cities are there?", None),
    ],
)
def test_the_rows_of_a_table_are_counted(question: str, count: str | None) -> None:
    assert screen_list.counted(_sheet("Employee|Team|Pay", "Ann|HR|900", "Ben|IT|800", "Total||1700"), question) == count


def test_the_entries_of_a_list_are_counted() -> None:
    lines = ("Packing list", "- Hat", "-book", "\u2022 Camera", "4. Towel", "1.0")
    items = [ScreenItem("text", line, 1, y) for y, line in enumerate(lines)]
    assert screen_list.counted(items, "how many things are on the list?") == "4 entries in the list"
    assert screen_list.counted(items, "how many hats are on the list?") is None
    assert screen_list.counted(items[:1], "how many things are on the list?") is None


def test_the_window_knows_how_many_words_there_are() -> None:
    items = [ScreenItem("button", "5 of 82 words", 84, 928), ScreenItem("text", "125%", 1, 1)]
    assert screen_list.counted(items, "how many words are in this document?") == "82 words"
    assert screen_list.counted(items, "how many pages are there?") is None
    provider = _planned([{"kind": "answer"}], "how many words are in this document?")
    provider.screen_items_fn = lambda: items
    assert provider._answer("count the words in the document", FRAME) == ("The window shows 82 words.", "82 words")
    assert openai_compat._is_made_up("There are 125 words.", "how many words are there?", items[:1])


def test_nothing_is_formatted_if_it_is_unclear_what() -> None:
    provider, _ = _provider({"actions": [_click(1)], "done": True}, [])
    ask = "make the title bold"
    provider._plan, provider._plan_goal = [{"kind": "on_screen", "task": ask}], ask
    provider.screen_items_fn = lambda: [ScreenItem("checkbox", "Bold", 40, 24, "off"), *(ScreenItem("button", f"b{i}", i, i) for i in range(9))]
    turn = provider._ask_from_list(ask, [], (), [ask], False)
    assert turn is not None and turn.done and not turn.actions and "changed nothing" in str(turn.final_text)
    assert not screen_list.formats_nothing([_click(1)], provider.screen_items_fn(), "make this title bold")


def test_the_title_of_a_slide_is_found_again() -> None:
    items = [ScreenItem("text area", "Beans", 40, 24, "focused"), ScreenItem("checkbox", "Bold", 40, 24, "off")]
    chosen = screen_list.correct_title([_click(2)], items, "make the title bold", "Beans")
    assert [a["item"] for a in chosen] == [1, 2]


def test_a_whole_column_is_selected_by_its_letter() -> None:
    labels = ["A1 = Fruit", "B1 = Price (USD)", "A2 = Fig", "B2 = 3"]
    items = [ScreenItem("column", "A", 32, 225), ScreenItem("column", "B", 70, 225), ScreenItem("checkbox", "Bold", 1, 1, "off")]
    items += [ScreenItem("cell", label, 100 * (i % 2 + 1), 10 * (i // 2 + 1)) for i, label in enumerate(labels)]
    for request_ in ("make the price column bold", "make the second column bold"):
        assert screen_list.correct_column([_click(5), _click(3)], items, request_) == [{"kind": "click", "item": 2}, _click(3)]
    assert screen_list.correct_column([_click(5)], items, "add a column called Color") == [_click(5)]


def test_a_doubt_does_not_allow_to_switch_bold_off_again() -> None:
    task = "make it bold (a check of the window says: Bold is on, but the column (B2-B6) is not bold yet.)"
    assert openai_compat._SWITCH_BACK.search(openai_compat._CHECKED.sub("", task)) is None


def test_something_is_added_at_the_end_of_the_text() -> None:
    items = [ScreenItem("text area", "Page 1 content", 500, 500, 'contains "Bees."')]
    steps = [{"kind": "click", "intent": "Click Page 1 content"}, {"kind": "type_text", "text": "Great.", "intent": "Type into Page 1 content"}]
    kinds = [s.get("keys") or s["kind"] for s in screen_list.at_the_end(steps, items, "add this sentence at the end: Great.")]
    assert kinds == ["click", ["meta", "down"], "type_text"]
    assert ["meta", "up"] in [s.get("keys") for s in screen_list.at_the_end(steps, items, "add a heading at the top")]
    assert screen_list.at_the_end(steps, items, "add a line after the first paragraph") == steps


def test_a_new_entry_of_a_list_gets_its_own_line() -> None:
    items = [ScreenItem("text area", "", 500, 500, 'contains "Pizza"')]
    steps = [{"kind": "type_text", "text": " - olives", "intent": "Type into text area"}]
    typed = [s.get("text") for s in screen_list.at_the_end(steps, items, "add olives to the list", "Pizza\n\n- dough\n- cheese")]
    assert typed == [None, "\n- olives"]
    steps[0]["text"] = "olives"
    typed = [s.get("text") for s in screen_list.at_the_end(steps, items, "add olives to the list", "Pizza\n\n- dough\n- cheese")]
    assert typed == [None, "\n- olives"]
    # Pages does not describe its text, but the user said where it goes.
    steps = [{"kind": "click", "intent": "Click waterways is ess"}, {"kind": "type_text", "text": "The Nile.", "intent": "Type the text"}]
    added = screen_list.at_the_end(steps, [], "add a sentence about the Nile at the end")
    assert [s.get("keys") or s["kind"] for s in added] == ["click", ["meta", "down"], "type_text"]
    assert screen_list.at_the_end(steps, [], "add a sentence about the Nile") == steps


def test_the_first_line_is_selected_before_it_is_centered() -> None:
    items = [ScreenItem("text", "Pizza Shopping List", 1, 1), ScreenItem("command", "Format > Text > Center", 0, 0)]
    items[1] = ScreenItem(screen_list.COMMAND, "Format > Text > Center", 0, 0)
    chosen = screen_list.correct_title([_click(2)], items, "center the first line", "Pizza Shopping List\n\n- dough")
    assert [a["item"] for a in chosen] == [1, 2]


def test_the_letters_above_the_columns_are_listed_if_a_column_is_named() -> None:
    items = [ScreenItem("column", letter, i, 1) for i, letter in enumerate("ABC")] + [ScreenItem("button", f"b{i}", i, i) for i in range(200)]
    assert items[1] in screen_list.shortlist(items, "make the price column bold")


def _picture(*rows: tuple[str, ...]) -> list[ScreenItem]:
    texts = [ScreenItem("text", text, 160 + 125 * c, 215 + 23 * r + c % 2, from_picture=True) for r, row in enumerate(rows) for c, text in enumerate(row)]
    return [*texts, ScreenItem("text", "Table Options", 666, 238, from_picture=True), ScreenItem("text", "Table 1", 329, 167, from_picture=True)]


ANIMALS = _picture(("Animal", "Weight", "Speed"), ("Lion", "190", "80"), ("Tiger", "180", "100"), ("Horse", "500", "65"))


def test_a_table_is_read_from_the_picture_if_the_app_does_not_report_it() -> None:
    rows = [" | ".join(t.label for t in line) for line in screen_list.picture_table(ANIMALS)]
    assert rows == ["Animal | Weight | Speed", "Lion | 190 | 80", "Tiger | 180 | 100", "Horse | 500 | 65"]
    assert '"Speed", highest first: Tiger 100, Lion 80, Horse 65; lowest: Horse 65' in screen_list.rankings(rows)
    assert screen_list.picture_table(ANIMALS[:6]) == []
    assert screen_list.picture_table([*ANIMALS, ScreenItem("cell", "A1 = x", 1, 1)]) == []


def test_a_new_row_is_filled_without_the_model() -> None:
    steps = screen_list.new_row(ANIMALS, "add a row for Fox with 6 and 50")
    assert (steps[0]["x"], steps[0]["y"]) == (160, 307)
    assert [s.get("text") or s.get("key") for s in steps[1:]] == ["Fox", "tab", "6", "tab", "50"] and steps[-1]["press_enter"]
    assert screen_list.new_row(ANIMALS, "add a row for Fox with 6") == []  # The speed is missing.
    labels = ["A1 = City", "B1 = Size", "A2 = Rome", "B2 = 3", "A3", "B3"]
    sheet = [ScreenItem("cell", label, 100 * (i % 2 + 1), 10 * (i // 2 + 1), "" if "=" in label else "empty") for i, label in enumerate(labels)]
    steps = screen_list.new_row(sheet, "add a row for Oslo with 1")
    assert [s["intent"] for s in steps] == ["Click A3", "Type into A3", "Go to the next cell", "Type into B3"]
    total = [*sheet[:2], ScreenItem("cell", "A2 = Total", 100, 20), *sheet[3:]]
    assert screen_list.new_row(total, "add a row for Oslo with 1") == []


@pytest.mark.parametrize("item", [ScreenItem("menu", "File", 1, 1), ScreenItem("button", "add", 1, 1), ScreenItem("checkbox", "Bold", 1, 1)])
def test_nothing_is_typed_into_menus_and_buttons(item: ScreenItem) -> None:
    with pytest.raises(ModelFormatError, match="takes no text"):
        screen_list.to_raw_actions({"kind": "type_text", "item": 1, "text": "6"}, [item])


def test_a_new_table_never_goes_into_the_open_document() -> None:
    raw = [{"kind": "open_app", "name": "Numbers"}, {"kind": "new_document"}, {"kind": "write", "what": "a table of 5 animals"}]
    for front in ("Numbers", "Numbers Creator Studio", "Finder"):
        plan = planner.clean_plan(raw, "open numbers and make a table of 5 animals", ["Numbers Creator Studio", "Finder"], front)
        assert [s["kind"] for s in plan] == ["open_app", "new_document", "write"], front


def test_what_was_typed_has_to_be_somewhere() -> None:
    typed = [Action(kind="type_text", text="Fox"), Action(kind="type_text", text="6")]
    seen = [ScreenItem("text", "Lion", 1, 1, from_picture=True)]
    assert openai_compat._nowhere("add a row for Fox with 6", typed, seen) == "Fox"
    assert openai_compat._nowhere("add a row for Fox with 6", typed, [*seen, ScreenItem("text", "Fox", 1, 2, from_picture=True)]) is None
    assert openai_compat._nowhere("search for Fox", typed, seen) is None


def test_a_question_types_only_into_fields() -> None:
    typing = {"kind": "type_text", "text": "=(80+50)/2"}
    table = [ScreenItem("text", "Lion", 1, 1, from_picture=True)]  # Numbers does not report its cells.
    assert screen_list.overwrites([typing], table, True) == "the document"
    assert screen_list.overwrites([typing], [ScreenItem("search field", "Search", 1, 1, "focused")], True) is None
    assert screen_list.overwrites([{**typing, "item": 1}], [ScreenItem("search field", "Search", 1, 1)], True) is None
    raw = [{"kind": "on_screen", "task": "select the table with the 5 animals, calculate the average speed, then display the result"}, {"kind": "answer"}]
    assert planner.clean_plan(raw, "what is the average speed?", [], "Numbers") == [{"kind": "answer"}]


def test_a_broken_budget_is_made_again() -> None:
    columns = ["Expense Category", "Amount (USD)"]
    assert "2 values" in str(writing.lacks_cells({"columns": columns, "rows": ["Housing", "], ", "total", "true"]}))
    assert writing.lacks_cells({"columns": columns, "rows": ["Rent | 1200", "Food | 300", "Fun | 50"]}) is None
    assert writing.lacks_cells({"columns": columns, "rows": ["Rent | 1200", "Food | 300"]}, 2) is None


def test_what_is_the_total_changes_nothing() -> None:
    raw = [{"kind": "on_screen", "task": "select the monthly budget table range and press sum or use the formula bar to calculate the total"}, {"kind": "answer"}]
    assert planner.clean_plan(raw, "what is the total?", [], "Microsoft Excel") == [{"kind": "answer"}]
    items = [ScreenItem("field", "name box", 1, 1), ScreenItem("cell", "A1 = Rent", 1, 2)]
    assert screen_list.overwrites([{"kind": "type_text", "item": 1, "text": "SUM(B2:B3)"}], items, True) == "name box"


@pytest.mark.parametrize(
    ("request_", "direct"),
    [
        ("add a chart of the prices", True),
        ("make a chart.", True),
        ("add a pie chart of the prices", False),
        ("add a chart and make it red", False),
        ("how do I add a chart?", False),
    ],
)
def test_a_plain_chart_needs_no_model(request_: str, direct: bool) -> None:
    commands = [menu_commands.MenuCommand(f"Insert > Chart > {name}") for name in ("Pie", "Column", "Stock")]
    assert menu_commands.usual_chart(commands, request_) == ("Insert > Chart > Column" if direct else None)
    provider = _planned([{"kind": "on_screen", "task": "click the chart icon and choose a chart type"}], request_)
    provider.screen_items_fn = lambda: _sheet("Fruit|Color|Price", "Apple|Red|1.5", "Banana|Yellow|0.75")
    provider.menu_commands_fn = lambda: commands
    if direct:
        actions = provider._ask_from_list(request_, [], [], ["click the chart icon"], False).actions  # type: ignore[union-attr]
        assert [a.kind for a in actions] == ["drag", "menu"]
        assert provider._did_itself


def test_a_question_brings_back_the_start_of_the_table() -> None:
    table = "Fruit\tPrice\nApple\t1.5\nBanana\t0.75\nOrange\t1.25"
    shown = [ScreenItem("text", "Orange", 250, 190), ScreenItem("text", "1.25", 440, 190)]
    assert screen_list.start_out_of_view(shown, table) == shown[:1]
    assert screen_list.scroll_to_top(shown[:1])["direction"] == "up"
    assert not screen_list.start_out_of_view([ScreenItem("text", "Fruit", 250, 100), *shown], table)
    assert not screen_list.start_out_of_view(shown, "")
    assert not screen_list.start_out_of_view([ScreenItem("text", "Help", 1, 1)], table)


@pytest.mark.parametrize(
    ("request_", "state", "done"),
    [
        ("make the first row bold", "on", True),
        ("make the first row bold", "off", False),
        ("make the title underlined", "on", False),
        ("make the first row bold and red", "on", False),
        ("make the first row not bold", "on", False),
    ],
)
def test_a_switch_that_is_on_needs_no_second_look(request_: str, state: str, done: bool) -> None:
    assert screen_list.is_switched_on([ScreenItem("checkbox", "Bold", 1, 1, state)], request_) is done


def _pages(centered: str = "off", *texts: str) -> list[ScreenItem]:
    looks = [ScreenItem("button", "Body", 640, 138), ScreenItem("checkbox", "bold", 581, 329, "off"), ScreenItem("checkbox", "centered", 611, 450, centered)]
    return [*looks, *(ScreenItem("text", text, 200, 170 + 20 * n) for n, text in enumerate(texts))]


def test_text_goes_into_the_text_and_not_into_a_button() -> None:
    written = "Old Trees\n\nTrees are the lungs of our planet. They are crucial for the survival of our planet."
    items = _pages("off", "Old Trees", "Trees are the lungs of our", "planet. They are crucial for", "the survival of our planet.")
    steps = [{"kind": "click", "x": 640, "y": 138, "intent": "Click Body"}, {"kind": "type_text", "text": "Autumn is golden.", "intent": "Type the text"}]
    click, go, typing = screen_list.at_the_end(steps, items, "add a sentence at the end about autumn", written)
    assert (click["y"], go["kind"], typing["text"]) == (230, "hotkey", " Autumn is golden.")


@pytest.mark.parametrize(
    ("request_", "name"),
    [
        ("center the title", "centered"),
        ("make the title centered", "centered"),
        ("make the title bold", "bold"),
        ("make the title bold and red", None),
        ("make everything bold", None),
        ("what does bold mean?", None),
    ],
)
def test_a_plain_look_names_its_switch(request_: str, name: str | None) -> None:
    switch = screen_list.look_switch(_pages(), request_)
    assert (switch.label if switch else None) == name


def test_the_title_is_centered_without_the_model() -> None:
    provider = _planned([{"kind": "on_screen", "task": "center the title"}], "center the title")
    more = [ScreenItem("button", name, 10 * n, 1) for n, name in enumerate(("Add", "Text", "Share", "Zoom", "Media", "Shape", "View", "Undo"))]
    shown = [*more, *_pages("off", "Old Trees", "Trees are the lungs of our")]
    provider.screen_items_fn = lambda: shown
    provider.front_app_fn = lambda: "Pages"
    provider.past_requests = [PastRequest("write", "write", "Pages", "I wrote", "Old Trees\n\nTrees are the lungs of our planet.")]
    first = provider._ask_from_list("center the title", [], [], ["center the title"], False)
    assert first is not None and [(a.intent, a.clicks) for a in first.actions] == [("Click Old Trees", 3)]
    history = _worked(*first.actions)
    then = provider._ask_from_list("center the title", history, history[0].outcomes, ["center the title"], False)
    assert then is not None and [a.intent for a in then.actions] == ["Click centered"] and then.finishes
    assert "still off" in str(provider._check_result(history))
    shown = [*more, *_pages("on", "Old Trees 1")]  # With the mark at the end of the selected line.
    assert provider._ask_from_list("center the title", history, history[0].outcomes, ["center the title"], False).done  # type: ignore[union-attr]


def test_objects_are_not_aligned_for_a_text() -> None:
    commands = [menu_commands.MenuCommand("Arrange > Align Objects > Center")]
    assert menu_commands.commands_for(commands, "center the title") == []
    assert menu_commands.commands_for(commands, "center the objects") == commands


SEARCHED = [
    PastRequest("write a poem", "write a poem", "Microsoft Word", "I wrote 50 words"),
    PastRequest("search for apple iphone duo", "search for apple iphone duo", "Google Chrome", "Searched"),
]


@pytest.mark.parametrize(
    ("message", "reply", "front", "opens"),
    [
        ("open the first result", {"kind": "next", "earlier": 2}, "Code", "Google Chrome"),
        ("make the title of the poem bold", {"kind": "next", "earlier": 1}, "Google Chrome", "Microsoft Word"),
        ("open the first result", {"kind": "next", "earlier": 2}, "Google Chrome", None),
        ("how much is it?", {"kind": "next", "earlier": 1}, "Code", "Google Chrome"),
        ("explain this code", {"kind": "next", "earlier": 2}, "Code", None),
        ("make the window bigger", {"kind": "new", "earlier": 2}, "Code", None),
    ],
)
def test_a_follow_up_goes_back_to_the_app_of_the_earlier_task(message: str, reply: dict[str, Any], front: str, opens: str | None) -> None:
    provider, _asked = _provider({**reply, "request": message}, SEARCHED)
    provider.front_app_fn, provider.installed_apps_fn = lambda: front, lambda: ["Google Chrome", "Microsoft Word", "Visual Studio Code"]
    provider._make_plan = lambda goal: [{"kind": "on_screen", "task": goal}]  # type: ignore[method-assign]
    provider._ask_on_screen = lambda *a, **k: openai_compat.AgentTurnResult(done=True)  # type: ignore[method-assign]
    result = provider._planned_turn(message, FRAME, [], [])
    assert result is not None
    assert next((a.text for a in result.actions if a.kind == "open"), None) == opens


def test_an_invented_number_leads_back_to_the_words_of_the_user() -> None:
    made_up = memory.with_own_words("compare it with the iphone 17", "compare the iphone 17 with the iphone 16", SEARCHED[1])
    assert made_up == "compare it with the iphone 17 (this is about the earlier request: search for apple iphone duo)"
    assert memory.with_own_words("make it 20 percent bigger", "make the title 20 percent bigger", SEARCHED[0]) == "make the title 20 percent bigger"


def test_a_search_that_is_open_is_not_done_again() -> None:
    past = SEARCHED[1]
    assert memory.is_open_already("apple iphone duo", "open the first result", past)
    assert not memory.is_open_already("samsung fold", "search for samsung fold", past)
    assert not memory.is_open_already("iphone 17 vs iphone duo", "compare it with the iphone 17", past)
    assert not memory.is_open_already("apple iphone duo", "search for the iphone duo again", past)


def test_this_means_what_is_in_front() -> None:
    provider, _asked = _provider({"kind": "next", "earlier": 2, "request": "explain the code from the search results"}, SEARCHED)
    provider.front_app_fn = lambda: "Code"
    assert provider._complete_request("explain this code") == "explain this code"
    assert not provider._continues and provider._return_to is None


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("search for the word budget in this document", True),
        ("please look for tokyo on this page", True),
        ("search for apple iphone duo", False),
        ("what does this page say about storage?", False),
        ("search for hotels in tokyo", False),
    ],
)
def test_a_search_in_what_is_open(goal: str, expected: bool) -> None:
    assert searches_here(goal) is expected


def test_opening_an_app_is_a_step_of_its_own() -> None:
    raw = [{"kind": "on_screen", "task": "open system settings and enable dark mode"}]
    steps = clean_plan(raw, "turn on dark mode", ["System Settings", "Mail"], "Code")
    assert steps[0] == {"kind": "open_app", "name": "System Settings"} and "dark mode" in steps[1]["task"]


def test_one_step_reads_the_window_once_and_the_next_step_reads_it_again() -> None:
    reads: list[int] = []

    def _items() -> list[ScreenItem]:
        reads.append(1)
        return [ScreenItem("button", f"Button {n}", 100.0, 20.0 * n) for n in range(1, 12)]

    def _http(url: str, **kwargs: Any) -> dict[str, Any]:
        reply = {"thought": "x", "actions": [{"kind": "click", "item": 3}], "done": False}
        return {"choices": [{"message": {"content": json.dumps(reply)}}]}

    provider = OpenAICompatibleProvider(model="m", http_fn=_http)
    provider.installed_apps_fn = lambda: ["Safari"]
    provider.front_app_fn = lambda: "Safari"
    provider.screen_items_fn = _items
    for step in (1, 2):
        turn = provider.next_turn(goal="click button 3", latest_frame=FRAME, history=[], previous_outcomes=[], previous_interaction_id=None)
        assert [a.kind for a in turn.actions] == ["click"]
        assert len(reads) == step
