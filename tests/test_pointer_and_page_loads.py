"""Seadive's on-screen pointer, moving the bar, and not clicking twice while a page loads."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from hai.agent import loop as loop_module
from hai.agent.loop import NO_EFFECT_CLICK_ERROR, AgentLoop, AgentTurnResult, StepOutcome, aim_at_label, page_changed, shows_much
from hai.agent.providers.openai_compat import OpenAICompatibleProvider
from hai.desktop import controller as controller_module
from hai.desktop.controller import DesktopController, DesktopWindowHooks, pointer_label
from hai.desktop.pointer import LABEL_HEIGHT, label_position
from hai.desktop.window import _bar_visible, _clamp_to_screen, load_ui_html
from hai.driver.base import Action, ScreenFrame, encode_image_to_frame
from hai.driver.macos_local import MacOSLocalDriver
from hai.driver.mock import MockDriver
from hai.safety.gate import SafetyDecision, SafetyGate, SafetyPolicy

SCREEN = (0.0, 30.0, 1000.0, 700.0)


def _frame(page: str, spinner: int = 0) -> ScreenFrame:
    img = Image.new("RGB", (640, 400), (30, 30, 30))
    draw = ImageDraw.Draw(img)
    if page == "new":
        draw.rectangle((40, 60, 600, 300), fill=(240, 240, 240))
    draw.rectangle((10, 20, 12 + spinner, 24), fill=(200, 200, 200))
    return encode_image_to_frame(img, native_width=640, native_height=400, max_width=640)


class _Browser(MockDriver):
    """Shows only a spinner after the first click; the page loads after `loads_after` screenshots."""

    loads_after = 2
    clicks = 0
    shots = 0

    def click(self, *args: Any, **kwargs: Any) -> None:
        super().click(*args, **kwargs)
        self.clicks += 1

    def screenshot(self, max_width: int = 1280, quality: int = 80) -> ScreenFrame:
        if self.clicks:
            self.shots += 1
        return _frame("new" if self.shots > self.loads_after else "old", spinner=min(self.shots, 8))


class _ClickTwice:
    """Clicks, then clicks the same spot again unless told that the first click worked."""

    def __init__(self, second: Action | None = None) -> None:
        self.turns = 0
        self.problems: list[str] = []
        self.second = second or Action(kind="click", x=502, y=299, intent="Images")

    def next_turn(self, *, previous_outcomes: Any, **_: Any) -> AgentTurnResult:
        self.turns += 1
        self.problems += [o.error for o in previous_outcomes if o.error]
        if self.turns == 1:
            return AgentTurnResult(actions=[Action(kind="click", x=500, y=300, intent="Images")])
        if self.turns == 2:
            return AgentTurnResult(actions=[self.second])
        return AgentTurnResult(done=True, final_text="ok")


def _run(driver: MockDriver, provider: Any, **kwargs: Any) -> Any:
    return AgentLoop(
        driver=driver,
        provider=provider,
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="super-access")),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
        **kwargs,
    ).run("Click Images")


def test_page_changed_ignores_a_spinner() -> None:
    assert not page_changed(_frame("old"), _frame("old", spinner=8))
    assert page_changed(_frame("old"), _frame("new"))


def _page(kind: str, number: int = 0) -> ScreenFrame:
    img = Image.new("RGB", (640, 400), "white")
    draw = ImageDraw.Draw(img)
    for y in range(40, 380, 12):
        if kind == "boxes":
            draw.rectangle((60, y, 500, y + 7), fill=(232, 232, 232))
        else:
            draw.text((20 + 13 * number, y), f"{kind} page with many words in every line " * 3, fill="black")
    return encode_image_to_frame(img, native_width=640, native_height=400, max_width=640)


OLD, BOXES, NEW = _page("old"), _page("boxes"), _page("new")


class _Clock:
    """Time passes only while Seadive sleeps or takes a screenshot."""

    now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _Loads(MockDriver):
    """A browser: what it shows, by the seconds since Enter was pressed."""

    def __init__(self, clock: _Clock, shows: list[tuple[float, str, ScreenFrame | None]]) -> None:
        super().__init__()
        self.clock, self.shows, self.entered = clock, shows, 0.0
        self.shots = 0

    def get_frontmost_app(self) -> tuple[int | None, str | None]:
        return (7, "Safari")

    def _now(self) -> tuple[str, ScreenFrame | None]:
        since = self.clock.now - self.entered if self.entered else -1.0
        return next(((title, page) for start, title, page in reversed(self.shows) if since >= start), ("Old", OLD))

    def get_window_title(self) -> str | None:
        return self._now()[0]

    def press_key(self, key: str) -> None:
        super().press_key(key)
        self.entered = self.clock.now

    def screenshot(self, max_width: int = 1280, quality: int = 80) -> ScreenFrame:
        self.clock.now += 0.2
        self.shots += 1
        return self._now()[1] or _page("video", self.shots % 7)


@pytest.mark.parametrize(
    ("shows", "earliest", "latest", "seen"),
    [
        ([(0.4, "New", NEW)], 0.7, 1.3, NEW),
        ([(0.4, "New", BOXES), (1.3, "New", NEW)], 1.6, 2.1, NEW),  # Pale boxes stand still too, but say nothing.
        ([(0.4, "New", OLD), (1.0, "New", NEW)], 1.3, 2.0, NEW),  # The old page can stay in view for a while.
        ([(0.4, "New", None)], 2.0, 2.5, None),  # A video never stands still.
        ([(0.4, "Old", NEW)], 2.0, 2.5, NEW),  # Without a new title, it could still be the old page.
    ],
)
def test_a_website_is_read_as_soon_as_it_is_there(
    shows: list[tuple[float, str, ScreenFrame | None]], earliest: float, latest: float, seen: ScreenFrame | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    clock.now = 100.0
    monkeypatch.setattr(loop_module.time, "monotonic", lambda: clock.now)
    driver, provider = _Loads(clock, shows), OpenAICompatibleProvider(model="m")
    provider.front_app_fn = lambda: "Safari"
    turns = [provider._expand_shorthand("open_website", {"site": "example.com"})]
    asked: list[tuple[float, ScreenFrame]] = []

    class _Script:
        def next_turn(self, *, latest_frame: ScreenFrame, **_: Any) -> AgentTurnResult:
            asked.append((clock.now - driver.entered, latest_frame))
            return AgentTurnResult(actions=turns.pop()) if turns else AgentTurnResult(done=True)

    AgentLoop(
        driver=driver, provider=_Script(), safety_gate=SafetyGate(policy=SafetyPolicy(mode="super-access")),
        settle_delay_sec=0.0, sleep_fn=clock.sleep,
    ).run("open example.com")  # fmt: skip
    assert len(asked) == 2 and earliest <= asked[1][0] <= latest
    assert seen is None or asked[1][1] is seen


def test_pale_boxes_are_not_a_page() -> None:
    assert shows_much(OLD) and shows_much(NEW) and page_changed(OLD, NEW)
    assert not shows_much(BOXES) and not shows_much(_frame("new"))


@pytest.mark.parametrize("loads_after", [7, 9])
def test_second_click_is_dropped_once_the_page_has_loaded(loads_after: int) -> None:
    driver, provider = _Browser(frontmost_app=(5, "Google Chrome")), _ClickTwice()
    driver.loads_after = loads_after
    assert _run(driver, provider).completed is True
    assert driver.clicks == 1
    assert "your first click there worked" in provider.problems[0]


def test_model_sees_the_new_page_if_it_loads_quickly() -> None:
    driver = _Browser(frontmost_app=(5, "Google Chrome"))
    seen: list[bytes] = []

    class _Look(_ClickTwice):
        def next_turn(self, *, latest_frame: ScreenFrame, **kwargs: Any) -> AgentTurnResult:
            seen.append(latest_frame.image_bytes)
            return super().next_turn(**kwargs) if len(seen) == 1 else AgentTurnResult(done=True)

    _run(driver, _Look())
    assert page_changed(_frame("old"), ScreenFrame(seen[1], "image/jpeg", 640, 400, 640, 400, 0))


def test_click_on_the_new_page_is_questioned_once_then_allowed() -> None:
    """The model saw the new page and still chose the same spot: ask once, then trust it."""
    click = Action(kind="click", x=500, y=300, intent="Next")
    driver = _Browser(frontmost_app=(5, "Google Chrome"))
    _run(driver, _Script([click], [click]))
    assert driver.clicks == 1
    driver = _Browser(frontmost_app=(5, "Google Chrome"))
    _run(driver, _Script([click], [click], [click]))
    assert driver.clicks == 2


def test_repeated_click_still_works_when_nothing_loads() -> None:
    driver = _Browser(frontmost_app=(5, "Google Chrome"))
    driver.loads_after = 10_000
    _run(driver, _ClickTwice())
    assert driver.clicks == 2


def test_click_somewhere_else_is_never_dropped() -> None:
    driver = _Browser(frontmost_app=(5, "Google Chrome"))
    driver.loads_after = 7
    _run(driver, _ClickTwice(Action(kind="click", x=800, y=300, intent="Next")))
    assert driver.clicks == 2


@pytest.mark.parametrize("point", [(500, 300), (995, 300), (500, 725), (995, 725), (2, 32), (995, 32)])
@pytest.mark.parametrize("start", [None, (560, 340), (400, 260)])
def test_label_never_covers_a_point_hai_uses(point: Any, start: Any) -> None:
    points = [p for p in (start, point) if p]
    x, y = label_position(points, (220, LABEL_HEIGHT), SCREEN)
    assert 0 <= x <= 1000 - 220 and 30 <= y <= 730 - LABEL_HEIGHT
    assert not any(x <= px <= x + 220 and y <= py <= y + LABEL_HEIGHT for px, py in points)


def test_pointer_label_names_the_app_but_never_typed_text() -> None:
    def _step(kind: Any, intent: str, raw_name: str | None = "open_app", text: str | None = None) -> str:
        return pointer_label(Action(kind=kind, intent=intent, raw_name=raw_name, text=text))

    assert _step("hotkey", "Open Calculator") == _step("wait", "Wait for Calculator") == "Opening Calculator…"
    assert _step("type_text", "Go to Amazon and searched for tea", "open_website") == "Opening Amazon…"
    assert _step("type_text", "enter hunter2", None, "hunter2") == "Typing…"
    assert len(_step("hotkey", "Open " + "x" * 200)) < 40


def test_pointer_follows_a_run_and_hides_at_the_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(controller_module, "MacOSLocalDriver", MockDriver)
    shown: list[tuple[str | None, list[tuple[float, float]]]] = []
    driver = MockDriver(frontmost_app=(5, "TextEdit"))
    ctrl = DesktopController(
        config_path=tmp_path / "desktop.json",
        sessions_dir=tmp_path / "sessions",
        window_hooks=DesktopWindowHooks(on_pointer=lambda text, points: shown.append((text, points))),
        driver_factory=lambda _name, _index: driver,
        provider_factory=lambda _cfg, _key: _ClickTwice(Action(kind="click", x=800, y=300, intent="Next")),
        startup_focus_wait_sec=0.0,
    )
    assert ctrl.start_run({"goal": "Click Images", "mode": "super-access"})["ok"]
    assert ctrl.wait_for_worker(10.0)
    bounds = driver.get_display_bounds()
    assert [text for text, _ in shown[:3]] == ["Starting…", "Thinking…", "Clicking…"]
    assert shown[2][1] == [(bounds.origin_x + bounds.width * 0.5, bounds.origin_y + bounds.height * 0.3)]
    assert shown[-1] == (None, [])


def test_bar_hides_only_while_the_pointer_stands_in_for_it() -> None:
    working = {"running": True, "hud_collapsed": True, "pending_approval": None}
    assert not _bar_visible(working, pointer_shown=True, opened=False)
    assert _bar_visible(working, pointer_shown=True, opened=True)
    assert _bar_visible(working, pointer_shown=False, opened=False)
    assert _bar_visible({**working, "running": False}, pointer_shown=True, opened=False)
    assert _bar_visible({**working, "pending_approval": {"approval_id": "a"}}, pointer_shown=True, opened=False)
    assert _bar_visible({**working, "voice_listening": True}, pointer_shown=True, opened=False)
    assert _bar_visible({**working, "hud_collapsed": False}, pointer_shown=True, opened=False)


class _Script:
    def __init__(self, *turns: list[Action]) -> None:
        self.turns = list(turns)

    def next_turn(self, **_: Any) -> AgentTurnResult:
        return AgentTurnResult(actions=self.turns.pop(0)) if self.turns else AgentTurnResult(done=True, final_text="ok")


def _enter() -> Action:
    return Action(kind="press_key", key="enter", intent="calculate")


def _enters(driver: MockDriver) -> int:
    return sum(1 for name, data in driver.events if name == "press_key" and data.get("key") == "enter")


def test_enter_is_not_pressed_again_after_a_calculation() -> None:
    """Calculator repeats its last step on another Enter: 25*4 became 400."""
    typed = Action(kind="type_text", text="25*4", press_enter=True, intent="calculate")
    driver = MockDriver(frontmost_app=(5, "Calculator"))
    _run(driver, _Script([typed]))
    once = _enters(driver)
    driver = MockDriver(frontmost_app=(5, "Calculator"))
    _run(driver, _Script([typed], [_enter()]))
    assert _enters(driver) == once


def test_enter_is_allowed_when_deliberate_or_insisted_on() -> None:
    driver = MockDriver(frontmost_app=(5, "TextEdit"))
    _run(driver, _Script([_enter(), _enter()]))
    assert _enters(driver) == 2
    driver = MockDriver(frontmost_app=(5, "TextEdit"))
    _run(driver, _Script([_enter()], [Action(kind="press_key", key="tab", intent="next")], [_enter()]))
    assert _enters(driver) == 2


def test_missed_click_is_retried_on_a_close_up() -> None:
    sent: list[Any] = []

    def _http(_url: str, *, payload: Any, **_: Any) -> dict[str, Any]:
        sent.append(payload["messages"][-1]["content"])
        reply = {"actions": [{"kind": "click", "x": 500, "y": 250, "intent": "Images"}], "done": False}
        return {"choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}]}

    provider = OpenAICompatibleProvider(base_url="http://localhost:1/v1", model="m", http_fn=_http)
    missed = StepOutcome(
        1, Action(kind="click", x=935, y=115, intent="x"), SafetyDecision(True, False, "ok"), True, NO_EFFECT_CLICK_ERROR
    )

    def _next(outcomes: list[StepOutcome]) -> tuple[float, float]:
        action = provider.next_turn(
            goal="g", latest_frame=_frame("old"), history=[], previous_outcomes=outcomes, previous_interaction_id=None
        ).actions[0]
        return (action.x or 0, action.y or 0)

    assert _next([]) == (500, 250)
    assert _next([missed]) == (820, 90)  # The middle of the top right corner, in whole-screen units.
    assert "close-up" in sent[1][0]["text"] and "close-up" not in sent[0][0]["text"]
    assert _next([missed]) == (500, 250)  # Then the whole screen again.


def test_opening_the_bar_during_a_wait_does_not_end_the_run() -> None:
    front = [(5, "TextEdit")]
    driver = MockDriver(frontmost_app=front[0])
    driver.get_frontmost_app = lambda: front[0]  # type: ignore[method-assign]

    def _sleep(_seconds: float) -> None:
        front[0] = (99, "Seadive")

    summary = AgentLoop(
        driver=driver,
        provider=_Script([Action(kind="wait", seconds=0.2, intent="x")]),
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="super-access", protected_pids=frozenset({99}))),
        settle_delay_sec=0.0,
        sleep_fn=_sleep,
    ).run("wait")
    assert (summary.completed, summary.aborted_reason) == (True, None)


def test_only_the_requested_app_counts_as_open() -> None:
    names = {7: ["電卓", "Calculator"], 8: ["Code", "Visual Studio Code"]}
    driver = MockDriver(frontmost_app=(8, "Code"))
    driver.get_app_names = lambda pid: names[pid]  # type: ignore[attr-defined]
    loop = AgentLoop(driver=driver, provider=_Script(), safety_gate=SafetyGate(policy=SafetyPolicy()))
    assert not loop._is_opened("open_app", "Calculator", (99, "Seadive"))
    driver.frontmost_app = (7, "電卓")
    assert loop._is_opened("open_app", "Calculator", (99, "Seadive"))


LABELS = [("Gmail", 886.0, 115.0), ("Images", 916.0, 115.0), ("Search for Images", 916.0, 115.0), ("Google apps", 951.0, 115.0)]


@pytest.mark.parametrize(
    ("intent", "x"),
    [
        ("Click the Images link", 916.0),  # Aimed at the apps button right beside it.
        ("Open google apps", 950.0),  # Already on it.
        ("Click Gmail", 886.0),
        ("Click the imagesearch field", 950.0),  # Not the same word.
        ("Click the button", 950.0),
        ("", 950.0),
    ],
)
def test_click_moves_onto_the_label_it_names(intent: str, x: float) -> None:
    labels = [*LABELS, ("Button", 990.0, 115.0)]
    assert aim_at_label(Action(kind="click", x=950.0, y=115.0, intent=intent), labels).x == x


def test_corrected_spot_is_the_one_checked_and_clicked() -> None:
    driver = MockDriver(frontmost_app=(5, "Google Chrome"))
    driver.get_labels_near = lambda _x, _y: LABELS  # type: ignore[attr-defined]
    checked: list[float | None] = []

    def _confirm(action: Action, _reason: str) -> bool:
        checked.append(action.x)
        return True

    AgentLoop(
        driver=driver,
        provider=_Script([Action(kind="click", x=950, y=115, intent="Click the Images link")]),
        safety_gate=SafetyGate(policy=SafetyPolicy(mode="confirm"), confirm_fn=_confirm),
        settle_delay_sec=0.0,
        sleep_fn=lambda _: None,
    ).run("Click Images")
    assert checked == [916.0]
    assert [data["x"] for name, data in driver.events if name == "click"] == [916.0]


def test_label_scan_skips_hai_itself_and_gives_up_on_errors() -> None:
    class _AX:
        def AXUIElementCreateSystemWide(self) -> str:  # noqa: N802
            return "sys"

        def AXUIElementCopyElementAtPosition(self, _s: str, x: float, _y: float, _n: None) -> tuple[int, str]:  # noqa: N802
            return (0, "own" if x < 500 else "link")

        def AXUIElementGetPid(self, element: str, _n: None) -> tuple[int, int]:  # noqa: N802
            return (0, os.getpid() if element == "own" else 7)

        def AXUIElementCopyAttributeValue(self, element: str, attribute: str, _n: None) -> tuple[int, Any]:  # noqa: N802
            return (0, f"{element} text") if attribute == "AXTitle" else (-25212, None)

    driver = MacOSLocalDriver(ax=_AX())
    driver._norm_to_point = lambda x, y: (x, y)  # type: ignore[method-assign]
    ((text, x, _y),) = driver.get_labels_near(500, 300)
    assert text == "link text" and x == 530
    driver._ax = object()
    assert driver.get_labels_near(500, 300) == []


def test_bar_stays_on_screen() -> None:
    screen = (0, 80, 1728, 1000)
    assert _clamp_to_screen((500, 400, 620, 196), screen) == (500, 400)
    assert _clamp_to_screen((1500, 20, 620, 196), screen) == (1108, 80)
    assert _clamp_to_screen((-50, 1050, 620, 64), screen) == (0, 1016)


def test_bar_drags_from_the_page_and_not_through_the_library() -> None:
    html = load_ui_html()
    assert "api().drag_window()" in html
    assert "pywebview-drag-region" not in html
