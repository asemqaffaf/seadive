"""Offline MockDriver for testing SafetyGate, AgentLoop, and MCP without OS permissions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from hai.driver.base import (
    MouseButton,
    ScreenFrame,
    ScrollDirection,
    canonicalize_key,
    encode_image_to_frame,
    norm_to_logical,
    validate_clicks,
    validate_norm_coord,
)
from hai.driver.macos_local import DisplayBounds, chunk_utf16_text


@dataclass
class MockDriver:
    """In-memory synthetic ComputerDriver that renders a mock desktop and records actions."""

    logical_width: int = 1440
    logical_height: int = 900
    origin_x: float = 0.0
    origin_y: float = 0.0
    cursor_pos: tuple[float, float] = (720.0, 450.0)
    frontmost_app: tuple[int | None, str | None] = (999999, "MockApp")
    app_at_point_fn: Callable[[float, float], tuple[int | None, str | None]] | None = None
    all_display_bounds: list[DisplayBounds] | None = None
    typed_buffer: list[str] = field(default_factory=list)
    events: list[tuple[str, dict[str, object]]] = field(default_factory=list)
    held_keys: set[str] = field(default_factory=set)
    held_buttons: set[str] = field(default_factory=set)
    _frame_counter: int = 0

    def get_display_bounds(self) -> DisplayBounds:
        return DisplayBounds(
            origin_x=self.origin_x,
            origin_y=self.origin_y,
            width=float(self.logical_width),
            height=float(self.logical_height),
        )

    def get_all_display_bounds(self) -> list[DisplayBounds]:
        if self.all_display_bounds is not None:
            return list(self.all_display_bounds)
        return [self.get_display_bounds()]

    def get_frontmost_app(self) -> tuple[int | None, str | None]:
        return self.frontmost_app

    def get_app_at_norm_point(self, x_norm: float, y_norm: float) -> tuple[int | None, str | None]:
        if self.app_at_point_fn is not None:
            return self.app_at_point_fn(x_norm, y_norm)
        return self.frontmost_app

    def _render_frame(
        self,
        *,
        max_width: int = 1280,
        quality: int = 80,
        include_cursor: bool = True,
        record_event: bool = True,
    ) -> ScreenFrame:
        if record_event:
            self._frame_counter += 1
        img = Image.new("RGB", (self.logical_width, self.logical_height), color=(28, 32, 42))
        draw = ImageDraw.Draw(img)

        # Menu bar
        draw.rectangle([0, 0, self.logical_width, 32], fill=(45, 50, 65))
        draw.text((16, 10), "Seadive Mock Desktop", fill=(230, 235, 245))

        # Mock application window
        draw.rectangle([160, 100, 1280, 760], fill=(40, 46, 60), outline=(90, 105, 130), width=2)
        draw.rectangle([160, 100, 1280, 140], fill=(55, 62, 80))
        draw.text((180, 114), "Mock App", fill=(240, 240, 245))

        # Mock input box + OK button
        draw.rectangle([220, 220, 900, 275], fill=(22, 26, 34), outline=(120, 140, 175), width=2)
        shown_text = "".join(self.typed_buffer)[-60:] or "(empty input)"
        draw.text((235, 240), shown_text, fill=(220, 235, 255))

        draw.rectangle([930, 220, 1080, 275], fill=(52, 120, 246), outline=(140, 185, 255), width=2)
        draw.text((985, 240), "Submit", fill=(255, 255, 255))

        if include_cursor:
            # Cursor dot
            cx = int(self.cursor_pos[0] - self.origin_x)
            cy = int(self.cursor_pos[1] - self.origin_y)
            draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(255, 210, 60), outline=(20, 20, 20))

        if record_event:
            self.events.append(("screenshot", {"frame": self._frame_counter}))
        return encode_image_to_frame(
            img,
            native_width=self.logical_width,
            native_height=self.logical_height,
            max_width=max_width,
            quality=quality,
        )

    def screenshot(self, max_width: int = 1280, quality: int = 80) -> ScreenFrame:
        return self._render_frame(
            max_width=max_width,
            quality=quality,
            include_cursor=True,
            record_event=True,
        )

    def capture_comparison_frame(
        self, max_width: int = 1280, quality: int = 80
    ) -> ScreenFrame | None:
        """Render cursor-free mock desktop for stuck-loop diffing (None if screenshot overridden)."""
        if type(self).screenshot is not MockDriver.screenshot or "screenshot" in self.__dict__:
            return None
        return self._render_frame(
            max_width=max_width,
            quality=quality,
            include_cursor=False,
            record_event=False,
        )

    def _to_pt(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        return norm_to_logical(
            x_norm,
            y_norm,
            self.logical_width,
            self.logical_height,
            origin_x=self.origin_x,
            origin_y=self.origin_y,
        )

    def move_mouse(self, x_norm: float, y_norm: float) -> None:
        x = validate_norm_coord(x_norm, "x")
        y = validate_norm_coord(y_norm, "y")
        self.cursor_pos = self._to_pt(x, y)
        self.events.append(("move_mouse", {"x": x, "y": y, "pt": self.cursor_pos}))

    def click(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
        clicks: int = 1,
    ) -> None:
        x = validate_norm_coord(x_norm, "x")
        y = validate_norm_coord(y_norm, "y")
        clicks = validate_clicks(clicks)
        self.cursor_pos = self._to_pt(x, y)
        self.events.append(
            ("click", {"x": x, "y": y, "button": button, "clicks": clicks, "pt": self.cursor_pos})
        )

    def mouse_down(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
    ) -> None:
        x = validate_norm_coord(x_norm, "x")
        y = validate_norm_coord(y_norm, "y")
        self.cursor_pos = self._to_pt(x, y)
        self.held_buttons.add(button)
        self.events.append(("mouse_down", {"x": x, "y": y, "button": button}))

    def mouse_up(
        self,
        x_norm: float,
        y_norm: float,
        button: MouseButton = "left",
    ) -> None:
        x = validate_norm_coord(x_norm, "x")
        y = validate_norm_coord(y_norm, "y")
        self.cursor_pos = self._to_pt(x, y)
        self.held_buttons.discard(button)
        self.events.append(("mouse_up", {"x": x, "y": y, "button": button}))

    def drag(
        self,
        start_x_norm: float,
        start_y_norm: float,
        end_x_norm: float,
        end_y_norm: float,
        button: MouseButton = "left",
        on_step: Callable[[], None] | None = None,
        on_after_mouse_down: Callable[[], None] | None = None,
        on_before_mouse_up: Callable[[], None] | None = None,
    ) -> None:
        sx = validate_norm_coord(start_x_norm, "x")
        sy = validate_norm_coord(start_y_norm, "y")
        ex = validate_norm_coord(end_x_norm, "end_x")
        ey = validate_norm_coord(end_y_norm, "end_y")
        if on_step is not None:
            on_step()
        start_pt = self._to_pt(sx, sy)
        self.cursor_pos = start_pt
        self.held_buttons.add(button)
        drag_completed = False
        try:
            if on_after_mouse_down is not None:
                on_after_mouse_down()
            steps = 4
            for step in range(1, steps + 1):
                if on_step is not None:
                    on_step()
                t = step / float(steps)
                self.cursor_pos = self._to_pt(sx + (ex - sx) * t, sy + (ey - sy) * t)
            if on_before_mouse_up is not None:
                on_before_mouse_up()
            drag_completed = True
            self.events.append(("drag", {"start": (sx, sy), "end": (ex, ey), "button": button}))
        finally:
            if not drag_completed:
                # #1: Cancel aborted drag safely: Escape, return to start point, then release.
                self.press_key("escape")
                self.cursor_pos = start_pt
                self.events.append(
                    ("drag_cancelled", {"start": (sx, sy), "button": button, "pt": start_pt})
                )
            self.held_buttons.discard(button)

    def scroll(
        self,
        x_norm: float,
        y_norm: float,
        direction: ScrollDirection,
        magnitude: int = 300,
    ) -> None:
        x = validate_norm_coord(x_norm, "x")
        y = validate_norm_coord(y_norm, "y")
        self.cursor_pos = self._to_pt(x, y)
        self.events.append(
            ("scroll", {"x": x, "y": y, "direction": direction, "magnitude": magnitude})
        )

    def type_text(
        self,
        text: str,
        press_enter: bool = False,
        before_chunk: Callable[[], None] | None = None,
    ) -> None:
        lines = text.split("\n")
        for idx, segment in enumerate(lines):
            for chunk, _ in chunk_utf16_text(segment, max_utf16_units=16):
                if before_chunk is not None:
                    before_chunk()
                self.typed_buffer.append(chunk)
            if idx < len(lines) - 1:
                if before_chunk is not None:
                    before_chunk()
                self.typed_buffer.append("\n")
        if press_enter:
            if before_chunk is not None:
                before_chunk()
            self.typed_buffer.append("\n")
        self.events.append(("type_text", {"text": text, "press_enter": press_enter}))

    def press_key(self, key: str) -> None:
        canonical = canonicalize_key(key)
        self.events.append(("press_key", {"key": canonical}))

    def key_down(self, key: str) -> None:
        canonical = canonicalize_key(key)
        self.held_keys.add(canonical)
        self.events.append(("key_down", {"key": canonical}))

    def key_up(self, key: str) -> None:
        canonical = canonicalize_key(key)
        self.held_keys.discard(canonical)
        self.events.append(("key_up", {"key": canonical}))

    def hotkey(self, keys: Sequence[str]) -> None:
        canonical = [canonicalize_key(k) for k in keys]
        self.events.append(("hotkey", {"keys": canonical}))

    def choose_menu_command(self, path: str) -> None:
        self.events.append(("menu", {"path": path}))

    def open_target(self, target: str) -> None:
        self.events.append(("open", {"target": target}))

    def quit_app(self, name: str) -> None:
        self.events.append(("quit_app", {"name": name}))

    def minimize_app(self, name: str) -> None:
        self.events.append(("minimize_app", {"name": name}))

    def hide_app(self, name: str) -> None:
        self.events.append(("hide_app", {"name": name}))

    def release_all(self) -> None:
        self.held_keys.clear()
        self.held_buttons.clear()
        self.events.append(("release_all", {}))

    def get_cursor_position(self) -> tuple[float, float] | None:
        return self.cursor_pos
