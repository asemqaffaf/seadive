"""Seadive's own pointer on screen: the arrow of its icon, diving to where Seadive acts, with its status and a Stop button.

It stands in for the command bar while Seadive works; clicking the status opens the bar again.

Screenshots leave it out, so the model never sees it. The arrow lets clicks through. The label does
not, so it is always placed beside the points Seadive is about to use, never over them.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Sequence
from typing import Any

from hai.desktop.brand import ABYSS, ARROW, BUBBLES, BUOY, DEEP, FOAM, LAGOON

Point = tuple[float, float]
Rect = tuple[float, float, float, float]  # x, y, width, height; y grows downward

ARROW_SIZE = 76.0
ARROW_SCALE = 1.15
LABEL_HEIGHT = 34.0
LABEL_GAP = 20.0
EDGE = 8.0
GLIDE_SEC = 0.22
# The spinner ticks instead of animating smoothly: redrawing the screen at full rate takes the
# graphics chip away from a local model and made each of its steps about 3 seconds slower.
TICK_SEC = 1 / 6


def label_position(points: Sequence[Point], size: tuple[float, float], screen: Rect) -> Point:
    """Top-left corner for the label next to the last point, covering none of `points`."""
    x, y = points[-1]
    width, height = size
    left, top, screen_w, screen_h = screen
    spots = [
        (px, py)
        for py in (y + LABEL_GAP, y - LABEL_GAP - height)
        for px in (x + LABEL_GAP, x - LABEL_GAP - width)
    ]
    # Corners always fit; the last one is used only if every point crowds the other spots.
    spots += [(left + screen_w - width - EDGE, top + 2 * height), (left + EDGE, top + screen_h - 4 * height)]

    def _fits(spot: Point) -> bool:
        inside = left + EDGE <= spot[0] <= left + screen_w - width - EDGE and (
            top + EDGE <= spot[1] <= top + screen_h - height - EDGE
        )
        covers = any(
            spot[0] - EDGE <= px <= spot[0] + width + EDGE and spot[1] - EDGE <= py <= spot[1] + height + EDGE
            for px, py in points
        )
        return inside and not covers

    return next((spot for spot in spots if _fits(spot)), spots[-1])


class PointerOverlay:
    """Shows and moves the pointer. Safe to call from any thread; does nothing outside macOS."""

    def __init__(
        self,
        on_stop: Callable[[], Any],
        on_open: Callable[[], Any] = lambda: None,
        *,
        visible_to_capture: bool = False,
    ) -> None:
        self._on_stop = on_stop
        self._on_open = on_open
        self._visible_to_capture = visible_to_capture
        self._ui: dict[str, Any] | None = None
        self._last: Point | None = None

    def show(self, text: str, points: Sequence[Point] = ()) -> None:
        """Show `text`, moving to the last of `points` (global, top-left origin) if there are any.

        Returns once the label is out of the way when `points` are given, so Seadive can act there right after.
        Status-only updates (no points) are dispatched asynchronously so they never stall the worker.
        """
        pts = list(points)
        self._on_main(lambda: self._show(text, pts), wait=bool(pts))

    def hide(self) -> None:
        self._on_main(self._hide, wait=False)

    @staticmethod
    def _on_main(fn: Callable[[], None], *, wait: bool = True) -> None:
        if sys.platform != "darwin":
            return
        try:
            import Foundation  # type: ignore[import-not-found]
            from PyObjCTools import AppHelper  # type: ignore[import-not-found]
        except ImportError:
            return
        done = threading.Event() if wait else None

        def _run() -> None:
            try:
                fn()
            except Exception as exc:
                print(f"[Seadive] pointer overlay: {exc}", file=sys.stderr)
            finally:
                if done is not None:
                    done.set()

        if Foundation.NSThread.isMainThread():
            _run()
        else:
            AppHelper.callAfter(_run)
            if done is not None:
                done.wait(0.5)

    # Everything below runs on the main thread.

    def _hide(self) -> None:
        self._last = None
        if self._ui is not None:
            self._ui["spin"](False)
            self._ui["arrow"].orderOut_(None)
            self._ui["label"].orderOut_(None)

    def _show(self, text: str, points: list[Point]) -> None:
        import AppKit  # type: ignore[import-not-found]

        if self._ui is None:
            self._ui = _build_ui(self._stop, self._open, self._visible_to_capture)
        ui = self._ui
        # AppKit's y grows upward from the bottom of the first screen.
        flip = AppKit.NSScreen.screens()[0].frame().size.height
        first = self._last is None
        if points:
            self._last = points[-1]
        elif self._last is None:
            mouse = AppKit.NSEvent.mouseLocation()
            self._last = (float(mouse.x), float(flip - mouse.y))
        x, y = self._last

        width = ui["set_text"](text)
        screen = _screen_around(self._last, flip)
        lx, ly = label_position(points or [self._last], (width, LABEL_HEIGHT), screen)
        label_frame = AppKit.NSMakeRect(lx, flip - ly - LABEL_HEIGHT, width, LABEL_HEIGHT)
        arrow_frame = AppKit.NSMakeRect(x - ARROW_SIZE / 2, flip - y - ARROW_SIZE / 2, ARROW_SIZE, ARROW_SIZE)

        # The label jumps, because it must be clear of the target before Seadive acts there.
        ui["label"].setFrame_display_(label_frame, True)
        if first:
            ui["arrow"].setFrame_display_(arrow_frame, True)
        else:
            AppKit.NSAnimationContext.beginGrouping()
            AppKit.NSAnimationContext.currentContext().setDuration_(GLIDE_SEC)
            ui["arrow"].animator().setFrame_display_(arrow_frame, True)
            AppKit.NSAnimationContext.endGrouping()
        ui["spin"](True)
        ui["arrow"].orderFrontRegardless()
        ui["label"].orderFrontRegardless()

    def _stop(self) -> None:
        if self._ui is not None:
            self._ui["set_text"]("Stopping…")
        threading.Thread(target=self._on_stop, name="hai-pointer-stop", daemon=True).start()

    def _open(self) -> None:
        threading.Thread(target=self._on_open, name="hai-pointer-open", daemon=True).start()


def _screen_around(point: Point, flip: float) -> Rect:
    import AppKit  # type: ignore[import-not-found]

    rects = [
        (f.origin.x, flip - f.origin.y - f.size.height, f.size.width, f.size.height)
        for f in (screen.visibleFrame() for screen in AppKit.NSScreen.screens())
    ]
    full = [
        (f.origin.x, flip - f.origin.y - f.size.height, f.size.width, f.size.height)
        for f in (screen.frame() for screen in AppKit.NSScreen.screens())
    ]
    for (x, y, w, h), visible in zip(full, rects, strict=True):
        if x <= point[0] <= x + w and y <= point[1] <= y + h:
            return visible
    return rects[0]


_classes: dict[str, Any] = {}


def _view_classes() -> dict[str, Any]:
    """AppKit classes that work on the first click while another app is in front (created once)."""
    if "stop" not in _classes:
        import AppKit  # type: ignore[import-not-found]

        class HAIPointerStopButton(AppKit.NSButton):  # type: ignore[misc]
            def acceptsFirstMouse_(self, _event: Any) -> bool:  # noqa: N802 (Objective-C selector)
                return True

            def stopRun_(self, _sender: Any) -> None:  # noqa: N802 (Objective-C selector)
                _classes["on_stop"]()

        class HAIPointerLabelView(AppKit.NSView):  # type: ignore[misc]
            def acceptsFirstMouse_(self, _event: Any) -> bool:  # noqa: N802 (Objective-C selector)
                return True

            def mouseDown_(self, _event: Any) -> None:  # noqa: N802 (Objective-C selector)
                _classes["on_open"]()

        class HAIPointerTicker(AppKit.NSObject):  # type: ignore[misc]
            def tick_(self, _timer: Any) -> None:  # noqa: N802 (Objective-C selector)
                _classes["on_tick"]()

        _classes["stop"] = HAIPointerStopButton
        _classes["label"] = HAIPointerLabelView
        _classes["ticker"] = HAIPointerTicker.alloc().init()
    return _classes


def _build_ui(
    on_stop: Callable[[], None], on_open: Callable[[], None], visible_to_capture: bool
) -> dict[str, Any]:
    import AppKit  # type: ignore[import-not-found]
    import Quartz  # type: ignore[import-not-found]

    def _color(r: int, g: int, b: int, a: float = 1.0) -> Any:
        return AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(r / 255, g / 255, b / 255, a)

    def _panel(width: float, height: float) -> Any:
        panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(0, 0, width, height),
            # Non-activating: pressing Stop must not take focus from the app Seadive is using.
            AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        panel.setReleasedWhenClosed_(False)
        panel.setHidesOnDeactivate_(False)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        panel.setSharingType_(
            AppKit.NSWindowSharingReadOnly if visible_to_capture else AppKit.NSWindowSharingNone
        )
        panel.contentView().setWantsLayer_(True)
        return panel

    def _circle(x: float, y: float, radius: float) -> Any:
        return Quartz.CGPathCreateWithEllipseInRect(
            Quartz.CGRectMake(x - radius, y - radius, 2 * radius, 2 * radius), None
        )

    def _shape(path: Any, fill: Any, line: Any = None, width: float = 0.0) -> Any:
        layer = Quartz.CAShapeLayer.layer()
        layer.setPath_(path)
        layer.setFillColor_(fill.CGColor() if fill is not None else None)
        layer.setStrokeColor_(line.CGColor() if line is not None else None)
        layer.setLineWidth_(width)
        layer.setLineJoin_(Quartz.kCALineJoinRound)
        return layer

    # Arrow, as in the icon: it dives down to the right. Its tip is the center of the window.
    arrow = _panel(ARROW_SIZE, ARROW_SIZE)
    arrow.setIgnoresMouseEvents_(True)
    arrow.setHasShadow_(False)
    root = arrow.contentView().layer()
    center = ARROW_SIZE / 2
    # The ripple where it meets the water.
    root.addSublayer_(_shape(_circle(center, center, 15), _color(*LAGOON, 0.22), _color(*LAGOON, 0.9), 1.5))

    path = Quartz.CGPathCreateMutable()
    for index, (dx, dy) in enumerate(ARROW):
        step = Quartz.CGPathMoveToPoint if index == 0 else Quartz.CGPathAddLineToPoint
        step(path, None, center - dx * ARROW_SCALE, center + dy * ARROW_SCALE)
    Quartz.CGPathCloseSubpath(path)
    # A light edge and a shadow, so the arrow stands out on light and dark windows.
    edge = _shape(path, _color(*FOAM), _color(*FOAM), 6.5)
    edge.setShadowColor_(_color(*ABYSS).CGColor())
    edge.setShadowOpacity_(0.45)
    edge.setShadowRadius_(3.5)
    edge.setShadowOffset_(Quartz.CGSizeMake(0, -2))
    root.addSublayer_(edge)
    root.addSublayer_(_shape(path, _color(*BUOY), _color(*BUOY), 3.0))
    for dx, dy, radius in BUBBLES:  # Bigger than in the icon: they are tiny here.
        spot = _circle(center - dx * ARROW_SCALE - 1.5, center + dy * ARROW_SCALE + 1.5, radius + 1.1)
        root.addSublayer_(_shape(spot, _color(*LAGOON), _color(*FOAM), 1.0))

    # Label: spinner, status text, Stop.
    label = _panel(200, LABEL_HEIGHT)
    label.setHasShadow_(True)
    classes = _view_classes()
    label.setContentView_(classes["label"].alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 200, LABEL_HEIGHT)))
    label.contentView().setWantsLayer_(True)
    label.contentView().setToolTip_("Open Seadive")
    view = label.contentView()
    sea = Quartz.CAGradientLayer.layer()
    sea.setFrame_(view.bounds())
    sea.setAutoresizingMask_(Quartz.kCALayerWidthSizable | Quartz.kCALayerHeightSizable)
    sea.setColors_([_color(*DEEP, 0.98).CGColor(), _color(*ABYSS, 0.98).CGColor()])
    sea.setStartPoint_(Quartz.CGPointMake(0.5, 1.0))
    sea.setEndPoint_(Quartz.CGPointMake(0.5, 0.0))
    sea.setCornerRadius_(LABEL_HEIGHT / 2)
    view.layer().addSublayer_(sea)
    view.layer().setCornerRadius_(LABEL_HEIGHT / 2)
    view.layer().setBorderWidth_(1.0)
    view.layer().setBorderColor_(_color(*LAGOON, 0.7).CGColor())

    spinner = Quartz.CAShapeLayer.layer()
    spinner.setFrame_(Quartz.CGRectMake(12, LABEL_HEIGHT / 2 - 7, 14, 14))
    spinner.setPath_(Quartz.CGPathCreateWithEllipseInRect(Quartz.CGRectMake(1, 1, 12, 12), None))
    spinner.setFillColor_(None)
    spinner.setStrokeColor_(_color(*BUOY).CGColor())
    spinner.setLineWidth_(2.0)
    spinner.setLineCap_(Quartz.kCALineCapRound)
    spinner.setStrokeEnd_(0.7)
    view.layer().addSublayer_(spinner)

    text = AppKit.NSTextField.labelWithString_("")
    text.setFont_(AppKit.NSFont.systemFontOfSize_weight_(13, AppKit.NSFontWeightMedium))
    text.setTextColor_(_color(*FOAM))
    view.addSubview_(text)

    stop = classes["stop"].alloc().initWithFrame_(AppKit.NSMakeRect(0, 5, 52, 24))
    _classes["on_stop"], _classes["on_open"] = on_stop, on_open
    stop.setBordered_(False)
    stop.setWantsLayer_(True)
    stop.layer().setBackgroundColor_(_color(224, 62, 56).CGColor())
    stop.layer().setCornerRadius_(12.0)
    stop.setAttributedTitle_(
        AppKit.NSAttributedString.alloc().initWithString_attributes_(
            "Stop",
            {
                AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(
                    12, AppKit.NSFontWeightSemibold
                ),
                AppKit.NSForegroundColorAttributeName: AppKit.NSColor.whiteColor(),
            },
        )
    )
    stop.setTarget_(stop)
    stop.setAction_("stopRun:")
    view.addSubview_(stop)

    def _set_text(value: str) -> float:
        text.setStringValue_(value)
        text.sizeToFit()
        size = text.frame().size
        text.setFrameOrigin_(AppKit.NSMakePoint(33, (LABEL_HEIGHT - size.height) / 2))
        stop.setFrameOrigin_(AppKit.NSMakePoint(33 + size.width + 10, 5))
        return float(33 + size.width + 10 + 52 + 5)

    turn = {"steps": 0, "timer": None}

    def _tick() -> None:
        turn["steps"] += 1
        Quartz.CATransaction.begin()
        Quartz.CATransaction.setDisableActions_(True)
        spinner.setAffineTransform_(Quartz.CGAffineTransformMakeRotation(-turn["steps"] * 6.28319 / 8))
        Quartz.CATransaction.commit()

    _classes["on_tick"] = _tick

    def _spin(on: bool) -> None:
        if on and turn["timer"] is None:
            turn["timer"] = (
                AppKit.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                    TICK_SEC, classes["ticker"], "tick:", None, True
                )
            )
        elif not on and turn["timer"] is not None:
            turn["timer"].invalidate()
            turn["timer"] = None

    return {"arrow": arrow, "label": label, "set_text": _set_text, "stop": stop, "spin": _spin}
