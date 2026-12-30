"""The look of Seadive: a cursor that dives. The icon, the pointer on screen and the page share its shape and colors."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFilter

RGB = tuple[int, int, int]

FOAM: RGB = (232, 246, 243)
LAGOON: RGB = (38, 166, 172)
DEEP: RGB = (7, 78, 98)
ABYSS: RGB = (4, 27, 40)
BUOY: RGB = (255, 122, 47)  # The pointer: the one warm color, so it stands out on any window.

# The pointer: its tip, a wing, the notch, the other wing. y grows downward.
ARROW = ((0.0, 0.0), (27.0, 10.0), (15.0, 15.0), (10.0, 27.0))
# What it leaves behind: x, y and radius, measured from the tip like the arrow.
BUBBLES = tuple((x / 14.2, y / 14.2, r / 14.2) for x, y, r in ((324, 292, 22), (384, 232, 13), (270, 358, 12)))


def _mix(a: RGB, b: RGB, share: float) -> RGB:
    return tuple(round(x + (y - x) * share) for x, y in zip(a, b, strict=True))  # type: ignore[return-value]


def _water(size: int) -> Image.Image:
    """Light at the surface, dark below."""
    column = Image.new("RGB", (1, size))
    for y in range(size):
        depth = y / (size - 1)
        column.putpixel((0, y), _mix(LAGOON, DEEP, depth / 0.55) if depth < 0.55 else _mix(DEEP, ABYSS, (depth - 0.55) / 0.45))
    return column.resize((size, size))


def _squircle(size: int) -> Image.Image:
    """The shape of icons on macOS, with the margin that they have."""
    mask, half, reach = Image.new("L", (size, size)), size / 2, size * 0.402
    points = []
    for step in range(720):
        x, y = math.cos(step * math.pi / 360), math.sin(step * math.pi / 360)
        stretch = (abs(x) ** 5 + abs(y) ** 5) ** -0.2
        points.append((half + x * stretch * reach, half + y * stretch * reach))
    ImageDraw.Draw(mask).polygon(points, fill=255)
    return mask


def _rounded(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], radius: float, color: tuple[int, ...]) -> None:
    """A polygon with round corners, `radius` bigger on every side."""
    draw.polygon(points, fill=color)
    for (ax, ay), (bx, by) in zip(points, [*points[1:], points[0]], strict=True):
        length = math.hypot(bx - ax, by - ay)
        nx, ny = (by - ay) / length * radius, (ax - bx) / length * radius
        draw.polygon([(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)], fill=color)
        draw.ellipse([ax - radius, ay - radius, ax + radius, ay + radius], fill=color)


def app_icon(size: int = 1024) -> Image.Image:
    big = size * 2  # Drawn larger, for smooth edges.
    unit = big / 1024
    art = _water(big).convert("RGBA")
    draw = ImageDraw.Draw(art)
    # The air above the surface, with one long wave.
    wave = [(x, (330 + 20 * math.sin(x / big * 2 * math.pi * 1.15 + 0.5)) * unit) for x in range(0, big + 1, 4)]
    draw.polygon([(0, 0), *wave, (big, 0)], fill=(*FOAM, 255))
    # The arrow points down to the right: its tip leads, and bubbles stay behind.
    scale, tip = 14.2 * unit, (722 * unit, 762 * unit)
    for dx, dy, radius in BUBBLES:
        x, y, r = tip[0] - dx * scale, tip[1] - dy * scale, radius * scale
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(*FOAM, 235))
    arrow = [(tip[0] - x * scale, tip[1] - y * scale) for x, y in ARROW]
    shade = Image.new("RGBA", art.size)
    ImageDraw.Draw(shade).polygon([(x, y + 16 * unit) for x, y in arrow], fill=(*ABYSS, 130))
    art.alpha_composite(shade.filter(ImageFilter.GaussianBlur(18 * unit)))
    draw = ImageDraw.Draw(art)
    _rounded(draw, arrow, 20 * unit, (*BUOY, 255))
    icon = Image.new("RGBA", art.size)
    icon.paste(art, mask=_squircle(big))
    return icon.resize((size, size), Image.Resampling.LANCZOS)
