"""Privacy masks: black rectangles given in 1280x720 space, scaled to any image.

Same rules as `auto_play/src/privacy.rs`: the region is rounded outward so no
pixel of a masked area survives scaling.
"""

import tomllib
from pathlib import Path

from PIL import Image, ImageDraw

ABS_W, ABS_H = 1280, 720


def check_rect(rect) -> list[int]:
    """Validates `[x, y, w, h]` in 1280x720 space."""
    try:
        x, y, w, h = (int(v) for v in rect)
    except (TypeError, ValueError):
        raise ValueError(f"mask rect must be [x, y, w, h], got {rect!r}") from None
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > ABS_W or y + h > ABS_H:
        raise ValueError(f"mask rect {rect} outside 1280x720")
    return [x, y, w, h]


def load_masks(path: Path) -> list[list[int]]:
    """Rectangles from `spec/privacy_masks.toml` (`[[mask]] rect = [x, y, w, h]`)."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [check_rect(m["rect"]) for m in data.get("mask", [])]


def apply_masks(img: Image.Image, rects: list[list[int]]) -> Image.Image:
    """Blackens every rectangle in place and returns the image."""
    iw, ih = img.size
    draw = ImageDraw.Draw(img)
    for x, y, w, h in rects:
        x0, y0 = x * iw // ABS_W, y * ih // ABS_H
        x1 = -(-(x + w) * iw // ABS_W)  # ceil
        y1 = -(-(y + h) * ih // ABS_H)
        if x1 > x0 and y1 > y0:
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(0, 0, 0))
    return img
