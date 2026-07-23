"""Bounding-box visualization (PIL-based).

* ``draw_boxes_incremental`` — draws committed boxes in RED onto an in-memory
  page, used by the IncrementalVisualizationAgent during the Stage-2 card game.
* ``render_final`` — renders Stage-3 results with per-category colors, optional
  labels and reading-order numbers, used by the VisualizationAgent.

Ported in spirit from ``tools/visualize_gtx5k_not_correct.py`` but kept
dependency-light (no matplotlib) for thread-safety and speed.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from .label_mapping import CATEGORIES

RED = (255, 0, 0)

# A stable, readable color per category.
_PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120),
]
CATEGORY_COLORS: Dict[str, Tuple[int, int, int]] = {
    name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(CATEGORIES)
}


def _font(size: int = 14):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def draw_boxes_incremental(
    img: Image.Image,
    boxes: Sequence[Sequence[float]],
    color: Tuple[int, int, int] = RED,
    width: int = 3,
) -> Image.Image:
    """Return a copy of ``img`` with ``boxes`` ([x,y,w,h]) drawn as outlines."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    for b in boxes:
        x, y, w, h = b
        draw.rectangle([x, y, x + w, y + h], outline=color, width=width)
    return out


def render_final(
    img: Image.Image,
    boxes: List[Sequence[float]],
    labels: List[str] | None = None,
    vis_object: str = "bbox_cat",
) -> Image.Image:
    """Render final annotations.

    ``vis_object`` ∈ {"bbox", "category", "bbox_cat", "ro"}:
      * bbox      — boxes only (red)
      * category  — boxes colored by class + label text
      * bbox_cat  — boxes colored by class + label text (default)
      * ro        — bbox + category + reading-order index numbers
    """
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = _font(14)
    labels = labels or [""] * len(boxes)

    for idx, (b, lbl) in enumerate(zip(boxes, labels)):
        x, y, w, h = b
        if vis_object == "bbox":
            color = RED
        else:
            color = CATEGORY_COLORS.get(lbl, RED)
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)

        tag_parts = []
        if vis_object in ("category", "bbox_cat", "ro") and lbl:
            tag_parts.append(lbl)
        if vis_object == "ro":
            tag_parts.insert(0, f"#{idx}")
        if tag_parts:
            tag = " ".join(tag_parts)
            ty = max(0, y - 16)
            # text background for readability
            tb = draw.textbbox((x, ty), tag, font=font)
            draw.rectangle(tb, fill=color)
            draw.text((x, ty), tag, fill=(255, 255, 255), font=font)

    return out
