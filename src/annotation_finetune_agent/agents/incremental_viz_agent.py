"""IncrementalVisualizationAgent — a lightweight TOOL agent (no LLM).

Keeps an in-memory copy of the page and, as the bbox players commit boxes,
draws each newly-committed box in RED so subsequent players (and the referee)
reason with full visual context. Returns the updated base64 image.
"""
from __future__ import annotations

from typing import List, Sequence

from PIL import Image

from ..image_utils import pil_to_base64
from ..visualization import RED, draw_boxes_incremental


class IncrementalVisualizationAgent:
    """Stateful red-box overlay over a single page."""

    def __init__(self, base_image: Image.Image):
        self._base = base_image.copy()
        self._committed: List[Sequence[float]] = []
        self._current = base_image.copy()

    @property
    def committed(self) -> List[Sequence[float]]:
        return list(self._committed)

    def add_box(self, box: Sequence[float]) -> str:
        """Commit one box, redraw, and return the updated base64 image."""
        self._committed.append(list(box))
        self._current = draw_boxes_incremental(self._base, self._committed, color=RED)
        return self.current_base64()

    def render_with(self, extra_boxes: Sequence[Sequence[float]]) -> str:
        """Return base64 of committed boxes PLUS some hypothetical extra boxes."""
        img = draw_boxes_incremental(self._base, list(self._committed) + list(extra_boxes), color=RED)
        return pil_to_base64(img)

    def current_base64(self) -> str:
        return pil_to_base64(self._current)

    def reset(self) -> None:
        self._committed = []
        self._current = self._base.copy()
