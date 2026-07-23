"""VisualizationAgent — Stage-5 tool (no LLM).

Reads Stage-3 category results and renders up to ``max_images`` annotated pages
into ``Output/Visualization``. ``vis_object`` ∈ {bbox, category, bbox_cat, ro}.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ..config import CATEGORY_DIR, VIS_DIR, ensure_output_dirs
from ..image_utils import load_image
from ..logging_utils import get_logger
from ..visualization import render_final

logger = get_logger(__name__)


class VisualizationAgent:
    def __init__(self, png_dir: Path, category_dir: Path = CATEGORY_DIR,
                 out_dir: Path = VIS_DIR):
        self.png_dir = Path(png_dir)
        self.category_dir = Path(category_dir)
        self.out_dir = Path(out_dir)

    def _load_boxes(self, result_path: Path) -> Tuple[List[Sequence[float]], List[str]]:
        data = json.loads(result_path.read_text())
        boxes: List[Sequence[float]] = []
        labels: List[str] = []
        # Stored as {"[x,y,w,h]": {"category":..., "ocr_text":...}}
        for key, meta in data.items():
            coord = json.loads(key)
            boxes.append([float(v) for v in coord])
            labels.append(str(meta.get("category", "")))
        return boxes, labels

    def _find_image(self, stem: str) -> Optional[Path]:
        for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
            p = self.png_dir / f"{stem}{ext}"
            if p.exists():
                return p
        return None

    def run(self, max_images: int = 10, vis_object: str = "bbox_cat") -> List[Path]:
        ensure_output_dirs()
        result_files = sorted(self.category_dir.glob("*_bbox_with_category_ocr.json"))
        if max_images and max_images > 0:
            result_files = result_files[:max_images]

        written: List[Path] = []
        for rf in result_files:
            stem = rf.name.replace("_bbox_with_category_ocr.json", "")
            img_path = self._find_image(stem)
            if img_path is None:
                logger.warning("No source image for %s; skipping.", stem)
                continue
            try:
                boxes, labels = self._load_boxes(rf)
                img = load_image(img_path)
                rendered = render_final(img, boxes, labels, vis_object=vis_object)
                out = self.out_dir / f"{stem}_{vis_object}.png"
                rendered.save(out)
                written.append(out)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Visualization failed for %s: %s", stem, exc)
        logger.info("VisualizationAgent wrote %d image(s) to %s", len(written), self.out_dir)
        return written
