"""Stage 1 · PreprocessAgent (tools only — NO LLM).

Responsibilities
----------------
1. Load the page image and expose it as base64.
2. Load whichever of the 4 model predictions exist for the image (skip missing).
3. Normalize every source into the canonical ``PredBox``:
   * PaddleLayout coordinates ``[x1,y1,x2,y2]`` -> ``[x, y, w, h]`` (DINO format).
   * PaddleLayout labels -> DINO 12-class labels (``label_mapping``); drop
     ``inline_formula``.
4. Optionally run standalone (``--OnlyPreprocessAgent``) and persist the
   normalized result so Stage 2 can resume without re-running.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from ..config import PREPROCESS_DIR, PipelineConfig
from ..data_models import (
    ALL_SOURCES,
    PredBox,
    PreprocessResult,
    SOURCE_OLD_DINO,
    SOURCE_PADDLE_V2,
    SOURCE_PADDLE_V3,
    SOURCE_SOTA_DINO,
)
from ..image_utils import image_path_to_base64
from ..label_mapping import ID2NAME, map_paddle_label
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _load_coco_index(coco_json_path: str) -> Dict[str, List[dict]]:
    """Load a COCO-format prediction file into ``{file_name: [annotations]}``.

    These files can be very large; they are loaded once and cached by the store.
    """
    with open(coco_json_path, "r") as f:
        data = json.load(f)
    id_to_name = {img["id"]: img["file_name"] for img in data.get("images", [])}
    by_img: Dict[int, List[dict]] = {}
    for ann in data.get("annotations", []):
        by_img.setdefault(ann["image_id"], []).append(ann)
    result: Dict[str, List[dict]] = {}
    for img_id, name in id_to_name.items():
        result[name] = by_img.get(img_id, [])
    logger.info("Loaded COCO %s: %d images", os.path.basename(coco_json_path), len(result))
    return result


def _load_paddle(json_path: str) -> List[dict]:
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        return data.get("boxes", [])
    except (json.JSONDecodeError, KeyError, TypeError, FileNotFoundError) as exc:
        logger.warning("Failed to load Paddle pred %s: %s", json_path, exc)
        return []


class PredictionStore:
    """Loads and caches all four prediction sources for fast per-image access."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._sota: Optional[Dict[str, List[dict]]] = None
        self._old: Optional[Dict[str, List[dict]]] = None

    # --- lazily-loaded COCO indices ---
    @property
    def sota(self) -> Dict[str, List[dict]]:
        if self._sota is None:
            self._sota = _load_coco_index(self.cfg.sota_dino_json) if self.cfg.sota_dino_json else {}
        return self._sota

    @property
    def old(self) -> Dict[str, List[dict]]:
        if self._old is None:
            self._old = _load_coco_index(self.cfg.old_dino_json) if self.cfg.old_dino_json else {}
        return self._old

    def list_images(self) -> List[str]:
        """All PNG basenames present in the image directory."""
        png_dir = Path(self.cfg.png_dir)
        if not png_dir.is_dir():
            return []
        return sorted(p.name for p in png_dir.iterdir() if p.suffix.lower() == ".png")

    # --- per-source normalized boxes ---
    def _coco_boxes(self, anns: List[dict], source: str) -> List[PredBox]:
        out: List[PredBox] = []
        for ann in anns:
            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            label = ID2NAME.get(ann.get("category_id"), None)
            if label is None:
                continue
            out.append(PredBox(
                coordinate=[float(v) for v in bbox],
                label=label,
                source=source,
                text=str(ann.get("text", "") or ""),
            ))
        return out

    def _paddle_boxes(self, boxes: List[dict], source: str) -> List[PredBox]:
        out: List[PredBox] = []
        for box in boxes:
            raw_label = box.get("label", "")
            label = map_paddle_label(raw_label)
            if label is None:  # dropped (e.g. inline_formula)
                continue
            coord = box.get("coordinate")
            if not coord or len(coord) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in coord]
            out.append(PredBox(
                coordinate=[x1, y1, x2 - x1, y2 - y1],  # -> [x, y, w, h]
                label=label,
                source=source,
                text=str(box.get("text", "") or ""),
            ))
        return out

    def _paddle_for(self, image_name: str, pdir: Optional[str], source: str) -> List[PredBox]:
        if not pdir:
            return []
        stem = os.path.splitext(image_name)[0]
        path = os.path.join(pdir, f"{stem}.json")
        if not os.path.exists(path):
            return []
        return self._paddle_boxes(_load_paddle(path), source)


class PreprocessAgent:
    """Stage-1 entry point."""

    def __init__(self, cfg: PipelineConfig, store: Optional[PredictionStore] = None):
        self.cfg = cfg
        self.store = store or PredictionStore(cfg)

    def process(self, image_name: str) -> Optional[PreprocessResult]:
        img_path = os.path.join(self.cfg.png_dir, image_name)
        if not os.path.exists(img_path):
            logger.warning("Image not found: %s", img_path)
            return None

        try:
            _, width, height = image_path_to_base64(img_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read image %s: %s", img_path, exc)
            return None

        predictions: Dict[str, List[PredBox]] = {}
        sota = self.store._coco_boxes(self.store.sota.get(image_name, []), SOURCE_SOTA_DINO)
        old = self.store._coco_boxes(self.store.old.get(image_name, []), SOURCE_OLD_DINO)
        pv2 = self.store._paddle_for(image_name, self.cfg.paddle_v2_dir, SOURCE_PADDLE_V2)
        pv3 = self.store._paddle_for(image_name, self.cfg.paddle_v3_dir, SOURCE_PADDLE_V3)
        for src, boxes in zip(ALL_SOURCES, (sota, old, pv2, pv3)):
            if boxes:
                predictions[src] = boxes

        if not predictions:
            logger.info("No predictions for %s — skipping.", image_name)
            return None

        return PreprocessResult(
            image_name=image_name,
            image_path=img_path,
            width=width,
            height=height,
            predictions=predictions,
        )

    def save(self, result: PreprocessResult) -> Path:
        """Persist normalized result (image kept as a path ref, not base64)."""
        PREPROCESS_DIR.mkdir(parents=True, exist_ok=True)
        stem = os.path.splitext(result.image_name)[0]
        out_path = PREPROCESS_DIR / f"{stem}.json"
        with open(out_path, "w") as f:
            f.write(result.model_dump_json(indent=2))
        return out_path

    @staticmethod
    def load(image_name: str) -> Optional[PreprocessResult]:
        stem = os.path.splitext(image_name)[0]
        path = PREPROCESS_DIR / f"{stem}.json"
        if not path.exists():
            return None
        return PreprocessResult.model_validate_json(path.read_text())
