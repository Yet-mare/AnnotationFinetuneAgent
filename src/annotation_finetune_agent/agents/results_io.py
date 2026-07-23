"""JSON persistence for Stage-2/3/4 results, in the exact required formats."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

from ..config import BBOX_DIR, CATEGORY_DIR, DOUBLE_CONFIRM_DIR, FINAL_LOG, LOG_DIR
from ..data_models import (
    BboxSelectionResult,
    CategoryAssignmentResult,
)
from ..geometry import bbox_key


def _stem(image_name: str) -> str:
    return os.path.splitext(image_name)[0]


def save_bbox_selection(result: BboxSelectionResult) -> Path:
    """``{ "[x,y,w,h]": {"pred_categories": {...}, "ocr_text": "..."} }``"""
    BBOX_DIR.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, dict] = {}
    for box in result.boxes:
        payload[bbox_key(box.coordinate)] = {
            "pred_categories": box.pred_categories,
            "ocr_text": box.ocr_text,
        }
    out = BBOX_DIR / f"{_stem(result.image_name)}_bbox.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return out


def _assignment_payload(result: CategoryAssignmentResult) -> Dict[str, dict]:
    payload: Dict[str, dict] = {}
    for box in result.boxes:
        payload[bbox_key(box.coordinate)] = {
            "category": box.category,
            "ocr_text": box.ocr_text,
        }
    return payload


def save_category_assignment(result: CategoryAssignmentResult) -> Path:
    """``{ "[x,y,w,h]": {"category": "...", "ocr_text": "..."} }``"""
    CATEGORY_DIR.mkdir(parents=True, exist_ok=True)
    out = CATEGORY_DIR / f"{_stem(result.image_name)}_bbox_with_category_ocr.json"
    out.write_text(json.dumps(_assignment_payload(result), ensure_ascii=False, indent=2))
    return out


def save_double_confirm(result: CategoryAssignmentResult) -> Path:
    """Only called when DoubleConfirm actually changed the annotation."""
    DOUBLE_CONFIRM_DIR.mkdir(parents=True, exist_ok=True)
    out = DOUBLE_CONFIRM_DIR / f"{_stem(result.image_name)}_double_check.json"
    out.write_text(json.dumps(_assignment_payload(result), ensure_ascii=False, indent=2))
    return out


def append_double_confirm_log(image_name: str, time_cost: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(FINAL_LOG, "a") as f:
        f.write(f"{image_name}, {time_cost:.3f}\n")
