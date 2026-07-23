"""Pydantic data models exchanged between agents (strict JSON contracts)."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

# Source identifiers for the four upstream models.
SOURCE_SOTA_DINO = "SOTA_DINO"
SOURCE_OLD_DINO = "Old_DINO"
SOURCE_PADDLE_V2 = "PaddleLayoutV2"
SOURCE_PADDLE_V3 = "PaddleLayoutV3"

ALL_SOURCES = [SOURCE_SOTA_DINO, SOURCE_OLD_DINO, SOURCE_PADDLE_V2, SOURCE_PADDLE_V3]


class PredBox(BaseModel):
    """A single normalized prediction box from one model."""

    coordinate: List[float] = Field(..., description="[x, y, w, h] top-left format")
    label: str = Field(..., description="DINO 12-class label name")
    source: str = Field(..., description="one of ALL_SOURCES")
    text: str = Field("", description="optional upstream OCR text for this box")


class PreprocessResult(BaseModel):
    """Stage-1 output for a single image."""

    image_name: str
    image_path: str
    width: int
    height: int
    # source -> list of normalized boxes
    predictions: Dict[str, List[PredBox]] = Field(default_factory=dict)

    def all_boxes(self) -> List[PredBox]:
        out: List[PredBox] = []
        for boxes in self.predictions.values():
            out.extend(boxes)
        return out

    def available_sources(self) -> List[str]:
        return [s for s, v in self.predictions.items() if v]

    def predicted_labels(self) -> set[str]:
        return {b.label for b in self.all_boxes()}


class SelectedBox(BaseModel):
    """A box chosen by the BboxManagerAgent (Stage-2 unit)."""

    coordinate: List[int]
    pred_categories: Dict[str, int] = Field(
        default_factory=dict,
        description="category_name -> #models that labelled this region as that class",
    )
    ocr_text: str = ""


class BboxSelectionResult(BaseModel):
    """Stage-2 output for a single image."""

    image_name: str
    boxes: List[SelectedBox] = Field(default_factory=list)


class CategorizedBox(BaseModel):
    """A box with its final category (Stage-3 unit)."""

    coordinate: List[int]
    category: str
    ocr_text: str = ""
    reason: str = ""
    confidence: float = 0.0


class CategoryAssignmentResult(BaseModel):
    """Stage-3 output for a single image."""

    image_name: str
    boxes: List[CategorizedBox] = Field(default_factory=list)


class SubCategoryVerdict(BaseModel):
    """Return contract for a single SubCategoryAgent."""

    category: str
    is_class: bool
    reason: str = ""
    confidence: float = 0.0


class BboxProposal(BaseModel):
    """Return contract for a bbox sub-React-agent's 'card play'."""

    play: bool = Field(True, description="False = the agent passes (no more useful cards)")
    coordinate: Optional[List[float]] = None
    label: str = ""
    reason: str = ""
    confidence: float = 0.0


class DoubleConfirmVerdict(BaseModel):
    """Return contract for the DoubleConfirmAgent."""

    ok: bool = True
    bbox_issue_indices: List[int] = Field(default_factory=list)
    category_issue_indices: List[int] = Field(default_factory=list)
    notes: str = ""
