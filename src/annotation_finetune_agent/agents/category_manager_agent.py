"""CategoryManagerAgent — Stage-3 fusion (Gemini) over specialist verdicts."""
from __future__ import annotations

import asyncio
from typing import Dict, List, Optional

from ..config import PipelineConfig
from ..data_models import (
    BboxSelectionResult,
    CategorizedBox,
    CategoryAssignmentResult,
    PreprocessResult,
    SubCategoryVerdict,
)
from ..image_utils import image_path_to_base64
from ..label_mapping import CATEGORIES, UNKNOWN
from ..llm_factory import build_gemini, multimodal_chat
from ..logging_utils import extract_json, get_logger
from ..prompts.category_prompts import (
    MANAGER_SYSTEM_PROMPT,
    manager_human_prompt,
)
from .category_sub_agents import SubCategoryRegistry

logger = get_logger(__name__)

# Small default consult set when a box has no model votes at all.
_DEFAULT_CONSULT = ["Text", "Paragraph", "Picture", "Table", "Section-header"]


class CategoryManagerAgent:
    def __init__(self, cfg: PipelineConfig, use_llm: bool = True,
                 target_classes: Optional[List[str]] = None):
        self.cfg = cfg
        self.use_llm = use_llm
        self.target_classes = target_classes  # None => all classes
        self._registry = SubCategoryRegistry()
        self._manager = None

    def _consult_set(self, votes: Dict[str, int]) -> List[str]:
        classes = [c for c in votes.keys() if c in CATEGORIES]
        if not classes:
            classes = list(_DEFAULT_CONSULT)
        # Deduplicate while keeping order.
        seen: set[str] = set()
        return [c for c in classes if not (c in seen or seen.add(c))]

    async def run(
        self, selection: BboxSelectionResult, pre: PreprocessResult
    ) -> CategoryAssignmentResult:
        if not selection.boxes:
            return CategoryAssignmentResult(image_name=pre.image_name, boxes=[])

        page_b64, w, h = image_path_to_base64(pre.image_path)

        async def _assign(box) -> CategorizedBox:
            votes = box.pred_categories
            consult = self._consult_set(votes)

            verdicts: List[SubCategoryVerdict] = []
            if self.use_llm:
                verdicts = await asyncio.gather(
                    *[
                        self._registry.get(c).judge(
                            box.coordinate, box.ocr_text, votes, page_b64, w, h
                        )
                        for c in consult
                    ]
                )

            category, reason, conf = await self._fuse(
                box, votes, verdicts, page_b64, w, h
            )
            return CategorizedBox(
                coordinate=box.coordinate,
                category=category,
                ocr_text=box.ocr_text,
                reason=reason,
                confidence=conf,
            )

        boxes = await asyncio.gather(*[_assign(b) for b in selection.boxes])
        return CategoryAssignmentResult(image_name=pre.image_name, boxes=list(boxes))

    async def _fuse(
        self, box, votes: Dict[str, int], verdicts: List[SubCategoryVerdict],
        page_b64: str, w: int, h: int,
    ):
        # Deterministic fallback: highest-confidence accepting specialist, else plurality vote.
        accepted = [v for v in verdicts if v.is_class]
        fallback_cat = UNKNOWN
        fallback_reason = "fallback"
        fallback_conf = 0.0
        if accepted:
            best = max(accepted, key=lambda v: v.confidence)
            fallback_cat, fallback_reason, fallback_conf = best.category, best.reason, best.confidence
        elif votes:
            fallback_cat = max(votes, key=votes.get)
            fallback_reason = "majority vote (no specialist accepted)"
            fallback_conf = 0.3

        if not self.use_llm:
            return self._respect_target(fallback_cat), fallback_reason, fallback_conf

        if self._manager is None:
            self._manager = build_gemini()
        human = manager_human_prompt(
            box.coordinate,
            box.ocr_text,
            votes,
            [v.model_dump() for v in verdicts],
            w,
            h,
        )
        raw = await multimodal_chat(self._manager, MANAGER_SYSTEM_PROMPT, human,
                                    images_b64=[page_b64])
        data = extract_json(raw, expect="object")
        if isinstance(data, dict):
            cat = str(data.get("category", "")).strip()
            if cat in CATEGORIES:
                return (
                    self._respect_target(cat),
                    str(data.get("reason", "")),
                    float(data.get("confidence", 0.0) or 0.0),
                )
        return self._respect_target(fallback_cat), fallback_reason, fallback_conf

    def _respect_target(self, category: str) -> str:
        """When finetuning a subset of classes, non-target results stay as-is;
        scoping/skip decisions are enforced by the workflow, not here."""
        return category
