"""DoubleConfirmAgent — Stage-4 final review (Gemini).

Reviews the Stage-3 annotation. If it finds geometry problems it re-routes to the
BboxManagerAgent (which re-runs Stage-2 then Stage-3); if it finds only category
problems it re-routes to the CategoryManagerAgent. The (possibly corrected) result
is returned together with a ``changed`` flag and the elapsed time.
"""
from __future__ import annotations

import time
from typing import Tuple

from ..config import PipelineConfig
from ..data_models import (
    CategoryAssignmentResult,
    DoubleConfirmVerdict,
    PreprocessResult,
)
from ..image_utils import image_path_to_base64
from ..llm_factory import build_gemini, multimodal_chat
from ..logging_utils import extract_json, get_logger
from ..prompts.ocr_double_confirm_prompts import (
    DOUBLE_CONFIRM_SYSTEM_PROMPT,
    double_confirm_human_prompt,
)
from .bbox_manager_agent import BboxManagerAgent
from .category_manager_agent import CategoryManagerAgent

logger = get_logger(__name__)


class DoubleConfirmAgent:
    def __init__(
        self,
        cfg: PipelineConfig,
        bbox_manager: BboxManagerAgent,
        category_manager: CategoryManagerAgent,
        use_llm: bool = True,
    ):
        self.cfg = cfg
        self._bbox_manager = bbox_manager
        self._category_manager = category_manager
        self.use_llm = use_llm
        self._llm = None

    async def run(
        self, assignment: CategoryAssignmentResult, pre: PreprocessResult
    ) -> Tuple[CategoryAssignmentResult, bool, float]:
        start = time.time()
        if not self.use_llm or not assignment.boxes:
            return assignment, False, time.time() - start

        if self._llm is None:
            self._llm = build_gemini()
        page_b64, _w, _h = image_path_to_base64(pre.image_path)
        indexed = [
            {"index": i, "coordinate": b.coordinate, "category": b.category}
            for i, b in enumerate(assignment.boxes)
        ]
        raw = await multimodal_chat(
            self._llm,
            DOUBLE_CONFIRM_SYSTEM_PROMPT,
            double_confirm_human_prompt(indexed),
            images_b64=[page_b64],
        )
        data = extract_json(raw, expect="object")
        verdict = DoubleConfirmVerdict()
        if isinstance(data, dict):
            try:
                verdict = DoubleConfirmVerdict(**data)
            except Exception as exc:  # noqa: BLE001
                logger.info("[DoubleConfirm] invalid verdict (%s).", exc)

        if verdict.ok or (not verdict.bbox_issue_indices and not verdict.category_issue_indices):
            return assignment, False, time.time() - start

        updated = assignment
        if verdict.bbox_issue_indices:
            # Geometry problem -> re-run Stage-2 then Stage-3.
            new_selection = await self._bbox_manager.run(pre)
            updated = await self._category_manager.run(new_selection, pre)
        elif verdict.category_issue_indices:
            # Category-only problem -> re-run Stage-3 over the existing selection.
            from ..data_models import BboxSelectionResult, SelectedBox

            selection = BboxSelectionResult(
                image_name=pre.image_name,
                boxes=[
                    SelectedBox(coordinate=b.coordinate, pred_categories={}, ocr_text=b.ocr_text)
                    for b in assignment.boxes
                ],
            )
            updated = await self._category_manager.run(selection, pre)

        changed = self._differs(assignment, updated)
        return updated, changed, time.time() - start

    @staticmethod
    def _differs(a: CategoryAssignmentResult, b: CategoryAssignmentResult) -> bool:
        if len(a.boxes) != len(b.boxes):
            return True
        a_set = {(tuple(x.coordinate), x.category) for x in a.boxes}
        b_set = {(tuple(x.coordinate), x.category) for x in b.boxes}
        return a_set != b_set
