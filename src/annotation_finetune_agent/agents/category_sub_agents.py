"""The 12 Stage-3 SubCategoryAgents (GPT-5.4), one specialist per class."""
from __future__ import annotations

from typing import Dict, List

from ..data_models import SubCategoryVerdict
from ..label_mapping import CATEGORIES
from ..llm_factory import build_gpt54, multimodal_chat
from ..logging_utils import extract_json, get_logger
from ..prompts.category_prompts import (
    sub_category_human_prompt,
    sub_category_system_prompt,
)

logger = get_logger(__name__)


class SubCategoryAgent:
    """Binary specialist judge for exactly one of the 12 classes."""

    def __init__(self, category: str):
        assert category in CATEGORIES, category
        self.category = category
        self._system = sub_category_system_prompt(category)
        self._llm = None

    async def judge(
        self,
        coordinate: List[int],
        ocr_text: str,
        votes: Dict[str, int],
        page_b64: str,
        page_w: int,
        page_h: int,
    ) -> SubCategoryVerdict:
        if self._llm is None:
            self._llm = build_gpt54()
        human = sub_category_human_prompt(coordinate, ocr_text, votes, page_w, page_h)
        raw = await multimodal_chat(self._llm, self._system, human, images_b64=[page_b64])
        data = extract_json(raw, expect="object")
        if isinstance(data, dict):
            try:
                verdict = SubCategoryVerdict(**{**data, "category": self.category})
                return verdict
            except Exception as exc:  # noqa: BLE001
                logger.info("[%sAgent] invalid verdict (%s).", self.category, exc)
        # Fault-tolerant abstention.
        return SubCategoryVerdict(
            category=self.category, is_class=False, reason="no/invalid response", confidence=0.0
        )


class SubCategoryRegistry:
    """Lazily builds and caches all 12 specialists."""

    def __init__(self):
        self._agents: Dict[str, SubCategoryAgent] = {}

    def get(self, category: str) -> SubCategoryAgent:
        if category not in self._agents:
            self._agents[category] = SubCategoryAgent(category)
        return self._agents[category]
