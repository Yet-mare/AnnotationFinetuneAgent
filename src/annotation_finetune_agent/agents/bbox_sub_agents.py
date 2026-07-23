"""Stage-2 bbox player sub-agents (GPT-5.4).

Each player owns ONE model's boxes (its "hand") and, given the current
incrementally-visualised page + already-committed boxes, proposes the single best
next box to add. These are the SOTA_DINO / Old_DINO / PaddleLayoutV2 /
PaddleLayoutV3 React agents.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ..data_models import BboxProposal, PredBox
from ..llm_factory import build_gpt54, multimodal_chat
from ..logging_utils import extract_json, get_logger
from ..prompts.bbox_prompts import (
    MODEL_DISPLAY,
    player_human_prompt,
    player_system_prompt,
)

logger = get_logger(__name__)


class BboxPlayerAgent:
    """A single-model bbox advocate."""

    def __init__(self, source: str, hand: List[PredBox]):
        self.source = source
        self.name = f"{MODEL_DISPLAY.get(source, source).replace(' ', '')}_React_Agent"
        self.hand = hand
        self._system = player_system_prompt(self.name, source)
        self._llm = None
        self._played: set[str] = set()  # coordinate keys already played

    @staticmethod
    def _key(coord: List[float]) -> str:
        return ",".join(str(int(round(c))) for c in coord)

    def remaining(self) -> List[dict]:
        return [
            {"coordinate": b.coordinate, "label": b.label}
            for b in self.hand
            if self._key(b.coordinate) not in self._played
        ]

    def has_cards(self) -> bool:
        return len(self.remaining()) > 0

    async def propose(
        self,
        committed: List[dict],
        viz_b64: str,
        round_idx: int,
        overlap_threshold: float,
    ) -> Optional[BboxProposal]:
        """Ask the player for its best next box. Returns ``None`` on pass/error."""
        remaining = self.remaining()
        if not remaining:
            return None

        if self._llm is None:
            self._llm = build_gpt54()
        human = player_human_prompt(remaining, committed, overlap_threshold, round_idx)
        raw = await multimodal_chat(self._llm, self._system, human, images_b64=[viz_b64])
        data = extract_json(raw, expect="object")
        if not isinstance(data, dict):
            logger.info("[%s] non-JSON / empty response — treating as pass.", self.name)
            return None
        try:
            proposal = BboxProposal(**data)
        except Exception as exc:  # noqa: BLE001
            logger.info("[%s] invalid proposal (%s) — pass.", self.name, exc)
            return None

        if not proposal.play or not proposal.coordinate:
            return None

        # The manager tracks which player produced the proposal.
        return proposal

    def mark_played(self, coord: List[float]) -> None:
        self._played.add(self._key(coord))
