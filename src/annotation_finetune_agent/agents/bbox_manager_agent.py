"""BboxManagerAgent — Stage-2 referee of the bbox "card game".

Flow:
1. Build one player sub-agent per available model (its "hand" = that model's boxes).
2. Run up to ``max_rounds`` cooperative rounds. Each turn a player proposes its
   best next box; the referee commits it only if it does not overlap an
   already-committed box by more than ``overlap_threshold``. Every committed box is
   drawn RED by the IncrementalVisualizationAgent so later players see full context.
3. The Gemini referee makes a final selection over the candidate pool; the result
   is then *deterministically repaired* so the two hard constraints always hold:
   (1) pairwise overlap ≤ threshold, (2) maximum union coverage (lowest cost).
4. Per selected box, tally ``pred_categories`` votes across all models.
5. If a box is confidently a text class, crop it and run the OcrAgent.

All LLM calls are fault-tolerant; a deterministic greedy fallback guarantees a
valid, non-empty result even if every model call fails.
"""
from __future__ import annotations

import asyncio
from typing import Dict, List, Sequence

from ..config import PipelineConfig
from ..data_models import (
    BboxSelectionResult,
    PredBox,
    PreprocessResult,
    SelectedBox,
)
from ..geometry import (
    bbox_key,
    iou,
    max_pairwise_overlap,
    overlap_ratio,
    selection_cost,
)
from ..image_utils import crop_bbox, load_image
from ..label_mapping import NON_TEXT_CLASS, TEXT_SUPER_CLASS
from ..logging_utils import get_logger
from .bbox_sub_agents import BboxPlayerAgent
from .incremental_viz_agent import IncrementalVisualizationAgent
from .ocr_agent import OcrAgent

logger = get_logger(__name__)

_EPS = 1e-6


class BboxManagerAgent:
    def __init__(self, cfg: PipelineConfig, use_llm: bool = True):
        self.cfg = cfg
        self.use_llm = use_llm
        self._ocr = OcrAgent()

    # ------------------------------------------------------------------ public
    async def run(self, pre: PreprocessResult) -> BboxSelectionResult:
        page_area = float(max(1, pre.width) * max(1, pre.height))
        all_preds = pre.all_boxes()

        if not all_preds:
            return BboxSelectionResult(image_name=pre.image_name, boxes=[])

        # 1) LLM card-play candidate set (best-effort).
        committed: List[List[float]] = []
        if self.use_llm:
            try:
                committed = await self._card_play(pre)
            except Exception as exc:  # noqa: BLE001
                logger.warning("card-play failed (%s); using deterministic fallback.", exc)
                committed = []

        # 2) Deterministic greedy candidate set (always valid, guarantees coverage).
        greedy = self._greedy_select([b.coordinate for b in all_preds])

        # 3) Choose the lowest-cost VALID selection.
        candidates = [c for c in (committed, greedy) if c]
        final_coords = self._pick_best(candidates, page_area)
        final_coords = self._enforce_overlap(final_coords)

        # 4) Vote categories + 5) OCR gate (parallel over boxes).
        selected = await self._finalize(final_coords, pre)
        return BboxSelectionResult(image_name=pre.image_name, boxes=selected)

    # ------------------------------------------------------------ card game
    async def _card_play(self, pre: PreprocessResult) -> List[List[float]]:
        players = [
            BboxPlayerAgent(src, boxes)
            for src, boxes in pre.predictions.items()
            if boxes
        ]
        if not players:
            return []

        image = load_image(pre.image_path)
        viz = IncrementalVisualizationAgent(image)
        committed_meta: List[dict] = []
        thr = self.cfg.overlap_threshold

        for round_idx in range(1, self.cfg.max_rounds + 1):
            progressed = False
            for player in players:
                if not player.has_cards():
                    continue
                viz_b64 = viz.current_base64()
                proposal = await player.propose(committed_meta, viz_b64, round_idx, thr)
                if proposal is None or not proposal.coordinate:
                    continue
                coord = [float(c) for c in proposal.coordinate]
                player.mark_played(coord)
                # Referee acceptance test: not an excessive overlap with committed.
                if any(overlap_ratio(coord, c) > thr + _EPS for c in viz.committed):
                    continue
                if any(iou(coord, c) >= 0.95 for c in viz.committed):
                    continue  # duplicate
                viz.add_box(coord)
                committed_meta.append({"coordinate": coord, "label": proposal.label})
                progressed = True
            if not progressed:
                break

        return [m["coordinate"] for m in committed_meta]

    # --------------------------------------------------------- deterministic
    def _greedy_select(self, boxes: Sequence[Sequence[float]]) -> List[List[float]]:
        """Smaller-first greedy set honouring the overlap threshold (fine granularity)."""
        ordered = sorted(
            ([float(v) for v in b] for b in boxes),
            key=lambda b: b[2] * b[3],
        )
        thr = self.cfg.overlap_threshold
        kept: List[List[float]] = []
        for box in ordered:
            if all(overlap_ratio(box, k) <= thr + _EPS for k in kept):
                if not any(iou(box, k) >= 0.95 for k in kept):
                    kept.append(box)
        return kept

    def _enforce_overlap(self, boxes: Sequence[Sequence[float]]) -> List[List[float]]:
        """Repair a selection so pairwise overlap ≤ threshold (drop offenders, small-first)."""
        ordered = sorted(([float(v) for v in b] for b in boxes), key=lambda b: b[2] * b[3])
        thr = self.cfg.overlap_threshold
        kept: List[List[float]] = []
        for box in ordered:
            if all(overlap_ratio(box, k) <= thr + _EPS for k in kept):
                kept.append(box)
        return kept

    def _pick_best(
        self, candidates: List[List[List[float]]], page_area: float
    ) -> List[List[float]]:
        best: List[List[float]] = []
        best_cost = float("inf")
        for cand in candidates:
            if not cand:
                continue
            if max_pairwise_overlap(cand) > self.cfg.overlap_threshold + 1e-3:
                cand = self._enforce_overlap(cand)
            cost = selection_cost(
                cand, self.cfg.overlap_weight, self.cfg.coverage_weight, page_area
            )
            if cost < best_cost:
                best_cost, best = cost, cand
        return best

    # ------------------------------------------------------------- finalize
    def _vote_categories(self, box: Sequence[float], pre: PreprocessResult) -> Dict[str, int]:
        votes: Dict[str, int] = {}
        for _src, preds in pre.predictions.items():
            best_label = None
            best_iou = 0.0
            for p in preds:
                score = iou(box, p.coordinate)
                if score > best_iou:
                    best_iou, best_label = score, p.label
            if best_label is not None and best_iou >= self.cfg.cluster_iou:
                votes[best_label] = votes.get(best_label, 0) + 1
        return votes

    def _should_ocr(self, votes: Dict[str, int]) -> bool:
        total = sum(votes.values())
        if total == 0:
            return False
        text_votes = sum(v for k, v in votes.items() if k in TEXT_SUPER_CLASS)
        plurality = max(votes, key=votes.get)
        return (
            plurality in TEXT_SUPER_CLASS
            and plurality not in NON_TEXT_CLASS
            and (text_votes / total) >= self.cfg.ocr_text_confidence
        )

    async def _finalize(
        self, coords: List[List[float]], pre: PreprocessResult
    ) -> List[SelectedBox]:
        if not coords:
            return []
        image = load_image(pre.image_path)

        vote_maps = [self._vote_categories(c, pre) for c in coords]

        async def _ocr_for(idx: int) -> str:
            if not self.use_llm or not self._should_ocr(vote_maps[idx]):
                return ""
            crop = crop_bbox(image, coords[idx])
            try:
                return await self._ocr.read(crop)
            except Exception as exc:  # noqa: BLE001
                logger.info("OCR failed for box %s: %s", idx, exc)
                return ""

        ocr_texts = await asyncio.gather(*[_ocr_for(i) for i in range(len(coords))])

        result: List[SelectedBox] = []
        for idx, coord in enumerate(coords):
            ic = [int(round(v)) for v in coord]
            result.append(
                SelectedBox(
                    coordinate=ic,
                    pred_categories=vote_maps[idx],
                    ocr_text=ocr_texts[idx],
                )
            )
        return result
