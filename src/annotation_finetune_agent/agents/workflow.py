"""AgentManager — the top-level orchestrator.

Design
------
* ``ImagePipelineWorkflow`` is a LlamaIndex ``Workflow`` that drives ONE image
  through the four active stages using typed events:
  ``StartEvent -> PreprocessDoneEvent -> BboxDoneEvent -> CategoryDoneEvent -> StopEvent``.
* ``AgentManager`` builds the agent singletons once, discovers the batch of
  images, applies finetune-scoping skip logic, and runs the per-image workflow
  with bounded concurrency, persisting each stage's output.

Every stage is fault-isolated: any exception is logged and turns into a graceful
skip so one bad page never blocks the batch.
"""
from __future__ import annotations

import asyncio
from typing import List, Optional

from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)

from ..config import PipelineConfig, RUNTIME, ensure_output_dirs
from ..data_models import (
    BboxSelectionResult,
    CategoryAssignmentResult,
    PreprocessResult,
)
from ..logging_utils import get_logger
from .bbox_manager_agent import BboxManagerAgent
from .category_manager_agent import CategoryManagerAgent
from .double_confirm_agent import DoubleConfirmAgent
from .preprocess_agent import PreprocessAgent, PredictionStore
from .results_io import (
    append_double_confirm_log,
    save_bbox_selection,
    save_category_assignment,
    save_double_confirm,
)

logger = get_logger(__name__)


# --------------------------------------------------------------------------- events
class PreprocessDoneEvent(Event):
    pre: PreprocessResult


class BboxDoneEvent(Event):
    pre: PreprocessResult
    selection: BboxSelectionResult


class CategoryDoneEvent(Event):
    pre: PreprocessResult
    assignment: CategoryAssignmentResult


# --------------------------------------------------------------------------- workflow
class ImagePipelineWorkflow(Workflow):
    """Per-image Stage-2 -> Stage-4 pipeline (Stage-1 is done up front)."""

    def __init__(
        self,
        bbox_manager: BboxManagerAgent,
        category_manager: CategoryManagerAgent,
        double_confirm: DoubleConfirmAgent,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._bbox_manager = bbox_manager
        self._category_manager = category_manager
        self._double_confirm = double_confirm

    @step
    async def start(self, ev: StartEvent) -> PreprocessDoneEvent:
        pre: PreprocessResult = ev.pre  # type: ignore[attr-defined]
        return PreprocessDoneEvent(pre=pre)

    @step
    async def bbox_stage(self, ev: PreprocessDoneEvent) -> BboxDoneEvent:
        selection = await self._bbox_manager.run(ev.pre)
        save_bbox_selection(selection)
        return BboxDoneEvent(pre=ev.pre, selection=selection)

    @step
    async def category_stage(self, ev: BboxDoneEvent) -> CategoryDoneEvent:
        assignment = await self._category_manager.run(ev.selection, ev.pre)
        save_category_assignment(assignment)
        return CategoryDoneEvent(pre=ev.pre, assignment=assignment)

    @step
    async def double_confirm_stage(self, ev: CategoryDoneEvent) -> StopEvent:
        final, changed, time_cost = await self._double_confirm.run(ev.assignment, ev.pre)
        if changed:
            save_double_confirm(final)
            # The canonical Stage-3 output is refreshed with the corrected result.
            save_category_assignment(final)
        append_double_confirm_log(ev.pre.image_name, time_cost)
        return StopEvent(result={"image_name": ev.pre.image_name, "changed": changed})


# --------------------------------------------------------------------------- manager
class AgentManager:
    def __init__(self, cfg: PipelineConfig, use_llm: bool = True):
        self.cfg = cfg
        self.use_llm = use_llm
        ensure_output_dirs()

        self.store = PredictionStore(cfg)
        self.preprocess = PreprocessAgent(cfg, self.store)
        self.bbox_manager = BboxManagerAgent(cfg, use_llm=use_llm)
        self.category_manager = CategoryManagerAgent(
            cfg, use_llm=use_llm, target_classes=cfg.to_be_finetuned_category_list
        )
        self.double_confirm = DoubleConfirmAgent(
            cfg, self.bbox_manager, self.category_manager, use_llm=use_llm
        )

    # --------------------------------------------------- Stage-1 batch (standalone)
    def run_preprocess_only(self) -> int:
        images = self._image_list()
        count = 0
        for name in images:
            try:
                pre = self.preprocess.process(name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Preprocess failed for %s: %s", name, exc)
                continue
            if pre is None:
                continue
            self.preprocess.save(pre)
            count += 1
        logger.info("PreprocessAgent (standalone) wrote %d result(s).", count)
        return count

    # --------------------------------------------------- full pipeline
    async def run(self) -> List[dict]:
        images = self._image_list()
        sem = asyncio.Semaphore(max(1, RUNTIME.max_concurrency))
        results: List[dict] = []

        async def _one(name: str) -> Optional[dict]:
            async with sem:
                return await self._process_image(name)

        gathered = await asyncio.gather(*[_one(n) for n in images], return_exceptions=True)
        for name, r in zip(images, gathered):
            if isinstance(r, Exception):
                logger.warning("Image %s failed: %s", name, r)
            elif r is not None:
                results.append(r)
        logger.info("Pipeline finished: %d image(s) processed.", len(results))
        return results

    async def _process_image(self, name: str) -> Optional[dict]:
        # Stage 1
        try:
            pre = self.preprocess.process(name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Preprocess failed for %s: %s", name, exc)
            return None
        if pre is None:
            return None
        self.preprocess.save(pre)

        # Finetune scoping: skip images that don't contain any target class.
        if not self._should_process(pre):
            logger.info("Skipping %s (no target finetune class predicted).", name)
            return None

        wf = ImagePipelineWorkflow(
            self.bbox_manager,
            self.category_manager,
            self.double_confirm,
            timeout=RUNTIME.request_timeout * 6,
            verbose=False,
        )
        try:
            result = await wf.run(pre=pre)
            return result if isinstance(result, dict) else {"image_name": name}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Workflow failed for %s: %s", name, exc)
            return None

    # --------------------------------------------------- helpers
    def _should_process(self, pre: PreprocessResult) -> bool:
        targets = self.cfg.to_be_finetuned_category_list
        if not targets:
            return True  # None/empty => finetune all classes on every image
        return bool(set(targets) & pre.predicted_labels())

    def _image_list(self) -> List[str]:
        images = self.store.list_images()
        if self.cfg.max_images and self.cfg.max_images > 0:
            images = images[: self.cfg.max_images]
        return images
