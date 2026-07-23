"""Command-line entry point for the AnnotationFinetuneAgent pipeline.

Examples
--------
Stage-1 only (standalone preprocessing):
    python -m annotation_finetune_agent.main \
        --png_dir /path/PNG \
        --sota_dino_json /path/sota.json --old_dino_json /path/old.json \
        --paddle_v2_dir /path/pv2 --paddle_v3_dir /path/pv3 \
        --OnlyPreprocessAgent True

Full pipeline (all 4 stages + visualization):
    python -m annotation_finetune_agent.main \
        --png_dir /path/PNG --sota_dino_json ... --old_dino_json ... \
        --paddle_v2_dir ... --paddle_v3_dir ... \
        --to_be_finetuned_category_list Table Formula \
        --overlap_threshold 0.3 --max_rounds 3 --max_images 50 --vis_object bbox_cat

Visualization only (re-render existing Stage-3 results):
    python -m annotation_finetune_agent.main --png_dir /path/PNG \
        --only_visualize --max_images 10 --vis_object ro
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import List, Optional

from .config import PipelineConfig, ensure_output_dirs
from .label_mapping import CATEGORIES
from .logging_utils import get_logger

logger = get_logger("annotation_finetune_agent")


def _str2bool(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y", "t"}


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="annotation_finetune_agent",
        description="Multi-agent document-layout annotation finetuning pipeline.",
    )
    p.add_argument("--png_dir", required=True, help="Directory of page PNG images.")
    p.add_argument("--sota_dino_json", default=None, help="SOTA DINO COCO predictions json.")
    p.add_argument("--old_dino_json", default=None, help="Old DINO COCO predictions json.")
    p.add_argument("--paddle_v2_dir", default=None, help="PaddleLayoutV2 per-image json dir.")
    p.add_argument("--paddle_v3_dir", default=None, help="PaddleLayoutV3 per-image json dir.")

    p.add_argument(
        "--OnlyPreprocessAgent", type=_str2bool, default=False,
        help="Run Stage-1 only and save to Output/PreprocessOutput.",
    )
    p.add_argument(
        "--to_be_finetuned_category_list", nargs="*", default=None,
        help="Subset of the 12 classes to finetune; omit for all classes.",
    )

    p.add_argument("--overlap_threshold", type=float, default=0.3)
    p.add_argument("--cluster_iou", type=float, default=0.5)
    p.add_argument("--max_rounds", type=int, default=3)
    p.add_argument("--ocr_text_confidence", type=float, default=0.9)
    p.add_argument("--max_images", type=int, default=None)

    # Visualization (Stage 5)
    p.add_argument("--only_visualize", action="store_true", help="Only run Stage-5 visualization.")
    p.add_argument("--visualize", type=_str2bool, default=True,
                   help="Run Stage-5 visualization after the pipeline (default True).")
    p.add_argument("--vis_max_images", type=int, default=10, help="Max images to visualize.")
    p.add_argument("--vis_object", default="bbox_cat",
                   choices=["bbox", "category", "bbox_cat", "ro"])

    # Testing / offline
    p.add_argument("--no_llm", action="store_true",
                   help="Deterministic mode: skip all LLM calls (geometry-only).")
    return p.parse_args(argv)


def _validate_categories(cats: Optional[List[str]]) -> Optional[List[str]]:
    if not cats:
        return None
    invalid = [c for c in cats if c not in CATEGORIES]
    if invalid:
        raise SystemExit(
            f"Invalid --to_be_finetuned_category_list values {invalid}. "
            f"Valid classes: {CATEGORIES}"
        )
    return cats


def _build_config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        png_dir=args.png_dir,
        sota_dino_json=args.sota_dino_json,
        old_dino_json=args.old_dino_json,
        paddle_v2_dir=args.paddle_v2_dir,
        paddle_v3_dir=args.paddle_v3_dir,
        to_be_finetuned_category_list=_validate_categories(args.to_be_finetuned_category_list),
        overlap_threshold=args.overlap_threshold,
        cluster_iou=args.cluster_iou,
        max_rounds=args.max_rounds,
        ocr_text_confidence=args.ocr_text_confidence,
        max_images=args.max_images,
        only_preprocess=args.OnlyPreprocessAgent,
    )


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    ensure_output_dirs()

    # Import here so `--help` and Stage-1-only paths don't require LLM deps.
    from .agents.visualization_agent import VisualizationAgent
    from .agents.workflow import AgentManager

    # Stage-5 only.
    if args.only_visualize:
        VisualizationAgent(Path(args.png_dir)).run(
            max_images=args.vis_max_images, vis_object=args.vis_object
        )
        return

    cfg = _build_config(args)
    manager = AgentManager(cfg, use_llm=not args.no_llm)

    # Stage-1 only.
    if args.OnlyPreprocessAgent:
        manager.run_preprocess_only()
        return

    # Full pipeline.
    asyncio.run(manager.run())

    # Stage-5.
    if args.visualize:
        VisualizationAgent(Path(args.png_dir)).run(
            max_images=args.vis_max_images, vis_object=args.vis_object
        )


if __name__ == "__main__":
    main()
