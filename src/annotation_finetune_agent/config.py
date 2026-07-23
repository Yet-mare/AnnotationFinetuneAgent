"""Runtime configuration loaded from the environment / ``.env``.

Two LLM providers are used:
  * **GPT-5.4** (Azure OpenAI *v1* endpoint) for all sub-business agents.
  * **Gemini** for the Manager agents' final decisions and DoubleConfirm.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

# Repository root = three levels up from this file
# (.../src/annotation_finetune_agent/config.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[2]

# Load .env once, from the repo root.
load_dotenv(REPO_ROOT / ".env")


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip().strip('"').strip("'")


# ---------------------------------------------------------------------------
# Output directory layout
# ---------------------------------------------------------------------------
OUTPUT_ROOT = REPO_ROOT / "Output"
PREPROCESS_DIR = OUTPUT_ROOT / "PreprocessOutput"
BBOX_DIR = OUTPUT_ROOT / "BboxSelectionResults"
CATEGORY_DIR = OUTPUT_ROOT / "CategoryAssignmentResults"
DOUBLE_CONFIRM_DIR = OUTPUT_ROOT / "DoubleConfirmResults"
VIS_DIR = OUTPUT_ROOT / "Visualizations"
LOG_DIR = OUTPUT_ROOT / "Log"
FINAL_LOG = LOG_DIR / "FinalDoubleCheckLog.txt"


def ensure_output_dirs() -> None:
    for d in (
        PREPROCESS_DIR,
        BBOX_DIR,
        CATEGORY_DIR,
        DOUBLE_CONFIRM_DIR,
        VIS_DIR,
        LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------
@dataclass
class GPT54Settings:
    """GPT-5.4 via the Azure OpenAI *v1* compatibility endpoint."""

    endpoint: str = field(default_factory=lambda: _get("GPT5.4_ENDPOINT"))
    model_name: str = field(default_factory=lambda: _get("GPT5.4_MODEL_NAME", "gpt-5.4-pro"))
    deployment_name: str = field(default_factory=lambda: _get("GPT5.4_DEPLOYMENT_NAME", "gpt-5.4-pro"))
    api_key: str = field(default_factory=lambda: _get("GPT5.4_API_KEY"))


@dataclass
class GeminiSettings:
    api_key: str = field(default_factory=lambda: _get("GEMINI_API_KEY"))
    model_name: str = field(default_factory=lambda: _get("GEMINI_MODEL_NAME", "gemini-2.5-pro"))


@dataclass
class RuntimeSettings:
    request_timeout: float = field(default_factory=lambda: float(_get("LLM_REQUEST_TIMEOUT", "120")))
    max_retries: int = field(default_factory=lambda: int(_get("LLM_MAX_RETRIES", "3")))
    max_concurrency: int = field(default_factory=lambda: int(_get("AGENT_MAX_CONCURRENCY", "4")))


# ---------------------------------------------------------------------------
# Per-run pipeline configuration
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    """Everything a single batch run needs, assembled from CLI arguments."""

    png_dir: str
    sota_dino_json: Optional[str] = None
    old_dino_json: Optional[str] = None
    paddle_v2_dir: Optional[str] = None
    paddle_v3_dir: Optional[str] = None

    # Finetune scoping. None => finetune all categories on every box.
    to_be_finetuned_category_list: Optional[List[str]] = None

    # Bbox card-play controls.
    overlap_threshold: float = 0.3          # max inter/min-area ratio between boxes
    cluster_iou: float = 0.5                # IoU to group competing candidates
    max_rounds: int = 3                     # max card-play rounds
    ocr_text_confidence: float = 0.9        # threshold to run OCR on a box

    # Batch controls.
    max_images: Optional[int] = None        # cap number of images processed
    only_preprocess: bool = False           # run Stage 1 only

    # Cost weights (Stage 2 acceptance test).
    overlap_weight: float = 1.0
    coverage_weight: float = 2.0


# Singleton-ish accessors (cheap to build).
GPT54 = GPT54Settings()
GEMINI = GeminiSettings()
RUNTIME = RuntimeSettings()
