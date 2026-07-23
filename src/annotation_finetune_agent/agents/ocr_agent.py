"""OcrAgent (GPT-5.4) — transcribes the text of a cropped region.

``ocr_text`` is auxiliary metadata (accuracy is not strictly required by the
pipeline), so this agent is intentionally simple and fully fault-tolerant.
"""
from __future__ import annotations

from PIL import Image

from ..image_utils import pil_to_base64
from ..llm_factory import build_gpt54, multimodal_chat
from ..logging_utils import extract_json, get_logger
from ..prompts.ocr_double_confirm_prompts import OCR_HUMAN_PROMPT, OCR_SYSTEM_PROMPT

logger = get_logger(__name__)


class OcrAgent:
    def __init__(self):
        self._llm = None

    async def read(self, crop: Image.Image) -> str:
        if self._llm is None:
            self._llm = build_gpt54()
        b64 = pil_to_base64(crop)
        raw = await multimodal_chat(
            self._llm,
            OCR_SYSTEM_PROMPT,
            OCR_HUMAN_PROMPT,
            images_b64=[b64],
        )
        data = extract_json(raw, expect="object")
        if isinstance(data, dict) and "ocr_text" in data:
            return str(data["ocr_text"])
        # Fall back to the raw text if the model didn't wrap it in JSON.
        return raw.strip()
