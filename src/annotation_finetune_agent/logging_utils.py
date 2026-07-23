"""Shared logging + defensive JSON parsing for LLM responses."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

_CONFIGURED = False


def get_logger(name: str = "annotation_finetune_agent") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        # Quiet noisy HTTP libraries.
        for noisy in ("httpx", "httpcore", "google_genai", "openai", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        _CONFIGURED = True
    return logging.getLogger(name)


def _strip_code_fences(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def extract_json(text: str, expect: str = "auto") -> Optional[Any]:
    """Best-effort extraction of a JSON object/array from an LLM response.

    ``expect`` is one of ``{"auto", "object", "array"}``. Returns ``None`` if no
    valid JSON can be recovered.
    """
    if text is None:
        return None
    clean = _strip_code_fences(text)

    # Direct parse first.
    try:
        return json.loads(clean)
    except (json.JSONDecodeError, TypeError):
        pass

    # Bracket / brace slice fallback.
    patterns = []
    if expect in ("auto", "array"):
        patterns.append(r"\[.*\]")
    if expect in ("auto", "object"):
        patterns.append(r"\{.*\}")
    for pat in patterns:
        m = re.search(pat, clean, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                continue
    return None
