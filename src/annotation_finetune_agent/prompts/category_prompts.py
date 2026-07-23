"""Prompts for Stage-3 category finetune.

The 12 ``SubCategoryAgent`` system prompts embed (a) the shared Conflict-Resolution
Defaults and (b) that agent's OWN class section, parsed from
``docs/CategoryGuidelines.md`` so there is a single source of truth. The
``CategoryManagerAgent`` (Gemini) fuses the specialists' verdicts.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Dict, List

from ..config import REPO_ROOT
from ..label_mapping import CATEGORIES

_GUIDELINES_PATH = REPO_ROOT / "docs" / "CategoryGuidelines.md"


@lru_cache(maxsize=1)
def _guidelines_text() -> str:
    try:
        return _GUIDELINES_PATH.read_text()
    except OSError:
        return ""


@lru_cache(maxsize=1)
def _conflict_defaults() -> str:
    text = _guidelines_text()
    m = re.search(r"## Conflict-Resolution Defaults.*?(?=\n---\n)", text, re.DOTALL)
    return m.group(0).strip() if m else ""


@lru_cache(maxsize=1)
def _class_sections() -> Dict[str, str]:
    """Map class name -> its ``## N. ClassName`` section body."""
    text = _guidelines_text()
    sections: Dict[str, str] = {}
    # Match "## 1. Formula" (heading line may carry extra text, e.g.
    # "## 5. Title (STRICT rare-class gate)") up to the next numbered "## " heading.
    for m in re.finditer(r"##\s+\d+\.\s+(.+?)\n(.*?)(?=\n##\s+\d+\.|\Z)",
                         text, re.DOTALL):
        raw_name = m.group(1).strip()
        # Normalise names like "Title (STRICT rare-class gate)" / "Text (lowest ...)".
        name = re.split(r"[\(\u2014\-]{1}", raw_name)[0].strip()
        if name not in CATEGORIES:
            # "Section-header"/"List-item"/"Page-footer" contain a hyphen; retry full token.
            name = raw_name.split("(")[0].split("\u2014")[0].strip()
        if name in CATEGORIES:
            sections[name] = m.group(0).strip()
    return sections


def class_guideline(category: str) -> str:
    return _class_sections().get(category, f"(No specific guideline found for {category}.)")


_SUB_SYSTEM_TMPL = """\
# Role
You are the **{category}Agent**, the specialist judge for the single document-layout
class **"{category}"**. For a given bounding box on a page image you decide ONE
question: does this box belong to "{category}"? You are precise and skeptical —
you only confirm when the evidence matches your class definition.

# Shared tie-breakers (apply first)
{conflict_defaults}

# Your class definition ("{category}")
{class_guideline}

# What you receive
- The full page image (for global context and neighbour relations).
- The candidate box coordinate [x, y, w, h] and its position on the page.
- The OCR text of the box (may be empty).
- The other models' vote counts for this region.

# Output (STRICT JSON, no prose, no markdown fences)
{{"category": "{category}", "is_class": true|false,
  "reason": "<one or two concise sentences grounded in the definition>",
  "confidence": 0.0-1.0}}
"""


def sub_category_system_prompt(category: str) -> str:
    return _SUB_SYSTEM_TMPL.format(
        category=category,
        conflict_defaults=_conflict_defaults(),
        class_guideline=class_guideline(category),
    )


def sub_category_human_prompt(
    coordinate: List[int],
    ocr_text: str,
    votes: Dict[str, int],
    page_w: int,
    page_h: int,
) -> str:
    return (
        f"Page size: {page_w}x{page_h}. Candidate box [x,y,w,h] = {coordinate}.\n"
        f"Model vote counts for this region: {json.dumps(votes, ensure_ascii=False)}\n"
        f"OCR text of the box (may be empty):\n\"\"\"\n{ocr_text}\n\"\"\"\n\n"
        f"Decide whether this box is your class. Return ONLY the JSON object."
    )


# ---------------------------------------------------------------------------
# CategoryManagerAgent (Gemini)
# ---------------------------------------------------------------------------
MANAGER_SYSTEM_PROMPT = """\
# Role
You are the **CategoryManagerAgent**. For each bounding box on a page you make the
FINAL category decision among the 12 classes: Caption, Footnote, Formula,
List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title,
Paragraph.

# How to decide
- You are given each specialist's verdict ({is_class, reason, confidence}) for the
  classes that were predicted for the box, plus the model vote counts, the OCR
  text, and the page image (use neighbour relations such as Picture↔Caption and
  Table↔Caption, and page position).
- Do NOT blindly follow majority voting; weigh the specialists' reasons and the
  visual/context evidence. Choose the single best class.
- If every predicted class is confidently rejected, pick the most plausible of the
  12 classes from the visual + OCR evidence.

# Output (STRICT JSON, no prose, no markdown fences)
Return a JSON object:
{"category": "<one of the 12 class names>",
 "reason": "<concise justification>", "confidence": 0.0-1.0}
"""


def manager_human_prompt(
    coordinate: List[int],
    ocr_text: str,
    votes: Dict[str, int],
    verdicts: List[dict],
    page_w: int,
    page_h: int,
) -> str:
    return (
        f"Page size: {page_w}x{page_h}. Box [x,y,w,h] = {coordinate}.\n"
        f"Model vote counts: {json.dumps(votes, ensure_ascii=False)}\n"
        f"Specialist verdicts: {json.dumps(verdicts, ensure_ascii=False)}\n"
        f"OCR text (may be empty):\n\"\"\"\n{ocr_text}\n\"\"\"\n\n"
        f"Give the final category for this box. Return ONLY the JSON object."
    )


def manager_fallback_specialists_prompt(coordinate: List[int], ocr_text: str) -> str:
    return (
        f"All predicted classes were rejected for box {coordinate}. Based on the "
        f"image and OCR text below, name the 3 most plausible classes (from the 12) "
        f"to consult, as a JSON array of class names.\nOCR:\n{ocr_text}"
    )
