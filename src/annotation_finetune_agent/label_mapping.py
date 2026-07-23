"""Label spaces and cross-model label mapping.

Ported from ``Other40k_LLM_Labeling.py`` so the four upstream models are unified
into the DocLayNet 12-class DINO label space.
"""
from __future__ import annotations

# DocLayNet / DINO 12-class label space (category_id -> name).
ID2NAME = {
    1: "Caption",
    2: "Footnote",
    3: "Formula",
    4: "List-item",
    5: "Page-footer",
    6: "Page-header",
    7: "Picture",
    8: "Section-header",
    9: "Table",
    10: "Text",
    11: "Title",
    12: "Paragraph",
}
NAME2ID = {name: cid for cid, name in ID2NAME.items()}

# The 12 canonical category names (order matches ID2NAME).
CATEGORIES = list(ID2NAME.values())

# Internal sentinel for false detections that must be discarded.
UNKNOWN = "Unknown"
VALID_LABELS = CATEGORIES + [UNKNOWN]

# Categories whose content is directly readable text -> OCR is worthwhile.
TEXT_SUPER_CLASS = {
    "Paragraph",
    "Page-footer",
    "Page-header",
    "Section-header",
    "List-item",
    "Footnote",
    "Caption",
    "Title",
    "Text",
}
# Categories that must NOT go through plain-text OCR.
NON_TEXT_CLASS = {"Table", "Formula", "Picture"}

# PaddleLayout (V2/V3) label -> DINO 12-class label.
# Ported verbatim from Other40k_LLM_Labeling.py::PP_CAT_MAP.
PP_CAT_MAP = {
    "abstract": "Paragraph",
    "header": "Page-header",
    "seal": "Picture",
    "footer_image": "Picture",
    "image": "Picture",
    "paragraph_title": "Section-header",
    "number": "Page-footer",
    "table": "Table",
    "doc_title": "Section-header",
    "footer": "Page-footer",
    "content": "Table",
    "figure_title": "Caption",
    "chart": "Picture",
    "vision_footnote": "Footnote",
    "footnote": "Footnote",
    "header_image": "Picture",
    "aside_text": "Text",
    "algorithm": "Text",
    # 'inline_formula' is dropped entirely (see PADDLE_DROP_LABELS below).
    "display_formula": "Formula",
    # formula_number is merged with the nearest Formula upstream; treated as Text here.
    "formula_number": "Text",
    "reference": "Text",
    "reference_content": "List-item",
    "text": "Text",
    "vertical_text": "Text",
}

# Paddle labels to skip completely.
PADDLE_DROP_LABELS = {"inline_formula"}


def map_paddle_label(label: str) -> str | None:
    """Map a PaddleLayout label to the DINO label space.

    Returns ``None`` if the label should be dropped (e.g. ``inline_formula``).
    Unknown labels fall back to ``"Text"`` (lowest-priority catch-all).
    """
    if label in PADDLE_DROP_LABELS:
        return None
    return PP_CAT_MAP.get(label, "Text")
