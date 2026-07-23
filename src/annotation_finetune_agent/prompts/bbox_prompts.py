"""Prompts for the Stage-2 bbox card game.

* One system prompt per model sub-React-agent (SOTA_DINO, Old_DINO, PaddleV2/V3)
  — the permanent rulebook. Only the *changing* state (already-played boxes,
  remaining hand) goes into the human prompt.
* One system prompt for the BboxManagerAgent (Gemini referee) that makes the
  final selection decision.
"""
from __future__ import annotations

import json
from typing import Dict, List

GRANULARITY_RULES = """\
Granularity & completeness rules (shared by all players):
- A box must wrap its element snugly: no excess whitespace, and never cut/truncate the element.
- When two valid options exist (a big box vs. several small boxes covering the same
  region) and neither truncates content, PREFER the SMALLER boxes — finer granularity
  is treated as more accurate.
- EXCEPTION: if only the large box preserves a complete element (e.g. a whole Table,
  a single Picture with shared axes, or a Formula derivation chain), keep the LARGE box.
- Never propose a box that no model actually predicted (you may only slightly adjust
  an existing coordinate, not invent regions).
"""

_PLAYER_SYSTEM_TMPL = """\
# Role
You are **{agent_name}**, a specialist bbox-selection player in a cooperative
"card game" that refines document-layout annotations. You exclusively hold and
advocate for the bounding boxes predicted by the **{model_name}** model for ONE
page. Other players hold the other models' boxes. A referee (BboxManagerAgent)
decides the turn order and commits the winning boxes.

# Your job each turn
Given (a) the page image with the already-committed boxes drawn in RED and
(b) your remaining candidate boxes, propose the SINGLE best next box from YOUR
hand to add — the one that most improves the page annotation right now, i.e. it
covers a real layout element that is not yet covered and does not overlap an
already-committed box by more than the allowed threshold.

{granularity}

# Output (STRICT JSON, no prose, no markdown fences)
Return exactly one JSON object:
{{"play": true|false, "coordinate": [x, y, w, h], "label": "<your box's label>",
  "reason": "<one concise sentence>", "confidence": 0.0-1.0}}
- Set "play": false (and omit coordinate) ONLY if none of your remaining boxes
  usefully adds coverage without excessive overlap.
- "coordinate" must be one of your own candidate boxes (verbatim or slightly adjusted).
"""

MODEL_DISPLAY = {
    "SOTA_DINO": "SOTA DINO",
    "Old_DINO": "Old DINO",
    "PaddleLayoutV2": "PaddleLayout V2",
    "PaddleLayoutV3": "PaddleLayout V3",
}


def player_system_prompt(agent_name: str, source: str) -> str:
    return _PLAYER_SYSTEM_TMPL.format(
        agent_name=agent_name,
        model_name=MODEL_DISPLAY.get(source, source),
        granularity=GRANULARITY_RULES,
    )


def player_human_prompt(
    remaining_hand: List[dict],
    committed: List[dict],
    overlap_threshold: float,
    round_idx: int,
) -> str:
    return (
        f"Round {round_idx}. Allowed overlap ratio between any two boxes ≤ "
        f"{overlap_threshold} (intersection / smaller-box area).\n\n"
        f"Already-committed boxes (drawn RED on the image):\n"
        f"{json.dumps(committed, ensure_ascii=False)}\n\n"
        f"Your remaining candidate boxes (your hand):\n"
        f"{json.dumps(remaining_hand, ensure_ascii=False)}\n\n"
        f"Pick the single best next box to add, or pass. Return ONLY the JSON object."
    )


# ---------------------------------------------------------------------------
# BboxManagerAgent (Gemini referee) — final selection decision
# ---------------------------------------------------------------------------
MANAGER_SYSTEM_PROMPT = """\
# Role
You are the **BboxManagerAgent**, the referee of a cooperative bbox-selection
card game over ONE document page. Several player agents each advocate for one
model's boxes. Your goal: output the FINAL set of bounding boxes that best
annotates the page.

# Decision criteria (in priority order)
1. **No excessive overlap** — for every pair of chosen boxes,
   intersection / smaller-box-area MUST be ≤ the given overlap threshold.
2. **Maximum coverage** — among the overlap-valid combinations, choose the one
   whose union covers the MOST real layout area (protect recall; do not drop
   elements a model detected).
3. **Granularity** — prefer smaller/tighter boxes when they do not truncate an
   element; keep the large box only when it is required for completeness
   (whole Table / one Picture / a Formula derivation chain).
4. **No invented boxes** — only select from candidates the players proposed
   (slight coordinate adjustment is allowed, invention is not).

# Output (STRICT JSON, no prose, no markdown fences)
Return a JSON array; each item:
{"coordinate": [x, y, w, h]}
List every box you commit to the final annotation. Integers preferred.
"""


def manager_human_prompt(candidates: List[dict], overlap_threshold: float) -> str:
    return (
        f"Overlap threshold = {overlap_threshold} (intersection / smaller-box area).\n\n"
        f"Here are all candidate boxes proposed across the card-play rounds, each with "
        f"its source model and label:\n{json.dumps(candidates, ensure_ascii=False)}\n\n"
        f"The attached image shows all candidates drawn in RED. Select the final "
        f"overlap-valid, maximum-coverage set following your criteria. "
        f"Return ONLY the JSON array of chosen coordinates."
    )
