# AnnotationFinetuneAgent — Design Document

> A LlamaIndex multi-agent system that **finetunes document-layout annotations**
> (bounding boxes + categories) by fusing the predictions of up to four upstream
> models (SOTA DINO, Old DINO, PaddleLayoutV2, PaddleLayoutV3) into a single,
> higher-accuracy annotation per page.

---

## 1. Goals

1. **Improve bbox accuracy** — pick the tightest, most complete box per layout
   element, preferring finer granularity *without* truncating any element.
2. **Improve category accuracy** — assign each box the correct one of 12 classes.
3. **Maximise coverage / recall** — never drop a real element; the union of the
   selected boxes must cover the most layout area while keeping mutual overlap low.
4. **Be robust** — no single sub-agent can block the pipeline; timeouts and errors
   degrade gracefully and are reported back to the responsible Manager.
5. **Be flexible** — run on a single category, several categories, or *all*
   categories via `--to_be_finetuned_category_list`.

---

## 2. The 12 Categories

`Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture,
Section-header, Table, Text, Title, Paragraph` (+ an internal `Unknown` filter
for false detections). The authoritative per-class decision rules live in
[CategoryGuidelines.md](CategoryGuidelines.md).

The `Text` super-class (used to decide whether to run OCR) is:
`Paragraph, Page-footer, Page-header, Section-header, List-item, Footnote,
Caption, Title, Text`. The **non-text** classes are `Table, Formula, Picture`.

---

## 3. Two-Model LLM Strategy

| Role | Model | Rationale |
|------|-------|-----------|
| **Manager final decisions** (`BboxManagerAgent`, `CategoryManagerAgent`) | **Gemini** (`gemini-2.5-pro`) | High-stakes fusion decisions need the strongest holistic reasoning. |
| **DoubleConfirmAgent** | **Gemini** | Independent final QA cross-check. |
| **Sub business agents** (4 model React agents, 12 category React agents, OCR) | **GPT-5.4** (`gpt-5.4-pro`, Azure v1 endpoint) | Fast, specialised, parallel workers. |

Keys are read from `.env`; see [config.py](../src/annotation_finetune_agent/config.py).

---

## 4. Agent Hierarchy

```
AgentManager (Workflow orchestrator, deterministic control-plane)
│
├── 1. PreprocessAgent            (tools only, NO LLM)
│      • base64 image  • load 0..4 preds  • Paddle bbox→[x,y,w,h]  • Paddle→DINO label map
│
├── 2. BboxManagerAgent           (Gemini — "table dealer / referee")
│      ├── SOTA_DINO_React_Agent          ┐
│      ├── Old_DINO_React_Agent           │ GPT-5.4  "card players", one per available model
│      ├── PaddleLayoutV2_React_Agent     │
│      ├── PaddleLayoutV3_React_Agent     ┘
│      ├── IncrementalVisualizationAgent  (tool — draws red boxes onto in-memory image)
│      └── OcrAgent                        (GPT-5.4 — reads cropped text regions)
│
├── 3. CategoryManagerAgent       (Gemini — final per-box class arbiter)
│      └── 12 × SubCategoryAgent           (GPT-5.4 — one specialist per class)
│
├── 4. DoubleConfirmAgent         (Gemini — QA; re-routes bad boxes/labels back to 2 or 3)
│
└── 5. VisualizationAgent         (tool only — renders final results for inspection)
```

### Why these LlamaIndex primitives?

* **`Workflow` + typed `Event`s** power the *AgentManager* control-plane. Steps are
  explicit, each stage emits a strict-JSON event consumed by the next, and every
  sub-agent call is wrapped in `asyncio.wait_for(...)` so a slow/failing worker
  never blocks the page. This event-passing is the LlamaIndex-native way to make
  inter-agent hand-offs **explicit, typed, and debuggable**.
* **`FunctionAgent`** implements each React sub-agent. Each carries a fixed
  **system prompt** (its permanent rulebook) and receives changing data via the
  **human/user prompt**; it may call tools (e.g. geometry helpers, the incremental
  visualiser). Sub-agents always return **strict JSON** for lossless downstream parsing.
* Managers make the *final* fusion call with a single strong **multimodal Gemini
  chat** (image + JSON), because a global optimum over all card-plays is a
  holistic judgement rather than a tool loop.

---

## 5. End-to-End Flow

```mermaid
flowchart TD
    A["CLI / AgentManager<br/>5 input paths + finetune config"] --> B{"--OnlyPreprocessAgent ?"}

    subgraph S1["Stage 1 · PreprocessAgent (no LLM)"]
        P1["Load image → base64"]
        P2["Load 0..4 model predictions<br/>(skip missing)"]
        P3["Paddle bbox [x1,y1,x2,y2] → [x,y,w,h]"]
        P4["Paddle label → DINO 12-class label map"]
        P5["Category filter by<br/>to_be_finetuned_category_list"]
        P1 --> P2 --> P3 --> P4 --> P5
    end

    B -- "True" --> S1 --> WPRE["Save Output/PreprocessOutput/{img}.json<br/>then STOP"]
    B -- "False" --> S1 --> SKIP{"any pred has a<br/>target category?"}
    SKIP -- "no (single/multi mode)" --> DONE0["skip image"]
    SKIP -- "yes / mode=None" --> S2

    subgraph S2["Stage 2 · BboxManagerAgent (Gemini referee)"]
        C1["Build candidate pool from all models"]
        C2["Cluster candidates into regions (IoU)"]
        C3["Card-play loop ≤ 3 rounds:<br/>each SubReactAgent proposes best next bbox<br/>given current selection"]
        C4["IncrementalVisualizationAgent<br/>draws each committed bbox (red)"]
        C5["Cost = f(overlap ≤ threshold, max coverage);<br/>keep lowest-cost bboxes_list"]
        C6["Per bbox → category_dict (model votes)"]
        C7["If P(text-class) ≥ 0.9 → crop → OcrAgent → ocr_text"]
        C1 --> C2 --> C3 --> C4 --> C3
        C3 --> C5 --> C6 --> C7
    end

    S2 --> WBBOX["Save Output/BboxSelectionResults/{img}_bbox.json"]
    WBBOX --> S3

    subgraph S3["Stage 3 · CategoryManagerAgent (Gemini arbiter)"]
        D1["For each bbox route to sub-agents<br/>named by pred_categories keys"]
        D2["12 SubCategoryAgents return<br/>{is_class, reason, confidence}"]
        D3["Manager fuses votes + context +<br/>ocr_text + neighbour relations"]
        D4["If all preds rejected → consult 3 best specialists"]
        D1 --> D2 --> D3 --> D4
    end

    S3 --> WCAT["Save Output/CategoryAssignmentResults/{img}_bbox_with_category_ocr.json"]
    WCAT --> S4

    subgraph S4["Stage 4 · DoubleConfirmAgent (Gemini QA)"]
        E1["Review final result vs image"]
        E2{"problem?"}
        E2 -- "bbox issue" --> S2
        E2 -- "category issue" --> S3
        E2 -- "none" --> E3["no re-save"]
        E1 --> E2
    end

    S4 --> WDC["If changed → Output/DoubleConfirmResults/{img}_double_check.json"]
    WDC --> LOG["Append image_name,time_cost → Output/Log/FinalDoubleCheckLog.txt"]
    LOG --> VIS["(optional) VisualizationAgent renders results"]
```

---

## 6. Stage details

### 6.1 PreprocessAgent (Stage 1, tools only)

* Loads the PNG and encodes it as base64 (kept in memory; only echoed to disk in
  `--OnlyPreprocessAgent` mode as a normalized JSON — image kept as a path ref to
  avoid bloating the file).
* Normalizes every source to the canonical record
  `{"coordinate": [x, y, w, h], "label": <DINO-12 label>, "source": <model>}`:
  * **DINO (COCO)** → `bbox` is already `[x,y,w,h]`, `category_id` via `ID2NAME`.
  * **Paddle (V2/V3)** → `coordinate` is `[x1,y1,x2,y2]` → converted to
    `[x1, y1, x2-x1, y2-y1]`; `label` mapped through `PP_CAT_MAP`
    (see [label_mapping.py](../src/annotation_finetune_agent/label_mapping.py),
    ported from `Other40k_LLM_Labeling.py`). `inline_formula` boxes are dropped.
* Emits `PreprocessResult`. In standalone mode writes
  `Output/PreprocessOutput/{img}.json` so Stage 2 can resume without re-running.

### 6.2 BboxManagerAgent (Stage 2) — the "card game"

1. **Candidate pool**: every normalized box from every available model.
2. **Region clustering**: boxes with pairwise `IoU ≥ cluster_iou` are grouped as
   competing bids for the *same* layout element.
3. **Card-play (≤ 3 rounds)**: the Manager picks who leads; each
   `*_React_Agent` (GPT-5.4) sees the current incrementally-visualised image +
   the already-committed boxes and proposes the single best *next* box from its
   own hand, respecting granularity rules (prefer smaller boxes unless they
   truncate a Table/Picture/derivation). The Manager (Gemini) commits picks.
4. **Acceptance test** for a candidate `bboxes_list`:
   * (a) every pairwise overlap ratio `inter / min(areaᵢ, areaⱼ) ≤ overlap_threshold`
     (default **0.3**, user-configurable);
   * (b) among valid combinations, keep the one whose **union area is maximal**
     (best recall). `cost = w_overlap·Σoverlap − w_cover·coverage`.
5. **category_dict** per selected box = `{category_name: #models that labelled
   that region as that class}` (votes for Stage 3).
6. **OCR gate**: if `P(box ∈ text super-class) ≥ 0.9`, crop the region from the
   original image and call `OcrAgent`; store `ocr_text`.
7. Output per image →
   `{[x,y,w,h]: {pred_categories: {...votes}, ocr_text: "..."}}` saved to
   `Output/BboxSelectionResults/{img}_bbox.json`.

**IncrementalVisualizationAgent** keeps an in-memory copy of the page and draws
each newly committed box in **red**, returning the updated base64 so subsequent
players reason with full visual context (ref:
`tools/visualize_gtx5k_not_correct.py`).

### 6.3 CategoryManagerAgent (Stage 3)

* For each box, routes the page image + box + `ocr_text` to the specialist
  `SubCategoryAgent`s named in `pred_categories`. Each specialist owns exactly one
  class, carries that class's guideline in its system prompt, and returns
  `{"is_class": bool, "reason": str, "confidence": float}`.
* The Manager (Gemini) fuses the specialists' votes with global context,
  neighbour relations (Picture↔Caption, Table↔Caption) and `ocr_text` to emit the
  final class + reason + confidence.
* If **all** predicted classes are confidently rejected, the Manager consults the
  3 most plausible specialists and decides among them.
* Output per image →
  `[{[x,y,w,h]: {category, ocr_text}}]` saved to
  `Output/CategoryAssignmentResults/{img}_bbox_with_category_ocr.json`.

### 6.4 DoubleConfirmAgent (Stage 4, Gemini)

* Independently reviews the Stage 3 result against the page image.
* **No issue** → do nothing (Stage 3 file is authoritative).
* **bbox issue** → re-dispatch that box to `BboxManagerAgent`.
* **category issue** → re-dispatch to `CategoryManagerAgent`.
* If the corrected result differs from Stage 3, save
  `Output/DoubleConfirmResults/{img}_double_check.json`.
* Always append `image_name, time_cost` to
  `Output/Log/FinalDoubleCheckLog.txt`.

### 6.5 VisualizationAgent (tool)

* Renders final annotations for inspection. `--max_images` (default 10) and
  `--vis_object ∈ {bbox, category, bbox_cat(default), ro}`.

---

## 7. Finetune scoping (`to_be_finetuned_category_list`)

| Value | Behaviour |
|-------|-----------|
| `None` | Full finetune of **every** box's bbox + category (full pipeline). |
| single class, e.g. `["Table"]` | Skip a page if **no** model predicted that class. Otherwise finetune only the boxes touching that class, then Category double-check that class assignment. |
| multiple classes, e.g. `["Table","Formula"]` | Same as single, considering all listed classes together. |

The gate is implemented in the Workflow: after Stage 1 it inspects the union of
predicted labels; if the intersection with the target list is empty (and the list
is non-empty) the page is skipped early.

---

## 8. Robustness

* Every sub-agent call is wrapped with a per-call timeout (`LLM_REQUEST_TIMEOUT`)
  and `LLM_MAX_RETRIES`. A worker that times out / errors returns a sentinel
  `{"status": "error", ...}`; the Manager treats it as an abstention and proceeds
  with the remaining evidence — the page is never blocked.
* All agents return **strict JSON**; parsing is defensive (code-fence stripping,
  bracket extraction) with schema validation before use.
* Per-image processing is isolated; one failed page does not abort the batch.

---

## 9. Output layout

```
Output/
├── PreprocessOutput/            {img}.json                      (--OnlyPreprocessAgent)
├── BboxSelectionResults/        {img}_bbox.json                 (Stage 2)
├── CategoryAssignmentResults/   {img}_bbox_with_category_ocr.json (Stage 3)
├── DoubleConfirmResults/        {img}_double_check.json         (Stage 4, only if changed)
├── Visualizations/              {img}.png                       (VisualizationAgent)
└── Log/
    └── FinalDoubleCheckLog.txt  image_name, time_cost
```
