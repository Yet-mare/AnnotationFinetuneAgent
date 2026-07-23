# AnnotationFinetuneAgent

A LlamaIndex **multi-agent** system that fuses the predictions of up to four
upstream document-layout models — **SOTA DINO**, **Old DINO**, **PaddleLayoutV2**
and **PaddleLayoutV3** — into a single, higher-quality annotation (tight bounding
boxes + correct category among 12 classes) for finetuning data curation.

See [docs/DESIGN.md](docs/DESIGN.md) for the full architecture and flowchart, and
[docs/CategoryGuidelines.md](docs/CategoryGuidelines.md) for the 12-class rules
that drive the category specialists.

## Pipeline (5 stages)

| Stage | Agent | LLM | Output |
|------|-------|-----|--------|
| 1 | **PreprocessAgent** (tools only) | — | `Output/PreprocessOutput/{stem}.json` |
| 2 | **BboxManagerAgent** + 4 model React players + OcrAgent | Gemini (referee) / GPT-5.4 (players, OCR) | `Output/BboxSelectionResults/{stem}_bbox.json` |
| 3 | **CategoryManagerAgent** + 12 class specialists | Gemini (manager) / GPT-5.4 (specialists) | `Output/CategoryAssignmentResults/{stem}_bbox_with_category_ocr.json` |
| 4 | **DoubleConfirmAgent** (re-routes on issues) | Gemini | `Output/DoubleConfirmResults/{stem}_double_check.json` (only if changed) + `Output/Log/FinalDoubleCheckLog.txt` |
| 5 | **VisualizationAgent** (tool only) | — | `Output/Visualizations/{stem}_{vis_object}.png` |

- **Managers' final decisions** (BboxManager, CategoryManager) and **DoubleConfirm** use **Gemini**.
- **Sub-agents** (4 model React players, 12 category specialists, OCR) use **GPT-5.4**.
- Every LLM call is wrapped with a hard timeout and converted to a graceful
  abstention on failure, so one slow/failed call never blocks the batch.
- The Stage-2 selection is **deterministically guaranteed** to satisfy the two hard
  constraints (pairwise overlap ≤ threshold, maximum union coverage) even if the
  LLM players fail — a greedy geometry fallback always produces a valid result.

## Setup

```bash
/opt/conda/envs/ptca/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in credentials (already provided in .env here)
```

`.env` keys: `GPT5.4_ENDPOINT`, `GPT5.4_MODEL_NAME`, `GPT5.4_API_KEY`,
`GEMINI_API_KEY`, `GEMINI_MODEL_NAME`, `LLM_REQUEST_TIMEOUT`, `LLM_MAX_RETRIES`,
`AGENT_MAX_CONCURRENCY`.

## Usage

```bash
export PYTHONPATH=src
PY=/opt/conda/envs/ptca/bin/python

# Stage-1 only (standalone preprocessing)
$PY -m annotation_finetune_agent.main \
    --png_dir /path/PNG \
    --sota_dino_json /path/sota.json --old_dino_json /path/old.json \
    --paddle_v2_dir /path/pv2 --paddle_v3_dir /path/pv3 \
    --OnlyPreprocessAgent True

# Full pipeline (Stages 1-5)
$PY -m annotation_finetune_agent.main \
    --png_dir /path/PNG --sota_dino_json ... --old_dino_json ... \
    --paddle_v2_dir ... --paddle_v3_dir ... \
    --to_be_finetuned_category_list Table Formula \
    --overlap_threshold 0.3 --max_rounds 3 --max_images 50 \
    --vis_object bbox_cat

# Visualization only (re-render existing Stage-3 results)
$PY -m annotation_finetune_agent.main --png_dir /path/PNG \
    --only_visualize --vis_max_images 10 --vis_object ro
```

Or edit paths in [run.sh](run.sh) and run `bash run.sh full`.

### Key flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--OnlyPreprocessAgent` | `False` | Run Stage-1 only. |
| `--to_be_finetuned_category_list` | all | Subset of the 12 classes to finetune. An image is **skipped** if no model predicted any target class. |
| `--overlap_threshold` | `0.3` | Max `intersection / smaller-box-area` between two selected boxes. |
| `--max_rounds` | `3` | Max Stage-2 card-play rounds. |
| `--max_images` | all | Cap images processed. |
| `--vis_object` | `bbox_cat` | `bbox` \| `category` \| `bbox_cat` \| `ro`. |
| `--no_llm` | off | Deterministic geometry-only mode (no LLM calls); useful for smoke tests. |

## Categories

`Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture,
Section-header, Table, Text, Title, Paragraph` (+ an `Unknown` filter).

## Layout

```
src/annotation_finetune_agent/
  config.py  label_mapping.py  geometry.py  data_models.py
  image_utils.py  logging_utils.py  llm_factory.py  visualization.py
  prompts/    bbox_prompts.py  category_prompts.py  ocr_double_confirm_prompts.py
  agents/     preprocess_agent.py  incremental_viz_agent.py  ocr_agent.py
              bbox_sub_agents.py   bbox_manager_agent.py
              category_sub_agents.py  category_manager_agent.py
              double_confirm_agent.py  visualization_agent.py
              results_io.py  workflow.py   (AgentManager + ImagePipelineWorkflow)
  main.py     (CLI)
docs/  DESIGN.md  CategoryGuidelines.md
```
