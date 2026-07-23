#!/usr/bin/env bash
# Convenience launcher for the AnnotationFinetuneAgent pipeline.
# Edit the paths below, then run:  bash run.sh [preprocess|full|visualize]
set -euo pipefail

PYTHON="/opt/conda/envs/ptca/bin/python"
export PYTHONPATH="src"

PNG_DIR="/cosmos/local/Bling/KED/GTX/GTX_batch7_selected_for_dino_training_doclaynet1024size/PNG"
SOTA_DINO_JSON="/quan_blob/yanmeizhao/datasets/0716_model_eval_Traing12k/ked_predictions_PNG_processorv2.json"
OLD_DINO_JSON="/cosmos/local/Bling/KED/GTX/GTX_batch7_selected_for_dino_training_doclaynet1024size/KED/test.json"
PADDLE_V2_DIR="/cosmos/local/Bling/KED/GTX/GTX_batch7_selected_for_dino_training_doclaynet1024size/Paddle/jsons_ppstructureV2"
PADDLE_V3_DIR="/cosmos/local/Bling/KED/GTX/GTX_batch7_selected_for_dino_training_doclaynet1024size/Paddle/jsons_ppstructureV3"

MODE="${1:-full}"

COMMON=(--png_dir "$PNG_DIR"
        --sota_dino_json "$SOTA_DINO_JSON"
        --old_dino_json "$OLD_DINO_JSON"
        --paddle_v2_dir "$PADDLE_V2_DIR"
        --paddle_v3_dir "$PADDLE_V3_DIR")

case "$MODE" in
  preprocess)
    "$PYTHON" -m annotation_finetune_agent.main "${COMMON[@]}" --OnlyPreprocessAgent True
    ;;
  full)
    "$PYTHON" -m annotation_finetune_agent.main "${COMMON[@]}" \
        --overlap_threshold 0.3 --max_rounds 3 --max_images 50 \
        --vis_object bbox_cat --vis_max_images 10
    ;;
  visualize)
    "$PYTHON" -m annotation_finetune_agent.main --png_dir "$PNG_DIR" \
        --only_visualize --vis_max_images 10 --vis_object bbox_cat
    ;;
  *)
    echo "Usage: bash run.sh [preprocess|full|visualize]"; exit 1;;
esac
