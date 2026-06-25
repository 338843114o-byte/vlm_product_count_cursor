#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xyj/vlm_product_count_cursor"
PACKAGE_ROOT="${PROJECT_ROOT}/test4_multi_vlm_count_vllm_cursor_local_agent"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7

python "${PACKAGE_ROOT}/run_order_folder_benchmark.py" \
  --images_root "${PROJECT_ROOT}/work/two_grasp" \
  --manifest "${PROJECT_ROOT}/work/dataset_manifest2.json" \
  --backend cursor \
  --cursor_model composer-2.5 \
  --cursor_workspace "${PROJECT_ROOT}" \
  --yolo_model_path "${PROJECT_ROOT}/yolo11x.pt" \
  --record_root "${PROJECT_ROOT}/work/experiment_records" \
  --record_version 5.0 \
  --max_images_per_order 3 \
  --prompt_mode multi \
  --second_item_trigger_mode adaptive_bidirectional \
  --vlm_input_mode annotated_only \
  --conf 0.15 \
  --max_items 3 \
  --max_tokens 256 \
  --overwrite
