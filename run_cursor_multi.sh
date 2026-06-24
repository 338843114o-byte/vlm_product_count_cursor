#!/usr/bin/env bash
set -euo pipefail

# 项目根目录
PROJECT_ROOT="/home/xyj/vlm_product_count_cursor"

# 使用的物理 GPU 编号
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7

# 可根据实际环境修改为指定 Python，例如：
# PYTHON_BIN="/home/xyj/.conda/envs/vlm_api/bin/python"
PYTHON_BIN="${PYTHON_BIN:-python}"

SCRIPT_PATH="${PROJECT_ROOT}/test_multi_vlm_count_vllm_cursor_local_agent/run_batch_yolo_crop_vlm_record.py"
IMAGE_DIR="${PROJECT_ROOT}/work/1"
YOLO_MODEL="${PROJECT_ROOT}/yolo11x.pt"
GROUND_TRUTH="${PROJECT_ROOT}/work/test_yolo_crop_vlm_count_ground_truth.json"
OUTPUT_DIR="${PROJECT_ROOT}/work/yolo_crop_cursor_count_auto_record"
RECORD_ROOT="${PROJECT_ROOT}/work/experiment_records/用Cursor_Agent识别检测是否出错实验记录"

# 运行前检查关键文件
for path in "$SCRIPT_PATH" "$YOLO_MODEL" "$GROUND_TRUTH"; do
  if [[ ! -e "$path" ]]; then
    echo "[ERROR] 文件不存在：$path" >&2
    exit 1
  fi
done

if [[ ! -d "$IMAGE_DIR" ]]; then
  echo "[ERROR] 图片目录不存在：$IMAGE_DIR" >&2
  exit 1
fi

cd "$PROJECT_ROOT"

"$PYTHON_BIN" "$SCRIPT_PATH" \
  --backend cursor \
  --cursor_model composer-2.5 \
  --cursor_workspace "$PROJECT_ROOT" \
  --image_dir "$IMAGE_DIR" \
  --pattern "*.png" \
  --yolo_model_path "$YOLO_MODEL" \
  --output_dir "$OUTPUT_DIR" \
  --imgsz 1024 \
  --conf 0.15 \
  --padding 20 \
  --max_items 3 \
  --max_tokens 256 \
  --prompt_mode multi \
  --vlm_input_mode raw_and_annotated \
  --ground_truth_json "$GROUND_TRUTH" \
  --record_detail_level debug \
  --record_root "$RECORD_ROOT" \
  --record_version auto \
  --record_note "本地 Cursor Agent CLI，仅传入带框裁剪图，记录原始回答" \
  --cursor_debug
