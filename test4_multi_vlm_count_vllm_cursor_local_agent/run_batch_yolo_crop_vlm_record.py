"""批量运行基础 YOLO 裁剪 + VLM 商品计数，并自动生成实验记录。"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_DIRECTORY = PIPELINE_DIR.parent

if str(PROJECT_ROOT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIRECTORY))
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from experiment_record_writer import (
    _count_to_ground_truth_text,
    _count_to_prediction_text,
    compute_correctness,
    write_experiment_record,
)
from image_record_schema import strip_deprecated_image_fields_recursive
from prompt_template import prevalidate_prompt_templates
from inference_backend import create_inference_backend
from yolo_crop_vlm_pipeline import run_pipeline

DEFAULT_PROMPT_FILE = PIPELINE_DIR / "prompts" / "vlm_count_full_v1_1.txt"
DEFAULT_ROUND1_PROMPT_FILE = PIPELINE_DIR / "prompts" / "vlm_count_round1_simple_v1_1.txt"
DEFAULT_ROUND2_PROMPT_FILE = PIPELINE_DIR / "prompts" / "vlm_count_round2_careful_v1_1.txt"
DEFAULT_ROUND3_PROMPT_FILE = PIPELINE_DIR / "prompts" / "vlm_count_round3_arbitration_v1_1.txt"


def load_prompt(prompt_file: Path, label: str = "提示词文件") -> str:
    if not prompt_file.exists():
        raise FileNotFoundError(f"{label}不存在: {prompt_file}")
    prompt = prompt_file.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"{label}为空: {prompt_file}")
    return prompt


def _normalize_ground_truth_value(value: Any) -> int:
    if isinstance(value, list):
        if not value:
            raise ValueError("ground truth 列表为空")
        value = value[0]
    if isinstance(value, bool):
        raise TypeError("ground truth 不能是布尔值")
    if isinstance(value, str):
        value = value.strip()
    return int(value)


def load_ground_truth(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"ground truth 文件不存在: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("ground_truth_json 顶层必须是对象")

    normalized: dict[str, int] = {}
    for key, value in raw.items():
        try:
            normalized[str(key)] = _normalize_ground_truth_value(value)
        except (TypeError, ValueError) as error:
            print(
                f"[WARN] 跳过无效 ground truth 条目 {key}={value!r}: {error}",
                file=sys.stderr,
            )
    return normalized


def lookup_ground_truth_count(
    ground_truth: dict[str, int],
    image_path: Path,
) -> int | None:
    if not ground_truth:
        return None
    if image_path.stem in ground_truth:
        return ground_truth[image_path.stem]
    if image_path.name in ground_truth:
        return ground_truth[image_path.name]
    return None


def build_case_result_from_pipeline(
    *,
    case_id: int,
    source_id: str,
    pipeline_result: dict[str, Any],
    ground_truth_count: int | None,
    prompt_mode: str,
) -> dict[str, Any]:
    prediction_count = pipeline_result.get("vlm_item_count")
    if prediction_count is not None:
        prediction_count = int(prediction_count)

    output_parse_ok = bool(
        pipeline_result.get(
            "final_output_parse_ok",
            pipeline_result.get("vlm_output_parse_ok", pipeline_result.get("vlm_parse_ok", False)),
        )
    )
    decision_resolved = bool(
        pipeline_result.get(
            "final_decision_resolved",
            pipeline_result.get("final_count") is not None
            and not pipeline_result.get("final_uncertain"),
        )
    )
    pipeline_ok = bool(pipeline_result.get("pipeline_ok", True))

    correct, error_type = compute_correctness(
        prediction_count=prediction_count,
        ground_truth_count=ground_truth_count,
        parse_ok=output_parse_ok,
        output_parse_ok=output_parse_ok,
        decision_resolved=decision_resolved,
        pipeline_ok=pipeline_ok,
        pipeline_stage_error=pipeline_result.get("pipeline_stage_error"),
        decision_rule=pipeline_result.get("decision_rule"),
    )

    case_result: dict[str, Any] = {
        "case_id": case_id,
        "source_id": source_id,
        "image_path": pipeline_result.get("image_path"),
        "prediction_count": prediction_count,
        "prediction_text": _count_to_prediction_text(prediction_count),
        "ground_truth_count": ground_truth_count,
        "ground_truth_text": _count_to_ground_truth_text(ground_truth_count),
        "correct": correct,
        "error_type": error_type,
        "parse_ok": output_parse_ok,
        "output_parse_ok": output_parse_ok,
        "decision_resolved": decision_resolved,
        "pipeline_ok": pipeline_ok,
        "raw_response": pipeline_result.get("vlm_raw_answer"),
        "last_raw_output": pipeline_result.get("last_raw_output"),
        "last_normalized_text": pipeline_result.get("last_normalized_text"),
        "finish_reason": pipeline_result.get("finish_reason"),
        "output_truncated": pipeline_result.get("output_truncated"),
        "parse_failure_stage": pipeline_result.get("parse_failure_stage"),
        "result_json_path": pipeline_result.get("result_path"),
        "sample_output_dir": pipeline_result.get("sample_output_dir"),
        "crop_box_xyxy": pipeline_result.get("crop_box_xyxy"),
        "selected_detections": pipeline_result.get("selected_detections"),
        "included_detections": pipeline_result.get("included_detections"),
        "all_detection_count": pipeline_result.get("all_detection_count"),
        "selected_detection_count": pipeline_result.get("selected_detection_count"),
        "included_detection_count": pipeline_result.get("included_detection_count"),
        "pipeline_failed": False,
        "pipeline_exception": False,
        "prompt_mode": prompt_mode,
        "vlm_image_mode": pipeline_result.get("vlm_image_mode"),
        "vlm_input_mode": pipeline_result.get("vlm_input_mode"),
        "disable_thinking": pipeline_result.get("disable_thinking"),
        "output_constraint_mode_requested": pipeline_result.get(
            "output_constraint_mode_requested"
        ),
        "output_constraint_mode_used": pipeline_result.get("output_constraint_mode_used"),
        "final_count": pipeline_result.get("final_count"),
        "final_uncertain": pipeline_result.get("final_uncertain"),
        "vlm_call_count": pipeline_result.get("vlm_call_count"),
        "vlm_input_image_path": pipeline_result.get("vlm_input_image_path"),
        "vlm_input_image_paths": pipeline_result.get("vlm_input_image_paths"),
        "crop_box": pipeline_result.get("crop_box"),
        "raw_crop_box": pipeline_result.get("raw_crop_box"),
        "annotated_crop_box": pipeline_result.get("annotated_crop_box"),
        "annotated_extra_padding": pipeline_result.get("annotated_extra_padding"),
        "decision_rule": pipeline_result.get("decision_rule"),
        "inference_backend": pipeline_result.get("inference_backend"),
        "backend_model": pipeline_result.get("backend_model"),
        "cursor_model": pipeline_result.get("cursor_model"),
        "cursor_workspace": pipeline_result.get("cursor_workspace"),
        "cursor_agent_id": pipeline_result.get("cursor_agent_id"),
        "cursor_agent_create_count": pipeline_result.get("cursor_agent_create_count"),
        "cursor_agent_send_count": pipeline_result.get("cursor_agent_send_count"),
        "cursor_agent_delete_count": pipeline_result.get("cursor_agent_delete_count"),
        "cursor_transport": pipeline_result.get("cursor_transport"),
        "cursor_cli_path": pipeline_result.get("cursor_cli_path"),
        "cursor_max_mode_off_requested": pipeline_result.get(
            "cursor_max_mode_off_requested"
        ),
    }

    if "images" in pipeline_result:
        case_result["images"] = pipeline_result["images"]
    if isinstance(pipeline_result.get("debug_images"), dict):
        case_result["debug_images"] = pipeline_result["debug_images"]

    if prompt_mode == "multi":
        case_result.update(
            {
                "conflict": pipeline_result.get("conflict", False),
                "conflict_reason": pipeline_result.get("conflict_reason"),
                "round1_input_image_paths": pipeline_result.get("round1_input_image_paths"),
                "round2_input_image_paths": pipeline_result.get("round2_input_image_paths"),
                "round3_input_image_paths": pipeline_result.get("round3_input_image_paths"),
                "expanded_crop_triggered": False,
                "expanded_crop_box": None,
                "round1": pipeline_result.get("round1"),
                "round2": pipeline_result.get("round2"),
                "round3": pipeline_result.get("round3"),
                "round1_base_count": (pipeline_result.get("round1") or {}).get("count"),
                "second_item_verification_triggered": pipeline_result.get(
                    "second_item_verification_triggered", False
                ),
                "second_item_relation": pipeline_result.get("second_item_relation"),
                "second_item_evidence_types": pipeline_result.get(
                    "second_item_evidence_types", []
                ),
                "second_item_evidence": pipeline_result.get("second_item_evidence", []),
                "second_item_evidence_count": pipeline_result.get(
                    "second_item_evidence_count", 0
                ),
                "second_item_upgrade_applied": pipeline_result.get(
                    "second_item_upgrade_applied", False
                ),
                "second_item_downgrade_applied": pipeline_result.get(
                    "second_item_downgrade_applied", False
                ),
                "count_change_confirmation_triggered": pipeline_result.get(
                    "count_change_confirmation_triggered", False
                ),
                "count_change_confirmation_count": pipeline_result.get(
                    "count_change_confirmation_count"
                ),
                "count_change_confirmation_uncertain": pipeline_result.get(
                    "count_change_confirmation_uncertain"
                ),
                "count_change_confirmation_error": pipeline_result.get(
                    "count_change_confirmation_error"
                ),
                "second_item_review_direction": pipeline_result.get(
                    "second_item_review_direction"
                ),
                "second_item_risk_triggered": pipeline_result.get(
                    "second_item_risk_triggered", False
                ),
                "second_item_risk_reasons": pipeline_result.get(
                    "second_item_risk_reasons", []
                ),
                "distinct_detection_cluster_count": pipeline_result.get(
                    "distinct_detection_cluster_count", 0
                ),
                "second_item_trigger_mode": pipeline_result.get(
                    "second_item_trigger_mode"
                ),
                "second_item_candidate_found": pipeline_result.get(
                    "second_item_candidate_found", False
                ),
                "second_item_candidate_reason": pipeline_result.get(
                    "second_item_candidate_reason"
                ),
                "second_item_candidate_a": pipeline_result.get(
                    "second_item_candidate_a"
                ),
                "second_item_candidate_b": pipeline_result.get(
                    "second_item_candidate_b"
                ),
                "second_item_candidate_metrics": pipeline_result.get(
                    "second_item_candidate_metrics", {}
                ),
                "second_item_new_visual_evidence_available": pipeline_result.get(
                    "second_item_new_visual_evidence_available", False
                ),
                "second_item_new_visual_evidence_paths": pipeline_result.get(
                    "second_item_new_visual_evidence_paths", []
                ),
                "second_item_new_visual_evidence_context_box": pipeline_result.get(
                    "second_item_new_visual_evidence_context_box"
                ),
                "second_item_candidate_b_zoom_box": pipeline_result.get(
                    "second_item_candidate_b_zoom_box"
                ),
                "second_item_visual_evidence_error": pipeline_result.get(
                    "second_item_visual_evidence_error"
                ),
                "second_item_verification_error": pipeline_result.get(
                    "second_item_verification_error"
                ),
            }
        )

    return strip_deprecated_image_fields_recursive(case_result)


def build_failed_case_result(
    *,
    case_id: int,
    source_id: str,
    image_path: Path,
    ground_truth_count: int | None,
    error_message: str,
    prompt_mode: str,
) -> dict[str, Any]:
    correct, error_type = compute_correctness(
        prediction_count=None,
        ground_truth_count=ground_truth_count,
        parse_ok=False,
        output_parse_ok=False,
        decision_resolved=False,
        pipeline_ok=False,
        pipeline_stage_error=error_message,
    )
    if error_type == "解析失败":
        error_type = "流水线失败"

    return {
        "case_id": case_id,
        "source_id": source_id,
        "image_path": str(image_path),
        "prediction_count": None,
        "prediction_text": _count_to_prediction_text(None),
        "ground_truth_count": ground_truth_count,
        "ground_truth_text": _count_to_ground_truth_text(ground_truth_count),
        "correct": correct,
        "error_type": error_type,
        "parse_ok": False,
        "output_parse_ok": False,
        "decision_resolved": False,
        "pipeline_ok": False,
        "raw_response": None,
        "result_json_path": None,
        "crop_box_xyxy": None,
        "selected_detections": None,
        "pipeline_failed": True,
        "pipeline_exception": True,
        "error_message": error_message,
        "prompt_mode": prompt_mode,
        "final_count": None,
        "vlm_call_count": 0,
    }


def natural_sort_key(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.stem)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def collect_image_paths(image_dir: Path, pattern: str, limit: int | None) -> list[Path]:
    paths = sorted(image_dir.glob(pattern), key=natural_sort_key)
    paths = [path for path in paths if path.is_file()]
    return paths[:limit] if limit is not None else paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量运行 YOLO 裁剪 + VLM 数量判断，并自动生成实验记录"
    )
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--pattern", type=str, default="*.jpg")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--yolo_model_path",
        type=Path,
        default=Path("/home/jiangfan/vlm_product_vllm_httpx_fix404/yolo11x.pt"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("work/yolo_crop_vlm_count_auto_record"),
    )
    parser.add_argument(
        "--backend",
        "--inference_backend",
        dest="backend",
        choices=["vllm", "cursor"],
        default="vllm",
        help="推理后端：vllm 使用原本地服务；cursor 启动本机 agent acp",
    )
    parser.add_argument(
        "--vllm_config_path",
        type=Path,
        default=None,
        help="vLLM 配置文件；默认读取 VLLM_CONFIG_PATH 或 Configs/vllm_server.yaml",
    )
    parser.add_argument(
        "--cursor_model",
        type=str,
        default="composer-2.5",
        help="Cursor Agent 模型 ID，默认 composer-2.5",
    )
    parser.add_argument(
        "--cursor_workspace",
        type=Path,
        default=Path("."),
        help="Cursor 本地 Agent 工作目录，默认项目根目录",
    )
    parser.add_argument(
        "--cursor_api_key",
        type=str,
        default=None,
        help="可选；优先使用该值，其次 CURSOR_API_KEY；均未设置时使用 agent login 的本机登录状态",
    )
    parser.add_argument(
        "--cursor_debug",
        action="store_true",
        help="开启本地 Cursor ACP 通信与 stderr 调试日志",
    )
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--padding", type=int, default=20)
    parser.add_argument("--max_items", type=int, default=2)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--disable_thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--output_constraint_mode",
        choices=["auto", "json_schema", "guided_choice", "plain_json"],
        default="auto",
    )
    parser.add_argument(
        "--vlm_input_mode",
        choices=["raw_only", "annotated_only", "raw_and_annotated"],
        default="raw_and_annotated",
    )
    parser.add_argument("--ground_truth_json", type=Path, default=None)
    parser.add_argument("--prompt_mode", choices=["single", "multi"], default="single")
    parser.add_argument("--prompt_file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--round1_prompt_file", type=Path, default=DEFAULT_ROUND1_PROMPT_FILE)
    parser.add_argument("--round2_prompt_file", type=Path, default=DEFAULT_ROUND2_PROMPT_FILE)
    parser.add_argument("--round3_prompt_file", type=Path, default=DEFAULT_ROUND3_PROMPT_FILE)
    parser.add_argument(
        "--record_root",
        type=Path,
        default=Path("work/experiment_records/用大模型及时识别检测是否出错实验记录"),
    )
    parser.add_argument("--record_version", type=str, default="auto")
    parser.add_argument(
        "--record_title",
        type=str,
        default="用大模型及时识别检测是否出错",
    )
    parser.add_argument("--record_note", type=str, default="")
    parser.add_argument(
        "--record_detail_level",
        choices=["compact", "debug"],
        default="compact",
    )
    parser.add_argument(
        "--vlm_image_mode",
        choices=["raw_crop", "annotated_crop"],
        default="annotated_crop",
        help="兼容旧参数；vlm_input_mode 优先",
    )
    parser.add_argument("--annotated_extra_padding", type=int, default=12)
    parser.add_argument(
        "--second_item_trigger_mode",
        choices=["adaptive_bidirectional", "candidate_only", "risk_only", "always_on_one", "never"],
        default="adaptive_bidirectional",
        help=(
            "multi模式第二轮触发方式：adaptive_bidirectional为推荐模式，第一轮=1时防少计，"
            "第一轮=2时仅在存在多计风险时反向复核；candidate_only仅执行1→2复核；"
            "risk_only仅执行2→1风险复核；never禁用第二轮"
        ),
    )
    parser.add_argument(
        "--second_item_duplicate_iou_threshold",
        type=float,
        default=0.75,
        help="IoU达到该阈值的检测框视为同一候选，避免重复框触发第二轮",
    )
    parser.add_argument(
        "--second_item_secondary_containment_threshold",
        type=float,
        default=0.80,
        help="普通次候选被主候选包含达到该比例时，不视为真实第二候选",
    )
    parser.add_argument(
        "--second_item_context_scale",
        type=float,
        default=1.6,
        help="候选A/B联合无框上下文相对联合框的扩大倍数",
    )
    parser.add_argument(
        "--second_item_zoom_scale",
        type=float,
        default=2.5,
        help="候选B局部放大图相对候选B框的上下文倍数",
    )
    parser.add_argument(
        "--second_item_evidence_min_side",
        type=int,
        default=512,
        help="第二轮新增视觉证据图的最短边像素；只放大显示，不改变原图信息",
    )
    parser.add_argument(
        "--second_item_large_box_area_ratio",
        type=float,
        default=0.35,
        help="兼容旧命令；新视觉证据模式不再用单个大框触发第二轮",
    )
    parser.add_argument(
        "--second_item_border_margin",
        type=int,
        default=4,
        help="兼容旧命令；新视觉证据模式中不再使用",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.image_dir.exists() or not args.image_dir.is_dir():
        print(f"[ERROR] 图片目录不存在: {args.image_dir}", file=sys.stderr)
        return 1

    image_paths = collect_image_paths(args.image_dir, args.pattern, args.limit)
    if not image_paths:
        print(
            f"[ERROR] 未找到图片: directory={args.image_dir}, pattern={args.pattern}",
            file=sys.stderr,
        )
        return 1

    try:
        if args.prompt_mode == "multi":
            # 第一轮完全复用 single 的原版提示词和自然语言输出格式。
            prompt = load_prompt(args.prompt_file, "single原版第1轮提示词文件")
            round1_prompt = prompt
            round2_prompt = load_prompt(args.round2_prompt_file, "第2轮候选验证提示词文件")
            round3_prompt = load_prompt(args.round3_prompt_file, "第3轮兼容提示词文件")
            prevalidate_prompt_templates(round3_prompt_template=round3_prompt)
            record_prompt = (
                f"[Round1 exact single baseline]\n{prompt}\n\n"
                f"[Round2 independent A/B verification with new visual evidence]\n{round2_prompt}\n\n"
                f"[Round3 legacy compatibility; not called]\n{round3_prompt}"
            )
        else:
            prompt = load_prompt(args.prompt_file)
            round1_prompt = round2_prompt = round3_prompt = ""
            record_prompt = prompt
    except (FileNotFoundError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1

    try:
        ground_truth = load_ground_truth(args.ground_truth_json)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1

    try:
        backend_context = create_inference_backend(
            backend_name=args.backend,
            vllm_config_path=args.vllm_config_path,
            cursor_model=args.cursor_model,
            cursor_workspace=args.cursor_workspace,
            cursor_api_key=args.cursor_api_key,
            cursor_debug=args.cursor_debug,
        )
    except Exception as error:
        print(f"[ERROR] 推理后端初始化失败: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    case_results: list[dict[str, Any]] = []
    backend_metadata: dict[str, Any] = {}

    print(f"[INFO] 待处理图片数: {len(image_paths)}")
    print(f"[INFO] 推理后端: {args.backend}")
    print(f"[INFO] Prompt 模式: {args.prompt_mode}")
    print(f"[INFO] VLM 输入模式: {args.vlm_input_mode}")
    print(f"[INFO] 单图结果目录: {args.output_dir}")

    try:
        with backend_context as inference_backend:
            for case_id, image_path in enumerate(image_paths, start=1):
                source_id = image_path.stem
                ground_truth_count = lookup_ground_truth_count(ground_truth, image_path)
                print(f"[INFO] ({case_id}/{len(image_paths)}) 处理 {image_path.name} ...")

                try:
                    pipeline_result = run_pipeline(
                        image_path=image_path.resolve(),
                        yolo_model_path=args.yolo_model_path,
                        output_dir=args.output_dir,
                        imgsz=args.imgsz,
                        conf=args.conf,
                        padding=args.padding,
                        max_items=args.max_items,
                        max_tokens=args.max_tokens,
                        prompt=prompt,
                        prompt_mode=args.prompt_mode,
                        round1_prompt=round1_prompt,
                        round2_prompt=round2_prompt,
                        round3_prompt_template=round3_prompt,
                        vlm_image_mode=args.vlm_image_mode,
                        vlm_input_mode=args.vlm_input_mode,
                        annotated_extra_padding=args.annotated_extra_padding,
                        second_item_trigger_mode=args.second_item_trigger_mode,
                        second_item_duplicate_iou_threshold=args.second_item_duplicate_iou_threshold,
                        second_item_secondary_containment_threshold=args.second_item_secondary_containment_threshold,
                        second_item_context_scale=args.second_item_context_scale,
                        second_item_zoom_scale=args.second_item_zoom_scale,
                        second_item_evidence_min_side=args.second_item_evidence_min_side,
                        second_item_large_box_area_ratio=args.second_item_large_box_area_ratio,
                        second_item_border_margin=args.second_item_border_margin,
                        temperature=args.temperature,
                        disable_thinking=args.disable_thinking,
                        output_constraint_mode=args.output_constraint_mode,
                        inference_backend=inference_backend,
                        batch_index=case_id,
                        batch_total=len(image_paths),
                    )
                    case_result = build_case_result_from_pipeline(
                        case_id=case_id,
                        source_id=source_id,
                        pipeline_result=pipeline_result,
                        ground_truth_count=ground_truth_count,
                        prompt_mode=args.prompt_mode,
                    )
                except Exception as error:
                    error_message = f"{type(error).__name__}: {error}"
                    print(
                        f"[WARN] 图片 {image_path.name} 处理失败，继续下一张: {error_message}",
                        file=sys.stderr,
                    )
                    traceback.print_exc()
                    case_result = build_failed_case_result(
                        case_id=case_id,
                        source_id=source_id,
                        image_path=image_path.resolve(),
                        ground_truth_count=ground_truth_count,
                        error_message=error_message,
                        prompt_mode=args.prompt_mode,
                    )
                case_results.append(case_result)
            backend_metadata = inference_backend.runtime_metadata()
    except KeyboardInterrupt:
        print("\n[WARN] 用户中断，已保留当前已完成结果", file=sys.stderr)
    except Exception as error:
        print(
            f"[ERROR] 推理后端启动或运行失败: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        traceback.print_exc()
        return 1

    config: dict[str, Any] = {
        "image_dir": str(args.image_dir),
        "pattern": args.pattern,
        "limit": args.limit,
        "yolo_model_path": str(args.yolo_model_path),
        "output_dir": str(args.output_dir),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "padding": args.padding,
        "max_items": args.max_items,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "output_constraint_mode": args.output_constraint_mode,
        "vlm_input_mode": args.vlm_input_mode,
        "ground_truth_json": str(args.ground_truth_json) if args.ground_truth_json else None,
        "prompt_mode": args.prompt_mode,
        "vlm_image_mode": args.vlm_image_mode,
        "annotated_extra_padding": args.annotated_extra_padding,
        "second_item_trigger_mode": args.second_item_trigger_mode,
        "second_item_duplicate_iou_threshold": args.second_item_duplicate_iou_threshold,
        "second_item_secondary_containment_threshold": args.second_item_secondary_containment_threshold,
        "second_item_context_scale": args.second_item_context_scale,
        "second_item_zoom_scale": args.second_item_zoom_scale,
        "second_item_evidence_min_side": args.second_item_evidence_min_side,
        "second_item_large_box_area_ratio": args.second_item_large_box_area_ratio,
        "second_item_border_margin": args.second_item_border_margin,
        "inference_backend": args.backend,
        "backend_model": backend_metadata.get("backend_model"),
        "vllm_config_path": str(args.vllm_config_path) if args.vllm_config_path else None,
        "cursor_model": args.cursor_model if args.backend == "cursor" else None,
        "cursor_workspace": str(args.cursor_workspace) if args.backend == "cursor" else None,
        "cursor_api_key_source": backend_metadata.get("cursor_api_key_source"),
        "cursor_agent_id": backend_metadata.get("cursor_agent_id"),
        "cursor_agent_create_count": backend_metadata.get("cursor_agent_create_count"),
        "cursor_agent_send_count": backend_metadata.get("cursor_agent_send_count"),
        "cursor_agent_delete_count": backend_metadata.get("cursor_agent_delete_count"),
        "cursor_transport": backend_metadata.get("cursor_transport"),
        "cursor_cli_path": backend_metadata.get("cursor_cli_path"),
        "cursor_max_mode_off_requested": backend_metadata.get(
            "cursor_max_mode_off_requested"
        ),
        "output_constraint_mode_used": backend_metadata.get("output_constraint_mode_used"),
        "thinking_disable_state": {
            "thinking_disable_supported": backend_metadata.get("thinking_disable_supported"),
            "thinking_disable_fallback_logged": backend_metadata.get(
                "thinking_disable_fallback_logged", False
            ),
        },
        "record_detail_level": args.record_detail_level,
    }
    if args.prompt_mode == "multi":
        config.update(
            {
                "prompt_file": str(args.prompt_file),
                "round1_prompt_source": "prompt_file_exact_single_baseline",
                "round1_prompt_file_legacy_ignored": str(args.round1_prompt_file),
                "round2_prompt_file": str(args.round2_prompt_file),
                "round3_prompt_file": str(args.round3_prompt_file),
            }
        )
    else:
        config["prompt_file"] = str(args.prompt_file)

    try:
        record_dir = write_experiment_record(
            case_results=case_results,
            record_root=args.record_root,
            record_version=args.record_version,
            record_title=args.record_title,
            record_note=args.record_note,
            config=config,
            prompt=record_prompt,
            record_detail_level=args.record_detail_level,
        )
    except Exception as error:
        print(
            f"[WARN] 实验记录生成失败，但单图结果已保留: {error}",
            file=sys.stderr,
        )
        traceback.print_exc()
        return 1

    print("=" * 80)
    print("实验记录已生成")
    print("=" * 80)
    print(record_dir)
    return 0


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT_DIRECTORY)
    raise SystemExit(main())
