#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
按“图片大目录/订单编号/订单图片”结构运行订单级标准测试。

每个订单默认最多处理三张图片，复用一个推理后端实例，最终输出：

experiment_records/<version>/
├── result_summary.json
├── 实验结果.md
└── orders/<order_id>/
    ├── order_result.json
    └── 最多三张主 VLM 输入图
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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

from inference_backend import create_inference_backend
from order_result_writer import (
    build_order_result,
    evaluate_order,
    normalize_count,
    save_order_result,
    write_dataset_outputs,
)
from prompt_template import prevalidate_prompt_templates
from yolo_crop_vlm_pipeline import run_pipeline

DEFAULT_PROMPT_FILE = PIPELINE_DIR / "prompts" / "vlm_count_full_v1_1.txt"
DEFAULT_ROUND2_PROMPT_FILE = PIPELINE_DIR / "prompts" / "vlm_count_round2_careful_v1_1.txt"
DEFAULT_ROUND3_PROMPT_FILE = PIPELINE_DIR / "prompts" / "vlm_count_round3_arbitration_v1_1.txt"
DEFAULT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def natural_sort_key(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.name)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def load_prompt(path: Path, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在: {path}")
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"{label}为空: {path}")
    return content


def load_manifest(path: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"数据集清单不存在: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    orders = raw.get("orders") if isinstance(raw, dict) else None
    if not isinstance(orders, list):
        raise ValueError("manifest 顶层必须包含 orders 数组")

    order_sequence: list[str] = []
    manifest_map: dict[str, dict[str, Any]] = {}

    for index, item in enumerate(orders, start=1):
        if not isinstance(item, dict):
            print(f"[WARN] 跳过 manifest 第 {index} 条非对象记录", file=sys.stderr)
            continue
        order_id = str(item.get("order_id") or "").strip()
        if not order_id:
            print(f"[WARN] 跳过 manifest 第 {index} 条空订单编号", file=sys.stderr)
            continue
        if order_id in manifest_map:
            raise ValueError(f"manifest 中存在重复订单编号: {order_id}")

        video_urls = item.get("video_urls")
        if not isinstance(video_urls, list):
            video_urls = []

        ground_truth_count = normalize_count(item.get("ground_truth_count"))
        manifest_map[order_id] = {
            "order_id": order_id,
            "video_urls": [str(url) for url in video_urls if str(url).strip()],
            "ground_truth_count": ground_truth_count,
        }
        order_sequence.append(order_id)

    return order_sequence, manifest_map


def collect_order_directories(images_root: Path) -> dict[str, Path]:
    return {
        child.name: child
        for child in sorted(images_root.iterdir(), key=natural_sort_key)
        if child.is_dir() and not child.name.startswith(".")
    }


def collect_images(order_dir: Path | None, extensions: set[str]) -> list[Path]:
    if order_dir is None or not order_dir.is_dir():
        return []
    return sorted(
        [
            path
            for path in order_dir.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        ],
        key=natural_sort_key,
    )


def prepare_record_directory(
    record_root: Path,
    record_version: str,
    overwrite: bool,
) -> Path:
    record_dir = record_root / record_version
    if record_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"记录目录已存在: {record_dir}；需要覆盖时添加 --overwrite"
            )
        shutil.rmtree(record_dir)
    (record_dir / "orders").mkdir(parents=True, exist_ok=True)
    return record_dir


def pipeline_result_to_attempt(
    *,
    attempt_index: int,
    source_image_path: Path,
    pipeline_result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "attempt_index": attempt_index,
        "source_image_name": source_image_path.name,
        "source_image_path": str(source_image_path.resolve()),
        "prediction_count": pipeline_result.get(
            "final_count", pipeline_result.get("vlm_item_count")
        ),
        "prediction_text": pipeline_result.get("vlm_raw_answer"),
        "pipeline_ok": bool(pipeline_result.get("pipeline_ok", True)),
        "parse_ok": bool(
            pipeline_result.get(
                "final_output_parse_ok",
                pipeline_result.get("vlm_output_parse_ok", False),
            )
        ),
        "uncertain": bool(pipeline_result.get("final_uncertain", False)),
        "decision_rule": pipeline_result.get("decision_rule"),
        "yolo_fallback_applied": bool(
            pipeline_result.get("yolo_fallback_applied", False)
        ),
        "yolo_fallback_count": pipeline_result.get("yolo_fallback_count"),
        "yolo_fallback_source": pipeline_result.get("yolo_fallback_source"),
        "vlm_original_final_count": pipeline_result.get(
            "vlm_original_final_count"
        ),
        "vlm_original_final_uncertain": pipeline_result.get(
            "vlm_original_final_uncertain"
        ),
        "second_item_review_direction": pipeline_result.get("second_item_review_direction"),
        "second_item_verification_triggered": bool(
            pipeline_result.get("second_item_verification_triggered", False)
        ),
        "second_item_upgrade_applied": bool(
            pipeline_result.get("second_item_upgrade_applied", False)
        ),
        "second_item_downgrade_applied": bool(
            pipeline_result.get("second_item_downgrade_applied", False)
        ),
        "count_change_confirmation_triggered": bool(
            pipeline_result.get("count_change_confirmation_triggered", False)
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
        "second_item_risk_reasons": list(
            pipeline_result.get("second_item_risk_reasons") or []
        ),
        "internal_vlm_call_count": int(pipeline_result.get("vlm_call_count") or 0),
        "vlm_input_image_path": pipeline_result.get("vlm_input_image_path"),
        "raw_response": pipeline_result.get("vlm_raw_answer"),
        "all_detection_count": pipeline_result.get("all_detection_count"),
        "selected_detection_count": pipeline_result.get("selected_detection_count"),
        "included_detection_count": pipeline_result.get("included_detection_count"),
        "crop_box": pipeline_result.get("crop_box"),
        "error_message": None,
    }


def failed_attempt(
    attempt_index: int,
    source_image_path: Path,
    error: BaseException,
) -> dict[str, Any]:
    return {
        "attempt_index": attempt_index,
        "source_image_name": source_image_path.name,
        "source_image_path": str(source_image_path.resolve()),
        "prediction_count": None,
        "prediction_text": None,
        "pipeline_ok": False,
        "parse_ok": False,
        "uncertain": True,
        "decision_rule": "pipeline_exception",
        "internal_vlm_call_count": 0,
        "vlm_input_image_path": None,
        "raw_response": None,
        "all_detection_count": None,
        "selected_detection_count": None,
        "included_detection_count": None,
        "crop_box": None,
        "error_message": f"{type(error).__name__}: {error}",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "读取‘大目录/订单编号/图片’结构，每个订单最多处理三张图，"
            "生成订单级准确率记录"
        )
    )
    parser.add_argument("--images_root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--max_images_per_order", type=int, default=3)
    parser.add_argument(
        "--extensions",
        type=str,
        default="jpg,jpeg,png,webp,bmp",
        help="允许的图片扩展名，逗号分隔",
    )
    parser.add_argument("--order_limit", type=int, default=None)
    parser.add_argument(
        "--only_orders_with_images",
        action="store_true",
        help="只处理图片根目录中存在的订单；默认还会记录 manifest 中无图片的订单",
    )
    parser.add_argument(
        "--no_image_prediction",
        choices=["unresolved", "zero"],
        default="unresolved",
        help=(
            "订单没有任何输入图时的处理方式：unresolved记为无法判断；"
            "zero直接预测0。仅当上游保证无图等价于没有商品时才使用zero"
        ),
    )

    parser.add_argument(
        "--yolo_model_path",
        type=Path,
        default=Path("/home/xyj/vlm_product_count_cursor/yolo11x.pt"),
    )
    parser.add_argument(
        "--pipeline_output_root",
        type=Path,
        default=Path("work/order_pipeline_outputs"),
        help="压缩包内部单图流水线的临时输出目录",
    )
    parser.add_argument(
        "--keep_pipeline_outputs",
        action="store_true",
        help="保留每张图片的完整中间结果；默认复制主VLM输入图后清理",
    )

    parser.add_argument(
        "--backend",
        "--inference_backend",
        dest="backend",
        choices=["vllm", "cursor"],
        default="cursor",
    )
    parser.add_argument("--vllm_config_path", type=Path, default=None)
    parser.add_argument("--cursor_model", type=str, default="composer-2.5")
    parser.add_argument("--cursor_workspace", type=Path, default=Path("."))
    parser.add_argument("--cursor_api_key", type=str, default=None)
    parser.add_argument("--cursor_debug", action="store_true")

    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--padding", type=int, default=20)
    parser.add_argument("--max_items", type=int, default=3)
    parser.add_argument("--max_tokens", type=int, default=256)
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
        default="annotated_only",
    )
    parser.add_argument("--prompt_mode", choices=["single", "multi"], default="multi")
    parser.add_argument("--prompt_file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--round2_prompt_file", type=Path, default=DEFAULT_ROUND2_PROMPT_FILE)
    parser.add_argument("--round3_prompt_file", type=Path, default=DEFAULT_ROUND3_PROMPT_FILE)
    parser.add_argument(
        "--vlm_image_mode",
        choices=["raw_crop", "annotated_crop"],
        default="annotated_crop",
    )
    parser.add_argument("--annotated_extra_padding", type=int, default=12)
    parser.add_argument(
        "--second_item_trigger_mode",
        choices=["adaptive_bidirectional", "candidate_only", "risk_only", "always_on_one", "never"],
        default="adaptive_bidirectional",
    )
    parser.add_argument("--second_item_duplicate_iou_threshold", type=float, default=0.75)
    parser.add_argument(
        "--second_item_secondary_containment_threshold", type=float, default=0.80
    )
    parser.add_argument("--second_item_context_scale", type=float, default=1.6)
    parser.add_argument("--second_item_zoom_scale", type=float, default=2.5)
    parser.add_argument("--second_item_evidence_min_side", type=int, default=512)
    parser.add_argument("--second_item_large_box_area_ratio", type=float, default=0.35)
    parser.add_argument("--second_item_border_margin", type=int, default=4)

    parser.add_argument(
        "--record_root",
        type=Path,
        default=Path("work/experiment_records"),
    )
    parser.add_argument("--record_version", type=str, default="3.0")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.max_images_per_order <= 0 or args.max_images_per_order > 3:
        print("[ERROR] --max_images_per_order 必须在 1 到 3 之间", file=sys.stderr)
        return 1
    if not args.images_root.is_dir():
        print(f"[ERROR] 图片大目录不存在: {args.images_root}", file=sys.stderr)
        return 1
    if not args.yolo_model_path.is_file():
        print(f"[ERROR] YOLO 模型不存在: {args.yolo_model_path}", file=sys.stderr)
        return 1

    try:
        manifest_sequence, manifest_map = load_manifest(args.manifest)
        order_directories = collect_order_directories(args.images_root)
        record_dir = prepare_record_directory(
            args.record_root, args.record_version, args.overwrite
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"[ERROR] 初始化失败: {error}", file=sys.stderr)
        return 1

    extensions = {
        "." + token.strip().lower().lstrip(".")
        for token in args.extensions.split(",")
        if token.strip()
    }
    if not extensions:
        extensions = DEFAULT_EXTENSIONS

    if args.only_orders_with_images:
        order_ids = [order_id for order_id in order_directories]
    else:
        order_ids = list(manifest_sequence)
        for order_id in order_directories:
            if order_id not in manifest_map:
                order_ids.append(order_id)

    if args.order_limit is not None:
        order_ids = order_ids[: args.order_limit]

    try:
        prompt = load_prompt(args.prompt_file, "主提示词文件")
        if args.prompt_mode == "multi":
            round1_prompt = prompt
            round2_prompt = load_prompt(args.round2_prompt_file, "第二轮提示词文件")
            round3_prompt = load_prompt(args.round3_prompt_file, "第三轮提示词文件")
            prevalidate_prompt_templates(round3_prompt_template=round3_prompt)
        else:
            round1_prompt = round2_prompt = round3_prompt = ""
    except (OSError, ValueError) as error:
        print(f"[ERROR] 提示词加载失败: {error}", file=sys.stderr)
        return 1

    plan: dict[str, dict[str, Any]] = {}
    total_selected_images = 0
    for order_id in order_ids:
        order_dir = order_directories.get(order_id)
        all_images = collect_images(order_dir, extensions)
        selected_images = all_images[: args.max_images_per_order]
        total_selected_images += len(selected_images)
        plan[order_id] = {
            "order_dir": order_dir,
            "all_images": all_images,
            "selected_images": selected_images,
        }

    print("=" * 80)
    print("订单目录标准测试")
    print("=" * 80)
    print(f"图片根目录: {args.images_root}")
    print(f"manifest: {args.manifest}")
    print(f"订单数: {len(order_ids)}")
    print(f"实际送入流水线的图片数: {total_selected_images}")
    print(f"每个订单最多图片数: {args.max_images_per_order}")
    print(f"记录目录: {record_dir}")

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
        print(
            f"[ERROR] 推理后端初始化失败: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1

    all_order_results: list[dict[str, Any]] = []
    backend_metadata: dict[str, Any] = {}
    global_image_index = 0

    try:
        with backend_context as inference_backend:
            for order_index, order_id in enumerate(order_ids, start=1):
                manifest_item = manifest_map.get(order_id, {})
                order_dir = plan[order_id]["order_dir"]
                all_images: list[Path] = plan[order_id]["all_images"]
                selected_images: list[Path] = plan[order_id]["selected_images"]

                if order_dir is None:
                    input_status = "order_directory_missing"
                elif not all_images:
                    input_status = "no_supported_images"
                elif len(all_images) > args.max_images_per_order:
                    input_status = "processed_first_n_images"
                else:
                    input_status = "ok"

                print(
                    f"[INFO] 订单 {order_index}/{len(order_ids)}: {order_id}; "
                    f"图片 {len(selected_images)}/{len(all_images)}"
                )

                attempts: list[dict[str, Any]] = []
                for attempt_index, image_path in enumerate(selected_images, start=1):
                    global_image_index += 1
                    attempt_output_dir = (
                        args.pipeline_output_root
                        / args.record_version
                        / order_id
                        / f"attempt_{attempt_index:02d}"
                    )
                    attempt_output_dir.mkdir(parents=True, exist_ok=True)

                    print(
                        f"[INFO]   attempt {attempt_index}/{len(selected_images)}: "
                        f"{image_path.name}"
                    )
                    try:
                        pipeline_result = run_pipeline(
                            image_path=image_path.resolve(),
                            yolo_model_path=args.yolo_model_path.resolve(),
                            output_dir=attempt_output_dir,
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
                            batch_index=global_image_index,
                            batch_total=total_selected_images,
                        )
                        attempt = pipeline_result_to_attempt(
                            attempt_index=attempt_index,
                            source_image_path=image_path,
                            pipeline_result=pipeline_result,
                        )
                    except Exception as error:
                        print(
                            f"[WARN]   处理失败，继续下一张: "
                            f"{type(error).__name__}: {error}",
                            file=sys.stderr,
                        )
                        traceback.print_exc()
                        attempt = failed_attempt(attempt_index, image_path, error)
                    attempts.append(attempt)

                order_record_dir = record_dir / "orders" / order_id
                order_record_dir.mkdir(parents=True, exist_ok=True)
                result = build_order_result(
                    order_id=order_id,
                    source_order_dir=order_dir,
                    video_urls=list(manifest_item.get("video_urls") or []),
                    ground_truth_count=manifest_item.get("ground_truth_count"),
                    all_image_count=len(all_images),
                    selected_image_count=len(selected_images),
                    attempts=attempts,
                    order_dir=order_record_dir,
                    input_status=input_status,
                    max_images_per_order=args.max_images_per_order,
                )
                if not attempts and args.no_image_prediction == "zero":
                    evaluation = evaluate_order(
                        0, normalize_count(manifest_item.get("ground_truth_count"))
                    )
                    result["final_result"] = {
                        "prediction_count": 0,
                        "resolved": True,
                        "aggregation_rule": "no_selected_image_predict_zero",
                        "prediction_distribution": {"0": 1},
                        "supporting_attempts": [],
                        **evaluation,
                    }
                save_order_result(order_record_dir, result)
                all_order_results.append(result)

                if not args.keep_pipeline_outputs:
                    order_pipeline_dir = (
                        args.pipeline_output_root / args.record_version / order_id
                    )
                    if order_pipeline_dir.exists():
                        shutil.rmtree(order_pipeline_dir, ignore_errors=True)

            backend_metadata = inference_backend.runtime_metadata()
    except KeyboardInterrupt:
        print("\n[WARN] 用户中断，将汇总已完成订单", file=sys.stderr)
    except Exception as error:
        print(
            f"[ERROR] 推理后端运行失败: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        traceback.print_exc()
        return 1

    config = {
        "images_root": str(args.images_root),
        "manifest": str(args.manifest),
        "record_root": str(args.record_root),
        "record_version": args.record_version,
        "max_images_per_order": args.max_images_per_order,
        "extensions": sorted(extensions),
        "only_orders_with_images": args.only_orders_with_images,
        "no_image_prediction": args.no_image_prediction,
        "yolo_model_path": str(args.yolo_model_path),
        "pipeline_output_root": str(args.pipeline_output_root),
        "keep_pipeline_outputs": args.keep_pipeline_outputs,
        "backend": args.backend,
        "cursor_model": args.cursor_model if args.backend == "cursor" else None,
        "cursor_workspace": str(args.cursor_workspace) if args.backend == "cursor" else None,
        "prompt_mode": args.prompt_mode,
        "prompt_file": str(args.prompt_file),
        "round2_prompt_file": str(args.round2_prompt_file),
        "round3_prompt_file": str(args.round3_prompt_file),
        "vlm_input_mode": args.vlm_input_mode,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "padding": args.padding,
        "max_items": args.max_items,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "second_item_trigger_mode": args.second_item_trigger_mode,
    }

    summary_path, report_path = write_dataset_outputs(
        record_dir=record_dir,
        order_results=all_order_results,
        config=config,
        backend_metadata=backend_metadata,
    )

    if not args.keep_pipeline_outputs:
        version_pipeline_dir = args.pipeline_output_root / args.record_version
        if version_pipeline_dir.exists() and not any(version_pipeline_dir.iterdir()):
            version_pipeline_dir.rmdir()

    print("=" * 80)
    print("订单级实验记录已生成")
    print("=" * 80)
    print(f"汇总 JSON: {summary_path}")
    print(f"Markdown: {report_path}")
    print(f"订单记录: {record_dir / 'orders'}")
    return 0


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT_DIRECTORY)
    raise SystemExit(main())
