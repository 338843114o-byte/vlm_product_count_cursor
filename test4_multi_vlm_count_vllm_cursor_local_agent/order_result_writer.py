#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""订单目录批量测试的精简结果记录模块。"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

VALID_COUNTS = {0, 1, 2, 3}


def normalize_count(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    if count < 0:
        return None
    return min(count, 3)


def resolve_attempt_yolo_count(attempt: dict[str, Any]) -> int | None:
    """解析单张图的 YOLO 回退数量。

    优先使用实际用于构建裁剪区域的 selected_detection_count；字段缺失时
    再使用 included_detection_count 和 all_detection_count。数量统一压到 0/1/2/3，
    其中 3 表示三个或更多。
    """
    for field in (
        "selected_detection_count",
        "included_detection_count",
        "all_detection_count",
    ):
        raw_value = attempt.get(field)
        if raw_value is None:
            continue
        count = normalize_count(raw_value)
        if count is not None:
            return count
    return None


def parse_source_metadata(image_path: Path) -> dict[str, int | None]:
    """尽可能从文件名中提取 video/frame 编号；提取不到时返回 None。"""
    stem = image_path.stem

    def _extract(pattern: str) -> int | None:
        match = re.search(pattern, stem, flags=re.IGNORECASE)
        return int(match.group(1)) if match else None

    return {
        "video_index": _extract(r"(?:^|[_-])video[_-]?(\d+)(?:[_-]|$)"),
        "frame_index": _extract(r"(?:^|[_-])frame[_-]?(\d+)(?:[_-]|$)"),
    }


def is_valid_attempt(attempt: dict[str, Any]) -> bool:
    prediction_count = normalize_count(attempt.get("prediction_count"))
    if prediction_count not in VALID_COUNTS:
        return False

    # VLM 无法判断时，只要已成功取得 YOLO 回退数量，就将该次结果视为有效。
    if attempt.get("yolo_fallback_applied", False):
        return resolve_attempt_yolo_count(attempt) is not None

    return bool(
        attempt.get("pipeline_ok", False)
        and attempt.get("parse_ok", False)
        and not attempt.get("uncertain", False)
    )


def aggregate_order_attempts(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合同一订单最多三次结果。

    正常情况下仍优先使用有效 VLM 结果。若没有有效结果，或多帧结果互相
    冲突而无法形成最终数量，则回退到每张图的 YOLO 检测数量：先取众数，
    众数并列时取较大的数量，保证最终结果确定且可复现。
    """
    valid_attempts = [attempt for attempt in attempts if is_valid_attempt(attempt)]
    valid_counts = [
        normalize_count(attempt.get("prediction_count")) for attempt in valid_attempts
    ]
    counts = [int(count) for count in valid_counts if count is not None]

    distribution = Counter(counts)
    distribution_json = {
        str(count): frequency for count, frequency in sorted(distribution.items())
    }

    def _aggregate_yolo(reason: str) -> dict[str, Any] | None:
        yolo_pairs: list[tuple[int, int]] = []
        for attempt in attempts:
            yolo_count = resolve_attempt_yolo_count(attempt)
            if yolo_count is None:
                continue
            yolo_pairs.append((int(attempt["attempt_index"]), int(yolo_count)))

        if not yolo_pairs:
            return None

        yolo_distribution = Counter(count for _, count in yolo_pairs)
        top_frequency = max(yolo_distribution.values())
        tied_counts = sorted(
            count
            for count, frequency in yolo_distribution.items()
            if frequency == top_frequency
        )
        # 并列时取较大的 YOLO 数量，降低因遮挡漏检导致的少计。
        final_count = int(tied_counts[-1])
        supporting_attempts = [
            attempt_index
            for attempt_index, count in yolo_pairs
            if count == final_count
        ]
        yolo_distribution_json = {
            str(count): frequency
            for count, frequency in sorted(yolo_distribution.items())
        }
        tie_break_used = len(tied_counts) > 1
        return {
            "prediction_count": final_count,
            "resolved": True,
            "aggregation_rule": (
                f"{reason}_fallback_to_yolo_count_"
                + ("max_tiebreak" if tie_break_used else "majority")
            ),
            "prediction_distribution": distribution_json,
            "supporting_attempts": supporting_attempts,
            "yolo_fallback_applied": True,
            "yolo_fallback_count": final_count,
            "yolo_fallback_distribution": yolo_distribution_json,
            "yolo_fallback_source": "selected_detection_count",
            "yolo_fallback_tie_break": "max_count" if tie_break_used else None,
        }

    if not counts:
        yolo_result = _aggregate_yolo("no_valid_result")
        if yolo_result is not None:
            return yolo_result
        return {
            "prediction_count": None,
            "resolved": False,
            "aggregation_rule": "no_valid_result",
            "prediction_distribution": distribution_json,
            "supporting_attempts": [],
            "yolo_fallback_applied": False,
        }

    if len(counts) == 1:
        final_count = counts[0]
        return {
            "prediction_count": final_count,
            "resolved": True,
            "aggregation_rule": "single_valid_result",
            "prediction_distribution": distribution_json,
            "supporting_attempts": [valid_attempts[0]["attempt_index"]],
            "yolo_fallback_applied": bool(
                valid_attempts[0].get("yolo_fallback_applied", False)
            ),
            "yolo_fallback_count": (
                resolve_attempt_yolo_count(valid_attempts[0])
                if valid_attempts[0].get("yolo_fallback_applied", False)
                else None
            ),
        }

    top_count, top_frequency = distribution.most_common(1)[0]
    if top_frequency >= 2:
        supporting_attempts = [
            attempt["attempt_index"]
            for attempt in valid_attempts
            if normalize_count(attempt.get("prediction_count")) == top_count
        ]
        fallback_attempts = [
            attempt
            for attempt in valid_attempts
            if normalize_count(attempt.get("prediction_count")) == top_count
            and attempt.get("yolo_fallback_applied", False)
        ]
        return {
            "prediction_count": int(top_count),
            "resolved": True,
            "aggregation_rule": (
                "all_results_agree" if len(distribution) == 1 else "majority_vote"
            ),
            "prediction_distribution": distribution_json,
            "supporting_attempts": supporting_attempts,
            "yolo_fallback_applied": bool(fallback_attempts),
            "yolo_fallback_count": int(top_count) if fallback_attempts else None,
        }

    yolo_result = _aggregate_yolo("conflicting_results")
    if yolo_result is not None:
        return yolo_result

    return {
        "prediction_count": None,
        "resolved": False,
        "aggregation_rule": "conflicting_results",
        "prediction_distribution": distribution_json,
        "supporting_attempts": [],
        "yolo_fallback_applied": False,
    }


def evaluate_order(
    prediction_count: int | None,
    ground_truth_count: int | None,
) -> dict[str, Any]:
    if ground_truth_count is None:
        return {"correct": None, "error_type": "无标准答案"}
    if prediction_count is None:
        return {"correct": False, "error_type": "无法判断"}
    if prediction_count == ground_truth_count:
        return {"correct": True, "error_type": None}
    if prediction_count > ground_truth_count:
        return {"correct": False, "error_type": "多计"}
    return {"correct": False, "error_type": "少计"}


def _safe_stem(value: str, max_length: int = 80) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._\-\u4e00-\u9fff]+", "_", value).strip("._")
    return (cleaned or "image")[:max_length]


def copy_primary_vlm_image(
    attempt: dict[str, Any],
    order_dir: Path,
) -> str | None:
    source_value = attempt.get("vlm_input_image_path")
    if not source_value:
        return None

    source_path = Path(str(source_value))
    if not source_path.is_file():
        return None

    suffix = source_path.suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        suffix = ".jpg"

    source_name = Path(str(attempt.get("source_image_name") or "image")).stem
    filename = (
        f"attempt_{int(attempt['attempt_index']):02d}_"
        f"{_safe_stem(source_name)}{suffix}"
    )
    target_path = order_dir / filename
    shutil.copy2(source_path, target_path)
    return filename


def build_order_result(
    *,
    order_id: str,
    source_order_dir: Path | None,
    video_urls: list[str],
    ground_truth_count: int | None,
    all_image_count: int,
    selected_image_count: int,
    attempts: list[dict[str, Any]],
    order_dir: Path,
    input_status: str,
    max_images_per_order: int,
) -> dict[str, Any]:
    aggregation = aggregate_order_attempts(attempts)
    evaluation = evaluate_order(
        normalize_count(aggregation.get("prediction_count")),
        normalize_count(ground_truth_count),
    )

    compact_attempts: list[dict[str, Any]] = []
    for attempt in attempts:
        record_image = copy_primary_vlm_image(attempt, order_dir)
        source_meta = parse_source_metadata(Path(str(attempt["source_image_path"])))
        compact_attempts.append(
            {
                "attempt_index": int(attempt["attempt_index"]),
                "source_image_name": attempt.get("source_image_name"),
                "source_image_path": attempt.get("source_image_path"),
                "video_index": source_meta["video_index"],
                "frame_index": source_meta["frame_index"],
                "record_image": record_image,
                "prediction_count": normalize_count(attempt.get("prediction_count")),
                "prediction_text": attempt.get("prediction_text"),
                "valid": is_valid_attempt(attempt),
                "pipeline_ok": bool(attempt.get("pipeline_ok", False)),
                "parse_ok": bool(attempt.get("parse_ok", False)),
                "uncertain": bool(attempt.get("uncertain", False)),
                "decision_rule": attempt.get("decision_rule"),
                "yolo_fallback_applied": bool(
                    attempt.get("yolo_fallback_applied", False)
                ),
                "yolo_fallback_count": attempt.get("yolo_fallback_count"),
                "yolo_fallback_source": attempt.get("yolo_fallback_source"),
                "vlm_original_final_count": attempt.get(
                    "vlm_original_final_count"
                ),
                "vlm_original_final_uncertain": attempt.get(
                    "vlm_original_final_uncertain"
                ),
                "internal_vlm_call_count": int(
                    attempt.get("internal_vlm_call_count") or 0
                ),
                "raw_response": attempt.get("raw_response"),
                "all_detection_count": attempt.get("all_detection_count"),
                "selected_detection_count": attempt.get("selected_detection_count"),
                "included_detection_count": attempt.get("included_detection_count"),
                "crop_box": attempt.get("crop_box"),
                "error_message": attempt.get("error_message"),
            }
        )

    return {
        "order_id": order_id,
        "source_order_dir": str(source_order_dir) if source_order_dir else None,
        "video_urls": video_urls,
        "ground_truth_count": normalize_count(ground_truth_count),
        "input": {
            "status": input_status,
            "all_image_count": int(all_image_count),
            "selected_image_count": int(selected_image_count),
            "skipped_image_count": max(0, int(all_image_count - selected_image_count)),
            "max_images_per_order": int(max_images_per_order),
        },
        "attempts": compact_attempts,
        "final_result": {
            **aggregation,
            **evaluation,
        },
    }


def save_order_result(order_dir: Path, result: dict[str, Any]) -> Path:
    order_dir.mkdir(parents=True, exist_ok=True)
    output_path = order_dir / "order_result.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def _attempt_text(attempts: list[dict[str, Any]], index: int) -> str:
    if index >= len(attempts):
        return "—"
    attempt = attempts[index]
    if not attempt.get("valid"):
        return "失败"
    value = attempt.get("prediction_count")
    return "无法判断" if value is None else str(value)


def write_dataset_outputs(
    *,
    record_dir: Path,
    order_results: list[dict[str, Any]],
    config: dict[str, Any],
    backend_metadata: dict[str, Any],
) -> tuple[Path, Path]:
    record_dir.mkdir(parents=True, exist_ok=True)

    annotated = [r for r in order_results if r.get("ground_truth_count") is not None]
    resolved_annotated = [
        r for r in annotated if bool(r["final_result"].get("resolved"))
    ]
    correct = [r for r in annotated if r["final_result"].get("correct") is True]
    wrong_resolved = [
        r
        for r in annotated
        if r["final_result"].get("resolved")
        and r["final_result"].get("correct") is False
    ]
    unresolved = [r for r in annotated if not r["final_result"].get("resolved")]

    total_internal_calls = sum(
        int(attempt.get("internal_vlm_call_count") or 0)
        for result in order_results
        for attempt in result.get("attempts", [])
    )
    selected_images = sum(
        int(result.get("input", {}).get("selected_image_count") or 0)
        for result in order_results
    )

    accuracy = len(correct) / len(annotated) if annotated else 0.0
    resolved_accuracy = (
        len(correct) / len(resolved_annotated) if resolved_annotated else 0.0
    )

    summary = {
        "version": config.get("record_version"),
        "count_definition": {
            "0": "没有商品",
            "1": "一个商品",
            "2": "两个商品",
            "3": "三个或更多商品",
        },
        "order_metrics": {
            "total_orders": len(order_results),
            "annotated_orders": len(annotated),
            "unannotated_orders": len(order_results) - len(annotated),
            "correct_orders": len(correct),
            "incorrect_resolved_orders": len(wrong_resolved),
            "unresolved_orders": len(unresolved),
            "accuracy": round(accuracy, 6),
            "resolved_accuracy": round(resolved_accuracy, 6),
        },
        "error_metrics": {
            "overcount_orders": sum(
                1 for r in annotated if r["final_result"].get("error_type") == "多计"
            ),
            "undercount_orders": sum(
                1 for r in annotated if r["final_result"].get("error_type") == "少计"
            ),
            "unresolved_orders": len(unresolved),
            "orders_without_images": sum(
                1
                for r in order_results
                if r.get("input", {}).get("selected_image_count") == 0
            ),
        },
        "processing_metrics": {
            "selected_image_count": selected_images,
            "average_selected_images_per_order": round(
                selected_images / len(order_results), 6
            )
            if order_results
            else 0.0,
            "orders_with_0_images": sum(
                1 for r in order_results if len(r.get("attempts", [])) == 0
            ),
            "orders_with_1_image": sum(
                1 for r in order_results if len(r.get("attempts", [])) == 1
            ),
            "orders_with_2_images": sum(
                1 for r in order_results if len(r.get("attempts", [])) == 2
            ),
            "orders_with_3_images": sum(
                1 for r in order_results if len(r.get("attempts", [])) == 3
            ),
            "total_internal_vlm_calls": total_internal_calls,
        },
        "config": config,
        "backend": backend_metadata,
    }

    summary_path = record_dir / "result_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 订单目录商品数量识别实验",
        "",
        f"- 订单总数：{len(order_results)}",
        f"- 有标准答案订单：{len(annotated)}",
        f"- 判断正确：{len(correct)}",
        f"- 已解析但错误：{len(wrong_resolved)}",
        f"- 无法判断：{len(unresolved)}",
        f"- 总体准确率：{accuracy * 100:.2f}%",
        f"- 有效结果准确率：{resolved_accuracy * 100:.2f}%",
        "",
        "> 数量 3 表示三个或更多商品；总体准确率中无法判断按错误计入。",
        "",
        "| 订单编号 | 标准答案 | 输入图数 | 第1次 | 第2次 | 第3次 | 最终预测 | 聚合方式 | 是否正确 | 错误类型 | 订单记录 |",
        "|:--------|:--------:|:--------:|:------:|:------:|:------:|:--------:|:---------|:--------:|:--------|:---------|",
    ]

    for result in order_results:
        attempts = result.get("attempts", [])
        final_result = result["final_result"]
        prediction = final_result.get("prediction_count")
        prediction_text = "无法判断" if prediction is None else str(prediction)
        correct_value = final_result.get("correct")
        correct_text = "✅" if correct_value is True else ("❌" if correct_value is False else "—")
        error_text = final_result.get("error_type") or "—"
        order_id = str(result["order_id"])
        gt = result.get("ground_truth_count")
        gt_text = "—" if gt is None else str(gt)
        record_link = f"[查看](orders/{order_id}/order_result.json)"
        lines.append(
            "| "
            + " | ".join(
                [
                    order_id,
                    gt_text,
                    str(result.get("input", {}).get("selected_image_count", 0)),
                    _attempt_text(attempts, 0),
                    _attempt_text(attempts, 1),
                    _attempt_text(attempts, 2),
                    prediction_text,
                    str(final_result.get("aggregation_rule") or "—"),
                    correct_text,
                    error_text,
                    record_link,
                ]
            )
            + " |"
        )

    report_path = record_dir / "实验结果.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path, report_path
