"""YOLO 检测、规范裁剪、VLM 商品计数与结果保存。

保留的核心流程：
1. YOLO OBB 检测候选商品；
2. 根据置信度最高的若干检测框生成联合裁剪区域；
3. 保存原图、普通裁剪、仅红框整图、带框裁剪四张规范图片；
4. 支持单轮 Prompt，或“第一轮计数 + 风险驱动双向复审”的成本受控多轮 Prompt；
5. 保存单图 JSON 结果，供批量实验记录程序汇总。

multi 模式默认使用 adaptive_bidirectional：第一轮为1时只在存在可信第二候选时
防少计；第一轮为2时只在存在小框、高包含、高重叠、低置信度或候选簇不足等
多计风险时反向复核。第二轮不确定或失败时保留第一轮，减少结果波动。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
import os
import sys
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_DIRECTORY = PIPELINE_DIR.parent

if str(PROJECT_ROOT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIRECTORY))

from image_record_schema import strip_deprecated_image_fields_recursive
from prompt_template import render_prompt_template
from sample_image_workspace import SampleImageWorkspace
from inference_backend import (
    InferenceCallConfig,
    StructuredInferenceBackend,
    create_inference_backend,
)
from vlm_structured_client import (
    VlmInputMode,
    build_round_record_from_vlm_result,
    resolve_vlm_input_paths,
    resolve_inference_image_paths,
)

PromptMode = Literal["single", "multi"]
VlmImageMode = Literal["raw_crop", "annotated_crop"]

DEFAULT_PROMPT_PATH = PIPELINE_DIR / "prompts" / "vlm_count_full_v1_1.txt"
DEFAULT_ROUND1_PROMPT_PATH = PIPELINE_DIR / "prompts" / "vlm_count_round1_simple_v1_1.txt"
DEFAULT_ROUND2_PROMPT_PATH = PIPELINE_DIR / "prompts" / "vlm_count_round2_careful_v1_1.txt"
DEFAULT_ROUND3_PROMPT_PATH = PIPELINE_DIR / "prompts" / "vlm_count_round3_arbitration_v1_1.txt"

TARGET_CLASS_NAMES = {
    "bottle",
    "can",
    "box",
    "bag",
    "bucket",
    "strip",
    "undefined_pack",
    "occluded",
}


def _load_default_prompt() -> str:
    if DEFAULT_PROMPT_PATH.exists():
        return DEFAULT_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return ""


DEFAULT_PROMPT = _load_default_prompt()


def _resolve_vlm_input_mode(
    vlm_input_mode: str | None,
    vlm_image_mode: VlmImageMode,
) -> VlmInputMode:
    if vlm_input_mode:
        return vlm_input_mode  # type: ignore[return-value]
    if vlm_image_mode == "raw_crop":
        return "raw_only"
    return "annotated_only"


def _clip_box(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(0, min(x2, image_width))
    y2 = max(0, min(y2, image_height))
    if x2 <= x1:
        x2 = min(image_width, x1 + 1)
    if y2 <= y1:
        y2 = min(image_height, y1 + 1)
    return x1, y1, x2, y2


def _expand_box(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    padding: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return _clip_box(
        (x1 - padding, y1 - padding, x2 + padding, y2 + padding),
        image_width,
        image_height,
    )


def _run_yolo_predict_once(
    yolo_model: YOLO,
    image_path: Path,
    imgsz: int,
    conf: float,
) -> Any:
    results = yolo_model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=conf,
        verbose=False,
    )
    return results[0]


def extract_all_detections(yolo_result: Any) -> list[dict[str, Any]]:
    """从一次 YOLO 结果中提取有效 OBB 水平外接框。"""
    names = yolo_result.names
    detections: list[dict[str, Any]] = []
    if yolo_result.obb is None or len(yolo_result.obb) == 0:
        return detections

    xyxy_list = yolo_result.obb.xyxy.cpu().tolist()
    conf_list = yolo_result.obb.conf.cpu().tolist()
    cls_list = yolo_result.obb.cls.cpu().tolist()

    for index, (xyxy, score, cls_id_float) in enumerate(
        zip(xyxy_list, conf_list, cls_list),
        start=1,
    ):
        cls_id = int(cls_id_float)
        cls_name = str(names.get(cls_id, cls_id))
        if cls_name not in TARGET_CLASS_NAMES:
            continue
        x1, y1, x2, y2 = [int(round(value)) for value in xyxy]
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(
            {
                "det_index": index,
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": float(score),
                "xyxy": [x1, y1, x2, y2],
            }
        )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return detections


def build_boxed_full_image(
    original_image: Image.Image,
    included_detections: list[dict[str, Any]],
    line_thickness: int = 2,
) -> Image.Image:
    """仅绘制红色矩形框，不绘制类别、置信度或其它文字。"""
    rgb = original_image.convert("RGB")
    bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    image_height, image_width = bgr.shape[:2]

    for detection in included_detections:
        x1, y1, x2, y2 = detection["xyxy"]
        x1 = max(0, min(image_width - 1, int(round(x1))))
        y1 = max(0, min(image_height - 1, int(round(y1))))
        x2 = max(0, min(image_width, int(round(x2))))
        y2 = max(0, min(image_height, int(round(y2))))
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 0, 255), line_thickness)

    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def crop_boxed_full_image(
    boxed_full_image: Image.Image,
    crop_box: tuple[int, int, int, int],
) -> Image.Image:
    return boxed_full_image.crop(crop_box)


def boxes_intersect(
    box_a: list[int] | tuple[int, ...],
    box_b: list[int] | tuple[int, ...],
) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return min(ax2, bx2) > max(ax1, bx1) and min(ay2, by2) > max(ay1, by1)


def find_detections_intersecting_crop(
    all_detections: list[dict[str, Any]],
    raw_crop_box: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    return [
        detection
        for detection in all_detections
        if boxes_intersect(detection["xyxy"], raw_crop_box)
    ]


def build_included_detections(
    all_detections: list[dict[str, Any]],
    selected_detections: list[dict[str, Any]],
    raw_crop_box: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    included: dict[int, dict[str, Any]] = {
        detection["det_index"]: detection for detection in selected_detections
    }
    for detection in find_detections_intersecting_crop(all_detections, raw_crop_box):
        included[detection["det_index"]] = detection
    return list(included.values())


def build_annotated_crop_box(
    raw_crop_box: tuple[int, int, int, int],
    included_detections: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    annotated_extra_padding: int = 12,
) -> tuple[int, int, int, int]:
    rx1, ry1, rx2, ry2 = raw_crop_box
    all_x1 = [rx1]
    all_y1 = [ry1]
    all_x2 = [rx2]
    all_y2 = [ry2]

    for detection in included_detections:
        x1, y1, x2, y2 = detection["xyxy"]
        all_x1.append(x1)
        all_y1.append(y1)
        all_x2.append(x2)
        all_y2.append(y2)

    return _clip_box(
        (
            min(all_x1) - annotated_extra_padding,
            min(all_y1) - annotated_extra_padding,
            max(all_x2) + annotated_extra_padding,
            max(all_y2) + annotated_extra_padding,
        ),
        image_width,
        image_height,
    )


def _build_union_crop_box(
    detections: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    max_items: int = 2,
    padding: int = 20,
) -> tuple[tuple[int, int, int, int], list[dict[str, Any]], str | None]:
    selected = detections[:max_items]
    if not selected:
        margin_x = image_width // 4
        margin_y = image_height // 4
        fallback = _clip_box(
            (margin_x, margin_y, image_width - margin_x, image_height - margin_y),
            image_width,
            image_height,
        )
        return fallback, [], "no_detections_center_crop"

    union_box = (
        min(item["xyxy"][0] for item in selected),
        min(item["xyxy"][1] for item in selected),
        max(item["xyxy"][2] for item in selected),
        max(item["xyxy"][3] for item in selected),
    )
    return (
        _expand_box(union_box, image_width, image_height, padding),
        selected,
        None,
    )


def _call_count_round(
    *,
    round_num: int,
    round_type: str,
    prompt: str,
    image_paths: list[Path],
    inference_backend: StructuredInferenceBackend,
    call_config: InferenceCallConfig,
    structured_profile: str = "count",
) -> dict[str, Any]:
    round_call_config = replace(
        call_config,
        structured_profile=structured_profile,
    )
    inference_result = inference_backend.call_structured(
        prompt=prompt,
        image_paths=image_paths,
        call_config=round_call_config,
    )
    record = build_round_record_from_vlm_result(
        round_num=round_num,
        round_type=round_type,
        vlm_result=inference_result,
        input_image_paths=[str(path) for path in image_paths],
    )
    record["structured_profile"] = structured_profile
    return record

def _skipped_round(round_num: int, round_type: str, reason: str) -> dict[str, Any]:
    return {
        "round": round_num,
        "round_type": round_type,
        "triggered": False,
        "skipped": True,
        "skip_reason": reason,
        "raw_output": None,
        "normalized_text": "",
        "count": None,
        "uncertain": None,
        "output_parse_ok": True,
        "parse_ok": True,
        "pipeline_ok": True,
        "retry_count": 0,
        "input_image_paths": None,
        "structured_profile": "count",
        "relation": None,
        "evidence_types": [],
        "evidence": [],
        "evidence_count": 0,
    }


def _detection_xyxy(detection: dict[str, Any]) -> tuple[float, float, float, float]:
    values = detection.get("xyxy") or (0, 0, 0, 0)
    if len(values) != 4:
        return 0.0, 0.0, 0.0, 0.0
    return tuple(float(value) for value in values)  # type: ignore[return-value]


def _box_area(box: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _box_area(box_a) + _box_area(box_b) - intersection
    return intersection / union if union > 0 else 0.0


def _deduplicate_detection_candidates(
    detections: list[dict[str, Any]],
    *,
    duplicate_iou_threshold: float,
) -> list[dict[str, Any]]:
    """按置信度保留非高重叠候选，减少同一商品重复框带来的额外调用。"""
    representatives: list[dict[str, Any]] = []
    ordered = sorted(
        detections,
        key=lambda item: float(item.get("confidence") or 0.0),
        reverse=True,
    )
    for detection in ordered:
        box = _detection_xyxy(detection)
        if _box_area(box) <= 0:
            continue
        if any(
            _box_iou(box, _detection_xyxy(representative)) >= duplicate_iou_threshold
            for representative in representatives
        ):
            continue
        representatives.append(detection)
    return representatives


def _intersection_over_secondary(
    primary: tuple[float, float, float, float],
    secondary: tuple[float, float, float, float],
) -> float:
    px1, py1, px2, py2 = primary
    sx1, sy1, sx2, sy2 = secondary
    ix1 = max(px1, sx1)
    iy1 = max(py1, sy1)
    ix2 = min(px2, sx2)
    iy2 = min(py2, sy2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    secondary_area = _box_area(secondary)
    return intersection / secondary_area if secondary_area > 0 else 0.0


def _select_true_second_candidate(
    *,
    detections: list[dict[str, Any]],
    duplicate_iou_threshold: float,
    secondary_containment_threshold: float,
) -> dict[str, Any]:
    """从已有 YOLO 结果中选择可用于复审的候选 A/B。

    该步骤不调用模型。高 IoU 重复框先被合并；普通次框若几乎完全位于
    主框内部则不作为真实第二候选，``occluded`` 类允许在被主框包含时保留，
    但仍需具备有效面积且不能与主框近乎完全重合。
    """
    candidates = _deduplicate_detection_candidates(
        detections,
        duplicate_iou_threshold=duplicate_iou_threshold,
    )
    if len(candidates) < 2:
        return {
            "found": False,
            "reason": "fewer_than_two_distinct_detection_candidates",
            "distinct_detection_cluster_count": len(candidates),
            "candidate_a": candidates[0] if candidates else None,
            "candidate_b": None,
            "metrics": {},
        }

    primary = candidates[0]
    primary_box = _detection_xyxy(primary)
    primary_area = _box_area(primary_box)
    accepted: list[tuple[int, float, dict[str, Any], dict[str, float | str]]] = []

    for secondary in candidates[1:]:
        secondary_box = _detection_xyxy(secondary)
        secondary_area = _box_area(secondary_box)
        if primary_area <= 0 or secondary_area <= 0:
            continue

        iou = _box_iou(primary_box, secondary_box)
        containment = _intersection_over_secondary(primary_box, secondary_box)
        area_ratio = secondary_area / primary_area
        class_name = str(secondary.get("class_name") or "").lower()

        # 与主框近乎完全重合时仍视为同一商品重复框。
        if iou >= duplicate_iou_threshold:
            continue

        if class_name == "occluded":
            # 遮挡候选即使位于主框内部，也可能代表只露出局部的第二件商品。
            # 排除极小噪声和几乎完全重合的框。
            if area_ratio < 0.015:
                continue
            priority = 3
            reason = "distinct_occluded_candidate"
        else:
            # 普通类别必须至少有一部分明显脱离主框，避免把瓶盖、标签或局部框
            # 误当成第二件商品。
            if containment >= secondary_containment_threshold:
                continue
            if area_ratio < 0.06:
                continue
            priority = 2
            reason = "secondary_candidate_not_contained_by_primary"

        metrics: dict[str, float | str] = {
            "iou_with_candidate_a": round(iou, 6),
            "containment_in_candidate_a": round(containment, 6),
            "area_ratio_to_candidate_a": round(area_ratio, 6),
            "selection_reason": reason,
        }
        accepted.append(
            (
                priority,
                float(secondary.get("confidence") or 0.0),
                secondary,
                metrics,
            )
        )

    if not accepted:
        return {
            "found": False,
            "reason": "no_geometrically_independent_secondary_candidate",
            "distinct_detection_cluster_count": len(candidates),
            "candidate_a": primary,
            "candidate_b": None,
            "metrics": {},
        }

    accepted.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, secondary, metrics = accepted[0]
    return {
        "found": True,
        "reason": metrics["selection_reason"],
        "distinct_detection_cluster_count": len(candidates),
        "candidate_a": primary,
        "candidate_b": secondary,
        "metrics": metrics,
    }



def _select_reverse_review_candidate(
    *,
    detections: list[dict[str, Any]],
    duplicate_iou_threshold: float,
    force_review: bool = False,
) -> dict[str, Any]:
    """为“第一轮=2”的反向复核选择最可疑的候选对。

    与正向的 1→2 触发不同，反向复核关注第二候选是否可能只是同一商品
    的局部、非商品或低质量检测。只有出现明确风险信号时才触发，避免所有
    第一轮=2的图片都额外调用一次模型。
    """
    candidates = _deduplicate_detection_candidates(
        detections,
        duplicate_iou_threshold=duplicate_iou_threshold,
    )
    if len(candidates) < 2:
        return {
            "found": False,
            "requires_recount": True,
            "reason": "round1_two_but_fewer_than_two_detection_clusters",
            "distinct_detection_cluster_count": len(candidates),
            "candidate_a": candidates[0] if candidates else None,
            "candidate_b": None,
            "metrics": {
                "risk_reasons": ["detection_cluster_count_less_than_round1_count"],
            },
        }

    primary = candidates[0]
    primary_box = _detection_xyxy(primary)
    primary_area = _box_area(primary_box)
    primary_confidence = float(primary.get("confidence") or 0.0)
    assessed: list[tuple[float, float, dict[str, Any], dict[str, Any]]] = []

    for secondary in candidates[1:]:
        secondary_box = _detection_xyxy(secondary)
        secondary_area = _box_area(secondary_box)
        if primary_area <= 0 or secondary_area <= 0:
            continue

        iou = _box_iou(primary_box, secondary_box)
        containment = _intersection_over_secondary(primary_box, secondary_box)
        area_ratio = secondary_area / primary_area
        secondary_confidence = float(secondary.get("confidence") or 0.0)
        confidence_ratio = (
            secondary_confidence / primary_confidence if primary_confidence > 0 else 1.0
        )

        risk_reasons: list[str] = []
        risk_score = 0.0
        if area_ratio < 0.18:
            risk_reasons.append("secondary_too_small")
            risk_score += 3.0
        if containment >= 0.60:
            risk_reasons.append("secondary_mostly_inside_primary")
            risk_score += 3.0
        if iou >= 0.25:
            risk_reasons.append("candidate_boxes_overlap_high")
            risk_score += 2.0
        if confidence_ratio < 0.60:
            risk_reasons.append("secondary_confidence_much_lower")
            risk_score += 1.0

        # force_review 用于第一轮自己声明 uncertain 的情况。此时即使几何风险
        # 不明显，也选择置信度最高的第二候选做一次复核。
        if force_review and not risk_reasons:
            risk_reasons.append("round1_uncertain_force_review")
            risk_score = 0.5

        metrics: dict[str, Any] = {
            "iou_with_candidate_a": round(iou, 6),
            "containment_in_candidate_a": round(containment, 6),
            "area_ratio_to_candidate_a": round(area_ratio, 6),
            "candidate_a_confidence": round(primary_confidence, 6),
            "candidate_b_confidence": round(secondary_confidence, 6),
            "confidence_ratio_to_candidate_a": round(confidence_ratio, 6),
            "risk_reasons": risk_reasons,
        }
        assessed.append((risk_score, secondary_confidence, secondary, metrics))

    risky = [item for item in assessed if item[0] > 0]
    if not risky:
        return {
            "found": False,
            "requires_recount": False,
            "reason": "round1_two_candidates_geometry_consistent",
            "distinct_detection_cluster_count": len(candidates),
            "candidate_a": primary,
            "candidate_b": None,
            "metrics": {},
        }

    risky.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, secondary, metrics = risky[0]
    return {
        "found": True,
        "requires_recount": False,
        "reason": "round1_two_reverse_review_risk",
        "distinct_detection_cluster_count": len(candidates),
        "candidate_a": primary,
        "candidate_b": secondary,
        "metrics": metrics,
    }

def _expand_box_by_scale(
    box: tuple[float, float, float, float],
    *,
    image_width: int,
    image_height: int,
    scale: float,
    minimum_padding: int = 12,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    target_width = max(width * max(1.0, scale), width + 2 * minimum_padding)
    target_height = max(height * max(1.0, scale), height + 2 * minimum_padding)
    return _clip_box(
        (
            int(round(cx - target_width / 2.0)),
            int(round(cy - target_height / 2.0)),
            int(round(cx + target_width / 2.0)),
            int(round(cy + target_height / 2.0)),
        ),
        image_width,
        image_height,
    )


def _union_detection_boxes(
    detection_a: dict[str, Any],
    detection_b: dict[str, Any],
) -> tuple[float, float, float, float]:
    ax1, ay1, ax2, ay2 = _detection_xyxy(detection_a)
    bx1, by1, bx2, by2 = _detection_xyxy(detection_b)
    return min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)


def _resize_image_min_side(image: Image.Image, minimum_side: int) -> Image.Image:
    if minimum_side <= 0:
        return image
    width, height = image.size
    current_min = min(width, height)
    if current_min >= minimum_side or current_min <= 0:
        return image
    scale = minimum_side / float(current_min)
    target = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    return image.resize(target, Image.Resampling.LANCZOS)


def _draw_candidate_boxes(
    image: Image.Image,
    *,
    crop_box: tuple[int, int, int, int],
    candidate_a: dict[str, Any],
    candidate_b: dict[str, Any],
) -> Image.Image:
    """在临时复审图上用红/蓝框和 A/B 标记候选，不影响四张规范图片。"""
    marked = image.convert("RGB").copy()
    draw = ImageDraw.Draw(marked)
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_box
    crop_width = max(1, crop_x2 - crop_x1)
    crop_height = max(1, crop_y2 - crop_y1)
    scale_x = marked.width / float(crop_width)
    scale_y = marked.height / float(crop_height)
    line_width = max(3, int(round(min(marked.size) * 0.008)))

    def draw_one(detection: dict[str, Any], label: str, color: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = _detection_xyxy(detection)
        local = (
            int(round((x1 - crop_x1) * scale_x)),
            int(round((y1 - crop_y1) * scale_y)),
            int(round((x2 - crop_x1) * scale_x)),
            int(round((y2 - crop_y1) * scale_y)),
        )
        draw.rectangle(local, outline=color, width=line_width)
        label_x = max(0, local[0] + line_width)
        label_y = max(0, local[1] + line_width)
        # 使用 PIL 默认字体，仅在临时证据图中标注 A/B。
        draw.text((label_x, label_y), label, fill=color, stroke_width=1, stroke_fill=(255, 255, 255))

    draw_one(candidate_a, "A", (255, 0, 0))
    draw_one(candidate_b, "B", (0, 80, 255))
    return marked


def _generate_second_item_visual_evidence(
    *,
    original_image: Image.Image,
    candidate_a: dict[str, Any],
    candidate_b: dict[str, Any],
    output_dir: Path,
    image_stem: str,
    context_scale: float,
    zoom_scale: float,
    minimum_side: int,
) -> dict[str, Any]:
    """从原图重新裁出第二轮专用的新视觉证据图。

    生成三张 PNG：无框联合上下文、A/B 标注关系图、候选 B 局部放大图。
    这些图片都不是第一轮使用的带框裁剪 JPEG。
    """
    image_width, image_height = original_image.size
    output_dir.mkdir(parents=True, exist_ok=True)

    union_box = _union_detection_boxes(candidate_a, candidate_b)
    context_box = _expand_box_by_scale(
        union_box,
        image_width=image_width,
        image_height=image_height,
        scale=context_scale,
        minimum_padding=20,
    )
    candidate_b_box = _expand_box_by_scale(
        _detection_xyxy(candidate_b),
        image_width=image_width,
        image_height=image_height,
        scale=zoom_scale,
        minimum_padding=24,
    )

    raw_context = original_image.crop(context_box).convert("RGB")
    raw_context = _resize_image_min_side(raw_context, minimum_side)
    marked_context = _draw_candidate_boxes(
        raw_context,
        crop_box=context_box,
        candidate_a=candidate_a,
        candidate_b=candidate_b,
    )

    candidate_b_zoom = original_image.crop(candidate_b_box).convert("RGB")
    candidate_b_zoom = _resize_image_min_side(candidate_b_zoom, minimum_side)
    candidate_b_zoom = _draw_candidate_boxes(
        candidate_b_zoom,
        crop_box=candidate_b_box,
        candidate_a=candidate_a,
        candidate_b=candidate_b,
    )

    paths = {
        "second_item_context_raw": output_dir / f"{image_stem}_second_item_context_raw.png",
        "second_item_candidates_ab": output_dir / f"{image_stem}_second_item_candidates_ab.png",
        "second_item_candidate_b_zoom": output_dir / f"{image_stem}_second_item_candidate_b_zoom.png",
    }
    raw_context.save(paths["second_item_context_raw"], format="PNG")
    marked_context.save(paths["second_item_candidates_ab"], format="PNG")
    candidate_b_zoom.save(paths["second_item_candidate_b_zoom"], format="PNG")

    existing_paths = [path for path in paths.values() if path.is_file() and path.stat().st_size > 0]
    return {
        "available": len(existing_paths) == len(paths),
        "paths": [str(path) for path in existing_paths],
        "debug_images": {key: str(value) for key, value in paths.items() if value.is_file()},
        "context_box": list(context_box),
        "candidate_b_zoom_box": list(candidate_b_box),
    }


def run_multi_round_vlm_count(
    *,
    round1_image_paths: list[Path],
    round1_prompt: str,
    round2_prompt: str,
    round3_prompt_template: str,
    inference_backend: StructuredInferenceBackend,
    call_config: InferenceCallConfig,
    original_image: Image.Image,
    output_dir: Path,
    image_stem: str,
    included_detections: list[dict[str, Any]] | None = None,
    second_item_trigger_mode: str = "adaptive_bidirectional",
    second_item_duplicate_iou_threshold: float = 0.75,
    second_item_secondary_containment_threshold: float = 0.80,
    second_item_context_scale: float = 1.6,
    second_item_zoom_scale: float = 2.5,
    second_item_evidence_min_side: int = 512,
) -> dict[str, Any]:
    """第一轮计数 + 风险驱动的双向第二轮复核。

    新逻辑只在“第二轮有机会改变结论”时调用：
    1. 第一轮=1：只有存在几何上可信的第二候选时，复核是否应从1升级为2；
    2. 第一轮=2：只有第二候选存在小框、高包含、高重叠、低置信度等风险，
       或检测候选簇不足2个时，复核是否应从2降为1；
    3. A/B 局部关系不能直接改写整图数量；任何 1↔2 的改判都必须再经过完整图独立重数确认；
    4. 第二轮或完整图确认解析失败/不确定时，一律保留第一轮结果，避免随机波动；
    5. 第一轮=0或3时不使用仅能判断A/B关系的第二轮。
    """
    del round3_prompt_template

    round1_call_config = replace(
        call_config,
        prompt_mode="single",
        structured_profile="count",
    )
    round1 = _call_count_round(
        round_num=1,
        round_type="single_baseline_count",
        prompt=round1_prompt,
        image_paths=round1_image_paths,
        inference_backend=inference_backend,
        call_config=round1_call_config,
        structured_profile="count",
    )
    round2 = _skipped_round(2, "second_item_verify", "round1_not_processed")
    round2["structured_profile"] = "second_item_verify"
    round3 = _skipped_round(3, "legacy_arbitration", "adaptive_rule_no_round3")

    r1_ok = bool(round1.get("output_parse_ok"))
    r1_count = round1.get("count")
    r1_uncertain = bool(round1.get("uncertain"))
    round1_calls = 1 + int(round1.get("retry_count") or 0)

    final_count: int | None = None
    final_uncertain = True
    decision_resolved = False
    output_parse_ok = False
    decision_rule = "not_decided"
    conflict_reason: list[str] = []
    round2_triggered = False
    review_direction: str | None = None
    upgrade_applied = False
    downgrade_applied = False
    relation: str | None = None
    evidence_types: list[str] = []
    evidence: list[str] = []
    evidence_count = 0
    candidate_assessment: dict[str, Any] = {
        "found": False,
        "reason": "not_evaluated",
        "distinct_detection_cluster_count": 0,
        "candidate_a": None,
        "candidate_b": None,
        "metrics": {},
    }
    visual_evidence: dict[str, Any] = {
        "available": False,
        "paths": [],
        "debug_images": {},
        "context_box": None,
        "candidate_b_zoom_box": None,
    }
    visual_evidence_error: str | None = None
    second_item_verification_error: str | None = None
    vlm_call_count = round1_calls
    round2_input_paths: list[str] | None = None
    round3_input_paths: list[str] | None = None
    count_change_confirmation_triggered = False
    count_change_confirmation_count: int | None = None
    count_change_confirmation_uncertain: bool | None = None
    count_change_confirmation_error: str | None = None

    if not r1_ok or r1_count is None:
        decision_rule = "single_baseline_parse_failed_unresolved"
        conflict_reason.append("round1_parse_failed")
        round2 = _skipped_round(2, "second_item_verify", "round1_parse_failed")
        round2["structured_profile"] = "second_item_verify"
    elif second_item_trigger_mode == "never":
        final_count = int(r1_count)
        final_uncertain = r1_uncertain
        decision_resolved = not r1_uncertain
        output_parse_ok = True
        decision_rule = "single_baseline_second_round_disabled"
        round2 = _skipped_round(2, "second_item_verify", "second_item_trigger_mode_never")
        round2["structured_profile"] = "second_item_verify"
    elif int(r1_count) in (0, 3):
        final_count = int(r1_count)
        final_uncertain = r1_uncertain
        decision_resolved = not r1_uncertain
        output_parse_ok = True
        decision_rule = "single_baseline_outside_pair_review_keep_round1"
        round2 = _skipped_round(2, "second_item_verify", "round1_count_not_one_or_two")
        round2["structured_profile"] = "second_item_verify"
    elif int(r1_count) == 1:
        if second_item_trigger_mode == "risk_only":
            final_count = 1
            final_uncertain = r1_uncertain
            decision_resolved = not r1_uncertain
            output_parse_ok = True
            decision_rule = "single_one_forward_review_disabled_by_risk_only"
            round2 = _skipped_round(2, "second_item_verify", "risk_only_mode")
            round2["structured_profile"] = "second_item_verify"
        else:
            review_direction = "upgrade_1_to_2"
            candidate_assessment = _select_true_second_candidate(
                detections=list(included_detections or []),
                duplicate_iou_threshold=second_item_duplicate_iou_threshold,
                secondary_containment_threshold=second_item_secondary_containment_threshold,
            )
            candidate_a = candidate_assessment.get("candidate_a")
            candidate_b = candidate_assessment.get("candidate_b")

            if not candidate_assessment.get("found") or not candidate_a or not candidate_b:
                final_count = 1
                final_uncertain = False
                decision_resolved = True
                output_parse_ok = True
                decision_rule = "single_one_no_credible_second_candidate_keep_one"
                round2 = _skipped_round(
                    2,
                    "second_item_verify",
                    str(candidate_assessment.get("reason") or "no_true_second_candidate"),
                )
                round2["structured_profile"] = "second_item_verify"
            else:
                try:
                    visual_evidence = _generate_second_item_visual_evidence(
                        original_image=original_image,
                        candidate_a=candidate_a,
                        candidate_b=candidate_b,
                        output_dir=output_dir,
                        image_stem=image_stem,
                        context_scale=second_item_context_scale,
                        zoom_scale=second_item_zoom_scale,
                        minimum_side=second_item_evidence_min_side,
                    )
                except Exception as error:
                    visual_evidence_error = f"{type(error).__name__}: {error}"

                if not visual_evidence.get("available"):
                    final_count = 1
                    final_uncertain = False
                    decision_resolved = True
                    output_parse_ok = True
                    decision_rule = "single_one_visual_evidence_unavailable_keep_one"
                    round2 = _skipped_round(2, "second_item_verify", "visual_evidence_failed")
                    round2["structured_profile"] = "second_item_verify"
                else:
                    evidence_paths = [Path(path) for path in visual_evidence.get("paths") or []]
                    round2_input_paths = [str(path) for path in evidence_paths]
                    effective_round2_prompt = (
                        f"{round2_prompt.rstrip()}\n\n"
                        "【本轮复核目标：检查是否漏掉第二件商品】\n"
                        "三张图依次为无框联合上下文、A/B标注图、候选B局部放大图。\n"
                        "只有B确实具有可售卖商品的独立主体时，才能判为两个独立实体。"
                    )
                    round2_call_config = replace(
                        call_config,
                        prompt_mode="multi",
                        structured_profile="second_item_verify",
                    )
                    round2_triggered = True
                    try:
                        round2 = _call_count_round(
                            round_num=2,
                            round_type="forward_second_item_verify",
                            prompt=effective_round2_prompt,
                            image_paths=evidence_paths,
                            inference_backend=inference_backend,
                            call_config=round2_call_config,
                            structured_profile="second_item_verify",
                        )
                    except Exception as error:
                        second_item_verification_error = f"{type(error).__name__}: {error}"
                        vlm_call_count += 1
                        final_count = 1
                        final_uncertain = False
                        decision_resolved = True
                        output_parse_ok = True
                        decision_rule = "forward_round2_exception_keep_one"
                        conflict_reason.append("round2_exception")
                        round2 = _skipped_round(2, "forward_second_item_verify", "round2_exception")
                        round2.update({
                            "triggered": True,
                            "skipped": False,
                            "pipeline_ok": False,
                            "output_parse_ok": False,
                            "parse_ok": False,
                            "error": second_item_verification_error,
                            "parse_error": second_item_verification_error,
                            "input_image_paths": round2_input_paths,
                            "structured_profile": "second_item_verify",
                        })
                    else:
                        vlm_call_count += 1 + int(round2.get("retry_count") or 0)
                        relation = round2.get("relation")
                        evidence_types = list(round2.get("evidence_types") or [])
                        evidence = list(round2.get("evidence") or [])
                        evidence_count = int(round2.get("evidence_count") or len(evidence_types))
                        r2_ok = bool(round2.get("output_parse_ok"))
                        r2_uncertain = bool(round2.get("uncertain"))
                        pair_upgrade_supported = bool(
                            r2_ok
                            and relation == "two_independent_entities"
                            and not r2_uncertain
                            and evidence_count >= 2
                        )

                        # 局部 A/B 复核只能证明候选对可能独立，不能直接代表整张图的
                        # 商品总数。因此，只有局部复核支持升级时，才额外执行一次
                        # 完整图独立重数；完整图也明确给出 2 或 3，才真正改变数量。
                        if pair_upgrade_supported:
                            count_change_confirmation_triggered = True
                            round3_input_paths = [str(path) for path in round1_image_paths]
                            confirmation_prompt = (
                                "请独立重新判断整张当前图片中人物手里实际拿着的商品总数量，"
                                "不要参考上一轮的数量或候选A/B关系。\n"
                                "必须检查整张图，而不是只看某个局部。先排除手、手腕、衣物、"
                                "穿戴物、背景物体、反光，以及同一商品的瓶盖、封口、折叠和局部结构。\n"
                                "只有能够在整张图中追踪到可售卖商品的独立主体时才计数。\n"
                                "请输出严格JSON：{\"count\":2,\"uncertain\":false}\n"
                                "count只能是0、1、2、3，3表示三个或更多；不要输出其他内容。"
                            )
                            confirmation_config = replace(
                                call_config,
                                prompt_mode="multi",
                                structured_profile="count",
                            )
                            try:
                                round3 = _call_count_round(
                                    round_num=3,
                                    round_type="forward_full_image_count_confirmation",
                                    prompt=confirmation_prompt,
                                    image_paths=round1_image_paths,
                                    inference_backend=inference_backend,
                                    call_config=confirmation_config,
                                    structured_profile="count",
                                )
                            except Exception as error:
                                count_change_confirmation_error = f"{type(error).__name__}: {error}"
                                vlm_call_count += 1
                                final_count = 1
                                final_uncertain = False
                                decision_resolved = True
                                output_parse_ok = True
                                decision_rule = "forward_full_image_confirmation_exception_keep_one"
                                conflict_reason.append("round3_confirmation_exception")
                                round3 = _skipped_round(
                                    3,
                                    "forward_full_image_count_confirmation",
                                    "round3_exception",
                                )
                                round3.update({
                                    "triggered": True,
                                    "skipped": False,
                                    "pipeline_ok": False,
                                    "output_parse_ok": False,
                                    "parse_ok": False,
                                    "error": count_change_confirmation_error,
                                    "parse_error": count_change_confirmation_error,
                                    "input_image_paths": round3_input_paths,
                                    "structured_profile": "count",
                                })
                            else:
                                vlm_call_count += 1 + int(round3.get("retry_count") or 0)
                                r3_ok = bool(round3.get("output_parse_ok"))
                                r3_count = round3.get("count")
                                r3_uncertain = bool(round3.get("uncertain"))
                                count_change_confirmation_count = (
                                    int(r3_count) if r3_count is not None else None
                                )
                                count_change_confirmation_uncertain = r3_uncertain
                                upgrade_applied = bool(
                                    r3_ok
                                    and r3_count is not None
                                    and int(r3_count) in (2, 3)
                                    and not r3_uncertain
                                )
                                final_count = int(r3_count) if upgrade_applied else 1
                                final_uncertain = False
                                decision_resolved = True
                                output_parse_ok = True
                                if upgrade_applied:
                                    decision_rule = "full_image_confirmed_upgrade_one_to_multiple"
                                    conflict_reason.append(
                                        "pair_independent_and_full_image_confirmed_multiple"
                                    )
                                elif not r3_ok:
                                    decision_rule = "forward_full_image_confirmation_parse_failed_keep_one"
                                elif r3_uncertain:
                                    decision_rule = "forward_full_image_confirmation_uncertain_keep_one"
                                else:
                                    decision_rule = "forward_full_image_confirmation_not_multiple_keep_one"
                        else:
                            final_count = 1
                            final_uncertain = False
                            decision_resolved = True
                            output_parse_ok = True
                            if not r2_ok:
                                decision_rule = "forward_round2_parse_failed_keep_one"
                            elif relation == "uncertain" or r2_uncertain:
                                decision_rule = "forward_round2_uncertain_keep_one"
                            elif relation == "two_independent_entities" and evidence_count < 2:
                                decision_rule = "forward_round2_insufficient_evidence_keep_one"
                            else:
                                decision_rule = "forward_round2_not_independent_keep_one"
    else:
        # 第一轮=2：只在存在明确多计风险时反向复核。
        if second_item_trigger_mode in ("candidate_only", "always_on_one"):
            final_count = 2
            final_uncertain = r1_uncertain
            decision_resolved = not r1_uncertain
            output_parse_ok = True
            decision_rule = "single_two_reverse_review_disabled_by_mode"
            round2 = _skipped_round(2, "second_item_verify", "mode_has_no_reverse_review")
            round2["structured_profile"] = "second_item_verify"
        else:
            review_direction = "downgrade_2_to_1"
            candidate_assessment = _select_reverse_review_candidate(
                detections=list(included_detections or []),
                duplicate_iou_threshold=second_item_duplicate_iou_threshold,
                force_review=r1_uncertain,
            )
            candidate_a = candidate_assessment.get("candidate_a")
            candidate_b = candidate_assessment.get("candidate_b")

            if candidate_assessment.get("requires_recount"):
                # 第一轮说有2件，但几何去重后连两个候选簇都没有，这是强风险信号。
                # 使用相同图像独立重数一次；仅在第二轮明确、稳定地给出1时降级。
                recount_prompt = (
                    "请独立重新判断当前图片中人物手里实际拿着的商品数量，不要参考任何上一轮结论。\n"
                    "重点排除手、手腕、衣物、穿戴物、背景物体，以及同一商品的瓶盖、封口、折叠、反光和局部结构。\n"
                    "只有能看到可售卖商品的独立主体时才计数。\n"
                    "请输出严格JSON：{\"count\":1,\"uncertain\":false}\n"
                    "count只能是0、1、2、3，3表示三个或更多；不要输出其他内容。"
                )
                recount_config = replace(
                    call_config,
                    prompt_mode="multi",
                    structured_profile="count",
                )
                round2_triggered = True
                round2_input_paths = [str(path) for path in round1_image_paths]
                try:
                    round2 = _call_count_round(
                        round_num=2,
                        round_type="reverse_independent_recount",
                        prompt=recount_prompt,
                        image_paths=round1_image_paths,
                        inference_backend=inference_backend,
                        call_config=recount_config,
                        structured_profile="count",
                    )
                except Exception as error:
                    second_item_verification_error = f"{type(error).__name__}: {error}"
                    vlm_call_count += 1
                    final_count = 2
                    final_uncertain = False
                    decision_resolved = True
                    output_parse_ok = True
                    decision_rule = "reverse_recount_exception_keep_two"
                    conflict_reason.append("round2_exception")
                    round2 = _skipped_round(2, "reverse_independent_recount", "round2_exception")
                    round2.update({
                        "triggered": True,
                        "skipped": False,
                        "pipeline_ok": False,
                        "output_parse_ok": False,
                        "parse_ok": False,
                        "error": second_item_verification_error,
                        "parse_error": second_item_verification_error,
                        "input_image_paths": round2_input_paths,
                        "structured_profile": "count",
                    })
                else:
                    vlm_call_count += 1 + int(round2.get("retry_count") or 0)
                    r2_ok = bool(round2.get("output_parse_ok"))
                    r2_count = round2.get("count")
                    r2_uncertain = bool(round2.get("uncertain"))
                    downgrade_applied = bool(
                        r2_ok and r2_count is not None and int(r2_count) == 1 and not r2_uncertain
                    )
                    final_count = 1 if downgrade_applied else 2
                    final_uncertain = False
                    decision_resolved = True
                    output_parse_ok = True
                    decision_rule = (
                        "reverse_recount_confirmed_downgrade_two_to_one"
                        if downgrade_applied
                        else "reverse_recount_not_confirmed_keep_two"
                    )
                    if downgrade_applied:
                        conflict_reason.append("round1_two_but_recount_one")
            elif not candidate_assessment.get("found") or not candidate_a or not candidate_b:
                final_count = 2
                final_uncertain = False
                decision_resolved = True
                output_parse_ok = True
                decision_rule = "single_two_no_reverse_risk_keep_two"
                round2 = _skipped_round(
                    2,
                    "second_item_verify",
                    str(candidate_assessment.get("reason") or "no_reverse_risk"),
                )
                round2["structured_profile"] = "second_item_verify"
            else:
                try:
                    visual_evidence = _generate_second_item_visual_evidence(
                        original_image=original_image,
                        candidate_a=candidate_a,
                        candidate_b=candidate_b,
                        output_dir=output_dir,
                        image_stem=image_stem,
                        context_scale=second_item_context_scale,
                        zoom_scale=second_item_zoom_scale,
                        minimum_side=second_item_evidence_min_side,
                    )
                except Exception as error:
                    visual_evidence_error = f"{type(error).__name__}: {error}"

                if not visual_evidence.get("available"):
                    final_count = 2
                    final_uncertain = False
                    decision_resolved = True
                    output_parse_ok = True
                    decision_rule = "single_two_visual_evidence_unavailable_keep_two"
                    round2 = _skipped_round(2, "second_item_verify", "visual_evidence_failed")
                    round2["structured_profile"] = "second_item_verify"
                else:
                    evidence_paths = [Path(path) for path in visual_evidence.get("paths") or []]
                    round2_input_paths = [str(path) for path in evidence_paths]
                    effective_round2_prompt = (
                        f"{round2_prompt.rstrip()}\n\n"
                        "【本轮复核目标：检查第一轮是否把非商品或同一商品局部多算成第二件】\n"
                        "三张图依次为无框联合上下文、A/B标注图、候选B局部放大图。\n"
                        "若B是手部、穿戴物、背景物体、包装局部或与A属于同一商品，应输出same_entity。\n"
                        "不要因为存在两个检测框就保留两件商品。"
                    )
                    round2_call_config = replace(
                        call_config,
                        prompt_mode="multi",
                        structured_profile="second_item_verify",
                    )
                    round2_triggered = True
                    try:
                        round2 = _call_count_round(
                            round_num=2,
                            round_type="reverse_second_item_verify",
                            prompt=effective_round2_prompt,
                            image_paths=evidence_paths,
                            inference_backend=inference_backend,
                            call_config=round2_call_config,
                            structured_profile="second_item_verify",
                        )
                    except Exception as error:
                        second_item_verification_error = f"{type(error).__name__}: {error}"
                        vlm_call_count += 1
                        final_count = 2
                        final_uncertain = False
                        decision_resolved = True
                        output_parse_ok = True
                        decision_rule = "reverse_round2_exception_keep_two"
                        conflict_reason.append("round2_exception")
                        round2 = _skipped_round(2, "reverse_second_item_verify", "round2_exception")
                        round2.update({
                            "triggered": True,
                            "skipped": False,
                            "pipeline_ok": False,
                            "output_parse_ok": False,
                            "parse_ok": False,
                            "error": second_item_verification_error,
                            "parse_error": second_item_verification_error,
                            "input_image_paths": round2_input_paths,
                            "structured_profile": "second_item_verify",
                        })
                    else:
                        vlm_call_count += 1 + int(round2.get("retry_count") or 0)
                        relation = round2.get("relation")
                        evidence_types = list(round2.get("evidence_types") or [])
                        evidence = list(round2.get("evidence") or [])
                        evidence_count = int(round2.get("evidence_count") or len(evidence_types))
                        r2_ok = bool(round2.get("output_parse_ok"))
                        r2_uncertain = bool(round2.get("uncertain"))
                        pair_merge_supported = bool(
                            r2_ok and relation == "same_entity" and not r2_uncertain
                        )
                        cluster_count = int(
                            candidate_assessment.get("distinct_detection_cluster_count") or 0
                        )

                        # same_entity 只说明 A/B 这一对候选可合并，不能直接推出整张图
                        # 只有一个商品。仅当去重后正好只有两个候选簇，并且完整图
                        # 独立重数也明确为1时，才允许执行 2→1。若还有第三个候选簇，
                        # 即使 A/B 属于同一商品，也仍保留总数2。
                        if pair_merge_supported and cluster_count == 2:
                            count_change_confirmation_triggered = True
                            round3_input_paths = [str(path) for path in round1_image_paths]
                            confirmation_prompt = (
                                "请独立重新判断整张当前图片中人物手里实际拿着的商品总数量，"
                                "不要参考上一轮的数量或候选A/B关系。\n"
                                "必须查看整张图，确认是否除某个重复框或商品局部之外，仍存在其他独立商品。\n"
                                "先排除手、手腕、衣物、穿戴物、背景物体、反光，以及同一商品的"
                                "瓶盖、封口、折叠和局部结构。\n"
                                "只有能够在整张图中追踪到可售卖商品的独立主体时才计数。\n"
                                "请输出严格JSON：{\"count\":1,\"uncertain\":false}\n"
                                "count只能是0、1、2、3，3表示三个或更多；不要输出其他内容。"
                            )
                            confirmation_config = replace(
                                call_config,
                                prompt_mode="multi",
                                structured_profile="count",
                            )
                            try:
                                round3 = _call_count_round(
                                    round_num=3,
                                    round_type="reverse_full_image_count_confirmation",
                                    prompt=confirmation_prompt,
                                    image_paths=round1_image_paths,
                                    inference_backend=inference_backend,
                                    call_config=confirmation_config,
                                    structured_profile="count",
                                )
                            except Exception as error:
                                count_change_confirmation_error = f"{type(error).__name__}: {error}"
                                vlm_call_count += 1
                                final_count = 2
                                final_uncertain = False
                                decision_resolved = True
                                output_parse_ok = True
                                decision_rule = "reverse_full_image_confirmation_exception_keep_two"
                                conflict_reason.append("round3_confirmation_exception")
                                round3 = _skipped_round(
                                    3,
                                    "reverse_full_image_count_confirmation",
                                    "round3_exception",
                                )
                                round3.update({
                                    "triggered": True,
                                    "skipped": False,
                                    "pipeline_ok": False,
                                    "output_parse_ok": False,
                                    "parse_ok": False,
                                    "error": count_change_confirmation_error,
                                    "parse_error": count_change_confirmation_error,
                                    "input_image_paths": round3_input_paths,
                                    "structured_profile": "count",
                                })
                            else:
                                vlm_call_count += 1 + int(round3.get("retry_count") or 0)
                                r3_ok = bool(round3.get("output_parse_ok"))
                                r3_count = round3.get("count")
                                r3_uncertain = bool(round3.get("uncertain"))
                                count_change_confirmation_count = (
                                    int(r3_count) if r3_count is not None else None
                                )
                                count_change_confirmation_uncertain = r3_uncertain
                                downgrade_applied = bool(
                                    r3_ok
                                    and r3_count is not None
                                    and int(r3_count) == 1
                                    and not r3_uncertain
                                )
                                final_count = 1 if downgrade_applied else 2
                                final_uncertain = False
                                decision_resolved = True
                                output_parse_ok = True
                                if downgrade_applied:
                                    decision_rule = "full_image_confirmed_downgrade_two_to_one"
                                    conflict_reason.append(
                                        "pair_same_and_full_image_confirmed_single"
                                    )
                                elif not r3_ok:
                                    decision_rule = "reverse_full_image_confirmation_parse_failed_keep_two"
                                elif r3_uncertain:
                                    decision_rule = "reverse_full_image_confirmation_uncertain_keep_two"
                                else:
                                    decision_rule = "reverse_full_image_confirmation_not_single_keep_two"
                        else:
                            downgrade_applied = False
                            final_count = 2
                            final_uncertain = False
                            decision_resolved = True
                            output_parse_ok = True
                            if not r2_ok:
                                decision_rule = "reverse_round2_parse_failed_keep_two"
                            elif relation == "uncertain" or r2_uncertain:
                                decision_rule = "reverse_round2_uncertain_keep_two"
                            elif pair_merge_supported and cluster_count > 2:
                                decision_rule = "pair_same_but_other_clusters_exist_keep_two"
                            elif relation == "two_independent_entities":
                                decision_rule = "reverse_round2_confirmed_independent_keep_two"
                            else:
                                decision_rule = "reverse_round2_no_full_image_downgrade_keep_two"

    pipeline_ok = bool(round1.get("pipeline_ok", True))
    return {
        "mode": "adaptive_bidirectional_second_round",
        "final_count": final_count,
        "final_uncertain": final_uncertain,
        "decision_resolved": decision_resolved,
        "output_parse_ok": output_parse_ok,
        "parse_ok": output_parse_ok,
        "pipeline_ok": pipeline_ok,
        "decision_rule": decision_rule,
        "vlm_call_count": vlm_call_count,
        "conflict": bool(conflict_reason),
        "conflict_reason": conflict_reason,
        "round1_input_image_paths": [str(path) for path in round1_image_paths],
        "round2_input_image_paths": round2_input_paths,
        "round3_input_image_paths": round3_input_paths,
        "expanded_crop_triggered": False,
        "expanded_crop_box": None,
        "second_item_review_direction": review_direction,
        "second_item_risk_triggered": bool(
            candidate_assessment.get("found") or candidate_assessment.get("requires_recount")
        ),
        "second_item_risk_reasons": list(
            (candidate_assessment.get("metrics") or {}).get("risk_reasons") or
            ([candidate_assessment.get("reason")] if candidate_assessment.get("reason") else [])
        ),
        "distinct_detection_cluster_count": int(
            candidate_assessment.get("distinct_detection_cluster_count") or 0
        ),
        "second_item_trigger_mode": second_item_trigger_mode,
        "second_item_candidate_found": bool(candidate_assessment.get("found")),
        "second_item_candidate_reason": candidate_assessment.get("reason"),
        "second_item_candidate_a": candidate_assessment.get("candidate_a"),
        "second_item_candidate_b": candidate_assessment.get("candidate_b"),
        "second_item_candidate_metrics": candidate_assessment.get("metrics") or {},
        "second_item_new_visual_evidence_available": bool(visual_evidence.get("available")),
        "second_item_new_visual_evidence_paths": list(visual_evidence.get("paths") or []),
        "second_item_new_visual_evidence_context_box": visual_evidence.get("context_box"),
        "second_item_candidate_b_zoom_box": visual_evidence.get("candidate_b_zoom_box"),
        "second_item_visual_evidence_error": visual_evidence_error,
        "second_item_verification_error": second_item_verification_error,
        "debug_images": dict(visual_evidence.get("debug_images") or {}),
        "second_item_verification_triggered": round2_triggered,
        "second_item_relation": relation,
        "second_item_evidence_types": evidence_types,
        "second_item_evidence": evidence,
        "second_item_evidence_count": evidence_count,
        "second_item_upgrade_applied": upgrade_applied,
        "second_item_downgrade_applied": downgrade_applied,
        "count_change_confirmation_triggered": count_change_confirmation_triggered,
        "count_change_confirmation_count": count_change_confirmation_count,
        "count_change_confirmation_uncertain": count_change_confirmation_uncertain,
        "count_change_confirmation_error": count_change_confirmation_error,
        "round1": round1,
        "round2": round2,
        "round3": round3,
    }

def _find_last_round_output(multi_result: dict[str, Any]) -> tuple[Any, str, Any, Any]:
    for key in ("round3", "round2", "round1"):
        record = multi_result.get(key) or {}
        if record.get("skipped"):
            continue
        if record.get("raw_output") is not None or record.get("normalized_text"):
            return (
                record.get("raw_output"),
                record.get("normalized_text") or "",
                record.get("finish_reason"),
                record.get("output_truncated"),
            )
    return None, "", None, None


def _ask_vlm_count_with_retries(
    *,
    inference_backend: StructuredInferenceBackend,
    call_config: InferenceCallConfig,
    image_paths: list[Path],
    prompt: str,
) -> tuple[str, bool, int | None, Any, list[dict[str, Any]]]:
    result = inference_backend.call_structured(
        prompt=prompt.strip() if prompt else DEFAULT_PROMPT,
        image_paths=image_paths,
        call_config=call_config,
    )
    parse_ok = bool(result.get("output_parse_ok", result.get("parse_ok")))
    item_count = result.get("count")
    normalized_text = result.get("normalized_text") or ""
    parsed_answer: Any = (
        {"count": item_count, "uncertain": result.get("uncertain")}
        if parse_ok
        else normalized_text
    )
    attempts = [
        {
            "attempt_index": result.get("attempt_index", 0),
            "raw_answer": result.get("raw_output"),
            "normalized_text": normalized_text,
            "parse_ok": parse_ok,
            "item_count": item_count,
            "uncertain": result.get("uncertain"),
            "parsed_answer": parsed_answer,
            "error": result.get("error"),
            "retry_count": result.get("retry_count", 0),
            "pipeline_ok": result.get("pipeline_ok", True),
            "finish_reason": result.get("finish_reason"),
            "output_truncated": result.get("output_truncated"),
            "input_image_paths": result.get("input_image_paths"),
            "constraint_mode": result.get("constraint_mode"),
        }
    ]
    return normalized_text, parse_ok, item_count, parsed_answer, attempts

def run_pipeline(
    image_path: Path,
    yolo_model_path: Path,
    output_dir: Path,
    imgsz: int,
    conf: float,
    padding: int,
    max_items: int,
    max_tokens: int,
    prompt: str = "",
    prompt_mode: PromptMode = "single",
    round1_prompt: str = "",
    round2_prompt: str = "",
    round3_prompt_template: str = "",
    vlm_image_mode: VlmImageMode = "annotated_crop",
    vlm_input_mode: str | None = None,
    annotated_extra_padding: int = 12,
    second_item_trigger_mode: str = "adaptive_bidirectional",
    second_item_duplicate_iou_threshold: float = 0.75,
    second_item_secondary_containment_threshold: float = 0.80,
    second_item_context_scale: float = 1.6,
    second_item_zoom_scale: float = 2.5,
    second_item_evidence_min_side: int = 512,
    second_item_large_box_area_ratio: float = 0.35,
    second_item_border_margin: int = 4,
    temperature: float = 0.0,
    disable_thinking: bool = True,
    output_constraint_mode: str = "auto",
    experiment_root: Path | None = None,
    save_debug_images: bool = False,
    inference_backend: StructuredInferenceBackend | None = None,
    backend_name: str = "vllm",
    vllm_config_path: Path | None = None,
    cursor_model: str = "composer-2.5",
    cursor_workspace: Path = Path("."),
    cursor_api_key: str | None = None,
    cursor_debug: bool = False,
    batch_index: int | None = None,
    batch_total: int | None = None,
    **_ignored_legacy_accuracy_options: Any,
) -> dict[str, Any]:
    """执行基础 YOLO 裁剪 + 图像推理商品计数流水线。"""
    if inference_backend is None:
        created_backend = create_inference_backend(
            backend_name=backend_name,  # type: ignore[arg-type]
            vllm_config_path=vllm_config_path,
            cursor_model=cursor_model,
            cursor_workspace=cursor_workspace,
            cursor_api_key=cursor_api_key,
            cursor_debug=cursor_debug,
        )
        with created_backend as active_backend:
            return run_pipeline(
                image_path=image_path,
                yolo_model_path=yolo_model_path,
                output_dir=output_dir,
                imgsz=imgsz,
                conf=conf,
                padding=padding,
                max_items=max_items,
                max_tokens=max_tokens,
                prompt=prompt,
                prompt_mode=prompt_mode,
                round1_prompt=round1_prompt,
                round2_prompt=round2_prompt,
                round3_prompt_template=round3_prompt_template,
                vlm_image_mode=vlm_image_mode,
                vlm_input_mode=vlm_input_mode,
                annotated_extra_padding=annotated_extra_padding,
                second_item_trigger_mode=second_item_trigger_mode,
                second_item_duplicate_iou_threshold=second_item_duplicate_iou_threshold,
                second_item_secondary_containment_threshold=second_item_secondary_containment_threshold,
                second_item_context_scale=second_item_context_scale,
                second_item_zoom_scale=second_item_zoom_scale,
                second_item_evidence_min_side=second_item_evidence_min_side,
                second_item_large_box_area_ratio=second_item_large_box_area_ratio,
                second_item_border_margin=second_item_border_margin,
                temperature=temperature,
                disable_thinking=disable_thinking,
                output_constraint_mode=output_constraint_mode,
                experiment_root=experiment_root,
                save_debug_images=save_debug_images,
                inference_backend=active_backend,
                batch_index=batch_index,
                batch_total=batch_total,
                **_ignored_legacy_accuracy_options,
            )

    call_config = InferenceCallConfig(
        max_tokens=max_tokens,
        temperature=temperature,
        disable_thinking=disable_thinking,
        output_constraint_mode=output_constraint_mode,
        vlm_input_mode=_resolve_vlm_input_mode(vlm_input_mode, vlm_image_mode),
        prompt_mode=prompt_mode,
        batch_index=batch_index,
        batch_total=batch_total,
        current_file_name=image_path.name,
    )
    backend_metadata = inference_backend.runtime_metadata()

    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")
    if not yolo_model_path.exists():
        raise FileNotFoundError(f"YOLO 模型不存在: {yolo_model_path}")
    if max_items <= 0:
        raise ValueError("max_items 必须大于 0")

    original_image = Image.open(image_path).convert("RGB")
    image_width, image_height = original_image.size

    yolo_model = YOLO(str(yolo_model_path))
    yolo_result = _run_yolo_predict_once(yolo_model, image_path, imgsz, conf)
    all_detections = extract_all_detections(yolo_result)

    raw_crop_box, selected_detections, raw_crop_fallback = _build_union_crop_box(
        all_detections,
        image_width,
        image_height,
        max_items=max_items,
        padding=padding,
    )
    included_detections = build_included_detections(
        all_detections,
        selected_detections,
        raw_crop_box,
    )
    final_crop_box = build_annotated_crop_box(
        raw_crop_box,
        included_detections,
        image_width,
        image_height,
        annotated_extra_padding,
    )
    boxed_full_image = build_boxed_full_image(original_image, included_detections)

    output_dir.mkdir(parents=True, exist_ok=True)
    # 清理同名样本上一次运行遗留的第二轮临时证据图，避免误读旧结果。
    for stale_name in (
        f"{image_path.stem}_second_item_context_raw.png",
        f"{image_path.stem}_second_item_candidates_ab.png",
        f"{image_path.stem}_second_item_candidate_b_zoom.png",
    ):
        stale_path = output_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    workspace = SampleImageWorkspace(
        sample_dir=output_dir,
        stem=image_path.stem,
        experiment_root=(experiment_root or output_dir).resolve(),
        input_image_path=image_path,
        save_debug_images=save_debug_images,
    )
    legacy_removed = workspace.prepare_output_directory()
    workspace.save_canonical_images(
        source_image_path=image_path,
        original_image=original_image,
        boxed_full_image=boxed_full_image,
        crop_box=final_crop_box,
        crop_boxed_full_image_fn=crop_boxed_full_image,
    )

    normal_crop_path = workspace.path_for_image_key("normal_crop")
    boxed_crop_path = workspace.path_for_image_key("boxed_crop")
    resolved_vlm_input_mode = _resolve_vlm_input_mode(vlm_input_mode, vlm_image_mode)
    backend_name = backend_metadata.get("inference_backend") or getattr(
        inference_backend, "backend_name", None
    )
    vlm_input_paths = resolve_vlm_input_paths(
        vlm_input_mode=resolved_vlm_input_mode,
        raw_crop_path=normal_crop_path,
        annotated_crop_path=boxed_crop_path,
    )
    inference_image_paths = resolve_inference_image_paths(
        prompt_mode=prompt_mode,
        inference_backend_name=backend_name,
        vlm_input_mode=resolved_vlm_input_mode,
        raw_crop_path=normal_crop_path,
        annotated_crop_path=boxed_crop_path,
    )
    # multi 的第一轮必须与原版 single 完全一致：Cursor 下只发送带框裁剪图。
    single_baseline_image_paths = resolve_inference_image_paths(
        prompt_mode="single",
        inference_backend_name=backend_name,
        vlm_input_mode=resolved_vlm_input_mode,
        raw_crop_path=normal_crop_path,
        annotated_crop_path=boxed_crop_path,
    )
    effective_primary_input_paths = (
        single_baseline_image_paths if prompt_mode == "multi" else inference_image_paths
    )
    vlm_input_image_paths = [str(path) for path in effective_primary_input_paths]

    result: dict[str, Any] = {
        "success": True,
        "image_path": str(image_path),
        "yolo_model_path": str(yolo_model_path),
        "base_url": backend_metadata.get("base_url"),
        "served_model_name": backend_metadata.get("served_model_name"),
        "inference_backend": backend_metadata.get("inference_backend"),
        "backend_model": backend_metadata.get("backend_model"),
        "cursor_model": backend_metadata.get("cursor_model"),
        "cursor_workspace": backend_metadata.get("cursor_workspace"),
        "cursor_agent_id": backend_metadata.get("cursor_agent_id"),
        "prompt_mode": prompt_mode,
        "vlm_image_mode": vlm_image_mode,
        "vlm_input_mode": resolved_vlm_input_mode,
        "disable_thinking": disable_thinking,
        "output_constraint_mode_requested": output_constraint_mode,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "annotated_extra_padding": annotated_extra_padding,
        "all_detection_count": len(all_detections),
        "num_yolo_detections": len(all_detections),
        "selected_detection_count": len(selected_detections),
        "num_selected_detections": len(selected_detections),
        "included_detection_count": len(included_detections),
        "selected_detections": selected_detections,
        "included_detections": included_detections,
        "raw_crop_box": list(raw_crop_box),
        "annotated_crop_box": list(final_crop_box),
        "crop_box": list(final_crop_box),
        "crop_box_xyxy": list(raw_crop_box),
        "vlm_input_image_path": vlm_input_image_paths[0],
        "vlm_input_image_paths": vlm_input_image_paths,
        "legacy_images_removed": legacy_removed,
        "sample_output_dir": str(output_dir.resolve()),
    }
    if raw_crop_fallback:
        result["raw_crop_fallback_reason"] = raw_crop_fallback

    if prompt_mode == "multi":
        effective_round1_prompt = prompt.strip() or DEFAULT_PROMPT
        if not effective_round1_prompt or not round2_prompt.strip():
            raise ValueError("多轮模式必须提供原版single提示词和第2轮候选验证提示词")
        multi_result = run_multi_round_vlm_count(
            round1_image_paths=single_baseline_image_paths,
            round1_prompt=effective_round1_prompt,
            round2_prompt=round2_prompt,
            round3_prompt_template=round3_prompt_template,
            inference_backend=inference_backend,
            call_config=call_config,
            original_image=original_image,
            output_dir=output_dir,
            image_stem=image_path.stem,
            included_detections=included_detections,
            second_item_trigger_mode=second_item_trigger_mode,
            second_item_duplicate_iou_threshold=second_item_duplicate_iou_threshold,
            second_item_secondary_containment_threshold=second_item_secondary_containment_threshold,
            second_item_context_scale=second_item_context_scale,
            second_item_zoom_scale=second_item_zoom_scale,
            second_item_evidence_min_side=second_item_evidence_min_side,
        )
        # 当 VLM 最终无法形成确定结论时，回退到 YOLO 实际选中的候选框数量。
        # selected_detections 是用于构建手部商品裁剪区域的高置信候选，
        # 相比 all_detections 更不容易混入裁剪区域之外的检测框。
        yolo_fallback_count = min(max(len(selected_detections), 0), 3)
        yolo_fallback_applied = bool(
            multi_result.get("final_count") is None
            or multi_result.get("final_uncertain") is True
            or not multi_result.get("decision_resolved", False)
        )
        if yolo_fallback_applied:
            original_final_count = multi_result.get("final_count")
            original_final_uncertain = multi_result.get("final_uncertain")
            original_decision_resolved = multi_result.get("decision_resolved")
            original_output_parse_ok = multi_result.get("output_parse_ok")
            original_decision_rule = str(multi_result.get("decision_rule") or "unresolved")

            multi_result["vlm_original_final_count"] = original_final_count
            multi_result["vlm_original_final_uncertain"] = original_final_uncertain
            multi_result["vlm_original_decision_resolved"] = original_decision_resolved
            multi_result["vlm_original_output_parse_ok"] = original_output_parse_ok
            multi_result["vlm_original_decision_rule"] = original_decision_rule
            multi_result["final_count"] = yolo_fallback_count
            multi_result["final_uncertain"] = False
            multi_result["decision_resolved"] = True
            multi_result["output_parse_ok"] = True
            multi_result["parse_ok"] = True
            multi_result["decision_rule"] = (
                f"{original_decision_rule}_fallback_to_yolo_selected_count"
            )
            multi_result["yolo_fallback_applied"] = True
            multi_result["yolo_fallback_count"] = yolo_fallback_count
            multi_result["yolo_fallback_source"] = "selected_detection_count"
            multi_result.setdefault("conflict_reason", []).append(
                "unresolved_fallback_to_yolo_selected_count"
            )
            multi_result["conflict"] = True
        else:
            multi_result["yolo_fallback_applied"] = False
            multi_result["yolo_fallback_count"] = None
            multi_result["yolo_fallback_source"] = None

        item_count = multi_result["final_count"]
        last_raw, last_normalized, finish_reason, output_truncated = _find_last_round_output(
            multi_result
        )
        round1_raw = str(multi_result["round1"].get("raw_output") or "").strip()
        round2_raw = str(multi_result["round2"].get("raw_output") or "").strip()
        raw_parts = [f"【Round1 single原版】\n{round1_raw}"]
        if multi_result.get("second_item_verification_triggered"):
            raw_parts.append(f"【Round2 新视觉证据复审】\n{round2_raw}")
        else:
            raw_parts.append(
                "【Round2】跳过："
                + str((multi_result.get("round2") or {}).get("skip_reason") or "未触发")
            )
        round3_record = multi_result.get("round3") or {}
        if multi_result.get("count_change_confirmation_triggered"):
            round3_raw = str(round3_record.get("raw_output") or "").strip()
            raw_parts.append(f"【Round3 整图数量确认】\n{round3_raw}")

        result.update(
            {
                "vlm_raw_answer": "\n\n".join(raw_parts),
                "vlm_parse_ok": multi_result["output_parse_ok"],
                "vlm_output_parse_ok": multi_result["output_parse_ok"],
                "final_output_parse_ok": multi_result["output_parse_ok"],
                "final_decision_resolved": multi_result["decision_resolved"],
                "pipeline_ok": multi_result["pipeline_ok"],
                "last_raw_output": last_raw,
                "last_normalized_text": last_normalized,
                "finish_reason": finish_reason,
                "output_truncated": output_truncated,
                "parse_failure_stage": (
                    "round1"
                    if multi_result["decision_rule"] == "round1_parse_failed_unresolved"
                    else None
                ),
                "vlm_item_count": item_count,
                "vlm_answer": (
                    {"count": item_count, "uncertain": multi_result["final_uncertain"]}
                    if item_count is not None
                    else None
                ),
                "vlm_multi_round": multi_result,
                "final_count": item_count,
                "final_uncertain": multi_result["final_uncertain"],
                "vlm_call_count": multi_result["vlm_call_count"],
                "conflict": multi_result["conflict"],
                "conflict_reason": multi_result["conflict_reason"],
                "decision_rule": multi_result["decision_rule"],
                "round1_input_image_paths": multi_result["round1_input_image_paths"],
                "round2_input_image_paths": multi_result["round2_input_image_paths"],
                "round3_input_image_paths": multi_result["round3_input_image_paths"],
                "expanded_crop_triggered": False,
                "expanded_crop_box": None,
                "round1": multi_result["round1"],
                "round2": multi_result["round2"],
                "round3": multi_result["round3"],
                "second_item_verification_triggered": multi_result.get(
                    "second_item_verification_triggered", False
                ),
                "second_item_relation": multi_result.get("second_item_relation"),
                "second_item_evidence_types": multi_result.get(
                    "second_item_evidence_types", []
                ),
                "second_item_evidence": multi_result.get("second_item_evidence", []),
                "second_item_evidence_count": multi_result.get(
                    "second_item_evidence_count", 0
                ),
                "second_item_upgrade_applied": multi_result.get(
                    "second_item_upgrade_applied", False
                ),
                "second_item_downgrade_applied": multi_result.get(
                    "second_item_downgrade_applied", False
                ),
                "count_change_confirmation_triggered": multi_result.get(
                    "count_change_confirmation_triggered", False
                ),
                "count_change_confirmation_count": multi_result.get(
                    "count_change_confirmation_count"
                ),
                "count_change_confirmation_uncertain": multi_result.get(
                    "count_change_confirmation_uncertain"
                ),
                "count_change_confirmation_error": multi_result.get(
                    "count_change_confirmation_error"
                ),
                "second_item_review_direction": multi_result.get(
                    "second_item_review_direction"
                ),
                "second_item_risk_triggered": multi_result.get(
                    "second_item_risk_triggered", False
                ),
                "second_item_risk_reasons": multi_result.get(
                    "second_item_risk_reasons", []
                ),
                "distinct_detection_cluster_count": multi_result.get(
                    "distinct_detection_cluster_count", 0
                ),
                "second_item_trigger_mode": multi_result.get(
                    "second_item_trigger_mode", second_item_trigger_mode
                ),
                "second_item_candidate_found": multi_result.get(
                    "second_item_candidate_found", False
                ),
                "second_item_candidate_reason": multi_result.get(
                    "second_item_candidate_reason"
                ),
                "second_item_candidate_a": multi_result.get("second_item_candidate_a"),
                "second_item_candidate_b": multi_result.get("second_item_candidate_b"),
                "second_item_candidate_metrics": multi_result.get(
                    "second_item_candidate_metrics", {}
                ),
                "second_item_new_visual_evidence_available": multi_result.get(
                    "second_item_new_visual_evidence_available", False
                ),
                "second_item_new_visual_evidence_paths": multi_result.get(
                    "second_item_new_visual_evidence_paths", []
                ),
                "second_item_new_visual_evidence_context_box": multi_result.get(
                    "second_item_new_visual_evidence_context_box"
                ),
                "second_item_candidate_b_zoom_box": multi_result.get(
                    "second_item_candidate_b_zoom_box"
                ),
                "second_item_visual_evidence_error": multi_result.get(
                    "second_item_visual_evidence_error"
                ),
                "second_item_verification_error": multi_result.get(
                    "second_item_verification_error"
                ),
                "debug_images": multi_result.get("debug_images", {}),
                "yolo_fallback_applied": multi_result.get(
                    "yolo_fallback_applied", False
                ),
                "yolo_fallback_count": multi_result.get("yolo_fallback_count"),
                "yolo_fallback_source": multi_result.get("yolo_fallback_source"),
                "vlm_original_final_count": multi_result.get(
                    "vlm_original_final_count"
                ),
                "vlm_original_final_uncertain": multi_result.get(
                    "vlm_original_final_uncertain"
                ),
                "vlm_original_decision_rule": multi_result.get(
                    "vlm_original_decision_rule"
                ),
            }
        )
    else:
        answer, parse_ok, item_count, parsed_answer, attempts = _ask_vlm_count_with_retries(
            inference_backend=inference_backend,
            call_config=call_config,
            image_paths=inference_image_paths,
            prompt=prompt,
        )
        uncertain = attempts[0].get("uncertain") if attempts else None
        original_item_count = item_count
        original_uncertain = uncertain
        original_parse_ok = parse_ok
        yolo_fallback_count = min(max(len(selected_detections), 0), 3)
        yolo_fallback_applied = bool(
            not parse_ok or item_count is None or bool(uncertain)
        )
        if yolo_fallback_applied:
            item_count = yolo_fallback_count
            uncertain = False
            final_output_parse_ok = True
            final_decision_resolved = True
            decision_rule = "single_unresolved_fallback_to_yolo_selected_count"
        else:
            final_output_parse_ok = parse_ok
            final_decision_resolved = bool(
                parse_ok and item_count is not None and not uncertain
            )
            decision_rule = "single_round"

        result.update(
            {
                "vlm_raw_answer": answer,
                "vlm_parse_ok": original_parse_ok,
                "vlm_output_parse_ok": original_parse_ok,
                "final_output_parse_ok": final_output_parse_ok,
                "final_decision_resolved": final_decision_resolved,
                "pipeline_ok": bool(attempts[0].get("pipeline_ok", True)) if attempts else True,
                "last_raw_output": attempts[0].get("raw_answer") if attempts else None,
                "last_normalized_text": answer,
                "finish_reason": attempts[0].get("finish_reason") if attempts else None,
                "output_truncated": attempts[0].get("output_truncated") if attempts else None,
                "parse_failure_stage": None if parse_ok else "single",
                "vlm_item_count": item_count,
                "vlm_answer": (
                    {"count": item_count, "uncertain": False}
                    if yolo_fallback_applied
                    else parsed_answer
                ),
                "vlm_attempts": attempts,
                "final_count": item_count,
                "final_uncertain": uncertain,
                "vlm_call_count": 1 + int(attempts[0].get("retry_count") or 0),
                "decision_rule": decision_rule,
                "yolo_fallback_applied": yolo_fallback_applied,
                "yolo_fallback_count": (
                    yolo_fallback_count if yolo_fallback_applied else None
                ),
                "yolo_fallback_source": (
                    "selected_detection_count" if yolo_fallback_applied else None
                ),
                "vlm_original_final_count": original_item_count,
                "vlm_original_final_uncertain": original_uncertain,
                "vlm_original_output_parse_ok": original_parse_ok,
            }
        )

    result.update(inference_backend.runtime_metadata())
    workspace.cleanup_temp()
    result.update(workspace.build_result_image_fields())

    result_path = output_dir / f"{image_path.stem}_yolo_crop_vlm_result.json"
    result["result_path"] = str(result_path)
    workspace.validate_record_consistency(result)

    cleaned_result = strip_deprecated_image_fields_recursive(result)
    result_path.write_text(
        json.dumps(cleaned_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cleaned_result


def _load_prompt_file(path: Path, label: str) -> str:
    if not path.exists():
        raise FileNotFoundError(f"{label}不存在: {path}")
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"{label}为空: {path}")
    return content


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO OBB 检测 + 规范裁剪 + VLM 商品计数"
    )
    parser.add_argument("--image_path", type=Path, required=True)
    parser.add_argument(
        "--yolo_model_path",
        type=Path,
        default=Path("/home/jiangfan/vlm_product_vllm_httpx_fix404/yolo11x.pt"),
    )
    parser.add_argument("--output_dir", type=Path, default=Path("work/yolo_crop_vlm_count"))
    parser.add_argument(
        "--backend",
        "--inference_backend",
        dest="backend",
        choices=["vllm", "cursor"],
        default="vllm",
        help="推理后端：vllm 或本机 Cursor Agent CLI（agent acp）",
    )
    parser.add_argument("--vllm_config_path", type=Path, default=None)
    parser.add_argument("--cursor_model", type=str, default="composer-2.5")
    parser.add_argument("--cursor_workspace", type=Path, default=Path("."))
    parser.add_argument(
        "--cursor_api_key",
        type=str,
        default=None,
        help="可选；优先使用该值，其次 CURSOR_API_KEY；否则使用 agent login 状态",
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
    parser.add_argument("--prompt_mode", choices=["single", "multi"], default="single")
    parser.add_argument("--prompt_file", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--round1_prompt_file", type=Path, default=DEFAULT_ROUND1_PROMPT_PATH)
    parser.add_argument("--round2_prompt_file", type=Path, default=DEFAULT_ROUND2_PROMPT_PATH)
    parser.add_argument("--round3_prompt_file", type=Path, default=DEFAULT_ROUND3_PROMPT_PATH)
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
    )
    parser.add_argument("--second_item_duplicate_iou_threshold", type=float, default=0.75)
    parser.add_argument("--second_item_secondary_containment_threshold", type=float, default=0.80)
    parser.add_argument("--second_item_context_scale", type=float, default=1.6)
    parser.add_argument("--second_item_zoom_scale", type=float, default=2.5)
    parser.add_argument("--second_item_evidence_min_side", type=int, default=512)
    # 兼容旧命令，以下两个参数在新视觉证据模式中不再参与触发。
    parser.add_argument("--second_item_large_box_area_ratio", type=float, default=0.35)
    parser.add_argument("--second_item_border_margin", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.prompt_mode == "multi":
            prompt = _load_prompt_file(args.prompt_file, "single原版第1轮提示词文件")
            round1_prompt = prompt
            round2_prompt = _load_prompt_file(args.round2_prompt_file, "第2轮候选验证提示词文件")
            round3_prompt = _load_prompt_file(args.round3_prompt_file, "第3轮兼容提示词文件")
        else:
            prompt = _load_prompt_file(args.prompt_file, "提示词文件")
            round1_prompt = round2_prompt = round3_prompt = ""

        result = run_pipeline(
            image_path=args.image_path,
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
            backend_name=args.backend,
            vllm_config_path=args.vllm_config_path,
            cursor_model=args.cursor_model,
            cursor_workspace=args.cursor_workspace,
            cursor_api_key=args.cursor_api_key,
            cursor_debug=args.cursor_debug,
        )
    except Exception as error:
        print(f"[ERROR] pipeline failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT_DIRECTORY)
    raise SystemExit(main())
