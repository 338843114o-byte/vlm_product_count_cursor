"""Generate experiment record artifacts from batch case results."""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Literal

RecordDetailLevel = Literal["compact", "debug"]


from image_record_schema import (
    resolve_boxed_crop_path,
    resolve_boxed_full_image_path,
    resolve_normal_crop_path,
    resolve_original_image_path,
    strip_deprecated_image_fields_recursive,
)

VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)$")
RESULT_DETAIL_JSON = "result_detail.json"
RESULT_DETAIL_JSONL_LEGACY = "result_detail.jsonl"


def _resolve_all_detection_count(case: dict[str, Any]) -> int:
    """Resolve YOLO detection count with legacy fallbacks."""
    if case.get("all_detection_count") is not None:
        return int(case["all_detection_count"])
    all_detections = case.get("all_detections")
    if isinstance(all_detections, list):
        return len(all_detections)
    detections = case.get("detections")
    if isinstance(detections, list):
        return len(detections)
    if case.get("included_detection_count") is not None:
        return int(case["included_detection_count"])
    return 0


def ensure_all_detection_count(case: dict[str, Any]) -> dict[str, Any]:
    case["all_detection_count"] = _resolve_all_detection_count(case)
    return case


def load_result_detail_records(record_dir: Path) -> list[dict[str, Any]]:
    """Load per-case records; prefer JSON array, fall back to legacy JSONL."""
    json_path = record_dir / RESULT_DETAIL_JSON
    jsonl_path = record_dir / RESULT_DETAIL_JSONL_LEGACY
    if json_path.exists():
        with json_path.open(encoding="utf-8") as file:
            records = json.load(file)
        if not isinstance(records, list):
            raise ValueError(f"{json_path} 根节点必须是 JSON 数组")
        return records
    if jsonl_path.exists():
        records: list[dict[str, Any]] = []
        with jsonl_path.open(encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    raise FileNotFoundError(
        f"未找到 {RESULT_DETAIL_JSON} 或旧版 {RESULT_DETAIL_JSONL_LEGACY}: {record_dir}"
    )


def write_result_detail_records(
    record_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Write sorted JSON array atomically via temporary file."""
    normalized = [ensure_all_detection_count(dict(record)) for record in records]
    sorted_records = sorted(normalized, key=lambda item: int(item.get("case_id", 0)))
    json_path = record_dir / RESULT_DETAIL_JSON
    tmp_path = record_dir / "result_detail.json.tmp"
    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(sorted_records, file, ensure_ascii=False, indent=2)
        file.write("\n")
    tmp_path.replace(json_path)
    legacy_jsonl = record_dir / RESULT_DETAIL_JSONL_LEGACY
    if legacy_jsonl.exists():
        legacy_jsonl.unlink()


def upsert_result_detail_record(
    record_dir: Path,
    case_record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Insert or update one case by case_id, then write JSON array."""
    ensure_all_detection_count(case_record)
    records: list[dict[str, Any]] = []
    json_path = record_dir / RESULT_DETAIL_JSON
    jsonl_path = record_dir / RESULT_DETAIL_JSONL_LEGACY
    if json_path.exists():
        with json_path.open(encoding="utf-8") as file:
            loaded = json.load(file)
        if not isinstance(loaded, list):
            raise ValueError(f"{json_path} 根节点必须是 JSON 数组")
        records = loaded
    elif jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    case_id = case_record.get("case_id")
    updated = False
    for index, existing in enumerate(records):
        if existing.get("case_id") == case_id:
            records[index] = case_record
            updated = True
            break
    if not updated:
        records.append(case_record)

    write_result_detail_records(record_dir, records)
    return records


def normalize_count(count: int | None) -> int | None:
    """统一数量归一化: None 保持 None, >=3 归一为 3."""
    if count is None:
        return None
    if count >= 3:
        return 3
    return count


def _normalize_count_for_display(count: int | None) -> int | None:
    """Ground truth >= 3 is treated as 3 for display and comparison."""
    return normalize_count(count)


def _count_to_prediction_text(count: int | None) -> str:
    if count is None:
        return "无法判断"
    if count == 0:
        return "实际没有清楚前景物品"
    if count == 1:
        return "实际有一个物品"
    if count == 2:
        return "实际有两个物品"
    if count == 3:
        return "实际有三个或更多物品"
    return f"实际有 {count} 个物品"


def _count_to_ground_truth_text(count: int | None) -> str:
    if count is None:
        return "无标注"
    if count == 0:
        return "没有物品"
    if count == 1:
        return "一个物品"
    if count == 2:
        return "两个物品"
    if count >= 3:
        return "三个或更多物品"
    return f"{count} 个物品"


def compute_error_type(
    *,
    prediction_count: int | None,
    ground_truth_count: int | None,
    output_parse_ok: bool,
    decision_resolved: bool,
    pipeline_ok: bool,
    pipeline_stage_error: str | None = None,
    decision_rule: str | None = None,
) -> tuple[bool, str | None]:
    if not pipeline_ok or pipeline_stage_error:
        return False, "流水线异常"

    if not output_parse_ok:
        return False, "解析失败"

    if not decision_resolved or prediction_count is None:
        return False, "无法判断"

    if ground_truth_count is None:
        return False, "无标注"

    norm_prediction = _normalize_count_for_display(prediction_count)
    norm_ground_truth = _normalize_count_for_display(ground_truth_count)

    if norm_prediction == norm_ground_truth:
        return True, None
    if norm_prediction < norm_ground_truth:
        return False, "漏检"
    return False, "误检"


def compute_correctness(
    prediction_count: int | None,
    ground_truth_count: int | None,
    parse_ok: bool,
    *,
    output_parse_ok: bool | None = None,
    decision_resolved: bool | None = None,
    pipeline_ok: bool = True,
    pipeline_stage_error: str | None = None,
    decision_rule: str | None = None,
) -> tuple[bool, str | None]:
    """Return (correct, error_type) for a single case."""
    resolved_output_parse_ok = output_parse_ok if output_parse_ok is not None else parse_ok
    resolved_decision = (
        decision_resolved
        if decision_resolved is not None
        else (parse_ok and prediction_count is not None)
    )
    return compute_error_type(
        prediction_count=prediction_count,
        ground_truth_count=ground_truth_count,
        output_parse_ok=resolved_output_parse_ok,
        decision_resolved=resolved_decision,
        pipeline_ok=pipeline_ok,
        pipeline_stage_error=pipeline_stage_error,
        decision_rule=decision_rule,
    )


def resolve_record_version(record_root: Path, record_version: str) -> str:
    """Resolve version string; auto-increment minor version without overwriting."""
    if record_version != "auto":
        target = record_root / record_version
        if target.exists():
            raise FileExistsError(f"实验记录目录已存在，不允许覆盖: {target}")
        return record_version

    record_root.mkdir(parents=True, exist_ok=True)
    existing_versions: list[tuple[int, int]] = []
    for child in record_root.iterdir():
        if not child.is_dir():
            continue
        match = VERSION_PATTERN.match(child.name)
        if match:
            existing_versions.append((int(match.group(1)), int(match.group(2))))

    if not existing_versions:
        return "1.0"

    major, minor = max(existing_versions)
    return f"{major}.{minor + 1}"


def _copy_image_safe(source: Path | str | None, destination: Path) -> bool:
    if not source:
        return False
    source_path = Path(source)
    if not source_path.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination)
    return True


def _build_multi_round_metrics(case_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    multi_cases = [case for case in case_results if case.get("prompt_mode") == "multi"]
    if not multi_cases:
        return None

    total_samples = len(multi_cases)
    total_vlm_calls = sum(int(case.get("vlm_call_count") or 0) for case in multi_cases)
    agreement_count = sum(
        1
        for case in multi_cases
        if case.get("decision_rule") == "round1_round2_agree_confident"
    )
    conflict_count = sum(1 for case in multi_cases if case.get("conflict") is True)
    uncertain_trigger_count = sum(
        1
        for case in multi_cases
        if isinstance(case.get("conflict_reason"), list)
        and any("uncertain" in reason for reason in case["conflict_reason"])
    )
    expanded_evidence_trigger_count = sum(
        1 for case in multi_cases if case.get("expanded_crop_triggered") is True
    )
    expanded_evidence_success_count = sum(
        1
        for case in multi_cases
        if case.get("decision_rule") == "conflict_or_uncertain_use_expanded_evidence_round3"
    )
    expanded_evidence_parse_failure_count = sum(
        1
        for case in multi_cases
        if case.get("decision_rule") == "expanded_evidence_round3_parse_failed"
    )
    structured_output_parse_failure_count = sum(
        1
        for case in multi_cases
        if case.get("parse_ok") is False and not case.get("pipeline_exception")
    )
    pipeline_exception_count = sum(
        1 for case in multi_cases if case.get("pipeline_exception") is True
    )
    structured_output_retry_count = sum(
        int(case.get("round1", {}).get("retry_count") or 0)
        + int((case.get("round2") or {}).get("retry_count") or 0)
        + int((case.get("round3") or {}).get("retry_count") or 0)
        + int((case.get("second_item_search") or {}).get("retry_count") or 0)
        + int((case.get("second_item_verification") or {}).get("retry_count") or 0)
        for case in multi_cases
    )
    final_valid_prediction_count = sum(
        1 for case in multi_cases if case.get("parse_ok") is True
    )
    final_uncertain_count = sum(
        1 for case in multi_cases if case.get("final_uncertain") is True
    )
    evidence_gate_trigger_count = sum(
        1
        for case in multi_cases
        if case.get("second_item_verification_triggered") is True
    )
    round1_one_count = sum(
        1
        for case in multi_cases
        if (case.get("round1_base_count") or (case.get("round1") or {}).get("count")) == 1
    )
    evidence_gate_low_risk_skip_count = max(
        0,
        round1_one_count - evidence_gate_trigger_count,
    )
    evidence_gate_upgrade_count = sum(
        1 for case in multi_cases if case.get("second_item_upgrade_applied") is True
    )
    evidence_gate_same_entity_keep_count = sum(
        1
        for case in multi_cases
        if case.get("decision_rule") == "round2_same_entity_keep_round1_one"
    )
    evidence_gate_uncertain_keep_count = sum(
        1
        for case in multi_cases
        if case.get("decision_rule") == "round2_uncertain_keep_round1_one"
    )
    evidence_gate_insufficient_evidence_keep_count = sum(
        1
        for case in multi_cases
        if case.get("decision_rule")
        == "round2_two_entities_insufficient_evidence_keep_round1_one"
    )
    evidence_gate_parse_failure_keep_count = sum(
        1
        for case in multi_cases
        if case.get("decision_rule") == "round2_verify_parse_failed_keep_round1_one"
    )
    evidence_gate_total_evidence = sum(
        int(case.get("second_item_evidence_count") or 0)
        for case in multi_cases
        if case.get("second_item_verification_triggered") is True
    )

    return {
        "prompt_mode": "multi",
        "total_samples": total_samples,
        "structured_output_parse_failure_count": structured_output_parse_failure_count,
        "pipeline_exception_count": pipeline_exception_count,
        "structured_output_retry_count": structured_output_retry_count,
        "round1_round2_agreement_count": agreement_count,
        "round1_round2_conflict_count": conflict_count,
        "uncertain_trigger_count": uncertain_trigger_count,
        "expanded_evidence_trigger_count": expanded_evidence_trigger_count,
        "expanded_evidence_success_count": expanded_evidence_success_count,
        "expanded_evidence_parse_failure_count": expanded_evidence_parse_failure_count,
        "final_valid_prediction_count": final_valid_prediction_count,
        "final_uncertain_count": final_uncertain_count,
        "total_vlm_calls": total_vlm_calls,
        "average_vlm_calls_per_sample": round(total_vlm_calls / total_samples, 4),
        "evidence_gate_trigger_count": evidence_gate_trigger_count,
        "round1_one_count": round1_one_count,
        "evidence_gate_low_risk_skip_count": evidence_gate_low_risk_skip_count,
        "estimated_second_round_calls_saved": evidence_gate_low_risk_skip_count,
        "evidence_gate_upgrade_count": evidence_gate_upgrade_count,
        "evidence_gate_same_entity_keep_count": evidence_gate_same_entity_keep_count,
        "evidence_gate_uncertain_keep_count": evidence_gate_uncertain_keep_count,
        "evidence_gate_insufficient_evidence_keep_count": (
            evidence_gate_insufficient_evidence_keep_count
        ),
        "evidence_gate_parse_failure_keep_count": evidence_gate_parse_failure_keep_count,
        "evidence_gate_average_evidence_count": (
            round(evidence_gate_total_evidence / evidence_gate_trigger_count, 4)
            if evidence_gate_trigger_count
            else 0.0
        ),
        **_build_second_item_metrics(multi_cases),
    }


def _build_second_item_metrics(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    triggered_cases = [
        case for case in case_results if case.get("second_item_search_triggered") is True
    ]
    if not triggered_cases:
        return {}

    def _search(case: dict[str, Any]) -> dict[str, Any]:
        return case.get("second_item_search") or {}

    def _verify(case: dict[str, Any]) -> dict[str, Any]:
        return case.get("second_item_verification") or {}

    search_positive = sum(
        1 for case in triggered_cases if _search(case).get("second_item_present") is True
    )
    search_negative = sum(
        1
        for case in triggered_cases
        if _search(case).get("parse_ok")
        and _search(case).get("second_item_present") is False
        and not _search(case).get("uncertain")
    )
    search_uncertain = sum(
        1 for case in triggered_cases if _search(case).get("uncertain") is True
    )
    search_parse_failure = sum(
        1 for case in triggered_cases if _search(case).get("parse_ok") is False
    )

    verify_triggered = [
        case for case in triggered_cases if case.get("second_item_verification_triggered") is True
    ]
    verify_positive = sum(
        1
        for case in verify_triggered
        if _verify(case).get("verified_second_item") is True
        and _verify(case).get("parse_ok")
        and _verify(case).get("classification") == "two_independent_instances"
        and not _verify(case).get("uncertain")
    )
    verify_negative = sum(
        1
        for case in verify_triggered
        if _verify(case).get("parse_ok")
        and _verify(case).get("verified_second_item") is False
        and not _verify(case).get("uncertain")
    )
    verify_uncertain = sum(
        1 for case in verify_triggered if _verify(case).get("uncertain") is True
    )
    verify_parse_failure = sum(
        1 for case in verify_triggered if _verify(case).get("parse_ok") is False
    )

    corrected_to_two = 0
    false_positive = 0
    unresolved = 0
    for case in triggered_cases:
        round1_count = case.get("round1_base_count")
        if round1_count is None:
            round1_count = (case.get("round1") or {}).get("count")
        gt = case.get("ground_truth_count")
        if gt is not None and gt >= 3:
            gt = 3
        pred = case.get("prediction_count")
        final_uncertain = case.get("final_uncertain") is True
        if pred is None or final_uncertain:
            unresolved += 1
            continue
        if round1_count == 1 and pred == 2 and gt == 2:
            corrected_to_two += 1
        if round1_count == 1 and pred == 2 and gt == 1:
            false_positive += 1

    return {
        "second_item_search_trigger_count": len(triggered_cases),
        "second_item_search_positive_count": search_positive,
        "second_item_search_negative_count": search_negative,
        "second_item_search_uncertain_count": search_uncertain,
        "second_item_search_parse_failure_count": search_parse_failure,
        "second_item_verification_trigger_count": len(verify_triggered),
        "second_item_verification_positive_count": verify_positive,
        "second_item_verification_negative_count": verify_negative,
        "second_item_verification_uncertain_count": verify_uncertain,
        "second_item_verification_parse_failure_count": verify_parse_failure,
        "second_item_corrected_to_two_count": corrected_to_two,
        "second_item_false_positive_count": false_positive,
        "second_item_unresolved_count": unresolved,
        "second_item_risk_trigger_count": sum(
            1 for case in triggered_cases if case.get("second_item_risk_triggered") is True
        ),
        "rescue_search_trigger_count": sum(
            1 for case in triggered_cases if case.get("rescue_search_triggered") is True
        ),
        "second_verify_trigger_count": sum(
            1 for case in triggered_cases if case.get("second_verify_triggered") is True
        ),
        "verify_classification_two_independent_instances_count": sum(
            1
            for case in triggered_cases
            if (_verify(case).get("classification") == "two_independent_instances"
                or case.get("verify_classification") == "two_independent_instances")
        ),
        "verify_classification_same_physical_object_count": sum(
            1
            for case in triggered_cases
            if (_verify(case).get("classification") == "same_physical_object"
                or case.get("verify_classification") == "same_physical_object")
        ),
        "verify_classification_insufficient_visual_evidence_count": sum(
            1
            for case in triggered_cases
            if (_verify(case).get("classification") == "insufficient_visual_evidence"
                or case.get("verify_classification") == "insufficient_visual_evidence")
        ),
        "verify_classification_cannot_determine_count": sum(
            1
            for case in triggered_cases
            if (_verify(case).get("classification") == "cannot_determine"
                or case.get("verify_classification") == "cannot_determine")
        ),
    }


COMPACT_CONFIG_KEYS: tuple[str, ...] = (
    "image_dir",
    "pattern",
    "limit",
    "imgsz",
    "conf",
    "padding",
    "max_items",
    "max_tokens",
    "temperature",
    "prompt_mode",
    "vlm_input_mode",
    "vlm_image_strategy",
    "enable_second_item_search",
    "output_constraint_mode",
    "record_detail_level",
    "inference_backend",
    "cursor_model",
    "backend_model",
)

PROMPT_FILE_TABLE_ROWS: tuple[tuple[str, str], ...] = (
    ("round1_prompt_file", "Round1"),
    ("multi_box_review_prompt_file", "Multi-box review"),
    ("second_item_search_prompt_file", "Second-item search"),
    ("second_item_verify_prompt_file", "Second-item verify"),
    ("second_item_verify_counter_prompt_file", "Counter verify"),
    ("round2_prompt_file", "Round2 legacy"),
    ("round3_prompt_file", "Round3 arbitration"),
    ("prompt_file", "Single prompt"),
)

OMITTABLE_FALSE_KEYS: frozenset[str] = frozenset(
    {
        "pipeline_exception",
        "pipeline_failed",
        "conflict",
        "expanded_crop_triggered",
        "second_item_search_triggered",
        "second_item_verification_triggered",
        "second_verify_triggered",
        "rescue_search_triggered",
        "second_item_risk_triggered",
        "geometry_triggered_verify",
        "geometry_override_applied",
        "strong_two_instance_geometry",
        "multi_box_review_triggered",
        "multi_box_review_changed_count",
        "changed_count",
        "verify_instance_boundary_visible",
        "verify_separate_package_edge_visible",
        "verify_separate_top_or_bottom_visible",
        "verify_occlusion_order_visible",
        "verify_duplicate_box_likely",
        "output_truncated",
        "decision_resolved",
        "second_item_search_enabled",
        "verify_prompt_render_ok",
        "original_image_copied",
        "normal_crop_image_copied",
        "boxed_full_image_copied",
        "boxed_crop_image_copied",
    }
)


def remove_empty_record_values(value: Any, *, at_root: bool = False) -> Any:
    """递归删除空值；业务相关的 False 保留，可省略状态字段的 False 删除."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            processed = remove_empty_record_values(item)
            if processed is None:
                continue
            if processed == "":
                continue
            if processed == []:
                continue
            if processed == {}:
                continue
            if processed is False and key in OMITTABLE_FALSE_KEYS:
                continue
            cleaned[key] = processed
        if not cleaned and not at_root:
            return None
        return cleaned
    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for item in value:
            processed = remove_empty_record_values(item)
            if processed is None or processed == "" or processed == [] or processed == {}:
                continue
            cleaned_list.append(processed)
        return cleaned_list if cleaned_list else None
    return value


def _round_metric(value: Any, digits: int = 4) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    return value


def _prompt_filename(path_value: Any) -> str | None:
    if not path_value:
        return None
    return Path(str(path_value)).name


def _relative_to_version_dir(path_value: Any, version_dir: Path) -> str | None:
    if not path_value:
        return None
    path = Path(str(path_value))
    if not path.is_absolute():
        return str(path)
    try:
        return str(path.relative_to(version_dir))
    except ValueError:
        return None


def _compact_config(config: dict[str, Any] | None) -> dict[str, Any]:
    if not config:
        return {}
    result: dict[str, Any] = {}
    for key in COMPACT_CONFIG_KEYS:
        if key in config:
            result[key] = config[key]
    yolo_path = config.get("yolo_model_path") or config.get("yolo_model")
    if yolo_path:
        result["yolo_model"] = Path(str(yolo_path)).name
    result.setdefault("record_detail_level", "compact")
    return result


def _build_prompt_files_table(config: dict[str, Any] | None) -> str:
    if not config:
        return "（未记录）"
    rows = ["| 阶段 | 提示词文件 |", "|---|---|"]
    for config_key, label in PROMPT_FILE_TABLE_ROWS:
        filename = _prompt_filename(config.get(config_key))
        if filename:
            rows.append(f"| {label} | {filename} |")
    if len(rows) <= 2:
        return "（未记录多阶段提示词）"
    return "\n".join(rows)


def _compact_detection(det: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    if det.get("class_name") is not None:
        compact["class_name"] = det["class_name"]
    if det.get("confidence") is not None:
        compact["confidence"] = _round_metric(det["confidence"])
    xyxy = det.get("xyxy") or det.get("bbox")
    if xyxy is not None:
        compact["xyxy"] = xyxy
    return compact


def _record_image_paths(case_id: int) -> dict[str, str]:
    prefix = f"图片/图片{case_id}"
    return {
        "original": f"{prefix}/原图.jpg",
        "normal_crop": f"{prefix}/普通裁剪.jpg",
        "boxed_full": f"{prefix}/带框整图.jpg",
        "boxed_crop": f"{prefix}/带框裁剪.jpg",
    }


def _source_image_name(case: dict[str, Any]) -> str:
    image_path = case.get("image_path")
    if image_path:
        return Path(str(image_path)).name
    source_id = case.get("source_id")
    if source_id is not None:
        return f"{source_id}.jpg"
    return "unknown.jpg"


def _stage_parse_ok(record: dict[str, Any] | None) -> bool:
    if not record:
        return True
    if "parse_ok" in record:
        return bool(record.get("parse_ok"))
    if "output_parse_ok" in record:
        return bool(record.get("output_parse_ok"))
    return True


def _round_count_stage(round_record: dict[str, Any]) -> dict[str, Any]:
    stage = {
        "count": round_record.get("count"),
        "uncertain": round_record.get("uncertain"),
        "parse_ok": _stage_parse_ok(round_record),
    }
    _append_stage_parse_failure_fields(stage, round_record)
    return stage


def _append_stage_parse_failure_fields(
    stage: dict[str, Any],
    record: dict[str, Any] | None,
) -> None:
    if not record or _stage_parse_ok(record):
        return
    if record.get("parse_error"):
        stage["parse_error"] = record["parse_error"]
    if record.get("raw_output"):
        stage["raw_output"] = record["raw_output"]
    if record.get("normalized_text"):
        stage["normalized_text"] = record["normalized_text"]


def _build_compact_stages(case: dict[str, Any]) -> dict[str, Any]:
    stages: dict[str, Any] = {}

    round1 = case.get("round1")
    if isinstance(round1, dict) and round1.get("skipped") is not True:
        stages["round1"] = _round_count_stage(round1)

    round2 = case.get("round2")
    if isinstance(round2, dict) and round2.get("skipped") is not True:
        if round2.get("structured_profile") == "second_item_verify":
            stage = {
                "relation": round2.get("relation"),
                "evidence_types": round2.get("evidence_types", []),
                "evidence": round2.get("evidence", []),
                "evidence_count": round2.get("evidence_count", 0),
                "uncertain": round2.get("uncertain"),
                "parse_ok": _stage_parse_ok(round2),
            }
            _append_stage_parse_failure_fields(stage, round2)
            stages["round2_second_item_verify"] = stage
        else:
            stages["round2"] = _round_count_stage(round2)

    round3 = case.get("round3")
    if isinstance(round3, dict) and round3.get("skipped") is not True:
        stages["round3"] = _round_count_stage(round3)

    if case.get("multi_box_review_triggered"):
        mbr = case.get("multi_box_review") or {}
        stage = {
            "count": case.get("multi_box_review_count") or mbr.get("count"),
            "uncertain": case.get("multi_box_review_uncertain") or mbr.get("uncertain"),
            "changed_count": case.get("multi_box_review_changed_count") or mbr.get(
                "changed_count"
            ),
            "parse_ok": mbr.get("parse_ok", True),
        }
        _append_stage_parse_failure_fields(stage, mbr)
        stages["multi_box_review"] = stage

    if case.get("second_item_search_triggered"):
        search = case.get("second_item_search") or {}
        stage = {
            "second_item_present": search.get("second_item_present"),
            "evidence_type": search.get("evidence_type"),
            "evidence_region": search.get("evidence_region"),
            "uncertain": search.get("uncertain"),
            "parse_ok": search.get("parse_ok", True),
        }
        _append_stage_parse_failure_fields(stage, search)
        stages["second_item_search"] = stage

    if case.get("second_item_verification_triggered") and not (
        isinstance(round2, dict)
        and round2.get("structured_profile") == "second_item_verify"
    ):
        verify = case.get("second_item_verification") or {}
        stage = {
            "verified_second_item": verify.get("verified_second_item"),
            "classification": verify.get("classification") or case.get("verify_classification"),
            "rejection_reason": verify.get("rejection_reason") or case.get(
                "verify_rejection_reason"
            ),
            "uncertain": verify.get("uncertain"),
            "parse_ok": verify.get("parse_ok", True),
        }
        _append_stage_parse_failure_fields(stage, verify)
        stages["second_item_verify"] = stage

    if case.get("second_verify_triggered"):
        counter = case.get("second_verify_result") or {}
        stage = {
            "verified_second_item": counter.get("verified_second_item"),
            "classification": counter.get("classification"),
            "rejection_reason": counter.get("rejection_reason"),
            "uncertain": counter.get("uncertain"),
            "parse_ok": counter.get("parse_ok", True),
        }
        _append_stage_parse_failure_fields(stage, counter)
        stages["counter_verify"] = stage

    if case.get("rescue_search_triggered"):
        rescue = case.get("rescue_search_result") or {}
        stage = {
            "second_item_present": rescue.get("second_item_present"),
            "uncertain": rescue.get("uncertain"),
            "parse_ok": rescue.get("parse_ok", True),
        }
        _append_stage_parse_failure_fields(stage, rescue)
        stages["rescue_search"] = stage

    return stages


def _build_compact_geometry(case: dict[str, Any]) -> dict[str, Any] | None:
    strong = case.get("strong_two_instance_geometry")
    triggered = case.get("geometry_triggered_verify")
    override = case.get("geometry_override_applied")
    if not strong and not triggered and not override:
        return None
    geometry: dict[str, Any] = {}
    if strong:
        geometry["strong_two_instance"] = True
    if case.get("geometry_pair_iou") is not None:
        geometry["pair_iou"] = _round_metric(case["geometry_pair_iou"])
    if case.get("geometry_candidate_confidence") is not None:
        geometry["candidate_confidence"] = _round_metric(
            case["geometry_candidate_confidence"]
        )
    if case.get("geometry_candidate_main_area_ratio") is not None:
        geometry["candidate_main_area_ratio"] = _round_metric(
            case["geometry_candidate_main_area_ratio"]
        )
    if triggered:
        geometry["triggered_verify"] = True
    if override:
        geometry["override_applied"] = True
    return geometry


def _build_compact_debug_images(
    case: dict[str, Any],
    version_dir: Path,
) -> dict[str, str] | None:
    debug_images = case.get("debug_images")
    if not isinstance(debug_images, dict):
        return None
    result: dict[str, str] = {}
    for key, path_value in debug_images.items():
        rel = _relative_to_version_dir(path_value, version_dir)
        if rel:
            result[key] = rel
    return result or None


def _compact_case_record(case: dict[str, Any], version_dir: Path) -> dict[str, Any]:
    case_id = case["case_id"]
    crop_box = case.get("crop_box_xyxy") or case.get("crop_box")

    included = case.get("included_detections") or []
    included_compact = [_compact_detection(det) for det in included if isinstance(det, dict)]

    compact: dict[str, Any] = {
        "case_id": case_id,
        "source_id": case.get("source_id"),
        "source_image": _source_image_name(case),
        "prediction_count": case.get("prediction_count"),
        "ground_truth_count": case.get("ground_truth_count"),
        "correct": case.get("correct"),
        "error_type": case.get("error_type"),
        "final_uncertain": case.get("final_uncertain"),
        "decision_rule": case.get("decision_rule"),
        "vlm_call_count": case.get("vlm_call_count"),
        "parse_ok": case.get("parse_ok"),
        "pipeline_ok": case.get("pipeline_ok", not case.get("pipeline_exception")),
        "all_detection_count": _resolve_all_detection_count(case),
    }

    if crop_box is not None:
        compact["crop_box"] = crop_box

    included_count = case.get("included_detection_count")
    if included_count is not None:
        compact["included_detection_count"] = included_count
    if included_compact:
        compact["included_detections"] = included_compact

    compact["images"] = _record_image_paths(case_id)

    debug_images = _build_compact_debug_images(case, version_dir)
    if debug_images:
        compact["debug_images"] = debug_images

    stages = _build_compact_stages(case)
    if stages:
        compact["stages"] = stages

    geometry = _build_compact_geometry(case)
    if geometry:
        compact["geometry"] = geometry

    if not compact.get("parse_ok"):
        if case.get("parse_failure_stage"):
            compact["parse_failure_stage"] = case["parse_failure_stage"]
        parse_error = case.get("parse_error")
        if not parse_error and isinstance(case.get("round1"), dict):
            parse_error = case["round1"].get("parse_error")
        if parse_error:
            compact["parse_error"] = parse_error
        if case.get("last_raw_output"):
            compact["raw_output"] = case["last_raw_output"]
        if case.get("last_normalized_text"):
            compact["normalized_text"] = case["last_normalized_text"]

    if not compact.get("pipeline_ok"):
        pipeline_error = case.get("pipeline_stage_error") or case.get("error_message")
        if pipeline_error:
            compact["pipeline_error"] = pipeline_error

    cleaned = remove_empty_record_values(compact, at_root=True)
    return cleaned if isinstance(cleaned, dict) else compact


def _build_compact_summary(
    full_summary: dict[str, Any],
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    multi_metrics = full_summary.get("multi_round_metrics") or {}
    vlm_metrics: dict[str, Any] = {}
    for key in (
        "total_vlm_calls",
        "average_vlm_calls_per_sample",
        "second_item_search_trigger_count",
        "second_item_verification_trigger_count",
        "second_item_corrected_to_two_count",
        "second_item_false_positive_count",
        "final_uncertain_count",
    ):
        if multi_metrics.get(key) is not None:
            vlm_metrics[key] = multi_metrics[key]

    compact: dict[str, Any] = {
        "version": full_summary.get("version"),
        "record_title": full_summary.get("record_title"),
        "total_count": full_summary.get("total_count"),
        "annotated_count": full_summary.get("annotated"),
        "correct_count": full_summary.get("correct_count"),
        "incorrect_count": full_summary.get("incorrect_count"),
        "accuracy": full_summary.get("accuracy"),
        "parse_failure_count": full_summary.get("parse_failure_count"),
        "pipeline_failure_count": full_summary.get("pipeline_failure_count"),
        "unresolved_count": full_summary.get("unresolved_count"),
        "error_types": full_summary.get("error_types"),
        "vlm_metrics": vlm_metrics,
        "config": _compact_config(config),
    }
    cleaned = remove_empty_record_values(compact, at_root=True)
    return cleaned if isinstance(cleaned, dict) else compact


def _build_summary(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    annotated = [
        case
        for case in case_results
        if case.get("ground_truth_count") is not None
    ]
    total_count = len(case_results)
    correct_count = sum(1 for case in annotated if case.get("correct") is True)
    incorrect_count = sum(1 for case in annotated if case.get("correct") is False)
    parse_failure_count = sum(
        1 for case in case_results if case.get("error_type") == "解析失败"
    )
    unresolved_count = sum(
        1 for case in case_results if case.get("error_type") == "无法判断"
    )
    pipeline_failure_count = sum(
        1 for case in case_results if case.get("error_type") in {"流水线异常", "流水线失败"}
    )
    false_positive_count = sum(
        1 for case in case_results if case.get("error_type") == "误检"
    )
    false_negative_count = sum(
        1 for case in case_results if case.get("error_type") == "漏检"
    )
    resolved_count = correct_count + false_positive_count + false_negative_count
    coverage = resolved_count / total_count if total_count else 0.0
    overall_accuracy = correct_count / total_count if total_count else 0.0
    valid_accuracy = (
        correct_count / resolved_count if resolved_count > 0 else 0.0
    )

    wrong_count = incorrect_count
    valid_prediction_count = resolved_count

    error_types = Counter(
        case["error_type"]
        for case in case_results
        if case.get("error_type")
    )

    summary: dict[str, Any] = {
        "total": total_count,
        "total_count": total_count,
        "annotated": len(annotated),
        "correct": correct_count,
        "correct_count": correct_count,
        "wrong": wrong_count,
        "incorrect_count": incorrect_count,
        "parse_failure_count": parse_failure_count,
        "unresolved_count": unresolved_count,
        "pipeline_failure_count": pipeline_failure_count,
        "resolved_count": resolved_count,
        "valid_prediction_count": valid_prediction_count,
        "error_types": dict(error_types),
        "coverage": round(coverage, 3) if total_count else None,
        "overall_accuracy": round(overall_accuracy, 3) if total_count else None,
        "valid_accuracy": round(valid_accuracy, 3) if resolved_count else None,
    }

    if annotated:
        summary["accuracy"] = round(correct_count / len(annotated), 3)
    else:
        summary["accuracy"] = None
        summary["accuracy_note"] = "无标注，无法计算"

    multi_round_metrics = _build_multi_round_metrics(case_results)
    if multi_round_metrics is not None:
        summary["multi_round_metrics"] = multi_round_metrics

    return summary


def _format_accuracy(summary: dict[str, Any]) -> str:
    if summary.get("accuracy") is None:
        return summary.get("accuracy_note", "无标注，无法计算")
    return f"{summary['accuracy'] * 100:.1f}%"


def _image_label(case: dict[str, Any]) -> str:
    return f"图片{case['case_id']}"


def _build_error_pattern_text(case_results: list[dict[str, Any]]) -> str:
    wrong_cases = [
        case for case in case_results
        if case.get("correct") is False and case.get("error_type") not in {None, "无标注"}
    ]
    if not wrong_cases:
        annotated = [c for c in case_results if c.get("ground_truth_count") is not None]
        if not annotated:
            return "当前样本均无人工标注，无法分析错误模式。"
        return "在已标注样本中未发现判断错误案例。"

    error_types = Counter(case.get("error_type") for case in wrong_cases)
    parts: list[str] = []
    for error_type, count in error_types.most_common():
        examples = [
            _image_label(case)
            for case in wrong_cases
            if case.get("error_type") == error_type
        ]
        example_text = "、".join(examples[:5])
        if len(examples) > 5:
            example_text += " 等"
        parts.append(f"「{error_type}」{count} 条（{example_text}）")

    return "；".join(parts) + "。"


def _build_improvement_suggestions(case_results: list[dict[str, Any]]) -> list[str]:
    suggestions: list[str] = []
    error_types = Counter(
        case.get("error_type")
        for case in case_results
        if case.get("error_type") not in {None, "无标注"}
    )

    if error_types.get("漏检", 0) > 0:
        suggestions.append(
            "针对漏检案例，可扩大裁剪区域、降低 YOLO 置信度阈值，或优化提示词强调「同时拿住多个独立包装」的场景。"
        )
    if error_types.get("误检", 0) > 0:
        suggestions.append(
            "针对误检案例，可收紧提示词中对「清楚可见」「被手直接接触」的定义，减少背景商品或模糊区域的干扰。"
        )
    if error_types.get("解析失败", 0) > 0:
        suggestions.append(
            "针对解析失败案例，可提高 max_tokens、强化 JSON 输出约束，并检查 finish_reason=length 截断情况。"
        )
    if error_types.get("无法判断", 0) > 0:
        suggestions.append(
            "针对无法判断案例，建议检查裁剪图是否为空、YOLO 是否未检出有效框，以及 VLM 服务是否稳定。"
        )

    pipeline_failed = sum(1 for case in case_results if case.get("pipeline_failed"))
    if pipeline_failed > 0:
        suggestions.append(
            f"有 {pipeline_failed} 条样本流水线执行失败，建议先排查图片路径、YOLO 模型和 vLLM 服务可用性。"
        )

    if not suggestions:
        suggestions.append("当前结果整体稳定，可继续扩大样本规模并补充更难场景。")

    return suggestions


def _build_config_section(config: dict[str, Any] | None) -> str:
    if not config:
        return "（未记录）"
    lines = [f"- **{key}**：`{value}`" for key, value in config.items()]
    return "\n".join(lines)


def _build_compact_config_section(config: dict[str, Any] | None) -> str:
    compact = _compact_config(config)
    if not compact:
        return "（未记录）"
    lines = [f"- **{key}**：`{value}`" for key, value in compact.items()]
    return "\n".join(lines)


def _build_readme_compact(
    *,
    record_title: str,
    version: str,
    summary: dict[str, Any],
    case_results: list[dict[str, Any]],
) -> str:
    wrong_cases = [
        case
        for case in case_results
        if case.get("correct") is False
        and case.get("error_type") not in {None, "无标注", "解析失败", "无法判断"}
    ]
    wrong_labels = "、".join(_image_label(case) for case in wrong_cases) or "（无）"
    vlm_metrics = summary.get("vlm_metrics") or {}
    accuracy_text = _format_accuracy(summary)

    return f"""# 实验记录 v{version}

## 实验目的

验证「{record_title}」：在 YOLO 检测之后，用大模型对检测结果做二次审查，识别漏检等问题。

## 核心结果

- 测试样本：{summary.get('total_count', summary.get('total', 0))} 条
- 判断正确：{summary.get('correct_count', summary.get('correct', 0))} 条
- 判断错误：{summary.get('incorrect_count', summary.get('wrong', 0))} 条
- 准确率：{accuracy_text}
- VLM 总调用：{vlm_metrics.get('total_vlm_calls', '—')} 次

## 目录结构

```
{version}/
├── README.md
├── 文本描述.md
├── result_summary.json
├── result_detail.json
└── 图片/图片N/
    ├── 原图.jpg
    ├── 普通裁剪.jpg
    ├── 带框整图.jpg
    └── 带框裁剪.jpg
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `文本描述.md` | 实验思路、配置、汇总与逐样本表 |
| `result_summary.json` | 汇总指标（机器可读） |
| `result_detail.json` | 逐样本明细，采用标准 JSON 数组格式（机器可读） |
| `图片/` | 各案例对照图像 |

## 错误案例编号

{wrong_labels}
"""


def _build_readme(
    *,
    record_title: str,
    version: str,
    summary: dict[str, Any],
    case_results: list[dict[str, Any]],
    record_note: str,
) -> str:
    wrong_cases = [
        case for case in case_results
        if case.get("correct") is False
        and case.get("error_type") not in {None, "无标注", "解析失败", "无法判断"}
    ]
    wrong_labels = "、".join(_image_label(case) for case in wrong_cases) or "（无）"

    note_block = f"\n\n> {record_note}\n" if record_note else ""

    return f"""# 实验记录 v{version} — 阅读指南

本目录记录「{record_title}」的 **v{version} 实验**，用于验证：在 YOLO 检测之后，能否用大模型对检测结果做二次审查、发现漏检等问题。{note_block}

---

## 建议阅读顺序

1. **先读 `[文本描述.md](./文本描述.md)`**
   包含实验思路、汇总指标、逐条结论，是整份记录的主文档。
2. **再按需查看 `[图片/](./图片/)` 下的各案例**
   每个子文件夹对应汇总表中的一条样本，用于对照文字结论与原始/检测图像。
3. **重点关注判断错误的案例**
   本版本错误案例：{wrong_labels}。分析改进方向时可优先查看这些案例。

---

## 目录结构

```
{version}/
├── README.md              ← 本文件（阅读说明）
├── 文本描述.md            ← 实验思路、结果汇总、逐条记录
├── result_summary.json    ← 汇总指标（机器可读）
├── result_detail.json    ← 逐样本明细（机器可读）
└── 图片/
    ├── 图片1/
    │   ├── 原图.jpg           ← 原始场景图
    │   ├── 普通裁剪.jpg       ← 最终裁剪区域（无框）
    │   ├── 带框整图.jpg       ← 整图红色检测框（无文字）
    │   └── 带框裁剪.jpg       ← 从带框整图裁剪（与普裁同区域）
    ├── 图片2/
    │   └── ...
    └── 图片N/
        └── ...
```

---

## 如何理解每个案例文件夹

| 文件 | 含义 |
| -------- | --------------------------------- |
| `原图.jpg` | 售货柜场景的原始输入图像 |
| `普通裁剪.jpg` | 按最终裁剪区域从原图裁剪，无检测框 |
| `带框整图.jpg` | 原图上的红色矩形检测框（无类别/置信度文字） |
| `带框裁剪.jpg` | 从带框整图按与普通裁剪相同区域裁剪 |

阅读单个案例时，建议：

1. 在 `文本描述.md` 的汇总表或逐条记录中找到该图片编号及「大模型推理 / 是否正确」；
2. 打开对应 `图片N/` 文件夹，对照 `原图.jpg`、`普通裁剪.jpg` 与 `带框裁剪.jpg` 理解大模型为何判对或判错。

---

## 版本说明

- **{version}**：自动生成实验记录；测试样本 {summary['total']} 条，判断正确 {summary['correct']} 条，判断错误 {summary['wrong']} 条，准确率 {_format_accuracy(summary)}。
"""


def _remark_for_case(case: dict[str, Any]) -> str:
    remarks: list[str] = []
    if case.get("pipeline_failed"):
        remarks.append(f"流水线失败: {case.get('error_message', '未知错误')}")
    if case.get("prompt_mode") == "multi":
        decision_rule = case.get("decision_rule")
        if decision_rule:
            remarks.append(f"决策: {decision_rule}")
        vlm_call_count = case.get("vlm_call_count")
        if vlm_call_count is not None:
            remarks.append(f"VLM调用{vlm_call_count}次")
    if case.get("vlm_image_mode"):
        remarks.append(f"VLM图像: {case.get('vlm_image_mode')}")
    if case.get("included_detection_count") is not None:
        remarks.append(f"included框: {case.get('included_detection_count')}")
    if not case.get("original_image_copied", True) and case.get("image_path"):
        remarks.append("原图缺失")
    if not case.get("normal_crop_image_copied", True) and case.get("normal_crop_path"):
        remarks.append("普通裁剪缺失")
    if case.get("error_type"):
        remarks.append(case["error_type"])
    if not remarks:
        return "—"
    return "；".join(remarks)


def _correctness_mark(case: dict[str, Any]) -> str:
    if case.get("ground_truth_count") is None:
        return "—"
    return "✅" if case.get("correct") else "❌"


def _build_text_description_compact(
    *,
    record_title: str,
    version: str,
    summary: dict[str, Any],
    case_results: list[dict[str, Any]],
    config: dict[str, Any] | None,
    record_note: str,
) -> str:
    config_section = _build_compact_config_section(config)
    prompt_table = _build_prompt_files_table(config)
    error_pattern = _build_error_pattern_text(case_results)
    vlm_metrics = summary.get("vlm_metrics") or summary.get("multi_round_metrics") or {}

    summary_rows = [
        "| 指标 | 数值 |",
        "|------|------|",
        f"| 测试样本数 | {summary.get('total_count', summary.get('total', 0))} |",
        f"| 判断正确数 | {summary.get('correct_count', summary.get('correct', 0))} |",
        f"| 判断错误数 | {summary.get('incorrect_count', summary.get('wrong', 0))} |",
        f"| 准确率 | {_format_accuracy(summary)} |",
        f"| 解析失败数 | {summary.get('parse_failure_count', 0)} |",
        f"| 流水线失败数 | {summary.get('pipeline_failure_count', 0)} |",
        f"| 最终不确定数 | {vlm_metrics.get('final_uncertain_count', '—')} |",
        f"| VLM 总调用次数 | {vlm_metrics.get('total_vlm_calls', '—')} |",
        f"| 平均每样本 VLM 调用次数 | {vlm_metrics.get('average_vlm_calls_per_sample', '—')} |",
        f"| 第二件搜索触发数 | {vlm_metrics.get('second_item_search_trigger_count', '—')} |",
        f"| 第二件验证触发数 | {vlm_metrics.get('second_item_verification_trigger_count', '—')} |",
        f"| 漏检纠正为2的数量 | {vlm_metrics.get('second_item_corrected_to_two_count', '—')} |",
        f"| 新增误报为2的数量 | {vlm_metrics.get('second_item_false_positive_count', '—')} |",
    ]
    summary_table = "\n".join(summary_rows)

    sample_rows = [
        "| 图片 | 源图ID | YOLO检测数量 | 预测 | 正确答案 | 是否正确 | 决策规则 | 错误类型 |",
        "|:----:|:-----:|:------------:|:----|:--------|:--------:|:---------|:--------:|",
    ]
    for case in case_results:
        prediction = _count_to_prediction_text(case.get("prediction_count"))
        ground_truth = _count_to_ground_truth_text(case.get("ground_truth_count"))
        yolo_count = _resolve_all_detection_count(case)
        sample_rows.append(
            "| {image} | {source_id} | {yolo_count} | {prediction} | {ground_truth} | {mark} | "
            "{decision_rule} | {error_type} |".format(
                image=_image_label(case),
                source_id=case.get("source_id", "—"),
                yolo_count=yolo_count,
                prediction=prediction,
                ground_truth=ground_truth,
                mark=_correctness_mark(case),
                decision_rule=case.get("decision_rule") or "—",
                error_type=case.get("error_type") or "—",
            )
        )
    sample_table = "\n".join(sample_rows)

    wrong_cases = [
        case
        for case in case_results
        if case.get("correct") is False and case.get("ground_truth_count") is not None
    ]
    wrong_rows = [
        "| 图片 | 源图ID | YOLO检测数量 | 预测 | 正确答案 | 决策规则 | 错误类型 |",
        "|:----:|:-----:|:------------:|:----|:--------|:---------|:--------:|",
    ]
    for case in wrong_cases:
        yolo_count = _resolve_all_detection_count(case)
        wrong_rows.append(
            f"| {_image_label(case)} | {case.get('source_id', '—')} | {yolo_count} | "
            f"{_count_to_prediction_text(case.get('prediction_count'))} | "
            f"{_count_to_ground_truth_text(case.get('ground_truth_count'))} | "
            f"{case.get('decision_rule') or '—'} | {case.get('error_type', '—')} |"
        )
    wrong_table = "\n".join(wrong_rows) if wrong_cases else "（无）"

    note_block = f"\n\n> {record_note}\n" if record_note else ""

    return f"""# {record_title} — 实验记录 v{version}{note_block}

## 基本思路

1. YOLO 检测，获得候选物品检测框
2. 对 1～2 个检测框计算最小外接矩形裁剪区域
3. 将普通裁剪图与带框裁剪图交给大模型对检测结果进行审查

```
YOLO 检测 → 裁剪区域 → 大模型审查物品数量
```

## 核心实验配置

{config_section}

## 使用的提示词

{prompt_table}

## 实验结果汇总

{summary_table}

## 逐样本结果表

{sample_table}

## 错误案例

{wrong_table}

> **错误模式统计**：{error_pattern}
"""


def _build_text_description(
    *,
    record_title: str,
    version: str,
    summary: dict[str, Any],
    case_results: list[dict[str, Any]],
    config: dict[str, Any] | None,
    prompt: str | None,
    record_note: str,
) -> str:
    prompt_text = prompt.strip() if prompt else "(占位)"
    config_section = _build_config_section(config)
    error_pattern = _build_error_pattern_text(case_results)
    suggestions = _build_improvement_suggestions(case_results)

    summary_rows = [
        "| 指标 | 数值 |",
        "|------|------|",
        f"| 测试样本数 | {summary['total']} |",
        f"| 已标注样本数 | {summary['annotated']} |",
        f"| 判断正确 | {summary['correct']} |",
        f"| 判断错误 | {summary['wrong']} |",
        f"| 准确率 | {_format_accuracy(summary)} |",
    ]
    multi_metrics = summary.get("multi_round_metrics")
    if multi_metrics:
        summary_rows.extend(
            [
                f"| Prompt 模式 | {multi_metrics['prompt_mode']} |",
                f"| VLM 总调用次数 | {multi_metrics['total_vlm_calls']} |",
                f"| 平均每样本 VLM 调用 | {multi_metrics['average_vlm_calls_per_sample']} |",
                f"| 第一轮为1并触发第二件验证 | {multi_metrics['evidence_gate_trigger_count']} |",
                f"| 满足双证据并升级为2 | {multi_metrics['evidence_gate_upgrade_count']} |",
                f"| 判为同一实体并保持1 | {multi_metrics['evidence_gate_same_entity_keep_count']} |",
                f"| 不确定并保持1 | {multi_metrics['evidence_gate_uncertain_keep_count']} |",
                f"| 证据不足并保持1 | {multi_metrics['evidence_gate_insufficient_evidence_keep_count']} |",
                f"| 第二轮解析失败但回退保持1 | {multi_metrics['evidence_gate_parse_failure_keep_count']} |",
                f"| 第二轮平均独立证据数 | {multi_metrics['evidence_gate_average_evidence_count']} |",
                f"| 结构化解析失败数 | {multi_metrics['structured_output_parse_failure_count']} |",
                f"| 结构化重试次数 | {multi_metrics['structured_output_retry_count']} |",
                f"| 有效预测数 | {multi_metrics['final_valid_prediction_count']} |",
                f"| 最终 uncertain 数 | {multi_metrics['final_uncertain_count']} |",
            ]
        )
        if multi_metrics.get("second_item_search_trigger_count") is not None:
            summary_rows.extend(
                [
                    f"| 第二件搜索触发数 | {multi_metrics['second_item_search_trigger_count']} |",
                    f"| 第二件搜索 positive | {multi_metrics['second_item_search_positive_count']} |",
                    f"| 第二件搜索 negative | {multi_metrics['second_item_search_negative_count']} |",
                    f"| 第二件验证触发数 | {multi_metrics['second_item_verification_trigger_count']} |",
                    f"| 漏检纠正为2 | {multi_metrics['second_item_corrected_to_two_count']} |",
                    f"| 新增误报为2 | {multi_metrics['second_item_false_positive_count']} |",
                    f"| 第二件 unresolved | {multi_metrics['second_item_unresolved_count']} |",
                ]
            )
    if summary.get("coverage") is not None:
        summary_rows.append(f"| 覆盖率 coverage | {summary['coverage']} |")
    if summary.get("valid_accuracy") is not None:
        summary_rows.append(f"| 有效准确率 valid_accuracy | {summary['valid_accuracy']} |")
    if summary.get("overall_accuracy") is not None:
        summary_rows.append(f"| 总体准确率 overall_accuracy | {summary['overall_accuracy']} |")
    summary_table = "\n".join(summary_rows)

    sample_rows = [
        "| 图片 | 源图ID | 大模型推理 | 正确答案 | 是否正确 | 备注 |",
        "|:----:|:-----:|:----------|:--------|:--------:|:-----|",
    ]
    for case in case_results:
        sample_rows.append(
            "| {image} | {source_id} | {prediction} | {ground_truth} | {mark} | {remark} |".format(
                image=_image_label(case),
                source_id=case.get("source_id", "—"),
                prediction=case.get("prediction_text", "—"),
                ground_truth=case.get("ground_truth_text", "无标注"),
                mark=_correctness_mark(case),
                remark=_remark_for_case(case),
            )
        )
    sample_table = "\n".join(sample_rows)

    correct_cases = [case for case in case_results if case.get("correct") is True]
    correct_lines = "\n".join(
        f"- **{_image_label(case)}**（源图 {case.get('source_id', '—')}）— 大模型推理：{case.get('prediction_text', '—')}"
        for case in correct_cases
    ) or "- （无）"

    wrong_cases = [
        case for case in case_results
        if case.get("correct") is False
        and case.get("ground_truth_count") is not None
    ]
    wrong_rows = [
        "| 图片 | 源图ID | 大模型推理 | 正确答案 | 错误类型 |",
        "|:----:|:-----:|:----------|:---------|:--------:|",
    ]
    for case in wrong_cases:
        wrong_rows.append(
            f"| {_image_label(case)} | {case.get('source_id', '—')} | "
            f"{case.get('prediction_text', '—')} | {case.get('ground_truth_text', '—')} | "
            f"{case.get('error_type', '—')} |"
        )
    wrong_table = "\n".join(wrong_rows)

    suggestion_lines = "\n".join(f"- {item}" for item in suggestions)
    note_block = f"\n\n> {record_note}\n" if record_note else ""

    return f"""# {record_title} — 实验记录 v{version}{note_block}

## 基本思路

1. YOLO 检测，获得候选物品检测框
2. 对 1～2 个检测框计算**最小外接矩形**裁剪区域
3. 将普通裁剪图与带框裁剪图交给大模型对检测结果进行审查

```
YOLO 检测 → 裁剪区域 → 大模型审查物品数量
```

---

## 实验配置

{config_section}

---

## 提示词

```
{prompt_text}
```

---

## 实验结果汇总

{summary_table}

{sample_table}

> **错误模式**：{error_pattern}

---

## 逐条记录

### ✅ 判断正确（{len(correct_cases)} 条）

{correct_lines}

### ❌ 判断错误（{len(wrong_cases)} 条）

{wrong_table}

---

## 错误模式分析

{error_pattern}

---

## 改进建议

{suggestion_lines}
"""


def write_experiment_record(
    case_results: list[dict],
    record_root: Path,
    record_version: str = "auto",
    record_title: str = "用大模型及时识别检测是否出错",
    record_note: str = "",
    config: dict | None = None,
    prompt: str | None = None,
    record_detail_level: RecordDetailLevel = "compact",
) -> Path:
    """Write experiment record directory and return the created version directory."""
    if record_detail_level not in {"compact", "debug"}:
        raise ValueError(f"record_detail_level 必须是 compact 或 debug: {record_detail_level}")
    if not case_results:
        raise ValueError("case_results 不能为空")

    if config is not None:
        config = dict(config)
        config["record_detail_level"] = record_detail_level

    version = resolve_record_version(record_root, record_version)
    version_dir = record_root / version
    version_dir.mkdir(parents=True, exist_ok=False)

    images_root = version_dir / "图片"
    images_root.mkdir(parents=True, exist_ok=True)

    enriched_cases: list[dict[str, Any]] = []
    for case in case_results:
        enriched = dict(case)
        prediction_count = enriched.get("prediction_count")
        ground_truth_count = enriched.get("ground_truth_count")
        parse_ok = bool(enriched.get("parse_ok", False))
        output_parse_ok = enriched.get("output_parse_ok", parse_ok)
        decision_resolved = enriched.get("decision_resolved")
        pipeline_ok = enriched.get("pipeline_ok", not enriched.get("pipeline_exception"))

        if "prediction_text" not in enriched:
            enriched["prediction_text"] = _count_to_prediction_text(prediction_count)
        if "ground_truth_text" not in enriched:
            enriched["ground_truth_text"] = _count_to_ground_truth_text(ground_truth_count)
        if "correct" not in enriched or "error_type" not in enriched:
            correct, error_type = compute_correctness(
                prediction_count=prediction_count,
                ground_truth_count=ground_truth_count,
                parse_ok=parse_ok,
                output_parse_ok=bool(output_parse_ok),
                decision_resolved=decision_resolved,
                pipeline_ok=bool(pipeline_ok),
                pipeline_stage_error=enriched.get("pipeline_stage_error"),
                decision_rule=enriched.get("decision_rule"),
            )
            enriched.setdefault("correct", correct)
            enriched.setdefault("error_type", error_type)

        case_id = enriched["case_id"]
        image_dir = images_root / f"图片{case_id}"
        image_dir.mkdir(parents=True, exist_ok=True)

        original_dst = image_dir / "原图.jpg"
        enriched["original_image_copied"] = _copy_image_safe(
            resolve_original_image_path(enriched),
            original_dst,
        )
        enriched["normal_crop_image_copied"] = _copy_image_safe(
            resolve_normal_crop_path(enriched),
            image_dir / "普通裁剪.jpg",
        )
        enriched["boxed_full_image_copied"] = _copy_image_safe(
            resolve_boxed_full_image_path(enriched),
            image_dir / "带框整图.jpg",
        )
        enriched["boxed_crop_image_copied"] = _copy_image_safe(
            resolve_boxed_crop_path(enriched),
            image_dir / "带框裁剪.jpg",
        )

        # multi 模式生成的新增视觉证据图也复制到本次实验记录中，
        # 避免结果 JSON 仅指向会被下一次运行覆盖的 output_dir。
        debug_images = enriched.get("debug_images")
        if isinstance(debug_images, dict) and debug_images:
            evidence_dir = image_dir / "第二轮新增视觉证据"
            evidence_dir.mkdir(parents=True, exist_ok=True)
            evidence_names = {
                "second_item_context_raw": "无框联合上下文.png",
                "second_item_candidates_ab": "候选AB标注图.png",
                "second_item_candidate_b_zoom": "候选B局部放大图.png",
            }
            copied_debug_images: dict[str, str] = {}
            for key, source_path in debug_images.items():
                safe_name = evidence_names.get(str(key), f"{str(key)}.png")
                destination = evidence_dir / safe_name
                if _copy_image_safe(source_path, destination):
                    copied_debug_images[str(key)] = str(destination)
            enriched["debug_images"] = copied_debug_images

        enriched["record_image_dir"] = str(image_dir)
        ensure_all_detection_count(enriched)
        enriched_cases.append(strip_deprecated_image_fields_recursive(enriched))

    full_summary = _build_summary(enriched_cases)
    full_summary["version"] = version
    full_summary["record_title"] = record_title
    if config is not None:
        full_summary["config"] = config

    is_compact = record_detail_level == "compact"
    output_cases = (
        [_compact_case_record(case, version_dir) for case in enriched_cases]
        if is_compact
        else enriched_cases
    )
    output_summary = (
        _build_compact_summary(full_summary, config) if is_compact else full_summary
    )

    if is_compact:
        readme_text = _build_readme_compact(
            record_title=record_title,
            version=version,
            summary=output_summary,
            case_results=enriched_cases,
        )
        description_text = _build_text_description_compact(
            record_title=record_title,
            version=version,
            summary=output_summary,
            case_results=enriched_cases,
            config=config,
            record_note=record_note,
        )
    else:
        readme_text = _build_readme(
            record_title=record_title,
            version=version,
            summary=full_summary,
            case_results=enriched_cases,
            record_note=record_note,
        )
        description_text = _build_text_description(
            record_title=record_title,
            version=version,
            summary=full_summary,
            case_results=enriched_cases,
            config=config,
            prompt=prompt,
            record_note=record_note,
        )

    (version_dir / "README.md").write_text(readme_text, encoding="utf-8")
    (version_dir / "文本描述.md").write_text(description_text, encoding="utf-8")
    (version_dir / "result_summary.json").write_text(
        json.dumps(output_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    write_result_detail_records(version_dir, output_cases)

    return version_dir
