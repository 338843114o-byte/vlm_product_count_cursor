"""实验记录与流水线结果中的规范图片路径字段。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sample_image_workspace import absolute_from_root

DEPRECATED_IMAGE_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "debug_path",
        "screenshot_path",
        "duplicate_crop_path",
        "vlm_pure_box_crop_path",
        "vlm_box_only_crop_path",
        "annotated_crop_vlm_clean_image_path",
        "vlm_annotated_image_clean",
        "vlm_box_labels_visible",
        "vlm_box_confidence_visible",
        "crop_image_copied",
        "raw_crop_image_copied",
        "annotated_crop_image_copied",
        "annotated_crop_vlm_clean_image_copied",
        "full_annotated_image_copied",
        "original_image_path",
        "normal_crop_path",
        "boxed_full_image_path",
        "boxed_crop_path",
        "raw_crop_image_path",
        "annotated_crop_image_path",
        "full_annotated_image_path",
        "crop_path",
    }
)


def strip_deprecated_image_fields_recursive(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: strip_deprecated_image_fields_recursive(item)
            for key, item in value.items()
            if key not in DEPRECATED_IMAGE_RECORD_KEYS
        }
    if isinstance(value, list):
        return [strip_deprecated_image_fields_recursive(item) for item in value]
    return value


def _experiment_root_from_case(case: dict[str, Any]) -> Path | None:
    result_json = case.get("result_json_path")
    if result_json:
        return Path(result_json).parent
    sample_output_dir = case.get("sample_output_dir")
    return Path(sample_output_dir) if sample_output_dir else None


def _resolve_from_images(case: dict[str, Any], key: str) -> str | None:
    relative_path = (case.get("images") or {}).get(key)
    if not relative_path:
        return None
    root = _experiment_root_from_case(case)
    if root is None:
        return relative_path
    return str(absolute_from_root(relative_path, root))


def resolve_original_image_path(case: dict[str, Any]) -> str | None:
    return _resolve_from_images(case, "original") or case.get("image_path")


def resolve_normal_crop_path(case: dict[str, Any]) -> str | None:
    return _resolve_from_images(case, "normal_crop")


def resolve_boxed_full_image_path(case: dict[str, Any]) -> str | None:
    return _resolve_from_images(case, "boxed_full")


def resolve_boxed_crop_path(case: dict[str, Any]) -> str | None:
    return _resolve_from_images(case, "boxed_crop")
