"""管理每个样本的四张规范图片、临时目录与路径一致性。"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from PIL import Image

CANONICAL_IMAGE_KEYS: tuple[str, ...] = (
    "original",
    "normal_crop",
    "boxed_full",
    "boxed_crop",
)


def assert_safe_output_directory(sample_dir: Path, input_image_path: Path) -> None:
    if sample_dir.resolve() == input_image_path.parent.resolve():
        raise RuntimeError("输出目录不能与输入图片目录相同，拒绝清理")


def cleanup_sample_files(sample_dir: Path, stem: str) -> list[str]:
    """清理当前样本上一次运行产生的图片、结果和临时文件。"""
    removed: list[str] = []
    if sample_dir.is_dir():
        for path in sample_dir.glob(f"{stem}_*.jpg"):
            if path.is_file():
                path.unlink()
                removed.append(path.name)
        result_path = sample_dir / f"{stem}_yolo_crop_vlm_result.json"
        if result_path.is_file():
            result_path.unlink()
            removed.append(result_path.name)

    debug_dir = sample_dir / "debug"
    if debug_dir.is_dir():
        for path in debug_dir.glob(f"{stem}_*"):
            if path.is_file():
                path.unlink()
                removed.append(f"debug/{path.name}")

    tmp_root = sample_dir / ".tmp_vlm"
    if tmp_root.is_dir():
        shutil.rmtree(tmp_root, ignore_errors=True)
        removed.append(".tmp_vlm/")
    return removed


def save_pil_image(output_path: Path, image: Image.Image, quality: int = 95) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, quality=quality)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"图片保存失败: {output_path}")


def relative_to_root(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def absolute_from_root(relative_path: str, root: Path) -> Path:
    path = Path(relative_path)
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()


class SampleImageWorkspace:
    def __init__(
        self,
        *,
        sample_dir: Path,
        stem: str,
        experiment_root: Path,
        input_image_path: Path,
        save_debug_images: bool = False,
    ) -> None:
        self.sample_dir = sample_dir
        self.stem = stem
        self.experiment_root = experiment_root.resolve()
        self.input_image_path = input_image_path
        self.save_debug_images = save_debug_images
        self.images: dict[str, str] = {}

    def prepare_output_directory(self) -> list[str]:
        assert_safe_output_directory(self.sample_dir, self.input_image_path)
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        return cleanup_sample_files(self.sample_dir, self.stem)

    def save_canonical_images(
        self,
        *,
        source_image_path: Path,
        original_image: Image.Image,
        boxed_full_image: Image.Image,
        crop_box: tuple[int, int, int, int],
        crop_boxed_full_image_fn: Any,
    ) -> dict[str, str]:
        original_path = self.sample_dir / f"{self.stem}_original.jpg"
        normal_crop_path = self.sample_dir / f"{self.stem}_normal_crop.jpg"
        boxed_full_path = self.sample_dir / f"{self.stem}_boxed_full.jpg"
        boxed_crop_path = self.sample_dir / f"{self.stem}_boxed_crop.jpg"

        if source_image_path.exists():
            shutil.copy2(source_image_path, original_path)
        else:
            save_pil_image(original_path, original_image)
        save_pil_image(normal_crop_path, original_image.crop(crop_box))
        save_pil_image(boxed_full_path, boxed_full_image)
        save_pil_image(
            boxed_crop_path,
            crop_boxed_full_image_fn(boxed_full_image, crop_box),
        )

        for path in (original_path, normal_crop_path, boxed_full_path, boxed_crop_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"图片保存失败: {path}")

        self.images = {
            "original": relative_to_root(original_path, self.experiment_root),
            "normal_crop": relative_to_root(normal_crop_path, self.experiment_root),
            "boxed_full": relative_to_root(boxed_full_path, self.experiment_root),
            "boxed_crop": relative_to_root(boxed_crop_path, self.experiment_root),
        }
        return dict(self.images)

    def path_for_image_key(self, key: str) -> Path:
        relative_path = self.images.get(key)
        if not relative_path:
            raise KeyError(f"images 中不存在键: {key}")
        return absolute_from_root(relative_path, self.experiment_root)

    def cleanup_temp(self) -> None:
        tmp_root = self.sample_dir / ".tmp_vlm"
        if tmp_root.is_dir():
            shutil.rmtree(tmp_root, ignore_errors=True)

    def build_result_image_fields(self) -> dict[str, Any]:
        return {"images": dict(self.images)}

    def validate_record_consistency(self, result_record: dict[str, Any]) -> None:
        recorded_paths = {
            absolute_from_root(path, self.experiment_root)
            for path in result_record.get("images", {}).values()
        }
        actual_paths = {
            path.resolve() for path in self.sample_dir.glob(f"{self.stem}_*.jpg")
        }
        missing = recorded_paths - actual_paths
        unrecorded = actual_paths - recorded_paths
        if missing:
            raise RuntimeError(
                "记录中存在但磁盘不存在的图片: "
                + ", ".join(str(path) for path in sorted(missing))
            )
        if unrecorded:
            raise RuntimeError(
                "磁盘中存在但记录未登记的图片: "
                + ", ".join(str(path) for path in sorted(unrecorded))
            )
