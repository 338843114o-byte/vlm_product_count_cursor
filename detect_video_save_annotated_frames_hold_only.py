#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基于压缩包中的图片生成方式：
- 使用 Ultralytics YOLO OBB 对视频逐帧检测
- 只保留目标商品类别
- 按置信度从高到低排序
- 只取前 max_items 个检测框
- 每一帧画红色矩形框（不显示类别名、置信度等文字）
- 保存视频所有帧的带框图片

说明：
这个脚本不新增 YOLO Pose，不做人手关键点检测，完全沿用压缩包的核心思路。
它之所以能“尽量只框手上的物品”，依赖于：
1. 你的商品模型本身在当前场景下更容易把手上商品打成高置信度；
2. 只保留前 max_items 个框；
3. 适当调高 conf，可以进一步压掉售货柜中的低置信度商品。

如果你的视频场景和压缩包一致，通常这样就够了。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

DEFAULT_MODEL_PATH = "/home/xyj/vlm_product_count_cursor/yolo11x.pt"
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 YOLO OBB 对视频逐帧检测，并保存所有帧的带框图片（仅红框，无文字）。"
    )
    parser.add_argument("--video_path", type=str, required=True, help="输入视频路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help=f"YOLO 模型路径，默认：{DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="推理设备，例如 0、cpu。若已设置 CUDA_VISIBLE_DEVICES=7，则这里仍写 0。",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值")
    parser.add_argument("--iou", type=float, default=0.70, help="NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=1024, help="推理尺寸")
    parser.add_argument("--line_width", type=int, default=3, help="矩形框线宽")
    parser.add_argument(
        "--max_items",
        type=int,
        default=2,
        help="每帧最多保留多少个最高置信度商品框。为了只保留手上商品，建议设为 2 或 3。",
    )
    parser.add_argument(
        "--frame_prefix",
        type=str,
        default="frame",
        help="输出帧文件名前缀",
    )
    parser.add_argument(
        "--save_json",
        action="store_true",
        help="是否额外保存每帧检测结果 JSON",
    )
    parser.add_argument(
        "--save_video",
        action="store_true",
        help="是否额外保存一个带框视频",
    )
    parser.add_argument(
        "--video_codec",
        type=str,
        default="mp4v",
        help="输出视频编码，默认 mp4v",
    )
    return parser.parse_args()


def extract_all_detections(yolo_result: Any) -> list[dict[str, Any]]:
    """复用压缩包思路：从一次 YOLO 结果中提取有效 OBB 水平外接框。"""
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

        x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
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


def draw_boxes_only(frame_bgr, detections: list[dict[str, Any]], line_width: int = 3):
    """只画红色矩形框，不显示类别名和置信度。"""
    out = frame_bgr.copy()
    image_height, image_width = out.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        x1 = max(0, min(image_width - 1, int(round(x1))))
        y1 = max(0, min(image_height - 1, int(round(y1))))
        x2 = max(0, min(image_width, int(round(x2))))
        y2 = max(0, min(image_height, int(round(y2))))
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), line_width)

    return out


def main() -> int:
    args = parse_args()

    video_path = Path(args.video_path)
    output_dir = Path(args.output_dir)
    frames_dir = output_dir / "annotated_frames"
    json_dir = output_dir / "frame_json"

    if not video_path.exists():
        raise FileNotFoundError(f"视频不存在：{video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    if args.save_json:
        json_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("YOLO 视频逐帧商品检测（沿用压缩包逻辑）")
    print(f"输入视频：{video_path}")
    print(f"输出目录：{output_dir}")
    print(f"带框帧目录：{frames_dir}")
    print(f"模型路径：{args.model_path}")
    print(f"设备：{args.device}")
    print(f"conf：{args.conf}")
    print(f"iou：{args.iou}")
    print(f"imgsz：{args.imgsz}")
    print(f"max_items：{args.max_items}")
    print("说明：每帧只保留最高置信度的前 max_items 个商品框。")
    print("=" * 88)

    model = YOLO(args.model_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*args.video_codec)
        video_out_path = output_dir / f"{video_path.stem}_annotated.mp4"
        writer = cv2.VideoWriter(str(video_out_path), fourcc, fps if fps > 0 else 25.0, (width, height))
        print(f"输出视频：{video_out_path}")

    frame_index = 0
    saved_count = 0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_index += 1

            # 直接把 ndarray 传给 Ultralytics，保持逐帧处理
            results = model.predict(
                source=frame_bgr,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )
            yolo_result = results[0]

            all_detections = extract_all_detections(yolo_result)
            selected_detections = all_detections[: args.max_items]
            annotated = draw_boxes_only(frame_bgr, selected_detections, args.line_width)

            frame_name = f"{args.frame_prefix}_{frame_index:06d}.jpg"
            frame_out_path = frames_dir / frame_name
            cv2.imwrite(str(frame_out_path), annotated)
            saved_count += 1

            if writer is not None:
                writer.write(annotated)

            if args.save_json:
                record = {
                    "frame_index": frame_index,
                    "source_video": str(video_path),
                    "selected_count": len(selected_detections),
                    "all_detection_count": len(all_detections),
                    "selected_detections": selected_detections,
                    "all_detections": all_detections,
                    "saved_frame_path": str(frame_out_path),
                }
                with open(json_dir / f"{args.frame_prefix}_{frame_index:06d}.json", "w", encoding="utf-8") as f:
                    json.dump(record, f, ensure_ascii=False, indent=2)

            if frame_index % 50 == 0 or frame_index == total_frames:
                if total_frames > 0:
                    print(f"[进度] {frame_index}/{total_frames} 帧已处理")
                else:
                    print(f"[进度] 已处理 {frame_index} 帧")

    finally:
        cap.release()
        if writer is not None:
            writer.release()

    print("=" * 88)
    print(f"处理完成，共保存 {saved_count} 张带框帧图片")
    print(f"带框帧目录：{frames_dir}")
    if args.save_json:
        print(f"JSON 目录：{json_dir}")
    if args.save_video:
        print(f"带框视频已保存到：{output_dir / (video_path.stem + '_annotated.mp4')}")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
