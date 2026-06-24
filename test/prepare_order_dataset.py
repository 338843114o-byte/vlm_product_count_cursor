#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
订单数据集预处理脚本。

功能：
1. 读取本地或网络上的 .xlsx / .csv 文件；
2. 保留并校验订单编号；
3. 解析一个或多个订单视频 URL；
4. 解析“标准答案”，计算 ground_truth_count；
5. 输出：
   prepared_dataset/
   ├── dataset_manifest.json
   └── preprocess_errors.json

本脚本不运行 YOLO，也不调用 VLM。

依赖：
    pip install openpyxl requests

直接处理当前数据集：
    python prepare_order_dataset.py

处理其他文件：
    python prepare_order_dataset.py \
        --input /path/to/orders.xlsx \
        --output-dir prepared_dataset
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote, urlparse

DEFAULT_INPUT = (
    "https://nwmoss.oss-cn-shenzhen.aliyuncs.com/"
    "zenith/public/7a19f6586d124607a23abf356cb98153.xlsx"
)

REQUIRED_FIELDS = {
    "order_id": ("订单编号", "order_id", "orderid", "订单号"),
    "video_urls": ("订单视频", "video_urls", "video_url", "视频地址", "视频链接"),
    "standard_answer": ("标准答案", "standard_answer", "ground_truth", "答案"),
}

COUNT_KEYS = ("count", "quantity", "num", "数量")
ANSWER_LIST_KEYS = (
    "items",
    "products",
    "skuList",
    "skus",
    "answer",
    "standard_answer",
    "商品列表",
)


class DatasetFatalError(RuntimeError):
    """文件级错误，例如缺少必要列或无法读取输入文件。"""


class RowValidationError(ValueError):
    """单行数据错误。"""


@dataclass(frozen=True)
class SourceRow:
    row_number: int
    values: Mapping[str, Any]
    cell_types: Mapping[str, str]


def normalize_header(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", "", str(value)).strip().lower()


def build_field_mapping(headers: Sequence[str]) -> dict[str, str]:
    normalized_to_original: dict[str, str] = {}

    for header in headers:
        normalized = normalize_header(header)
        if normalized and normalized not in normalized_to_original:
            normalized_to_original[normalized] = header

    mapping: dict[str, str] = {}
    missing: list[str] = []

    for canonical_name, aliases in REQUIRED_FIELDS.items():
        matched = None
        for alias in aliases:
            candidate = normalized_to_original.get(normalize_header(alias))
            if candidate is not None:
                matched = candidate
                break

        if matched is None:
            missing.append(aliases[0])
        else:
            mapping[canonical_name] = matched

    if missing:
        raise DatasetFatalError(
            "缺少必要列："
            + "、".join(missing)
            + f"。实际列名：{list(headers)}"
        )

    return mapping


def is_http_url(value: str) -> bool:
    try:
        parsed = urlparse(value)
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def parse_structured_text(raw_value: Any, field_name: str) -> Any:
    """
    将 Excel/CSV 单元格中的 JSON 或 Python 字面量转换为 Python 对象。

    支持：
    - 严格 JSON；
    - 单引号形式的 Python 列表/字典；
    - 已经是 list/dict 的对象。
    """
    if isinstance(raw_value, (list, tuple, dict)):
        return raw_value

    if raw_value is None:
        raise RowValidationError(f"{field_name}为空")

    text = str(raw_value).strip()
    if not text:
        raise RowValidationError(f"{field_name}为空")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError) as exc:
        raise RowValidationError(
            f"{field_name}不是有效的 JSON/列表格式"
        ) from exc


def parse_order_id(raw_value: Any, cell_type: str = "") -> str:
    """
    尽可能安全地把订单编号转换成字符串。

    重要：
    Excel 数值单元格只能可靠保存约 15 位十进制有效数字。
    因此，超过 15 位且被存成数值的订单编号会被判为异常，
    防止把已经失真的编号写入测试集。
    """
    if raw_value is None:
        raise RowValidationError("订单编号为空")

    if isinstance(raw_value, bool):
        raise RowValidationError("订单编号不能是布尔值")

    if isinstance(raw_value, str):
        order_id = raw_value.strip()
        if not order_id:
            raise RowValidationError("订单编号为空")

        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+", order_id):
            raise RowValidationError(
                "订单编号是科学计数法字符串，无法确认原始末尾数字"
            )

        return order_id

    if isinstance(raw_value, int):
        order_id = str(raw_value)
        if len(order_id.lstrip("+-")) > 15:
            raise RowValidationError(
                "订单编号被 Excel 存成超过 15 位的数值，可能已经丢失精度；"
                "请在原始表中将该列改为文本后重新导出"
            )
        return order_id

    if isinstance(raw_value, float):
        if not math.isfinite(raw_value):
            raise RowValidationError("订单编号不是有限数值")
        if not raw_value.is_integer():
            raise RowValidationError(f"订单编号包含小数：{raw_value!r}")

        order_id = format(raw_value, ".0f")
        if abs(raw_value) >= 1e15 or len(order_id.lstrip("+-")) > 15:
            raise RowValidationError(
                "订单编号被 Excel 存成超过 15 位的浮点数，可能已经丢失精度；"
                "请在原始表中将该列改为文本后重新导出"
            )
        return order_id

    order_id = str(raw_value).strip()
    if not order_id:
        raise RowValidationError("订单编号为空")
    return order_id


def parse_video_urls(raw_value: Any) -> list[str]:
    """
    解析订单视频。

    当前数据集中的格式是 JSON 数组，例如：
        ["https://...main.mp4", "https://...sub.mp4"]

    同时兼容：
    - 单个 URL；
    - Python 单引号列表；
    - 使用换行或分号分隔的多个 URL。
    """
    if raw_value is None:
        raise RowValidationError("订单视频为空")

    if isinstance(raw_value, (list, tuple)):
        candidates = list(raw_value)
    else:
        text = str(raw_value).strip()
        if not text:
            raise RowValidationError("订单视频为空")

        if is_http_url(text):
            candidates = [text]
        else:
            try:
                parsed = parse_structured_text(text, "订单视频")
                if isinstance(parsed, str):
                    candidates = [parsed]
                elif isinstance(parsed, (list, tuple)):
                    candidates = list(parsed)
                else:
                    raise RowValidationError("订单视频必须是 URL 或 URL 列表")
            except RowValidationError:
                # 最后兼容换行/分号分隔；不使用逗号切分，避免破坏带参数的 URL。
                split_values = [
                    item.strip()
                    for item in re.split(r"[\n\r;；]+", text)
                    if item.strip()
                ]
                if split_values and all(is_http_url(item) for item in split_values):
                    candidates = split_values
                else:
                    raise

    urls: list[str] = []
    seen: set[str] = set()

    for index, candidate in enumerate(candidates, start=1):
        if candidate is None:
            raise RowValidationError(f"第 {index} 个视频 URL 为空")

        url = str(candidate).strip()
        if not is_http_url(url):
            raise RowValidationError(f"第 {index} 个视频 URL 非法：{url!r}")

        if url not in seen:
            seen.add(url)
            urls.append(url)

    if not urls:
        raise RowValidationError("没有解析出有效的视频 URL")

    return urls


def parse_non_negative_integer(raw_value: Any, field_name: str) -> int:
    if isinstance(raw_value, bool):
        raise RowValidationError(f"{field_name}不能是布尔值")

    if isinstance(raw_value, int):
        value = raw_value
    elif isinstance(raw_value, float):
        if not math.isfinite(raw_value) or not raw_value.is_integer():
            raise RowValidationError(f"{field_name}不是整数：{raw_value!r}")
        value = int(raw_value)
    elif isinstance(raw_value, str):
        text = raw_value.strip()
        if not re.fullmatch(r"\d+", text):
            raise RowValidationError(f"{field_name}不是非负整数：{raw_value!r}")
        value = int(text)
    else:
        raise RowValidationError(f"{field_name}类型不正确：{type(raw_value).__name__}")

    if value < 0:
        raise RowValidationError(f"{field_name}不能为负数")

    return value


def item_count(item: Any, item_index: int) -> int:
    """
    计算标准答案中的单个商品项数量。

    优先读取 count / quantity / num / 数量。
    如果商品列表的元素本身不带数量字段，则按“每个列表元素代表 1 件”处理。
    """
    if isinstance(item, dict):
        for key in COUNT_KEYS:
            if key in item:
                return parse_non_negative_integer(
                    item[key], f"标准答案第 {item_index} 项的 {key}"
                )
        return 1

    # 列表中直接存 SKU、商品名等时，每个元素按 1 件处理。
    if isinstance(item, (str, int, float)):
        return 1

    raise RowValidationError(
        f"标准答案第 {item_index} 项类型不支持：{type(item).__name__}"
    )


def parse_ground_truth_count(raw_value: Any) -> int:
    """
    解析标准答案并计算商品总数。

    当前文件示例：
        [
          {"skuName": "...", "count": 1, "sku": "..."},
          {"skuName": "...", "count": 2, "sku": "..."}
        ]

    ground_truth_count = 1 + 2 = 3
    """
    answer = parse_structured_text(raw_value, "标准答案")

    if isinstance(answer, dict):
        # 兼容 {"items": [...]} / {"products": [...]} 等包装格式。
        for key in ANSWER_LIST_KEYS:
            if key in answer:
                answer = answer[key]
                break
        else:
            # 兼容 {"count": 2} 或单个商品字典。
            for key in COUNT_KEYS:
                if key in answer:
                    return parse_non_negative_integer(
                        answer[key], f"标准答案的 {key}"
                    )
            answer = [answer]

    if not isinstance(answer, (list, tuple)):
        raise RowValidationError("标准答案必须是商品列表或包含商品列表的字典")

    total = 0
    for index, item in enumerate(answer, start=1):
        total += item_count(item, index)

    return total


def read_xlsx(path: Path, sheet_name: str | None) -> tuple[list[str], list[SourceRow]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise DatasetFatalError(
            "缺少 openpyxl，请先执行：pip install openpyxl requests"
        ) from exc

    try:
        workbook = load_workbook(
            filename=path,
            read_only=True,
            data_only=True,
        )
    except Exception as exc:
        raise DatasetFatalError(f"无法读取 Excel 文件：{path}") from exc

    try:
        if sheet_name:
            if sheet_name not in workbook.sheetnames:
                raise DatasetFatalError(
                    f"工作表 {sheet_name!r} 不存在，可选工作表：{workbook.sheetnames}"
                )
            worksheet = workbook[sheet_name]
        else:
            worksheet = workbook.active

        row_iterator = worksheet.iter_rows()
        try:
            header_cells = next(row_iterator)
        except StopIteration as exc:
            raise DatasetFatalError("Excel 文件没有数据") from exc

        headers = [
            str(cell.value).strip() if cell.value is not None else ""
            for cell in header_cells
        ]

        if not any(headers):
            raise DatasetFatalError("Excel 第一行没有有效列名")

        rows: list[SourceRow] = []

        for row_number, cells in enumerate(row_iterator, start=2):
            values = {
                headers[index]: cell.value
                for index, cell in enumerate(cells)
                if index < len(headers) and headers[index]
            }
            cell_types = {
                headers[index]: str(cell.data_type or "")
                for index, cell in enumerate(cells)
                if index < len(headers) and headers[index]
            }

            if not any(
                value is not None and str(value).strip() != ""
                for value in values.values()
            ):
                continue

            rows.append(
                SourceRow(
                    row_number=row_number,
                    values=values,
                    cell_types=cell_types,
                )
            )

        return headers, rows
    finally:
        workbook.close()


def read_csv_file(path: Path, encoding: str | None) -> tuple[list[str], list[SourceRow]]:
    encodings = [encoding] if encoding else ["utf-8-sig", "utf-8", "gb18030"]
    last_error: Exception | None = None

    for candidate_encoding in encodings:
        if candidate_encoding is None:
            continue

        try:
            with path.open("r", encoding=candidate_encoding, newline="") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames is None:
                    raise DatasetFatalError("CSV 文件没有表头")

                headers = [
                    str(field).strip() if field is not None else ""
                    for field in reader.fieldnames
                ]
                rows: list[SourceRow] = []

                for row_number, row in enumerate(reader, start=2):
                    values = {
                        str(key).strip(): value
                        for key, value in row.items()
                        if key is not None and str(key).strip()
                    }

                    if not any(
                        value is not None and str(value).strip() != ""
                        for value in values.values()
                    ):
                        continue

                    rows.append(
                        SourceRow(
                            row_number=row_number,
                            values=values,
                            cell_types={},
                        )
                    )

                return headers, rows
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

    raise DatasetFatalError(
        f"无法解码 CSV 文件：{path}。尝试过编码：{encodings}"
    ) from last_error


def read_dataset(
    path: Path,
    sheet_name: str | None,
    csv_encoding: str | None,
) -> tuple[list[str], list[SourceRow]]:
    suffix = path.suffix.lower()

    if suffix == ".xlsx":
        return read_xlsx(path, sheet_name)

    if suffix == ".csv":
        return read_csv_file(path, csv_encoding)

    raise DatasetFatalError(
        f"只支持 .xlsx 和 .csv，当前文件为：{path.name}"
    )


def guess_download_filename(url: str) -> str:
    parsed = urlparse(url)
    name = Path(unquote(parsed.path)).name
    if name.lower().endswith((".xlsx", ".csv")):
        return name
    return "downloaded_dataset.xlsx"


def download_file(url: str, destination: Path, timeout: int) -> None:
    try:
        import requests
    except ImportError as exc:
        raise DatasetFatalError(
            "输入是网络 URL，但缺少 requests，请执行：pip install requests"
        ) from exc

    try:
        with requests.get(
            url,
            stream=True,
            timeout=(15, timeout),
            headers={"User-Agent": "order-dataset-preprocessor/1.0"},
        ) as response:
            response.raise_for_status()
            with destination.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk)
    except Exception as exc:
        raise DatasetFatalError(f"下载输入文件失败：{url}") from exc

    if not destination.exists() or destination.stat().st_size == 0:
        raise DatasetFatalError(f"下载后的文件为空：{url}")


def resolve_input(
    input_source: str,
    temp_directory: Path,
    timeout: int,
) -> Path:
    if is_http_url(input_source):
        destination = temp_directory / guess_download_filename(input_source)
        print(f"[INFO] 正在下载：{input_source}")
        download_file(input_source, destination, timeout)
        print(f"[INFO] 已下载到临时文件：{destination}")
        return destination

    path = Path(input_source).expanduser().resolve()
    if not path.is_file():
        raise DatasetFatalError(f"输入文件不存在：{path}")
    return path


def safe_raw_value(value: Any, max_length: int = 1000) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value

    text = str(value)
    if len(text) <= max_length:
        return text
    return text[:max_length] + "...<truncated>"


def atomic_write_json(path: Path, data: Any) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temp_path.replace(path)


def preprocess(
    headers: Sequence[str],
    rows: Iterable[SourceRow],
    source_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    field_mapping = build_field_mapping(headers)

    orders: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    seen_order_ids: dict[str, int] = {}
    total_rows = 0

    for source_row in rows:
        total_rows += 1
        raw_order_id = source_row.values.get(field_mapping["order_id"])
        raw_video_urls = source_row.values.get(field_mapping["video_urls"])
        raw_standard_answer = source_row.values.get(
            field_mapping["standard_answer"]
        )

        order_id_for_error: str | None = None

        try:
            order_id_for_error = parse_order_id(
                raw_order_id,
                source_row.cell_types.get(field_mapping["order_id"], ""),
            )

            if order_id_for_error in seen_order_ids:
                first_row = seen_order_ids[order_id_for_error]
                raise RowValidationError(
                    f"订单编号重复，首次出现在第 {first_row} 行"
                )

            video_urls = parse_video_urls(raw_video_urls)
            ground_truth_count = parse_ground_truth_count(raw_standard_answer)

            orders.append(
                {
                    "order_id": order_id_for_error,
                    "video_urls": video_urls,
                    "ground_truth_count": ground_truth_count,
                }
            )
            seen_order_ids[order_id_for_error] = source_row.row_number

        except RowValidationError as exc:
            errors.append(
                {
                    "row_number": source_row.row_number,
                    "order_id": order_id_for_error,
                    "reason": str(exc),
                    "raw_values": {
                        "订单编号": safe_raw_value(raw_order_id),
                        "订单视频": safe_raw_value(raw_video_urls),
                        "标准答案": safe_raw_value(raw_standard_answer),
                    },
                }
            )

    manifest = {"orders": orders}
    error_report = {
        "source": source_name,
        "total_data_rows": total_rows,
        "valid_order_count": len(orders),
        "error_count": len(errors),
        "errors": errors,
    }

    return manifest, error_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将订单 Excel/CSV 预处理为 dataset_manifest.json。"
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="本地 .xlsx/.csv 路径或 HTTP(S) URL。",
    )
    parser.add_argument(
        "--output-dir",
        default="prepared_dataset",
        help="输出目录，默认：prepared_dataset",
    )
    parser.add_argument(
        "--sheet-name",
        default=None,
        help="Excel 工作表名称；不填写时使用当前活动工作表。",
    )
    parser.add_argument(
        "--csv-encoding",
        default=None,
        help="CSV 编码；不填写时依次尝试 utf-8-sig、utf-8、gb18030。",
    )
    parser.add_argument(
        "--download-timeout",
        type=int,
        default=120,
        help="网络文件下载读取超时秒数，默认：120。",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="存在任何异常行时以非零状态码退出。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "dataset_manifest.json"
    errors_path = output_dir / "preprocess_errors.json"

    try:
        with tempfile.TemporaryDirectory(prefix="order_dataset_") as temp_dir:
            input_path = resolve_input(
                args.input,
                Path(temp_dir),
                args.download_timeout,
            )

            print(f"[INFO] 正在读取：{input_path}")
            headers, rows = read_dataset(
                input_path,
                args.sheet_name,
                args.csv_encoding,
            )

            manifest, error_report = preprocess(
                headers=headers,
                rows=rows,
                source_name=args.input,
            )

        atomic_write_json(manifest_path, manifest)
        atomic_write_json(errors_path, error_report)

    except DatasetFatalError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[ERROR] 用户中断。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(
            f"[ERROR] 未预期异常：{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    valid_count = error_report["valid_order_count"]
    error_count = error_report["error_count"]
    total_rows = error_report["total_data_rows"]

    print("=" * 72)
    print("订单数据集预处理完成")
    print(f"数据行总数：{total_rows}")
    print(f"有效订单数：{valid_count}")
    print(f"异常数据数：{error_count}")
    print(f"数据清单：{manifest_path}")
    print(f"异常记录：{errors_path}")
    print("=" * 72)

    if args.fail_on_error and error_count > 0:
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
