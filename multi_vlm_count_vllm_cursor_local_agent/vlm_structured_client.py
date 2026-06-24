"""商品数量任务专用的结构化 VLM 客户端。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import httpx

OutputConstraintMode = Literal["auto", "json_schema", "guided_choice", "plain_json"]
VlmInputMode = Literal["raw_only", "annotated_only", "raw_and_annotated"]
StructuredProfile = Literal["count", "second_item_verify"]

MAX_ITEM_COUNT = 3
CHAT_COMPLETION_TIMEOUT_SECONDS = 300.0
COUNT_MIN_MAX_TOKENS = 96

COUNT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "count": {"type": "integer", "enum": [0, 1, 2, 3]},
        "uncertain": {"type": "boolean"},
    },
    "required": ["count", "uncertain"],
    "additionalProperties": False,
}

SECOND_ITEM_VERIFY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "relation": {
            "type": "string",
            "enum": ["same_entity", "two_independent_entities", "uncertain"],
        },
        "evidence_types": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "separate_boundary",
                    "independent_seal_or_end",
                    "occlusion_order",
                    "independent_thickness_or_orientation",
                    "separate_grip",
                    "cross_view_consistency",
                ],
            },
            "uniqueItems": True,
            "maxItems": 6,
        },
        "evidence": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "maxItems": 6,
        },
        "uncertain": {"type": "boolean"},
    },
    "required": ["relation", "evidence_types", "evidence", "uncertain"],
    "additionalProperties": False,
}

STRUCTURED_OUTPUT_SUFFIX = (
    "\n\n不要输出思考过程、分析、Markdown 或 <think> 标签。"
    "只输出要求的结果。"
)

SECOND_ITEM_VERIFY_OUTPUT_SUFFIX = (
    "\n\n只输出第二件商品验证 JSON。"
    "不要输出思考过程、Markdown、代码块或其它字段。"
)

REPAIR_PROMPT_TEMPLATE = """上一次输出不符合规定格式。
不要重新分析图片，只修复输出格式。
只输出一个 JSON 对象，不要输出解释、Markdown 或思考过程。

上一次输出：
{previous_output}

解析错误：
{parse_error}

目标格式：
{{"count":0,"uncertain":false}}

count 只能是 0、1、2、3；uncertain 只能是 true 或 false。"""

SECOND_ITEM_VERIFY_REPAIR_PROMPT_TEMPLATE = """上一次输出不符合第二件商品验证格式。
不要重新分析图片，只修复输出格式并保留原有判断与证据。
只输出一个 JSON 对象，不要输出解释、Markdown 或思考过程。

上一次输出：
{previous_output}

解析错误：
{parse_error}

目标格式：
{{"relation":"same_entity","evidence_types":[],"evidence":[],"uncertain":false}}

relation 只能是 same_entity、two_independent_entities、uncertain。
evidence_types 必须使用允许的证据类型，且不得重复；evidence 必须是字符串数组，
并与 evidence_types 一一对应。uncertain 只能是 true 或 false。"""

_resolved_constraint_mode: str | None = None
_thinking_disable_supported: bool | None = None
_thinking_disable_fallback_logged = False


class VLMCountResult(TypedDict, total=False):
    raw_output: Any
    normalized_text: str
    count: int | None
    uncertain: bool | None
    output_parse_ok: bool
    decision_resolved: bool
    pipeline_ok: bool
    parse_ok: bool
    error: str | None
    parse_error: str | None
    constraint_mode: str
    retry_count: int
    attempt_index: int
    finish_reason: str | None
    output_truncated: bool
    http_status: int | None
    thinking_disable_supported: bool | None
    thinking_disable_fallback: bool | None
    thinking_disable_error: str | None
    input_image_paths: list[str]
    structured_profile: str
    relation: str | None
    evidence_types: list[str]
    evidence: list[str]
    evidence_count: int


@dataclass
class VLMClientConfig:
    base_url: str
    model: str
    max_tokens: int = 512
    temperature: float = 0.0
    timeout: float = CHAT_COMPLETION_TIMEOUT_SECONDS
    disable_thinking: bool = True
    output_constraint_mode: OutputConstraintMode = "auto"
    vlm_input_mode: VlmInputMode = "raw_and_annotated"
    structured_profile: StructuredProfile = "count"


def normalize_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text is None:
                    text = item.get("content")
                if text is not None:
                    parts.append(str(text))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts).strip()
    if isinstance(content, dict):
        text = content.get("text") or content.get("content")
        if text is not None:
            return str(text).strip()
    return str(content).strip()


def remove_thinking_blocks(text: str) -> str:
    cleaned = re.sub(
        r"<think\b[^>]*>.*?</think>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(
        r"<redacted_thinking\b[^>]*>.*?</redacted_thinking>",
        "",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return cleaned.strip()


def _strip_markdown_fence(text: str) -> str:
    raw = text.strip()
    if not raw.startswith("```"):
        return raw
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


def extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _prepare_structured_text(content: Any) -> str:
    normalized = normalize_message_content(content)
    if not normalized:
        return ""
    cleaned = _strip_markdown_fence(remove_thinking_blocks(normalized))
    extracted = extract_first_json_object(cleaned)
    return extracted if extracted is not None else cleaned.strip()


def _normalize_bool_value(value: Any) -> tuple[bool | None, str | None]:
    if isinstance(value, bool):
        return value, None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True, None
        if lowered in {"false", "no", "0"}:
            return False, None
    if isinstance(value, int) and value in (0, 1):
        return bool(value), None
    return None, "invalid_uncertain_type"


def _normalize_count_value(value: Any) -> tuple[int | None, str | None]:
    if isinstance(value, bool):
        return None, "invalid_count_type"
    try:
        count = int(str(value).strip())
    except (TypeError, ValueError):
        return None, "invalid_count_type"
    if count < 0 or count > MAX_ITEM_COUNT:
        return None, "count_out_of_range"
    return count, None


def _normalize_evidence_list(value: Any) -> tuple[list[str] | None, str | None]:
    if not isinstance(value, list):
        return None, "invalid_evidence_type"
    evidence: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            return None, "invalid_evidence_item_type"
        normalized_item = " ".join(item.strip().split())
        if not normalized_item:
            return None, "empty_evidence_item"
        key = normalized_item.casefold()
        if key not in seen:
            evidence.append(normalized_item)
            seen.add(key)
    if len(evidence) > 6:
        return None, "too_many_evidence_items"
    return evidence, None


_ALLOWED_EVIDENCE_TYPES = {
    "separate_boundary",
    "independent_seal_or_end",
    "occlusion_order",
    "independent_thickness_or_orientation",
    "separate_grip",
    "cross_view_consistency",
}


def _normalize_evidence_types(value: Any) -> tuple[list[str] | None, str | None]:
    if not isinstance(value, list):
        return None, "invalid_evidence_types_type"
    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            return None, "invalid_evidence_type_item"
        evidence_type = item.strip()
        if evidence_type not in _ALLOWED_EVIDENCE_TYPES:
            return None, "unsupported_evidence_type"
        if evidence_type in seen:
            return None, "duplicate_evidence_type"
        normalized.append(evidence_type)
        seen.add(evidence_type)
    if len(normalized) > 6:
        return None, "too_many_evidence_types"
    return normalized, None


def parse_structured_output(
    content: Any,
    *,
    constraint_mode: str = "plain_json",
    structured_profile: StructuredProfile = "count",
) -> VLMCountResult:
    normalized = normalize_message_content(content)
    result: VLMCountResult = {
        "raw_output": content,
        "normalized_text": normalized,
        "count": None,
        "uncertain": None,
        "output_parse_ok": False,
        "decision_resolved": False,
        "pipeline_ok": True,
        "parse_ok": False,
        "error": None,
        "parse_error": None,
        "constraint_mode": constraint_mode,
        "retry_count": 0,
        "attempt_index": 0,
        "structured_profile": structured_profile,
        "relation": None,
        "evidence_types": [],
        "evidence": [],
        "evidence_count": 0,
    }
    if not normalized:
        result["error"] = "empty_output"
        result["parse_error"] = "empty_output"
        return result

    cleaned = _prepare_structured_text(content)
    if structured_profile == "second_item_verify":
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            result["error"] = "structured_json_parse_failed"
            result["parse_error"] = "structured_json_parse_failed"
            return result
        if type(data) is not dict:
            result["error"] = "structured_json_parse_failed"
            result["parse_error"] = "structured_json_parse_failed"
            return result
        expected_fields = {"relation", "evidence_types", "evidence", "uncertain"}
        if constraint_mode == "json_schema" and set(data.keys()) != expected_fields:
            result["error"] = "schema_field_mismatch"
            result["parse_error"] = "schema_field_mismatch"
            return result
        if not expected_fields.issubset(data.keys()):
            result["error"] = "missing_required_field"
            result["parse_error"] = "missing_required_field"
            return result
        relation = str(data.get("relation") or "").strip()
        if relation not in {
            "same_entity",
            "two_independent_entities",
            "uncertain",
        }:
            result["error"] = "invalid_relation"
            result["parse_error"] = "invalid_relation"
            return result
        evidence_types, evidence_types_error = _normalize_evidence_types(
            data.get("evidence_types")
        )
        evidence, evidence_error = _normalize_evidence_list(data.get("evidence"))
        uncertain, uncertain_error = _normalize_bool_value(data.get("uncertain"))
        if evidence_types_error or evidence_error or uncertain_error:
            error = (
                evidence_types_error
                or evidence_error
                or uncertain_error
                or "invalid_field_type"
            )
            result["error"] = error
            result["parse_error"] = error
            return result
        assert evidence_types is not None
        assert evidence is not None
        if len(evidence_types) != len(evidence):
            result["error"] = "evidence_type_description_length_mismatch"
            result["parse_error"] = "evidence_type_description_length_mismatch"
            return result
        result["relation"] = relation
        result["evidence_types"] = evidence_types
        result["evidence"] = evidence
        result["evidence_count"] = len(evidence_types)
        result["uncertain"] = uncertain
        if relation == "two_independent_entities":
            result["count"] = 2
        elif relation == "same_entity":
            result["count"] = 1
        else:
            result["count"] = None
        result["output_parse_ok"] = True
        result["parse_ok"] = True
        result["decision_resolved"] = bool(
            relation != "uncertain" and uncertain is False
        )
        return result

    if constraint_mode == "guided_choice":
        match = re.fullmatch(r"\s*([0-3])\s*", cleaned)
        if match:
            choice_value = match.group(1)
        else:
            try:
                decoded_choice = json.loads(cleaned)
            except json.JSONDecodeError:
                decoded_choice = None
            choice_value = decoded_choice if decoded_choice in {"0", "1", "2", "3"} else None
        if choice_value is None:
            result["error"] = "guided_choice_parse_failed"
            result["parse_error"] = "guided_choice_parse_failed"
            return result
        result["count"] = int(choice_value)
        result["uncertain"] = False
    else:
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            result["error"] = "structured_json_parse_failed"
            result["parse_error"] = "structured_json_parse_failed"
            return result
        if type(data) is not dict:
            result["error"] = "structured_json_parse_failed"
            result["parse_error"] = "structured_json_parse_failed"
            return result
        if constraint_mode == "json_schema" and set(data.keys()) != {"count", "uncertain"}:
            result["error"] = "schema_field_mismatch"
            result["parse_error"] = "schema_field_mismatch"
            return result
        if "count" not in data or "uncertain" not in data:
            result["error"] = "missing_required_field"
            result["parse_error"] = "missing_required_field"
            return result
        count, count_error = _normalize_count_value(data["count"])
        uncertain, uncertain_error = _normalize_bool_value(data["uncertain"])
        if count_error or uncertain_error:
            error = count_error or uncertain_error or "invalid_field_type"
            result["error"] = error
            result["parse_error"] = error
            return result
        result["count"] = count
        result["uncertain"] = uncertain

    result["output_parse_ok"] = True
    result["parse_ok"] = True
    result["decision_resolved"] = bool(
        result.get("count") is not None and result.get("uncertain") is False
    )
    return result


def _resolve_constraint_mode(requested: OutputConstraintMode) -> str:
    global _resolved_constraint_mode
    if requested != "auto":
        _resolved_constraint_mode = requested
        return requested
    if _resolved_constraint_mode is None:
        _resolved_constraint_mode = "json_schema"
    return _resolved_constraint_mode


def _constraint_attempt_order(
    requested: str,
    structured_profile: StructuredProfile = "count",
) -> list[str]:
    if structured_profile == "second_item_verify":
        if requested in {"auto", "json_schema"}:
            return ["json_schema", "plain_json"]
        return ["plain_json"]
    if requested == "auto":
        return ["json_schema", "plain_json"]
    if requested == "json_schema":
        return ["json_schema", "plain_json"]
    if requested == "guided_choice":
        return ["guided_choice", "plain_json"]
    return ["plain_json"]


def _build_response_format(
    constraint_mode: str,
    structured_profile: StructuredProfile = "count",
) -> dict[str, Any] | None:
    if constraint_mode == "json_schema":
        schema = (
            SECOND_ITEM_VERIFY_JSON_SCHEMA
            if structured_profile == "second_item_verify"
            else COUNT_JSON_SCHEMA
        )
        schema_name = (
            "second_item_verify_result"
            if structured_profile == "second_item_verify"
            else "vlm_count_result"
        )
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema,
                "strict": True,
            },
        }
    if constraint_mode == "guided_choice":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "vlm_count_choice",
                "schema": {"type": "string", "enum": ["0", "1", "2", "3"]},
                "strict": True,
            },
        }
    return None


def _system_message(
    constraint_mode: str,
    structured_profile: StructuredProfile = "count",
) -> str:
    if structured_profile == "second_item_verify":
        return (
            "你是第二件商品独立实体验证器。必须输出严格 JSON："
            '{"relation":"same_entity","evidence_types":[],'
            '"evidence":[],"uncertain":false}。'
            "relation 只能是 same_entity、two_independent_entities、uncertain；"
            "evidence_types 必须为不重复的允许类型；evidence 必须与其一一对应；"
            "uncertain 只能是布尔值。"
            "不要输出 Markdown 或思考过程。"
        )
    if constraint_mode == "guided_choice":
        return "你是图像商品数量分类器。只能输出 0、1、2、3 中的一个数字。"
    return (
        "你是图像商品数量分类器。必须输出严格 JSON："
        '{"count":0,"uncertain":false}。'
        "count 只能是 0、1、2、3；uncertain 只能是 true 或 false。"
        "不要输出分析、Markdown 或思考过程。"
    )


def build_repair_prompt(
    *,
    previous_output: str,
    parse_error: str,
    structured_profile: StructuredProfile = "count",
) -> str:
    template = (
        SECOND_ITEM_VERIFY_REPAIR_PROMPT_TEMPLATE
        if structured_profile == "second_item_verify"
        else REPAIR_PROMPT_TEMPLATE
    )
    return template.format(
        previous_output=previous_output,
        parse_error=parse_error,
    )


def _is_response_format_unsupported(error: Exception) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in ("response_format", "json_schema", "structured", "guided")) and any(
        marker in text for marker in ("400", "422", "unsupported", "invalid")
    )


def _is_thinking_unsupported_error(error: Exception) -> bool:
    text = str(error).lower()
    return "chat_template_kwargs" in text or "enable_thinking" in text


def _post_chat_completion(
    *,
    chat_url: str,
    request_body: dict[str, Any],
    timeout: float,
) -> tuple[dict[str, Any], int]:
    response = httpx.post(chat_url, json=request_body, timeout=timeout)
    response.raise_for_status()
    return response.json(), response.status_code


def _extract_choice_payload(response_json: dict[str, Any]) -> tuple[Any, str | None]:
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("VLM 响应缺少 choices")
    choice = choices[0]
    content = (choice.get("message") or {}).get("content")
    return content, choice.get("finish_reason")


def _execute_vlm_request(
    *,
    config: VLMClientConfig,
    prompt: str,
    image_paths: list[Path],
    constraint_mode: str,
    image_to_data_url,
    build_chat_url,
    max_tokens: int,
) -> tuple[Any, str | None, int, bool, str | None]:
    global _thinking_disable_supported, _thinking_disable_fallback_logged

    user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": prompt
            + (
                SECOND_ITEM_VERIFY_OUTPUT_SUFFIX
                if config.structured_profile == "second_item_verify"
                else STRUCTURED_OUTPUT_SUFFIX
            ),
        }
    ]
    for image_path in image_paths:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(image_path)},
            }
        )

    request_body: dict[str, Any] = {
        "model": config.model,
        "messages": [
            {
                "role": "system",
                "content": _system_message(
                    constraint_mode,
                    config.structured_profile,
                ),
            },
            {"role": "user", "content": user_content},
        ],
        "temperature": config.temperature,
        "max_tokens": max(max_tokens, COUNT_MIN_MAX_TOKENS),
    }
    response_format = _build_response_format(
        constraint_mode,
        config.structured_profile,
    )
    if response_format is not None:
        request_body["response_format"] = response_format
    if config.disable_thinking:
        request_body["chat_template_kwargs"] = {"enable_thinking": False}

    thinking_fallback = False
    thinking_error: str | None = None
    try:
        response_json, http_status = _post_chat_completion(
            chat_url=build_chat_url(config.base_url),
            request_body=request_body,
            timeout=config.timeout,
        )
        if config.disable_thinking:
            _thinking_disable_supported = True
    except Exception as error:
        if config.disable_thinking and _is_thinking_unsupported_error(error):
            thinking_fallback = True
            thinking_error = str(error)
            _thinking_disable_supported = False
            if not _thinking_disable_fallback_logged:
                print(f"[WARN] 服务不支持 disable_thinking，回退不带该参数: {error}")
                _thinking_disable_fallback_logged = True
            request_body.pop("chat_template_kwargs", None)
            response_json, http_status = _post_chat_completion(
                chat_url=build_chat_url(config.base_url),
                request_body=request_body,
                timeout=config.timeout,
            )
        else:
            raise

    content, finish_reason = _extract_choice_payload(response_json)
    return content, finish_reason, http_status, thinking_fallback, thinking_error


def _empty_failure(
    *,
    path_strings: list[str],
    constraint_mode: str,
    error: str,
    pipeline_ok: bool,
    raw_output: Any = "",
    normalized_text: str = "",
    finish_reason: str | None = None,
) -> VLMCountResult:
    return {
        "raw_output": raw_output,
        "normalized_text": normalized_text,
        "count": None,
        "uncertain": None,
        "output_parse_ok": False,
        "decision_resolved": False,
        "pipeline_ok": pipeline_ok,
        "parse_ok": False,
        "error": error,
        "parse_error": error,
        "constraint_mode": constraint_mode,
        "retry_count": 0,
        "attempt_index": 0,
        "finish_reason": finish_reason,
        "output_truncated": finish_reason == "length",
        "thinking_disable_supported": _thinking_disable_supported,
        "thinking_disable_fallback": None,
        "thinking_disable_error": None,
        "input_image_paths": path_strings,
    }


def call_vlm_structured(
    *,
    config: VLMClientConfig,
    prompt: str,
    image_paths: list[Path],
    image_to_data_url,
    build_chat_url,
    min_max_tokens: int | None = None,
) -> VLMCountResult:
    global _resolved_constraint_mode

    if not image_paths:
        return _empty_failure(
            path_strings=[],
            constraint_mode=_resolve_constraint_mode(config.output_constraint_mode),
            error="no_input_images",
            pipeline_ok=False,
        )

    requested_mode = _resolve_constraint_mode(config.output_constraint_mode)
    path_strings = [str(path) for path in image_paths]
    last_raw: Any = ""
    last_text = ""
    last_finish: str | None = None
    last_error = "structured_parse_failed"

    for mode in _constraint_attempt_order(
        requested_mode,
        config.structured_profile,
    ):
        try:
            content, finish_reason, http_status, thinking_fallback, thinking_error = _execute_vlm_request(
                config=config,
                prompt=prompt,
                image_paths=image_paths,
                constraint_mode=mode,
                image_to_data_url=image_to_data_url,
                build_chat_url=build_chat_url,
                max_tokens=max(config.max_tokens, min_max_tokens or 0),
            )
            parsed = parse_structured_output(
                content,
                constraint_mode=mode,
                structured_profile=config.structured_profile,
            )
            parsed["raw_output"] = content
            parsed["finish_reason"] = finish_reason
            parsed["output_truncated"] = finish_reason == "length"
            parsed["http_status"] = http_status
            parsed["attempt_index"] = 0
            parsed["input_image_paths"] = path_strings
            parsed["thinking_disable_supported"] = _thinking_disable_supported
            parsed["thinking_disable_fallback"] = thinking_fallback
            parsed["thinking_disable_error"] = thinking_error

            if finish_reason == "length" and not parsed.get("output_parse_ok"):
                retry_tokens = min(max(config.max_tokens * 2, 256), 1024)
                content, finish_reason, http_status, thinking_fallback, thinking_error = _execute_vlm_request(
                    config=config,
                    prompt=prompt,
                    image_paths=image_paths,
                    constraint_mode=mode,
                    image_to_data_url=image_to_data_url,
                    build_chat_url=build_chat_url,
                    max_tokens=retry_tokens,
                )
                parsed = parse_structured_output(
                content,
                constraint_mode=mode,
                structured_profile=config.structured_profile,
            )
                parsed["raw_output"] = content
                parsed["finish_reason"] = finish_reason
                parsed["output_truncated"] = finish_reason == "length"
                parsed["http_status"] = http_status
                parsed["attempt_index"] = 1
                parsed["input_image_paths"] = path_strings
                parsed["thinking_disable_supported"] = _thinking_disable_supported
                parsed["thinking_disable_fallback"] = thinking_fallback
                parsed["thinking_disable_error"] = thinking_error

            last_raw = parsed.get("raw_output")
            last_text = parsed.get("normalized_text") or ""
            last_finish = parsed.get("finish_reason")
            last_error = str(parsed.get("parse_error") or parsed.get("error") or last_error)
            if parsed.get("output_parse_ok"):
                _resolved_constraint_mode = mode
                return parsed
        except Exception as error:
            if mode != "plain_json" and _is_response_format_unsupported(error):
                _resolved_constraint_mode = "plain_json"
                print(f"[INFO] output_constraint_mode 从 {mode} 回退到 plain_json: {error}")
                continue
            return _empty_failure(
                path_strings=path_strings,
                constraint_mode=mode,
                error=f"{type(error).__name__}: {error}",
                pipeline_ok=False,
                raw_output=last_raw,
                normalized_text=last_text,
                finish_reason=last_finish,
            )

    return _empty_failure(
        path_strings=path_strings,
        constraint_mode=requested_mode,
        error=last_error,
        pipeline_ok=True,
        raw_output=last_raw,
        normalized_text=last_text,
        finish_reason=last_finish,
    )


def retry_invalid_structured_output(
    *,
    config: VLMClientConfig,
    prompt: str,
    image_paths: list[Path],
    previous_result: VLMCountResult,
    image_to_data_url,
    build_chat_url,
    min_max_tokens: int | None = None,
) -> VLMCountResult:
    previous_output = (
        previous_result.get("normalized_text")
        or str(previous_result.get("raw_output") or "")
    ).strip()
    if not previous_output:
        retried = dict(previous_result)
        retried["retry_count"] = int(previous_result.get("retry_count") or 0) + 1
        return retried

    repair_prompt = build_repair_prompt(
        previous_output=previous_output,
        parse_error=str(
            previous_result.get("parse_error")
            or previous_result.get("error")
            or "structured_parse_failed"
        ),
        structured_profile=config.structured_profile,
    )
    retried = call_vlm_structured(
        config=config,
        prompt=f"{prompt}\n\n{repair_prompt}",
        image_paths=image_paths,
        image_to_data_url=image_to_data_url,
        build_chat_url=build_chat_url,
        min_max_tokens=min_max_tokens,
    )
    retried["retry_count"] = int(previous_result.get("retry_count") or 0) + 1
    return retried


def call_vlm_structured_with_retry(
    *,
    config: VLMClientConfig,
    prompt: str,
    image_paths: list[Path],
    image_to_data_url,
    build_chat_url,
    min_max_tokens: int | None = None,
) -> VLMCountResult:
    first = call_vlm_structured(
        config=config,
        prompt=prompt,
        image_paths=image_paths,
        image_to_data_url=image_to_data_url,
        build_chat_url=build_chat_url,
        min_max_tokens=min_max_tokens,
    )
    if first.get("output_parse_ok"):
        return first
    return retry_invalid_structured_output(
        config=config,
        prompt=prompt,
        image_paths=image_paths,
        previous_result=first,
        image_to_data_url=image_to_data_url,
        build_chat_url=build_chat_url,
        min_max_tokens=min_max_tokens,
    )


def resolve_vlm_input_paths(
    *,
    vlm_input_mode: VlmInputMode,
    raw_crop_path: Path,
    annotated_crop_path: Path,
) -> list[Path]:
    if vlm_input_mode == "raw_only":
        return [raw_crop_path]
    if vlm_input_mode == "annotated_only":
        return [annotated_crop_path]
    return [raw_crop_path, annotated_crop_path]


def resolve_inference_image_paths(
    *,
    prompt_mode: str,
    inference_backend_name: str | None,
    vlm_input_mode: VlmInputMode,
    raw_crop_path: Path,
    annotated_crop_path: Path,
) -> list[Path]:
    """Resolve images actually sent to the inference backend."""
    paths = resolve_vlm_input_paths(
        vlm_input_mode=vlm_input_mode,
        raw_crop_path=raw_crop_path,
        annotated_crop_path=annotated_crop_path,
    )
    if prompt_mode == "single" and inference_backend_name == "cursor":
        return [annotated_crop_path]
    return paths


def build_round_record_from_vlm_result(
    *,
    round_num: int,
    round_type: str,
    vlm_result: VLMCountResult,
    input_image_paths: list[str],
) -> dict[str, Any]:
    output_parse_ok = bool(vlm_result.get("output_parse_ok", vlm_result.get("parse_ok")))
    return {
        "round": round_num,
        "round_type": round_type,
        "triggered": True,
        "skipped": False,
        "raw_output": vlm_result.get("raw_output"),
        "normalized_text": vlm_result.get("normalized_text", ""),
        "count": vlm_result.get("count"),
        "uncertain": vlm_result.get("uncertain"),
        "output_parse_ok": output_parse_ok,
        "decision_resolved": vlm_result.get("decision_resolved"),
        "pipeline_ok": vlm_result.get("pipeline_ok", True),
        "parse_ok": output_parse_ok,
        "error": vlm_result.get("error"),
        "parse_error": vlm_result.get("parse_error"),
        "retry_count": vlm_result.get("retry_count", 0),
        "constraint_mode": vlm_result.get("constraint_mode"),
        "finish_reason": vlm_result.get("finish_reason"),
        "output_truncated": vlm_result.get("output_truncated"),
        "http_status": vlm_result.get("http_status"),
        "attempt_index": vlm_result.get("attempt_index"),
        "input_image_paths": input_image_paths,
        "structured_profile": vlm_result.get("structured_profile", "count"),
        "relation": vlm_result.get("relation"),
        "evidence_types": vlm_result.get("evidence_types", []),
        "evidence": vlm_result.get("evidence", []),
        "evidence_count": vlm_result.get("evidence_count", 0),
    }


def get_thinking_disable_state() -> dict[str, Any]:
    return {
        "thinking_disable_supported": _thinking_disable_supported,
        "thinking_disable_fallback_logged": _thinking_disable_fallback_logged,
    }


def get_resolved_constraint_mode() -> str | None:
    return _resolved_constraint_mode


parse_count_output = parse_structured_output
