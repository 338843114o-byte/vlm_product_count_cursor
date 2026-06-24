"""安全渲染含 JSON 示例的提示词模板。"""

from __future__ import annotations

import re
from typing import Any

_PLACEHOLDER_PATTERN = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def extract_template_variables(template: str) -> set[str]:
    return set(_PLACEHOLDER_PATTERN.findall(template))


def _format_template_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def render_prompt_template(template: str, **variables: Any) -> str:
    required = extract_template_variables(template)
    missing = sorted(name for name in required if name not in variables)
    if missing:
        raise ValueError(f"提示词模板缺少参数: {', '.join(missing)}")

    def replace(match: re.Match[str]) -> str:
        return _format_template_value(variables[match.group(1)])

    return _PLACEHOLDER_PATTERN.sub(replace, template)


def prevalidate_prompt_templates(*, round3_prompt_template: str) -> None:
    render_prompt_template(
        round3_prompt_template,
        round1_count=1,
        round2_count=2,
        round1_uncertain=False,
        round2_uncertain=False,
    )
