"""vLLM YAML 配置加载器：兼容用户现有 test_vllm_smoke.py 的写法。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_vllm_server_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"vLLM config must be a mapping: {path}")
    return data
