"""项目路径工具：兼容用户现有 test_vllm_smoke.py 的写法。"""
from __future__ import annotations

import sys
from pathlib import Path


def ensure_project_root_on_sys_path(current_file: str | Path) -> Path:
    """把项目根目录加入 sys.path。

    规则：从 current_file 所在目录向上找，优先选择包含 Configs 或 src 的目录。
    """
    p = Path(current_file).resolve()
    start = p if p.is_dir() else p.parent
    candidates = [start, *start.parents]
    for cand in candidates:
        if (cand / "Configs").exists() or (cand / "src").exists():
            root = cand
            break
    else:
        root = start
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
