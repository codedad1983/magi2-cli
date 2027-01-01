"""Locate the pristine upstream MAGI-2-ComfyUI project that ships next to this flat CLI.

The upstream project lives in ``<project root>/ComfyUI/custom_nodes/MAGI-2-ComfyUI`` and is never edited by this
project.  Its directory is put on ``sys.path`` so its ``backend`` package imports as ``backend``.
Set ``MAGI2_UPSTREAM_ROOT`` to point elsewhere if needed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Do not drop __pycache__ files into the upstream checkout when importing its backend.
sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parent
_env = os.environ.get("MAGI2_UPSTREAM_ROOT")
UPSTREAM_ROOT = Path(_env).expanduser().resolve() if _env else (PROJECT_ROOT / "ComfyUI" / "custom_nodes" / "MAGI-2-ComfyUI").resolve()
BACKEND_DIR = UPSTREAM_ROOT / "backend"
NATIVE_DIR = BACKEND_DIR / "native"
NATIVE_CONFIG = NATIVE_DIR / "magi2.json"


def ensure_upstream_path() -> Path:
    """Validate the upstream checkout and put it on sys.path for ``import backend``."""
    if not (BACKEND_DIR / "pipeline.py").is_file():
        raise FileNotFoundError(
            f"找不到上游项目 backend：{BACKEND_DIR}。请把 MAGI-2-ComfyUI 上游源码放在 "
            "ComfyUI/custom_nodes/MAGI-2-ComfyUI/ 下，或用环境变量 MAGI2_UPSTREAM_ROOT 指定位置。"
        )
    root = str(UPSTREAM_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return UPSTREAM_ROOT


UPSTREAM_ROOT = ensure_upstream_path()
