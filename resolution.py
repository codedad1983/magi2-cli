"""Shared resolution presets, aspect ratios and dimension resolution for every ``cli_*.py``."""

from __future__ import annotations

import argparse

# Same presets as the upstream reference CLI; explicit --width/--height override them.
PRESETS: dict[str, dict[str, tuple[int, int]]] = {
    "352p": {"16:9": (640, 352), "9:16": (352, 640), "4:3": (512, 384), "3:4": (384, 512), "1:1": (448, 448), "21:9": (768, 320)},
    "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (768, 576), "3:4": (576, 768), "1:1": (672, 672), "21:9": (1024, 432)},
    "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1104, 832), "3:4": (832, 1104), "1:1": (960, 960), "21:9": (1472, 624)},
}
PRESET_NAMES = tuple(PRESETS)
ASPECT_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")


def add_preset_args(group: argparse._ArgumentGroup, *, default_preset: str = "540p",
                    default_aspect: str = "16:9") -> None:
    """Add ``--preset`` / ``--aspect-ratio`` / ``--width`` / ``--height`` to an argument group."""
    group.add_argument("--preset", default=default_preset, choices=PRESET_NAMES,
                       help=f"分辨率档位（默认 {default_preset}）")
    group.add_argument("--aspect-ratio", default=default_aspect, choices=ASPECT_RATIOS,
                       help=f"画幅（默认 {default_aspect}）")
    group.add_argument("--width", type=int, default=0,
                       help="自定义宽度（16 的倍数；与 --height 同时给出时覆盖 preset）")
    group.add_argument("--height", type=int, default=0, help="自定义高度（16 的倍数）")


def resolve_dimensions(preset: str, aspect: str, width: int, height: int) -> tuple[int, int]:
    if width > 0 and height > 0:
        w, h = int(width), int(height)
    elif width > 0 or height > 0:
        raise ValueError("--width 与 --height 必须同时提供，或同时留空使用 --preset/--aspect-ratio")
    else:
        if preset not in PRESETS:
            raise ValueError(f"未知 --preset {preset!r}，可选 {list(PRESETS)}")
        if aspect not in PRESETS[preset]:
            raise ValueError(f"未知 --aspect-ratio {aspect!r}，可选 {list(PRESETS[preset])}")
        w, h = PRESETS[preset][aspect]
    if w <= 0 or h <= 0 or w % 16 or h % 16:
        raise ValueError(f"width/height 必须是 16 的正整数倍（Wan2.2 VAE 下采样要求），当前 {w}x{h}")
    return w, h
