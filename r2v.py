"""Shared R2V multi-reference flags for the four MAGI-2 CLI scripts.

Every ``cli_*.py`` exposes the same ordered reference flags:

* ``--ref-image PATH``                 -> ``{"kind": "image", "path": ...}``
* ``--ref-video PATH``                 -> ``{"kind": "video", "path": ..., "include_audio": True}``
* ``--ref-video-audio VIDEO AUDIO``    -> ``{"kind": "video_audio", "video": ..., "audio": ...}``
* ``--ref-audio PATH``                 -> ``{"kind": "audio", "path": ...}``
* ``--no-ref-video-audio``             -> clears ``include_audio`` on every ``video`` entry

Order on the command line is global slot order (``ref_1, ref_2, ...``), matching the
upstream ``MAGI-2-ComfyUI`` reference spec.  This module only handles parsing, validation
and the two common spec shapes; converting to each upstream's own objects stays in the
individual CLI scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable


class RefAction(argparse.Action):
    """Append a typed R2V reference entry, preserving command-line order across ref flags."""

    def __init__(self, option_strings, dest, kind="image", **kwargs):
        self.kind = kind
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        entries = getattr(namespace, self.dest, None)
        if entries is None:
            entries = []
            setattr(namespace, self.dest, entries)
        if self.kind == "video_audio":
            entries.append({"kind": "video_audio", "video": str(values[0]), "audio": str(values[1])})
        elif self.kind == "video":
            entries.append({"kind": "video", "path": str(values), "include_audio": True})
        else:
            entries.append({"kind": self.kind, "path": str(values)})


def add_ref_args(group, dest: str = "references") -> None:
    """Add the four ``--ref-*`` flags and ``--no-ref-video-audio`` to ``group`` (parser or argument group)."""
    group.add_argument("--ref-image", dest=dest, action=RefAction, kind="image", metavar="PATH",
                       default=argparse.SUPPRESS,
                       help="R2V 参考图，可重复（最多 50 张；槽位 ref_N / figure_N 按出现顺序）")
    group.add_argument("--ref-video", dest=dest, action=RefAction, kind="video", metavar="PATH",
                       default=argparse.SUPPRESS,
                       help="R2V 参考视频（2-30 秒，最多 10 段）；默认同时使用其自带音轨（静音则忽略）")
    group.add_argument("--ref-video-audio", dest=dest, action=RefAction, kind="video_audio",
                       nargs=2, metavar=("VIDEO", "AUDIO"), default=argparse.SUPPRESS,
                       help="R2V 参考视频并显式配对另一条参考音频文件")
    group.add_argument("--ref-audio", dest=dest, action=RefAction, kind="audio", metavar="PATH",
                       default=argparse.SUPPRESS,
                       help="R2V 独立参考音频（2-30 秒，最多 10 段；槽位 audio_N）")
    group.add_argument("--no-ref-video-audio", action="store_true",
                       help="--ref-video 不自动带入视频自带音轨")


def collect(args: argparse.Namespace, dest: str = "references") -> list[dict[str, Any]]:
    """Copy the parsed entries and apply ``--no-ref-video-audio``."""
    entries = [dict(e) for e in getattr(args, dest, None) or []]
    if getattr(args, "no_ref_video_audio", False):
        for entry in entries:
            if entry.get("kind") == "video":
                entry["include_audio"] = False
    return entries


def validate_files(entries: list[dict[str, Any]]) -> None:
    """Raise ``FileNotFoundError`` if any referenced media file does not exist."""
    for entry in entries:
        for key in ("path", "video", "audio"):
            if key in entry:
                p = Path(str(entry[key])).expanduser()
                if not p.is_file():
                    raise FileNotFoundError(f"R2V 参考素材不存在: {entry[key]}")


def chain_spec(entries: list[dict[str, Any]], build_one: Callable[..., dict]) -> dict | None:
    """Chain an upstream ``build_reference_spec(prev_refs=..., ...)`` call per entry, in CLI order."""
    spec: dict | None = None
    for entry in entries:
        kind = entry.get("kind")
        if kind == "image":
            spec = build_one(prev_refs=spec, image_path=str(entry["path"]))
        elif kind == "video":
            spec = build_one(
                prev_refs=spec, video_path=str(entry["path"]),
                include_video_audio=bool(entry.get("include_audio", True)),
            )
        elif kind == "video_audio":
            spec = build_one(
                prev_refs=spec, video_path=str(entry["video"]), audio_path=str(entry["audio"]),
                include_video_audio=False,
            )
        elif kind == "audio":
            spec = build_one(prev_refs=spec, audio_path=str(entry["path"]))
        else:
            raise ValueError(f"未知参考素材类型: {kind!r}")
    return spec


def groups_from_entries(entries: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Build a ``MAGI2_REF_SPEC``-style ``{"groups": [...]}`` dict (used by Mamad and FeiHou)."""
    groups: list[dict[str, str]] = []
    for entry in entries:
        kind = entry.get("kind")
        if kind == "image":
            groups.append({"image_path": str(Path(str(entry["path"])).expanduser().resolve())})
        elif kind == "video":
            group = {"video_path": str(Path(str(entry["path"])).expanduser().resolve())}
            if entry.get("include_audio", True):
                group["audio_path"] = group["video_path"]
            groups.append(group)
        elif kind == "video_audio":
            groups.append({
                "video_path": str(Path(str(entry["video"])).expanduser().resolve()),
                "audio_path": str(Path(str(entry["audio"])).expanduser().resolve()),
            })
        elif kind == "audio":
            groups.append({"audio_path": str(Path(str(entry["path"])).expanduser().resolve())})
        else:
            raise ValueError(f"未知参考素材类型: {kind!r}")
    return {"groups": groups}


def counts(entries: list[dict[str, Any]]) -> dict[str, int]:
    """(images, videos, standalone audios) for reports."""
    images = sum(1 for e in entries if e.get("kind") == "image")
    videos = sum(1 for e in entries if e.get("kind") in ("video", "video_audio"))
    audios = sum(1 for e in entries if e.get("kind") in ("audio", "video_audio"))
    return {"images": images, "videos": videos, "audios": audios}
