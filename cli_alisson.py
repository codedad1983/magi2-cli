"""Standalone command line interface for MAGI-2 (upstream MAGI-2-ComfyUI backend).

This file is self-contained so that the repository root only keeps Python modules that every
``cli_*.py`` shares (``media.py``).  Sections, in order:

1. **Upstream location** - puts ``ComfyUI/custom_nodes/MAGI-2-ComfyUI`` on ``sys.path`` (never
   edits it; bytecode writing is disabled so the pristine checkout stays clean).
2. **Three-tier memory planner** - safetensors-header inventory, hardware probe and the
   VRAM / RAM / NVMe placement preview used by ``plan``.
3. **Model asset discovery** - finds weights/tokenizer/decoders under ``models/magi-2`` and builds
   the missing-file manifest used by ``check``.
4. **Runtime-only shims** - monkey-patches the untouched upstream backend for Qwen INT8 ConvRot,
   single-file ``ear_vae_44k.pyt``, Wan2.2 ``.safetensors`` and tier telemetry.
5. **Generation orchestration** - I2V / R2V multi-reference / LoRA / guide audio, OOM retry and
   the JSON report.
6. **Command line interface** - ``check`` / ``plan`` / ``generate`` argument parsing.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from media import save_mp4

# Project sources are flat: this file's directory is the project root.
PROJECT_ROOT = Path(__file__).resolve().parent

# Keep __pycache__ out of the pristine upstream / ComfyUI trees when importing them at runtime.
sys.dont_write_bytecode = True


######################################################################################
# Upstream project location (ComfyUI/custom_nodes/MAGI-2-ComfyUI, never edited here)
######################################################################################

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


######################################################################################
# Three-tier memory planner (VRAM / RAM / NVMe)
######################################################################################

GIB = 1024**3
MIB = 1024**2
HEADS_PER_LAYER = 16
MAX_HEAD_SLOTS = 18


# --------------------------------------------------------------------------------------
# Inventory (safetensors headers only)
# --------------------------------------------------------------------------------------

@dataclass
class LayerInfo:
    index: int
    dense_bytes: int = 0
    expert_bytes: int = 0

    @property
    def has_experts(self) -> bool:
        return self.expert_bytes > 0

    @property
    def total_bytes(self) -> int:
        return self.dense_bytes + self.expert_bytes


@dataclass
class ModelInventory:
    path: str
    total_bytes: int
    layers: list[LayerInfo]
    other_bytes: int
    tensor_count: int
    formats: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    file_bytes: int = 0

    @property
    def dense_bytes(self) -> int:
        return sum(l.dense_bytes for l in self.layers)

    @property
    def expert_bytes(self) -> int:
        return sum(l.expert_bytes for l in self.layers)

    @property
    def expert_layers(self) -> list[int]:
        return [l.index for l in self.layers if l.has_experts]

    @property
    def dense_only_layers(self) -> list[int]:
        return [l.index for l in self.layers if not l.has_experts]

    def layer(self, idx: int) -> LayerInfo:
        for l in self.layers:
            if l.index == idx:
                return l
        raise KeyError(idx)


def _is_expert_key(key: str) -> bool:
    return ".mlp.moe_mlp.W_gate_up." in key or ".mlp.moe_mlp.W_down." in key


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError(f"{path} 不是有效的 safetensors 文件（过短）")
        n = struct.unpack("<Q", raw)[0]
        if n <= 0 or n > 512 * MIB or 8 + n > file_size:
            raise ValueError(f"{path} 的 safetensors 头长度非法: {n}")
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n


def _model_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if (path / "model.safetensors.index.json").is_file():
        idx = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = sorted(set(idx.get("weight_map", {}).values()))
        files = [path / s for s in shards]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"分片目录缺少文件: {missing[:3]}")
        return files
    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"{path} 中没有 *.safetensors 文件")
    return shards


def load_inventory(path: str | Path) -> ModelInventory:
    """Read safetensors metadata and attribute every byte to a layer's dense or expert bank."""

    model_path = Path(path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"主模型不存在: {model_path}")
    files = _model_files(model_path)
    layers: dict[int, LayerInfo] = {}
    other_bytes = 0
    tensor_count = 0
    formats: dict[str, int] = {}
    metadata: dict[str, Any] = {}
    total = 0
    file_bytes = 0

    for fi, fp in enumerate(files):
        file_bytes += fp.stat().st_size
        header, data_start = _read_safetensors_header(fp)
        file_size = fp.stat().st_size
        if fi == 0 and isinstance(header.get("__metadata__"), dict):
            metadata = dict(header["__metadata__"])
        with open(fp, "rb") as fh:
            for key, ent in header.items():
                if key == "__metadata__":
                    continue
                dtype = ent.get("dtype")
                shape = ent.get("shape") or []
                start, end = ent.get("data_offsets", (0, 0))
                nbytes = max(0, int(end) - int(start))
                if not (0 <= start <= end <= file_size - data_start):
                    raise ValueError(f"{fp.name}:{key} 数据偏移越界，文件可能被截断")
                # comfy_quant marker tensors are tiny JSON headers, not weights.
                if key.endswith(".comfy_quant"):
                    try:
                        fh.seek(data_start + start)
                        raw = fh.read(min(nbytes, 8192)).rstrip(b"\x00")
                        marker = json.loads(raw.decode("utf-8"))
                        fmt = str(marker.get("format", "unknown"))
                        formats[fmt] = formats.get(fmt, 0) + 1
                    except Exception:
                        formats["<unreadable-marker>"] = formats.get("<unreadable-marker>", 0) + 1
                    continue
                tensor_count += 1
                total += nbytes
                if key.startswith("block.layers."):
                    parts = key.split(".")
                    try:
                        li = int(parts[2])
                    except (IndexError, ValueError):
                        other_bytes += nbytes
                        continue
                    info = layers.setdefault(li, LayerInfo(index=li))
                    if _is_expert_key(key):
                        info.expert_bytes += nbytes
                    else:
                        info.dense_bytes += nbytes
                else:
                    other_bytes += nbytes

    if not layers:
        raise ValueError("主权重中没有 block.layers.* 张量，这不是 MAGI-2 扩散 Transformer 权重")
    ordered = [layers[i] for i in sorted(layers)]
    return ModelInventory(
        path=str(model_path), total_bytes=total, layers=ordered, other_bytes=other_bytes,
        tensor_count=tensor_count, formats=formats, metadata=metadata, file_bytes=file_bytes,
    )


# --------------------------------------------------------------------------------------
# Hardware detection
# --------------------------------------------------------------------------------------

@dataclass
class Hardware:
    gpu_name: str = ""
    cuda_available: bool = False
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    disk_free_gb: float = 0.0
    model_root: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ram_info() -> tuple[float, float]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / GIB, vm.available / GIB
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / GIB, m.ullAvailPhys / GIB
        except Exception:
            pass
    return 0.0, 0.0


def detect_hardware(model_root: str | Path, device: int = 0) -> Hardware:
    model_root = Path(model_root)
    ram_total, ram_avail = _ram_info()
    try:
        du = shutil.disk_usage(model_root if model_root.exists() else model_root.parent)
        disk_free = du.free / GIB
    except OSError:
        disk_free = 0.0
    gpu_name, cuda_ok = "", False
    vram_total = vram_free = 0.0
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available() and torch.cuda.device_count() > device)
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(device)
            free_b, total_b = torch.cuda.mem_get_info(device)
            vram_total, vram_free = total_b / GIB, free_b / GIB
    except Exception:
        cuda_ok = False
    return Hardware(
        gpu_name=gpu_name, cuda_available=cuda_ok, vram_total_gb=vram_total, vram_free_gb=vram_free,
        ram_total_gb=ram_total, ram_available_gb=ram_avail, disk_free_gb=disk_free, model_root=str(model_root),
    )


# --------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------

def _snap(frames: float) -> float:
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def latent_lengths(seconds: float, fps: float) -> tuple[int, int]:
    """(video latent frames, audio latent frames) for the chosen duration/fps."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds 必须为正数")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps 必须为正数")
    tail = 1 if fps == 25.0 else 0
    video = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / 4) + 1)
    clip = (1 + 4 * (video - 1) + tail) / fps
    audio = max(1, math.ceil(clip * 44100 / 1024))
    return video, audio


def estimate_tokens(width: int, height: int, fps: float, seconds: float, prompt_tokens: int = 64) -> int:
    """Sequence length seen by the diffusion transformer (video + audio + prompt tokens)."""
    if width % 16 or height % 16:
        raise ValueError(f"width/height 必须是 16 的倍数，当前 {width}x{height}")
    tv, ta = latent_lengths(seconds, fps)
    return tv * (width // 16) * (height // 16) + ta + max(1, int(prompt_tokens))


def working_vram_gb(tokens: int) -> float:
    """Activation/workspace VRAM estimate (same linear model as the streaming runtime)."""
    return 3.5 + tokens / 1000.0 * 0.21


@dataclass
class PlanRequest:
    width: int = 896
    height: int = 512
    fps: float = 12.5
    seconds: float = 5.0
    steps: int = 8
    prompt_tokens: int = 64
    vram_cache_gb: float | None = None
    ram_cache_gb: float | None = None
    experts_per_batch: int | None = None
    token_chunk: int | None = None
    nvme_gibps: float = 6.0


@dataclass
class MemoryPlan:
    width: int
    height: int
    fps: float
    seconds: float
    steps: int
    tokens: int
    hardware: Hardware
    working_vram_gb: float
    vram_cache_gb: float
    vram_cache_max_gb: float
    ram_cache_gb: float
    ram_cache_max_gb: float
    ram_reserve_gb: float
    experts_per_batch: int
    token_chunk: int
    tile_size: int
    head_bytes_gib: float
    expert_vram_budget_gb: float
    vram_dense_layers: list[int]
    ram_dense_layers: list[int]
    nvme_dense_layers: list[int]
    vram_expert_layers: list[int]
    ram_expert_layers: list[int]
    nvme_expert_layers: list[int]
    bytes_by_tier: dict[str, int]
    bytes_by_tier_per_step: dict[str, int]
    nvme_per_step_bytes: int
    nvme_per_step_seconds: float
    total_model_bytes: int
    total_model_gib: float
    model_fits_ram_after_vram: bool
    inventory: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # -- convenience views -------------------------------------------------------------
    @property
    def vram_weight_bytes(self) -> int:
        return self.bytes_by_tier.get("vram", 0)

    @property
    def ram_weight_bytes(self) -> int:
        return self.bytes_by_tier.get("ram", 0)

    @property
    def nvme_weight_bytes(self) -> int:
        return self.bytes_by_tier.get("nvme", 0)

    def summary_lines(self) -> list[str]:
        hw = self.hardware
        tv, ta = latent_lengths(self.seconds, self.fps)
        n_exp = len(self.vram_expert_layers) + len(self.ram_expert_layers) + len(self.nvme_expert_layers)
        tier_pct = lambda b: (100.0 * b / self.total_model_bytes) if self.total_model_bytes else 0.0
        vram_layers = self.vram_expert_layers
        ram_layers = self.ram_expert_layers
        nvme_layers = self.nvme_expert_layers

        def _ranges(items: list[int]) -> str:
            if not items:
                return "无"
            runs, start, prev = [], items[0], items[0]
            for x in items[1:]:
                if x == prev + 1:
                    prev = x
                    continue
                runs.append((start, prev)); start = prev = x
            runs.append((start, prev))
            return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)

        lines = [
            "三级内存规划（按当前可用硬件）",
            f"  硬件: {hw.gpu_name or '未检测到 CUDA GPU'} | 可用显存 {hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB"
            f" | 可用内存 {hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB | 模型盘剩余 {hw.disk_free_gb:.1f} GiB",
            f"  生成规格: {self.width}x{self.height} @ {self.fps:g} fps × {self.seconds:g}s = {4*tv-3} 帧"
            f"（视频 {tv} + 音频 {ta} latent）| {self.steps} 步 | 序列约 {self.tokens} tokens | 激活/工作显存估算 {self.working_vram_gb:.2f} GiB",
            f"  显存热层 (VRAM): {self.vram_weight_bytes/GIB:.2f} GiB ({tier_pct(self.vram_weight_bytes):.1f}%)"
            f" | 预算 {self.vram_cache_gb:.2f} / 上限 {self.vram_cache_max_gb:.2f} GiB"
            f" | 稠密层 {_ranges(self.vram_dense_layers)} | 专家层 {_ranges(vram_layers)} ({len(vram_layers)}/{n_exp})",
            f"  内存温层 (RAM):  {self.ram_weight_bytes/GIB:.2f} GiB ({tier_pct(self.ram_weight_bytes):.1f}%)"
            f" | 预算 {self.ram_cache_gb:.2f} / 上限 {self.ram_cache_max_gb:.2f} GiB（为系统预留 {self.ram_reserve_gb:.1f} GiB）"
            f" | 专家层 {_ranges(ram_layers)} ({len(ram_layers)}/{n_exp})",
            f"  NVMe 冷层:       {self.nvme_weight_bytes/GIB:.2f} GiB ({tier_pct(self.nvme_weight_bytes):.1f}%)"
            f" | 稠密层 {_ranges(self.nvme_dense_layers)} | 专家层 {_ranges(nvme_layers)} ({len(nvme_layers)}/{n_exp})",
            f"  每步 NVMe 读取: 首步约 {self.total_model_bytes/GIB:.2f} GiB（全部权重首次装入）"
            f"；热身后约 {self.nvme_per_step_bytes/GIB:.2f} GiB/步"
            f"（按 {self._nvme_gibps:g} GiB/s 估算下界 {self.nvme_per_step_seconds:.1f} s/步，不含计算与 PCIe 搬运）",
            f"  运行时参数: vram_cache={self.vram_cache_gb:.2f} GiB, ram_cache={self.ram_cache_gb:.2f} GiB,"
            f" experts_per_batch={self.experts_per_batch}, token_chunk={self.token_chunk}, tile_size={self.tile_size}",
        ]
        if self.nvme_expert_layers:
            lines.append(
                f"  结论: 显存 + 内存仍放不下全部专家，{len(self.nvme_expert_layers)} 个 MoE 层每步从 NVMe 流式读取；"
                "O_DIRECT + 预取 + 双缓冲负责隐藏延迟（显存再大也无法容纳的层只能靠更快的 NVMe 或更多内存）。"
            )
        else:
            lines.append("  结论: 全部权重可落入 显存 + 内存 两级，热身后 NVMe 仅承担首次装载，生成阶段几乎不再读盘。")
        lines += [f"  提示: {n}" for n in self.notes]
        return lines

    _nvme_gibps: float = 6.0


def _first_step_tile(free_vram_gb: float) -> int:
    if free_vram_gb < 14.0:
        return 256
    if free_vram_gb < 20.0:
        return 512
    if free_vram_gb < 28.0:
        return 512
    return 0


def _expert_batch_params(free_vram_gb: float) -> tuple[int, int]:
    if free_vram_gb < 14.0:
        return 16, 512
    if free_vram_gb < 20.0:
        return 64, 512
    if free_vram_gb < 28.0:
        return 64, 1024
    return 128, 1024


def plan_memory(inventory: ModelInventory, hw: Hardware, req: PlanRequest) -> MemoryPlan:
    """Compute cache budgets and predict where every layer lands."""

    tokens = estimate_tokens(req.width, req.height, req.fps, req.seconds, req.prompt_tokens)
    working = working_vram_gb(tokens)
    notes: list[str] = []

    # ---- VRAM budget -----------------------------------------------------------------
    if hw.cuda_available and hw.vram_free_gb > 0:
        vram_max = max(0.0, hw.vram_free_gb - working - 1.5)
        if req.vram_cache_gb is None:
            vram_cache = vram_max
        else:
            vram_cache = max(0.0, float(req.vram_cache_gb))
            if vram_cache > vram_max + 1e-9:
                notes.append(
                    f"--vram-gb {vram_cache:.1f} 超过安全上限，已收敛为 {vram_max:.2f} GiB"
                    f"（可用显存 {hw.vram_free_gb:.1f} - 工作集 {working:.2f} - 余量 1.5）。"
                )
                vram_cache = vram_max
        if working + 2.0 > hw.vram_free_gb:
            notes.append(
                f"当前尺寸的工作集约需 {working:.1f} GiB 显存，可用仅 {hw.vram_free_gb:.1f} GiB；"
                "建议减小分辨率/时长，或降低 fps。运行时若仍 OOM 会自动清空权重缓存后重试。"
            )
    else:
        vram_max = 0.0
        vram_cache = 0.0
        if req.vram_cache_gb:
            notes.append("未检测到可用 CUDA GPU，--vram-gb 被忽略；生成需要 NVIDIA CUDA 显卡。")
    vram_cache = float(int(vram_cache * 100) / 100.0)

    # ---- RAM budget ------------------------------------------------------------------
    reserve = max(20.0, 0.22 * hw.ram_total_gb)
    ram_max = max(0.0, hw.ram_available_gb - reserve)
    if req.ram_cache_gb is None:
        # The runtime only allocates what it actually caches, so the full safe budget can be offered.
        ram_req = ram_max
    else:
        ram_req = max(0.0, float(req.ram_cache_gb))
        if ram_req > ram_max + 1e-9:
            notes.append(
                f"--ram-gb {ram_req:.1f} 超过建议上限，已收敛为 {ram_max:.2f} GiB"
                f"（可用内存 {hw.ram_available_gb:.1f} - 预留 {reserve:.1f}）。"
            )
            ram_req = ram_max
    # The runtime additionally caps at available - 8 GiB (batch=1) before allocating.
    runtime_ram_cap = max(0.0, hw.ram_available_gb - 8.0) if hw.ram_available_gb > 0 else 0.0
    ram_cache = min(ram_req, runtime_ram_cap) if runtime_ram_cap > 0 else ram_req
    ram_cache = float(int(ram_cache * 100) / 100.0)

    # ---- Compute / tiling parameters --------------------------------------------------
    epb, tchunk = _expert_batch_params(hw.vram_free_gb if hw.cuda_available else 0.0)
    if req.experts_per_batch is not None:
        epb = max(8, min(256, int(req.experts_per_batch)))
    if req.token_chunk is not None:
        tchunk = max(256, int(req.token_chunk))
    tile = _first_step_tile(hw.vram_free_gb if hw.cuda_available else 0.0)

    # ---- Placement simulation (mirrors StreamingMagi2Wrapper) -------------------------
    expert_layers = inventory.expert_layers
    dense_total = inventory.dense_bytes
    head_bytes = 0
    if expert_layers:
        first = inventory.layer(expert_layers[0])
        head_bytes = max(1, first.expert_bytes // HEADS_PER_LAYER)
    few_slots = 3 if (not hw.cuda_available or hw.vram_total_gb < 20.0) else 5
    if head_bytes and vram_cache > 0:
        room = vram_cache * GIB - dense_total
        more_slots = min(MAX_HEAD_SLOTS - few_slots, max(0, int(room // head_bytes)))
        expert_vram_budget = max(0.0, vram_cache * GIB - dense_total - more_slots * head_bytes)
    else:
        more_slots = 0
        expert_vram_budget = 0.0

    vram_cache_b = int(vram_cache * GIB)
    ram_cache_b = int(ram_cache * GIB)
    dense_on_card = dense_vram_used = 0
    expert_vram_used = 0
    nonmoe_ram_used = expert_ram_used = 0
    vram_dense: list[int] = []
    ram_dense: list[int] = []
    nvme_dense: list[int] = []
    vram_experts: list[int] = []
    ram_experts: list[int] = []
    nvme_experts: list[int] = []
    cache_any_dense_in_ram = ram_cache_b >= 160 * GIB

    for layer in inventory.layers:
        dsize = layer.dense_bytes
        dense_kept = False
        if dsize:
            if vram_cache_b > 0 and dense_on_card + expert_vram_used + dsize <= vram_cache_b:
                dense_on_card += dsize
                vram_dense.append(layer.index)
                dense_kept = True
            elif ram_cache_b > 0 and (
                (not layer.has_experts) or cache_any_dense_in_ram
            ) and expert_ram_used + nonmoe_ram_used + dsize <= ram_cache_b:
                nonmoe_ram_used += dsize
                ram_dense.append(layer.index)
                dense_kept = True
            else:
                nvme_dense.append(layer.index)
        if not layer.has_experts:
            continue
        esize = layer.expert_bytes
        if expert_vram_budget > 0 and expert_vram_used + esize <= expert_vram_budget:
            expert_vram_used += esize
            vram_experts.append(layer.index)
        elif ram_cache_b > 0 and expert_ram_used + nonmoe_ram_used + esize <= ram_cache_b:
            expert_ram_used += esize
            ram_experts.append(layer.index)
        else:
            nvme_experts.append(layer.index)

    def _sum_layers(idxs: list[int], attr: str) -> int:
        return sum(getattr(inventory.layer(i), attr) for i in idxs)

    vram_bytes = inventory.other_bytes + _sum_layers(vram_dense, "dense_bytes") + _sum_layers(vram_experts, "expert_bytes")
    ram_bytes = _sum_layers(ram_dense, "dense_bytes") + _sum_layers(ram_experts, "expert_bytes")
    nvme_bytes = _sum_layers(nvme_dense, "dense_bytes") + _sum_layers(nvme_experts, "expert_bytes")
    nvme_per_step = _sum_layers(nvme_dense, "dense_bytes") + _sum_layers(nvme_experts, "expert_bytes")
    nvme_seconds = nvme_per_step / GIB / max(req.nvme_gibps, 0.01)
    model_after_vram = inventory.total_bytes - vram_bytes

    plan = MemoryPlan(
        width=req.width, height=req.height, fps=req.fps, seconds=req.seconds, steps=req.steps,
        tokens=tokens, hardware=hw, working_vram_gb=working,
        vram_cache_gb=vram_cache, vram_cache_max_gb=round(vram_max, 3),
        ram_cache_gb=ram_cache, ram_cache_max_gb=round(ram_max, 3), ram_reserve_gb=round(reserve, 2),
        experts_per_batch=epb, token_chunk=tchunk, tile_size=tile,
        head_bytes_gib=round(head_bytes / GIB, 4), expert_vram_budget_gb=round(expert_vram_budget / GIB, 2),
        vram_dense_layers=vram_dense, ram_dense_layers=ram_dense, nvme_dense_layers=nvme_dense,
        vram_expert_layers=vram_experts, ram_expert_layers=ram_experts, nvme_expert_layers=nvme_experts,
        bytes_by_tier={"vram": vram_bytes, "ram": ram_bytes, "nvme": nvme_bytes},
        bytes_by_tier_per_step={"vram": 0, "ram": 0, "nvme": nvme_per_step},
        nvme_per_step_bytes=nvme_per_step, nvme_per_step_seconds=round(nvme_seconds, 2),
        total_model_bytes=inventory.total_bytes, total_model_gib=round(inventory.total_bytes / GIB, 3),
        model_fits_ram_after_vram=bool(model_after_vram <= ram_cache * GIB),
        inventory={
            "path": inventory.path, "tensor_count": inventory.tensor_count,
            "expert_layers": len(expert_layers), "dense_bytes": inventory.dense_bytes,
            "expert_bytes": inventory.expert_bytes, "other_bytes": inventory.other_bytes,
            "formats": inventory.formats,
        },
        notes=notes,
    )
    plan._nvme_gibps = float(req.nvme_gibps)
    return plan


def plan_from_model_path(model_path: str | Path, hw: Hardware, req: PlanRequest) -> MemoryPlan:
    inv = load_inventory(model_path)
    return plan_memory(inv, hw, req)


######################################################################################
# Model asset discovery and the missing-file manifest
######################################################################################

@dataclass(frozen=True)
class MissingItem:
    """One downloadable unit (a group of repo files that belong into one target folder)."""

    id: str
    title: str
    reason: str
    repo: str
    files: tuple[str, ...]
    target_dir: str
    sizes: dict[str, int] = field(default_factory=dict)
    required_for: str = "generate"
    endpoint_example: str = "https://hf-mirror.com"

    @property
    def approx_bytes(self) -> int:
        return int(sum(self.sizes.values()))

    def with_root(self, model_root: Path) -> "MissingItem":
        target = str((model_root / self.target_dir).as_posix())
        return MissingItem(
            id=self.id, title=self.title, reason=self.reason, repo=self.repo,
            files=self.files, target_dir=target, sizes=dict(self.sizes),
            required_for=self.required_for, endpoint_example=self.endpoint_example,
        )


# The two things a fresh models/magi-2 folder needs (all present in the current layout).
# Kept as data so ``check --json`` and tools/download_missing.py share one source of truth.
QWEN_TOKENIZER_FILES: dict[str, int] = {
    "chat_template.jinja": 7756,
    "config.json": 4134,
    "generation_config.json": 244,
    "merges.txt": 3353259,
    "preprocessor_config.json": 390,
    "tokenizer.json": 12807982,
    "tokenizer_config.json": 16710,
    "video_preprocessor_config.json": 385,
    "vocab.json": 6722759,
}
TURBO_VAED_FILES: dict[str, int] = {
    "config.json": 700,
    "model.safetensors": 428501176,
}


def _missing_catalog() -> list[MissingItem]:
    return [
        MissingItem(
            id="qwen3.5-27b-tokenizer",
            title="Qwen3.5-27B 分词器与 config（9 个小文件，约 21 MB）",
            reason=(
                "qwen3.5_27b_int8_convrot.safetensors 只含权重；文本编码器还需要 "
                "config.json / tokenizer.json / tokenizer_config.json / chat_template.jinja 等文件。"
            ),
            repo="Qwen/Qwen3.5-27B",
            files=tuple(QWEN_TOKENIZER_FILES),
            target_dir="qwen_tokenizer",
            sizes=dict(QWEN_TOKENIZER_FILES),
            required_for="文本编码 encode_text",
        ),
        MissingItem(
            id="turbo-vaed",
            title="MAGI-2 TurboVAED 视频解码器（config.json + model.safetensors，约 429 MB）",
            reason=(
                "扩散采样只输出视频 latent，需要 TurboVAED 才能解码为 RGB 帧；"
                "Wan2.2 VAE 仅用于首帧编码，不能替代它做快速解码。"
            ),
            repo="sand-ai/MAGI-2-TurboVAED",
            files=tuple(TURBO_VAED_FILES),
            target_dir="turbo_vae",
            sizes=dict(TURBO_VAED_FILES),
            required_for="视频解码 decode_samples",
        ),
    ]


@dataclass
class AssetPaths:
    model: Path | None = None
    qwen: Path | None = None
    qwen_tokenizer: Path | None = None
    turbo_vae: Path | None = None
    wan_vae: Path | None = None
    ear_vae: Path | None = None
    audio_stats: Path | None = None

    def as_dict(self) -> dict[str, str | None]:
        return {k: (str(v) if v is not None else None) for k, v in asdict(self).items()}

    def missing_fields(self) -> list[str]:
        need = ("model", "qwen", "qwen_tokenizer", "turbo_vae", "wan_vae", "ear_vae", "audio_stats")
        return [k for k in need if getattr(self, k) is None]


def _first_file(root: Path, *names: str) -> Path | None:
    for name in names:
        p = root / name
        if p.is_file():
            return p.resolve()
    return None


def _is_dir_with(path: Path | None, required: Iterable[str]) -> bool:
    return path is not None and path.is_dir() and all((path / f).is_file() for f in required)


def _resolve_model(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_file() and p.suffix.lower() == ".safetensors":
            return p
        if p.is_dir() and any(p.glob("*.safetensors")):
            return p
        raise FileNotFoundError(f"--model 不是有效的 safetensors 文件或分片目录: {p}")
    file = _first_file(
        root, "magi2_qtip_2bit.safetensors", "magi2_qtip2_2bit.safetensors",
        "magi2_qtip_15_mix.safetensors", "magi2_qtip15.safetensors",
    )
    if file is not None:
        return file
    for name in ("qtip_2bit_sharded", "qtip_2bit", "qtip_15_mix_sharded", "w4a8_sharded", "magi2"):
        p = root / name
        if p.is_dir() and (any(p.glob("*.safetensors")) or (p / "model.safetensors.index.json").is_file()):
            return p.resolve()
    # Last resort: any single magi2*.safetensors (never qwen*.safetensors).
    cands = sorted(root.glob("magi2*.safetensors"), key=lambda q: q.stat().st_size, reverse=True)
    for p in cands:
        if "qwen" not in p.name.lower() and "wan" not in p.name.lower():
            return p.resolve()
    return None


def _resolve_qwen(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--qwen 权重不存在: {p}")
        return p
    file = _first_file(
        root, "qwen3.5_27b_int8_convrot.safetensors", "qwen3_5_27b_text_int8_convrot.safetensors",
        "qwen3.5_27b_w4a8_int.safetensors", "qwen3.5_27b_w4a8_int8.safetensors",
    )
    if file is not None:
        return file
    for pat in ("qwen*.safetensors", "Qwen*.safetensors"):
        for p in sorted(root.glob(pat)):
            if p.is_file():
                return p.resolve()
    return None


def _resolve_qwen_tokenizer(root: Path, qwen: Path | None, override: str | None) -> Path | None:
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    candidates += [
        root / "qwen_tokenizer", root / "qwen3.5-27b-tokenizer", root / "Qwen3.5-27B",
        root / "qwen3.5_27b_tokenizer", root / "text_encoder",
    ]
    if qwen is not None:
        candidates += [qwen.parent, qwen.parent / "Qwen3.5-27B"]
    for c in candidates:
        if c.is_dir() and all((c / name).is_file() for name in QWEN_TOKENIZER_FILES):
            return c.resolve()
    return None


def _resolve_turbo(root: Path, override: str | None) -> Path | None:
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    candidates += [root / "turbo_vae", root / "turbo_vaed", root / "vae" / "turbo_vae", root / "video_decoder"]
    for c in candidates:
        if _is_dir_with(c, ("config.json", "model.safetensors")):
            return c.resolve()
    return None


def _resolve_wan_vae(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--vae 权重不存在: {p}")
        return p
    return _first_file(
        root, "wan2.2_vae.safetensors", "Wan2.2_VAE.safetensors", "wan2.2_vae.pth", "Wan2.2_VAE.pth",
        "vae/Wan2.2_VAE.pth", "vae/wan2.2_vae.safetensors",
    )


def _resolve_ear(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_dir():
            p = next((c for c in (
                p / "ear_vae_44k.pyt", p / "pretrained_weight" / "ear_vae_44k.pyt",
            ) if c.is_file()), p / "ear_vae_44k.pyt")
        if not p.is_file():
            raise FileNotFoundError(f"--audio-decoder 权重不存在: {p}")
        return p.resolve()
    return _first_file(
        root, "ear_vae/ear_vae_44k.pyt", "ear_vae/pretrained_weight/ear_vae_44k.pyt",
        "ear_vae_44k.pyt", "pretrained_weight/ear_vae_44k.pyt",
        "vae/ear_vae/pretrained_weight/ear_vae_44k.pyt", "audio_vae/pretrained_weight/ear_vae_44k.pyt",
    )


def discover_loras(root: Path) -> list[Path]:
    """Optional LoRA files placed next to the weights (or under loras/), excluding model weights."""
    root = Path(root)
    found: list[Path] = []
    candidates = sorted(root.glob("*.safetensors"))
    lora_dir = root / "loras"
    if lora_dir.is_dir():
        candidates += sorted(lora_dir.glob("*.safetensors"))
    auxiliary = {"audio_latent_stats.safetensors", "expert_ids.safetensors"}
    for p in candidates:
        if not p.is_file() or p.name.lower() in auxiliary:
            continue
        n = p.name.lower()
        if n.startswith(("qwen", "wan", "magi2_qtip", "magi2_ltx", "magi2_w4a8")) and not any(
            k in n for k in ("lora", "dmd")
        ):
            continue
        if p.stat().st_size > 4 * 1024**3:  # never mistake base weights for LoRA
            continue
        if p not in found:
            found.append(p.resolve())
    return found


def _resolve_stats(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--audio-stats 文件不存在: {p}")
        return p
    return _first_file(root, "audio_latent_stats.safetensors", "text_encoder/audio_latent_stats.safetensors")


def default_model_root() -> Path:
    env = os.environ.get("MAGI2_MODEL_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    local = PROJECT_ROOT / "models" / "magi-2"
    if local.is_dir():
        return local
    return (Path.cwd() / "models" / "magi-2").resolve()


@dataclass
class AssetCheck:
    model_root: Path
    paths: AssetPaths
    missing: list[MissingItem]
    loras: list[Path] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing


def check_assets(model_root: Path | str | None = None, **overrides: str | None) -> AssetCheck:
    """Resolve every required asset under ``model_root`` and report what is missing.

    Explicit path overrides accept the CLI flag names without leading dashes:
    ``model, qwen, qwen_tokenizer, turbo_vae, wan_vae, ear_vae, audio_stats``.
    """

    root = Path(model_root).expanduser().resolve() if model_root else default_model_root()
    model = _resolve_model(root, overrides.get("model"))
    qwen = _resolve_qwen(root, overrides.get("qwen"))
    tokenizer = _resolve_qwen_tokenizer(root, qwen, overrides.get("qwen_tokenizer"))
    turbo = _resolve_turbo(root, overrides.get("turbo_vae"))
    wan = _resolve_wan_vae(root, overrides.get("wan_vae"))
    ear = _resolve_ear(root, overrides.get("ear_vae"))
    stats = _resolve_stats(root, overrides.get("audio_stats"))
    paths = AssetPaths(model=model, qwen=qwen, qwen_tokenizer=tokenizer, turbo_vae=turbo,
                       wan_vae=wan, ear_vae=ear, audio_stats=stats)

    missing: list[MissingItem] = []
    catalog = {m.id: m for m in _missing_catalog()}
    if tokenizer is None:
        # Keep the missing manifest accurate: list only tokenizer files that are actually absent.
        item = catalog["qwen3.5-27b-tokenizer"].with_root(root)
        present_dir = root / "qwen_tokenizer"
        absent = tuple(f for f in item.files if not (present_dir / f).is_file())
        if absent:
            item = MissingItem(**{**asdict(item), "files": absent,
                                  "sizes": {f: item.sizes[f] for f in absent}})
            missing.append(item)
    if turbo is None:
        item = catalog["turbo-vaed"].with_root(root)
        present_dir = root / "turbo_vae"
        absent = tuple(f for f in item.files if not (present_dir / f).is_file())
        if absent:
            item = MissingItem(**{**asdict(item), "files": absent,
                                  "sizes": {f: item.sizes[f] for f in absent}})
            missing.append(item)

    # Core weights that were not found at all also belong on the list.
    if model is None:
        missing.append(MissingItem(
            id="main-model", title="MAGI-2 主模型量化权重（magi2_qtip_2bit.safetensors 或分片目录）",
            reason="在模型目录中找不到 magi2*.safetensors 主权重。", repo="Alissonerdx/MAGI-2-ComfyUI",
            files=("magi2_qtip_2bit.safetensors",), target_dir=".", sizes={}, required_for="扩散采样",
        ).with_root(root))
    if qwen is None:
        missing.append(MissingItem(
            id="qwen-weights", title="Qwen3.5-27B 量化文本编码器权重",
            reason="在模型目录中找不到 qwen3.5_27b_int8_convrot.safetensors 或 qwen3.5_27b_w4a8_int.safetensors。",
            repo="Alissonerdx/MAGI-2-ComfyUI", files=("qwen3.5_27b_w4a8_int.safetensors",),
            target_dir=".", sizes={}, required_for="文本编码", endpoint_example="https://hf-mirror.com",
        ).with_root(root))
    if wan is None:
        missing.append(MissingItem(
            id="wan2.2-vae", title="Wan2.2 VAE（首帧图像编码）",
            reason="找不到 wan2.2_vae.safetensors 或 Wan2.2_VAE.pth。", repo="Wan-AI/Wan2.2-TI2V-5B",
            files=("Wan2.2_VAE.pth",), target_dir=".", sizes={}, required_for="首帧编码",
        ).with_root(root))
    if ear is None:
        missing.append(MissingItem(
            id="ear-vae", title="εar-VAE 44.1 kHz 音频解码器权重（ear_vae_44k.pyt）",
            reason="找不到 ear_vae_44k.pyt。", repo="earlab/EAR_VAE",
            files=("ear_vae_44k.pyt",), target_dir="ear_vae",
            sizes={"ear_vae_44k.pyt": 591453838}, required_for="音频解码",
        ).with_root(root))
    if stats is None:
        missing.append(MissingItem(
            id="audio-latent-stats", title="音频 latent 统计量（audio_latent_stats.safetensors）",
            reason="找不到 audio_latent_stats.safetensors。", repo="Alissonerdx/MAGI-2-ComfyUI",
            files=("audio_latent_stats.safetensors",), target_dir=".", sizes={}, required_for="音频解码",
        ).with_root(root))
    return AssetCheck(model_root=root, paths=paths, missing=missing, loras=discover_loras(root))


def manifest_dict(check: AssetCheck) -> dict:
    """JSON-serialisable missing-file manifest (written to missing_assets.json)."""
    instructions = []
    for item in check.missing:
        instructions.append({
            "id": item.id,
            "title": item.title,
            "why": item.reason,
            "repo": item.repo,
            "target_dir": item.target_dir,
            "files": [
                {
                    "path": f,
                    "size_bytes": item.sizes.get(f),
                    "url_hf_mirror": f"{item.endpoint_example}/{item.repo}/resolve/main/{f}",
                    "url_huggingface": f"https://huggingface.co/{item.repo}/resolve/main/{f}",
                }
                for f in item.files
            ],
            "approx_total_bytes": item.approx_bytes,
            "required_for": item.required_for,
            "one_click": (
                "./python/python.exe tools/download_missing.py --only " + item.id
                if item.id in {m.id for m in _missing_catalog()} else None
            ),
        })
    return {
        "model_root": str(check.model_root),
        "ready_to_generate": check.ok,
        "missing": instructions,
        "present": check.paths.as_dict(),
        "optional_loras": [str(p) for p in check.loras],
        "manual_download_hint": (
            "把每个文件放到 target_dir 下并保留文件名/相对路径；例如 "
            "hf download Qwen/Qwen3.5-27B --include \"*.json\" \"*.jinja\" \"*.txt\" "
            "--exclude \"*.safetensors.index.json\" --local-dir <model_root>/qwen_tokenizer"
        ),
    }


######################################################################################
# Runtime-only shims for the pristine upstream backend (no upstream file is edited)
######################################################################################

_INSTALLED = False


# --------------------------------------------------------------------------------------
# 1. Qwen INT8 ConvRot
# --------------------------------------------------------------------------------------

def bind_int8_tensorwise(
    mod: Any, q: Any, scale: Any, bias: Any, convrot_groupsize: int = 0
) -> Callable:
    """Bind an INT8 tensorwise linear, rotating activation groups when ConvRot was used.

    LatentFlow stores ConvRot weights as ``W_rot = W @ H`` with a symmetric orthogonal block-Hadamard
    ``H``, and ``x @ W.T == (x @ H) @ W_rot.T``.  The unrotated weight is never materialised.
    """
    import torch
    from backend.w4a8_ops import _set_module_param, rotate_groups

    orig_fwd = mod.forward
    group = int(convrot_groupsize or 0)
    in_features = int(q.shape[-1])
    w_rot = (q.float() * scale.float()).to(torch.bfloat16)
    bias_bf = bias.to(torch.bfloat16) if bias is not None else None

    if group:
        if in_features % group:
            raise ValueError(
                f"ConvRot group {group} does not divide in_features={in_features} for {type(mod).__name__}"
            )

        def _fwd_convrot(x: Any) -> Any:
            orig_shape = x.shape
            x2 = x.reshape(-1, orig_shape[-1])
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            x2 = rotate_groups(x2, group)
            out = torch.nn.functional.linear(x2, w_rot, bias_bf)
            return out.reshape(*orig_shape[:-1], out.shape[-1]).to(x.dtype)

        mod.forward = _fwd_convrot
    else:
        # Mirror upstream: put the dequantised weight in the module for the original forward.
        _set_module_param(mod, "weight", w_rot)
        if bias_bf is not None:
            _set_module_param(mod, "bias", bias_bf)
    return orig_fwd


def _patch_qwen_convrot() -> None:
    from backend import qwen_w4a8 as qmod

    base = qmod._MetaLinearW4A8
    if getattr(base, "_magi2_cli_convrot_patched", False):
        return

    def _bind(mod, q, scale, bias, convrot_groupsize: int = 0):
        return bind_int8_tensorwise(mod, q, scale, bias, convrot_groupsize)

    # Copy of upstream W4A8JointTextEncoder._load_submodule_keys with ONE change: the INT8 branch reads
    # the marker's convrot flag/group and forwards it to our binder.  All other formats go through the
    # same upstream code path.
    def _load_submodule_keys(
        self, module, prefix_strip: str, keys: list[str], bucket_id: int | str
    ) -> dict[str, Callable]:
        key_set = set(keys)
        consumed: set[str] = set()
        saved: dict[str, Callable] = {}
        use_cuda_ck = self.device.type == "cuda"

        for key in keys:
            if not key.endswith(".comfy_quant"):
                continue
            prefix = key.removesuffix(".comfy_quant")
            marker = self._markers.get(prefix, {})
            fmt = marker.get("format", "")
            local = prefix.removeprefix(prefix_strip)
            mod = module.get_submodule(local) if local else module
            consumed.add(key)
            bias_key = f"{prefix}.bias"
            bias = self.reader.read_tensor(bias_key, self.device) if bias_key in key_set else None
            if bias is not None:
                consumed.add(bias_key)

            if fmt == "int8_tensorwise":
                wk, sk = f"{prefix}.weight", f"{prefix}.weight_scale"
                consumed.update((wk, sk))
                q = self.reader.read_tensor(wk, self.device)
                sc = self.reader.read_tensor(sk, self.device)
                rot = int(marker.get("convrot_groupsize", 256)) if marker.get("convrot") else 0
                saved[local] = _bind(mod, q, sc, bias, rot)
                del q, sc
            else:
                bits = qmod.W4A8JointTextEncoder._BITS_BY_FORMAT.get(fmt)
                if bits is None:
                    raise RuntimeError(f"Unsupported Qwen3.5 quant format '{fmt}' at {prefix}")
                wk, srk, sck, cbk = (
                    f"{prefix}.weight",
                    f"{prefix}.weight_s_rel",
                    f"{prefix}.weight_s_channel",
                    f"{prefix}.weight_codebook",
                )
                consumed.update((wk, srk, sck))
                q = self.reader.read_tensor(wk, self.device)
                sr = self.reader.read_tensor(srk, self.device)
                sc = self.reader.read_tensor(sck, self.device)
                cb = None
                if cbk in key_set:
                    consumed.add(cbk)
                    cb = self.reader.read_tensor(cbk, self.device)
                gs = int(marker.get("group_size", 16))
                rot = int(marker.get("convrot_groupsize", 256))
                saved[local] = base.bind_w4a8(mod, q, sr, sc, cb, bias, gs, rot, bits, use_cuda_ck)

        for key in keys:
            if key in consumed:
                continue
            local = key.removeprefix(prefix_strip)
            t = self.reader.read_tensor(key, self.device)
            qmod._set_module_param(module, local, t)

        return saved

    base.bind_int8_tensorwise = staticmethod(_bind)
    qmod.W4A8JointTextEncoder._load_submodule_keys = _load_submodule_keys
    base._magi2_cli_convrot_patched = True


# --------------------------------------------------------------------------------------
# 2. Single-file ear_vae_44k.pyt
# --------------------------------------------------------------------------------------

class AudioFileAdapter:
    """Makes upstream's ``audio_dir = p.parent.parent if p.is_file() else p`` keep the file path.

    ``p.is_file()`` returns False so upstream forwards the adapter itself; ``str(adapter)`` and
    ``os.fspath(adapter)`` yield the actual ``.pyt`` path.  The patched ``AudioVAE.__init__`` accepts it.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path).expanduser().resolve()

    def is_file(self) -> bool:
        return False

    def is_dir(self) -> bool:
        return self._path.is_dir()

    @property
    def parent(self) -> Path:
        return self._path.parent

    @property
    def name(self) -> str:
        return self._path.name

    def __str__(self) -> str:
        return str(self._path)

    def __fspath__(self) -> str:
        return str(self._path)

    def expanduser(self) -> "AudioFileAdapter":
        return self

    def resolve(self) -> Path:
        return self._path.resolve()


def as_audio_path(path: str | Path | None):
    """Return an upstream-safe audio decoder argument (adapter for a `.pyt` file, else unchanged)."""
    if path is None:
        return None
    p = Path(path).expanduser()
    if p.suffix.lower() == ".pyt" and p.is_file():
        return AudioFileAdapter(p)
    return Path(path).expanduser()


def _patch_audio_vae_direct_file() -> None:
    import torch
    from backend.native import ear_vae as emod

    cls = emod.AudioVAE
    if getattr(cls, "_magi2_cli_direct_file_patched", False):
        return
    orig_init = cls.__init__

    def __init__(self, model_dir: str, stats_path: str, device):
        # Only the direct-file case differs from upstream: load that file instead of
        # <model_dir>/pretrained_weight/ear_vae_44k.pyt.
        if os.path.isfile(str(model_dir)):
            self.device = device
            self.vae = emod.EAR_VAE()
            self.vae.load_state_dict(torch.load(str(model_dir), map_location="cpu", weights_only=False))
            self.vae.to(device).eval().requires_grad_(False)
            stats = emod.load_file(stats_path)
            self.mean = stats["mean"].float().to(device).view(1, -1, 1)
            self.std = stats["std"].float().to(device).view(1, -1, 1)
            return
        orig_init(self, model_dir, stats_path, device)

    cls.__init__ = __init__
    cls._magi2_cli_direct_file_patched = True


# --------------------------------------------------------------------------------------
# 3. Wan2.2 VAE .safetensors
# --------------------------------------------------------------------------------------

def _patch_wan_vae_safetensors() -> None:
    import torch
    from backend.native import vae2_2 as vmod

    if getattr(vmod, "_magi2_cli_safetensors_patched", False):
        return
    orig_video_vae = vmod._video_vae

    def _video_vae(pretrained_path=None, z_dim=16, dim=160, device="cpu", **kwargs):
        if not (pretrained_path and str(pretrained_path).lower().endswith(".safetensors")):
            return orig_video_vae(pretrained_path=pretrained_path, z_dim=z_dim, dim=dim, device=device, **kwargs)
        from safetensors.torch import load_file

        cfg = dict(
            dim=dim,
            z_dim=z_dim,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            attn_scales=[],
            temporal_downsample=[True, True, True],
            dropout=0.0,
        )
        cfg.update(**kwargs)
        with torch.device("meta"):
            model = vmod.WanVAE_(**cfg)
        state = load_file(str(pretrained_path), device="cpu")
        model.load_state_dict(state, assign=True)
        return model

    vmod._video_vae = _video_vae
    vmod._magi2_cli_safetensors_patched = True


# --------------------------------------------------------------------------------------
# 4. Three-tier telemetry subclass
# --------------------------------------------------------------------------------------

def _patch_streaming_wrapper_telemetry() -> None:
    from backend import w4a8_ops as wmod

    base = wmod.StreamingMagi2Wrapper
    if getattr(base, "_magi2_cli_tier_patched", False):
        return

    class TieredStreamingMagi2Wrapper(base):
        """Upstream wrapper plus read-only counters for VRAM / RAM / NVMe layer service."""

        last_tier_stats: dict[str, Any] | None = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._tier_calls: dict[str, int] = {
                "vram_hit": 0, "ram_hit": 0, "nvme_stream": 0, "vram_fill": 0, "ram_fill": 0,
            }
            self._tier_bytes: dict[str, int] = {
                "vram_fill": 0, "ram_fill": 0, "nvme_stream": 0,
            }
            self._tier_pack_sizes: dict[int, int] | None = None

        def _tier_sizes(self) -> dict[int, int]:
            if self._tier_pack_sizes is None:
                sizes: dict[int, int] = {}
                try:
                    keys = self.reader.keys()
                except Exception:
                    keys = []
                for key in keys:
                    if ".mlp.moe_mlp.W_gate_up." not in key and ".mlp.moe_mlp.W_down." not in key:
                        continue
                    if key.endswith(".comfy_quant"):
                        continue
                    try:
                        li = int(key.split(".")[2])
                        b0, b1 = self.reader.tensor_info(key)["data_offsets"]
                    except Exception:
                        continue
                    sizes[li] = sizes.get(li, 0) + max(0, int(b1) - int(b0))
                self._tier_pack_sizes = sizes
            return self._tier_pack_sizes

        def _pack_bytes(self, layer_idx: int) -> int:
            pack = self._layer_moe_vram.get(layer_idx) or self._layer_moe_ram.get(layer_idx)
            if pack:
                return int(sum(v.numel() * v.element_size() for v in pack.values() if v is not None))
            return int(self._tier_sizes().get(layer_idx, 0))

        def _get_layer_moe_source(self, layer_idx: int, gu_prefix: str, dn_prefix: str):
            was_vram = layer_idx in self._layer_moe_vram
            was_ram = layer_idx in self._layer_moe_ram
            result = super()._get_layer_moe_source(layer_idx, gu_prefix, dn_prefix)
            if was_vram:
                self._tier_calls["vram_hit"] += 1
            elif was_ram:
                self._tier_calls["ram_hit"] += 1
            elif layer_idx in self._layer_moe_vram:
                n = self._pack_bytes(layer_idx)
                self._tier_calls["vram_fill"] += 1
                self._tier_bytes["vram_fill"] += n
            elif layer_idx in self._layer_moe_ram:
                n = self._pack_bytes(layer_idx)
                self._tier_calls["ram_fill"] += 1
                self._tier_bytes["ram_fill"] += n
            else:
                self._tier_calls["nvme_stream"] += 1
                self._tier_bytes["nvme_stream"] += int(self._tier_sizes().get(layer_idx, 0))
            return result

        def tier_stats(self) -> dict[str, Any]:
            return {
                "calls": dict(self._tier_calls),
                "bytes": dict(self._tier_bytes),
                "expert_layers_on_vram": len(self._layer_moe_vram),
                "expert_layers_in_ram": len(self._layer_moe_ram),
                "expert_vram_bytes": int(self._layer_moe_vram_bytes),
                "expert_ram_bytes": int(self._layer_moe_ram_bytes),
                "dense_layers_on_vram": len(self._dense_on_card),
                "dense_vram_bytes": int(self._dense_on_card_bytes),
                "dense_ram_bytes": int(self._layer_non_moe_cache_bytes),
            }

        def close(self) -> None:
            try:
                type(self).last_tier_stats = self.tier_stats()
            except Exception:
                type(self).last_tier_stats = None
            super().close()

    TieredStreamingMagi2Wrapper.__name__ = "StreamingMagi2Wrapper"
    TieredStreamingMagi2Wrapper.__qualname__ = "StreamingMagi2Wrapper"
    TieredStreamingMagi2Wrapper._magi2_cli_tier_patched = True
    wmod.StreamingMagi2Wrapper = TieredStreamingMagi2Wrapper
    # pipeline.py imports the class by value at module import time, so rebind that name as well.
    try:
        from backend import pipeline as pmod

        if getattr(pmod, "StreamingMagi2Wrapper", None) is base:
            pmod.StreamingMagi2Wrapper = TieredStreamingMagi2Wrapper
    except Exception:
        pass


def install_compat() -> None:
    """Apply all runtime shims once.  Upstream source files stay byte-identical."""
    global _INSTALLED
    if _INSTALLED:
        return
    _patch_qwen_convrot()
    _patch_audio_vae_direct_file()
    _patch_wan_vae_safetensors()
    _patch_streaming_wrapper_telemetry()
    _INSTALLED = True


def last_tier_stats() -> dict[str, Any] | None:
    """Snapshot captured by the wrapper when the last ``sample_latents`` call closed it."""
    from backend import w4a8_ops as wmod

    cls = wmod.StreamingMagi2Wrapper
    return getattr(cls, "last_tier_stats", None)


######################################################################################
# Generation orchestration (I2V / R2V / LoRA / guide audio / OOM retry / report)
######################################################################################

# Same presets as the upstream reference CLI; width/height may be overridden explicitly.
PRESETS: dict[str, dict[str, tuple[int, int]]] = {
    "352p": {"16:9": (640, 352), "9:16": (352, 640), "4:3": (512, 384), "3:4": (384, 512), "1:1": (448, 448), "21:9": (768, 320)},
    "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (768, 576), "3:4": (576, 768), "1:1": (672, 672), "21:9": (1024, 432)},
    "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1104, 832), "3:4": (832, 1104), "1:1": (960, 960), "21:9": (1472, 624)},
}
CACHE_MODES = ("Off (Exact)", "Fast (1.5x)", "Turbo (1.9x)")
SAMPLERS = ("unipc2_bh2_logsnr", "unipc2_bh2_shifted", "euler")
ATTENTION_BACKENDS = ("Auto", "Default", "Mamad Attention", "Kitchen Attention", "Spark", "Similar")


class AssetsMissingError(RuntimeError):
    def __init__(self, check: AssetCheck):
        self.check = check
        super().__init__("缺少模型文件: " + ", ".join(m.id for m in check.missing))


@dataclass
class GenerateSettings:
    image: str | None
    prompt: str
    output: str
    width: int
    height: int
    fps: float = 12.5
    seconds: float = 5.0
    steps: int = 8
    top_k: int = 8
    seed: int = 42
    sampler: str = "unipc2_bh2_logsnr"
    attention_backend: str = "Auto"
    cache_mode: str = "Off (Exact)"
    video_shift: float = 7.0
    audio_shift: float = 3.0
    tile_size: int = -1
    use_triton: bool = True
    prefetch: bool = True
    direct_io: bool = True
    vram_cache_gb: float | None = None
    ram_cache_gb: float | None = None
    experts_per_batch: int | None = None
    token_chunk: int | None = None
    crf: int = 18
    audio_bitrate: str = "192k"
    prompt_tokens: int = 96
    nvme_gbps: float = 6.0
    model_root: str | None = None
    assets: dict[str, str | None] = field(default_factory=dict)
    report_json: str | None = None
    # R2V reference groups, in CLI order.  Entry forms:
    #   {"kind": "image", "path": ...}
    #   {"kind": "video", "path": ..., "include_audio": bool}
    #   {"kind": "video_audio", "video": ..., "audio": ...}
    #   {"kind": "audio", "path": ...}
    references: list[dict[str, Any]] = field(default_factory=list)
    # Upstream LoRA specs: {"path", "strength", "skip_layers", "first_step", "last_step"}
    loras: list[dict[str, Any]] = field(default_factory=list)
    # Optional custom soundtrack guide (the generated video follows this audio).
    guide_audio: str | None = None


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


def choose_attention_backend(hw: Hardware, requested: str = "Auto") -> str:
    if requested and requested != "Auto":
        return requested
    g = (hw.gpu_name or "").lower()
    if hw.cuda_available and any(tok in g for tok in (
        "rtx 30", "rtx 40", "rtx 50", "a100", "h100", "h200", "b100", "b200",
        "l40", "rtx a", "rtx 6000 ada", "rtx pro 6000", "rtx 5000 ada", "rtx 4000 ada",
    )):
        return "Mamad Attention"
    return "Default"


def build_plan(settings: GenerateSettings, check_assets_first: bool = False) -> tuple[MemoryPlan, AssetCheck, Hardware]:
    overrides = {k: v for k, v in settings.assets.items() if v}
    chk = check_assets(settings.model_root, **overrides)
    if check_assets_first and chk.missing:
        raise AssetsMissingError(chk)
    hw = detect_hardware(chk.model_root)
    if chk.paths.model is None:
        raise AssetsMissingError(chk)
    inv = load_inventory(chk.paths.model)
    req = PlanRequest(
        width=settings.width, height=settings.height, fps=settings.fps, seconds=settings.seconds,
        steps=settings.steps, prompt_tokens=settings.prompt_tokens,
        vram_cache_gb=settings.vram_cache_gb, ram_cache_gb=settings.ram_cache_gb,
        experts_per_batch=settings.experts_per_batch, token_chunk=settings.token_chunk,
        nvme_gibps=settings.nvme_gbps,
    )
    plan = plan_memory(inv, hw, req)
    return plan, chk, hw


def _prep_environment() -> None:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")


def _clean_tier_stats(ts: dict | None) -> dict:
    ts = ts or {}
    calls = {str(k): int(v) for k, v in (ts.get("calls") or {}).items()}
    nbytes = {str(k): int(v) for k, v in (ts.get("bytes") or {}).items()}
    return {
        "calls": calls,
        "bytes": nbytes,
        "cached_at_end": {
            "expert_layers_on_vram": int(ts.get("expert_layers_on_vram", 0)),
            "expert_layers_in_ram": int(ts.get("expert_layers_in_ram", 0)),
            "expert_vram_gib": round(int(ts.get("expert_vram_bytes", 0)) / GIB, 2),
            "expert_ram_gib": round(int(ts.get("expert_ram_bytes", 0)) / GIB, 2),
            "dense_layers_on_vram": int(ts.get("dense_layers_on_vram", 0)),
            "dense_vram_gib": round(int(ts.get("dense_vram_bytes", 0)) / GIB, 2),
            "dense_ram_gib": round(int(ts.get("dense_ram_bytes", 0)) / GIB, 2),
        },
    }


def tier_stats_lines(ts: dict, steps: int) -> list[str]:
    if not ts or not ts.get("calls"):
        return []
    calls, b = ts["calls"], ts["bytes"]
    c = ts.get("cached_at_end", {})
    lines = ["三级缓存运行统计（MoE 专家层访问）"]
    lines.append(
        f"  命中: 显存 {calls.get('vram_hit', 0)} 次 | 内存 {calls.get('ram_hit', 0)} 次"
        f" | NVMe 流式 {calls.get('nvme_stream', 0)} 次"
    )
    lines.append(
        f"  首次装入: 显存 {calls.get('vram_fill', 0)} 层 / {b.get('vram_fill', 0)/GIB:.2f} GiB"
        f" | 内存 {calls.get('ram_fill', 0)} 层 / {b.get('ram_fill', 0)/GIB:.2f} GiB"
    )
    if b.get("nvme_stream", 0):
        lines.append(
            f"  NVMe 冷层流式读取累计 {b.get('nvme_stream', 0)/GIB:.2f} GiB（{steps} 步，"
            f"约 {b.get('nvme_stream', 0)/GIB/max(1, steps):.2f} GiB/步）"
        )
    if c:
        lines.append(
            f"  稳定驻留: 显存专家 {c.get('expert_layers_on_vram', 0)} 层 ({c.get('expert_vram_gib', 0):.2f} GiB)"
            f" + 稠密 {c.get('dense_layers_on_vram', 0)} 层 ({c.get('dense_vram_gib', 0):.2f} GiB)"
            f" | 内存专家 {c.get('expert_layers_in_ram', 0)} 层 ({c.get('expert_ram_gib', 0):.2f} GiB)"
        )
    return lines


def build_reference_spec(pipe, references: list[dict[str, Any]]) -> dict | None:
    """Chain upstream ``build_reference_spec`` calls in the exact order given on the CLI."""
    spec: dict | None = None
    for entry in references:
        kind = entry.get("kind")
        if kind == "image":
            spec = pipe.build_reference_spec(prev_refs=spec, image_path=str(entry["path"]))
        elif kind == "video":
            spec = pipe.build_reference_spec(
                prev_refs=spec, video_path=str(entry["path"]),
                include_video_audio=bool(entry.get("include_audio", True)),
            )
        elif kind == "video_audio":
            spec = pipe.build_reference_spec(
                prev_refs=spec, video_path=str(entry["video"]), audio_path=str(entry["audio"]),
                include_video_audio=False,
            )
        elif kind == "audio":
            spec = pipe.build_reference_spec(prev_refs=spec, audio_path=str(entry["path"]))
        else:
            raise ValueError(f"未知参考素材类型: {kind!r}")
    return spec


def load_guide_audio_file(path: str | Path) -> dict[str, Any]:
    """Read a custom soundtrack guide as 44.1 kHz stereo float32 ``[1, 2, S]`` for upstream encode."""
    import numpy as np
    import soundfile as sf
    import torch

    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"参考音频不存在: {p}")
    try:
        data, sr = sf.read(str(p), always_2d=True, dtype="float32")
    except Exception as exc:
        raise RuntimeError(
            f"无法读取参考音频 {p.name}（soundfile 支持 wav/flac/ogg 等；"
            f"如是 mp3/m4a 请先转成 wav）: {exc}"
        ) from exc
    wav = np.ascontiguousarray(data.T)  # [C, S]
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if int(sr) != 44100:
        from scipy.signal import resample_poly

        g = math.gcd(44100, int(sr))
        wav = resample_poly(wav, 44100 // g, int(sr) // g, axis=-1).astype(np.float32)
        sr = 44100
    # Upstream trims to 31 s as well; keep the same bound here so the tensor is small before encoding.
    wav = np.ascontiguousarray(wav[:, : 44100 * 31]).astype(np.float32)
    return {"waveform": torch.from_numpy(wav).unsqueeze(0), "sample_rate": 44100}


def _reference_summary(ref_spec: dict | None, ref_latents: dict | None) -> dict[str, Any]:
    if not ref_spec:
        return {"count": 0, "groups": [], "images": 0, "videos": 0, "audios": 0}
    groups = ref_spec.get("groups", [])
    summary = {"count": len(groups), "groups": groups, "images": 0, "videos": 0, "audios": 0}
    if ref_latents is not None:
        summary["images"] = len(ref_latents.get("ref_images") or [])
        summary["videos"] = len(ref_latents.get("ref_videos") or [])
        summary["audios"] = len(ref_latents.get("ref_audios") or [])
    return summary


def generate(settings: GenerateSettings, *, print_fn=print) -> dict[str, Any]:
    """Run full generation (I2V / R2V / both, optional LoRA + guide audio). Returns a report."""

    t_all = time.time()
    if not settings.image and not settings.references:
        raise ValueError("至少需要 --image（首帧）或一个 R2V 参考素材（--ref-image / --ref-video / --ref-audio）")
    if settings.image:
        image_path = Path(settings.image).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"参考图不存在: {image_path}")
    else:
        image_path = None
    for entry in settings.references:
        for key in ("path", "video", "audio"):
            if key in entry:
                p = Path(entry[key]).expanduser()
                if not p.is_file():
                    raise FileNotFoundError(f"R2V 参考素材不存在: {p}")
    for lora in settings.loras:
        p = Path(lora["path"]).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"LoRA 文件不存在: {p}")
    if settings.guide_audio and not Path(settings.guide_audio).expanduser().is_file():
        raise FileNotFoundError(f"参考音频不存在: {settings.guide_audio}")

    plan, chk, hw = build_plan(settings, check_assets_first=True)
    assert chk.paths.model is not None
    paths = chk.paths
    out_path = Path(settings.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for line in plan.summary_lines():
        print_fn(line, flush=True)

    _prep_environment()
    from backend import pipeline as pipe

    code_dir = pipe.NATIVE_CONFIG.parent
    pipe.ensure_magi2_imports(code_dir)
    install_compat()
    audio_arg = as_audio_path(paths.ear_vae)

    attention = choose_attention_backend(hw, settings.attention_backend)
    modes = (["i2v"] if image_path is not None else []) + (["r2v"] if settings.references else [])
    extras = (["lora"] if settings.loras else []) + (["guide_audio"] if settings.guide_audio else [])
    print_fn(
        f"[magi2] 模式: {'+'.join(modes + extras)} | 注意力后端: {attention} | 采样器: {settings.sampler}"
        f" | 文本编码器: {paths.qwen.name}",
        flush=True,
    )

    # ---- 0. reference groups (needed by the text encoder and by the sampler) -----------
    t_refs = 0.0
    reference_spec = build_reference_spec(pipe, settings.references) if settings.references else None
    ref_latents: dict | None = None

    # ---- 1. prompt embedding (+ R2V reference images/videos inside the text encoder) ---
    t0 = time.time()
    cond = pipe.encode_text(
        paths.qwen, settings.prompt, code_dir, tokenizer_override=str(paths.qwen_tokenizer),
        reference_groups=(reference_spec["groups"] if reference_spec else None),
    )
    t_text = time.time() - t0

    # ---- 2. R2V reference latents (Wan2.2 VAE for images/videos, ear-VAE for audio) ------
    if reference_spec is not None:
        t0 = time.time()
        ref_latents = pipe.encode_references(
            reference_spec, vae_path=paths.wan_vae, audio_decoder_path=audio_arg, code_dir=code_dir,
            audio_stats_override=str(paths.audio_stats),
        )
        t_refs = time.time() - t0
        print_fn(
            f"[magi2] R2V 参考素材已编码: images={len(ref_latents['ref_images'])}, "
            f"videos={len(ref_latents['ref_videos'])}, audios={len(ref_latents['ref_audios'])} ({t_refs:.1f}s)",
            flush=True,
        )

    # ---- 3. first frame latent (optional, I2V) -----------------------------------------
    t_frame = 0.0
    first_frame = None
    if image_path is not None:
        t0 = time.time()
        from PIL import Image

        with Image.open(image_path) as im:
            image = im.convert("RGB")
            first_frame = pipe.encode_first_frame(paths.wan_vae, image, settings.width, settings.height, code_dir)
        t_frame = time.time() - t0
        print_fn(
            f"[magi2] 首帧已编码: {settings.width}x{settings.height} -> latent {tuple(first_frame.shape)} ({t_frame:.1f}s)",
            flush=True,
        )

    # ---- 4. custom guide audio (clean prefix, video follows the sound) -----------------
    t_guide = 0.0
    guide = None
    if settings.guide_audio:
        t0 = time.time()
        audio_input = load_guide_audio_file(settings.guide_audio)
        guide = pipe.encode_guide_audio(
            audio_input, audio_arg, code_dir, audio_stats_override=str(paths.audio_stats),
        )
        t_guide = time.time() - t0
        dur = float(guide["waveform"].shape[-1]) / float(guide["sample_rate"])
        print_fn(
            f"[magi2] 参考音频已编码: {dur:.2f}s, {guide['latents'].shape[0]} 个 latent ({t_guide:.1f}s; "
            "前缀保持原声，视频动作跟随该声音)",
            flush=True,
        )

    if settings.loras:
        for i, lora in enumerate(settings.loras, 1):
            print_fn(
                f"[magi2] LoRA {i}: {Path(lora['path']).name} | strength={lora['strength']} | "
                f"skip_layers={lora['skip_layers']} | steps={lora['first_step']}..{lora['last_step'] or 'end'}",
                flush=True,
            )

    # ---- 5. denoising (with project-side OOM retry; upstream code untouched) -----------
    t0 = time.time()
    runtime_plan: dict[str, Any] = {}

    def _plan_cb(d: dict) -> None:
        runtime_plan.clear()
        runtime_plan.update(d)
        print_fn(
            f"[magi2] 运行时确认内存参数: vram_cache={d.get('vram_cache_gb')} GiB, "
            f"ram_cache={d.get('ram_cache_gb')} GiB, experts_per_batch={d.get('experts_per_batch')}, "
            f"token_chunk={d.get('token_chunk')}",
            flush=True,
        )

    import torch

    vram_try = float(plan.vram_cache_gb)
    epb_try = int(plan.experts_per_batch)
    chunk_try = int(plan.token_chunk)
    samples = None
    attempts = 0
    for attempt in range(3):
        attempts = attempt + 1
        swap = pipe.SwapConfig(
            vram_preset="Manual", experts_per_batch=epb_try, token_chunk=chunk_try,
            prefetch=bool(settings.prefetch), fast_grouped_mm=bool(settings.use_triton),
            ram_cache_gb=float(plan.ram_cache_gb), vram_cache_gb=vram_try,
            direct_io=bool(settings.direct_io), keep_in_ram=False,
        )
        bundle = {
            "model_path": paths.model, "code_dir": code_dir, "swap": swap,
            "loras": list(settings.loras) if settings.loras else None,
        }
        try:
            samples = pipe.sample_latents(
                bundle, {"text": cond["text"]}, settings.width, settings.height, settings.seconds, settings.fps,
                settings.steps, settings.top_k, settings.seed,
                first_frame=first_frame, ref_latents=ref_latents, guide_audio=guide,
                cache_mode=settings.cache_mode, batch_size=1,
                sampler_name=settings.sampler, scheduler="magi2_shifted",
                video_shift=settings.video_shift, audio_shift=settings.audio_shift,
                attention_backend=attention, plan_cb=_plan_cb,
            )
            break
        except torch.cuda.OutOfMemoryError as exc:
            if attempt >= 2:
                raise
            print_fn(
                f"[magi2] 显存不足（{str(exc).splitlines()[0]}）；释放缓存后重试："
                f"vram_cache {vram_try:.2f}->{vram_try * 0.5:.2f} GiB, "
                f"experts_per_batch {epb_try}->{max(16, epb_try // 2)}",
                flush=True,
            )
            vram_try = max(0.0, vram_try * 0.5)
            epb_try = max(16, epb_try // 2)
            chunk_try = max(512, chunk_try // 2)
            gc.collect()
            torch.cuda.empty_cache()
    assert samples is not None
    t_denoise = time.time() - t0
    tier_stats = _clean_tier_stats(last_tier_stats() or samples.get("tier_stats"))
    # Grab the denoising peak now: decode_samples resets CUDA peak stats for its own stage.
    peak_vram = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    # ---- 6. decode + mux ---------------------------------------------------------------
    t0 = time.time()
    tile = int(settings.tile_size) if int(settings.tile_size) >= 0 else int(plan.tile_size)
    images, audio, out_fps = pipe.decode_samples(
        samples, paths.turbo_vae, audio_arg, tile_size=tile,
        audio_stats_override=str(paths.audio_stats), clip_index=0,
    )
    t_decode = time.time() - t0
    t0 = time.time()
    wave = audio["waveform"][0]  # [2, S]
    save_mp4(
        images, wave, int(audio["sample_rate"]), float(out_fps), out_path,
        crf=settings.crf, audio_bitrate=settings.audio_bitrate,
    )
    t_mux = time.time() - t0

    peak_decode = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    report: dict[str, Any] = {
        "ok": True,
        "output": str(out_path),
        "modes": modes + extras,
        "image": str(image_path) if image_path is not None else None,
        "prompt": settings.prompt,
        "references": _reference_summary(reference_spec, ref_latents),
        "loras": list(settings.loras),
        "guide_audio": str(Path(settings.guide_audio).expanduser().resolve()) if settings.guide_audio else None,
        "width": settings.width,
        "height": settings.height,
        "fps": float(settings.fps),
        "seconds": float(settings.seconds),
        "steps": int(settings.steps),
        "seed": int(settings.seed),
        "sampler": settings.sampler,
        "attention_backend": attention,
        "cache_mode": settings.cache_mode,
        "frames": int(images.shape[0]),
        "audio_samples": int(wave.shape[-1]),
        "audio_sample_rate": int(audio["sample_rate"]),
        "sampling_attempts": attempts,
        "timings_sec": {
            "text_encode": round(t_text, 2),
            "references_encode": round(t_refs, 2),
            "first_frame": round(t_frame, 2),
            "guide_audio_encode": round(t_guide, 2),
            "denoise": round(t_denoise, 2),
            "decode": round(t_decode, 2),
            "mux": round(t_mux, 2),
            "total": round(time.time() - t_all, 2),
        },
        "peak_vram_gib": round(peak_vram, 2),
        "peak_decode_vram_gib": round(peak_decode, 2),
        "assets": paths.as_dict(),
        "plan": plan.to_dict(),
        "runtime_plan": runtime_plan,
        "tier_stats": tier_stats,
        "triton_available": _triton_available(),
        "upstream_backend_modified": False,
    }
    for line in tier_stats_lines(tier_stats, settings.steps):
        print_fn(line, flush=True)
    print_fn(
        f"[magi2] 完成: {out_path} | {images.shape[0]} 帧 | {wave.shape[-1] / audio['sample_rate']:.2f}s 音频"
        f" | 去噪 {t_denoise:.1f}s | 解码 {t_decode:.1f}s | 总耗时 {report['timings_sec']['total']:.1f}s",
        flush=True,
    )
    if settings.report_json:
        rp = Path(settings.report_json).expanduser().resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print_fn(f"[magi2] 运行报告: {rp}", flush=True)
    return report


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


def check_environment() -> dict[str, Any]:
    """Dependency versions relevant to the standalone runtime."""

    info: dict[str, Any] = {}
    for mod in ("torch", "triton", "comfy_kitchen", "transformers", "safetensors", "diffusers",
                "einops", "soundfile", "imageio_ffmpeg", "numpy", "PIL", "psutil"):
        try:
            m = __import__(mod)
            info[mod] = str(getattr(m, "__version__", "ok"))
        except Exception as exc:
            info[mod] = f"MISSING ({type(exc).__name__}: {exc})"
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["torch_cuda"] = torch.version.cuda
        if info["cuda_available"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cudnn"] = torch.backends.cudnn.version()
    except Exception as exc:
        info["cuda_available"] = False
        info["torch_error"] = str(exc)
    return info


######################################################################################
# Command line interface (check / plan / generate)
######################################################################################

ASPECT_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")
PRESET_NAMES = ("352p", "540p", "720p")


class _RefAction(argparse.Action):
    """Append a typed R2V reference entry, preserving command-line order across ref flags."""

    def __init__(self, option_strings, dest, kind="image", **kwargs):
        self.kind = kind
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        entries = getattr(namespace, "references", None)
        if entries is None:
            entries = []
            setattr(namespace, "references", entries)
        if self.kind == "video_audio":
            entries.append({"kind": "video_audio", "video": str(values[0]), "audio": str(values[1])})
        elif self.kind == "video":
            entries.append({"kind": "video", "path": str(values), "include_audio": True})
        else:
            entries.append({"kind": self.kind, "path": str(values)})


def _valid_skip_layers(text: str) -> bool:
    t = str(text).strip().lower()
    if t in ("", "auto", "none"):
        return True
    for part in t.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            return False
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if not (0 <= lo <= hi <= 39):
            return False
    return True


def _resolve_lora_path(value: str, model_root: str | Path | None = None) -> Path | None:
    """An existing path, or a file name looked up under the model root (and its loras/ folder)."""
    p = Path(value).expanduser()
    if p.is_file():
        return p.resolve()
    if not p.is_absolute() and model_root:
        root = Path(model_root).expanduser()
        for cand in (root / value, root / "loras" / value, root.parent / value):
            if cand.is_file():
                return cand.resolve()
    return None


def parse_lora_specs(raw: list[list[str]] | None, model_root: str | Path | None = None) -> list[dict]:
    """``--lora PATH [STRENGTH [SKIP_LAYERS [FIRST_STEP [LAST_STEP]]]]`` -> upstream LoRA specs.

    ``PATH`` may be a full path or a file name inside the model directory (e.g. a LoRA placed
    next to the base weights, or under ``loras/``).
    """
    out: list[dict] = []
    for i, vals in enumerate(raw or [], 1):
        if not 1 <= len(vals) <= 5:
            raise ValueError(
                f"第 {i} 个 --lora 需要 1..5 个值：PATH [STRENGTH [SKIP_LAYERS [FIRST_STEP [LAST_STEP]]]]"
            )
        path = _resolve_lora_path(vals[0], model_root)
        if path is None:
            extra = f"（也不在模型目录 {model_root} 或其 loras/ 下）" if model_root else ""
            raise ValueError(f"第 {i} 个 LoRA 文件不存在: {vals[0]}{extra}")
        try:
            strength = float(vals[1]) if len(vals) > 1 else 1.0
            skip_layers = str(vals[2]) if len(vals) > 2 else "auto"
            first_step = int(vals[3]) if len(vals) > 3 else 1
            last_step = int(vals[4]) if len(vals) > 4 else 0
        except ValueError as exc:
            raise ValueError(f"第 {i} 个 --lora 参数无法解析: {exc}") from None
        if not math.isfinite(strength):
            raise ValueError(f"第 {i} 个 --lora 的 STRENGTH 必须是有限数值")
        if not _valid_skip_layers(skip_layers):
            raise ValueError(
                f"第 {i} 个 --lora 的 SKIP_LAYERS 非法: {skip_layers!r}（用 auto / none / 0,1,38-39）"
            )
        if not (1 <= first_step <= 64) or not (0 <= last_step <= 64):
            raise ValueError(f"第 {i} 个 --lora 的步数超出范围（FIRST_STEP 1..64，LAST_STEP 0..64）")
        if last_step and last_step < first_step:
            raise ValueError(f"第 {i} 个 --lora 的 LAST_STEP 不能小于 FIRST_STEP")
        out.append({
            "path": str(path), "strength": strength, "skip_layers": skip_layers,
            "first_step": first_step, "last_step": last_step,
        })
    return out


def _add_asset_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("模型文件（默认在 models/magi-2 下自动查找）")
    g.add_argument("--model-root", default=None, help="权重根目录，默认 <项目>/models/magi-2（或环境变量 MAGI2_MODEL_ROOT）")
    g.add_argument("--model", default=None, help="主扩散模型：magi2_qtip_2bit.safetensors 或分片目录")
    g.add_argument("--qwen", default=None, help="Qwen3.5-27B 量化文本编码器 safetensors")
    g.add_argument("--qwen-tokenizer", default=None, help="Qwen3.5-27B 分词器/config 目录（config.json + tokenizer.json 等）")
    g.add_argument("--turbo-vae", default=None, help="TurboVAED 目录（config.json + model.safetensors）")
    g.add_argument("--vae", default=None, help="Wan2.2 VAE（wan2.2_vae.safetensors 或 Wan2.2_VAE.pth），用于首帧编码")
    g.add_argument("--audio-decoder", default=None, help="εar-VAE 权重 ear_vae_44k.pyt 或其所在目录")
    g.add_argument("--audio-stats", default=None, help="audio_latent_stats.safetensors")


def _add_spec_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("生成规格")
    g.add_argument("--preset", default="540p", choices=PRESET_NAMES, help="分辨率档位（默认 540p）")
    g.add_argument("--aspect-ratio", default="16:9", choices=ASPECT_RATIOS, help="画幅（默认 16:9）")
    g.add_argument("--width", type=int, default=0, help="自定义宽度（16 的倍数；与 --height 同时给出时覆盖 preset）")
    g.add_argument("--height", type=int, default=0, help="自定义高度（16 的倍数）")
    g.add_argument("--fps", type=float, default=12.5, choices=(12.5, 25.0), help="帧率（12.5 或 25，默认 12.5）")
    g.add_argument("--seconds", type=float, default=5.0, help="时长秒数（默认 5.0）")
    g.add_argument("--steps", type=int, default=8, help="去噪步数（默认 8；4 步容易重影，不推荐）")
    g.add_argument("--top-k", type=int, default=8, help="MoE 每 token 激活专家数（默认 8）")
    g.add_argument("--sampler", default="unipc2_bh2_logsnr", choices=SAMPLERS, help="采样器（默认 unipc2_bh2_logsnr）")
    g.add_argument("--attention-backend", default="Auto", choices=ATTENTION_BACKENDS, help="注意力后端（默认 Auto：RTX 30/40/50 等用 Mamad，否则 Default）")
    g.add_argument("--cache-mode", default="Off (Exact)", choices=CACHE_MODES, help="步间缓存（默认 Exact；Fast/Turbo 会牺牲部分运动细节换速度）")
    g.add_argument("--video-shift", type=float, default=7.0, help="视频 shift（默认 7.0）")
    g.add_argument("--audio-shift", type=float, default=3.0, help="音频 shift（默认 3.0）")
    g.add_argument("--prompt-tokens", type=int, default=96, help="仅用于内存规划：估算提示词 token 数（默认 96）")


def _add_interactive_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("R2V 多参考素材 / 自定义参考音频 / LoRA（均可选，按命令行出现顺序生效）")
    g.add_argument("--ref-image", dest="references", action=_RefAction, kind="image", metavar="PATH",
                   default=argparse.SUPPRESS, help="R2V 参考图，可重复（最多 50 张；槽位 ref_N / figure_N 按出现顺序）")
    g.add_argument("--ref-video", dest="references", action=_RefAction, kind="video", metavar="PATH",
                   default=argparse.SUPPRESS, help="R2V 参考视频（2-30 秒，最多 10 段）；默认同时使用其自带音轨（静音则忽略）")
    g.add_argument("--ref-video-audio", dest="references", action=_RefAction, kind="video_audio",
                   nargs=2, metavar=("VIDEO", "AUDIO"), default=argparse.SUPPRESS,
                   help="R2V 参考视频并显式配对另一条参考音频文件")
    g.add_argument("--ref-audio", dest="references", action=_RefAction, kind="audio", metavar="PATH",
                   default=argparse.SUPPRESS, help="R2V 独立参考音频（2-30 秒，最多 10 段；槽位 audio_N）")
    g.add_argument("--no-ref-video-audio", action="store_true",
                   help="--ref-video 不自动带入视频自带音轨")
    g.add_argument("--guide-audio", metavar="PATH", default=None,
                   help="自定义参考音频/配乐：前缀保持原声、生成画面跟随该声音（wav/flac/ogg，自动重采样 44.1k 立体声，≤31s）")
    g.add_argument("--lora", dest="loras_raw", nargs="+", action="append", metavar="ARG", default=None,
                   help="加载并叠加 LoRA：PATH [STRENGTH=1.0 [SKIP_LAYERS=auto [FIRST_STEP=1 [LAST_STEP=0]]]]；"
                        "PATH 可写全路径或模型目录内文件名（如 magi2_dmd2_v3_4-6step_WIP_g0042.safetensors）；"
                        "可重复多次，例如 --lora a.safetensors 0.8 auto 1 0")


def _add_memory_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("三级内存 / 性能")
    g.add_argument("--vram-gb", type=float, default=None, help="显存权重缓存预算 GiB（默认自动：可用显存 - 激活工作集 - 1.5）")
    g.add_argument("--ram-gb", type=float, default=None, help="内存权重缓存预算 GiB（默认自动：可用内存 - max(20, 22%%总内存)）")
    g.add_argument("--experts-per-batch", type=int, default=None, help="每批计算的专家数（默认按可用显存自动）")
    g.add_argument("--token-chunk", type=int, default=None, help="token 分块（默认按可用显存自动）")
    g.add_argument("--tile-size", type=int, default=-1, help="TurboVAED 解码空间分块像素（-1 自动，0 不分块）")
    g.add_argument("--nvme-gbps", type=float, default=6.0, help="仅用于规划估算的 NVMe 顺序带宽 GiB/s（默认 6.0，不是实测值）")
    g.add_argument("--no-prefetch", action="store_true", help="关闭 NVMe/内存预取（调试用，更慢）")
    g.add_argument("--no-triton", action="store_true", help="关闭 Triton 分组 GEMM（调试用，更慢）")
    g.add_argument("--no-direct-io", action="store_true", help="关闭 O_DIRECT/无缓冲直读（调试用）")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python cli_alisson.py",
        description="MAGI-2 独立图生视频 / R2V 多参考素材 CLI（不依赖 ComfyUI；显存 / 内存 / NVMe 三级权重分层）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python cli_alisson.py check\n"
            "  python cli_alisson.py plan --preset 540p --seconds 5 --steps 8\n"
            "  python cli_alisson.py generate --image ref.png --prompt \"...\" --output out.mp4\n"
            "  python cli_alisson.py generate --ref-image a.png --ref-image b.png --prompt \"ref_1 meets ref_2 ...\" --preset 352p --output r2v.mp4\n"
            "  python cli_alisson.py generate --image ref.png --prompt \"...\" --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 1.0 auto 1 0 --output out.mp4\n"
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", aliases=["i2v"], help="生成带立体声的视频：I2V 首帧 / R2V 多参考素材 / LoRA / 自定义参考音频")
    _add_asset_args(gen)
    _add_spec_args(gen)
    _add_memory_args(gen)
    gi = gen.add_argument_group("输入输出")
    gi.add_argument("--image", default=None, help="首帧参考图路径（I2V，可选；与 R2V 参考素材可同时使用）")
    gi.add_argument("--prompt", default=None, help="提示词；也可用 --prompt-file")
    gi.add_argument("--prompt-file", default=None, help="提示词文本文件（UTF-8）")
    gi.add_argument("--output", required=True, help="输出 MP4 路径")
    gi.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    gi.add_argument("--crf", type=int, default=18, help="H.264 CRF（默认 18）")
    gi.add_argument("--audio-bitrate", default="192k", help="AAC 音频码率（默认 192k）")
    gi.add_argument("--report-json", default=None, help="把内存规划/耗时/三级缓存统计写成 JSON")
    _add_interactive_args(gen)

    plan = sub.add_parser("plan", help="只做三级内存规划和缺失文件检查，不加载权重")
    _add_asset_args(plan)
    _add_spec_args(plan)
    _add_memory_args(plan)
    plan.add_argument("--json", action="store_true", help="输出 JSON")

    chk = sub.add_parser("check", help="检查运行环境、权重完整性和缺失文件清单")
    _add_asset_args(chk)
    chk.add_argument("--json", action="store_true", help="输出 JSON")
    chk.add_argument("--write-manifest", default=None, help="把缺失文件清单写入指定 JSON 路径（如 missing_assets.json）")
    return p


def _asset_overrides(args: argparse.Namespace) -> dict[str, str | None]:
    return {
        "model": getattr(args, "model", None),
        "qwen": getattr(args, "qwen", None),
        "qwen_tokenizer": getattr(args, "qwen_tokenizer", None),
        "turbo_vae": getattr(args, "turbo_vae", None),
        "wan_vae": getattr(args, "vae", None),
        "ear_vae": getattr(args, "audio_decoder", None),
        "audio_stats": getattr(args, "audio_stats", None),
    }


def _print_missing(check, stream=sys.stderr) -> None:
    if not check.missing:
        return
    print("缺少以下模型文件（不会自动下载）：", file=stream)
    for item in check.missing:
        print(f"  - [{item.id}] {item.title}", file=stream)
        for f in item.files:
            url = f"{item.endpoint_example}/{item.repo}/resolve/main/{f}"
            print(f"      目标: {Path(item.target_dir) / f}", file=stream)
            print(f"      下载: {url}", file=stream)
    print("完成后重新运行；或运行 ./python/python.exe tools/download_missing.py（从国内镜像 hf-mirror.com 下载）。", file=stream)


def cmd_check(args: argparse.Namespace) -> int:
    chk = check_assets(args.model_root, **_asset_overrides(args))
    env = check_environment()
    hw = detect_hardware(chk.model_root)
    manifest = manifest_dict(chk)
    if args.write_manifest:
        p = Path(args.write_manifest).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload = {"assets": manifest, "environment": env, "hardware": hw.to_dict()}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("运行环境")
        for k in ("torch", "torch_cuda", "cuda_available", "gpu", "cudnn", "triton", "comfy_kitchen",
                  "transformers", "safetensors", "diffusers", "einops", "soundfile", "imageio_ffmpeg"):
            if k in env:
                print(f"  {k:16s} {env[k]}")
        print("硬件")
        print(f"  GPU: {hw.gpu_name or '未检测到 CUDA GPU'} | 显存 {hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB 可用")
        print(f"  内存: {hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB 可用 | 模型盘剩余 {hw.disk_free_gb:.1f} GiB")
        print(f"模型目录: {chk.model_root}")
        labels = {
            "model": "主模型 magi2_qtip_2bit", "qwen": "Qwen3.5-27B 文本编码器",
            "qwen_tokenizer": "Qwen3.5-27B 分词器/config", "turbo_vae": "TurboVAED 视频解码器",
            "wan_vae": "Wan2.2 VAE（首帧编码）", "ear_vae": "εar-VAE 44.1k 音频解码器",
            "audio_stats": "音频 latent 统计量",
        }
        for k, v in chk.paths.as_dict().items():
            print(f"  [{'OK' if v else 'MISSING':>7}] {labels.get(k, k)}: {v or '-'}")
        if getattr(chk, "loras", None):
            print(f"  [ {'可选':>5}] LoRA（--lora 可直接写文件名）: " + ", ".join(p.name for p in chk.loras))
        if chk.missing:
            print()
            _print_missing(chk, sys.stdout)
            total = sum(m.approx_bytes for m in chk.missing)
            print(f"\n共缺 {len(chk.missing)} 项，约 {total / 1e6:.1f} MB（{total / GIB:.2f} GiB）。")
            print("状态: 尚不能生成；补齐后重新运行 check。")
        else:
            print("\n状态: 全部就绪，可以运行 generate。")
        if args.write_manifest:
            print(f"缺失清单已写入: {Path(args.write_manifest).resolve()}")
    return 0 if chk.ok else 1


def cmd_plan(args: argparse.Namespace) -> int:
    try:
        width, height = resolve_dimensions(args.preset, args.aspect_ratio, args.width, args.height)
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2
    s = GenerateSettings(
        image="", prompt="", output="", width=width, height=height, fps=args.fps, seconds=args.seconds,
        steps=args.steps, top_k=args.top_k, sampler=args.sampler, attention_backend=args.attention_backend,
        cache_mode=args.cache_mode, video_shift=args.video_shift, audio_shift=args.audio_shift,
        tile_size=args.tile_size, use_triton=not args.no_triton, prefetch=not args.no_prefetch,
        direct_io=not args.no_direct_io, vram_cache_gb=args.vram_gb, ram_cache_gb=args.ram_gb,
        experts_per_batch=args.experts_per_batch, token_chunk=args.token_chunk,
        prompt_tokens=args.prompt_tokens, nvme_gbps=args.nvme_gbps, model_root=args.model_root,
        assets=_asset_overrides(args),
    )
    try:
        plan, chk, hw = build_plan(s, check_assets_first=False)
    except AssetsMissingError as exc:
        print("无法规划：找不到主模型文件。", file=sys.stderr)
        _print_missing(exc.check)
        return 2
    if args.json:
        payload = {
            "plan": plan.to_dict(),
            "assets": manifest_dict(chk),
            "runtime_hint": {
                "vram_preset": "Manual", "vram_cache_gb": plan.vram_cache_gb,
                "ram_cache_gb": plan.ram_cache_gb, "experts_per_batch": plan.experts_per_batch,
                "token_chunk": plan.token_chunk, "tile_size": plan.tile_size,
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for line in plan.summary_lines():
            print(line)
        if chk.missing:
            print("\n注意：以上规划只依赖主模型；实际 generate 前还需要补齐:")
            for item in chk.missing:
                print(f"  - [{item.id}] {item.title} -> {Path(item.target_dir)}")
            print("  运行 python cli_alisson.py check 查看完整下载清单。")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    try:
        width, height = resolve_dimensions(args.preset, args.aspect_ratio, args.width, args.height)
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2
    if args.prompt and args.prompt_file:
        print("参数错误: --prompt 与 --prompt-file 只能给一个", file=sys.stderr)
        return 2
    if args.prompt_file:
        try:
            prompt = Path(args.prompt_file).expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            print(f"读取提示词文件失败: {exc}", file=sys.stderr)
            return 2
    else:
        prompt = (args.prompt or "").strip()
    if not prompt:
        print("参数错误: 需要非空 --prompt 或 --prompt-file", file=sys.stderr)
        return 2
    if args.steps < 1 or args.steps > 100:
        print("参数错误: --steps 需在 1..100", file=sys.stderr)
        return 2
    if args.seconds <= 0 or args.seconds > 30:
        print("参数错误: --seconds 需在 (0, 30]，本开源权重按最长 30s 使用", file=sys.stderr)
        return 2

    references = [dict(e) for e in getattr(args, "references", [])]
    if getattr(args, "no_ref_video_audio", False):
        for entry in references:
            if entry.get("kind") == "video":
                entry["include_audio"] = False
    if not args.image and not references:
        print("参数错误: 需要 --image（首帧 I2V）或至少一个 R2V 参考素材（--ref-image/--ref-video/--ref-audio）",
              file=sys.stderr)
        return 2
    if args.image and not Path(args.image).expanduser().is_file():
        print(f"文件错误: 首帧参考图不存在: {args.image}", file=sys.stderr)
        return 2
    for entry in references:
        for key in ("path", "video", "audio"):
            if key in entry and not Path(entry[key]).expanduser().is_file():
                print(f"文件错误: R2V 参考素材不存在: {entry[key]}", file=sys.stderr)
                return 2
    if args.guide_audio and not Path(args.guide_audio).expanduser().is_file():
        print(f"文件错误: 参考音频不存在: {args.guide_audio}", file=sys.stderr)
        return 2
    lora_root = Path(args.model_root).expanduser() if args.model_root else default_model_root()
    try:
        loras = parse_lora_specs(getattr(args, "loras_raw", None), model_root=lora_root)
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2

    s = GenerateSettings(
        image=args.image, prompt=prompt, output=args.output, width=width, height=height,
        fps=args.fps, seconds=args.seconds, steps=args.steps, top_k=args.top_k, seed=args.seed,
        sampler=args.sampler, attention_backend=args.attention_backend, cache_mode=args.cache_mode,
        video_shift=args.video_shift, audio_shift=args.audio_shift, tile_size=args.tile_size,
        use_triton=not args.no_triton, prefetch=not args.no_prefetch, direct_io=not args.no_direct_io,
        vram_cache_gb=args.vram_gb, ram_cache_gb=args.ram_gb, experts_per_batch=args.experts_per_batch,
        token_chunk=args.token_chunk, crf=args.crf, audio_bitrate=args.audio_bitrate,
        prompt_tokens=args.prompt_tokens, nvme_gbps=args.nvme_gbps, model_root=args.model_root,
        assets=_asset_overrides(args), report_json=args.report_json,
        references=references, loras=loras, guide_audio=args.guide_audio,
    )
    try:
        generate(s)
    except AssetsMissingError as exc:
        print("缺少模型文件，无法生成：", file=sys.stderr)
        _print_missing(exc.check)
        return 2
    except FileNotFoundError as exc:
        print(f"文件错误: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"参数/素材错误: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"运行失败: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check":
        return cmd_check(args)
    if args.command == "plan":
        return cmd_plan(args)
    if args.command in ("generate", "i2v"):
        return cmd_generate(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
