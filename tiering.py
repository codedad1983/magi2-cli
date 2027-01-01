"""Strata/Basalt-style three-tier weight planner for MAGI-2 on one machine.

The 137 GB QTIP checkpoint is split into three physical tiers:

* **VRAM (hot)** – dense / adapter weights and as many complete MoE layers as fit next to the
  activation working set.  Every token of every step reads these at GPU bandwidth.
* **RAM (warm)** – complete MoE layers pinned in host memory, copied over PCIe when their turn comes.
* **NVMe (cold)** – the remaining layers, streamed straight from the safetensors file (O_DIRECT /
  unbuffered reads with prefetch) on every step.

The planner mirrors the placement order of the streaming runtime so ``plan`` is a faithful preview
of what ``generate`` will do.  No torch import happens at module import time.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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
