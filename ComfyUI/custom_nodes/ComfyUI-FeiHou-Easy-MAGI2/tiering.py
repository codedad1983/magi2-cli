"""Strata / Basalt 式的三级内存规划：显存 → 内存 → NVMe。

思路借自 Strata / Basalt（启动时量好硬件、先放满快的一级、其余从下一级流式读），
但放置单位不同：大语言模型每个词只用少量专家，适合缓存“热专家”；视频一次要算
几万个 token，几乎每一步都会用到全部专家，而且每步都按 0→39 层顺序走一遍。
这种循环访问用“最近使用”缓存会一直换入换出，固定放置才是最优的，所以这里按层固定分配。
"""

from __future__ import annotations

import ctypes
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .engine import checkpoint
from .engine.disk import model_files

GIB = 1024**3
LAYERS = 40
MODE_AUTO, MODE_NO_RAM, MODE_STREAM = "自动分层（推荐）", "省内存（不缓存到内存）", "最省（全部从硬盘读）"
MODES = [MODE_AUTO, MODE_NO_RAM, MODE_STREAM]



# --------------------------------------------------------------------------- 模型


@dataclass
class ModelLayout:
    """每层的字节数（一层是放置的最小单位）。"""

    layers: list[int]
    shared: int  # 首尾的输入输出层，始终在显存
    total: int
    nominal: bool = False  # True：模型还没下载，用 2bit 版的真实层大小代替
    label: str = ""  # 权重格式


def nominal_layout() -> ModelLayout:
    """2bit 版的层大小（读自公开文件的文件头），模型没下载时用来预估。"""
    layers = [int((0.671 if i in (0, 1, 38, 39) else 3.463) * GIB) for i in range(LAYERS)]
    return ModelLayout(layers, 137_269_957_616 - sum(layers), 137_269_957_616, nominal=True)


_layout_cache: dict[tuple, ModelLayout] = {}


def read_layout(source) -> ModelLayout:
    """只读文件头算出每层大小，顺便核对格式和配套文件，不读权重。"""
    model = checkpoint.as_model(source)
    key = model.stamp
    if key not in _layout_cache:
        groups, shared = checkpoint.read(model, LAYERS)
        layers, rest = [sum(e.size for e in g.entries.values()) for g in groups], sum(e.size for e in shared.entries.values())
        _layout_cache.clear()
        _layout_cache[key] = ModelLayout(layers, rest, sum(layers) + rest, label=checkpoint.label(groups))
    return _layout_cache[key]


# --------------------------------------------------------------------------- 硬件


@dataclass
class Hardware:
    vram_free: int = 0
    vram_total: int = 0
    ram_free: int = 0
    ram_total: int = 0
    gpu: str = ""


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong)
        for n in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_ext")
    ]


def container_ram(root: Path = Path("/sys/fs/cgroup")) -> tuple[int, int] | None:
    """容器自己的内存 (可用, 上限)；没有上限时返回 None。云主机上 psutil 看到的是整台宿主机，照它分配会被系统杀掉。"""
    for limit, used, stat, cache in (("memory.max", "memory.current", "memory.stat", "inactive_file"),
                                     ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes",
                                      "memory/memory.stat", "total_inactive_file")):
        try:
            top, now = int((root / limit).read_text()), int((root / used).read_text())
            stats = dict(line.split() for line in (root / stat).read_text().splitlines())
        except (OSError, ValueError):  # 没有这个文件，或者写着 max（不限）
            continue
        if top < 1 << 60:  # v1 用一个极大的数表示不限
            return max(0, top - now + int(stats.get(cache, 0))), top  # 文件缓存随时能回收，不算占用
    return None


def host_ram(meminfo: Path = Path("/proc/meminfo")) -> tuple[int, int]:
    """整机内存 (可用, 总量)。直接读系统文件：有的云平台改写了 psutil，把文件缓存也算成占用，读过大文件后可用会变成 0。"""
    try:
        rows = dict(line.split(":", 1) for line in meminfo.read_text().splitlines() if ":" in line)
        return tuple(int(rows[key].split()[0]) * 1024 for key in ("MemAvailable", "MemTotal"))
    except (OSError, KeyError, ValueError, IndexError):  # 不是 Linux
        import psutil

        memory = psutil.virtual_memory()
        return int(memory.available), int(memory.total)


def ram_status() -> tuple[int, int]:
    """(可用, 总量)。Windows 上还受“提交上限”（物理内存 + 页面文件）限制，取两者较小值。"""
    if os.name == "nt":
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(min(status.avail_phys, status.avail_page)), int(status.total_phys)
    free, total = host_ram()
    if inside := container_ram():
        free, total = min(free, inside[0]), min(total, inside[1])
    return free, total


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def driver_vram_free(uuid: str) -> int | None:
    """向 NVIDIA 驱动查询整张卡真正空闲的显存；查不到返回 None。

    Windows 上 torch.cuda.mem_get_info 看不到其他程序占的显存，会把被占用的也算成空闲。
    """
    try:
        nvml = ctypes.WinDLL("nvml.dll") if os.name == "nt" else ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2():
            return None
    except (OSError, AttributeError):
        return None
    try:
        handle, memory = ctypes.c_void_p(), _NvmlMemory()
        name = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
        if nvml.nvmlDeviceGetHandleByUUID(name.encode(), ctypes.byref(handle)):
            return None
        return None if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) else int(memory.free)
    finally:
        nvml.nvmlShutdown()


def spins(path: Path) -> bool | None:
    """这个路径在不在机械硬盘上；查不到返回 None。"""
    try:
        if os.name == "nt":
            return _windows_seek_penalty(Path(path).resolve().drive)
        device = os.stat(path).st_dev
        node = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}").resolve()
        for folder in (node, node.parent):
            flag = folder / "queue" / "rotational"
            if flag.is_file():
                return flag.read_text().strip() == "1"
    except Exception:
        pass
    return None


def _kernel32():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p,
                                   ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.DeviceIoControl.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                                       ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p]
    kernel.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p]
    kernel.SetFilePointerEx.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_ulong]
    return kernel


_INVALID_HANDLE = ctypes.c_void_p(-1).value


def _windows_seek_penalty(drive: str) -> bool | None:
    if not re.fullmatch(r"[A-Za-z]:", drive or ""):
        return None
    kernel = _kernel32()
    handle = kernel.CreateFileW(rf"\\.\{drive}", 0, 3, None, 3, 0, None)
    if handle in (None, _INVALID_HANDLE):
        return None
    try:
        query = (ctypes.c_ulong * 3)(7, 0, 0)  # StorageDeviceSeekPenaltyProperty
        reply = (ctypes.c_ubyte * 12)()
        count = ctypes.c_ulong()
        ok = kernel.DeviceIoControl(handle, 0x2D1400, query, 12, reply, 12, ctypes.byref(count), None)
        return bool(reply[8]) if ok and count.value >= 9 else None
    finally:
        kernel.CloseHandle(handle)


# --------------------------------------------------------------------------- 测速

_speed: dict[str, float] = {}
_speed_lock = threading.Lock()
_BLOCK = 16 * 1024 * 1024


def _read_uncached(path: Path, offsets: list[int]) -> int:
    """绕开系统文件缓存读若干块，返回读到的字节数。"""
    done = 0
    if os.name != "nt":
        with open(path, "rb", buffering=0) as handle:
            for offset in offsets:
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(handle.fileno(), offset, _BLOCK, os.POSIX_FADV_DONTNEED)
                handle.seek(offset)
                done += len(handle.read(_BLOCK))
        return done
    kernel = _kernel32()
    handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)  # NO_BUFFERING
    if handle in (None, _INVALID_HANDLE):
        raise ctypes.WinError(ctypes.get_last_error())
    raw = ctypes.create_string_buffer(_BLOCK + 4096)
    start = ctypes.addressof(raw)
    aligned = ctypes.c_void_p(start + (-start) % 4096)
    count = ctypes.c_ulong()
    try:
        for offset in offsets:
            if not kernel.SetFilePointerEx(handle, offset, None, 0):
                raise ctypes.WinError(ctypes.get_last_error())
            if not kernel.ReadFile(handle, aligned, _BLOCK, ctypes.byref(count), None):
                raise ctypes.WinError(ctypes.get_last_error())
            done += count.value
    finally:
        kernel.CloseHandle(handle)
    return done


def measure_disk(path: Path, budget: int = 2 * GIB, threads: int = 4) -> float:
    """实测模型所在硬盘的读取速度（字节/秒），只读不写，最多读 ``budget`` 字节。"""
    files = [f for f in model_files(path) if f.stat().st_size >= _BLOCK]
    if not files:
        raise ValueError("模型文件太小，无法测速")
    with _speed_lock:
        spots = [(f, i * _BLOCK) for f in files for i in range(f.stat().st_size // _BLOCK)]
        picked = random.sample(spots, min(len(spots), max(1, budget // _BLOCK)))
        lanes = [picked[i::threads] for i in range(threads)]

        def lane(items):
            total = 0
            for file, offset in items:
                if time.perf_counter() - begin > 10:  # 机械盘不必读满
                    break
                total += _read_uncached(file, [offset])
            return total

        begin = time.perf_counter()
        with ThreadPoolExecutor(threads) as pool:
            total = sum(pool.map(lane, lanes))
        speed = total / max(1e-6, time.perf_counter() - begin)
        _speed[_disk_key(path)] = speed
        return speed


def _disk_key(path: Path) -> str:
    path = Path(path).resolve()
    return path.drive.upper() or str(path)


def known_speed(path: Path | None) -> float | None:
    return _speed.get(_disk_key(path)) if path is not None else None


# --------------------------------------------------------------------------- token 估算


def output_tokens(width: int, height: int, seconds: float, fps: float) -> int:
    """输出视频 + 音频的 token 数，与 MAGI-2 的 latent_lengths 同一公式（再加约 500 个文字 token）。"""
    tail = 1 if float(fps) == 25.0 else 0
    frames = max(1, math.ceil((round(seconds * fps, 6) - 1 - tail) / 4) + 1)
    clip = (1 + 4 * (frames - 1) + tail) / fps
    return frames * (width // 16) * (height // 16) + math.ceil(clip * 44100 / 1024) + 500


# --------------------------------------------------------------------------- 规划

# (一次上传几个头的专家, 一次展开几个专家, 一次计算多少行)：显存越小，每批越小，只是慢一点
BUDGETS = ((4, 64, 32768), (2, 32, 16384), (1, 32, 16384))
SLOTS = 2  # 提前读取用的两块轮换缓冲区
WINDOWS = os.name == "nt"
SMALL_RAM = 50 * GIB  # 48 GB 及以下的机器


def working_bytes(tokens: int, budget: tuple[int, int, int], layer: int = 0) -> int:
    """计算时除常驻权重外要用的显存。``layer``：最大一层的字节数。

    按 RTX 5090 上真实 2bit 权重的实测（含碎片）拟合，另留约 1 GB 余量：1.5 万 token 时三档各占 5.7 / 4.2 / 4.0 GB，
    5.2 万 token 时各占 9.8 / 7.5 / 6.9 GB，8.2 万 token 时最小一档占 9.3 GB。一个头的专家约 0.22 GB；
    更大的格式按多出来的大小另加，正在算的和提前传的各一份。
    """
    heads, _, rows = budget
    larger = max(0.0, layer / 16 - 0.217 * GIB)
    return int(tokens * (76_000 + heads * 12_000) + (2.9 + heads * 0.25 + rows * 34e-6) * GIB + 2 * heads * larger)


@dataclass
class Plan:
    tiers: list[str]  # 每层放哪：vram / ram / disk
    budget: tuple[int, int, int]
    vram_used: int
    ram_used: int
    staging: int  # 提前读取缓冲区占的内存
    pinned_limit: int
    disk_per_step: int
    vram_reserve: int
    ram_reserve: int
    tokens: int
    hardware: Hardware
    model_total: int
    nominal: bool = False
    disk_speed: float | None = None
    spinning: bool | None = None
    warnings: list[str] = field(default_factory=list)
    label: str = ""
    refused: str = ""  # 不为空：硬件明显不够，不应该开始

    def count(self, tier: str) -> int:
        return self.tiers.count(tier)

    @property
    def read_seconds(self) -> float | None:
        return self.disk_per_step / self.disk_speed if self.disk_speed else None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["read_seconds"] = self.read_seconds
        data["counts"] = {t: self.count(t) for t in ("vram", "ram", "disk")}
        data["text"] = self.text()
        return data

    def text(self) -> str:
        hw = self.hardware
        read = ""
        if self.read_seconds is not None:
            read = f"，光读盘约 {self.read_seconds:.0f} 秒（{self.disk_speed / 1e9:.1f} GB/s）"
        lines = [
            f"显卡：{hw.gpu or '未知'}，空闲显存 {hw.vram_free / GIB:.1f} / {hw.vram_total / GIB:.1f} GB；"
            f"可用内存 {hw.ram_free / GIB:.1f} / {hw.ram_total / GIB:.1f} GB",
            f"模型 {self.model_total / GIB:.1f} GB（{'还没下载，按 2bit 版预估' if self.nominal else self.label}），"
            f"本次约 {self.tokens:,} token",
            f"显存：{self.count('vram')} 层，{self.vram_used / GIB:.1f} GB（预留 {self.vram_reserve / GIB:.1f} GB 给计算）",
            f"内存：{self.count('ram')} 层，{self.ram_used / GIB:.1f} GB，另有 {self.staging / GIB:.1f} GB 提前读取缓冲"
            f"（预留 {self.ram_reserve / GIB:.1f} GB 给系统）",
            f"硬盘：{self.count('disk')} 层，每步读 {self.disk_per_step / GIB:.1f} GB{read}",
        ]
        return "\n".join(lines + [f"注意：{w}" for w in self.warnings])


running: Plan | None = None  # 正在生成时，这次真正在用的计划


def _spread(count: int, total: int) -> set[int]:
    """在 total 个位置里均匀挑 count 个。"""
    return {int((i + 0.5) * total / count) for i in range(count)} if count else set()


def make_plan(
    layout: ModelLayout,
    hardware: Hardware,
    tokens: int,
    *,
    mode: str = MODE_AUTO,
    vram_reserve_gb: float = 0.0,
    ram_reserve_gb: float = 0.0,
    disk_speed: float | None = None,
    spinning: bool | None = None,
) -> Plan:
    # 先挑能放下的最大批量，剩下的显存才用来放权重层
    largest = max(layout.layers)
    need = [working_bytes(tokens, b, largest) + layout.shared for b in BUDGETS]
    level = next((i for i, n in enumerate(need) if n <= hardware.vram_free * 0.9), len(BUDGETS) - 1)
    vram_reserve = need[level] + int((1.5 + vram_reserve_gb) * GIB)  # 用户填的是在自动值上额外多留的
    vram_left = 0 if mode == MODE_STREAM else max(0, hardware.vram_free - vram_reserve)

    ram_reserve = int(max(12 * GIB, hardware.ram_free * 0.15) + ram_reserve_gb * GIB)
    staging = SLOTS * largest
    ram_left = 0 if mode != MODE_AUTO else max(0, hardware.ram_free - ram_reserve - staging)

    # 各层每步都要用一次，放进快的一级省下的搬运量只看大小。先放小层，
    # 大层按数量分配；要读盘的层均匀隔开，这样算别的层时正好提前读。
    tiers = ["disk"] * len(layout.layers)
    small = [i for i, size in enumerate(layout.layers) if size < largest * 0.5]
    big = [i for i in range(len(layout.layers)) if i not in small]
    for i in small:
        size = layout.layers[i]
        if size <= vram_left:
            tiers[i], vram_left = "vram", vram_left - size
        elif size <= ram_left:
            tiers[i], ram_left = "ram", ram_left - size
    in_vram = min(len(big), int(vram_left // largest))
    in_ram = min(len(big) - in_vram, int(ram_left // largest))
    slow = _spread(len(big) - in_vram - in_ram, len(big))
    rest = [i for n, i in enumerate(big) if n not in slow]
    fast = _spread(in_vram, len(rest))
    for n, i in enumerate(rest):
        tiers[i] = "vram" if n in fast else "ram"

    def total(tier):
        return sum(size for size, t in zip(layout.layers, tiers) if t == tier)

    if "ram" not in tiers and "disk" not in tiers:
        staging = 0
    # 锁页内存传得快，但锁太多会拖慢整个系统。Windows 最多只让锁总内存的一半左右，还和显卡的共享显存算在一起；
    # 内存小的机器光两块缓冲区（2bit 约 7 GB）就可能让后面申请显存报 CUDA OOM，所以完全不锁
    pinned = max(0, int(min(hardware.ram_total * 0.4, hardware.ram_free * 0.6)))
    if WINDOWS and hardware.ram_total < SMALL_RAM:
        pinned = 0
    plan = Plan(tiers, BUDGETS[level], total("vram"), total("ram"), staging, pinned, total("disk"), vram_reserve,
                ram_reserve, int(tokens), hardware, layout.total, layout.nominal, disk_speed, spinning, label=layout.label)
    if hardware.vram_free < need[-1]:
        plan.warnings.append(
            f"空闲显存 {hardware.vram_free / GIB:.1f} GB，这个尺寸至少要约 {need[-1] / GIB:.1f} GB。"
            "请关掉占显存的程序，或降低分辨率、时长。"
        )
        # Windows 上显存超了不会报错，而是挪到内存里慢慢爬，还会拖慢别的程序，所以不硬跑
        if hardware.vram_free < need[-1] * 0.85:
            plan.refused = plan.warnings[-1]
    if staging and hardware.ram_free < staging + 4 * GIB:
        plan.warnings.append(
            f"可用内存 {hardware.ram_free / GIB:.1f} GB，光提前读取缓冲就要 {staging / GIB:.1f} GB，还要给系统留一些。请先关掉占内存的程序。"
        )
        plan.refused = plan.refused or plan.warnings[-1]
    if spinning and plan.count("disk"):
        plan.warnings.append("模型放在机械硬盘上，每一步都会非常慢，请换到 NVMe 固态硬盘。")
    elif disk_speed and disk_speed < 1.5e9 and plan.count("disk"):
        plan.warnings.append(f"硬盘实测只有 {disk_speed / 1e9:.1f} GB/s，读盘会成为瓶颈，建议把模型放到更快的 NVMe。")
    if tokens > 60000:
        plan.warnings.append("token 很多（分辨率、时长或参考视频太大），会明显变慢；可先用 352P 或缩短参考视频试一条。")
    return plan
