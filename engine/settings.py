"""What fits this PC: checks of the files, memory and SSD, and the choice of bits per weight."""
import os
import random
import time

import torch

from . import loader as L, precision
from .layout import LAYERS
from .files import SafeFile
from .pieces import read_index
from .trunk import layer_sizes, room_size

DESKTOP, CONTEXT = 1.5, .55                        # GB of the card counted for the desktop, and for CUDA itself in this process
DRIVER, FRAGMENTS, RAM_RESERVE = 2.25, 1.5, 4.0    # GB left alone: for the driver and its kernels, for PyTorch's fragments, for the system with ComfyUI
TEXT = 126                                         # text tokens assumed where the prompt should not change the settings


class SetupError(RuntimeError):
    """Something the user can fix. The message says how."""


def number(text, name, low, high):
    """'auto' -> None, otherwise a number between low and high."""
    text = str(text).strip().lower()
    if text in ("", "auto"):
        return None
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        raise SetupError(f"{name}: write auto, or a number from {low:g} to {high:g}, not '{text}'.")
    return value


def check_experts(source):
    """The index of the experts files: see pieces.py."""
    try:
        return read_index(source)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise SetupError(str(e) if type(e) is ValueError else f"The description of the experts in {source} cannot be read: {e!r}") from None


def check_trunk(path):
    if not os.path.isfile(path):
        raise SetupError(f"The trunk file {path} is missing.")
    try:
        file = SafeFile(path)
    except (ValueError, KeyError, OSError) as e:
        raise SetupError(f"{path} cannot be read as a safetensors file: {e}") from None
    if "block.layers.0.attention.linear_qkv.weight_scale" not in file.at or "post_adapter.final_linear_video.weight" not in file.at:
        raise SetupError(f"{path} is not the 8-bit trunk of MAGI-2 (magi2_trunk_int8.safetensors).")
    if not file.complete:
        raise SetupError(f"{path} is incomplete: {os.path.getsize(path) / 1e9:.1f} of {file.end / 1e9:.1f} GB. Download it again.")
    return file


def check_card(device):
    """The kernels are compiled for the RTX 50 generation."""
    if os.name != "posix" or not hasattr(os, "O_DIRECT"):
        raise SetupError("Windows is not supported yet: use Linux." if os.name == "nt" else "This sampler runs on Linux only.")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SetupError("This sampler needs an NVIDIA card. ComfyUI is running without one.")
    if torch.cuda.get_device_capability(device)[0] != 12:
        raise SetupError(f"This sampler runs only on cards of the RTX 50 generation, and {torch.cuda.get_device_name(device)} is not one: use a PC with an RTX 50 card with 24 GB or more.")
    if "sm_120" not in torch.cuda.get_arch_list():
        raise SetupError("This PyTorch does not know RTX 50 cards: install PyTorch for CUDA 12.8 or newer in ComfyUI's Python.")


# ---- memory

def host_gb(ram_gb, index, away_gb=0.):
    """RAM that this pack pins: the experts that stay, the ring for those on their way, the layers that do not fit on the card, and the
    side data. ram_gb is all of it but the last; less than the least it can work with counts as that."""
    return max(ram_gb, away_gb + L.HOST_SLOTS * L.slot_size(index) / 1e9) + L.HEADS * index["side_bytes"] / 1e9


def split_ram(ram_gb, disk, index, away_gb=0.):
    """(GB for the experts that stay, GB for the ring). Between two steps the card does without experts for 1.3 s, and the SSD should not
    have to stop in that time. But what the ring takes, the experts that stay lose: by calculation 1.2 s of reading is about the best."""
    ram_gb = max(0., ram_gb - away_gb)
    ring = max(L.HOST_SLOTS * L.slot_size(index) / 1e9, min(1.2 * disk, 12., ram_gb / 3))
    return max(0., ram_gb - ring), ring


class CardFull(SetupError):
    """This size does not fit. tokens: about how many would."""
    def __init__(self, tokens, text):
        super().__init__(text)
        self.tokens = tokens


def free_ram_gb():
    """What the system can still give, or what is left of this container's limit if that is less."""
    import psutil
    free = psutil.virtual_memory().available
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = int(f.read())
        with open("/sys/fs/cgroup/memory.current") as f:
            used = int(f.read())
        with open("/sys/fs/cgroup/memory.stat") as f:                 # files in the page cache are given back when needed
            cache = sum(int(v) for k, v in (line.split() for line in f) if k in ("inactive_file", "active_file"))
        free = min(free, limit - used + cache)
    except (OSError, ValueError):
        pass
    return free / 1e9


def leave_gb(pictures):
    """RAM that 'auto' leaves alone: for the system and ComfyUI, and for the finished pictures, which are there twice when the video is written."""
    return 6. + 2 * pictures


def auto_ram(index, held=0., pictures=0.):
    """ram_gb for this PC: what is free, with what this node holds already, but not more than the clip can use."""
    side = L.HEADS * index["side_bytes"] / 1e9
    return float(max(0, min(140, int(free_ram_gb() + held - leave_gb(pictures) - side))))


def check_ram(ram_gb, index, away_gb=0., auto=False):
    need, free = host_gb(ram_gb, index, away_gb), free_ram_gb()
    if need + RAM_RESERVE > free:
        least, fits = host_gb(0., index, away_gb), int(ram_gb - (need + RAM_RESERVE - free))
        hint = f"Set 'ram_gb' to {fits} or less, or close other programs." if fits >= 0 and not auto and least + RAM_RESERVE <= free else \
            "Close other programs, or make the clip smaller or shorter."
        if away_gb:
            hint = f"{away_gb:.0f} GB of it are layers that do not fit on the card. " + hint
        raise SetupError(f"Not enough free RAM: this needs {need:.0f} GB and leaves {RAM_RESERVE:.0f} GB for the rest, but only {free:.0f} GB is free. {hint}")


def used_ram_gb():
    """This process's real memory: what the system counts (it includes our pinned memory), and what torch has pinned besides."""
    import psutil
    rss = psutil.Process().memory_info().rss
    try:
        torch_pinned = torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)
    except (AttributeError, RuntimeError):
        torch_pinned = 0
    return rss / 1e9, torch_pinned / 1e9


def work_gb(tokens):
    """Card memory of one step besides the trunk and the experts. Counted from every tensor that the model asks for, at 16 sizes up to 343,000 tokens."""
    return .95 + 116e3 * tokens / 1e9


def choose_card(asked, tokens, file, index, device, extra=0., layers=None, keep=None):
    """(GB of the card for experts that stay there, layers that wait in RAM), after a safe margin. The trunk comes first: what the card
    cannot hold of it takes RAM from the experts. layers: how many stay on the card, None = as many as fit.
    keep: the layers that wait in RAM now. A small gain is not worth reading everything again."""
    (free, total), sizes = (x / 1e9 for x in torch.cuda.mem_get_info(device)), layer_sizes(file)
    if asked is None and layers is None:
        free = min(free, total - DESKTOP - CONTEXT)                                     # a desktop that takes little now may take more during the clip
    rest = .03 + L.CARD_SLOTS * L.slot_size(index) / 1e9 + work_gb(tokens) + DRIVER + FRAGMENTS + extra
    large = [i for i, n in enumerate(sizes) if n > 2 * min(sizes)]                      # the first two and the last two
    small = [i for i in range(LAYERS) if i not in large]
    plans = []
    for a in range(len(large) + 1):
        for b in range(len(small) + 1):
            stay = {*large[:a], *(small[(2 * n + 1) * len(small) // (2 * b)] for n in range(b))}          # evenly spread: time to bring the others
            away = [i for i in range(LAYERS) if i not in stay]
            plans.append((sum(sizes[i] for i in stay) / 1e9, room_size(sizes, away) / 1e9, away))
    if layers is not None:
        plans = [p for p in plans if LAYERS - len(p[2]) == layers]
    room = free - rest - (asked or 0)
    fits = [p for p in plans if p[0] + p[1] <= room + (FRAGMENTS if layers is not None or asked else 0)]
    if not fits:
        need = rest + (asked or 0) + min(p[0] + p[1] for p in plans)
        raise CardFull(tokens - (need - free) / 116e-6, f"Not enough free memory on the card: this size needs {need:.1f} GB and {free:.1f} GB is free. Close other programs that use the card, or choose a smaller or shorter clip"
                         + (", or set trunk_layers to -1." if layers is not None else "."))
    stay, moving, away = max(fits, key=lambda p: (p[0], -p[1]))
    stay, moving, away = next((p for p in fits if p[2] == keep and p[0] > stay - 3), (stay, moving, away))
    return (max(0., int((room - stay - moving) * 2) / 2) if asked is None else asked), away


class CardLimit:
    """While it is open, PyTorch leaves DRIVER GB of the card free: kernels are loaded beside its own memory. It gives its spare blocks
    back when it reaches the limit, instead of taking the last GB from the driver, the desktop or another program."""
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(self.device)
        limit = free + torch.cuda.memory_reserved(self.device) - DRIVER * 1e9
        get = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        self.before = min(1., get(self.device)) if get else 1.       # never set before: PyTorch answers with a huge number
        torch.cuda.set_per_process_memory_fraction(min(self.before, max(0., limit / total)), self.device)

    def __exit__(self, *error):
        torch.cuda.set_per_process_memory_fraction(self.before, self.device)


# ---- the SSD, and the bits per weight it can keep up with

_speeds = {}


def disk_speed(index, seconds=1.5, threads=L.THREADS):
    """GB/s of direct reads of 768 KB at random places of the experts file, as the loader does them. Measured once per session."""
    path = os.path.realpath(max(filter(None, index["files"]), key=os.path.getsize))
    if path not in _speeds:
        lib, (fd, direct), piece = L.library(), L.open_direct(path), 2 * L.UNIT
        memory, places = L.Memory(256 * piece, "cpu"), os.path.getsize(path) // piece
        reads, half, total = L.Reads(lib, [fd], threads), 128, 0
        try:
            def batch(i):
                return reads.submit([(random.randrange(places) * piece, piece, memory.address + (i % 2 * half + j) * piece) for j in range(half)])
            batch(0)                                                   # wakes the disk, and keeps two batches on their way as the loader does
            batch(1)
            reads.wait()
            t, i = time.perf_counter(), 2
            while time.perf_counter() - t < seconds:
                batch(i)
                reads.wait()
                total += half * piece
                i += 1
            took = time.perf_counter() - t
            _speeds[path] = total / took / 1e9
        finally:
            reads.drain()
            memory.close()
            os.close(fd)
    return _speeds[path]


def slower(device):
    """How many times slower than the RTX 5090 this card should be, from its number of processors. Not measured."""
    return max(1., 170 / torch.cuda.get_device_properties(device).multi_processor_count)


def gpu_seconds(tokens):
    """The card's own work per step. Measured on an RTX 5090: 7.1 s at 30,700 tokens, of which attention about 2.8 s, which grows with the square."""
    n = tokens / 30700
    return 4.3 * n + 2.8 * n * n


LEAST = 1.4                                                        # with 1.25 after the first step, a person in the background turned into another
QUALITY = {"fast": LEAST, "balanced": 1.58, "best": 2.25}                         # bits per weight at least


def fixed_bits(text, count=16):
    """'auto' -> None. '2.25' -> 1 bit in the first step, then 2.25. '1*1+2.25*15' -> just that."""
    text = str(text).strip().lower().lstrip("e")
    if text in ("", "auto"):
        return None
    try:
        parts = [(float(b), int(n or 1)) for b, _, n in (p.partition("*") for p in text.replace(",", ".").split("+"))]
        steps = [1.] + [parts[0][0]] * (count - 1) if "+" not in text and "*" not in text else [b for b, n in parts for _ in range(n)]
    except ValueError:
        steps = []
    if len(steps) != count or not 1 <= steps[0] <= 4 or not all(LEAST <= b <= 4 for b in steps[1:]):
        raise SetupError(f"bits: write auto, a number from {LEAST} to 4, or a plan for the {count} steps like 1*1+2.25*{count - 1}, not '{text}'. "
                         f"Only the first step can have less than {LEAST}: with fewer in the others, people in the clip changed or broke.")
    return steps


def choose_bits(tokens, disk, kept_gb, quality, slow, levels):
    """levels: the video's noise levels. 1 bit in the first step if it hardly moves the clip, then the same number in all others. A plan with few bits early and many at the
    end looked better by calculation, but in a finished clip it broke the movement of a body."""
    bits = max(QUALITY[quality], precision.free(kept_gb, disk, slow * gpu_seconds(tokens)))
    return [1. if levels[1] > .97 else bits] + [bits] * (len(levels) - 2)
