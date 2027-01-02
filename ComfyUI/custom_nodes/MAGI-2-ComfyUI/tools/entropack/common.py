"""What make.py and measure.py share: the files of MAGI-2, the importance of every expert and the plan of bits."""

from __future__ import annotations

import heapq
import json
import multiprocessing
import shutil
import struct
from pathlib import Path

import numpy as np

ORIGINAL = "sand-ai/MAGI-2"
#: how much every expert matters for the picture, the sound and the text, measured with importance.py
IMPORTANCE = Path(__file__).with_name("importance.safetensors")
INDEX = "model.safetensors.index.json"
LAYERS = range(2, 38)  # the layers with routed experts
HEADS, EXPERTS = 16, 256  # per layer, per head
SLAB = ".ep_slab_"

# Error of the two weights of an expert at every number of bits, measured on layer 20 with slabs of 32 experts:
# bits asked for, real bits of gate_up, real bits of down, error of gate_up (two rounds of refinement), error of down
CURVE = np.array([
    (0.6, 0.608, 0.608, 0.56000, 0.54646), (0.8, 0.808, 0.809, 0.44300, 0.43042), (1.0, 1.007, 1.009, 0.34300, 0.33382),
    (1.2, 1.209, 1.209, 0.25700, 0.25491), (1.4, 1.410, 1.410, 0.19087, 0.19190), (1.6, 1.609, 1.609, 0.14140, 0.14415),
    (1.8, 1.809, 1.809, 0.10490, 0.10772), (2.0, 2.008, 2.009, 0.07840, 0.08062), (2.3, 2.316, 2.318, 0.05230, 0.05377),
    (2.6, 2.618, 2.618, 0.03415, 0.03506), (3.0, 3.016, 3.017, 0.01950, 0.01995), (3.4, 3.416, 3.419, 0.01115, 0.01138),
    (4.0, 4.019, 4.020, 0.00485, 0.00495), (4.5, 4.536, 4.539, 0.00256, 0.00262), (5.0, 5.036, 5.038, 0.00129, 0.00132),
])


# --- files ------------------------------------------------------------------------------------------------------


def open_weights(path: Path):
    """``safe_open``, or an ordinary reader when the system cannot map a file this large."""
    import sys

    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.append(root)
    from backend.pread_safetensors import open_safetensors

    return open_safetensors(path)


def header(path: Path) -> dict:
    """The header of a .safetensors file. Raises ValueError when the file is not complete."""
    with open(path, "rb") as file:
        start = file.read(8)
        size = struct.unpack("<Q", start)[0] if len(start) == 8 else 0
        if not 0 < size < 2**30:
            raise ValueError(f"{path.name} is not a .safetensors file")
        head = json.loads(file.read(size))
    end = max((info["data_offsets"][1] for name, info in head.items() if name != "__metadata__"), default=0)
    if path.stat().st_size != 8 + size + end:
        raise ValueError(f"{path.name} is not complete")
    return head


def _download(repo: str, name: str, folder: str) -> None:
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo, name, local_dir=folder)


def fetch(repo: str, name: str, folder: Path, own_process: bool = False) -> Path:
    """A file of Hugging Face, in ``folder``. ``own_process``: the memory of a large download is given back afterwards."""
    path = folder / name
    if path.is_file():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    if own_process:
        job = multiprocessing.get_context("spawn").Process(target=_download, args=(repo, name, str(folder)))
        job.start()
        job.join()
        if job.exitcode:
            raise RuntimeError(f"The download of {name} failed. Run the same command again: it continues where it stopped.")
    else:
        _download(repo, name, str(folder))
    return path


class Original:
    """The released BF16 model: a folder that you have, or files that are downloaded one by one."""

    def __init__(self, folder: str, work: Path) -> None:
        self.own = bool(folder)
        self.folder = Path(folder).expanduser() if folder else work / "original"
        index = self.folder / INDEX
        if self.own and not index.is_file():
            raise FileNotFoundError(f"{self.folder} has no {INDEX}. --source is the folder of the original {ORIGINAL}.")
        self.weight_map = json.loads(fetch(ORIGINAL, INDEX, self.folder).read_text(encoding="utf-8"))["weight_map"]
        self.parts = sorted(set(self.weight_map.values()))

    def part(self, name: str) -> Path:
        path = self.folder / name
        if self.own and not path.is_file():
            raise FileNotFoundError(f"{path} is missing")
        return fetch(ORIGINAL, name, self.folder, own_process=True)

    def part_of_layer(self, layer: int) -> str:
        return self.weight_map[f"block.layers.{layer}.mlp.moe_mlp.W_gate_up"]

    def remove(self, name: str) -> None:
        """Deletes a part that this tool downloaded, never one of your own folder."""
        if not self.own:
            (self.folder / name).unlink(missing_ok=True)


def gpu():
    """(torch, entropack), or a message that says what is missing."""
    import torch

    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        raise SystemExit("This needs an NVIDIA card: the EntroPack encoder runs on CUDA.")
    try:
        import entropack
    except ImportError as exc:
        raise SystemExit("EntroPack is missing. Run this once: python install_entropack.py") from exc
    return torch, entropack


# --- importance and plan ------------------------------------------------------------------------------------------


def importance(file: str = "") -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Layer -> how much an error in gate_up and in down matters, each [heads, experts, (picture, sound, text)]."""
    path = Path(file).expanduser() if file else IMPORTANCE
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist. Per-Expert needs a measurement of the experts: make one with importance.py and give "
                                "it with --importance, or use --mode uniform. See docs/MAKE_ENTROPACK.md")
    head = header(path)
    with open(path, "rb") as handle:
        start = 8 + struct.unpack("<Q", handle.read(8))[0]
        tables = []
        for name in ("gate_up", "down"):
            if name not in head or head[name]["shape"] != [len(LAYERS), HEADS, EXPERTS, 3]:
                raise ValueError(f"{path.name} is not a complete file of importance.py")
            lo, hi = head[name]["data_offsets"]
            handle.seek(start + lo)
            tables.append(np.frombuffer(handle.read(hi - lo), dtype=np.float32).reshape(head[name]["shape"]))
    return {layer: (tables[0][k], tables[1][k]) for k, layer in enumerate(LAYERS)}


def expert_order(weights: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """[heads, experts]: the experts of every head, the most important first."""
    return np.argsort(-(weights[0] + weights[1]).sum(axis=2), axis=1).astype(np.int64)


def lowest_bits(average: float) -> float:
    """The fewest bits for the least important experts, as in the versions we publish."""
    return 0.8 if average <= 1.5 else 1.6 if average >= 3.3 else 1.4 if average >= 2.7 else 1.2


def plan_bits(weights: dict[int, tuple[np.ndarray, np.ndarray]], average: float, low: float, high: float, slab: int = 32) -> dict:
    """Gives bits to the slabs where they remove the most error, until the average is used up.

    Returns for every layer the order of the experts and the bits of every slab, and the error expected for video, sound
    and text compared with the same bits everywhere."""
    curve = CURVE[(CURVE[:, 0] >= low - 1e-6) & (CURVE[:, 0] <= high + 1e-6)]
    if len(curve) < 2 or not curve[0, 0] <= average <= curve[-1, 0]:
        raise ValueError(f"An average of {average:g} bits is not possible between {low:g} and {high:g} bits. "
                         f"Possible values go from {CURVE[0, 0]:g} to {CURVE[-1, 0]:g}.")
    real, error, size = (curve[:, 1], curve[:, 2]), (curve[:, 3], curve[:, 4]), (2.0, 1.0)  # gate_up is twice as large
    orders = {layer: expert_order(pair) for layer, pair in weights.items()}
    per_layer = HEADS * EXPERTS // slab
    sums = [np.concatenate([
        np.take_along_axis(weights[layer][role], orders[layer][:, :, None], axis=1).reshape(per_layer, slab, 3).sum(axis=1)
        for layer in weights]) for role in (0, 1)]
    count = len(sums[0])
    level = [np.zeros(count, dtype=int), np.zeros(count, dtype=int)]
    left = 3.0 * average * count - sum(size[r] * real[r][0] * count for r in (0, 1))
    queue: list[tuple[float, int, int]] = []

    def offer(role: int, i: int) -> None:
        now = level[role][i]
        if now + 1 < len(curve):
            cost = size[role] * (real[role][now + 1] - real[role][now])
            gain = float(sums[role][i].sum()) * (error[role][now] - error[role][now + 1])
            if gain > 0:
                heapq.heappush(queue, (-gain / cost, role, i))

    for i in range(count):
        offer(0, i)
        offer(1, i)
    while queue:
        _, role, i = heapq.heappop(queue)
        now = level[role][i]
        cost = size[role] * (real[role][now + 1] - real[role][now])
        if cost <= left:
            left -= cost
            level[role][i] = now + 1
            offer(role, i)
    same = [np.interp(average, real[r], error[r]) for r in (0, 1)]
    mine = sum((sums[r] * error[r][level[r]][:, None]).sum(axis=0) for r in (0, 1))
    flat = sum((sums[r] * same[r]).sum(axis=0) for r in (0, 1))
    bits = [curve[level[r], 0].reshape(-1, per_layer) for r in (0, 1)]
    return {
        "order": orders,
        "bits": {layer: (bits[0][k].tolist(), bits[1][k].tolist()) for k, layer in enumerate(weights)},
        "average": float(sum(size[r] * real[r][level[r]].sum() for r in (0, 1)) / (3.0 * count)),
        "error_against_same_bits": [round(float(v), 3) for v in mine / np.maximum(flat, 1e-12)],
    }


def free_gb(folder: Path) -> float:
    folder = folder.resolve()
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free / 1e9
