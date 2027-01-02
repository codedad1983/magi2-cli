"""Combine the official refiner shards, optionally packing block projections as INT8 ConvRot."""
import argparse
import json
from pathlib import Path
import tempfile

import torch
from safetensors.torch import save_file

from backend import refiner_quant as quant
from backend.pread_safetensors import open_safetensors


def build(source, target, device, int8):
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    if target.exists() or target.parent.resolve() == source.resolve():
        raise ValueError("Choose a new file outside the source shard directory")
    tensors, widths = {}, {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard:
            raise ValueError("Invalid shard name")
        with open_safetensors(source / shard) as f:
            for name in f.keys():
                if index.get(name) != shard or name in tensors:
                    raise ValueError(f"Unexpected or duplicate tensor {name}")
                w = f.get_tensor(name)
                if int8 and name.startswith("block.layers.") and w.dtype == torch.bfloat16 and w.ndim == 2:
                    widths[name] = w.shape[1]
                    w, tensors[name + quant.SCALE] = quant.pack(w, device)
                tensors[name] = w
    if not index or index.keys() - tensors.keys() or (int8 and not widths):
        raise ValueError("Incomplete checkpoint or no BF16 projections")
    meta = {"format": "pt"}
    if int8:
        meta.update(magi2_refiner=quant.FORMAT, original_widths=json.dumps(widths))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        save_file(tensors, path, metadata=meta)
        path.rename(target)
    print(target, target.stat().st_size, len(index), len(widths), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    build(args.source, args.target, args.device, args.int8)
