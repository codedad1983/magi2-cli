#!/usr/bin/env python3
"""Compares an EntroPack version of MAGI-2 with the original BF16 model, on a few layers.

    python tools/entropack/measure.py /path/to/entropack_perexpert_2.5b_sharded
    python tools/entropack/measure.py my_version another_version --layers 2,10,20,36 --json result.json

Needs an NVIDIA card. Every layer needs one part of the original, about 25 GB. Guide: docs/MAKE_ENTROPACK.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXPERTS, HEADS, INDEX, SLAB, Original, gpu, importance, open_weights  # noqa: E402


def measure_layer(torch, ep, model: Path, source: Path, layer: int, weights) -> dict:
    """Errors are squared and relative: 0 is identical to the original, 1 is as large as the signal itself."""
    base = f"block.layers.{layer}.mlp.moe_mlp."
    part = json.loads((model / INDEX).read_text(encoding="utf-8"))["weight_map"][f"{base}W_gate_up{SLAB}000"]
    errors, unpack, packed, values, shared = [], 0.0, 0, 0, []
    with open_weights(model / part) as new, open_weights(source) as old:
        about = json.loads(new.metadata()["entropack_meta"])

        def decode(name: str, chunk: dict, k: int):
            blob = new.get_tensor(f"{name}{SLAB}{k:03d}").to("cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tensor = ep.decompress(ep.CompressedTensor.from_state_dict({"entropack_quant_state": blob}),
                                   ep.EntroPackLossyConfig(target_bpp=float(chunk["target_bpp"])))
            torch.cuda.synchronize()
            return tensor, time.perf_counter() - t0, blob.numel()

        rows, known = (file.get_tensor(f"{base}router.weight").float().view(HEADS, EXPERTS, -1) for file in (new, old))
        order = torch.cdist(rows, known).argmin(-1).numpy()  # which expert of the original is at every place
        places = torch.from_numpy((order + np.arange(HEADS)[:, None] * EXPERTS).reshape(-1))
        for name in ("router.weight", "router.expert_bias"):
            if len(places.unique()) != len(places) or not torch.equal(new.get_tensor(base + name), old.get_tensor(base + name)[places]):
                raise SystemExit(f"Layer {layer}: the router is not the one of the original model. This version is broken.")
        for name in (f"{base}W_gate_up", f"{base}W_down"):
            view, info, error = old.get_slice(name), about[name], np.zeros(HEADS * EXPERTS)
            size = info["chunk_experts"]
            for head in range(HEADS):
                whole = view[head * EXPERTS:(head + 1) * EXPERTS][torch.from_numpy(order[head])]
                for j, part_of_head in enumerate(whole.split(size)):
                    k = head * (EXPERTS // size) + j
                    tensor, seconds, count = decode(name, info["chunks"][k], k)
                    right = part_of_head.to("cuda").float()
                    wrong = (tensor.reshape(right.shape).float() - right).square().sum(dim=(1, 2))
                    error[places[k * size:(k + 1) * size].numpy()] = (wrong / right.square().sum(dim=(1, 2)).clamp(min=1e-12)).cpu().numpy()
                    unpack, packed, values = unpack + seconds, packed + count, values + right.numel()
            errors.append(error.reshape(HEADS, EXPERTS, 1))
        for name, info in about.items():
            if info["kind"] == "linear_entropack" and name.startswith(f"block.layers.{layer}."):
                tensor, _, _ = decode(name, info["chunks"][0], 0)
                right = old.get_tensor(name).to("cuda").float()
                shared.append(float((tensor.float() - right).square().sum() / right.square().sum()))
    felt = sum((weights[role] * errors[role]).sum(axis=(0, 1)) for role in (0, 1))
    return {"layer": layer, "bits": packed * 8 / values, "video": float(felt[0]), "sound": float(felt[1]), "text": float(felt[2]),
            "average_expert": float(np.mean(errors)), "worst_expert": float(np.max(errors)),
            "shared": float(np.mean(shared)) if shared else 0.0, "unpack_s": unpack}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="EntroPack folders to measure.")
    ap.add_argument("--source", default="", help="Folder of the original sand-ai/MAGI-2, if you have it.")
    ap.add_argument("--layers", default="2,10,20,36", help="Layers to compare, 2 to 37.")
    ap.add_argument("--importance", default="", help="A file of importance.py. Empty: our measurement.")
    ap.add_argument("--work", default="entropack_measure_work", help="Folder for what has to be downloaded.")
    ap.add_argument("--keep-original", action="store_true", help="Keep the downloaded parts of the original.")
    ap.add_argument("--json", default="", help="Also write the numbers to this file.")
    args = ap.parse_args()

    models = [Path(m).expanduser() for m in args.models]
    for model in models:
        if not (model / INDEX).is_file():
            ap.error(f"{model} has no {INDEX}")
    torch, ep = gpu()
    original, weights, result = Original(args.source, Path(args.work)), importance(args.importance), {m.name: [] for m in models}
    print("Error against the original, as the experts feel it on real videos (0 = identical)")
    print(f"{'version':<38}{'layer':>6}{'bits':>7}{'video':>9}{'sound':>9}{'text':>9}{'worst':>9}{'unpack':>9}")
    for layer in [int(n) for n in args.layers.split(",")]:
        name = original.part_of_layer(layer)
        source = original.part(name)
        for model in models:
            row = measure_layer(torch, ep, model, source, layer, weights[layer])
            result[model.name].append(row)
            print(f"{model.name[:37]:<38}{layer:>6}{row['bits']:>7.2f}{row['video']:>9.5f}{row['sound']:>9.5f}{row['text']:>9.5f}"
                  f"{row['worst_expert']:>9.5f}{row['unpack_s']:>8.2f}s", flush=True)
        if not args.keep_original:
            original.remove(name)
    for name, rows in result.items():
        mean = {key: float(np.mean([row[key] for row in rows])) for key in ("bits", "video", "sound", "text")}
        print(f"{name[:37]:<38}{'mean':>6}{mean['bits']:>7.2f}{mean['video']:>9.5f}{mean['sound']:>9.5f}{mean['text']:>9.5f}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
