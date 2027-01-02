#!/usr/bin/env python3
"""Makes an EntroPack version of MAGI-2 with the number of bits that you choose, from the original BF16 model.

    python tools/entropack/make.py --mode perexpert --bits 2.5 --output /path/to/entropack_perexpert_2.5b_sharded

perexpert: the experts that matter more get more bits. uniform: the same bits for every expert.
Nothing is uploaded. Stop it at any time: the same command continues. Guide: docs/MAKE_ENTROPACK.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXPERTS, HEADS, INDEX, LAYERS, SLAB, Original, free_gb, gpu, header, importance, lowest_bits, open_weights, plan_bits  # noqa: E402

EXPERT_VALUES = HEADS * EXPERTS * 36 * (4096 * 512 + 512 * 2048)  # weights in the routed experts of the whole model
SETTINGS = "make_settings.json"


def size_gb(bits: float) -> float:
    """About how large the result is. The rest of the model is small: 18 billion weights with 8 bits."""
    return (EXPERT_VALUES * (bits + 0.02) + 18.1e9 * 8) / 8 / 1e9 + 1


class Maker:
    def __init__(self, bits: float, shared_bits: float, slab: int, plan: dict | None) -> None:
        self.torch, self.ep = gpu()
        self.bits, self.shared_bits, self.slab, self.plan = bits, shared_bits, slab, plan
        self.configs: dict[tuple[float, int], object] = {}

    def pack(self, tensor, bits: float, rounds: int = 0):
        """(the packed bytes, what the reader needs to know)"""
        key = float(bits), rounds
        if key not in self.configs:
            self.configs[key] = self.ep.EntroPackLossyConfig(target_bpp=key[0], row_rdo_iterations=rounds)
        packed = self.ep.compress(tensor.contiguous(), self.configs[key])
        blob = packed.state_dict()["entropack_quant_state"].cpu().contiguous()
        return blob, {"shape": list(tensor.shape), "dtype": "bfloat16", "actual_bpp": round(float(packed.actual_bpp), 5),
                      "target_bpp": key[0], "bytes": int(blob.numel())}

    def experts(self, file, name: str, layer: int):
        """Every slab of one weight of the routed experts. One head is in RAM at a time."""
        torch, role = self.torch, 0 if name.endswith("W_gate_up") else 1
        view = file.get_slice(name)
        count, rows, columns = view.get_shape()
        per_head, slabs = count // HEADS, count // self.slab
        bits = self.plan["bits"][layer][role] if self.plan else [self.bits] * slabs
        tensors, chunks = {}, []
        for head in range(HEADS):
            whole = view[head * per_head:(head + 1) * per_head]
            if self.plan:
                whole = whole[torch.from_numpy(self.plan["order"][layer][head])]
            for part in whole.split(self.slab):
                k = len(chunks)
                flat = part.to("cuda", torch.bfloat16).reshape(self.slab * rows, columns)
                blob, about = self.pack(flat, bits[k], rounds=2 if self.plan and role == 0 else 0)
                tensors[f"{name}{SLAB}{k:03d}"] = blob
                chunks.append({**about, "experts": [k * self.slab, (k + 1) * self.slab], "orig_shape": [self.slab, rows, columns]})
        return tensors, {"kind": "moe_entropack", "orig_shape": [count, rows, columns], "chunk_experts": self.slab,
                         "permuted": bool(self.plan), "chunks": chunks}

    def convert(self, source: Path, target: Path) -> None:
        from safetensors.torch import save_file

        torch, tensors, about = self.torch, {}, {}
        with open_weights(source) as file:
            for name in file.keys():
                layer = int(name.split(".")[2]) if name.startswith("block.layers.") else -1
                if name.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
                    new, about[name] = self.experts(file, name, layer)
                    tensors.update(new)
                    continue
                tensor = file.get_tensor(name)
                if self.plan and ".moe_mlp.router." in name:  # the router must point to the new places
                    places = self.plan["order"][layer] + np.arange(HEADS)[:, None] * EXPERTS
                    tensor = tensor[torch.from_numpy(places.reshape(-1))]
                if tensor.ndim == 2 and tensor.dtype == torch.bfloat16 and tensor.numel() >= 2**18 and tensor.shape[1] % 64 == 0:
                    blob, chunk = self.pack(tensor.to("cuda"), self.shared_bits)
                    tensors[f"{name}{SLAB}000"] = blob
                    about[name] = {"kind": "linear_entropack", "orig_shape": list(tensor.shape), "chunks": [chunk]}
                else:
                    tensors[name] = tensor.contiguous()
                    about[name] = {"kind": "raw", "orig_shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}
        unfinished = target.with_suffix(".part")
        save_file(tensors, str(unfinished), metadata={"entropack_meta": json.dumps(about)})
        unfinished.replace(target)


def write_index(output: Path, parts: list[str], about: dict) -> None:
    places, packed = {}, 0
    for part in parts:
        head = header(output / part)
        head.pop("__metadata__", None)
        places.update(dict.fromkeys(head, part))
        packed += max(info["data_offsets"][1] for info in head.values())
    text = json.dumps({"metadata": {**about, "total_comp_bytes": packed}, "weight_map": places}, indent=2)
    (output / INDEX).write_text(text, encoding="utf-8")


def finished(path: Path) -> bool:
    try:
        return bool(header(path))
    except (OSError, ValueError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["perexpert", "uniform"], default="perexpert")
    ap.add_argument("--bits", type=float, required=True, help="Bits for every weight of the experts, on average: 1.8 to 5 for perexpert, up to 8 for uniform.")
    ap.add_argument("--output", required=True, help="Folder for the new model. Its name must start with 'entropack'.")
    ap.add_argument("--source", default="", help="Folder of the original sand-ai/MAGI-2, if you have it. Without it, one part is downloaded at a time.")
    ap.add_argument("--keep-original", action="store_true", help="Keep the downloaded parts (about 900 GB).")
    ap.add_argument("--importance", default="", help="perexpert: a file of importance.py. Needed until ours comes with this tool.")
    ap.add_argument("--min-bits", type=float, default=0.0, help="perexpert: the fewest bits for an expert (0 = automatic).")
    ap.add_argument("--max-bits", type=float, default=5.0, help="perexpert: the most bits for an expert.")
    ap.add_argument("--shared-bits", type=float, default=8.0, help="Bits for everything that is not a routed expert. It is a small part of the model.")
    ap.add_argument("--parts", default="", help="Only these parts, for a test: 12 or 4,12,22. The result is not a complete model.")
    ap.add_argument("--plan-only", action="store_true", help="Show the size and the plan, and make nothing.")
    args = ap.parse_args()

    output = Path(args.output).expanduser()
    if not output.name.startswith("entropack"):
        ap.error("the name of the output folder must start with 'entropack', for example entropack_perexpert_2.5b_sharded")
    if not 0.6 <= args.bits <= 8:
        ap.error("--bits goes from 0.6 to 8")
    print(f"{args.mode}, {args.bits:g} bits: about {size_gb(args.bits):.0f} GB")
    if args.bits < 1.7:
        print("Warning: this is very little. Our Per-Expert 1b gave no picture at all in the one video we made with it; 1.8b worked.")

    work, plan = output.parent / f"{output.name}_work", None
    if args.mode == "perexpert":
        low = args.min_bits or min(lowest_bits(args.bits), args.bits)
        try:
            plan = plan_bits(importance(args.importance), args.bits, low, args.max_bits)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        video, sound, text = plan["error_against_same_bits"]
        print(f"Plan: {low:g} to {args.max_bits:g} bits, {plan['average']:.2f} on average. Expected error against the same bits for "
              f"every expert: video x{video}, sound x{sound}, text x{text}")
    if args.plan_only:
        return 0

    about = {"format": "magi2_entropack_v1", "target_bpp": args.bits, "non_moe_bpp": args.shared_bits, "chunk_experts": 32 if plan else 64}
    if plan:
        about.update(mixed_bpp=True, per_slab_bpp_mode=True, per_expert_permuted=True, per_expert_gu_rdo=2, per_expert_min_bpp=low,
                     per_expert_max_bpp=args.max_bits, planned_moe_avg_bpp=round(plan["average"], 4))
    settings = output / SETTINGS
    if settings.is_file() and json.loads(settings.read_text(encoding="utf-8")) != about:
        ap.error(f"{output} was started with other settings. Choose another folder, or delete that one.")
    maker = Maker(args.bits, args.shared_bits, about["chunk_experts"], plan)
    original = Original(args.source, work)
    chosen = [original.parts[int(n) - 1] for n in args.parts.split(",")] if args.parts else original.parts
    left = [part for part in chosen if not finished(output / part)]
    need = size_gb(args.bits) * len(left) / len(original.parts)
    if left and not args.source:
        need += 900 * len(left) / len(original.parts) if args.keep_original else 30
    if free_gb(output) < need:
        ap.error(f"this needs about {need:.0f} GB on the disk of {output}, and {free_gb(output):.0f} GB are free")
    output.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps(about, indent=2), encoding="utf-8")

    begin = time.time()
    for k, part in enumerate(left, 1):
        t0 = time.time()
        source = original.part(part)
        t1 = time.time()
        maker.convert(source, output / part)
        if not args.keep_original:
            original.remove(part)
        rest = (time.time() - begin) / k * (len(left) - k) / 60
        print(f"[{k}/{len(left)}] {part}: {(output / part).stat().st_size / 1e9:.2f} GB, download {t1 - t0:.0f} s, packing "
              f"{time.time() - t1:.0f} s, about {rest:.0f} min left", flush=True)
    about["entropack_version"] = getattr(maker.ep, "__version__", "")
    write_index(output, chosen, about)
    if args.parts:
        print(f"Test done: {output}. Measure it with: python tools/entropack/measure.py {output}")
    else:
        print(f"Done: {output}\nPut the folder in ComfyUI/models/diffusion_models, press R and choose it in MAGI-2 · Load Model.\n"
              f"Measure it: python tools/entropack/measure.py {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
