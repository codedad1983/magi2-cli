"""MAGI-2 DMD2 deltas in unrotated activation space. No edits to model weights."""
from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import linear

log = logging.getLogger(__name__)


class DMD2:
    def __init__(self, path, strength):
        from .stream import config, m

        self.layers = []
        self.seen = set()
        cfg = config().arch_config
        with safe_open(str(path), framework="pt", device="cpu") as f:
            info = f.metadata() or {}
            if info.get("model") != "magi2" or not info.get("method", "").startswith("dmd2"):
                raise ValueError("Select a MAGI-2 DMD2 adapter with rank and alpha metadata")
            rank = int(info["lora_rank"])
            if not 1 <= rank <= 256:
                raise ValueError("Unsupported MAGI-2 LoRA rank")
            self.scale = float(strength) * float(info["lora_alpha"]) / rank
            if not isfinite(self.scale) or self.scale <= 0:
                raise ValueError("Invalid DMD2 strength or alpha")
            available = set(f.keys())
            # The v3 edge-stripped release omits all four projections at both ends.
            stripped = info.get("dampen_variant") == "strip_all_L0_1_38_39"
            for i in range(cfg.num_layers):
                if stripped and i in (0, 1, 38, 39):
                    self.layers.append({})
                    continue
                with torch.device("meta"):
                    layer = m.TransformerLayer(cfg, i)
                mlp = "mlp.shared_" if i in cfg.moe_config.moe_layers else "mlp."
                pairs = {}
                for name in ("attention.linear_qkv", "attention.linear_proj",
                             mlp + "gate_up_proj", mlp + "down_proj"):
                    projection = layer.get_submodule(name)
                    prefix = f"block.layers.{i}.{name}"
                    group = (projection.num_modality,) if projection.num_modality > 1 else ()
                    values = []
                    for suffix, dims in (("A", (rank, projection.in_features)),
                                         ("B", (projection.out_features, rank))):
                        key = prefix + ".lora_" + suffix
                        if key not in available:
                            raise ValueError("Missing DMD2 weight " + key)
                        available.remove(key)
                        view = f.get_slice(key)
                        if tuple(view.get_shape()) != group + dims or view.get_dtype() != "BF16":
                            raise ValueError("Incompatible DMD2 tensor " + key)
                        values.append(f.get_tensor(key))
                    pairs[name] = tuple(values)
                self.layers.append(pairs)
            if available:
                raise ValueError("Unexpected DMD2 tensor " + min(available))
        self.total = sum(map(len, self.layers))
        self.active_layers = sum(bool(layer) for layer in self.layers)
        log.info("MAGI-2 DMD2 %s, %d projections, rank %d, scale %g",
                 Path(path).name, self.total, rank, self.scale)

    def bind(self, layer, index, device):
        # The temporary layer owns the device copies, the bank only holds CPU views.
        from . import turing
        dtype = torch.float32 if turing(device) else torch.bfloat16
        for name, (a, b) in self.layers[index].items():
            projection = layer.get_submodule(name)
            projection.dmd2 = _Delta(a.to(device, dtype), b.to(device, dtype), self, (index, name))


class _Delta:
    def __init__(self, a, b, bank, key):
        self.a, self.b = a, b
        self.scale = bank.scale
        self.bank, self.key = bank, key

    def add_(self, out, x, kind):
        a, b = self.a, self.b
        if a.ndim == 3:
            a, b = a[kind], b[kind]
        delta = linear(linear(x.to(a.dtype), a), b)
        if self.scale != 1:
            delta.mul_(self.scale)
        out.add_(delta.to(out.dtype))
        if self.bank is not None:
            seen = self.bank.seen
            if self.key not in seen:
                seen.add(self.key)
                if len(seen) == self.bank.total:
                    log.info("MAGI-2 DMD2 applied %d/%d projections across %d layers",
                             len(seen), self.bank.total, self.bank.active_layers)
            self.bank = None

