"""Runtime-only integration shims for the pristine upstream MAGI-2-ComfyUI backend.

Nothing under ``ComfyUI/custom_nodes/MAGI-2-ComfyUI/backend`` is edited: every adaptation needed by this CLI lives here and
is applied with monkey-patching after the upstream modules are imported.

Shims
-----
1. Qwen3.5-27B ``int8_tensorwise`` + ConvRot checkpoints: upstream ignores the ``convrot`` marker for
   INT8 weights.  We bind those linears to ``(x @ H) @ W_rot.T`` instead.
2. Single-file ``ear_vae_44k.pyt``: upstream expects ``<dir>/pretrained_weight/ear_vae_44k.pyt``.
   We accept the file itself and wrap it in a path adapter so upstream's audio-dir derivation works.
3. Wan2.2 VAE ``.safetensors``: upstream's loader only calls ``torch.load``.  We add a safetensors branch.
4. Streaming wrapper telemetry: a subclass counts VRAM / RAM / NVMe layer hits and fills without
   touching ``w4a8_ops.py``; the last snapshot is available as
   ``StreamingMagi2Wrapper.last_tier_stats`` after ``sample_latents`` returns.

Upstream is pinned to commit ff1651ba0ff699a66b2719bc91eee39fe4ee9bf3 (see ``upstream_baseline.json``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from upstream import ensure_upstream_path

ensure_upstream_path()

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


def install() -> None:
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
