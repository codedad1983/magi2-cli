"""Shared runtime-only shims for the pristine MAGI-2 upstream backends.

``MAGI-2-ComfyUI`` (``cli_alisson.py``) and ``ComfyUI-MAGI2-Atomic`` (``cli_atomic.py``) share the
same ``backend`` package layout, so one set of idempotent monkey-patches covers both.  No upstream
file is ever edited on disk; callers put their upstream root on ``sys.path`` before installing.

Patches:
  1. Qwen3.5-27B ``int8_tensorwise`` + ConvRot text encoder (honours the ``convrot`` marker).
  2. Single-file ``ear_vae_44k.pyt`` audio decoder (directory layout still works).
  3. Wan2.2 VAE loaded from ``.safetensors``.
  4. Optional Qwen3.5 vision ``rotary_emb`` rebuild for newer transformers (cli_atomic.py).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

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


def patch_qwen_convrot() -> None:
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


def patch_audio_vae_direct_file() -> None:
    import torch
    from backend.native import ear_vae as emod

    cls = emod.AudioVAE
    if getattr(cls, "_magi2_cli_direct_file_patched", False):
        return
    orig_init = cls.__init__

    def __init__(self, model_dir: str, stats_path: str, device):
        # Only the direct-file / flat layouts differ from upstream, which expects
        # <model_dir>/pretrained_weight/ear_vae_44k.pyt.
        p = Path(str(model_dir))
        candidates = [p] if p.is_file() else [
            p / "pretrained_weight" / "ear_vae_44k.pyt",
            p / "ear_vae_44k.pyt",
            p / "ear_vae" / "ear_vae_44k.pyt",
        ]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            orig_init(self, model_dir, stats_path, device)
            return
        self.device = device
        self.vae = emod.EAR_VAE()
        self.vae.load_state_dict(torch.load(str(found), map_location="cpu", weights_only=False))
        self.vae.to(device).eval().requires_grad_(False)
        loader = getattr(emod, "load_tensors", None) or getattr(emod, "load_file", None)
        if loader is None:
            from safetensors.torch import load_file as loader
        stats = loader(stats_path)
        self.mean = stats["mean"].float().to(device).view(1, -1, 1)
        self.std = stats["std"].float().to(device).view(1, -1, 1)

    cls.__init__ = __init__
    cls._magi2_cli_direct_file_patched = True


# --------------------------------------------------------------------------------------
# 3. Wan2.2 VAE .safetensors
# --------------------------------------------------------------------------------------

def patch_wan_vae_safetensors() -> None:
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
            dim=dim, z_dim=z_dim, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
            attn_scales=[], temporal_downsample=[True, True, True], dropout=0.0,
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
# 4. Qwen3.5 vision rotary embedding attribute (cli_atomic.py)
# --------------------------------------------------------------------------------------

def patch_qwen_visual_rotary() -> None:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding
    from backend import qwen_w4a8 as qmod

    text_cls = qmod.W4A8JointTextEncoder
    if getattr(text_cls, "_magi2_cli_visual_rotary_patched", False):
        return
    orig_text_init = text_cls.__init__

    def _text_init(self, *args, **kwargs):
        orig_text_init(self, *args, **kwargs)
        visual = getattr(self.model, "visual", None)
        if visual is not None and hasattr(visual, "rotary_emb"):
            visual.rotary_emb = Qwen3_5VisionRotaryEmbedding(self.model.config.vision_config).to(self.device)

    text_cls.__init__ = _text_init
    text_cls._magi2_cli_visual_rotary_patched = True


def install_compat(*, visual_rotary: bool = False) -> None:
    """Apply the shared runtime shims once per process.  Upstream source files stay byte-identical."""
    global _INSTALLED
    if _INSTALLED:
        return
    patch_qwen_convrot()
    patch_audio_vae_direct_file()
    patch_wan_vae_safetensors()
    if visual_rotary:
        patch_qwen_visual_rotary()
    _INSTALLED = True
