"""ComfyUI bindings. Importing the extension never opens checkpoints or initializes CUDA."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from .backend import GENERATION_FPS, audio_stats_path


_DEFAULTS = {
    "model": "MAGI-2-INT4-ConvRot",
    "text_encoder": "text_encoder",
    "video_decoder": "turbo_vae",
    "audio_decoder": "ear_vae.pyt",
    "vae": "Wan2.2_VAE.pth",
}


def _roots():
    import folder_paths

    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2"]))


def _text_roots():
    import folder_paths

    roots = _roots()
    for category in ("text_encoders", "clip"):
        try:
            roots.extend(Path(p) for p in folder_paths.get_folder_paths(category))
        except KeyError:
            pass
    roots.append(Path(folder_paths.models_dir) / "text_encoders")
    return list(dict.fromkeys(roots))


def _sharded_models():
    """Discover the published W4A8 layout without walking unrelated model trees."""
    import folder_paths
    roots = _roots()
    try:
        roots.extend(Path(p) for p in folder_paths.get_folder_paths("diffusion_models"))
    except KeyError:
        pass
    roots.append(Path(folder_paths.models_dir) / "diffusion_models")
    for root in dict.fromkeys(roots):
        if not root.is_dir():
            continue
        if root.name.casefold() == "w4a8_sharded":
            yield root
        yield root / "w4a8_sharded"
        for repo in root.iterdir():
            if repo.name.casefold().startswith("magi") and repo.is_dir():
                yield repo / "w4a8_sharded"


def _models(kind):
    """Match only children of configured roots, including user-installed symlinks."""
    if kind == "text_encoder":
        from .backend.encoders import discover
        return discover(_text_roots())
    result = {}
    for root in _roots():
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if child.name.startswith("."):
                continue
            if kind == "model":
                ok = (child / "model.safetensors.index.json").is_file() and (
                    (child / "audio_latent_stats.safetensors").is_file() or child.name.lower().startswith("magi")
                )
            elif kind == "video_decoder":
                ok = (child / "config.json").is_file() and (child / "model.safetensors").is_file()
            elif kind == "audio_decoder":
                ok = (child.is_file() and child.suffix.lower() == ".pyt") or (
                    child / "pretrained_weight" / "ear_vae_44k.pyt"
                ).is_file()
            elif kind == "vae":
                ok = child.is_file() and child.suffix.lower() == ".pth"
            else:
                raise KeyError(kind)
            if ok:
                result.setdefault(child.name, child)
    if kind == "model":
        for folder in _sharded_models():
            if (folder / "model.safetensors.index.json").is_file() and folder not in result.values():
                label = folder.name
                if label in result:
                    label = f"{folder.parent.name}/{folder.name}"
                result.setdefault(label, folder)
    return result


def _choices(kind):
    preferred = _DEFAULTS[kind]
    options = sorted(_models(kind), key=lambda s: (s != preferred, s.casefold()))
    if kind == "model":
        return (["auto", *(options or [preferred])],)
    if kind == "text_encoder":
        # Old workflows used the literal folder name even on single-quant installs.
        return (list(dict.fromkeys(["auto", *options, preferred])),)
    # Keep examples openable even before the first download.
    return (options or [preferred],)


def _path(kind, name):
    # Never join a submitted workflow string to a filesystem path.
    options = _models(kind)
    if kind == "model" and name == "auto":
        from .backend.weights import inspect_checkpoint
        first_error = None
        for label in sorted(options, key=lambda k: (k != _DEFAULTS[kind], k.casefold())):
            candidate = options[label]
            try:
                audio_stats_path(candidate)
                inspect_checkpoint(candidate)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                if first_error is None:
                    first_error = exc
                continue
            return candidate
        if first_error is not None:
            raise first_error
        raise FileNotFoundError("Install a complete MAGI-2 model under models/magi2, or use w4a8_sharded.")
    if kind == "text_encoder" and (name == "auto" or (name == "text_encoder" and name not in options)):
        from .backend.encoders import check_files
        if not options:
            raise FileNotFoundError("Install Qwen3.5-27B in models/magi2 or models/text_encoders. "
                                    "For a smaller model run download.py --text-only --text-encoder q4_k_m.")
        for candidate in sorted(options, key=lambda k: (k != "text_encoder", k.casefold())):
            try:
                check_files(options[candidate])
            except (OSError, ValueError, KeyError):
                continue
            return options[candidate]
        check_files(next(iter(options.values())))
    if name not in options:
        raise FileNotFoundError(
            f"MAGI-2 {kind} {name!r} was not found. Check the files under "
            f"{', '.join(map(str, _roots()))} and refresh the model list."
        )
    return options[name]


def _check_paths(**names):
    try:
        for kind, name in names.items():
            if name is None:
                continue
            path = _path(kind, name)
            if kind == "model":
                from .backend.weights import inspect_checkpoint
                if name != "auto":
                    audio_stats_path(path)
                    inspect_checkpoint(path)
            if kind == "text_encoder":
                from .backend.encoders import check_files
                check_files(path)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        return str(error)
    return True


def _check_dimensions(width, height):
    for name, value in (("width", width), ("height", height)):
        if value is not None and (not isinstance(value, int) or value % 16 or not 64 <= value <= 2048):
            return f"MAGI-2 {name} must be a multiple of 16 from 64 to 2048. Got {value}."
    return True


def _prepare(gib):
    from comfy import model_management as mm

    mm.throw_exception_if_processing_interrupted()
    device = mm.get_torch_device()
    if getattr(device, "type", None) == "cuda":
        import torch
        if not torch.version.hip and torch.cuda.get_device_capability(device) < (7, 5):
            raise RuntimeError("WF-MAGI2 需要支持 SM75 或更新架构的 NVIDIA 显卡。")
    mm.free_memory(gib * 1024**3, device)
    return device, mm.throw_exception_if_processing_interrupted


def _dimensions():
    return {
        "width": ("INT", {"default": 848, "min": 64, "max": 2048, "step": 16}),
        "height": ("INT", {"default": 480, "min": 64, "max": 2048, "step": 16}),
    }


class MAGI2BlockSwap:
    CATEGORY = "WF-MAGI2 加速节点/生成"
    RETURN_TYPES = ("WFMAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = "Automatically fit packed weights and expert batches to the available memory. Set smaller limits to leave more room for other tasks."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts_per_batch": ("INT", {"default": 0, "min": 0, "max": 128,
                "tooltip": "Zero selects the batch size automatically. A positive value caps the number of experts loaded together."}),
            "token_chunk": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32,
                "tooltip": "Zero selects a chunk size automatically. A positive value caps rows processed together."}),
            "prefetch": ("BOOLEAN", {"default": True,
                "tooltip": "Read the next batch into pinned host memory during GPU work. Disable to save RAM."}),
            "fast_grouped_mm": ("BOOLEAN", {"default": True,
                "tooltip": "Use grouped expert multiplication when supported. Disable to force the PyTorch fallback."}),
        }, "optional": {
            "ram_cache_gb": ("INT", {"default": -1, "min": -1, "max": 512, "step": 1,
                "tooltip": "−1 selects a RAM budget automatically. Zero uses only the OS file cache. Positive values set an upper bound in GiB."}),
            "vram_cache_gb": ("INT", {"default": -1, "min": -1, "max": 256, "step": 1,
                "tooltip": "−1 selects a VRAM budget automatically and skips caching on small GPUs. Zero disables caching. Positive values are limits in GiB."}),
        }}

    def settings(self, experts_per_batch, token_chunk, prefetch, fast_grouped_mm, ram_cache_gb=0, vram_cache_gb=0):
        from .backend.memory import requested_limits

        return (requested_limits(experts_per_batch, token_chunk, prefetch, fast_grouped_mm,
                                 ram_cache_gb, vram_cache_gb),)


class MAGI2ModelLoader:
    CATEGORY = "WF-MAGI2 加速节点/生成"
    RETURN_TYPES = ("WFMAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "auto 自动选择完整模型，优先 INT4-ConvRot。可手选 w4a8_sharded 或 MAGI-2-NVFP4。按本次可用显存和片长安排缓存。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": _choices("model")}, "optional": {
            "swap": ("WFMAGI2_SWAP",),
            "keep_cache": ("BOOLEAN", {"default": False, "label_on": "保留", "label_off": "关闭",
                "tooltip": "Retain the selected RAM and VRAM caches between clips. Only for dedicated machines with spare memory. Clear ComfyUI’s node cache to release them."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        return _check_paths(model=model)

    def load(self, model, swap=None, keep_cache=False):
        from .backend.weights import inspect_checkpoint
        from .backend.memory import requested_limits

        root = _path("model", model)
        audio_stats_path(root)
        swap = swap or requested_limits()
        loaded = (root, swap, inspect_checkpoint(root))
        if keep_cache and (swap.ram_cache_gb or swap.vram_cache_gb):
            from .backend.session import WeightSession
            loaded += (WeightSession(),)
        return (loaded,)


class MAGI2TextEncode:
    CATEGORY = "WF-MAGI2 加速节点/参考素材"
    RETURN_TYPES = ("WFMAGI2_TEXT",)
    RETURN_NAMES = ("text",)
    FUNCTION = "encode"
    DESCRIPTION = "自动选择 Qwen3.5 文本模型。多图可点图片上的 ref 编号插入提示词。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": _choices("text_encoder"),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
        }, "optional": {
            "materials": ("WFMAGI2_MATERIALS",),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder=None):
        return _check_paths(text_encoder=text_encoder)

    def encode(self, text_encoder, prompt, materials=None):
        references = materials.references if materials is not None else None
        from comfy.utils import ProgressBar
        from .backend.text import FEATURE_LAYER
        from .isolated_encode import encode_text

        path = _path("text_encoder", text_encoder)
        visual = bool(getattr(references, "has_visual", False))
        if visual:
            from .backend.text import vision_directory
            try:
                vision_directory(path, _text_roots(), need_video=references.has_video)
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    "参考图片或视频需要 Qwen3.5 视觉组件。已有基础模型请用 ComfyUI 的 Python 运行 "
                    "download.py --r2v-only。只上传一张图且不传视频时，无需额外的 Qwen 视觉组件。"
                ) from error
        reserve = 5 if visual else 3
        device, interrupt = _prepare(reserve)
        bar = ProgressBar(FEATURE_LAYER + 1)
        return (encode_text(path, prompt, device, interrupt=interrupt, progress=bar.update_absolute,
                            roots=_text_roots(), references=references),)


class FrameSource(NamedTuple):
    """Encode once the sampler's actual dimensions are known."""
    image: object
    vae: str


class MAGI2ReferenceInputs:
    CATEGORY = "WF-MAGI2 加速节点/素材"
    RETURN_TYPES = ("WFMAGI2_MATERIALS",)
    RETURN_NAMES = ("materials",)
    FUNCTION = "collect"
    DESCRIPTION = "无素材时文生视频，单图作首帧，2–9 张图全部作参考。视频、独立音频各最多 10 段，每段 2–30 秒，每类合计最多 60 秒。填满自动添一个空位。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"files": ("WFMAGI2_FILES", {"default": "{}"})}}

    @classmethod
    def VALIDATE_INPUTS(cls, files="{}"):
        from .backend.materials import files_in_input
        try:
            files_in_input(files)
        except (ValueError, OSError) as error:
            return str(error)
        return True

    @classmethod
    def IS_CHANGED(cls, files="{}"):
        from .backend.materials import files_in_input
        images, videos, audios, _ = files_in_input(files)
        return tuple((st.st_size, st.st_mtime_ns) for item in (*images, *videos, *audios)
                     for st in (item.stat(),))

    def collect(self, files="{}"):
        from .backend.materials import read_materials
        return (read_materials(files),)


class MAGI2EncodeReferences:
    CATEGORY = "WF-MAGI2 加速节点/参考素材"
    RETURN_TYPES = ("WFMAGI2_REF_LATENTS", "WFMAGI2_FRAME")
    RETURN_NAMES = ("ref_latents", "first_frame")
    FUNCTION = "encode"
    DESCRIPTION = "空输入自动跳过。首帧按采样器宽高编码，图片和视频参考用 Wan，声音参考用 EAR。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": _choices("vae"),
            "audio_decoder": _choices("audio_decoder"),
        }, "optional": {
            "materials": ("WFMAGI2_MATERIALS",),
        }}

    def encode(self, materials=None, vae="Wan2.2_VAE.pth", audio_decoder="ear_vae.pyt"):
        first_frame = materials.first if materials is not None else None
        references = materials.references if materials is not None else None
        frame = FrameSource(first_frame, vae) if first_frame is not None else None
        if references is None:
            return None, frame
        from comfy.utils import ProgressBar
        from .backend.media import encode_references
        from .backend.references import ReferenceBundle, split_groups

        if not isinstance(references, ReferenceBundle):
            raise TypeError(f"Expected material reference bundle, got {type(references).__name__}")
        vae_path = _path("vae", vae) if references.has_visual else None
        audio_path = _path("audio_decoder", audio_decoder) if references.has_audio else None
        images, videos, audios, _ = split_groups(references.groups)
        total = max(1, len(images) + len(videos) + len(audios))
        device, interrupt = _prepare(4)
        bar = ProgressBar(total)
        latents = encode_references(
            references, vae_path, audio_path, device, interrupt=interrupt, progress=bar.update_absolute,
        )
        interrupt()
        return latents, frame


class MAGI2EncodeFrame:
    CATEGORY = "WF-MAGI2 加速节点/参考素材"
    RETURN_TYPES = ("WFMAGI2_FRAME",)
    RETURN_NAMES = ("first_frame",)
    FUNCTION = "encode"
    DESCRIPTION = "Center-crop and encode the first image with the Wan 2.2 VAE. Match the sampler's width and height."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "vae": _choices("vae"), **_dimensions()}}

    @classmethod
    def VALIDATE_INPUTS(cls, vae=None, width=None, height=None):
        dims = _check_dimensions(width, height)
        return _check_paths(vae=vae) if dims is True else dims

    def encode(self, image, vae, width, height):
        from .backend.media import encode_frame

        path = _path("vae", vae)
        device, interrupt = _prepare(4)
        frame = encode_frame(path, image, width, height, device)
        interrupt()
        return (frame,)


class MAGI2Sampler:
    CATEGORY = "WF-MAGI2 加速节点"
    RETURN_TYPES = ("WFMAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "run"
    DESCRIPTION = "自动管理 MAGI-2 读盘和缓存。需要注意力加速时连接 SAGE 或 SOL 节点。720P 分块默认关闭。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("WFMAGI2_MODEL",),
            "text": ("WFMAGI2_TEXT",),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 30.0, "step": 0.1, "precision": 1,
                "tooltip": "自动对齐解码图像与声音。长度取最接近的整帧，实际可生成时长受显存、内存及参考素材量限制。"}),
            "fps": ([20.0, 12.5, 25.0], {"default": 20.0,
                             "tooltip": "原生帧率可选 12.5、20（实验）或 25。工作流默认原生 20 fps。"}),
            "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }, "optional": {
            "first_frame": ("WFMAGI2_FRAME",),
            "ref_latents": ("WFMAGI2_REF_LATENTS", {
                "tooltip": "Optional encoded R2V references from MAGI-2 Encode References.",
            }),
            "tile_720p": ("BOOLEAN", {
                "default": False, "label_on": "开启 · 内存卸载", "label_off": "关闭 · 常规",
                "tooltip": "720P 分块计算（默认关）。短边 ≥720 px 且使用 CUDA 时，将残差存入系统内存，分块送入显卡。节省显存，会增加 RAM 占用和耗时。不会切视频、改分辨率或改变 VAE 解码设置。"}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None, fps=None):
        if fps is not None and fps not in GENERATION_FPS:
            return "Choose 12.5, 20 (experimental), or 25 fps."
        return _check_dimensions(width, height)

    @staticmethod
    def _release(label):
        import gc
        import logging
        import time
        import psutil
        import torch
        from comfy import model_management as mm

        start = time.perf_counter()
        dev = mm.get_torch_device()
        def reserved():
            return torch.cuda.memory_reserved(dev) / 1024**2 if dev.type == "cuda" else 0
        before = reserved()
        gc.collect()
        mm.soft_empty_cache(force=True)
        logging.getLogger(__name__).info(
            "MAGI-2 %s | torch reserved %.0f -> %.0f MiB, available RAM %.2f GiB, release %.2f s",
            label, before, reserved(), psutil.virtual_memory().available / 1024**3, time.perf_counter() - start)

    def run(self, model, text, width, height, seconds, fps, steps, seed,
            first_frame=None, ref_latents=None, release_between_stages=True, expert_io="auto",
            expand_cache=True, attention_mode="nodes", tile_720p=False):
        from time import perf_counter
        from .backend.auto_accel import clip_options
        from .backend.finish import frame_count, run_stats
        started = perf_counter()
        from comfy.utils import ProgressBar
        from .backend.references import reference_token_count, validate_reference_latents
        from .backend.sampler import lengths, sample
        from .backend.memory import activation_reserve, plan_clip

        root, swap, files = model[:3]
        session = model[3] if len(model) > 3 else None
        if fps not in GENERATION_FPS:
            raise ValueError("Choose 12.5, 20 (experimental), or 25 fps.")
        if isinstance(first_frame, FrameSource):
            first_frame, = MAGI2EncodeFrame().encode(first_frame.image, first_frame.vae, width, height)
        if first_frame is not None and tuple(first_frame.shape[-2:]) != (height // 16, width // 16):
            h, w = first_frame.shape[-2:]
            raise ValueError(f"First frame is {16*w} × {16*h}, sampler is {width} × {height}. "
                             "Use matching dimensions in Encode First Frame and Sampler.")
        if ref_latents is not None:
            validate_reference_latents(ref_latents)
        t, a = lengths(seconds, fps)
        ref_tokens = reference_token_count(ref_latents)
        tokens = t * (height // 16) * (width // 16) + a + len(text) + ref_tokens
        release = release_between_stages and session is None
        if release:
            self._release("encoding -> sampling")
        device, interrupt = _prepare(activation_reserve(tokens))
        grid = (t, height // 16, width // 16)
        with clip_options(swap, device, grid, tokens, steps, first_frame is not None, session is not None,
                          expert_io=expert_io, expand_cache=expand_cache, attention_mode=attention_mode,
                          tile_720p=tile_720p) as options:
            stats = options.expert_stats
            if stats is not None and stats.io.enabled and stats.layers:
                stats.io.check_format(files[stats.layers[0] + 1])
                stats.expand_cache &= stats.io.enabled
            planned = plan_clip(options, tokens, device, session)
            bar = ProgressBar(40 * steps)
            video, audio = sample(
                root, planned, text, width, height, seconds, fps, steps, seed, device,
                first_frame=first_frame, progress=bar.update_absolute, interrupt=interrupt,
                files=files, session=session, references=ref_latents,
            )
        if release:
            self._release("sampling -> decoding")
        count = frame_count(seconds, fps)
        stats = run_stats(planned, count, fps, perf_counter() - started)
        result = (video, audio, float(fps), audio_stats_path(root), count)
        return {"ui": {"wf_magi2_run": [stats]}, "result": (result,)}


class _MAGI2AttentionNode:
    CATEGORY = "WF-MAGI2 加速节点"
    RETURN_TYPES = ("WFMAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("WFMAGI2_MODEL",), "enabled": ("BOOLEAN", {"default": True, "label_on": "已选用", "label_off": "关闭",
                "tooltip": "启用后会先检查兼容性。关掉本节点，保留其他加速与基础缓存。"})}}

    def apply(self, model, enabled=True):
        from dataclasses import replace
        root, options, *rest = model
        return ((root, replace(options, **{self.flag: bool(enabled)}), *rest),)


class MAGI2SageAttention(_MAGI2AttentionNode):
    flag = "sage_fp8"
    DESCRIPTION = "SAGE 自动匹配计算精度。30 系尝试 FP16，40 系、50 系优先 FP8。与 SOL 同时可用时负责首尾步。不兼容时保留基础加速。"


class MAGI2SOLAttention(_MAGI2AttentionNode):
    flag = "sol"
    DESCRIPTION = "SOL。仅在中间步使用稀疏注意力。需要带 SOL CUDA 算子的 comfy-kitchen。关闭或旁路即可停用。"


class MAGI2DMD2LoRA:
    CATEGORY = "WF-MAGI2 加速节点"
    RETURN_TYPES = ("WFMAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "MAGI-2 DMD2 only. 1.0 applies the adapter, 0 bypasses it. The local DMD2 workflows use 4 or 6 steps."

    @staticmethod
    def names():
        import folder_paths
        return [n for n in folder_paths.get_filename_list("loras")
                if Path(n).name.lower().startswith("magi2_dmd2_") and n.lower().endswith(".safetensors")]

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("WFMAGI2_MODEL",),
            "lora_name": (cls.names(),),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
        }}

    @classmethod
    def _file(cls, name):
        import folder_paths
        if name not in cls.names():
            raise ValueError("Select a MAGI-2 DMD2 .safetensors file under models/loras")
        return Path(folder_paths.get_full_path_or_raise("loras", name))

    @classmethod
    def IS_CHANGED(cls, lora_name, strength, **kwargs):
        if not strength:
            return 0
        st = cls._file(lora_name).stat()
        return f"{st.st_mtime_ns}:{st.st_size}"

    def load(self, model, lora_name, strength):
        from dataclasses import replace
        from .backend.weights import Swap
        from .backend.dmd2 import DMD2

        if not isinstance(model, tuple) or len(model) not in (3, 4) or not isinstance(model[1], Swap):
            raise TypeError("请连接 WF-MAGI2 的「模型加载」节点（WFMAGI2ModelLoader）。")
        if not strength:
            return (model,)
        root, swap, files, *session = model
        if swap.dmd2 is not None:
            raise ValueError("Connect only one DMD2 adapter at a time")
        adapter = DMD2(self._file(lora_name), strength)
        return ((root, replace(swap, dmd2=adapter), files, *session),)


class MAGI2StagedSampler(MAGI2Sampler):
    DESCRIPTION = "Release unused memory after encoding and sampling. Only CPU features and latents cross boundaries."

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"]["steps"][1]["default"] = 8
        tile = inputs["optional"].pop("tile_720p")  # append after legacy widgets
        inputs["optional"]["release_between_stages"] = ("BOOLEAN", {
            "default": True, "tooltip": "Release unused CUDA buffers between stages. Keep the model loader cache off."})
        inputs["optional"]["expert_io"] = (["auto", "standard", "nvme", "nvme_hot", "nvme_dynamic"], {
            "default": "auto", "tooltip": "auto 按平台和预取设置选择，Windows INT4-ConvRot、W4A8、NVFP4 默认尝试动态缓存。 nvme streams packed batches. nvme_hot holds first-step expert groups. nvme_dynamic protects common matrices, then ranks expert groups by actual use between steps."})
        inputs["optional"]["expand_cache"] = ("BOOLEAN", {
            "default": True, "tooltip": "显存和内存缓存按实际余量规划。允许小显存短片使用更多余量，仍受手动上限限制。"})
        inputs["optional"]["attention_mode"] = (["nodes", "native", "sage_fp8", "sage_fp8_sol", "sage_fp16", "sol"], {
            "default": "nodes",
            "tooltip": "nodes 跟随上游 SAGE / SOL 节点，无节点时使用原生注意力。其他选项仅为兼容旧工作流，会覆盖节点设置。native 仅使用基础加速。sage_fp8_sol 用 Sage FP8 计算首尾步、SOL 计算中间步。sol 只在中间步加速。sage_fp16 和 sage_fp8 是全程量化注意力。实验档可能改变动作、细节和声音，仅限无 LoRA、keep_cache 关闭。"})
        inputs["optional"]["tile_720p"] = tile
        return inputs


class MAGI2Decode:
    CATEGORY = "WF-MAGI2 加速节点"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "VIDEO")
    RETURN_NAMES = ("images", "audio", "fps", "video")
    FUNCTION = "decode"
    DESCRIPTION = "按目标帧数对齐原片与声音。将 video 接到保存视频。原生帧率取自采样器。此处 tile_size 仅控制解码。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("WFMAGI2_SAMPLES",),
            "video_decoder": _choices("video_decoder"),
            "audio_decoder": _choices("audio_decoder"),
            "tile_size": ("INT", {"default": 512, "min": 0, "max": 2048, "step": 32,
                "tooltip": "Output tile size in pixels. Smaller tiles save VRAM. Zero starts with a full frame. The decoder retries smaller tiles on GPU memory errors."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, video_decoder=None, audio_decoder=None, tile_size=None):
        if tile_size is not None and (not isinstance(tile_size, int) or tile_size % 16 or tile_size == 16
                                      or not 0 <= tile_size <= 2048):
            return "Choose 0 for full-frame decoding or a multiple of 16 from 32 to 2048."
        return _check_paths(video_decoder=video_decoder, audio_decoder=audio_decoder)

    def decode(self, samples, video_decoder, audio_decoder, tile_size):
        from comfy.utils import ProgressBar
        from .backend.media import decode_audio, decode_video

        from .backend.finish import finish

        video, audio, fps, stats, count = samples
        video_path = _path("video_decoder", video_decoder)
        audio_path = _path("audio_decoder", audio_decoder)
        device, interrupt = _prepare(4)
        bar = ProgressBar(1)
        frames = decode_video(video_path, video, fps, device, tile_size=tile_size, interrupt=interrupt,
                              progress=bar.update_absolute)
        interrupt()
        sound = decode_audio(audio_path, stats, audio, device, interrupt=interrupt)
        bar.update(1)
        return finish(frames, sound, fps, count)


# Separate IDs and internal socket types allow installation alongside the upstream wrapper.
_REGISTRY = [
    (MAGI2BlockSwap, "分层缓存与预取", "高级设置"),
    (MAGI2ModelLoader, "模型加载", "生成"),
    (MAGI2SageAttention, "SAGE", "加速"),
    (MAGI2SOLAttention, "SOL", "加速"),
    (MAGI2DMD2LoRA, "DMD2 LoRA", "高级设置"),
    (MAGI2StagedSampler, "高级采样器", "高级设置"),
    (MAGI2TextEncode, "提示词编码", "生成"),
    (MAGI2ReferenceInputs, "素材输入", "素材"),
    (MAGI2EncodeReferences, "素材编码", "素材"),
    (MAGI2Sampler, "视频采样", "生成"),
    (MAGI2Decode, "视听解码", "成片"),
]
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for cls, title, category in _REGISTRY:
    cls.CATEGORY = "WF-MAGI2 加速节点/" + category
    name = "WF" + cls.__name__
    NODE_CLASS_MAPPINGS[name] = cls
    NODE_DISPLAY_NAME_MAPPINGS[name] = "WF-MAGI2  " + title
