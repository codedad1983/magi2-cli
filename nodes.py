"""ComfyUI bindings. Importing the extension never opens checkpoints or initializes CUDA."""
from __future__ import annotations

from pathlib import Path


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


def _models(kind):
    """Match only children of configured roots, including user-installed symlinks."""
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
            elif kind == "text_encoder":
                ok = (child / "config.json").is_file() and (child / "tokenizer.json").is_file()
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
    return result


def _choices(kind):
    preferred = _DEFAULTS[kind]
    options = sorted(_models(kind), key=lambda s: (s != preferred, s.casefold()))
    # Keep examples openable even before the first download.
    return (options or [preferred],)


def _path(kind, name):
    # Never join a submitted workflow string to a filesystem path.
    options = _models(kind)
    if name not in options:
        raise FileNotFoundError(
            f"MAGI-2 {kind} {name!r} was not found. Check the files under "
            f"{', '.join(map(str, _roots()))} and refresh the model list."
        )
    return options[name]


def _prepare(gib):
    from comfy import model_management as mm

    mm.throw_exception_if_processing_interrupted()
    device = mm.get_torch_device()
    mm.free_memory(gib * 1024**3, device)
    return device, mm.throw_exception_if_processing_interrupted


def _dimensions():
    return {
        "width": ("INT", {"default": 640, "min": 64, "max": 2048, "step": 16}),
        "height": ("INT", {"default": 352, "min": 64, "max": 2048, "step": 16}),
    }


class MAGI2BlockSwap:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = "Stream expert batches from disk. Smaller batches and token chunks reduce peak memory."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts_per_batch": ("INT", {"default": 16, "min": 1, "max": 128,
                "tooltip": "Number of experts to unpack at once. Lower this if the sampler runs out of VRAM."}),
            "token_chunk": ("INT", {"default": 512, "min": 32, "max": 16384, "step": 32,
                "tooltip": "Rows processed together in memory-intensive operations."}),
            "prefetch": ("BOOLEAN", {"default": True,
                "tooltip": "Read the next batch into pinned host memory during GPU work. Disable to save RAM."}),
            "fast_grouped_mm": ("BOOLEAN", {"default": True,
                "tooltip": "Use grouped expert multiplication when supported. Disable to force the PyTorch fallback."}),
        }, "optional": {
            "ram_cache_gb": ("INT", {"default": 0, "min": 0, "max": 512, "step": 1,
                "tooltip": "Keep up to this many GiB of packed weights in system RAM for the current video. Zero uses the operating system file cache only."}),
            "vram_cache_gb": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1,
                "tooltip": "Keep packed weights in spare GPU memory during sampling. Leave zero on smaller cards. Allow at least 8 GiB for inference."}),
        }}

    def settings(self, experts_per_batch, token_chunk, prefetch, fast_grouped_mm, ram_cache_gb=0, vram_cache_gb=0):
        from .backend.weights import Swap

        return (Swap(experts_per_batch, token_chunk, prefetch, fast_grouped_mm, ram_cache_gb, vram_cache_gb),)


class MAGI2ModelLoader:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "Check the selected MAGI-2 transformer shards. Weight data is read on demand by the sampler."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": _choices("model")}, "optional": {"swap": ("MAGI2_SWAP",)}}

    def load(self, model, swap=None):
        from .backend.weights import Swap, inspect_checkpoint

        root = _path("model", model)
        if not (root / "audio_latent_stats.safetensors").is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        inspect_checkpoint(root)
        return ((root, swap or Swap()),)


class MAGI2TextEncode:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_TEXT",)
    RETURN_NAMES = ("text",)
    FUNCTION = "encode"
    DESCRIPTION = "Encode the prompt with Qwen3.5-27B one layer at a time. Include the action, camera and sound."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": _choices("text_encoder"),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
        }}

    def encode(self, text_encoder, prompt):
        from .backend.text import encode_text

        path = _path("text_encoder", text_encoder)
        device, interrupt = _prepare(3)
        return (encode_text(path, prompt, device, interrupt=interrupt),)


class MAGI2EncodeFrame:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_FRAME",)
    RETURN_NAMES = ("first_frame",)
    FUNCTION = "encode"
    DESCRIPTION = "Crop and encode the first image with the Wan 2.2 VAE. Match the sampler's width and height."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "vae": _choices("vae"), **_dimensions()}}

    def encode(self, image, vae, width, height):
        from .backend.media import encode_frame

        path = _path("vae", vae)
        device, interrupt = _prepare(4)
        frame = encode_frame(path, image, width, height, device)
        interrupt()
        return (frame,)


class MAGI2Sampler:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "run"
    DESCRIPTION = "Generate video and audio latents together. An optional first frame fixes the opening image."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "text": ("MAGI2_TEXT",),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1,
                "tooltip": "Clip length rounds up to the nearest supported frame count."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 12.5, "max": 25.0, "step": 12.5, "round": 0.1}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }, "optional": {"first_frame": ("MAGI2_FRAME",)}}

    def run(self, model, text, width, height, seconds, fps, steps, seed, first_frame=None):
        from comfy.utils import ProgressBar
        from .backend.sampler import sample

        root, swap = model
        if fps not in (12.5, 25.0):
            raise ValueError("Choose 12.5 or 25 fps.")
        if first_frame is not None and tuple(first_frame.shape[-2:]) != (height // 16, width // 16):
            raise ValueError("Match the width and height in MAGI-2 Encode First Frame and MAGI-2 Sampler.")
        device, interrupt = _prepare(8 + swap.vram_cache_gb)
        bar = ProgressBar(40 * steps)
        video, audio = sample(
            root, swap, text, width, height, seconds, fps, steps, seed, device,
            first_frame=first_frame, progress=bar.update_absolute, interrupt=interrupt,
        )
        return ((video, audio, float(fps), root / "audio_latent_stats.safetensors"),)


class MAGI2Decode:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "decode"
    DESCRIPTION = "Decode video and stereo sound in separate stages. Connect all three outputs to Create Video."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("MAGI2_SAMPLES",),
            "video_decoder": _choices("video_decoder"),
            "audio_decoder": _choices("audio_decoder"),
            "tile_size": ("INT", {"default": 512, "min": 0, "max": 2048, "step": 32,
                "tooltip": "Output tile size in pixels. Smaller tiles save VRAM. Zero decodes the full width."}),
        }}

    def decode(self, samples, video_decoder, audio_decoder, tile_size):
        from .backend.media import decode_audio, decode_video

        video, audio, fps, stats = samples
        video_path = _path("video_decoder", video_decoder)
        audio_path = _path("audio_decoder", audio_decoder)
        device, interrupt = _prepare(4)
        frames = decode_video(video_path, video, fps, device, tile_size=tile_size, interrupt=interrupt)
        interrupt()
        sound = decode_audio(audio_path, stats, audio, device, interrupt=interrupt)
        # The latent audio grid covers a whole number of 1024-sample windows.
        length = round(len(frames) * sound["sample_rate"] / fps)
        sound["waveform"] = sound["waveform"][..., :length].contiguous()
        return frames, sound, fps


_REGISTRY = [
    (MAGI2BlockSwap, "MAGI-2 Block Swap"),
    (MAGI2ModelLoader, "MAGI-2 Load Model"),
    (MAGI2TextEncode, "MAGI-2 Text Encode"),
    (MAGI2EncodeFrame, "MAGI-2 Encode First Frame"),
    (MAGI2Sampler, "MAGI-2 Sampler"),
    (MAGI2Decode, "MAGI-2 Decode Video and Audio"),
]
NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: title for cls, title in _REGISTRY}
