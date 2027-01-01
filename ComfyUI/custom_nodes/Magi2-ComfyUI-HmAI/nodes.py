# Modified from mesmerlord/ComfyUI-MAGI2Wrapper (nodes.py) for Magi2-ComfyUI-HmAI, 2026: new node set, model reuse.
"""ComfyUI nodes. Importing the pack never opens checkpoints or initializes CUDA."""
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
    return result


def _choices(kind):
    preferred = _DEFAULTS[kind]
    options = sorted(_models(kind), key=lambda s: (s != preferred, s.casefold()))
    if kind == "text_encoder":
        # Old workflows used the literal folder name even on single-quant installs.
        return (list(dict.fromkeys(["auto", *options, preferred])),)
    # Keep examples openable even before the first download.
    return (options or [preferred],)


def _path(kind, name):
    # Never join a submitted workflow string to a filesystem path.
    options = _models(kind)
    if kind == "text_encoder" and (name == "auto" or (name == "text_encoder" and name not in options)):
        from .backend.encoders import check_files
        if not options:
            raise FileNotFoundError("Install Qwen3.5-27B in models/magi2/text_encoder (see download.py).")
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
                if not (path / "audio_latent_stats.safetensors").is_file():
                    return f"Missing audio_latent_stats.safetensors in {path}"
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
        if not torch.version.hip and torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("MAGI-2 requires BF16 support. Use an NVIDIA Ampere or newer GPU.")
    mm.free_memory(gib * 1024**3, device)
    return device, mm.throw_exception_if_processing_interrupted


CATEGORY = "HmAI/MAGI-2"


def _dimensions():
    return {
        "width": ("INT", {"default": 848, "min": 64, "max": 2048, "step": 16}),
        "height": ("INT", {"default": 480, "min": 64, "max": 2048, "step": 16}),
    }


class HmAIMagi2Loader:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "Pick the MAGI-2 INT4-ConvRot folder. Speed settings are automatic; the weights are read when the sampler runs."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": _choices("model"),
            "keep_in_ram": ("BOOLEAN", {"default": True,
                "tooltip": "Keep the weights in RAM after sampling so the next clip starts at once. Turn off to give the RAM back after every clip."}),
        }, "optional": {
            "vram_gb": ("INT", {"default": -1, "min": -1, "max": 256, "advanced": True,
                "tooltip": "GiB of weights kept in VRAM while sampling. -1 picks it from free VRAM and clip size. Lower it if you run out of VRAM."}),
            "ram_gb": ("INT", {"default": -1, "min": -1, "max": 1024, "advanced": True,
                "tooltip": "GiB of weights kept in RAM. -1 picks it from free RAM. What does not fit is read from disk at every step, which is slow."}),
            "attention": (["auto", "sageattention", "pytorch"], {"default": "auto", "advanced": True,
                "tooltip": "auto uses SageAttention when it is installed and PyTorch attention (slower) when it is not."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        return _check_paths(model=model)

    def load(self, model, keep_in_ram=True, vram_gb=-1, ram_gb=-1, attention="auto"):
        from .backend.weights import inspect_checkpoint

        root = _path("model", model)
        if not (root / "audio_latent_stats.safetensors").is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        return ({"root": root, "files": inspect_checkpoint(root), "keep_in_ram": keep_in_ram,
                 "vram_gb": vram_gb, "ram_gb": ram_gb, "attention": attention},)


class HmAIMagi2TextEncode:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_TEXT",)
    RETURN_NAMES = ("text",)
    FUNCTION = "encode"
    DESCRIPTION = "Encode the prompt with Qwen3.5-27B. Connect references to use ref_1, ref_2, ... in the prompt."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": _choices("text_encoder"),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
        }, "optional": {"references": ("HMAI_MAGI2_REFS",)}}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder=None):
        return _check_paths(text_encoder=text_encoder)

    def encode(self, text_encoder, prompt, references=None):
        from comfy.utils import ProgressBar
        from .backend.text import FEATURE_LAYER, encode_text

        path = _path("text_encoder", text_encoder)
        bundle = references[0] if references else None
        device, interrupt = _prepare(5 if bundle is not None and bundle.has_visual else 3)
        bar = ProgressBar(FEATURE_LAYER + 1)
        return (encode_text(path, prompt, device, interrupt=interrupt, progress=bar.update_absolute,
                            roots=_text_roots(), references=bundle),)


def _fingerprint(*media):
    """Mixed into the seed of clips made from pictures or sounds. With the seed of the clip a picture was cut from,
    the starting noise would match that picture, and the last frames jump to it and burn."""
    import hashlib

    digest = hashlib.sha256()
    for array in media:
        digest.update(array.tobytes())
    return digest.hexdigest()


class HmAIMagi2FirstFrame:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_FRAME",)
    RETURN_NAMES = ("first_frame",)
    FUNCTION = "encode"
    DESCRIPTION = "Center-crop an image and use it as the opening frame. Use the sampler's width and height."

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
        return ((frame, _fingerprint((image[0, :, :, :3].cpu() * 255).round().byte().numpy())),)


class HmAIMagi2References:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_REFS",)
    RETURN_NAMES = ("references",)
    FUNCTION = "encode"
    DESCRIPTION = ("Reference images, one video (2-30 s) and one sound (2-30 s), numbered ref_1, ref_2, ... in that order. "
                   "Connect to both Text Encode and Sampler.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": _choices("vae"), "audio_decoder": _choices("audio_decoder")}, "optional": {
            "images": ("IMAGE", {"tooltip": "Every image in the batch is its own reference."}),
            "image_2": ("IMAGE",),
            "image_3": ("IMAGE",),
            "video": ("VIDEO",),
            "audio": ("AUDIO",),
        }}

    def encode(self, vae, audio_decoder, images=None, image_2=None, image_3=None, video=None, audio=None):
        from comfy.utils import ProgressBar
        from .backend.media import encode_references
        from .backend.references import (append_audio_reference, append_image_references,
                                         append_video_reference, split_groups)

        bundle = None
        for image in (images, image_2, image_3):
            if image is not None:
                bundle = append_image_references(image, previous=bundle)
        if video is not None:
            bundle = append_video_reference(video=video, frames=None, fps=12.5, audio=None,
                                            include_video_audio=True, previous=bundle)
        if audio is not None:
            bundle = append_audio_reference(audio, previous=bundle)
        if bundle is None:
            raise ValueError("Connect at least one image, video or audio reference.")
        vae_path = _path("vae", vae) if bundle.has_visual else None
        audio_path = _path("audio_decoder", audio_decoder) if bundle.has_audio else None
        device, interrupt = _prepare(4)
        bar = ProgressBar(max(1, sum(map(len, split_groups(bundle.groups)[:3]))))
        latents = encode_references(bundle, vae_path, audio_path, device, interrupt=interrupt,
                                    progress=bar.update_absolute)
        interrupt()
        media = [x for g in bundle.groups
                 for x in (g.image, g.video_frames, g.audio and g.audio.waveform.numpy()) if x is not None]
        return ((bundle, latents, _fingerprint(*media)),)


class HmAIMagi2Sampler:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "run"
    DESCRIPTION = "Generate video and sound together. Frees its VRAM when it ends."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("HMAI_MAGI2_MODEL",),
            "text": ("HMAI_MAGI2_TEXT",),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1,
                "tooltip": "Rounds up to the nearest supported frame count."}),
            # A list, not a FLOAT box: ComfyUI shows a FLOAT with step 12.5 without decimals and rounds 12.5 to 13.
            "fps": ([12.5, 25.0], {"default": 12.5, "tooltip": "MAGI-2 makes clips at 12.5 or 25 frames per second."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }, "optional": {
            "first_frame": ("HMAI_MAGI2_FRAME",),
            "references": ("HMAI_MAGI2_REFS",),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None, fps=None):
        if fps is not None and float(fps) not in (12.5, 25.0):
            return "Choose 12.5 or 25 fps."
        return _check_dimensions(width, height)

    def run(self, model, text, width, height, seconds, fps, steps, seed, first_frame=None, references=None):
        from comfy.utils import ProgressBar
        from .backend.references import reference_token_count, validate_reference_latents
        from .backend.sampler import lengths
        from . import engine

        fps = float(fps)
        if fps not in (12.5, 25.0):
            raise ValueError("Choose 12.5 or 25 fps.")
        frame, frame_key = first_frame or (None, "")
        _, latents, refs_key = references or (None, None, "")
        if frame is not None and tuple(frame.shape[-2:]) != (height // 16, width // 16):
            h, w = frame.shape[-2:]
            raise ValueError(f"First frame is {16*w} x {16*h}, sampler is {width} x {height}. "
                             "Use the same size in both nodes.")
        if latents is not None:
            validate_reference_latents(latents)
        t, a = lengths(seconds, fps)
        tokens = t * (height // 16) * (width // 16) + a + len(text) + reference_token_count(latents)
        # The sampler plans around free VRAM, so ask ComfyUI to unload everything it can.
        device, interrupt = _prepare(1024)
        bar = ProgressBar(40 * steps)
        video, audio = engine.run(
            model, tokens, device, text, width, height, seconds, fps, steps, seed,
            first_frame=frame, progress=bar.update_absolute, interrupt=interrupt, references=latents,
            noise_key=frame_key + refs_key)
        return ((video, audio, float(fps), model["root"] / "audio_latent_stats.safetensors"),)


class HmAIMagi2Decode:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "decode"
    DESCRIPTION = "Decode video and stereo sound. Connect all three outputs to Create Video."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("HMAI_MAGI2_SAMPLES",),
            "video_decoder": _choices("video_decoder"),
            "audio_decoder": _choices("audio_decoder"),
            "tile_size": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 32, "advanced": True,
                "tooltip": "0 decodes full frames. Smaller tiles save VRAM; the decoder also shrinks them by itself when VRAM runs out."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, video_decoder=None, audio_decoder=None):
        return _check_paths(video_decoder=video_decoder, audio_decoder=audio_decoder)

    def decode(self, samples, video_decoder, audio_decoder, tile_size=0):
        from comfy.utils import ProgressBar
        from .backend.media import decode_audio, decode_video

        video, audio, fps, stats = samples
        video_path = _path("video_decoder", video_decoder)
        audio_path = _path("audio_decoder", audio_decoder)
        device, interrupt = _prepare(16)
        bar = ProgressBar(1)
        frames = decode_video(video_path, video, fps, device, tile_size=tile_size, interrupt=interrupt,
                              progress=bar.update_absolute)
        interrupt()
        sound = decode_audio(audio_path, stats, audio, device, interrupt=interrupt)
        bar.update(1)
        # The latent audio grid covers a whole number of 1024-sample windows.
        length = round(len(frames) * sound["sample_rate"] / fps)
        sound["waveform"] = sound["waveform"][..., :length].contiguous()
        return frames, sound, fps


_REGISTRY = [
    (HmAIMagi2Loader, "HmAI MAGI-2 Load Model"),
    (HmAIMagi2TextEncode, "HmAI MAGI-2 Text Encode"),
    (HmAIMagi2FirstFrame, "HmAI MAGI-2 First Frame"),
    (HmAIMagi2References, "HmAI MAGI-2 References"),
    (HmAIMagi2Sampler, "HmAI MAGI-2 Sampler"),
    (HmAIMagi2Decode, "HmAI MAGI-2 Decode"),
]
NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: title for cls, title in _REGISTRY}
