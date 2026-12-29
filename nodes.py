"""The four nodes: Load Model, Text Encode, Sampler, Decode. Loading this file opens no model and does not touch the card."""
import logging
from pathlib import Path

log = logging.getLogger("MAGI-2 Home")
HERE = Path(__file__).parent
EXPERTS, TRUNK, QWEN = "magi2_experts_1bit.safetensors", "magi2_trunk_int8.safetensors", "qwen3.5_27b_w4a8_int.safetensors"          # shown when nothing is installed yet
STILL = 2                                                                     # frames at the end of every clip that nearly stand still
DOWNLOAD = "https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit"


def _roots():
    """ComfyUI/models/magi2 and every 'magi2' folder of extra_model_paths.yaml."""
    import folder_paths
    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2"]))


def _found(kind):
    """Name -> path of the installed experts or trunk files: first those in models/diffusion_models, with their subfolders, then those in
    models/magi2. Of the experts, the 1-bit file stands for all three. Links to another SSD work."""
    import folder_paths
    word, result = "experts_1bit" if kind == "experts" else "trunk", {}
    fits = lambda name: name.lower().endswith(".safetensors") and word in name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for name in folder_paths.get_filename_list("diffusion_models"):
        path = folder_paths.get_full_path("diffusion_models", name) if fits(name) else None
        if path:
            result[name] = Path(path)
    for root in _roots():
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            inside = sorted(child.iterdir()) if child.is_dir() and not child.name.startswith(".") else []
            for path in (child, *inside):
                planes = kind == "experts" and (path / "planes.bin").is_file() and (path / "index.json").is_file()       # as our converter writes it
                if planes or (path.is_file() and fits(path.name)):
                    result.setdefault(path.relative_to(root).as_posix(), path)
    return result


def _names(kind):
    return (list(_found(kind)) or [EXPERTS if kind == "experts" else TRUNK],)


def _path(kind, name):
    """Only what _found() lists: a name from a workflow file is never used as a path. For the experts, the paths of the three files."""
    import folder_paths
    found = _found(kind)
    if name not in found:
        folders = folder_paths.get_folder_paths("diffusion_models")      # the first may be the older name, models/unet
        where, get = next((p for p in folders if Path(p).name == "diffusion_models"), folders[0]), f"download it from {DOWNLOAD}, with the two 2-bit files," if kind == "experts" else f"download it from {DOWNLOAD}"
        raise FileNotFoundError(f"{name} was not found: {get} and put it in {where}, then refresh the page.")
    path = found[name]
    if kind != "experts" or path.is_dir():
        return path
    from .engine.pieces import partners
    result = [str(path)]
    for other in partners(path)[1:]:                                 # beside the first, or in any other folder that ComfyUI knows
        others = [n for n in folder_paths.get_filename_list("diffusion_models") if Path(n).name == Path(other).name]
        result.append(other if Path(other).is_file() else folder_paths.get_full_path("diffusion_models", others[0]) if others else None)
    if result[1] is None:
        raise FileNotFoundError(f"{Path(partners(path)[1]).name} was not found: download it from {DOWNLOAD} and put it beside {name}.")
    return result


def _part(name, what):
    """A file of models/magi2 with a fixed name."""
    for root in _roots():
        if (root / name).exists():
            return root / name
    raise FileNotFoundError(f"{name} was not found: it {what}. Download https://huggingface.co/earlab/EAR_VAE/resolve/main/pretrained_weight/ear_vae_44k.pyt and save it as {_roots()[-1] / name}.")


def _texts():
    """The text encoder's files that fit, the one we use first."""
    import folder_paths
    names = [n for n in folder_paths.get_filename_list("text_encoders") if "qwen3.5" in n.lower() and "27b" in n.lower() and n.endswith(".safetensors")]
    return sorted(names, key=lambda n: ("w4a8" not in n.lower(), n)) or [QWEN]


def _empty_card():
    """Moves ComfyUI's models off the card."""
    import gc
    from comfy import model_management as mm
    mm.throw_exception_if_processing_interrupted()
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    return mm


def _picture(clean):
    """A small picture of the clip's middle, straight from the latents: cheap, and good enough to see what it becomes."""
    import torch
    from PIL import Image
    from comfy.latent_formats import Wan22
    x = clean[:, clean.shape[1] // 2].float().cpu()                  # normalised like ComfyUI's own Wan 2.2 latents
    factors, bias = torch.tensor(Wan22.latent_rgb_factors), torch.tensor(Wan22.latent_rgb_factors_bias)
    rgb = torch.einsum("chw,cr->hwr", x, factors) + bias
    return Image.fromarray(((rgb + 1) / 2).clamp(0, 1).mul(255).byte().numpy())


def _embedding(text):
    """[tokens, 5120] from ComfyUI's CONDITIONING, or from the text nodes of ComfyUI-MAGI2Wrapper (a tensor) and MAGI-2-ComfyUI (a dict)."""
    many = "This sampler makes one clip from one prompt. Connect a single prompt."
    if isinstance(text, dict):
        if len(text.get("texts") or ()) > 1:
            raise ValueError(many)
        return text["text"]
    if isinstance(text, (list, tuple)):
        if len(text) != 1 or len(text[0][0]) != 1:
            raise ValueError(many)
        return text[0][0][0]
    return text


def _latent_frame(first_frame, vae, width, height):
    """A picture -> [48, 1, height / 16, width / 16], normalised. Encoded frames of the other MAGI-2 packs pass through."""
    if first_frame is None or first_frame.shape[-1] not in (3, 4) or first_frame.shape[0] == 48 and first_frame.shape[1] == 1:
        return first_frame
    from comfy.latent_formats import Wan22
    from comfy.utils import common_upscale
    if vae is None:
        raise ValueError(NEEDS_VAE)
    picture = common_upscale(first_frame[:1, :, :, :3].movedim(-1, 1), width, height, "lanczos", "center").movedim(1, -1)
    latent = vae.encode(picture)
    if latent.ndim != 5 or latent.shape[1] != 48:
        raise ValueError(WRONG_VAE)
    return Wan22().process_in(latent.float().cpu())[0]


NEEDS_VAE = "A picture in first_frame needs a VAE: connect 'Load VAE' with wan2.2_vae.safetensors."
WRONG_VAE = "This VAE does not fit. Load wan2.2_vae.safetensors."


class MAGI2HomeLoadModel:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Sampler', which loads it.",)
    FUNCTION = "load"
    DESCRIPTION = "Chooses the files and the memory for the full MAGI-2."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts": (*_names("experts"), {"tooltip": "96% of the model. Choose the 1-bit file; the two 2-bit files are found beside it. Read during every step: keep them on your fastest SSD."}),
            "trunk": (*_names("trunk"), {"tooltip": "The other 4% of the model."}),
            "ram_gb": ("INT", {"default": 0, "min": 0, "max": 1024, "tooltip": "RAM for the experts, in GB. More is faster. 0: all that is free, minus room for the rest of the PC. It stays reserved for the next clip. Lower it if other programs run out of RAM."}),
            "trunk_layers": ("INT", {"default": -1, "min": -1, "max": 40, "advanced": True, "tooltip": "How many of the trunk's 40 layers stay on the card. The others wait in RAM. -1: as many as fit."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, experts):                               # ComfyUI repeats the message for every argument named here
        from comfy import model_management as mm
        from .engine.settings import SetupError, check_card
        try:
            check_card(mm.get_torch_device())                        # first: nobody should download 220 GB for a PC that cannot run it
        except SetupError as e:
            return str(e)
        missing = []
        for kind, name in (("experts", experts), ("trunk", _names("trunk")[0][0])):
            try:
                _path(kind, name)
            except (RuntimeError, FileNotFoundError) as e:
                missing.append(str(e))
        return " ".join(missing) or True

    def load(self, experts, trunk, ram_gb, trunk_layers):
        return (dict(experts=_path("experts", experts), trunk=_path("trunk", trunk), ram_gb=ram_gb or None, trunk_layers=None if trunk_layers < 0 else trunk_layers),)


class MAGI2HomeTextEncode:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("text",)
    OUTPUT_TOOLTIPS = ("The encoded prompt.",)
    FUNCTION = "encode"
    DESCRIPTION = "Encodes the prompt with Qwen3.5-27B, one layer at a time: about 1 GB of the card, almost no RAM."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": (_texts(), {"tooltip": "Qwen3.5-27B, from models/text_encoders."}),
            "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip": "What happens, one thing after the other. What the camera does. What one hears."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder):
        import folder_paths
        if folder_paths.get_full_path("text_encoders", text_encoder) is None:
            return f"{text_encoder} was not found: download it from https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI and put it in {folder_paths.get_folder_paths('text_encoders')[0]}, then refresh the page."
        return True

    def encode(self, text_encoder, prompt, node_id=None):
        import folder_paths
        from comfy.utils import ProgressBar
        from .engine.text import encode
        path, mm = folder_paths.get_full_path_or_raise("text_encoders", text_encoder), _empty_card()
        bar = ProgressBar(1, node_id=node_id)
        try:
            text = encode(path, prompt, mm.get_torch_device(), mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total))
            return ([[text[None], {}]],)
        finally:
            mm.soft_empty_cache()


class MAGI2HomeSampler:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("LATENT", "MAGI2_SAMPLES")
    RETURN_NAMES = ("latent", "samples")
    OUTPUT_TOOLTIPS = ("The video alone, for ComfyUI's own latent nodes and 'VAE Decode' with the Wan 2.2 VAE.", "Video and sound, for 'MAGI-2 Home Decode'.")
    FUNCTION = "sample"
    DESCRIPTION = "Generates video and sound together from a text, and from a first picture if you connect one."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "text": ("CONDITIONING,MAGI2_TEXT,MAGI2_COND", {"lazy": True}),       # see check_lazy_status
            "width": ("INT", {"default": 896, "min": 64, "max": 2048, "step": 16, "tooltip": "In pixels. 896 x 512 is the size we tested most. Larger needs more of the card's memory."}),
            "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 16}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1, "tooltip": "Rounded up to the next length the model can make."}),
            "fps": ([12.5, 25.0], {"default": 12.5, "tooltip": "Frames per second. 25 doubles the frames to compute."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100, "tooltip": "The model is made for 16. Fewer are for quick tests. Not used if sigmas is connected."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "quality": (["fast", "balanced", "best"], {"default": "balanced", "tooltip": "How precisely the experts are read, in bits per weight, at least. fast: 1.4, judged in two scenes only. "
                                                                                        "balanced: 1.58. best: 2.25, reads 40% more. A fast SSD or more RAM adds bits at no cost in time. Not used if bits is set."}),
            "bits": ("STRING", {"default": "auto", "advanced": True, "tooltip": "Bits per weight from 1.4 to 4 (the first step then takes 1), or a plan for all steps such as 1*1+2.25*15. To repeat a clip, use the plan from the log."}),
            "video_shift": ("FLOAT", {"default": 7.0, "min": 0.1, "max": 100.0, "step": 0.1, "advanced": True, "tooltip": "Higher: more steps at high noise."}),
            "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 100.0, "step": 0.1, "advanced": True, "tooltip": "The same for the sound."}),
        }, "optional": {
            "first_frame": ("IMAGE,MAGI2_FRAME,MAGI2_FIRST_FRAME", {"tooltip": "Experimental. The clip starts with this picture, cropped to its shape."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. Needed when first_frame is a picture."}),
            "sigmas": ("SIGMAS", {"tooltip": "Your own noise levels, from 1 to 0. Replaces steps and video_shift."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def __init__(self):
        self.session = None                                          # holds the RAM share between two clips

    def _begin(self, model, seconds, fps, steps, bits, video_shift, audio_shift, node_id, sigmas=None, **size):
        """Frees the card. Returns the session, its settings, and the line under the node."""
        from comfy import model_management as mm
        from .engine import settings as S
        from .engine.steps import schedule

        fps = float(fps)
        try:
            levels = schedule(steps, video_shift, audio_shift, None if sigmas is None else sigmas.flatten().tolist())
        except ValueError as e:
            raise S.SetupError(str(e)) from None
        bits = S.fixed_bits(bits, len(levels[0]) - 1)
        device = mm.get_torch_device()
        S.check_card(device)
        try:
            from .engine.session import Session
        except ImportError as e:
            raise RuntimeError(f"A part of PyTorch is missing: {e}. The sampler needs PyTorch for Linux with CUDA, which brings Triton.") from e
        _empty_card()

        def say(line):
            log.info(line)
            try:
                from server import PromptServer
                PromptServer.instance.send_progress_text(line, node_id)
            except Exception:                                        # only a message under the node
                pass

        import folder_paths
        from .engine import selftest
        selftest.check(device, str(Path(folder_paths.get_user_directory()) / "magi2_home_selftest.json"), say)
        self.session = self.session or Session()
        return self.session, dict(model, **size, seconds=seconds + STILL / fps, fps=fps, levels=levels, bits=bits, device=device, say=say)

    def check_lazy_status(self, text=None, seed=0, node_id=None, first_frame=None, vae=None, **settings):
        """ComfyUI calls this before it encodes the text. The first step does not depend on the prompt, so its reading starts now;
        and a wrong setting shows at once."""
        if text is not None:
            return []
        if first_frame is not None and first_frame.shape[-1] in (3, 4) and first_frame.shape[0] != 48 and vae is None:
            raise ValueError(NEEDS_VAE)
        session, settings = self._begin(node_id=node_id, **settings)
        session.prepare(**settings)
        return ["text"]

    def sample(self, text, seed, node_id=None, first_frame=None, vae=None, **settings):
        from comfy import model_management as mm
        from comfy.latent_formats import Wan22
        from comfy.utils import ProgressBar

        text = _embedding(text)
        first = _latent_frame(first_frame, vae, settings["width"], settings["height"])
        session, settings = self._begin(node_id=node_id, **settings)
        check, bar = mm.throw_exception_if_processing_interrupted, ProgressBar(1, node_id=node_id)

        def progress(done, total, clean):
            bar.update_absolute(done, total, None if clean is None else ("JPEG", _picture(clean), 512))

        video, sound = session.run(text, seed=seed, first=first, check=check, progress=progress, **settings)
        mm.soft_empty_cache()
        stats = HERE / "engine" / "audio_latent_stats.safetensors"
        return {"samples": Wan22().process_out(video.float()[None])}, (video, sound, settings["fps"], stats)       # as mesmerlord/ComfyUI-MAGI2Wrapper has it


class MAGI2HomeDecode:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    OUTPUT_TOOLTIPS = ("The frames.", "The sound, as long as the frames.", "Frames per second.")
    FUNCTION = "decode"
    DESCRIPTION = "Decodes video and sound. Connect all three outputs to 'Create Video'."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("MAGI2_SAMPLES",), "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."})}}

    @classmethod
    def VALIDATE_INPUTS(cls):
        try:
            _part("ear_vae.pyt", "makes the sound")
        except FileNotFoundError as e:
            return str(e)
        return True

    def decode(self, samples, vae):
        import torch
        from comfy.latent_formats import Wan22
        from .engine.ear_vae import decode
        file, mm = _part("ear_vae.pyt", "makes the sound"), _empty_card()
        video, sound, fps, stats = samples
        if getattr(vae, "latent_channels", 48) != 48:
            raise ValueError(WRONG_VAE)
        images = vae.decode(Wan22().process_out(video.float()[None]))
        images = images.reshape(-1, *images.shape[-3:])
        _empty_card()
        try:
            with torch.inference_mode():
                wave = decode(file, stats, sound, mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted)
        finally:
            mm.soft_empty_cache()
        images = images[:max(1, len(images) - STILL)]                # after decoding: with one latent less, the frames before would change too
        return images, {"waveform": wave[..., :round(len(images) * 44100 / fps)], "sample_rate": 44100}, fps


NODE_CLASS_MAPPINGS = {"MAGI2HomeLoadModel": MAGI2HomeLoadModel, "MAGI2HomeTextEncode": MAGI2HomeTextEncode, "MAGI2HomeSampler": MAGI2HomeSampler, "MAGI2HomeDecode": MAGI2HomeDecode}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeLoadModel": "MAGI-2 Home Load Model", "MAGI2HomeTextEncode": "MAGI-2 Home Text Encode",
                              "MAGI2HomeSampler": "MAGI-2 Home Sampler", "MAGI2HomeDecode": "MAGI-2 Home Decode"}
