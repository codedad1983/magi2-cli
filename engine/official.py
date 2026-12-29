"""MAGI-2 behind ComfyUI's own nodes: a CLIP for 'CLIP Text Encode', a MODEL for 'KSampler' and 'SamplerCustomAdvanced',
and a VAE for 'VAE Decode Audio'. None of them loads anything before a node uses it.

The sampling is ours from the first step to the last: ComfyUI gives the noise, the noise levels, the text and the preview, and gets the finished clip."""
import torch

from ..nodes import HERE, STILL, MAGI2HomeSampler, MAGI2HomeTextEncode, _empty_card, _part
from .layout import SHIFT, SOUND_SHIFT, lengths
from .steps import schedule
from .text import LAYERS, WIDTH

MARK = "magi2_text"                                                  # on every conditioning that our CLIP made
WRONG_TEXT = "This text was not encoded for MAGI-2. Connect CLIP of 'MAGI-2 Home for KSampler' to 'CLIP Text Encode'."


# ---- the text

class Clip:
    """What ComfyUI's text nodes call on a CLIP. One layer of the encoder is on the card at a time, and next to nothing in RAM."""
    def __init__(self, path):
        self.path = path

    def clone(self, *args, **kwargs):
        return Clip(self.path)

    def tokenize(self, text, *args, **kwargs):
        return {"magi2": text}                                       # encode() splits the words itself, in MAGI-2's own frame

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict=None, show_pbar=True):
        from comfy.utils import ProgressBar
        from .text import encode
        if self.path is None:
            raise FileNotFoundError("qwen3.5_27b_w4a8_int.safetensors was not found: download it from https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI, put it in models/text_encoders and refresh the page.")
        mm, bar = _empty_card(), ProgressBar(LAYERS)
        try:
            text = encode(self.path, tokens["magi2"], mm.get_torch_device(), mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total))
        finally:
            mm.soft_empty_cache()
        return [[text[None].float(), {"pooled_output": None, MARK: True, **(add_dict or {})}]]

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False, **kwargs):
        text = self.encode_from_tokens_scheduled(tokens)[0][0]
        return {"cond": text, "pooled_output": None, MARK: True} if return_dict else (text, None) if return_pooled else text


# ---- the sound

class SoundVAE:
    """What ComfyUI's 'VAE Decode Audio' calls on a VAE. The file is opened for the decoding only."""
    audio_sample_rate = audio_sample_rate_output = 44100
    latent_channels = 64

    def decode(self, latent, *args, **kwargs):
        """[1, 64, tokens] -> [1, samples, channels]"""
        from .ear_vae import decode
        if latent.ndim != 3 or tuple(latent.shape[:2]) != (1, 64):
            _refuse("This is not a MAGI-2 sound. Connect audio_latent of 'Separate AV Latent'.")
        file, mm = _part("ear_vae.pyt", "makes the sound"), _empty_card()
        try:
            wave = decode(file, HERE / "engine" / "audio_latent_stats.safetensors", latent[0].T.contiguous(), mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted)
        finally:
            mm.soft_empty_cache()
        return wave.float().cpu().movedim(1, -1)

    def decode_tiled(self, latent, *args, **kwargs):                 # the whole sound fits on the card
        return self.decode(latent)

    def encode(self, *args, **kwargs):
        _refuse("This VAE only decodes MAGI-2's sound. For pictures, use 'Load VAE' with wan2.2_vae.safetensors.")


# ---- the model

def sampling_model(files, quality="balanced", bits="auto", audio_shift=SOUND_SHIFT):
    """A MODEL that holds no weights for ComfyUI to manage. files: what 'MAGI-2 Home Load Model' gives."""
    from comfy import latent_formats, model_base, model_management as mm, model_patcher, supported_models_base
    from comfy.nested_tensor import NestedTensor
    from comfy.patcher_extension import WrappersMP

    class Config(supported_models_base.BASE):
        latent_format = latent_formats.Wan22
        sampling_settings = {"shift": SHIFT}
        memory_usage_factor = 0.

    class MAGI2(model_base.BaseModel):
        def _both(self, latent, change):                             # the sound's latent stays as it is
            if getattr(latent, "is_nested", False):
                video, *rest = latent.unbind()
                return NestedTensor([change(video), *rest])
            return change(latent)

        def process_latent_in(self, latent):
            return self._both(latent, super().process_latent_in)

        def process_latent_out(self, latent):
            return self._both(latent, super().process_latent_out)

    m = MAGI2(Config({"disable_unet_model_creation": True}), model_base.ModelType.FLOW)
    m.model_sampling.set_parameters(shift=SHIFT, timesteps=10080)    # so that 'simple' meets the model's own levels: 10080 / 16 is whole, 1000 / 16 is not
    m.home, m.settings = MAGI2HomeSampler(), dict(model=files, quality=quality, bits=bits, audio_shift=audio_shift)
    patcher = model_patcher.ModelPatcher(m, load_device=mm.get_torch_device(), offload_device=torch.device("cpu"))
    patcher.add_wrapper(WrappersMP.OUTER_SAMPLE, _sample)            # before ComfyUI makes room for a model or moves anything to the card
    return patcher


def _refuse(message):
    from .settings import SetupError
    raise SetupError(message)


def _fps(frames, sound):
    """The sound's length tells the frame rate of a clip."""
    for fps in (12.5, 25.):
        if lengths(((frames - 1) * 4 + 1 + (fps == 25)) / fps, fps) == (frames, sound):
            return fps
    _refuse("The sound latent does not have the length of the video. Make both with 'MAGI-2 Home Empty Latent'.")


def _node():
    try:
        from comfy_execution.utils import get_executing_context
        return get_executing_context().node_id
    except Exception:                                                # only for the messages under the node
        return None


def _check(guider, sampler, sigmas):
    """The text, if ComfyUI asks for something we can do."""
    from comfy.k_diffusion.sampling import sample_euler
    if getattr(sampler, "sampler_function", None) is not sample_euler or getattr(sampler, "extra_options", {}).get("s_churn", 0):
        _refuse("Choose the sampler euler: MAGI-2 Home supports no other yet.")
    if guider.cfg != 1 or set(guider.conds) - {"positive", "negative"}:
        _refuse("MAGI-2 needs cfg 1: it was made to run without a negative prompt.")
    if sigmas[-1] != 0:
        _refuse("MAGI-2 Home makes all steps to the end. Switch off return_with_leftover_noise and leave end_at_step at its maximum, or let sigmas end at 0.")
    conds = guider.conds["positive"]
    if len(conds) != 1:
        _refuse("MAGI-2 Home takes one prompt. Remove the nodes that combine conditionings.")
    if conds[0].get("cross_attn") is None or conds[0]["cross_attn"].shape[-1] != WIDTH or ("pooled_output" in conds[0] and not conds[0].get(MARK)):       # 'Load CLIP' reads Qwen3.5 in another way
        _refuse(WRONG_TEXT)
    return conds[0]["cross_attn"][0]


def _first(mask, latent):
    """The first latent frame if the mask keeps exactly that one, as 'Wan22ImageToVideoLatent' makes it. None without a mask."""
    if mask is None or bool((mask == 1).all()):
        return None
    if bool((mask[:, :, :1] == 0).all()) and bool((mask[:, :, 1:] == 1).all()):
        return latent[0, :, :1]
    _refuse("MAGI-2 Home can keep only the first frame of a latent. Remove the noise mask.")


def _sample(executor, noise, latent, sampler, sigmas, mask=None, callback=None, disable_pbar=False, seed=None, latent_shapes=None):
    """In place of CFGGuider.outer_sample: all steps with our engine. Noise and latents come packed in one row, as ComfyUI passes them."""
    from comfy import model_management as mm
    from comfy.utils import pack_latents, unpack_latents
    guider = executor.class_obj
    m, shapes = guider.model_patcher.model, latent_shapes or [latent.shape]
    text, video = _check(guider, sampler, sigmas), shapes[0]
    if len(video) != 5 or tuple(video[:2]) != (1, 48) or len(shapes) > 2 or (len(shapes) == 2 and tuple(shapes[1][:2]) != (1, 64)):
        _refuse("This latent does not fit MAGI-2, which makes one clip at a time. Use 'MAGI-2 Home Empty Latent'.")
    apart = lambda x: [y.float().cpu() for y in unpack_latents(x, shapes)]
    noise, latent, mask = apart(noise), apart(latent), None if mask is None else apart(mask)
    fps = _fps(video[2], shapes[1][2]) if len(shapes) == 2 else 12.5
    frames = (video[2] - 1) * 4 + 1 + (fps == 25)
    if len(shapes) == 1:                                             # a video latent of another node: the model needs a sound beside it, which is then dropped
        sound = lengths(frames / fps, fps)[1]
        noise.append(torch.randn((1, 64, sound), generator=torch.Generator().manual_seed(seed or 0)))
        latent.append(torch.zeros(1, 64, sound))
    elif mask is not None and not bool((mask[1] == 1).all()):
        _refuse("MAGI-2 Home cannot keep a given sound. Remove the noise mask of the sound latent.")

    shift = getattr(guider.model_patcher.get_model_object("model_sampling"), "shift", SHIFT)                     # changed by 'ModelSamplingSD3'
    sigmas, sound_shift = [float(s) for s in sigmas], m.settings["audio_shift"]
    start, sound_start = (level[0] for level in schedule(shift=shift, sound_shift=sound_shift, sigmas=sigmas))
    given = m.process_latent_in(latent[0])
    first = None if mask is None else _first(mask[0], given)
    mix = lambda level, n, x: n if level == 1 else level * n + (1 - level) * x                                   # a denoise below 1 starts from the given clip
    begin = mix(start, noise[0], given)[0], mix(sound_start, noise[1], latent[1])[0].T

    session, settings = m.home._begin(node_id=_node(), width=video[4] * 16, height=video[3] * 16, seconds=(frames - STILL) / fps, fps=fps, steps=len(sigmas) - 1,
                                      video_shift=shift, sigmas=torch.tensor(sigmas, dtype=torch.float64), **m.settings)
    steps = len(sigmas) - 1
    row = lambda video, sound: pack_latents([video, sound][:len(shapes)])[0]

    def progress(done, total, clean):
        if clean is not None and callback is not None and done < total:                                          # the last step is reported below, with its sound
            x = row(clean[None].float().cpu(), torch.zeros(1, 64, begin[1].shape[0]))
            callback(done * steps // total - 1, x, x, steps)

    video, sound = session.run(text, seed=seed, noise=begin, first=first, check=mm.throw_exception_if_processing_interrupted, progress=progress, **settings)
    mm.soft_empty_cache()
    video, sound = video[None].float(), sound.T[None].float().contiguous()
    if callback is not None:
        callback(steps - 1, row(video, sound), row(video, sound), steps)
    return row(m.process_latent_out(video), sound)


# ---- the nodes

class MAGI2HomeForKSampler:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("MODEL", "CLIP", "audio_vae")
    OUTPUT_TOOLTIPS = ("For 'KSampler': cfg 1, euler, simple, 16 steps.", "For 'CLIP Text Encode'.", "For 'VAE Decode Audio'.")
    FUNCTION = "make"
    DESCRIPTION = "MAGI-2 for ComfyUI's own nodes, instead of 'MAGI-2 Home Sampler'."

    @classmethod
    def INPUT_TYPES(cls):
        sampler = MAGI2HomeSampler.INPUT_TYPES()["required"]
        return {"required": {"model": ("MAGI2_HOME_MODEL",), "text_encoder": MAGI2HomeTextEncode.INPUT_TYPES()["required"]["text_encoder"],
                             **{name: sampler[name] for name in ("quality", "bits", "audio_shift")}}}

    VALIDATE_INPUTS = MAGI2HomeTextEncode.VALIDATE_INPUTS

    def make(self, model, text_encoder, quality, bits, audio_shift):
        import folder_paths
        return sampling_model(model, quality, bits, audio_shift), Clip(folder_paths.get_full_path_or_raise("text_encoders", text_encoder)), SoundVAE()


class MAGI2HomeEmptyLatent:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Video and sound. 'Separate AV Latent' takes them apart after the sampler.",)
    FUNCTION = "make"
    DESCRIPTION = "An empty clip with sound for 'KSampler'."

    @classmethod
    def INPUT_TYPES(cls):
        sizes = MAGI2HomeSampler.INPUT_TYPES()["required"]
        return {"required": {name: sizes[name] for name in ("width", "height", "seconds", "fps")}}

    def make(self, width, height, seconds, fps):
        from comfy.nested_tensor import NestedTensor
        frames, sound = lengths(seconds, float(fps))
        return ({"samples": NestedTensor([torch.zeros(1, 48, frames, height // 16, width // 16), torch.zeros(1, 64, sound)])},)


NODE_CLASS_MAPPINGS = {"MAGI2HomeForKSampler": MAGI2HomeForKSampler, "MAGI2HomeEmptyLatent": MAGI2HomeEmptyLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeForKSampler": "MAGI-2 Home for KSampler", "MAGI2HomeEmptyLatent": "MAGI-2 Home Empty Latent"}
