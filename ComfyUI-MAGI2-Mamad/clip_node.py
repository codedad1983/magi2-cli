"""'MAGI-2 Home Encode Clip': any finished video as samples of MAGI-2, for the 'Refiner'. 'Decode' gives its own sound back unchanged."""
import logging
import math

log = logging.getLogger("MAGI-2 Home")


class MAGI2HomeEncodeClip:
    CATEGORY = "MAGI-2 Home/Tools"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    OUTPUT_TOOLTIPS = ("Video and sound, for 'MAGI-2 Home Refiner' or 'MAGI-2 Home Decode'.",)
    FUNCTION = "encode"
    DESCRIPTION = "Prepares a finished video, from any model or camera, for 'MAGI-2 Home Refiner'. Its sound comes back unchanged from 'MAGI-2 Home Decode'."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO", {"tooltip": "The clip, for example from 'Load Video' or 'Create Video'."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
        }, "optional": {
            "fps": ("FLOAT", {"display_name": "fps (0: as the clip)", "default": 12.5, "min": 0., "max": 1000., "step": .5, "round": .001, "advanced": True, "tooltip": "The clip is brought to this rate. The refiner doubles it and learned to start from 12.5."}),
            "width": ("INT", {"display_name": "width (0: auto)", "default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: as the clip, at most 1280 x 720 in area."}),
            "height": ("INT", {"display_name": "height (0: auto)", "default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: as the clip."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def encode(self, video, vae, fps=12.5, width=0, height=0, node_id=None):
        import torch
        from .engine import continued as C, inputs, official
        from .engine.alisson import Samples
        from .engine.settings import SetupError
        from .nodes import WRONG_VAE, _say
        if getattr(vae, "latent_channels", 48) != 48:
            raise SetupError(WRONG_VAE)
        say, heard, kept, seen, size = _say(node_id), [], [], 0, None
        video = C.steady(video)
        own = float(video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate)
        rate = own if not fps or max(own / fps, fps / own) < C.NEAR else fps
        step, wanted = own / rate, 0                                 # `wanted`: the next frame of the new clip. Its place in the old one is that of continued.at_rate
        for some in C.pieces(video, heard):
            size = size or (some.shape[2], some.shape[1])
            W, H = C.size_for(*size, width, height)
            take = []
            while (at := math.floor((wanted + .5) * step) if step != 1 else wanted) < seen + len(some):
                take.append(at - seen)
                wanted += 1
            seen += len(some)
            if take:
                kept.append(inputs.fitted(some[take], W, H, "crop").clone())                   # a copy: the pieces of a large video would fill the RAM
        if not seen:
            raise SetupError("The video has no pictures. Choose another file, or check what is connected to video.")
        if not kept:                                                 # shorter than one frame at the new rate
            kept = [inputs.fitted(some[-1:], W, H, "crop").clone()]
        frames = torch.cat(kept)
        n, kept = len(frames), None
        still = 0 if n == 1 else -(n - 1) % 4                        # the model counts 1, 5, 9 ... frames. 'Decode' takes the added ones away again
        if still:
            frames = torch.cat([frames, frames[-1:].expand(still, -1, -1, -1)])
        latent = inputs.wan(vae, frames)
        seconds = len(frames) / rate
        wave, hz = heard or (torch.zeros(2, round(seconds * 44100)), 44100)
        sound = inputs.guide({"waveform": wave[None], "sample_rate": hz}, seconds, lambda *a: None)
        need, voice = official._sound(latent.shape[1], rate), sound.latent
        voice = voice[:need] if len(voice) >= need else torch.cat([voice, voice.new_zeros(need - len(voice), 64)])
        say(f"{size[0]} x {size[1]} at {own:g} fps -> {W} x {H} at {rate:g} fps, {n} frames{'' if heard else ', without sound'}")
        return (Samples.of(latent, voice, rate, still=still, own=sound),)


NODE_CLASS_MAPPINGS = {"MAGI2HomeEncodeClip": MAGI2HomeEncodeClip}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeEncodeClip": "MAGI-2 Home Encode Clip"}
