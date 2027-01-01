"""The node 'MAGI-2 Home Bridge': the seconds between two clips. See engine/bridge.py."""
import math

from .engine import bridge as B, continued as C, official
from .engine.alisson import OWN
from .engine.inputs import INPUTS, NOTES, fitted, wan
from .engine.references import mixed
from .engine.report import Changed
from .engine.settings import SetupError
from .nodes import WRONG_VAE, _say


class MAGI2HomeBridge:
    CATEGORY = "MAGI-2 Home/Edit"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("For latent_image of the sampler. 'MAGI-2 Home Decode' then gives the finished clip.",)
    FUNCTION = "make"
    EXPERIMENTAL = True
    DESCRIPTION = "Experimental. Makes the seconds between two clips, with the movement, light and sound of both. Without next_video, the clip becomes a loop. In the prompt, say what happens in between."

    @classmethod
    def INPUT_TYPES(cls):
        fit = INPUTS["frame_fit"]
        return {"required": {
            "video": ("VIDEO,IMAGE", {"tooltip": "The clip before, from 'Load Video' or 'MAGI-2 Home Decode'."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "seconds": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "How long the new part is."}),
            "result": (list(B.RESULTS), {"default": B.CLIPS, "tooltip": "What 'MAGI-2 Home Decode' gives."}),
        }, "optional": {
            "next_video": ("VIDEO,IMAGE", {"tooltip": "The clip after. Empty: the new part leads back to the start of the first clip, a loop."}),
            "audio": ("AUDIO", {"tooltip": "The sound of video, if it comes as frames. Beside a video, it replaces the video's own."}),
            "next_audio": ("AUDIO", {"tooltip": "The same for next_video."}),
            "next_seconds": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 3600.0, "step": 0.1, "advanced": True, "tooltip": "How much of the next clip's start the model sees, picture and sound: so the new part ends in its movement."}),
            "memory_seconds": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 3600.0, "step": 0.5, "advanced": True, "tooltip": "How much of the first clip's end the model sees at a smaller size, picture and sound."}),
            "memory_scale": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05, "round": 0.001, "advanced": True, "tooltip": "For memory_seconds: the size at which the model sees that part. 0.5: half the width and height. 0.05: it only hears it."}),
            "memory_noise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.0001, "advanced": True, "tooltip": "A little noise on the smaller pictures of memory_seconds, and on a single given picture. 0: none."}),
            "match_colors": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "The new part begins with the brightness, contrast and colors of the first clip and ends with those of the next."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: as the first clip, at most 1280 x 720 in area. Both clips get this size."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: as the first clip."}),
            "frame_fit": (fit[0], {**fit[1], "advanced": True, "tooltip": "For a clip of another shape. crop: fills the picture. pad: black bars. stretch: distorts it."}),
            "model_fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.5, "round": 0.001, "advanced": True, "tooltip": "Frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the first clip's own. The finished clip keeps the first clip's own."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 240.0, "step": 0.01, "advanced": True, "tooltip": "For a first clip that comes as frames."}),
            "next_fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 240.0, "step": 0.01, "advanced": True, "tooltip": "For a next clip that comes as frames."}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096, "advanced": True, "tooltip": "Several new parts to choose from."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, video, vae, seconds, result=B.CLIPS, next_video=None, audio=None, next_audio=None, next_seconds=1., memory_seconds=5., memory_scale=.5, memory_noise=0., match_colors=True, width=0, height=0,
             frame_fit="crop", model_fps=0., fps=12.5, next_fps=12.5, batch_size=1, node_id=None):
        import torch
        from comfy.latent_formats import Wan22
        from comfy.nested_tensor import NestedTensor
        say, notes = _say(node_id), []
        loop = next_video is None or next_video is video
        a = B.look(video, audio, fps, next_seconds if loop else 0, memory_seconds + 1, "The first clip")
        b = a if loop else B.look(next_video, next_audio, next_fps, next_seconds, 0, "The next clip")
        for clip, name in ((a, "The first clip's sound"), *(() if loop else ((b, "The next clip's sound"),))):
            if clip.sound and clip.sound.channels > 2:
                notes.append(mixed(name, clip.sound.channels))

        # one latent frame for a's last picture, then the new ones, then those of b's first pictures
        w, h = a.tail.size
        W, H, rate, *_ = C.shape(w, h, a.count, a.fps, seconds, 0., width, height, model_fps)
        n, m = max(1, round(seconds * rate / 4)), max(1, min(round(next_seconds * rate / 4), math.ceil(b.seconds * rate / 4)))
        T, new = 1 + n + m, 4 * n
        last = fitted(a.tail[[a.count - 1]], W, H, frame_fit)
        coming = fitted(b.head[B.first(len(b.head), b.fps, rate, 4 * m)], W, H, frame_fit)
        past = C.MAGI2HomeContinue._past(vae, a.tail, a.fps, a.sound, W, H, rate, 1, memory_seconds, memory_scale, frame_fit)
        start, (still, end) = wan(vae, last), B.beginning(vae, coming)
        if start.shape[1] != 1:
            raise SetupError(WRONG_VAE)

        film, voice = torch.zeros(1, 48, T, H // 16, W // 16), torch.zeros(1, 64, official._sound(T, rate))
        masks = [torch.ones_like(x[:, :1]) for x in (film, voice)]
        film[:] = Wan22().process_out(torch.cat([start, still.expand(-1, n, -1, -1), end], 1)[None])
        masks[0][:, :, 0] = masks[0][:, :, -m:] = 0
        heard = C.hear(a.sound, 1 / rate) if a.sound and a.seconds * rate >= 1 else torch.zeros(0, 64)
        voice[:, :, :len(heard)], masks[1][:, :, :len(heard)] = heard.T, 0
        begins = (1 + new) / rate                                    # b's first moment in what the model makes
        if b.sound:
            token = math.ceil(begins * C.R.SOUND_HZ / 1024)
            sounds = B.hear(b.sound, token * 1024 / C.R.SOUND_HZ - begins, voice.shape[2] - token)
            voice[:, :, token:token + len(sounds)], masks[1][:, :, token:token + len(sounds)] = sounds.T, 0

        tail = a.sound.waveform[:, -round(a.sound.sample_rate / rate):] if a.sound else None
        a.tail, b.head = C.End(a.tail.frames[-1:].clone(), a.count), b.head[:1].clone()                      # all that Decode needs of them
        if a is not b:
            a.head = b.tail = None
        own = B.Between(tail, a.sound.sample_rate if a.sound else 0, 0., heard, a, b, new, rate, frame_fit, match_colors, result)
        many = lambda some: NestedTensor([x.repeat(batch_size, *[1] * (x.ndim - 1)) for x in some])
        change = "" if (W, H) == (w, h) else f" {w} x {h} -> {W} x {H}."
        seen = "" if past is None or past.keep else f" and {past.before:.2f} s before it at {past.videos[0].shape[-1] * 16} x {past.videos[0].shape[-2] * 16}"
        only = "" if past is None or not past.keep else f" Of the {past.before:.2f} s before that picture, it hears only the sound."
        line = (f"Makes {new / rate:.2f} s at {rate:g} frames per second {'from the end of the clip back to its start: a loop' if loop else 'between the two clips'}. "
                f"The model sees the first clip's last picture{seen}, and {4 * m / rate:.2f} s of {'its start' if loop else 'the next clip'}.{only}{change}")
        known = {C.AFTER: B.key(last, coming[0])}
        if past is not None:
            past.soft = memory_noise
            known[C.PAST] = past
            C.remember(film, past)
        say(line)
        notes.append(Changed(line) if change and not width and not height else line)
        if rate not in (12.5, 25.):                                  # as 'Empty Latent' does it
            known[official.RATE] = rate
            official._made[T, voice.shape[2]] = rate
        return ({**known, "samples": many([film, voice]), "noise_mask": many(masks), "magi2_still": 0, "magi2_lead": 0, OWN: own, NOTES: notes},)


NODE_CLASS_MAPPINGS = {"MAGI2HomeBridge": MAGI2HomeBridge}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeBridge": "MAGI-2 Home Bridge"}
