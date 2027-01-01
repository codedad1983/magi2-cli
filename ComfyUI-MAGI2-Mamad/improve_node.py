"""'MAGI-2 Home Improve Clip': any finished clip once more through the last steps, for cleaner detail, at its own size or larger. Or only a painted area of it."""
import hashlib

import torch

from .engine import continued, improve as M, official, references as R
from .engine.alisson import OWN, Own
from .engine.inputs import NOTES, wan
from .engine.settings import SetupError
from .nodes import WRONG_VAE, _say

KEEP, NEW = "keep", "new"


class MAGI2HomeImprove:
    CATEGORY = "MAGI-2 Home/Edit"
    EXPERIMENTAL = True
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("For latent_image of 'MAGI-2 Home Sampler'. Leave its denoise at 1: the strength travels along.",)
    FUNCTION = "make"
    DESCRIPTION = "Gives a finished clip cleaner detail, also one from another model, and enlarges it if you like. Or changes only a painted area. In the prompt, describe the clip as it should be."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO,IMAGE", {"tooltip": "The clip, from 'Load Video' or 'MAGI-2 Home Decode'."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "strength": ("FLOAT", {"default": 0.35, "min": 0.01, "max": 1.0, "step": 0.05, "round": 0.001, "tooltip": "How much is made again. Less stays closer to the clip, more repairs more. For something new in an area: 0.7 to 0.9. A denoise below 1 in the sampler replaces it."}),
            "size": (list(M.SIZES), {"default": "as it is", "tooltip": "A larger size gives more detail and takes longer. Clips of another shape keep it and get the same number of pixels."}),
            "sound": ([KEEP, NEW], {"default": KEEP, "tooltip": "keep: the clip's own sound, unchanged; a silent clip stays silent. new: made from the prompt, to fit the picture."}),
        }, "optional": {
            "area": ("MASK", {"tooltip": "Only this area is made again, everything else stays as it is. One mask for the whole clip, or one for each frame."}),
            "soft_edge": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 2, "advanced": True, "tooltip": "Pixels around the area in which new and old blend."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "Your own size instead of size. 0: from the height, or as size says."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: from the width, or as size says."}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096, "advanced": True, "tooltip": "Several versions to choose from."}),
            "audio": ("AUDIO", {"tooltip": "The sound of a clip that comes as frames. Beside a video, it replaces the video's own."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000.0, "step": 0.01, "advanced": True, "tooltip": "Only for a clip that comes as frames."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, video, vae, strength, size="as it is", sound=KEEP, area=None, soft_edge=32, width=0, height=0, batch_size=1, audio=None, fps=12.5, node_id=None):
        from comfy.latent_formats import Wan22
        from comfy.nested_tensor import NestedTensor
        say, notes, heard, some, old = _say(node_id), [], [], [], None
        video = continued.steady(video)
        for x in continued.pieces(video, heard if audio is None else None):
            if old is None:
                old = x.shape[2], x.shape[1]
                W, H = continued.size_for(*old, width, height) if width or height else M.size_for(*old, size)
            some.append(M.fit(x, W, H).half())                       # a long clip in 32 bits would fill the RAM
        if old is None:
            raise SetupError("The clip has no pictures. Choose another file, or check what is connected to video.")
        frames = torch.cat(some)
        del some
        n = len(frames)
        fps = float(fps if isinstance(video, torch.Tensor) else video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate)
        fps = next((f for f in official.RATES if abs(f - fps) < .01), fps)
        T = (n + 2) // 4 + 1
        still = 4 * T - 3 - n                                        # the last frame is repeated until a latent frame is full; Decode takes these away
        first = hashlib.sha256(frames[[0, -1]].float().mul(255).round().byte().contiguous().numpy().tobytes()).hexdigest()
        start = wan(vae, torch.cat([frames, frames[-1:].expand(still, -1, -1, -1)]) if still else frames)
        del frames
        if start.shape[1] != T:
            raise SetupError(WRONG_VAE)

        clip, voice = Wan22().process_out(start[None]), torch.zeros(1, 64, official._sound(T, fps))
        masks = [torch.ones_like(x[:, :1]) for x in (clip, voice)]
        if audio is not None:
            heard = [audio["waveform"], audio["sample_rate"]]
        track = R.sound({"waveform": heard[0], "sample_rate": heard[1]}) if heard and heard[0].numel() else None
        silent, own = track is None, dict(wave=torch.zeros(2, 0), rate=R.SOUND_HZ, before=0., latent=torch.zeros(0, 64))
        if n > 1:
            track = track or R.Sound(torch.zeros(2, round(n / fps * R.SOUND_HZ)), R.SOUND_HZ)
            if track.channels > 2:
                notes.append(R.mixed("The clip's sound", track.channels))
            track = R.Sound(continued.whole(track, n / fps).clone(), track.sample_rate)
            rows = continued.hear(track, n / fps)[:voice.shape[2]]
            voice[:, :, :len(rows)] = rows.T
            if sound == KEEP:
                masks[1][:, :, :len(rows)] = 0
                own.update(wave=track.waveform, rate=track.sample_rate, latent=rows)
        if area is not None and not bool((area > 0).any()):
            notes.append("The area is empty, so the whole clip is made again.")
            area = None
        if area is not None:
            area = area.reshape(-1, *area.shape[-2:])
            if len(area) > 1:                                        # one for each frame
                area = area[[min(i, len(area) - 1) for i in range(n)]]
            soft = M.soft_area(area, *old, W, H, soft_edge)
            masks[0] = M.cells(soft, n, T)
            own = M.Area(**own, clip=video, soft=soft, frames=n)
        else:
            own = Own(**own) if len(own["latent"]) else None

        many = lambda some: NestedTensor([x.repeat(batch_size, *[1] * (x.ndim - 1)) for x in some])
        change = f"{old[0]} x {old[1]}" + ("" if (W, H) == old else f" -> {W} x {H}")
        part = "" if area is None else f", {masks[0].mean().item():.0%} of the picture"
        line = getattr(video, "line", None) or f"Improves a clip of {n / fps:.2f} s, {change}, {fps:g} frames per second{part}. Its sound {'is made anew' if sound == NEW else 'stays silent' if silent else 'stays'}."
        say(line)
        out = {"samples": many([clip, voice]), "noise_mask": many(masks), "magi2_still": still, "magi2_lead": 0, NOTES: [*notes, line],
               continued.AFTER: first,                               # with the noise that a clip was made from, the model exaggerates every detail
               M.KEY: dict(strength=strength, sound=sound == NEW)}
        if own is not None:
            out[OWN] = own
        if fps not in official.RATES[:2]:                            # as 'Empty Latent' does it
            out[official.RATE] = fps
            official._made[T, voice.shape[2]] = fps
        return (out,)


NODE_CLASS_MAPPINGS = {"MAGI2HomeImprove": MAGI2HomeImprove}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeImprove": "MAGI-2 Home Improve Clip"}
