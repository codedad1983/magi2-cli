"""Variations of a clip: its own noise with a part of another one mixed in. The strength of the noise stays as the model expects it."""
import math

import torch

from .layout import noise as seeded


def mix(own, other, share):
    """share 0: own, bit for bit. 1: other. In between, both on a quarter circle, so that the sum is noise of strength 1 again."""
    if share <= 0 or share >= 1:
        return own if share <= 0 else other
    return own * math.cos(share * math.pi / 2) + other * math.sin(share * math.pi / 2)


class Variation:
    """ComfyUI's NOISE. Without a share it is the noise that our samplers make from this seed. Every clip of a batch gets the next variation_seed, all the same seed."""
    one_seed = True                                                  # for official.py and generations.py: the clips of a batch all have this seed

    def __init__(self, seed, share, other, sound=None):
        self.seed, self.share, self.other, self.sound = seed, share, other, share if sound is None else sound

    def generate_noise(self, latent):
        from comfy.nested_tensor import NestedTensor
        from .continued import AFTER
        from .settings import note
        x, after = latent["samples"], latent.get(AFTER, "")
        parts = x.unbind() if getattr(x, "is_nested", False) else [x]
        clips = len(parts[0])

        def one(i, part, seed, name="base"):
            return seeded(tuple(part.shape[1:]), seed, name + "_video" + after, "cpu") if i == 0 else seeded((part.shape[2], 64), seed, name + "_audio" + after, "cpu").T.contiguous()

        out = []                                                     # "vary": two equal numbers would otherwise give the same noise twice, and their sum would be too strong
        for i, part in enumerate(parts):
            own, share = one(i, part, self.seed), self.sound if i else self.share
            out.append(torch.stack([own if share <= 0 else mix(own, one(i, part, self.other + b, "vary"), share) for b in range(clips)]))
        which = f"variation_seed {self.other}" if clips == 1 else f"variation_seed {self.other} to {self.other + clips - 1}. To make one of them again, use its variation_seed with batch_size 1"
        if self.share > 0 or self.sound > 0:
            note(f"Variation {self.share:g}{'' if self.sound == self.share else f', sound {self.sound:g}'} of seed {self.seed}: {which}.")
        return NestedTensor(out) if getattr(x, "is_nested", False) else out[0]
