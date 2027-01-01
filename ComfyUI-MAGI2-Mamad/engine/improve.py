"""What 'MAGI-2 Home Improve Clip' does: a finished clip gets a little noise and goes through the last steps once more. Or a painted area of it does, and everything else stays."""
import logging
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .alisson import Own
from .continued import pieces
from .inputs import fitted
from .layout import SHIFT, SOUND_SHIFT, pace
from .when import END, span

log = logging.getLogger("MAGI-2 Home")
KEY = "magi2_improve"                                                # in a LATENT: {"strength": how much of the clip is made again, "sound": whether its sound is made from nothing, "new": see unseen()}
LEAST = 4                                                            # steps, whatever the strength
SIZES = {"as it is": 0, "896 x 512": 896 * 512, "1280 x 720": 1280 * 720, "1920 x 1088": 1920 * 1088}
CELL = 16                                                            # pixels of a latent cell


# ---- the sampler

def count(steps, strength):
    """How many steps are made: the share that strength is of all steps, but at least 4, so that a clip with a LoRA for few steps comes out clean."""
    return min(steps, max(LEAST, math.ceil(steps * strength - 1e-6)))


def loras(specs, steps, short, even):
    """LoRAs that work in some steps only: those steps of the whole clip, as steps of the shorter run. even: where these begin, see layout.pace()."""
    whole, out = pace(steps, short), []
    for s in specs:
        first, last = span(s)
        a = 1 + sum(t > whole[min(first, steps + 1) - 1] + 1e-6 for t in even[:-1])
        b = END if last >= steps else sum(t > whole[last] + 1e-6 for t in even[:-1])
        if (first, last) == (1, END):
            out.append(s)
        elif a <= b:
            out.append(dict(s, first=a, last=None if b == END else b))
    return out


def begin(latent, model, steps, short, video_shift=SHIFT, sound_shift=SOUND_SHIFT):
    """(model with its LoRAs, steps, levels of video and sound, strength) for a LATENT of 'Improve Clip'."""
    strength = latent[KEY]["strength"]
    n = count(steps, strength)
    even = [strength * (1 - i / n) for i in range(n + 1)]
    curve = lambda shift, at: tuple(shift * t / (1 + (shift - 1) * t) for t in at)
    sound = [1 - i / n for i in range(n + 1)] if latent[KEY]["sound"] else even
    return dict(model, loras=loras(model.get("loras") or [], steps, short, even)), n, (curve(video_shift, even), curve(sound_shift, sound)), strength


# ---- the size and the area

def size_for(w, h, size):
    """The size of the improved clip, in steps of 16. size: a name from SIZES, which is an area: the shape stays."""
    area = SIZES[size]
    if not area:
        return max(CELL, w // CELL * CELL), max(CELL, h // CELL * CELL)
    scale = math.sqrt(area / (w * h))
    return tuple(max(CELL, round(v * scale / CELL) * CELL) for v in (w, h))


def fit(frames, W, H):
    """A piece of the clip at its new size."""
    return fitted(frames[..., :3], W, H, "crop")


def soft_area(area, w, h, W, H, soft):
    """Masks [n, any size] of a clip w x h -> [n, H, W]: 1 where something was painted, falling to 0 within `soft` pixels around it."""
    out = []
    for x in area.float().cpu().split(8):
        if x.shape[1:] != (h, w):
            x = F.interpolate(x[:, None], size=(h, w), mode="bilinear", antialias=True)[:, 0]
        x = (fit(x[..., None].expand(-1, -1, -1, 3), W, H)[..., 0] * 2).clamp(0, 1)   # ComfyUI's mask editor paints with 70 % opacity: half and more is painted
        if soft > 1:
            r = soft // 2
            x = _wide(_wide(x, r).transpose(1, 2), r).transpose(1, 2)
            x = _mean(_mean(x, r).transpose(1, 2), r).transpose(1, 2).clamp(0, 1)
            x = x * x * (3 - 2 * x)
        out.append(x.half())
    return torch.cat(out)


def _wide(x, r):
    """The largest value within r pixels to the left and right."""
    x = F.pad(x, (r, r))
    return x.unfold(2, 2 * r + 1, 1).amax(-1)


def _mean(x, r):
    """The mean of the values within r pixels to the left and right; the border goes on outside."""
    x = torch.cat([x[..., :1].expand(-1, -1, r + 1), x, x[..., -1:].expand(-1, -1, r)], -1).double().cumsum(-1)
    return ((x[..., 2 * r + 1:] - x[..., :-2 * r - 1]) / (2 * r + 1)).float()


def cells(soft, frames, T):
    """[1, 1, T, H / 16, W / 16]: 1 in every latent cell that holds a pixel to be changed. A latent frame stands for four frames, the first one for a single one."""
    small = torch.cat([F.max_pool2d(x[:, None].float(), CELL)[:, 0] for x in soft.split(16)]) > .02
    at = lambda i: min(i, frames - 1) if len(small) > 1 else 0       # the last frame is repeated at the end
    return torch.stack([small[[at(i) for i in ([0] if t == 0 else range(4 * t - 3, 4 * t + 1))]].any(0) for t in range(T)])[None, None].float()


def unseen(known, T):
    """[T, h, w]: True in every latent cell of which more than a quarter was only filled in, so that it begins from pure noise. known: [frames, h, w], how much of each cell was in the picture."""
    at = lambda t: [min(i, len(known) - 1) for i in ([0] if t == 0 else range(4 * t - 3, 4 * t + 1))]
    return torch.stack([known[at(t)].mean(0) < .75 for t in range(T)])


@dataclass(frozen=True)
class Area(Own):
    """A clip of which only an area is new, for Decode. The rest comes from the old clip, not from the VAE."""
    clip: object = None                                              # ComfyUI's VIDEO or its frames. A VIDEO is read again: until then its frames would fill the RAM
    soft: object = None                                              # [1 or frames, H, W], see soft_area()
    frames: int = 0                                                  # of the old clip

    def finish(self, images, audio, fps):
        n, H, W = len(images), *images.shape[1:3]
        if self.soft.shape[1:] != (H, W) or n != self.frames:
            log.warning("Decode: the clip has another size or number of frames than after 'Improve Clip', so all of it is as the sampler made it, not only the area.")
            return images, audio, fps
        at = 0
        for x in pieces(self.clip):
            x = fit(x, W, H)[:n - at].to(images)
            share = (self.soft if len(self.soft) == 1 else self.soft[at:at + len(x)]).to(images)[..., None]
            images[at:at + len(x)] = torch.where(share > 0, x + (images[at:at + len(x)] - x) * share, x)
            at += len(x)
            if at >= n:
                break
        log.info("Decode: outside of the area, the clip is the old one.")
        return images, audio, fps
