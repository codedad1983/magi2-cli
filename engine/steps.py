"""The steps of a clip: the model's own Euler schedule."""
import torch

from .layout import SHIFT, SOUND_SHIFT, STEPS


def schedule(steps=STEPS, shift=SHIFT, sound_shift=SOUND_SHIFT, sigmas=None):
    """Noise levels of the video and of the sound before every step, and the 0 at the end. 1 is pure noise, 0 the finished clip.
    sigmas: levels of the video from another node. The sound's levels then come from the same place of the schedule."""
    if sigmas is None:
        even = [1 - i / steps for i in range(steps + 1)]
        video = [shift * t / (1 + (shift - 1) * t) for t in even]
    else:
        video = [float(v) for v in sigmas]
        if len(video) < 2 or not 0 < video[0] <= 1 or video[-1] != 0 or any(a <= b for a, b in zip(video, video[1:])):
            raise ValueError("sigmas must fall from 1 or less to 0.")
        even = [v / (shift - (shift - 1) * v) for v in video]
    return tuple(video), tuple(sound_shift * t / (1 + (sound_shift - 1) * t) for t in even)


def sample(model, loader, plan, clip, levels, first=None, tick=lambda: None, after=lambda step, clean: None):
    """Returns the finished video [48, T, H, W] and sound [A, 64]. first: the given first picture [48, 1, H, W], or None. `tick` runs after every
    layer, `after` after every step with the model's current idea of the clip. Clean estimates D = x - t v are kept, not velocities."""
    x = [clip.video, clip.audio]
    for i in range(len(levels[0]) - 1):
        t = [level[i] for level in levels]
        times = list(t)
        if first is not None:                                        # the first latent frame is the clean picture, at time 0
            x[0][:, :1] = first
            times[0] = torch.full((clip.grid[0],), t[0], device=first.device)
            times[0][0] = 0
            times[0] = times[0].repeat_interleave(clip.grid[1] * clip.grid[2])
        v = model.step(clip, *x, *times, plan, loader, tick)
        clean = [a - b * c for a, b, c in zip(x, v, t)]
        if first is not None:
            clean[0][:, :1] = first                                  # so it also stays in the update below
        if not (torch.isfinite(clean[0]).all() & torch.isfinite(clean[1]).all()).item():
            raise FloatingPointError(f"Step {i + 1} gave values that are not numbers. Check the model files.")
        for j, level in enumerate(levels):
            r = level[i + 1] / t[j]
            x[j] = x[j] * r + clean[j] * (1 - r)
        after(i, clean[0])
    return x
