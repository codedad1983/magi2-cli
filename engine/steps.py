"""The steps of a clip: the model's own Euler schedule."""
import torch

from . import cancel as C, early
from .layout import SHIFT, SOUND_SHIFT, STEPS, pace


def schedule(steps=STEPS, shift=SHIFT, sound_shift=SOUND_SHIFT, sigmas=None, short=0):
    """Noise levels of the video and of the sound before every step, and the 0 at the end. 1 is pure noise, 0 the finished clip.
    sigmas: levels of the video from another node. The sound's levels then come from the same place of the schedule.
    short: steps before a LoRA starts, see layout.pace()."""
    if sigmas is None:
        even = pace(steps, short)
        video = [shift * t / (1 + (shift - 1) * t) for t in even]
    else:
        video = [float(v) for v in sigmas]
        if len(video) < 2 or not 0 < video[0] <= 1 or video[-1] != 0 or any(a <= b for a, b in zip(video, video[1:])):
            raise ValueError("sigmas must begin at 1 or less, fall with every step and end at 0.")
        even = [v / (shift - (shift - 1) * v) for v in video]
    return tuple(video), tuple(sound_shift * t / (1 + (sound_shift - 1) * t) for t in even)


def sample(model, loader, plan, clips, levels, tick=lambda: None, after=lambda step, clean: None, begin=None, keep=lambda step, states: None, cancel=None):
    """Clips of one size. Returns the finished video [48, T, H, W] and sound [A, 64] of each. The frames and the sound that a clip was given stay clean,
    at time 0, in every step; all clips have been given the same. Sound that is NaN was not given. `tick` runs after every layer, `after` after every step with the model's current idea
    of the clips. After 'Take it now' (early.py) the clean estimates are the result. Clean estimates D = x - t v are kept, not velocities. begin: (step, states) to go on from; keep gets the same before every step but the first."""
    x, grid, frames, sound = [[clip.video, clip.audio] for clip in clips], clips[0].grid, clips[0].frames, clips[0].sound
    n, soft = 0 if sound is None else len(sound), getattr(clips[0], "soft", 0.)
    ctl = C.active_cancel() if cancel is None else cancel
    active, start, offer = None, begin[0] if begin else 0, early.active()
    heard = None if sound is None else sound.isfinite().all(1)
    own_schedule = frames and (soft or len(frames) == grid[0])       # fixed noise on given frames can hide the generation's noise level

    def hold(states, given):
        for (video, audio), frames in zip(states, given):
            for i, frame in frames.items():
                video[:, i:i + 1] = frame
            if n:
                audio[:n][heard] = sound[heard]

    if begin:
        x = [[a.to(b.device, copy=True) for a, b in zip(state, own)] for state, own in zip(begin[1], x)]
    if start < len(levels[0]) - 1 and ctl and (ctl.requested or ctl.cancelled):
        clips, x, active = C.drop(ctl, clips, x, active, start)
    rough = [clip.rough if soft else frames for clip in clips]       # what the model sees of the given frames: with a little noise if a clip is continued
    for i in range(start, len(levels[0]) - 1) if clips else ():
        t = [level[i] for level in levels]
        times = list(t)
        hold(x, rough)
        if frames:
            times[0] = torch.full((grid[0],), t[0], device=x[0][0].device)
            times[0][list(frames)] = soft
            times[0] = times[0].repeat_interleave(grid[1] * grid[2])
        if n:
            times[1] = torch.full((len(x[0][1]),), t[1], device=x[0][1].device)
            times[1][:n][heard] = 0
        timing = {"schedule_level": t[0]} if own_schedule else {}
        v = model.step(clips, x, *times, plan, loader, tick, **timing)
        clean = [[a - b * c for a, b, c in zip(*pair, t)] for pair in zip(x, v)]
        hold(clean, [frames] * len(clips))                                                  # so they also stay in the update below
        if not all((torch.isfinite(d[0]).all() & torch.isfinite(d[1]).all()).item() for d in clean):
            raise FloatingPointError(f"Step {i + 1} gave values that are not numbers. Lower the strength of the LoRA. Without a LoRA, undo any overclocking and restart ComfyUI. If it happens again, a weights file is damaged: delete it and download it again.")
        for j, level in enumerate(levels):
            r = level[i + 1] / t[j]
            for state, d in zip(x, clean):
                state[j] = state[j] * r + d[j] * (1 - r)
        if offer:
            offer.heard(i + 1, clean)
        after(i, [d[0] for d in clean])
        old = x
        if ctl and ctl.requested:
            clips, x, active = C.drop(ctl, clips, x, active, i + 1)
            if not clips:
                break
            rough = [clip.rough if soft else frames for clip in clips]
        if i + 2 < len(levels[0]):
            keep(i + 1, x)
        if offer and offer.wanted and levels[0][i + 1] > 0:
            offer.taken = i + 1
            return [d for state, d in zip(old, clean) if any(state is one for one in x)]
    return x
