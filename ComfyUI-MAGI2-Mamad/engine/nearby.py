"""Long clips: in the second half of the steps, every picture token compares itself only with the seconds around it, and with all sound, text and references. The first half, where the model decides movement, places and people, sees everything.
The clip stays one stream, so there is no border and nothing is computed twice. What lies further away still arrives, from layer to layer."""
import functools
from dataclasses import dataclass

import torch

from .when import border

BLOCK = 128                                                           # tokens: the keys are packed in blocks of so many
SECONDS, LONGER = 4., 31.                                             # auto: so far to each side, in clips that are longer than this. A clip of 30 s has 30.4


@dataclass(frozen=True)
class Choice:
    """seconds: how far a token sees to each side, -1: auto. whole: the part of the steps that see everything. together: latent frames that share their keys; more is faster to start and sees a little further."""
    seconds: float = -1.
    whole: float = .5
    together: int = 4


def choose(seconds):
    """What the attention node was set to -> Choice, or None for 0. -1, automatic, is off until clips of a minute are clean; Choice(-1) still knows its 4 seconds."""
    return Choice(float(seconds)) if seconds > 0 else None


def reach(choice, seconds):
    """How many seconds a token of a clip of this length sees to each side. 0: all of it."""
    if choice is None or not choice.seconds:
        return 0.
    if choice.seconds < 0:
        return SECONDS if seconds > LONGER else 0.
    return choice.seconds if 2 * choice.seconds < seconds else 0.


def ways(V, S, T, one, frames, each, together):
    """[(first query, end, its blocks of keys or None for all)]. V: picture tokens, S: with references, T: all, one: tokens per latent frame, each: latent frames seen to each side."""
    out, last, at = [], (T + BLOCK - 1) // BLOCK, 0
    for f in range(0, frames, together):
        end = min(V, (f + together) * one)
        end = V // BLOCK * BLOCK if end == V else end // BLOCK * BLOCK                    # queries come in whole blocks; the block with the picture's end goes with the rest
        if end > at:
            a, b = max(0, (at // one - each) * one) // BLOCK, min(V, ((end - 1) // one + 1 + each) * one)
            b = min((b + BLOCK - 1) // BLOCK, V // BLOCK)
            out.append((at, end, None if a == 0 and b == V // BLOCK else (a, b, V // BLOCK, last)))
            at = end
    out.append((at, T, None))                                                             # sound, text and references see everything
    return out


def frames_of(seconds, fps):
    return max(1, round(seconds * fps / 4))


def give(clip, choice, fps):
    """Before the first step. A clip in which every token sees everything anyway stays as it is."""
    t, h, w = clip.grid
    seconds = reach(choice, t * 4 / fps)
    if not seconds:
        return clip
    some = ways(clip.V, clip.S, clip.T, h * w, t, frames_of(seconds, fps), choice.together)
    if any(blocks for _, _, blocks in some):
        clip.near, clip.whole = some, choice.whole
    return clip


def line(clip, choice, fps):
    """What the report says, or None."""
    if getattr(clip, "near", None):
        return f"Nearby attention: in the second half of the steps, the picture sees {reach(choice, clip.grid[0] * 4 / fps):g} s before and after each moment, and all sound, text and references. Experimental."
    if choice is not None and choice.seconds > 0:
        return f"Nearby attention: not used. The clip is too short for nearby_seconds {choice.seconds:g}: it sees all of itself anyway."


def begin(clip, level):
    """At the start of a step at this noise level."""
    if getattr(clip, "near", None):
        clip.close = float(level.max() if torch.is_tensor(level) else level) <= border(clip.whole)


def attend(k, packed, sinks, T, gate, some, start=0):
    """k.attend8 with fewer pairs. packed: (q, sq, k, sk, v, sv). For a clip in pieces, the queries and gates of the tokens from `start` on, a whole number of blocks."""
    q, sq, key, sk, v, sv = packed
    out = torch.empty((len(gate), len(q) * 128), dtype=torch.bfloat16, device=q.device)
    for a, b, blocks in some:
        a, b = max(0, a - start), min(len(gate), b - start)
        if a >= b:
            continue
        if blocks is None:
            seen, n = (key, sk, v), T
        else:
            first, end, rest, last = blocks
            seen = tuple(torch.cat((x[:, first:end], x[:, rest:last]), 1) for x in (key, sk, v))
            n = T - (first + rest - end) * BLOCK
        stop = min(q.shape[1], (b + BLOCK - 1) // BLOCK * BLOCK)
        out[a:b] = k.attend_part(q[:, a:stop].contiguous(), sq[:, a:stop].contiguous(), *seen, sv, sinks, n, gate[a:b].contiguous())
    return out


# ---- for the plan and the time

@functools.lru_cache(256)
def share(choice, tokens, picture, frames, fps, references=0):
    """The part of all pairs of tokens that a step in the second half computes. picture: the clip's own picture tokens."""
    seconds = reach(choice, frames * 4 / fps)
    if not seconds or frames < 2:
        return 1.
    some = ways(picture, picture + references, tokens, picture // frames, frames, frames_of(seconds, fps), choice.together)
    return sum((b - a) * min(tokens, tokens if x is None else (x[1] - x[0] + x[3] - x[2]) * BLOCK) for a, b, x in some) / tokens ** 2


def room_gb(choice, tokens, picture, frames, fps, references=0):
    """The card's memory for the copies in attend(): the keys and values that some frames see, their queries and their result."""
    seconds = reach(choice, frames * 4 / fps)
    if not seconds or frames < 2:
        return 0.
    one = picture // frames
    seen = min(picture, (2 * frames_of(seconds, fps) + choice.together + 1) * one) + tokens - picture
    return (seen * 8 * 128 * 3 + (choice.together + 1) * one * 64 * 128 * 3) / 1e9


def works(choice, level):
    """Whether a step at this noise level belongs to the second half."""
    return choice is not None and level <= border(choice.whole)


def fitted(options, tokens, width, height, seconds, fps, references=0):
    """The sampler's options, with the memory that this clip needs for it as near_gb."""
    if not options or options.get("nearby") is None:
        return options
    from .layout import lengths
    frames = lengths(seconds, fps)[0]
    return {**options, "near_gb": room_gb(options["nearby"], tokens, frames * (width // 16) * (height // 16), frames, fps, references)}
