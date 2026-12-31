"""Fewer experts, by choice: `experts` in 'Load Model'. An expert that is left out is never read, and its tokens go to the next best ones.

fewer_experts.safetensors holds how often 20 different clips used every expert, [picture sound text, layer, head, expert], each head's shares adding up to 1.
Every head keeps the same number, ranked by the largest of the three shares: 99% of a clip's tokens are picture, so a common ranking would leave out what the sound needs."""
import functools
import os

import torch

from .files import SafeFile
from .layout import EXPERT_LAYERS

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fewer_experts.safetensors")
CHOICES = ("all", "auto", "75%", "50%")
OWN = .5                                                             # auto: the part that every step after the first one uses
LOOK = 8192                                                          # tokens of a kind that wanted() asks: enough to rank 256 experts
GOES_ON = "A clip that goes on from another one can get light dots with {} of the experts. If it does, set 'experts' to all or auto in 'Load Model'."
HEADS, EXPERTS, LEAST = 16, 256, 8                                              # per head; every token takes 8
GAP = 64 << 10                                                       # bytes between two kept experts that are read along: cheaper than another read


def part(choice):
    """'all', '75%', .75 -> the part of the experts that stays. auto: from the second step on."""
    if choice in (None, "", "all"):
        return 1.
    if choice == "auto":
        return OWN
    text = str(choice).strip()
    try:
        n = float(text.rstrip("%")) / (100 if text.endswith("%") else 1)
    except ValueError:
        raise ValueError(f"experts must be one of {', '.join(CHOICES)}, not {choice!r}.") from None
    if not LEAST / EXPERTS <= n <= 1:
        raise ValueError(f"experts must be between {100 * LEAST / EXPERTS:.3g}% and 100%, not {choice!r}.")
    return n


def label(choice):
    if choice == "auto":
        return choice
    n = part(choice)
    return "all" if count(n) == EXPERTS else f"{100 * n:g}%"


def count(choice):
    """Experts per head."""
    return round(EXPERTS * part(choice))


@functools.lru_cache(maxsize=1)
def shares():
    return SafeFile(TABLE).tensor("share").float()


def per_step(choice, steps):
    """The part of the experts that each step reads."""
    return [1.] * min(1, steps) + [OWN] * (steps - 1) if choice == "auto" else [part(choice)] * steps


def varied(calculate, choice, steps):
    """calculate(part of the experts) -> a value per step. The same if the steps don't all read the same part."""
    parts = per_step(choice, steps)
    rows = {n: calculate(n) for n in set(parts)}
    return [rows[n][i] for i, n in enumerate(parts)]


def shared(choice):
    """For several generations at once: they share what is read, so none can choose for itself."""
    return "75%" if choice == "auto" else label(choice)


def rank(shares):
    """[3, ..., 256] -> a number per expert, the higher the more it is needed."""
    return shares.amax(0) + 1e-6 * shares.sum(0)


@functools.lru_cache(maxsize=1)
def usual():
    """[36, 16, 256] -> what every expert was worth to other clips."""
    return rank(shares())


def keep(score, n):
    """The n best of every head, as True."""
    return torch.zeros(score.shape, dtype=torch.bool).scatter_(-1, score.argsort(dim=-1, descending=True, stable=True)[..., :n], True)


@functools.lru_cache(maxsize=4)
def active(choice):
    """[36, 16, 256], True for the experts that stay. None: all, or the clip chooses."""
    n = count(choice)
    return None if n >= EXPERTS or choice == "auto" else keep(usual(), n)


def given(c):
    """For the model of a clip: which experts it uses."""
    return {} if getattr(c, "active", None) is None else {"active": c.active}


def planned(c):
    """The same for its plans. own: see loader.Plan."""
    return {"own": count("auto")} if getattr(c, "keep_experts", None) == "auto" else given(c)


def follows(refs, frames, length):
    """Whether a clip of this length goes on from another one, or leads to it: it has the memory of that clip, or latent frames in a row are given. Not if all are given: then only the sound is new."""
    at = set(frames or ())
    return getattr(refs, "before", None) is not None or len(at) < length and any(i + 1 in at for i in at)


def goes_on(choice, other):
    """What to tell somebody whose clip goes on from another one, see follows(). Seen on 31 December 2026: light dots on everybody who walks, or patches from the second clip on, with 75%. With all and with auto, the same clip was clean."""
    if other and choice != "auto" and count(choice) < EXPERTS:
        return GOES_ON.format(label(choice))


def wanted(src, router, bias, scale, sizes, a=0, top_k=8):
    """What the router would choose if all experts were there: the weight that each one gets, [16, 3, 256] for picture, sound and text.
    src [T, 16, 512]: the clip from token a on. sizes: tokens of each kind in the whole clip. Always the same tokens, and whole numbers, so that a clip in pieces gives the same sum."""
    from . import kernels as k
    result, start = torch.zeros(3, HEADS * EXPERTS, dtype=torch.int64, device=src.device), 0
    for kind, n in enumerate(sizes):
        step, low, high = max(1, n // LOOK), max(start, a), min(start + n, a + len(src))
        first = low + (start - low) % step
        if first < high:
            some = src[first - a:high - a:step].contiguous()
            _, weights, counts = k.route_all(some, router, bias, scale, *(() if top_k == 8 else (top_k,)))
            which = torch.arange(HEADS * EXPERTS, device=src.device).repeat_interleave(counts.reshape(-1).long(), output_size=weights.numel())
            result[kind].index_add_(0, which, (weights.reshape(-1).double() * (1 << 20)).round_().long())
        start += n
    return result.view(3, HEADS, EXPERTS).transpose(0, 1)


def own(weights, n):
    """The n experts per head for the next step. weights [clips, 16, 3, 256], from wanted(). Returns also what each one is worth."""
    weights = weights.double()
    worth = rank((weights / weights.sum(-1, keepdim=True).clamp_min(1)).mean(0).transpose(0, 1))
    return keep(worth, n), worth


def masked(bias, layer, active):
    """The router takes the 8 best of score + bias and weighs them by the score alone: with this bias it never takes one that is left out."""
    if active is None:
        return bias
    return bias.masked_fill(~active[layer - EXPERT_LAYERS[0]].reshape(-1).to(bias.device), -1e4)


def runs(mask, size):
    """[256] -> [(first, last + 1)] of neighbours that are read together. size: bytes per expert."""
    result, near = [], GAP // size
    for e in mask.nonzero()[:, 0].tolist():
        if result and e - result[-1][1] <= near:
            result[-1][1] = e + 1
        else:
            result.append([e, e + 1])
    return result


def fitting(choice, index):
    """(the choice for this file, a line if it is another one). Some files pack many experts together, and every step reads them all: leaving some out would only change the clip."""
    if label(choice) != "all" and (index.get("entropack") or index.get("latentflow") or index.get("source") == "NVFP4"):
        return "all", "experts: all are used, because this file packs many of them together and every step reads the whole of it. QTIP Mix, our 1-2-4 bit set, 4 bits and ConvRot can leave some out."
    held = index.get("held", 1.)                                    # the files of partial.py
    if held < 1 and (choice == "auto" or part(choice) > held):
        return f"{100 * held:g}%", "" if label(choice) == "all" else f"experts: {100 * held:g}%, because this download holds no more. 'Download weights' in the right-click menu of 'Load Model' adds the others."
    return label(choice), ""


def line(choice):
    if choice == "auto":
        return f"experts auto: the first step uses all, every other one the {count(choice)} of {EXPERTS} per head that the step before asked for most, for picture, sound and text apart. The clip comes out differently than with all."
    return f"experts {label(choice)}: every layer reads {count(choice)} of the {EXPERTS} experts per head, those that other clips needed most, for picture, sound and text apart. The clip comes out differently than with all."
