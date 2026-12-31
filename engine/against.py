"""A negative prompt without cfg and without a second pass: the picture's tokens are pushed away from it inside attention.

Normalized Attention Guidance (Chen et al., arXiv 2505.21179) computes attention twice, with the prompt and with the negative one, moves the first result away from the second, and limits how far. ComfyUI's
nodes for Wan (KJNodes, WanVideoNAG) do that in the cross attention, where only text is read. MAGI-2 has one attention for everything, so a second one would cost as much as the first. What differs
between the two is only what the picture reads from the text. So only that is computed twice here, in plain PyTorch, and it counts as much as the text does in the whole attention:

    difference = share of the text * (mean value read from the prompt - mean value read from the negative prompt)

As in Value Sign Flip (Guo et al., arXiv 2508.10931), only the picture meets the negative prompt. Sound and prompt never see it. The negative tokens go through all layers beside the clip: they look at the
clip and at themselves, as they would in a clip of their own, and use the experts that are there anyway. The attention of the clip itself is not touched, so every method works, and the learned sink, the
gates and the LoRAs count as in the model. The share of the text is an estimate: keys of the picture count one by one in the token's own block, and as mean and variance in all others."""
import logging
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import kernels as k
from .layout import STREAMS, WIDTH, rope, time_features
from .report import Changed
from .when import border

log = logging.getLogger("MAGI-2 Home")
KEY = "magi2_against"                                                # in a CONDITIONING: a tuple of Choice
TAU, ALPHA = 2.5, .25                                                # as in the paper: the longest result, in lengths of the usual one, and how much of it is mixed in
STRENGTH = 2.5                                                       # ALPHA * (scale - 1): 11, the scale of WanVideoNAG
UNTIL = .75                                                          # noise level. Below it a clip gets only its fine detail: after step 6 of 8, 12 of 16
AFTER, FROM = .25, .96                                               # the part of the steps before it acts. There, people and places are decided: with a push there, one man became two. FROM: as a noise level, in workflows from 2.9.1
BLOCK, ROWS = 64, 4096
SCALE = 128 ** -.5


@dataclass(frozen=True, eq=False)
class Choice:
    """text: the negative prompt, [n, 5120]. prompt: the one it belongs to. Only clips of this prompt get it, so cfg can have a negative prompt of its own."""
    text: object = field(repr=False)
    prompt: object = field(repr=False)
    strength: float = STRENGTH
    after: object = None                                             # the part of the steps before it acts. None: up to FROM

    def __eq__(self, other):                                         # the session asks whether the settings are still the same
        return isinstance(other, Choice) and (self.strength, self.after) == (other.strength, other.after) and _same(self.text, other.text) and _same(self.prompt, other.prompt)
    __hash__ = None


def into(files, text):
    """What 'MAGI-2 Home Load Model' gives, with the negative prompts that travel in the text: a CONDITIONING, or the copy of it in a guider."""
    found = kept(text)
    return {**files, "options": {**(files.get("options") or {}), "against": found}} if found else files


def kept(text):
    parts = [c if isinstance(c, dict) else c[1] for c in text] if isinstance(text, (list, tuple)) else []
    return tuple(one for c in parts if isinstance(c, dict) for one in c.get(KEY) or ())


def _same(a, b):
    return a.shape == b.shape and torch.equal(a.float().cpu(), b.float().cpu())


def _found(options, text):
    return next((c for c in options.get("against") or () if c.strength and _same(c.prompt, text) and not _same(c.text, text)), None)


def texts(options, wanted):
    """The negative prompts of these prompts: the model encodes them with the others."""
    return [c.text for c in (_found(options, t) for t in wanted) if c]


def room_gb(options, tokens):
    """The card's memory for it, beside attention."""
    return .6 + 6.6e-6 * tokens if options.get("against") else 0.


def give(model, clip, options, text, pieces=False):
    """Puts the negative prompt into a clip of this prompt. -> what the report says, or None"""
    choice = _found(options, text)
    if choice is None:
        same = any(_same(c.prompt, text) and c.strength for c in options.get("against") or ())
        return Changed("Negative prompt: it is the same as the prompt, so it changes nothing.") if same else None
    if pieces:
        return Changed("Negative prompt: not used, because this clip is computed in pieces. A smaller or shorter clip can use it.")
    clip.against = Against(model.project(choice.text), choice.strength, clip, choice.after)
    return f"Negative prompt: strength {choice.strength:g} in the steps that begin at a noise level from {min(1., clip.against.first_level):.3g} to {UNTIL:g}, {clip.against.T} tokens. Experimental."


class Against:
    """The negative prompt of one clip: its tokens travel through Model.step like a small clip."""
    sparse = against = first = None

    def __init__(self, text, strength, clip, after=None):
        self.text, self.strength, self.clip, self.T = text, strength, clip, len(text)
        self.first_level = FROM if after is None else border(after)
        self.sizes, self.rope = [0, 0, self.T], rope((1, 1, 1), 1, self.T, clip.rope.device)[-self.T:]      # a text token's position doesn't depend on the clip
    loras = property(lambda self: getattr(self.clip, "loras", None))

    def on(self, level):
        return UNTIL <= float(level.max() if torch.is_tensor(level) else level) <= self.first_level

    def streams(self):
        s = torch.zeros((self.T, STREAMS * WIDTH), device=self.text.device, dtype=torch.bfloat16)
        s[:] = self.text
        s[:, :64] = time_features(64, torch.zeros(self.T, device=s.device)).bfloat16()
        return s

    def attention(self, layer, x, clip, mixed, usual):
        """usual(): the clip's own attention, x [T, 6144] in place. mixed: the negative tokens' (input, post, res) of this branch; their result waits in `first` for their turn in the layer."""
        y, *rest = mixed
        clip_in, own = _Reader(layer, x, clip), _Reader(layer, y, self)
        text = clip.T - clip.sizes[2]
        blocks, (q, key, v) = _Blocks(text, x.device), own.all()
        seen = _Seen(q, layer.sinks)
        for kind, a, b in clip_in.rows(0, text):
            keys, values = clip_in.keys(kind, a, b)
            blocks.add(a, keys)
            seen.add(keys, values)
        seen.add(key, v)
        y = own.out(2, 0, self.T, seen.result().transpose(0, 1))
        del seen, q
        words = _join([clip_in.keys(kind, a, b) for kind, a, b in clip_in.rows(text, clip.T)])
        usual()
        far = blocks.done()
        for kind, a, b in clip_in.rows(0, clip.V):
            near = clip_in.keys(kind, a, b)[0]
            push = x.new_empty((b - a, 64, 128))
            for g in range(8):
                push[:, g * 8:g * 8 + 8] = difference(clip_in.queries(kind, a, b, g), a, near[g], far, g, (words[0][g], words[1][g]), (key[g], v[g]), layer.sinks[g * 8:g * 8 + 8]).transpose(0, 1).to(push.dtype)
            x[a:b] = limited(x[a:b].float(), clip_in.out(kind, a, b, push).float(), self.strength).to(x.dtype)
            del push, near
        self.first = y, *rest


def difference(q, start, near, far, g, words, against, sinks):
    """What q [8, n, 128], picture tokens from `start` on, reads from the prompt beyond what it would read from the negative one, times the share of the prompt in its whole attention. near [n, 128]: their own keys."""
    def read(key, v):
        score = q @ key.T * SCALE
        return score.logsumexp(2, keepdim=True), score.softmax(2) @ v
    (much, mine), (_, other) = read(*words), read(*against)
    n, (mean, var, count) = q.shape[1], far
    score = q @ mean[g].T * SCALE + (.5 * SCALE ** 2 * (q.square() @ var[g].T)).clamp(max=math.log(BLOCK)) + count.log()
    at = torch.arange(start, start + n, device=q.device) // BLOCK
    m = -(-n // BLOCK)
    own = F.pad(near, (0, 0, 0, m * BLOCK - n)).view(m, BLOCK, 128)
    close = torch.einsum("hbqc,bkc->hbqk", F.pad(q, (0, 0, 0, m * BLOCK - n)).view(8, m, BLOCK, 128), own) * SCALE
    if m * BLOCK > n:
        close[:, -1, :, n - m * BLOCK:] = -torch.inf
    score[:, torch.arange(n, device=q.device), at] = close.logsumexp(3).view(8, -1)[:, :n]
    rest = torch.logaddexp(score.logsumexp(2, keepdim=True), sinks.float()[:, None, None])      # the sink counts, and its value is 0
    return torch.sigmoid(much - rest) * (mine - other)


def limited(x, push, strength):
    """x + strength * push, no further than the paper's limit. Lengths are sums of absolute values, as there."""
    far = x + strength / ALPHA * push
    size, most = far.abs().sum(1, keepdim=True), TAU * x.abs().sum(1, keepdim=True)
    return x + ALPHA * (far * (most / size.clamp_min(1e-20)).clamp(max=1.) - x)


def _join(parts):
    return tuple(torch.cat(some, 1) for some in zip(*parts))


class _Reader:
    """Queries, keys, values and gates of a layer's attention for some of the tokens, from its input x, which may be overwritten afterwards."""
    def __init__(self, layer, x, clip):
        self.layer, self.sizes, self.rope = layer, clip.sizes, clip.rope
        lora = getattr(layer, "lora", None) or {}
        self.lora, self.lora_out = lora.get("attention.linear_qkv"), lora.get("attention.linear_proj")
        self.more = self.lora.down(x, self.sizes, layer.norm) if self.lora else None
        self.xq, self.sx = k.quant_in(x, layer.norm, self.sizes)
        self.gate, start = torch.empty((len(x), 64), device=x.device), 0
        for kind, n in enumerate(self.sizes if len(layer.gate) > 1 else [len(x)]):
            if n:
                k.gates(x[start:start + n], layer.gate[kind], self.gate[start:start + n])
            start += n

    def rows(self, first, last):
        """(kind, from, to) for the tokens from first to last, each of one kind, and from a multiple of BLOCK on as far as the kinds allow."""
        start = 0
        for kind, n in enumerate(self.sizes):
            a, b = max(first, start), min(last, start + n)
            while a < b:
                to = min(b, a // BLOCK * BLOCK + ROWS)
                yield kind, a, to
                a = to
            start += n

    def raw(self, kind, a, b, part):
        """1024 rows of the matrix for queries (0 to 7), keys (8) or values (9)."""
        rows, (w, sw) = slice(part * 1024, part * 1024 + 1024), self.layer.qkv(kind)
        out = k.mm8(self.xq[a:b], self.sx[a:b], w[rows], sw[rows])
        return k.lora_out(self.more[a:b], self.lora.part(kind)[1][rows], out) if self.lora else out

    def turned(self, kind, a, b, part, norm):
        out = torch.empty((8, b - a, 128), dtype=torch.bfloat16, device=self.xq.device)
        k.norm_rope(self.raw(kind, a, b, part), 0, 8, norm[kind if len(norm) > 1 else 0].contiguous(), self.rope[a:b], out, 0)
        return out.float()

    def queries(self, kind, a, b, g):
        return self.turned(kind, a, b, g, self.layer.q_norm)

    def keys(self, kind, a, b):
        return self.turned(kind, a, b, 8, self.layer.k_norm), self.raw(kind, a, b, 9).view(-1, 8, 128).transpose(0, 1).float()

    def all(self):
        """Of the negative prompt: queries [64, n, 128], keys and values [8, n, 128]."""
        n = len(self.xq)
        return torch.cat([self.queries(2, 0, n, g) for g in range(8)]), *self.keys(2, 0, n)

    def out(self, kind, a, b, y):
        """y [tokens, 64, 128], a result of attention, through the gates and the last matrix."""
        y = (y.float() * torch.sigmoid(self.gate[a:b].float())[:, :, None]).flatten(1).bfloat16()
        q, scale = k.quant_blocks(y)
        out = k.mm8(q, scale, *self.layer.proj(kind), bm=256)
        return k.lora_out(k.lora_in(y, self.lora_out.part(kind)[0]), self.lora_out.part(kind)[1], out) if self.lora_out else out


class _Blocks:
    """Mean and variance of the keys in every block of 64 tokens."""
    def __init__(self, tokens, device):
        n = -(-tokens // BLOCK)
        self.sum, self.square, self.count = torch.zeros((8, n, 128), device=device), torch.zeros((8, n, 128), device=device), torch.zeros(n, device=device)

    def add(self, start, keys):
        at = torch.arange(start, start + keys.shape[1], device=keys.device) // BLOCK
        self.sum.index_add_(1, at, keys)
        self.square.index_add_(1, at, keys.square())
        self.count.index_add_(0, at, torch.ones_like(at, dtype=torch.float32))

    def done(self):
        mean = self.sum / self.count[:, None]
        return mean, (self.square / self.count[:, None] - mean.square()).clamp_min(0), self.count


class _Seen:
    """Attention of the negative tokens' queries q [64, n, 128], fed with keys and values part by part. It begins with the sink, whose value is 0."""
    def __init__(self, q, sinks):
        self.q = q.view(8, 8, -1, 128) * SCALE
        self.top = sinks.float().view(8, 8, 1, 1).expand(8, 8, q.shape[1], 1).clone()
        self.weight, self.sum = torch.ones_like(self.top), torch.zeros_like(self.q)

    def add(self, key, v):
        score = self.q @ key[:, None].mT
        top = torch.maximum(self.top, score.amax(3, keepdim=True))
        old, w = (self.top - top).exp(), (score - top).exp()
        self.weight, self.sum, self.top = self.weight * old + w.sum(3, keepdim=True), self.sum * old + w @ v[:, None], top

    def result(self):
        return (self.sum / self.weight).flatten(0, 1)
