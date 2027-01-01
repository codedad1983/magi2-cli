"""What 'MAGI-2 Home Change Shape' does: a finished clip lies on a canvas of another shape. What is empty around it is an area for 'Improve Clip' (improve.py): MAGI-2 paints it, the clip itself stays."""
import math

import torch
import torch.nn.functional as F

from .continued import pieces, steady
from .improve import CELL, SIZES
from .inputs import scaled
from .settings import SetupError

SHAPES = ["9:16", "4:5", "3:4", "1:1", "4:3", "16:9", "21:9"]
SAME, WHOLE = "as the clip", "the clip keeps its size"               # as many pixels as the clip has, or the clip's own pixels one by one
SIZE = [SAME, WHOLE, *list(SIZES)[1:]]
MIDDLE, PLACES = "middle", ["middle", "left", "right", "top", "bottom"]
CALM = 1.                                                            # seconds over which the cut that follows something is smoothed


def layout(w, h, shape, size=SAME, zoom=1., width=0, height=0):
    """(width, height of the canvas, width, height of the clip on it) for a clip w x h. The canvas has steps of 16; a strip narrower than that is not worth painting, so the clip gets that much larger."""
    a, b = map(float, shape.split(":"))
    ratio = width / height if width and height else a / b
    if width or height:
        W, H = (max(CELL, round(v / CELL) * CELL) for v in (width or height * ratio, height or width / ratio))
        scale = min(W / w, H / h) * zoom
    elif size == WHOLE:
        W = max(w, h * ratio) / zoom
        W, H = (max(CELL, int(v + 1e-6) // CELL * CELL) for v in (W, W / ratio))
        scale = 1.
    else:
        area = SIZES.get(size) or w * h
        W, H = (max(CELL, round(v / CELL) * CELL) for v in (math.sqrt(area * ratio), math.sqrt(area / ratio)))
        scale = min(W / w, H / h) * zoom
    for whole, part in ((W, w), (H, h)):
        if 0 < whole - part * scale < CELL:
            scale = whole / part
    return W, H, max(1, round(w * scale)), max(1, round(h * scale))


def spots(follow, fps):
    """Masks [n, h, w] -> [n, 2]: where in the picture their middle lies, from 0 to 1 (x, y), moving calmly. Where a mask is empty, between its neighbours. None if all are empty."""
    found = []
    for i, x in enumerate(follow.reshape(-1, *follow.shape[-2:])):
        x = x.float().clamp(0, 1)
        total = x.sum().item()
        if total > 0:
            h, w = x.shape
            found.append((i, (x.sum(0) @ (torch.arange(w) + .5)).item() / total / w, (x.sum(1) @ (torch.arange(h) + .5)).item() / total / h))
    if not found:
        return None
    n, out = i + 1, []
    for t in range(n):
        after = next((k for k, one in enumerate(found) if one[0] >= t), len(found) - 1)
        b, a = found[after], found[max(0, after - 1)]
        share = 1. if b[0] <= t or a is b else (t - a[0]) / (b[0] - a[0])
        out.append([a[k] + (b[k] - a[k]) * share for k in (1, 2)])
    out, r = torch.tensor(out, dtype=torch.float64), min(n - 1, round(CALM * fps))
    if r:
        weight = torch.hann_window(2 * r + 3, periodic=False, dtype=torch.float64)[1:-1]
        long = torch.cat([2 * out[:1] - out[1:r + 1].flip(0), out, 2 * out[-1:] - out[-r - 1:-1].flip(0)])        # mirrored around its ends: a steady movement stays steady there
        out = (long.unfold(0, 2 * r + 1, 1) @ (weight / weight.sum()))
    return out.clamp(0, 1)


def offsets(canvas, clip, place=MIDDLE, move=(0, 0), at=None):
    """[(left, top)] of the clip on the canvas, one for all frames or one for each. Below 0: the clip is larger than the canvas there, and something of it is cut off. at: spots() that stay in the picture."""
    out = []
    for x in [(.5, .5)] if at is None else at.tolist():
        one = []
        for side, (whole, part, first, last) in enumerate(zip(canvas, clip, ("left", "top"), ("right", "bottom"))):
            free = whole - part
            if free < 0:
                here = whole / 2 - x[side] * part
            else:
                here = 0 if place == first else free if place == last else free // 2
            one.append(int(min(max(round(here) + move[side], min(0, free)), max(0, free))))
        out.append(tuple(one))
    return out[:1] if len(set(out)) == 1 else out


def filled(seen, W, H, left, top):
    """Frames [n, h, w, 3] on a canvas W x H, with their upper left corner at (left, top). Around them, their edges go on, blurred: light and colours for the model to begin from."""
    n, h, w = seen.shape[:3]
    if (w, h) == (W, H):
        return seen
    x = F.interpolate(seen.movedim(-1, 1).float(), size=tuple(max(1, round(v / CELL)) for v in (h, w)), mode="area")
    a, b, wide, high = round(left / CELL), round(top / CELL), W // CELL, H // CELL
    x = F.pad(x, (a, max(0, wide - a - x.shape[3]), b, max(0, high - b - x.shape[2])), mode="replicate")
    for _ in range(3):
        x = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), 5, 1)
    out = F.interpolate(x, size=(H, W), mode="bilinear").movedim(1, -1).to(seen).contiguous()
    out[:, top:top + h, left:left + w] = seen
    return out


class Canvas:
    """A clip on its canvas, for continued.pieces(). It is laid there piece by piece, each time anew: so a long clip never fills the RAM."""
    def __init__(self, video, fps, shape, size=SAME, zoom=1., place=MIDDLE, move=(0, 0), follow=None, width=0, height=0):
        self.video = video = steady(video)
        self.fps = float(fps if isinstance(video, torch.Tensor) else video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate)
        first = next(iter(pieces(video)), None)
        if first is None:
            raise SetupError("The clip has no pictures. Choose another file, or check what is connected to video.")
        self.old = first.shape[2], first.shape[1]
        self.W, self.H, self.w, self.h = layout(*self.old, shape, size, zoom, width, height)
        if self.w >= self.W and self.h >= self.H:
            raise SetupError(f"Nothing is missing: at {self.W} x {self.H}, the clip fills the whole picture. Choose another shape{', or a lower zoom' if zoom > 1 else ''}.")
        self.cut = self.w > self.W or self.h > self.H
        at = spots(follow, self.fps) if follow is not None and self.cut else None
        self.at = offsets((self.W, self.H), (self.w, self.h), place, move, at)
        self.new = 1 - min(self.w, self.W) * min(self.h, self.H) / (self.W * self.H)
        self.line = f"Paints what is missing: {self.old[0]} x {self.old[1]} -> {self.W} x {self.H}, {self.new:.0%} of the picture is new."

    def get_frame_rate(self):
        return self.fps

    def missing(self):
        """[1, H, W]: 1 where the canvas is empty. The same in all frames: where the clip is cut, it covers the canvas from side to side."""
        left, top = self.at[0]
        out = torch.ones(1, self.H, self.W)
        out[:, max(0, top):top + self.h, max(0, left):left + self.w] = 0
        return out

    def pieces(self, sound=None, n=16):
        at = 0
        for x in pieces(self.video, sound, n):
            if (self.w, self.h) != (x.shape[2], x.shape[1]):
                x = scaled(x.movedim(-1, 1), self.w, self.h, "stretch").movedim(1, -1).clamp(0, 1)
            for some in [x] if len(self.at) == 1 else x.split(1):
                left, top = self.at[min(at, len(self.at) - 1)]
                yield filled(some[:, max(0, -top):self.H - top, max(0, -left):self.W - left], self.W, self.H, max(0, left), max(0, top))
                at += len(some)
