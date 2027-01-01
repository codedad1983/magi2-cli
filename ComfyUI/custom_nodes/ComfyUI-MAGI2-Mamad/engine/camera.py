"""A camera move through a still picture, or through a finished clip: the rough video of 'MAGI-2 Home Camera Move'. NumPy alone, on the processor.

Every pixel has a nearness, 1 for the nearest and FAR for the farthest: one through its distance. For each pixel of a new frame its ray is followed from near to far until it meets the picture's surface.
With a depth picture there are two layers: what stands in front, and the scene without it, filled softly from what is around. Outside the picture its edge is mirrored, softer with every step away from it."""
import math
import re

import numpy as np

AREA = 896 * 512                                                     # pixels of the rough video at most: what the model takes of a reference video
FAR = .25                                                            # the farthest point is four times as far away as the nearest
COARSE = 4                                                           # rays are followed on a grid of so many pixels
FRONT = .1                                                           # so much nearer than its surroundings is a thing that stands in front of them
SIDE = .5                                                            # around the picture, as a share of its size
STILL, HANDHELD = "still", "handheld"
MOVES = {                                                            # name -> (way, direction)
    "push in": ("push", 1), "pull back": ("push", -1),
    "pan left": ("pan", -1), "pan right": ("pan", 1),
    "tilt up": ("tilt", 1), "tilt down": ("tilt", -1),
    "slide left": ("slide", -1), "slide right": ("slide", 1),
    "crane up": ("crane", 1), "crane down": ("crane", -1),
    "orbit left": ("orbit", -1), "orbit right": ("orbit", 1),
    HANDHELD: ("", 0), STILL: ("", 0),
}
EASINGS = {
    "soft start and end": lambda t: t * t * (3 - 2 * t),
    "steady": lambda t: t,
    "soft start": lambda t: t * t,
    "soft end": lambda t: t * (2 - t),
}
START, END = "at the start", "at the end"                            # when the clip shows the picture as it is


# ---- where the camera is

def size_for(w, h, width=0, height=0, most=AREA):
    """The size of the rough video: the shape of the picture, or of width x height, in steps of 16, at most `most` pixels. None: as many as it has."""
    if width or height:
        w, h = width or height * w / h, height or width * h / w
    scale = min(1., math.sqrt(most / (w * h))) if most else 1.
    return tuple(max(16, round(v * scale / 16) * 16) for v in (w, h))


def most_for(clip, latent, width=0, height=0):
    """size_for(most=): the clip begins with the rough video, so your own size counts, and a finished clip keeps its size. A picture, or a video that is only a reference: at most AREA."""
    return None if latent and (clip or width or height) else AREA


def path(frames, fps, distance=1., easing="soft start and end", start=0., duration=0., at=START):
    """How far the move is in every frame. The picture as it is stands at 0. duration: seconds of the move, 0 is until the end."""
    whole = max(1e-6, (frames - 1) / fps)
    long = duration or max(1e-6, whole - start)
    way = EASINGS[easing](np.clip((np.arange(frames) / fps - start) / long, 0, 1))
    return distance * (way - way[-1] if at == END else way)


def _angle(a):
    """20 degrees for 1, never more than 45."""
    return math.copysign(math.radians(45) * (1 - math.exp(-.588 * abs(a))), a)


def pose(move, a, middle):
    """(place [3], yaw, pitch) after the way `a`. x to the right, y down, z forward; yaw to the right, pitch up. The nearest point is 1 away, `middle` is the distance of what stands in the middle."""
    way, sign = MOVES[move]
    a = a * sign
    if way == "push":
        return (0, 0, .9 * (1 - math.exp(-.5 * a)) if a > 0 else .45 * a), 0, 0                     # never as far as the nearest point
    if way == "pan":
        return (0, 0, 0), _angle(a), 0
    if way == "tilt":
        return (0, 0, 0), 0, .7 * _angle(a)
    if way == "slide":
        return (.35 * a, 0, 0), 0, 0
    if way == "crane":
        return (0, -.3 * a, 0), 0, -.5 * math.atan(.3 * a / middle)                                # looks back a little at what it leaves
    if way == "orbit":
        turn, middle = _angle(a), min(middle, 1.8)                   # around a far mountain, what is near would fly past
        return (middle * math.sin(turn), 0, middle * (1 - math.cos(turn))), -turn, 0
    return (0, 0, 0), 0, 0


def shake(frames, fps, strength, seed=0, at=START):
    """[frames, 6]: place, yaw, pitch and roll of a hand that holds the camera. 0 where the picture is as it is."""
    if not strength:
        return np.zeros((frames, 6))
    dice, t = np.random.default_rng(seed), np.arange(frames) / fps
    out = np.zeros((frames, 6))
    for i, much in enumerate((.012, .012, .008, math.radians(.9), math.radians(.8), math.radians(.45))):
        for hz, share in ((.35, .6), (.9, .3), (2.1, .1)):                                       # breath and steps, and a little trembling
            out[:, i] += much * share * np.sin(2 * np.pi * (hz * dice.uniform(.8, 1.2) * t + dice.uniform()))
    away = t[::-1] if at == END else t
    return strength * out * np.clip(away / .6, 0, 1)[:, None]


def _turn(yaw, pitch, roll):
    a, b, c = yaw, pitch, roll
    y = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    x = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return y @ x @ z


# ---- the picture and its depth

def soften(x, r):
    """[H, W, C] with the mean of the 2r + 1 pixels around each, twice in both directions."""
    r = int(r)
    if r < 1:
        return x
    for _ in range(2):
        for axis in (0, 1):
            pad = [(0, 0)] * x.ndim
            pad[axis] = (r + 1, r)
            sums = np.cumsum(np.pad(x, pad, "edge"), axis, dtype=np.float64)
            n = sums.shape[axis]
            x = ((np.take(sums, range(2 * r + 1, n), axis) - np.take(sums, range(n - 2 * r - 1), axis)) / (2 * r + 1)).astype(np.float32)
    return x


def guess(h, w, upright=.8):
    """Nearness from 0 to 1 without a depth picture: the ground comes closer towards the lower edge, the middle stands halfway. upright: how much it stands instead of lying on the ground."""
    y, x = (np.arange(h, dtype=np.float32) + .5) / h, (np.arange(w, dtype=np.float32) + .5) / w
    ground = np.clip((y - .45) / .55, 0, 1)[:, None] ** 1.2
    middle = np.exp(-((x[None] - .5) / .22) ** 4) * np.exp(-((y[:, None] - .6) / .38) ** 4)
    return ground * (1 - upright * middle) + .5 * upright * middle


def nearness(depth, near_is_white=True):
    """A depth picture [H, W] of any range -> 0 for the farthest to 1 for the nearest."""
    a, b = np.percentile(depth, (1, 99))
    if b - a < 1e-6:                                                 # one single value: a flat picture
        return np.full(depth.shape, .5, np.float32)
    d = np.clip((depth - a) / (b - a), 0, 1).astype(np.float32)
    return d if near_is_white else 1 - d


def around(x, r):
    """[H, W] without everything that is nearer than its surroundings and narrower than 2r + 1 pixels. Ground that comes closer stays."""
    for best in (np.min, np.max):
        for axis in (0, 1):
            wide = np.pad(x, [(r, r) if a == axis else (0, 0) for a in (0, 1)], "edge")
            x = best(np.lib.stride_tricks.sliding_window_view(wide, 2 * r + 1, axis), -1)
    return x


def filled(x, there, sizes):
    """[H, W, C] with new values where there [H, W] is 0: the mean of what is there nearby, from as near as possible."""
    there = there.astype(np.float32)[..., None]
    out, open_ = x * there, 1 - there
    for r in sizes:
        weight = soften(there, r)
        good = open_ * np.clip(weight / .05, 0, 1)
        out, open_ = out + good * soften(x * there, r) / np.maximum(weight, 1e-6), open_ - good
    return out + open_ * (x * there).sum((0, 1)) / max(1e-6, float(there.sum()))


def look(image, x, y):
    """image [H, W, C] between its pixels. Outside, its edge goes on."""
    h, w = image.shape[:2]
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    left, top = np.minimum(x.astype(np.int32), max(0, w - 2)), np.minimum(y.astype(np.int32), max(0, h - 2))
    fx, fy = (x - left).astype(np.float32)[..., None], (y - top).astype(np.float32)[..., None]
    flat, at, right, down = image.reshape(h * w, -1), top * w + left, int(w > 1), w * int(h > 1)
    upper = flat[at] * (1 - fx) + flat[at + right] * fx
    lower = flat[at + down] * (1 - fx) + flat[at + down + right] * fx
    return upper * (1 - fy) + lower * fy


class Layer:
    """picture: [h, w, 3 or 4], the fourth is how much there is of it. near: [rows, columns] on the coarse grid. known: [h, w], 0 where a colour was only filled in."""
    def __init__(self, picture, near, pad, known):
        self.near, self.low = near[..., None], float(near.min())
        self.high = float(near.max())
        (h, w), (py, px) = picture.shape[:2], pad
        canvas = np.pad(picture[..., :3], ((py, py), (px, px), (0, 0)), "symmetric")
        y, x = (np.maximum(0, np.maximum(p - np.arange(n + 2 * p), np.arange(n + 2 * p) - (n + p - 1))) for p, n in ((py, h), (px, w)))
        out = np.hypot(y[:, None], x[None]) / math.sqrt(w * h)       # how far outside
        for r, a, b in ((.008, 0, .02), (.03, .02, .1), (.09, .08, .3)):
            share = np.clip((out - a) / (b - a), 0, 1)[..., None].astype(np.float32)
            canvas = canvas * (1 - share) + soften(canvas, r * math.sqrt(w * h)) * share
        known = np.pad(known.astype(np.float32)[..., None], ((py, py), (px, px), (0, 0)))
        self.canvas = np.concatenate([canvas, known] if picture.shape[2] == 3 else [canvas, known, np.pad(picture[..., 3:], ((py, py), (px, px), (0, 0)))], -1)


class Scene:
    """picture: [H, W, 3] from 0 to 1. depth: [h, w] from 0 to 1 in any size, 1 is near, or None. parallax: 1 as it is, 0 a flat picture."""
    def __init__(self, picture, depth=None, parallax=1., upright=.8):
        h, w = self.size = picture.shape[:2]
        self.focal = .9 * math.sqrt(w * h)
        self.pad = int(h * SIDE), int(w * SIDE)
        rows, columns = self.rows, self.columns = max(2, math.ceil(h / COARSE)), max(2, math.ceil(w / COARSE))
        self.picture = picture.astype(np.float32)
        self.grid = np.meshgrid((np.arange(w) - (w - 1) / 2) / self.focal, (np.arange(h) - (h - 1) / 2) / self.focal)
        self.coarse = np.meshgrid(np.linspace(self.grid[0][0, 0], self.grid[0][0, -1], columns), np.linspace(self.grid[1][0, 0], self.grid[1][-1, 0], rows))
        self.up = np.meshgrid(np.linspace(0, columns - 1, w), np.linspace(0, rows - 1, h))
        d = guess(rows, columns, upright) if depth is None else self._at(depth, columns, rows)
        middle = float(np.median(d[rows // 3:-(rows // 3) or None, columns // 3:-(columns // 3) or None]))
        near = lambda d: np.clip(FAR + (1 - FAR) * (middle + (d - middle) * parallax), .02, 1).astype(np.float32)
        self.middle = 1 / float(near(middle))
        front = np.zeros((1, 1))
        if depth is not None and parallax:
            back = look(around(d, max(1, round(.3 * min(rows, columns))))[..., None], *self.up)[..., 0]
            front = np.clip((self._at(depth, w, h) - back - FRONT) / .05, 0, 1)
        if not .001 < front.mean() < .9:                             # nothing stands in front, or everything
            self.layers = [Layer(self.picture, near(d), self.pad, np.ones((h, w)))]
            return
        sizes = [max(1, round(k * math.sqrt(w * h))) for k in (.004, .015, .05, .15)]
        coarse, small = self._at(front, columns, rows), [max(1, r // COARSE) for r in sizes]
        clear = soften(front[..., None], 2)[..., 0] < .02            # the pixels right beside a thing have some of its colour
        clear = clear if clear.any() else front < .5
        self.layers = [Layer(filled(self.picture, clear, sizes), filled(near(d)[..., None], soften(coarse[..., None], 1)[..., 0] < .02, small)[..., 0], self.pad, clear),
                       Layer(np.concatenate([self.picture, front[..., None].astype(np.float32)], -1), filled(near(d)[..., None], coarse > .95, small)[..., 0], self.pad, np.ones((h, w)))]

    @staticmethod
    def _at(x, w, h):
        """[h, w] of a map in another size. Smaller: the mean of what lies in each cell."""
        H, W = x.shape
        x = soften(x.astype(np.float32)[..., None], min(H / h, W / w) / 3)
        return look(x, *np.meshgrid(np.linspace(0, W - 1, w), np.linspace(0, H - 1, h)))[..., 0]

    @staticmethod
    def _ways(grid, turn, place):
        """Where the ray of each pixel is in the picture: at start + nearness * step, both in units of the focal length."""
        x, y = grid
        rays = [turn[i, 0] * x + turn[i, 1] * y + turn[i, 2] for i in range(3)]
        z = np.maximum(rays[2], .05)
        x, y = rays[0] / z, rays[1] / z
        return x, y, place[0] - place[2] * x, place[1] - place[2] * y

    def _meets(self, layer, turn, place):
        """The nearness at which the ray of each pixel meets this layer, [H, W]."""
        if not any(place):                                           # a camera that only turns sees near and far move alike
            return 0.
        (rows, columns), (h, w) = (self.rows, self.columns), self.size
        x, y, dx, dy = self._ways(self.coarse, turn, place)
        fx, fy = (columns - 1) * self.focal / max(1, w - 1), (rows - 1) * self.focal / max(1, h - 1)
        steps = int(np.clip(math.ceil((layer.high - layer.low) * max(np.abs(dx).max() * fx, np.abs(dy).max() * fy) / 2), 3, 24))
        found, nearness = np.zeros(x.shape, bool), np.full(x.shape, layer.low, np.float32)
        before, last = None, layer.high
        for n in np.linspace(layer.high, layer.low, steps + 1):
            over = look(layer.near, x * fx + n * dx * fx + (columns - 1) / 2, y * fy + n * dy * fy + (rows - 1) / 2)[..., 0] - n       # at least 0: the ray has met the surface
            exact = n if before is None else last + (n - last) * np.clip(before / np.minimum(before - over, -1e-9), 0, 1)
            nearness = np.where((over >= 0) & ~found, exact, nearness)
            found, before, last = found | (over >= 0), over, n
        return look(nearness[..., None].astype(np.float32), *self.up)[..., 0]

    def frame(self, place, yaw=0., pitch=0., roll=0.):
        """The picture as the camera sees it from there, [H, W, 3], and how much of every pixel was in the picture, [H, W]: 0 beside it, and where something stood in front."""
        if not any((*place, yaw, pitch, roll)):
            return self.picture, np.ones(self.size, np.float32)
        turn, out, (h, w) = _turn(yaw, pitch, roll), None, self.size
        x, y, dx, dy = self._ways(self.grid, turn, place)
        for layer in self.layers:
            n = self._meets(layer, turn, place)
            new = look(layer.canvas, (x + n * dx) * self.focal + (w - 1) / 2 + self.pad[1], (y + n * dy) * self.focal + (h - 1) / 2 + self.pad[0])
            out = new if out is None else out * (1 - new[..., 4:]) + new[..., :4] * new[..., 4:]
        return out[..., :3], out[..., 3]


def film(picture, move, frames, fps, distance=1., easing="soft start and end", start=0., duration=0., hand=0., seed=0, at=START, depth=None, parallax=1., tick=lambda i: None):
    """The rough video, frame after frame, as Scene.frame() gives them, from 0 to 1. picture: [H, W, 3], or [frames, H, W, 3] of a clip in 8 bits, where every frame is seen from where the camera is at that moment.
    depth: [H, W], or [frames, H, W]."""
    way = MOVES[move][0]
    clip = picture.ndim == 4
    then = lambda x, i: x[min(i, len(x) - 1)]
    if depth is None and way in ("slide", "orbit"):                  # a guess that is too bold lets upright people lean
        parallax *= .4
    seen = lambda i: Scene(then(picture, i).astype(np.float32) / 255 if clip else picture, then(depth, i) if depth is not None and depth.ndim == 3 else depth, parallax,
                           .3 if way == "crane" else .8)             # seen from higher up, a standing middle would bend the horizon
    scene = seen(0)
    middle = scene.middle
    if move == HANDHELD:
        hand += distance
    trembles = shake(frames, fps, hand, seed, at)
    for i, (a, s) in enumerate(zip(path(frames, fps, distance, easing, start, duration, at), trembles)):
        tick(i)
        if clip and i:
            scene = seen(i)
        place, yaw, pitch = pose(move, float(a), middle)
        yield scene.frame(tuple(p + float(q) for p, q in zip(place, s)), yaw + s[3], pitch + s[4], float(s[5]))


# ---- the words

def words(move, distance=1., seconds=5., hand=0., then_still=False):
    """The camera for the prompt, in the form of Sand.ai's prompt helpers. seconds: of the move."""
    way, sign = MOVES[move]
    if move == HANDHELD:
        return "Handheld camera that shakes." if distance + hand > 1.5 else "Handheld camera with a subtle drift."
    sign, pace = (sign if distance >= 0 else -sign), abs(distance) * 5 / max(seconds, .1)
    fast, slow = pace > 2, pace <= 1.3
    if way and distance:
        kind = "Fast " if fast else "Slow " if slow else ""
        how = " quickly" if fast else ""
        side = "right" if sign > 0 else "left"
        text = {"push": f"{kind}{'push-in' if sign > 0 else 'pull-back'}, the camera moves {'quickly' if fast else 'steadily'} {'forward' if sign > 0 else 'backward'}.",
                "pan": f"{kind}pan, the camera turns{how} to the {side}.",
                "tilt": f"{kind}tilt, the camera tilts{how} {'up' if sign > 0 else 'down'}.",
                "slide": f"{kind}side tracking, the camera moves{how or ' steadily'} to the {side}.",
                "crane": f"{kind}crane movement, the camera {'rises' if sign > 0 else 'sinks'}{how}.",
                "orbit": f"{'Fast' if fast else 'Measured'} orbit, the camera circles{how or (' slowly' if slow else '')} to the {side} around the subject."}[way]
        text = text[0].upper() + text[1:] + (" Then the camera stays still." if then_still else "")
    else:
        text = "" if hand else "Static camera, the camera stays still."
    return " ".join(filter(None, (text, "Handheld camera with a subtle drift." if hand else "")))


def with_words(prompt, camera, known=()):
    """The prompt with the camera in it, before the sounds. known: sentences of a menu that this move replaces."""
    for old in known:
        prompt = re.sub(r"[ \t]*" + re.escape(old), "", prompt)
    prompt = prompt.strip()
    line = re.search(r"^overall_camera_style:[^\n]*", prompt, re.M)                                # the headings of Sand.ai's prompt helper
    if line:
        return f"{prompt[:line.end()].rstrip()} {camera}{prompt[line.end():]}"
    part = re.search(r"^#+ dynamic_layer\b", prompt, re.M)
    if part and prompt.startswith("#"):
        return f"{prompt[:part.start()].rstrip()}\n\n## camera_cinematography\n\noverall_camera_style:{camera}\n\n{prompt[part.start():]}"
    sounds = re.search(r"(?<![^\s])(audio|sounds?)[ ]*:", prompt, re.I)
    if not sounds:
        return f"{prompt} {camera}".strip()
    before, after = prompt[:sounds.start()], prompt[sounds.start():]
    gap = re.search(r"\s*$", before)[0] or ""
    return f"{before.rstrip()} {camera}{gap or ' '}{after}".strip()
