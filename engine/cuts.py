"""Hard cuts without double pictures. The Wan VAE keeps four pictures in one latent frame. Where a cut falls beside or into such a group, up to seven pictures show both shots over each other.
They are found on small copies: each is a sum of the last picture before and the first one after, and those two have nothing in common. The nearest of the two takes its place.
Movement, flashes, blur and dissolves longer than that don't fit this, and stay. When in doubt, nothing is changed."""
import numpy as np

MOST = 7                                                          # pictures that show both shots: two latent frames, without the clean one
SMALL = 144                                                       # pixels: about the longer side of a small copy


def tiny(picture):
    """[H, W, 3] in whole numbers or from 0 to 1, numpy or a tensor -> its small copy, from 0 to 1."""
    h, w = picture.shape[:2]
    n = max(1, max(h, w) // SMALL)
    if hasattr(picture, "numpy"):
        import torch
        x = torch.nn.functional.avg_pool2d(picture[..., :3].float().movedim(-1, 0)[None], n)[0].movedim(0, -1).cpu().numpy()
    else:
        x = np.add.reduceat(np.add.reduceat(picture[:h // n * n, :w // n * n, :3], range(0, h // n * n, n), 0, dtype="f4"), range(0, w // n * n, n), 1) / (n * n * float(np.iinfo(picture.dtype).max))
    return x


def small(picture):
    """The same as one row, without the mean of each colour."""
    x = tiny(picture)
    return (x - x.mean((0, 1))).ravel().astype("f4")


class Cuts:
    """Takes small copies one after the other. swap: {place: the place of the picture that belongs there}. Everything before `at` is decided."""
    def __init__(self):
        self.seen, self.at, self.count, self.swap, self.found = {}, 1, 0, {}, 0

    def see(self, copy):
        self.seen[self.count] = copy
        self.count += 1
        while self.at + MOST + 2 < self.count:
            self._look()

    def end(self):
        while self.at + 2 < self.count:
            self._look()

    def _look(self):
        a, k = self.at, 0
        for k in range(1, MOST + 1):
            if a + k + 2 < self.count and self._double(a, a + k + 1):
                self.found += 1
                for i in range(a + 1, a + k + 1):
                    self.swap[i] = a if i - a <= k / 2 else a + k + 1
                self.at = a + k + 1
                break
        else:
            self.at = a + 1
        for i in [i for i in self.seen if i < self.at - 1]:
            del self.seen[i]

    def _double(self, a, b):
        """Whether all pictures between a and b are a sum of both, and a and b themselves belong to one shot alone."""
        s = self.seen
        dot = lambda x, y: float(np.dot(s[x], s[y]))
        aa, bb, ab = dot(a, a), dot(b, b), dot(a, b)
        if min(aa, bb) < 1e-3 * len(s[a]) or abs(ab) > .35 * (aa * bb) ** .5:      # an empty picture, or the two shots look alike
            return False

        def parts(p, x, y):
            """p = u x + v y as well as possible -> u, v, how much of p that explains"""
            xx, yy, xy, px, py, pp = dot(x, x), dot(y, y), dot(x, y), dot(p, x), dot(p, y), dot(p, p)
            d = xx * yy - xy * xy
            if d <= 1e-6 * xx * yy or pp <= 0:
                return 0, 0, 0
            u, v = (px * yy - py * xy) / d, (py * xx - px * xy) / d
            return u, v, (u * px + v * py) / pp
        calm = min(1, parts(a - 1, a, b)[2], parts(b + 1, b, a)[2])                  # fast movement: a picture explains the next one of its own shot less well, and a sum too
        least = max(.55, calm * .75) if abs(ab) < .2 * (aa * bb) ** .5 else max(.75, calm * .9)      # alike a little, as in a shaky camera's own movement: then the sum must fit better
        before, clear = 1., 0.
        for p in range(a + 1, b):
            u, v, share = parts(p, a, b)
            if min(u, v) < .05 or not .85 < u + v < 1.12 or share < least or u > before + .05:
                return False
            before, clear = u, max(clear, min(u, v))
        return clear > .12 and parts(a, a - 1, b)[1] < .05 and parts(b, b + 1, a)[1] < .05 and parts(a, a - 1, b)[2] > .5 and parts(b, b + 1, a)[2] > .5


def another_shot(old, new, group=4):
    """A new part that was made to go on after a clip, but begins with another shot. Its first latent frame can then hold pieces of the old shot, side by side with the new one, or both over each other.
    old: the last two pictures before it. new: its first ones, 3 groups and one more are enough. group: pictures in a latent frame. -> None: the same shot goes on. A number: so many of the first pictures are not clean yet."""
    if len(old) < 2 or len(new) < 2:
        return None
    was, last, *pictures = [tiny(p) for p in (*old[-2:], *new[:3 * group + 1])]
    row = lambda x: (x - x.mean((0, 1))).ravel()
    like = lambda x, y: float(np.dot(row(x), row(y)) / max(1e-9, np.linalg.norm(row(x)) * np.linalg.norm(row(y))))
    far = lambda x, y: np.square(x - y).sum(-1)

    def pieces(p, own, other):
        """How much of what tells the two shots apart looks in p like `own`, with its detail"""
        apart = far(own, other)
        there = (apart > .04) & (far(p, own) < .06 * apart)
        if there.sum() < 20:
            return 0.
        x, y = p[there] - p[there].mean(0), own[there] - own[there].mean(0)
        return float(there.sum() / (apart > .04).sum()) if (x * y).sum() > .8 * ((x * x).sum() * (y * y).sum()) ** .5 else 0.
    if like(was, last) < .85:                                     # movement so fast that a jump can't be told from it
        return None
    cuts = Cuts()
    for p in (was, last, *pictures):
        cuts.see(row(p).astype("f4"))
    cuts.end()
    double = [i for i in cuts.swap if i - 2 < 2 * group]
    if 2 in double:
        return max(double) - 1
    if like(last, pictures[0]) > .8:
        return None
    for n in (group, 2 * group):
        if len(pictures) > n + group and like(pictures[n], pictures[n + 1]) > .85 and like(last, pictures[n]) < .8 and pieces(pictures[n], last, pictures[n + group]) < .015 and min(pieces(p, last, pictures[n]) for p in pictures[:n]) > .03:
            return n
    return 0 if like(pictures[0], pictures[1]) > .85 else None


def said(count):
    return f"{count} cut{'' if count == 1 else 's'} cleaned: the pictures that showed both shots at once are gone"


def clean(images):
    """Puts clean pictures into [frames, H, W, 3], in place -> how many cuts had double ones."""
    cuts = Cuts()
    for one in images if len(images) > 4 else ():
        cuts.see(small(one))
    cuts.end()
    for i, j in cuts.swap.items():                                # j is never swapped itself
        images[i] = images[j]
    return cuts.found


def stream(pieces, done=lambda count: None):
    """The same for pictures that come in groups, numpy [frames, H, W, 3]. It holds back the last few."""
    cuts, waits, at = Cuts(), {}, 0

    def ready(end=False):
        nonlocal at
        while at in waits and (end or at < cuts.at):
            j = cuts.swap.get(at, at)
            yield waits[j][None]
            for i in [i for i in waits if i < min(cuts.swap.get(at + 1, at + 1), at + 1)]:
                del waits[i]
            at += 1
    try:
        for piece in pieces:
            for one in piece:
                waits[cuts.count] = one
                cuts.see(small(one))
            yield from ready()
        cuts.end()
        yield from ready(True)
        done(cuts.found)
    finally:
        pieces.close()
