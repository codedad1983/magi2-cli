"""Hard cuts without double pictures. The Wan VAE keeps four pictures in one latent frame. Where a cut falls beside or into such a group, up to seven pictures show both shots over each other.
They are found on small copies: each is a sum of the last picture before and the first one after, and those two have nothing in common. The clean pictures beside them take their place: up to the change and after it, the movement runs a third slower instead of standing still.
Movement, flashes, blur and dissolves longer than that don't fit this, and stay. When in doubt, nothing is changed."""
import numpy as np

MOST = 7                                                          # pictures that show both shots: two latent frames, without the clean one
EDGE, FAR = 2, 4                                                  # clean pictures that may lie between them and the two to compare with, and how far a shot's own movement is measured
CLEAR, FAINT = .2, (.5, 1.36)                                                        # so much of the weaker shot must be in one picture at least, and so much of the contrast that a sum loses must be gone there. Blur loses more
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
    """The same without the mean of each colour."""
    x = tiny(picture)
    return (x - x.mean((0, 1))).astype("f4")


def detail(x):
    """How strong the fine detail of a small copy is: what its neighbours don't explain."""
    y = 4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
    return float(np.vdot(y, y))


class Cuts:
    """Takes small copies one after the other. swap: {place: the place of the picture that belongs there}. double: the places where both shots were. Everything before `sure` is decided."""
    def __init__(self):
        self.seen, self.detail, self.at, self.count, self.swap, self.double, self.found, self.sure, self.free, self.after = {}, {}, 1, 0, {}, set(), 0, 0, 0, None

    def see(self, copy):
        self.seen[self.count], self.detail[self.count] = copy.ravel(), detail(copy)
        self.count += 1
        while self.at + MOST + 2 * EDGE + FAR < self.count:
            self._look()

    def end(self):
        while self.at + 2 < self.count:
            self._look()
        self._after(self.count - 1)
        self.sure = self.count

    def _after(self, end):
        """The pictures after the last change, up to `end` at most"""
        if self.after:
            start, last = self.after
            end = min(end, last + 2 * (last + 1 - start))
            for i in range(start, end + 1):
                self.swap[i] = end - (end - i) * (end - last) // (end + 1 - start)
            self.free, self.after = end + 1, None

    def _fill(self, old, new):
        """old, new: the places of the double pictures that go to the shot before and after. Twice as many clean ones beside them share the room."""
        first, change, last = min(old + new), min(new, default=max(old, default=0) + 1), max(old + new)
        if self.after:                                            # a short shot between two changes: half for each
            half = self.after[1] + max(1, (first - 1 - self.after[1]) // 2)
            self._after(half)
            self.free = min(self.free, first - 1)
        start = max(self.free, first - 2 * min(len(old), MOST))
        for i in range(start, change):
            self.swap[i] = start + (i - start) * (first - start) // (change - start)
        if new:
            self.after = change, last
        self.free = last + 1

    def _look(self):
        a, old, new = self.at, [], []
        for b in range(a + 2, min(a + MOST + 2, self.count - 2)):
            if self._double(a, b):
                half = a + (b - a - 1) // 2
                old, new = [*range(a + 1, half + 1)], [*range(half + 1, b)]
                break
        if not new:
            rest, both, best = 1., {}, self.count
            for b in range(a + 2, min(a + MOST + 2 * EDGE + 2, self.count - 1)):
                more = self._moving(a, b)
                if more and more[0] < rest - .015:                # b is cleaner than the one before it
                    (rest, both), best = more, b
                elif b > best:
                    break
            if both and not any(self._double(x, y) for x in range(a + 1, max(both)) for y in range(x + 2, min(x + MOST + 2, self.count - 2))):
                old, new = [i for i, (u, v) in both.items() if u >= v], [i for i, (u, v) in both.items() if u < v]
        if old or new:
            self._fill(old, new)
            self.double.update(old, new)
            self.found += 1
        self.at = max(old + new, default=a) + 1
        if self.after and self.at > self.after[1] + 2 * (self.after[1] + 1 - self.after[0]):
            self._after(self.at)
        self.sure = max(self.sure, min(self.at - 2 * MOST, self.after[0] if self.after else self.at))
        for i in [i for i in self.seen if i < self.at - FAR]:
            del self.seen[i], self.detail[i]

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

    def _moving(self, a, b):
        """The same for shots that move, where the sum is clear -> how much of shot a is still in b, and {picture: how much of each shot is in it}, or None. a and b may lie a little further away.
        Movement alone makes a picture less like its neighbours. So each part is measured against how much a shot's own pictures still share over the same distance: a real sum then gives about 1. Movement within one shot gives about 2, a hard cut has no picture with both."""
        s = self.seen
        dot = lambda x, y: float(np.dot(s[x], s[y]))
        aa, bb, ab = dot(a, a), dot(b, b), dot(a, b)
        if min(aa, bb) < 1e-3 * len(s[a]):                        # an empty picture
            return None

        def parts(p, x, y):
            """p = u x + v y as well as possible -> u, v, how much of p that explains"""
            xx, yy, xy, px, py, pp = dot(x, x), dot(y, y), dot(x, y), dot(p, x), dot(p, y), dot(p, p)
            d = xx * yy - xy * xy
            if d <= 1e-6 * xx * yy or pp <= 0:
                return 0, 0, 0
            u, v = (px * yy - py * xy) / d, (py * xx - px * xy) / d
            return u, v, (u * px + v * py) / pp

        def own(x, way):
            """How alike picture x and those 1, 2 … FAR further on in its own shot are"""
            out = [1.]
            for i in range(1, FAR + 1):
                y = x + way * i
                like = dot(x, y) / max(1e-9, dot(x, x) * dot(y, y)) ** .5 if 0 <= y < self.count and y in s else 0
                if like < .6 * out[-1]:                           # another shot, or none
                    break
                out.append(min(like, out[-1]))
            return out
        before, after = own(a, -1), own(b, 1)
        n, alike = b - a, ab / (aa * bb) ** .5
        if len(before) < 2 or len(after) < 2 or min(before[1], after[1]) < .7 or alike > min(.6, before[min(n, len(before) - 1)] - .2, after[min(n, len(after) - 1)] - .2):
            return None
        left = parts(b, b + 1, a)[1]
        if parts(a, a - 1, b)[1] >= .05 or left >= .05:
            return None
        weights, last, steps, faint = {}, 1., [], {}
        for p in range(a + 1, b):
            u, v, share = parts(p, a, b)
            old, new = before[min(p - a, len(before) - 1)], after[min(b - p, len(after) - 1)]
            u, v = u / old, v / new
            fits = (u * u * aa + v * v * bb + 2 * u * v * ab) / dot(p, p)                          # a sum of two pictures is as strong as this says
            if min(u, v) < -.1 or not .72 < u + v < 1.2 or not .6 < fits < 1.4 or u > last + .05:
                return None
            steps.append(last - u)
            last = u
            if min(u, v) > .05:
                faint[p] = u, v
            if min(u, v) > .09:
                weights[p] = u, v
        if not weights or len(weights) > MOST or len(weights) != max(weights) - min(weights) + 1 or max(min(w) for w in weights.values()) < CLEAR:
            return None
        if sum(min(w) > .06 for w in faint.values()) > MOST and max(*steps, last) < .18:                # even steps: a dissolve somebody wanted
            return None
        i = max(weights, key=lambda i: min(weights[i]))               # two shots over each other: each is fainter. A moving camera and a hard cut between similar places keep their contrast
        u, v = (w / sum(weights[i]) for w in weights[i])
        lost = 2 - dot(i, i) / (u * aa + v * bb) - self.detail[i] / max(1e-9, u * self.detail[a] + v * self.detail[b])
        if not FAINT[0] < lost / (4 * u * v) < FAINT[1]:
            return None
        weights.update({i: faint[i] for i in (min(weights) - 1, max(weights) + 1) if i in faint})       # beside them, the other shot can still be seen faintly
        return left, weights


def another_shot(old, new, group=4):
    """A new part that was made to go on after a clip, but begins with another shot. Its first latent frame can then hold pieces of the old shot, side by side with the new one, or both over each other.
    old: the last two pictures before it. new: its first ones, 3 groups and one more are enough. group: pictures in a latent frame. -> None: the same shot goes on. A number: so many of the first pictures are not clean yet."""
    if len(old) < 2 or len(new) < 2:
        return None
    was, last, *pictures = [tiny(p) for p in (*old[-2:], *new[:3 * group + 1])]
    flat = lambda x: x - x.mean((0, 1))
    row = lambda x: flat(x).ravel()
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
        cuts.see(flat(p).astype("f4"))
    cuts.end()
    double = [i for i in cuts.double if i - 2 < 2 * group]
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
    for i, j in sorted(cuts.swap.items(), reverse=True):          # each before its own place is needed
        if j < i:
            images[i] = images[j]
    for i, j in sorted(cuts.swap.items()):
        if j > i:
            images[i] = images[j]
    return cuts.found


def stream(pieces, done=lambda count: None):
    """The same for pictures that come in groups, numpy [frames, H, W, 3]. It holds back about 30."""
    cuts, waits, at = Cuts(), {}, 0

    def ready(end=False):
        nonlocal at
        while at in waits and (end or at < cuts.sure):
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
