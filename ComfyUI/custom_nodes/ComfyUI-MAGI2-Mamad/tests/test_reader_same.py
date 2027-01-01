"""The reader's choice of what to read, copy and keep, in numpy, against the plain loops it replaced (2.8.9), with the same random clips. No card, no weights.
python tests/test_reader_same.py"""
import os, random, sys, threading
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L
from engine.together import OwnPlan, Shared

torch.set_num_threads(1)
UNIT = L.UNIT = 4096
CARD_SLOTS = L.CARD_SLOTS


def listed(margin):
    return None if margin is None else margin.tolist()


# ---- as it was

class OldRegion:
    def __init__(self, start, units, on_card=False):
        self.start, self.units, self.idle, self.on_card = start, units, threading.Event(), on_card
        self.idle.set()
        self.clear()

    def clear(self):
        self.used, self.at = bytearray(self.units), {}

    def keep(self, need, units_of):
        """Drops what this step does not need and finds room for what is new. Returns the new pieces that fit, and the others."""
        for piece in [q for q in self.at if q not in need]:
            pos, n = self.at.pop(piece), units_of[piece[1]]
            self.used[pos:pos + n] = bytes(n)
        new, late, hint = [], [], {1: 0, 2: 0}
        for piece in need:
            if piece not in self.at:
                n = units_of[piece[1]]
                pos = self.used.find(bytes(n), hint[n]) if hint[n] >= 0 else -1
                hint[n] = pos
                if pos < 0:
                    late.append(piece)
                else:
                    self.used[pos:pos + n] = b"\1" * n
                    self.at[piece] = pos
                    new.append(piece)
        return new, late


class Old(L.Loader):
    def _share(self, *args):
        super()._share(*args)
        self.regions = {k: OldRegion(r.start, r.units, r.on_card) for k, r in self.regions.items()}

    def _at(self, k, e, p):
        """Where piece p of expert e of head k starts."""
        return self.index["at"][p][k] + e * self.sizes[p]

    def _need(self, k):
        """Pieces of head k that this step uses, (expert, piece) in file order, and the level per expert. With bits per clip: the pieces that any
        clip needs, and every different choice of levels, [n, 256]."""
        if hasattr(self.plan, "rows_of"):
            level, need = self.plan.rows_of(*divmod(k, 16), self.levels, self.units_of)
            return [(e, p) for p in range(len(self.sizes)) for e in need[:, p].nonzero()[:, 0].tolist()], level
        level = self.plan.level[divmod(k, 16)].clone()
        need = [set() for _ in self.sizes]
        for e, i in enumerate(level.tolist()):
            for p in self.levels[i]:
                need[p].add(e)
        return [(e, p) for p in range(len(self.sizes)) for e in sorted(need[p])], level

    def _keep(self, k, region, need):
        """Finds room for what this step needs, first for the pieces that will stay useful the longest. Returns the new pieces that got
        room, and the others, both in the order of the file: neighbours are read together."""
        margin = self.margin and self.margin[k % 16]
        first = sorted(need, key=lambda q: -margin[q[0]][q[1]]) if margin else need
        wanted = dict.fromkeys(first)
        new, late = region.keep(wanted, self.units_of)
        if not region.on_card and region.used.rfind(1) + 1 + sum(self.units_of[p] for _, p in late) > self.slot_bytes // UNIT:
            region.clear()                                                          # too many holes for one slot: pack it again
            new, late = region.keep(wanted, self.units_of)
        order = lambda q: (q[1], q[0])
        return sorted(new, key=order), sorted(late, key=order)

    def warm(self, plan, card_gb, go_on):
        """Before start(): reads what the first step needs into the RAM share, as long as go_on() is true. Does not use the card."""
        if self.running or self.arena is None:
            return 0
        self.plan, self.card_bytes, total = plan, int(card_gb * 1e9) // UNIT * UNIT, 0
        self.card_start = CARD_SLOTS * self.slot_bytes
        try:
            plan.begin(0)
            self._share_for()
            for k, region in sorted(self.regions.items()):
                if not go_on():
                    break
                if k % 16 == 0 or self.margin is None:
                    self.margin = listed(plan.margins(k // 16))
                if not region.on_card:
                    reads = []
                    for e, p in self._keep(k, region, self._need(k)[0])[0]:
                        at, size = self._at(k, e, p), self.sizes[p]
                        to = self.arena.data_ptr() + region.start + region.at[e, p] * UNIT
                        if reads and reads[-1][0] + reads[-1][1] == at and reads[-1][2] + reads[-1][1] == to and reads[-1][1] < 8 << 20:
                            reads[-1] = (reads[-1][0], reads[-1][1] + size, reads[-1][2])
                        else:
                            reads.append((at, size, to))
                    total += self.reads.submit(reads)
                    if len(self.reads.flying) > 4:
                        self.reads.wait()
            while self.reads.flying:
                self.reads.wait()
        except BaseException:
            self.reads.drain()
            self.regions, self.shared_for = {}, None                                # a read may have failed halfway
            raise
        finally:
            self.plan = None
        return total

    def _request(self, r, k):
        """What to read for head k and how it gets to the card. None if the clip was stopped meanwhile."""
        layer, head = divmod(k, 16)
        if head == 0:
            if k == 0:
                self.plan.begin(r)
            self.plan.layer(layer)
            self.margin = listed(self.plan.margins(layer))
        if k == 0 and (self.arena is not None or self.card_bytes or self.regions):
            self._share_for()
        need, level = self._need(k)
        region = self.regions.get(k)
        where, reads, copies, pos, new = torch.full((256, len(self.sizes)), -1, dtype=torch.int64), [], [], 0, []
        if region:
            region.idle.wait()
            new, need = self._keep(k, region, need)
        on_card = region is not None and region.on_card
        at, back = self.ring.take(sum(self.sizes[p] for _, p in need) + (sum(self.sizes[p] for _, p in new) if on_card else 0))
        if self.stopping:
            if region:
                region.clear()                                                      # its new pieces will not be read any more
            return None
        wait, here = at, self.ring.data.data_ptr()                                  # where this head's pieces wait for the card
        if region:
            for (e, p), u in region.at.items():
                where[e, p] = u * UNIT + (region.start if on_card else 0)
            if on_card:                                                             # through the ring to their places on the card
                for e, p in new:
                    size = self.sizes[p]
                    reads.append((self._at(k, e, p), size, here + wait))
                    copies.append((self.ring.data, wait, size, region.start + region.at[e, p] * UNIT))
                    wait += size
            else:
                base = region.start + self.arena.data_ptr()
                for e, p in new:
                    reads.append((self._at(k, e, p), self.sizes[p], base + region.at[e, p] * UNIT))
                pos = (region.used.rfind(1) + 1) * UNIT
                if pos:
                    copies.append((self.arena, region.start, pos, 0))
                    region.idle.clear()
        base, address = pos, here + wait
        for e, p in need:
            where[e, p] = pos
            at, size = self._at(k, e, p), self.sizes[p]
            if reads and reads[-1][0] + reads[-1][1] == at and reads[-1][2] + reads[-1][1] == address + pos - base and reads[-1][1] < 8 << 20:
                reads[-1] = (reads[-1][0], reads[-1][1] + size, reads[-1][2])       # neighbours on the disk: one read
            else:
                reads.append((at, size, address + pos - base))
            pos += size
        if pos > base:
            copies.append((self.ring.data, wait, pos - base, base))
        if pos > self.slot_bytes:
            raise RuntimeError("a head needs more than a slot holds")
        if k == self.N - 1:
            self.plan.end()
        return level, where, reads, copies, region, back


# ---- side by side

class Lib:
    submit, wait_for = staticmethod(lambda *a: 1), staticmethod(lambda job: 0)


L.library, L.Loader._fill_side = lambda: Lib, lambda self: None
LAYERS, N, seen = 2, 32, dict(card=0, ram=0, holes=0, packed=0, late=0, long=0, rows=0, kept=0, warm=0)


def index(sizes, gap):
    """gap: bytes between the kinds of pieces of a head. 0: a read may go on from one kind to the next."""
    each = 256 * sum(sizes) + 3 * gap
    return dict(files=[""], at=[[k * each + 256 * sum(sizes[:p]) + p * gap for k in range(N)] for p in range(3)], pieces=sizes, levels={"1": [0], "2": [1], "4": [1, 2]},
                side_bytes=4096, side="", error=None, folder=None)


class Generation:
    def __init__(self, plan):
        self.plan, self.done = plan, 0


class Pair:
    def __init__(self, idx, ram, ring):
        self.both = [kind(idx, ram, device="cpu", heads=N, ring_gb=ring) for kind in (Old, L.Loader)]
        for x in self.both:
            x.sent = []
            x.reads.submit = lambda pieces, x=x: x.sent.append(self.places(x, pieces)) or 0

    def places(self, x, reads):
        ring, arena = x.ring.data.data_ptr(), x.arena.data_ptr() if x.arena is not None else 0
        return [(int(a), int(n), ("ring", int(p) - ring) if ring <= p < ring + len(x.ring.data) else ("ram", int(p) - arena)) for a, n, p in reads]

    def job(self, x, r, k):
        level, where, reads, copies, region, back = x._request(r, k)
        x.ring.give(back)
        if region:
            region.idle.set()
        assert where.dtype == torch.int64 and where.shape == (256, 3) and where.is_contiguous()
        return dict(level=level.tolist(), where=where.tolist(), reads=self.places(x, reads), copies=[("ring" if s is x.ring.data else "ram", int(a), int(n), int(to)) for s, a, n, to in copies], back=int(back))

    def state(self, x):
        return {k: (r.start, r.units, r.on_card, bytes(r.used), dict(r.at)) for k, r in x.regions.items()}

    def begin(self, plans, card):
        for x, plan in zip(self.both, plans):
            x.plan, x.stopping, x.card_bytes, x.card_start = plan, False, card // UNIT * UNIT, CARD_SLOTS * x.slot_bytes
            x.ring.reset()

    def step(self, r, name):
        for k in range(N):
            before = self.state(self.both[1]).get(k)
            a, b = (self.job(x, r, k) for x in self.both)
            for key in a:
                assert a[key] == b[key], (name, r, k, key)
            seen["long"] += any(n > 2 * max(self.both[0].sizes) for _, n, _ in b["reads"])
            region = self.both[1].regions.get(k)
            if region:
                seen["card" if region.on_card else "ram"] += 1
                seen["holes"] += 0 in region.used[:region.used.rfind(1) + 1]
                seen["late"] += any(p[0] == "ring" for _, _, p in b["reads"]) and not region.on_card
                seen["kept"] += bool(before and before[4])
                seen["packed"] += bool(before and before[4] and any(region.at.get(q, u) != u for q, u in before[4].items()))
        old, new = map(self.state, self.both)
        assert old == new, (name, r, "what stays")


def error():
    return torch.tensor([[.28] * N, [.115] * N, [.04] * N])


rng = random.Random(5)
for case in range(int(sys.argv[1]) if len(sys.argv) > 1 else 10):
    torch.manual_seed(case)
    sizes = [UNIT, 2 * UNIT, 2 * UNIT]
    one = N * 256 * UNIT                                                      # bytes of a step at 1 bit
    ram, card, gap = rng.choice((0, .2, .7, 1.5, 3.)), rng.choice((0, .3, 1.)), rng.choice((0, UNIT))
    pair = Pair(index(sizes, gap), ram * one / 1e9, rng.choice((0, .4)) * one / 1e9)
    for clip in range(4):                                                     # what stayed from the clip before is still there
        steps, low, together = 3, rng.choice((1., 1., 2.)), clip % 2
        budget = [max(low, rng.choice((1., 1.3, 1.58, 2.25, 3.1, 4.))) for _ in range(steps)]
        weight, use = torch.rand(LAYERS, 3), torch.rand(3, LAYERS, 16, 3, 256) ** 8 * 1000
        name = f"case {case}, RAM {ram}, card {card}, gap {gap}, clip {clip}, bits {budget}, least {low}, {'three clips' if together else 'one clip'}"

        def plans():
            if not together:
                own = L.Plan([1., 2., 4.], error(), weight, budget, least=[low] * steps)
                own.late = 1
                return own, [own]
            some = [Generation(OwnPlan([1., 2., 4.], error(), weight * (1 + g), budget, least=[low] * steps)) for g in range(3)]
            shared = Shared([some] * steps, bool(case % 2), pair.both[0].slot_bytes // UNIT)
            shared.late = 1
            return shared, [g.plan for g in some]
        made = [plans() for _ in pair.both]
        first = [plans()[0] for _ in pair.both] if clip == 0 and ram and case % 4 == 0 else None
        if first:                                                             # read ahead while the text is encoded, broken off after some heads
            for x, plan in zip(pair.both, first):
                left = iter(range(N // 2))
                x.warm(plan, card * one / 1e9, lambda: next(left, None) is not None)
            assert pair.both[0].sent == pair.both[1].sent and pair.state(pair.both[0]) == pair.state(pair.both[1]), (name, "read ahead")
            seen["warm"] += len(pair.both[0].sent) > 0
        pair.begin([m[0] for m in made], card * one)
        for r in range(steps):
            pair.step(r, name)
            seen["rows"] += together
            for _, own in made:
                for g, plan in enumerate(own):
                    for i in range(LAYERS):
                        plan.saw(i, use[g, i] * (1 + .5 * r * torch.rand(16, 3, 256, generator=torch.Generator().manual_seed(1000 * r + 10 * i + g))))
        for x in pair.both:
            x.plan = None
    for x in pair.both:
        x.close()

def solve(plan, budget, low):
    """Plan.solve() as it was."""
    lo, hi, plan.low = -45., 5., low
    for _ in range(26):
        plan.price = 2.718281828 ** ((lo + hi) / 2)
        plan.level = plan.pick(plan.score, plan.harm)
        lo, hi = (lo, (lo + hi) / 2) if plan.bits[plan.level].mean().item() < budget else ((lo + hi) / 2, hi)


for seed in range(8):
    torch.manual_seed(seed)
    a, b = (L.Plan([1., 2., 4.], error(), torch.ones(LAYERS, 3), [2.]) for _ in range(2))
    a.score = b.score = torch.rand(LAYERS, 16, 256, dtype=torch.float64) ** (1 + seed) * (torch.rand(LAYERS, 16, 256) > .2 * (seed % 3))
    for low, budget in ((0, 1.), (0, 1.58), (0, 2.25), (0, 4.), (1, 2.), (1, 2.5), (2, 4.)):
        solve(a, budget, low); b.solve(budget, low)
        assert a.price == b.price and a.low == b.low and torch.equal(a.level, b.level), (seed, low, budget)

# reads of more than 8 MB are cut at the same places, and never joined across a gap
def slow(reads, at, size, to):
    for a, n, t in zip(at, size, to):
        if reads and reads[-1][0] + reads[-1][1] == a and reads[-1][2] + reads[-1][1] == t and reads[-1][1] < 8 << 20:
            reads[-1] = (reads[-1][0], reads[-1][1] + n, reads[-1][2])
        else:
            reads.append((a, n, t))


cuts = 0
for case in range(2000):
    at, to, rows = 0, 10 ** 9, []
    for _ in range(rng.randrange(60)):
        n = rng.choice((393216, 786432))
        at, to = at + rng.choice((0,) * 30 + (4096,)), to + rng.choice((0,) * 30 + (4096,))
        rows.append((at, n, to))
        at, to = at + n, to + n
    start = rng.randrange(len(rows) + 1) if case % 2 else 0
    a, b = list(rows[:start][-1:]), list(rows[:start][-1:])
    columns = [L.np.array([row[c] for row in rows[start:]], dtype=L.np.int64) for c in range(3)]
    slow(a, *(c.tolist() for c in columns)); L.Loader._join(b, *columns)
    assert a == b, case
    cuts += any(n > 8 << 20 for _, n, _ in b)
print("the same reads, copies, places and leftovers;", ", ".join(f"{k} {v}" for k, v in seen.items()), f", long reads {cuts}")
assert all(seen.values()) and cuts, "a case was never met"
