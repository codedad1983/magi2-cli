"""The sound's own steps, without a card: every expert must arrive whole, wherever its pieces lie. On the made-up file of test_loader.py. python tests/test_sound_steps.py FOLDER, as for test_session.py"""
import os, sys
from types import SimpleNamespace as N
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L, sound_steps as S
from engine.loader import Loader, Plan

torch.set_num_threads(2)
L.UNIT = S.UNIT = 4096
index, heads, layers = L.read_index(sys.argv[1]), 96, 6
error = torch.tensor([[.28] * heads, [.115] * heads, [.04] * heads])
torch.cuda.synchronize = lambda *a: None
S.Few._decode = lambda self, data, at, level, some, table, scales: (data, at, level, some)


def clip(loader, steps, card, seed):
    """A clip as test_loader.py makes it. Returns the pieces that are wrong."""
    torch.manual_seed(seed)
    plan, use, wrong = Plan([1., 2., 4.], error, torch.rand(layers, 3), [1.6] * steps), torch.rand(layers, 16, 3, 256) ** 8 * 1000, 0
    loader.start(plan, steps, card)
    for r in range(steps):
        for k in range(heads):
            bank = loader.get((2 + k // 16, k % 16))
            data = bank["data"].view(torch.int32)
            for n, pieces in {1: (0,), 2: (1,), 4: (1, 2)}.items():
                for p in pieces:
                    some = (bank["level"] == n).nonzero()[:, 0]
                    wrong += int((data[bank["where"][some, p] // 4] != some + 1000 * p + 10000 * k).sum())
            loader.release()
            if k % 16 == 15:
                plan.saw(k // 16, use[k // 16] * (1 + .5 * r * torch.rand(16, 3, 256)))
    loader.stop(keep=True)
    return wrong


def few_of(loader, use, room):
    torch.cuda.mem_get_info = lambda d: (int(room * 4096), int(1e9))
    side, loader.side = loader.side, torch.zeros((loader.N, 77824 + 2 * 256 * 4608), dtype=torch.uint8)
    try:
        return S.Few(loader, use, "cpu", 0.)
    finally:
        loader.side = side


for ram, card in ((.02, .01), (.04, 0.), (.01, .03)):
    loader = Loader(index, ram, "cpu", heads=heads)
    wrong = clip(loader, 4, card, 1)
    assert not wrong
    for room, share in ((10 ** 6, .3), (900, .3), (50, .3), (0, .6)):
        use = torch.rand(layers, 16, 256, generator=torch.Generator().manual_seed(room % 97)) < share
        few, bad, two, later = few_of(loader, use, room), 0, 0, torch.Generator().manual_seed(5)
        for turn in range(3):                                          # every step also wants experts that nobody expected
            want = torch.rand(layers, 16, 256, generator=later) < share
            for key in range(heads):
                i, h = key // 16, key % 16
                if not h:
                    few.want(i, want[i].int())
                (data, at, level, some), rank = few.head(i, h)
                assert len(set(some.tolist())) == len(some) and rank[some].tolist() == list(range(len(some))) and (rank == len(some)).sum() == 256 - len(some)
                assert (rank[want[i, h] | use[i, h]] < len(some)).all()
                words = data.view(torch.int32)
                right, begin = some + 1000 * (level - 1) + 10000 * key, at // 4
                bad += int(((words[begin] != right) | (words[begin + level * 1024 - 1] != right)).sum())
                two += int((level == 2).sum())
        assert few.asked_gb > 0
        print(f"RAM {ram * 1e3:.0f} MB, card {card * 1e3:.0f} MB, room for {room}: {few.count} experts, {two} with 2 bits, {bad} wrong,", "on the card, in RAM, in every step:", [round(float(v) * 1e3, 1) for v in few.gb], "MB", f"{few.asked_gb * 1e3:.1f} when asked for, {few.again_gb * 1e3:.1f} again")
        assert not bad and (room < 10 ** 6 or not few.gb[2])
    wrong = clip(loader, 3, card, 2)                     # the next clip finds nothing that it takes for something else
    assert not wrong
    loader.close()

# files with fixed bits: pieces that begin anywhere in the file, heads on the card, in RAM and read in every step
import ctypes, tempfile
PAGE, FILE, B, sizes = 4096, S.FILE, 6, [24 * 4096, 12 * 4096, 2 * 4096, 2048]                   # B heads. Bytes per expert of the four pieces: a part of a page at the end


class Reads:
    """The same calls as loader.Reads, and nothing is there before wait()."""
    def __init__(self, files): self.files, self.flying, self.most, self.bytes = files, [], 0, 0
    def submit(self, jobs):
        assert all(at % PAGE == 0 and n > 0 for at, n, _ in jobs)
        self.flying.append(jobs)
    def wait(self):
        for at, n, to in self.flying.pop(0):
            self.files[at // FILE].seek(at % FILE)
            data = self.files[at // FILE].read(n)
            assert len(data) == n
            ctypes.memmove(to, data, n)
            self.bytes += n
    def drain(self):
        while self.flying: self.wait()


from engine import one_size as O
whole = torch.randint(0, 256, (3 * PAGE + 297 + B * 256 * sum(sizes) + 6,), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
file = tempfile.NamedTemporaryFile(); file.write(whole.numpy().tobytes()); file.flush()
place, starts = 296, []
for n in sizes:
    starts.append(place); place += B * 256 * n + (2 if len(starts) == 1 else 3 if len(starts) == 3 else 0)       # real files have pieces that begin at 2 bytes after a multiple of 4
segments = [O._segments([(a + k * 256 * n, 256 * n) for a, n in zip(starts, sizes)]) for k in range(B)]
S.FewFixed._decode = lambda self, key, parts: parts
end = len(whole) // PAGE * PAGE
# the last two: one head needs more than half of the memory through which it comes, and more than all of it
for case, (room, ram, on_card, through) in enumerate(((10 ** 9, 0, (), 90), (0, 10 ** 9, (), 90), (0, 0, (), 90), (60e6, 30e6, (1,), 90), (0, 0, range(B), 90), (2e7, 2e7, (5,), 90), (10 ** 9, 0, (), 60), (10 ** 9, 0, (), 36))):
    size, regions, kept, start = segments[0][-1][4] + segments[0][-1][5], {}, torch.zeros(1024 + B * (segments[0][-1][4] + 256 * 2048 + 256), dtype=torch.uint8), 1024
    for k in on_card:
        for i, p in enumerate(segments[k]):
            a = starts[i] + k * 256 * sizes[i]
            kept[start + p[4]:start + p[4] + p[5]] = whole[a:a + p[5]]
        regions[k] = O.Region(start, size, True); regions[k].there = True; start += -(-size // 256) * 256
    room_for = torch.zeros(int(ram) // PAGE * PAGE, dtype=torch.uint8) if ram else None
    reads = Reads([open(file.name, "rb")])
    fixed = N(N=B, index=dict(segments=segments, files=[file.name]), ring=N(data=torch.zeros(through << 20, dtype=torch.uint8)), side=torch.zeros(B, 16384), regions=regions, kept=kept if on_card else None, arena=room_for, reads=reads, ends=[end])
    torch.cuda.mem_get_info = lambda d: (int(room), int(1e9))
    use = torch.rand(1, B, 256, generator=torch.Generator().manual_seed(case)) < (.3, .9, .4, .5, .2, .02, .95, .95)[case]
    use[0, 3, 200:] = use[0, B - 1, 255] = use[0, 0, 0] = True
    use = torch.nn.functional.pad(use, (0, 0, 0, 16 - B))
    few = S.FewFixed(fixed, use, "cpu", 0., 3)
    later = torch.Generator().manual_seed(9)
    for turn in range(3):
        want = use[0] | (torch.rand(16, 256, generator=later) < (.1, .5)[case % 2])
        want[:, 7] = False                                             # not everything that is there is wanted
        want[B:] = False
        few.want(0, want.int())
        for k in range(B):
            parts, rank = few.head(0, k)
            some = want[k].nonzero()[:, 0]
            assert sorted(rank[some].tolist()) == list(range(len(some))) and (rank == len(some)).sum() == 256 - len(some)
            for i, part in enumerate(parts):
                a = starts[i] + k * 256 * sizes[i]
                assert torch.equal(part[rank[some]], whole[a:a + 256 * sizes[i]].view(256, -1)[some]), (case, turn, k, i)
    few.close()
    print(f"Fixed bits, case {case}: right. On the card, in RAM, in every step:", [round(x * 1e3, 1) for x in few.gb], f"MB; {few.read_gb * 1e3:.1f} MB read once, {few.asked_gb * 1e3:.1f} when asked for, {few.again_gb * 1e3:.1f} again, {reads.bytes / 1e6:.1f} MB in all")

# a file that holds a part of the experts: a head that added nothing to the sound begins with one that is there
there = torch.zeros((len(S.EXPERT_LAYERS), S.HEADS, 256), dtype=torch.bool); there[..., 5:9] = True
chosen = S.used([N(heard={})], [], .5, .99, there); assert (chosen.sum(-1) == 1).all() and not (chosen & ~there).any()

assert S.levels(4, .333)[-1] == 0 and abs(S.levels(4, 1 / 3)[0] - .6) < 1e-9 and S.levels(4, 1.)[0] == 1

# the cells that a look keeps
one = N(grid=(17, 32, 56), V=17 * 32 * 56, S=17 * 32 * 56 + 100, A=224, T=17 * 32 * 56 + 100 + 224 + 50 + 300, sizes=[17 * 32 * 56 + 100, 274, 300], rope=torch.zeros(17 * 32 * 56 + 674, 96))
look = S.Look(one, .5, 1.2)
assert look.each == 2 and len(look.rows) == 17 * 16 * 28 + 450 and look.ends == [0, 17 * 16 * 28 + 100, 17 * 16 * 28 + 150, 17 * 16 * 28 + 450]
assert not ((look.rows >= one.S) & (look.rows < one.S + one.A)).any() and look.rows.diff().min() > 0 and look.begin(.5) and not look.begin(.8)
print("The sound's own steps: everything in its place.")
