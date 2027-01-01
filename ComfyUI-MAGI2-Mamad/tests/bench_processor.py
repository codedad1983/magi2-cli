"""What a step costs the processor, without a card: the made-up experts go through the real loader, and nothing waits for the SSD or the card.
python tests/bench_processor.py [profile]        prints milliseconds per step and thread, and a checksum of everything that was read and copied: it must stay the same."""
import cProfile, hashlib, os, pstats, sys, threading, time
from types import SimpleNamespace
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L

torch.set_num_threads(1)
L.UNIT = 4096
HEADS, sizes = 576, [4096, 8192, 8192]
index = dict(files=[""], at=[[256 * (k * sum(sizes) + sum(sizes[:p])) for k in range(HEADS)] for p in range(3)], pieces=sizes, levels={"1": [0], "2": [1], "4": [1, 2]},
             side_bytes=4096, side="", error=None, folder=None)
one = HEADS * 256 * 4096 / 1e9
SUMS = "sum" in sys.argv


class Lib:                                                         # the SSD is there at once
    submit = staticmethod(lambda *a: 1)
    wait_for = staticmethod(lambda job: 0)


L.library, L.Loader._fill_side = lambda: Lib, lambda self: None
error = torch.tensor([[.28] * HEADS, [.115] * HEADS, [.04] * HEADS])
for name, ram, card, bits in (("2.25 bits, 60% in RAM", 1.35, .1, 2.25), ("2.25 bits, all in RAM", 2.5, .1, 2.25), ("1.58 bits, 25% in RAM", .4, 0, 1.58), ("2.25 bits, nothing in RAM", 0, 0, 2.25)):
    torch.manual_seed(1)
    steps, digest, clocks, asked = 6, hashlib.sha256(), {}, L.Loader._request
    use = torch.rand(36, 16, 3, 256) ** 8 * 1000
    changes = [use * (1 + .3 * torch.rand(36, 16, 3, 256)) for _ in range(steps)]
    plan = L.Plan([1., 2., 4.], error, torch.rand(36, 3), [bits] * steps)
    loader = L.Loader(index, ram * one, device="cpu", heads=HEADS, ring_gb=.15 * one)
    base, ring, spent = loader.arena.data_ptr() if ram else 0, loader.ring.data.data_ptr(), [0.] * steps
    top, area = len(loader.ring.data), loader.arena.numel() if ram else 0

    def request(self, r, k):
        start = time.thread_time()
        if "profile" in sys.argv and not (r or k):
            clocks["reader"] = cProfile.Profile(); clocks["reader"].enable()
        job = asked(self, r, k)
        spent[r] += time.thread_time() - start
        if SUMS:
            level, where, reads, copies, region, back = job
            place = lambda a: ("ring", a - ring) if ring <= a < ring + top else ("ram", a - base)
            digest.update(repr((level.tolist(), where.tolist(), [(a, n, place(p)) for a, n, p in reads], [(place(s.data_ptr() + a), n, to) for s, a, n, to in copies], back)).encode())
        return job
    L.Loader._request, took = request, []
    loader.start(plan, steps, card * one)
    for r in range(steps):
        start, own = time.perf_counter(), time.thread_time()
        for k in range(HEADS):
            loader.get((2 + k // 16, k % 16))
            loader.release()
            if k % 16 == 15:
                plan.saw(k // 16, changes[r][k // 16])
        took.append((time.perf_counter() - start, time.thread_time() - own))
    if "reader" in clocks:
        clocks["reader"].disable()
        pstats.Stats(clocks["reader"]).sort_stats("tottime").print_stats(16)
    loader.stop(); loader.close()
    L.Loader._request = asked
    ms = lambda values: 1000 * sorted(values)[len(values) // 2]
    print(f"{name}: a step takes {ms([t for t, _ in took[2:]]):.0f} ms, the reader {ms(spent[2:]):.0f} ms of its thread, the first step {1000 * spent[0]:.0f} ms{' ' + digest.hexdigest()[:16] if SUMS else ''}", flush=True)
