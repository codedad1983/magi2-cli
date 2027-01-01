"""Experts from two real drives: the bytes, the shares, a drive that stops answering, the speed.

Run python tests/test_two_drives.py FOLDER OTHER_FOLDER, two folders on different drives with 0.6 GB free each. Everything written there is deleted at the end."""
import ctypes
import logging
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import tempfile
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if len(sys.argv) < 3 or os.stat(sys.argv[1]).st_dev == os.stat(sys.argv[2]).st_dev:
    print("skipped: give two folders on different drives")
    raise SystemExit
HEADS, PIECES, FLYING, SIZE = 200, 64, 4, 9 << 26
signal.signal(signal.SIGTERM, lambda *_: sys.exit("ended from outside"))     # so that the folders are deleted then too
said = []
log = logging.getLogger("MAGI-2 Home")
log.setLevel(logging.INFO)
log.addHandler(type("Said", (logging.Handler,), {"emit": lambda self, r: said.append(r.getMessage())})())

with tempfile.TemporaryDirectory(dir=os.path.realpath(sys.argv[1])) as one, tempfile.TemporaryDirectory(dir=os.path.realpath(sys.argv[2])) as two:
    os.environ["HOME"] = os.environ["USERPROFILE"] = one           # the note about copies goes there, not into this PC's own folder
    from engine import loader as L, replicas
    first, second, lib, unit = os.path.join(one, "experts.safetensors"), os.path.join(two, "experts.safetensors"), L.library(), L.UNIT
    assert lib.name == "c", "this test is for the reader library"
    gen = random.Random(1)
    with open(first, "wb") as f:
        for _ in range(SIZE >> 26):
            f.write(gen.randbytes(1 << 26))
        f.flush()
        os.fsync(f.fileno())
    room = PIECES * unit
    areas = [L.pages(FLYING * room) for _ in range(2)]
    views, bases = [torch.frombuffer(a, dtype=torch.uint8) for a in areas], [ctypes.addressof(ctypes.c_char.from_buffer(a)) for a in areas]

    def heads(seed):
        """Neighbours and gaps, each piece to a place of its own, as the loader asks for them."""
        gen = random.Random(seed)
        for _ in range(HEADS):
            start, experts = gen.randrange((SIZE - 2 * room) // L.PAGE) * L.PAGE, sorted(gen.sample(range(2 * PIECES), PIECES) if gen.random() < .5 else range(PIECES))
            yield [(start + e * unit, unit, to * unit) for e, to in zip(experts, gen.sample(range(PIECES), PIECES))]

    def run(reads, side, break_at=None, stop=lambda: None, compare=None):
        """Seconds for all heads, four at once on their way. compare: reads each head the one-drive way too."""
        jobs, start = list(heads(7)), perf_counter()
        for i in range(HEADS + FLYING):
            if i >= FLYING:
                reads.wait()
                if compare:
                    at = (i - FLYING) % FLYING * room
                    compare.submit([(a, n, bases[0] + at + to) for a, n, to in jobs[i - FLYING]])
                    compare.wait()
                    assert torch.equal(views[0][at:at + room], views[1][at:at + room]), f"other bytes in head {i - FLYING}"
            if i == break_at:
                stop()
            if i < HEADS:
                reads.submit([(a, n, bases[side] + i % FLYING * room + to) for a, n, to in jobs[i]])
        return perf_counter() - start

    def case(name, stop=None):
        if not replicas.verified(first):                           # the first time, and after a case that broke the copy
            shutil.copyfile(first, second)
            replicas.register(first, second)
        fds = [L.open_direct(first)[0]]
        L.forget(fds[0])
        single, reads = L.Reads(lib, fds, L.THREADS), L._readers(lib, fds, L.THREADS, [first])
        said.clear()
        try:
            assert isinstance(reads, L.MultiReads) and len(fds) == 2, "the copy is not used"
            reads.weigh()
            speeds = [reads.speeds.get(reads.drive[slot], 0.) for slot in (0, 1)]
            assert min(speeds) > 0, speeds
            for view, base in zip(views, bases):
                ctypes.memset(base, 0, len(view))
            run(reads, 1, HEADS // 2, (lambda: stop(fds)) if stop else lambda: None, single)
            if stop:
                assert not reads.slots and any("primary drive only" in s for s in said), (reads.slots, said)
                print(f"{name}: all {HEADS} heads right. Log: {[s for s in said if 'primary' in s][0]}")
                return
            given = [reads.given[reads.drive[slot]] * speeds[slot] / 1e9 for slot in (0, 1)]
            assert min(given) > 0, given
            print(f"{name}: all {HEADS} heads as from one drive. Measured {speeds[0]:.1f} and {speeds[1]:.1f} GB/s, given {given[0]:.1f} and {given[1]:.1f} GB")
            gb = HEADS * room / 1e9
            times = [min(ts) for ts in zip(*[(run(single, 0), run(reads, 1)) for _ in range(3)])]
            print(f"one drive {gb / times[0]:.2f} GB/s, both {gb / times[1]:.2f} GB/s (best of 3)")
        finally:
            reads.drain()
            single.drain()
            for fd in fds:
                try:
                    L.close_file(fd)
                except OSError:
                    pass                                           # the case that closed it

    case("both drives")
    case("handle closed in the middle", lambda fds: L.close_file(fds[1]))
    case("copy cut short in the middle", lambda fds: os.truncate(second, SIZE // 4))
    if sys.platform != "win32":                                    # Windows deletes no open file
        case("copy deleted in the middle", lambda fds: os.remove(second))
print("ok")
