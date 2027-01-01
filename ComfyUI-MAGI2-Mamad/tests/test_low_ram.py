"""PCs with little RAM: no phase of a clip may take more than was planned for it. Without a card and without weights. python tests/test_low_ram.py"""
import contextlib
import json
import os
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa: F401
from engine import estimate as E, files, loader as L, plan as P, settings as S, trunk as T, trunk_file as F

torch.set_num_threads(1)
cpu, work = torch.device("cpu"), tempfile.TemporaryDirectory()
HERE = work.name

# ---- max_ram_gb: free and whole RAM end there, and what this program holds counts
real, S.pc_free_gb, S.own_ram_gb = (S.pc_free_gb, S.own_ram_gb), lambda: 40., lambda: 5.
for most, free in ((None, 40.), (100, 40.), (24, 19.), (4, 0.)):
    S.max_ram = most
    assert S.free_ram_gb() == free, (most, S.free_ram_gb())
S.max_ram = 3
assert S.whole_ram_gb() == (3, False) and "max_ram_gb allows 3 GB" in S.ram_line(80., 0., E.INDEX)
S.max_ram, (S.pc_free_gb, S.own_ram_gb) = None, real
assert S.within(40., None) == 40. and 0 <= S.within(1e6, 1e5) < 1e5


# ---- every size of PC: what the plan takes stays below the RAM that is free
def clip(index, card, free, width=896, height=512, seconds=5, more="more"):
    c = E.read_clip(dict(width=width, height=height, seconds=seconds))
    whole = index.get("gb")
    bits = [index["bits"]] * 16 if whole else [1.] + [1.58] * 15
    return P.choose(P.clip_of(c.tokens, bits, 1, whole, c.frames * width * height * 12 / 1e9, asked=None, quality="balanced", levels=c.levels), P.pc_of(card * 1.0737 - 1.5, card * 1.0737, free, 5., E.SIZES, index), {"disk": more} if more else {})


for name, index in {"1-2-4 bit": E.INDEX, **E.ONE}.items():
    for ram in (16, 24, 32):
        for card in (12, 16, 24):
            free = ram - 6.5                                         # the system takes 3 GB, ComfyUI 3.5
            p = clip(index, card, free)
            assert p.fits and p.ram_gb + S.RAM_RESERVE <= free + 1e-6, (name, ram, card, p)
usual = clip(E.INDEX, 12, 9.5, more=None)
assert not usual.fits and usual.places == 2 and "'more' for trunk_from_ssd" in usual.why       # nothing changes for those who did not choose it


# ---- weights whose layers come from the SSD only through their own file there (QTIP Mix): trunk_from_ssd auto takes that way by itself where the RAM is too short, for the largest size of the clip
def long(seconds, free, disk=None, can=True, width=1280, height=720, card=32):
    """(plan, disk it was made with, how often it was asked whether the layers can be read) in 8 steps with Mamad-Attn on an RTX 5090."""
    c, asked = E.read_clip(dict(width=width, height=height, seconds=seconds, steps=8)), []
    one = P.clip_of(c.tokens, [1.583] * 8, 1, E.ONE["qtip15"]["gb"], c.frames * width * height * 12 / 1e9, .2 + P.MAMAD_GB * c.tokens, asked=None, quality="balanced", levels=c.levels, min_bits=1)
    pc = P.pc_of(card * 1.0737 - 1.2, card * 1.0737, free, 6., E.SIZES, E.ONE["qtip15"], 50.)
    (p,), way = P.with_ssd(lambda way: (P.choose(one, pc, {"disk": "more" if way == "more" else False}),), disk, lambda: asked.append(1) or can)
    return p, way, len(asked)


for free in (27., 24., 20.):                                         # 31 GB, less what the system and ComfyUI take
    p, way, _ = long(30, free)
    assert p.fits and way == "more" and p.disk and p.ram_gb + S.RAM_RESERVE <= free + 1e-6 and p.piece, (free, p)
    assert sorted([*p.away, *p.disk]) == sorted({*p.away, *p.disk}) and "read from the SSD in every step" in p.why and "is missing" not in p.why, p.why
    for disk, can in ((False, True), (None, False)):                 # "off" stays off, and a full drive changes nothing
        old, way, _ = long(30, free, disk, can)
        assert not old.fits and way is disk and not old.disk and old.lack > 1, (free, old)
p, way, _ = long(60, 58.)                                            # 64 GB: a little of the card is missing, which the SSD doesn't change
assert way is None and p == long(60, 58., False)[0] and "GB of RAM is missing" not in p.why, p
p, way, _ = long(60, 27.)                                            # too much for 31 GB: it is tried with what lacks the least
assert not p.fits and way == "more" and p.lack < long(60, 27., False)[0].lack - 10 and "GB of RAM is missing. Trying anyway. A full RAM can freeze the PC. A smaller or shorter clip needs less." in p.why, p
assert long(60, 20.)[0].ram_gb >= p.ram_gb - .1                      # less RAM allowed (max_ram_gb) would not make it need less
for seconds, free, size in ((5, 27., (1280, 720)), (5, 27., (896, 512)), (30, 90., (1280, 720))):      # enough RAM: the same plan as before, and nothing is asked
    p, way, asked = long(seconds, free, width=size[0], height=size[1])
    assert p.fits and way is None and not asked and p == long(seconds, free, False, width=size[0], height=size[1])[0], (seconds, free, p)
print("30 s at 1280x720 with 31 GB of RAM:", long(30, 27.)[0].why)


# ---- what each phase really takes
def anon():
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("RssAnon")) * 1024 / 1e9


@contextlib.contextmanager
def at_most(gb, what):
    """Private memory of this program inside the block, at its highest."""
    if not os.path.exists("/proc/self/status"):
        yield                                                        # Linux tells it, other systems don't
        return
    start, end, most = anon(), threading.Event(), [0.]

    def watch():
        while not end.is_set():
            most[0] = max(most[0], anon() - start)
            time.sleep(.002)
    t = threading.Thread(target=watch)
    t.start()
    try:
        yield
    finally:
        end.set()
        t.join()
    print(f"{what}: {most[0]:.3f} GB, planned {gb:.3f}")
    assert most[0] <= gb + .1, f"{what} takes {most[0]:.2f} GB of RAM, planned are {gb:.2f}"


def write(path, tensors, holes=False):
    header, at = {}, 0
    for key, (dtype, shape, size, _) in tensors.items():
        header[key], at = dict(dtype=dtype, shape=shape, data_offsets=[at, at + size]), at + size
    head = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        start = f.tell()
        for *_, data in tensors.values():
            if data is not None:
                f.write(data.numpy().tobytes())
        f.truncate(start + at)
    return path


# the text encoder: two layers of its file, and the one at work
size = 18_253_926_187 // 64 // 4096 * 4096
text = files.SafeFile(write(f"{HERE}/text.safetensors", {f"{i}": ("U8", [size], size, None) for i in range(5)}))
with at_most(S.TEXT_OWN, "text"), contextlib.closing(text.each([[f"{i}"] for i in range(5)], cpu)) as layers:
    for layer in layers:
        del layer

# the experts: tables, share and ring, while a whole step passes through
L.UNIT, heads, sizes, before = 16384, 96, [16384, 32768, 32768], L.UNIT
with open(f"{HERE}/planes.bin", "wb") as f:
    f.truncate(heads * 256 * sum(sizes))
torch.zeros(heads * (1 << 20), dtype=torch.uint8).numpy().tofile(f"{HERE}/side.bin")
with open(f"{HERE}/index.json", "w") as f:
    json.dump({"heads": heads, "pieces": sizes, "levels": {"1": [0], "2": [1], "4": [1, 2]}, "side_bytes": 1 << 20, "files": ["planes.bin"]}, f)
from engine import pieces  # noqa: E402
pieces.check_full = lambda *a: None                                  # it is all holes
index, L.HEADS = L.read_index(HERE), heads
error = torch.tensor([[.28] * heads, [.115] * heads, [.04] * heads])
ring = L.FEWEST_SLOTS * L.slot_size(index) / 1e9                       # the smallest that plan.py takes, on a PC with 16 GB
stay = .4
planned = S.host_gb(stay + ring, index, ring=ring)
with at_most(planned, "experts"):
    loader = L.Loader(index, stay, "cpu", heads=heads, ring_gb=ring)
    for memory in loader.memory[1:]:
        memory.data.fill_(1)
    plan = L.Plan([1., 2., 4.], error, torch.ones(6, 3), [1., 1.58])
    plan.score = plan.score + torch.rand(plan.score.shape)
    plan.learn = lambda layer: plan.coming.pop(layer)
    assert loader.ring.size < L.HOST_SLOTS * loader.slot_bytes
    loader.start(plan, 2, 0.)
    for r in range(2):
        for k in range(heads):
            loader.get((2 + k // 16, k % 16))
            loader.release()
            if k % 16 == 15:
                plan.coming[k // 16] = None
    loader.stop()
    loader.close()
L.UNIT = before

# the trunk: layers in RAM, and two places for those that come from the SSD
tensors = {f"block.layers.{i}.{n}": ("I8", [m], m, torch.randint(-9, 9, (m,), dtype=torch.int8)) for i in range(40) for n, m in (("a", 6_000_000 if i in (0, 1, 38, 39) else 3_000_000), ("b", 4096))}
file = files.SafeFile(write(f"{HERE}/trunk.safetensors", tensors))
sizes = T.layer_sizes(file)
ram, disk = [0, 5, 6], [i for i in range(40) if i not in (0, 5, 6)]
F_LOAD = files.SafeFile.load
files.SafeFile.load = lambda self, *a, block=8 << 20, **k: F_LOAD(self, *a, block=block, **k)          # its buffer of .5 GB is part of RAM_RESERVE
for places in (2, 1):
    with at_most((sum(sizes[i] for i in ram) + places * max(sizes[i] for i in disk)) / 1e9 + 2 * (8 << 20) / 1e9, f"trunk, {places} places for what comes from the SSD"):
        trunk = T.Trunk(file, ram + disk, cpu, disk=disk, places=places)
        for i in disk:
            trunk.feed.take(i)
        trunk.close()


# ---- packed trunks: their INT8 form is written once, and is what the layers would be in RAM
class Packed:
    """As one_size.OneSizeTrunk: gives its layers only through load()."""
    def __init__(self, path):
        self.file, self.path, self.loads = SimpleNamespace(parts=[files.SafeFile(path)]), path, 0
        self.at = self.file.parts[0].at

    def load(self, *a, **k):
        self.loads += 1
        return self.file.parts[0].load(*a, **k)


where, packed = f"{HERE}/form", Packed(file.path)
F.folder = lambda: None
assert not F.possible(packed) and not T.can_read_each_step(packed, "more")      # nowhere to write
F.folder = lambda: where
assert F.possible(packed) and T.can_read_each_step(packed, "more") and not T.can_read_each_step(packed) and T.written_first(packed) and not T.written_first(file)
space, F.SPARE = F.SPARE, 1e18
assert not F.possible(packed)                                       # the drive is too full
F.SPARE, count = space, [0]


def stop():
    count[0] += 1
    if count[0] > 20:
        raise KeyboardInterrupt


try:
    F.source(packed, cpu, stop)
    raise SystemExit("it was not stopped")
except KeyboardInterrupt:
    assert not os.listdir(where)
with at_most(2 * max(sizes) / 1e9 + 2 * (8 << 20) / 1e9, "writing the trunk"):
    made = F.source(packed, cpu)
loads = packed.loads
assert F.source(packed, cpu).path == made.path and packed.loads == loads and not T.written_first(packed) and len(os.listdir(where)) == 1
trunk = T.Trunk(packed, [3, 4, 39], cpu, disk=[3, 4, 39])
for i in (3, 4, 39, 3):
    data, places = trunk.feed.take(i)
    for n in "ab":
        key = f"block.layers.{i}.{n}"
        assert torch.equal(data[places[key]:][:tensors[key][2]].view(torch.int8), tensors[key][3]), key
trunk.close()
other = Packed(write(f"{HERE}/other.safetensors", tensors))         # other weights: the old form goes
F.source(other, cpu)
assert len(os.listdir(where)) == 1 and F.there(other) and not F.there(packed)
print("every phase stays within its plan; a packed trunk is read from its own file on the SSD")
