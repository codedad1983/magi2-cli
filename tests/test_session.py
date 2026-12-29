"""A whole session without a card: a stand-in for the model takes every head from the real loader (made-up file of test_loader.py).
Checks what stays between clips, stopping, too little card memory, two nodes, and clean ends. python tests/test_session.py FOLDER"""
import contextlib, gc, os, sys, threading, weakref
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L, session, settings as S, steps

torch.set_num_threads(1)
for name in ("empty_cache", "synchronize", "reset_peak_memory_stats"):
    setattr(torch.cuda, name, lambda *a: None)
torch.cuda.device, torch.cuda.OutOfMemoryError = lambda d: contextlib.nullcontext(), torch.cuda.OutOfMemoryError
torch.cuda.max_memory_reserved = torch.cuda.max_memory_allocated = lambda: 0
torch.cuda.mem_get_info = lambda d: (int(32e9), int(34e9))
torch.cuda.host_memory_stats = lambda: {}
torch.cuda.get_device_properties = lambda d: type("Card", (), {"multi_processor_count": 170})()
torch.cuda.memory_reserved, limits = lambda d: 0, []
torch.cuda.get_per_process_memory_fraction, torch.cuda.set_per_process_memory_fraction = lambda d: 5e8, lambda x, d: limits.append(x)
L.HEADS, L.UNIT, root = 32, 4096, sys.argv[1]
index = L.read_index(root)
S.check_card, S.check_experts = lambda d: None, lambda f: index
S.disk_speed = lambda f: 7.
session.LAYERS = 2
session.make_plan = lambda index, budget: L.Plan([1., 2., 4.], torch.tensor([[.28] * 32, [.115] * 32, [.04] * 32]), torch.ones(2, 3), budget)
sizes = [1.265e9 if i in (0, 1, 38, 39) else .38e9 for i in range(40)]
files, models, full = type("File", (), {"at": {f"block.layers.{i}.x": ("I8", (int(n),), 0, int(n)) for i, n in enumerate(sizes)}}), [], [0]


class Trunk:
    def __init__(self, file, away, device):
        self.away, self.size, self.open = away, sum(sizes[i] for i in away), True

    def close(self):
        self.open = False


session.Trunk = Trunk
S.check_trunk = lambda p: files


class Model:
    def __init__(self, file, device, check, trunk):
        assert trunk is None or trunk.open
        models.append(weakref.ref(self))
        away.append(len(trunk.away) if trunk else 0)
        self.device = device

    def step(self, clip, video, audio, tv, ta, plan, loader, tick):
        assert not torch.is_inference_mode_enabled()
        if full[0]:
            full[0] -= 1
            raise torch.cuda.OutOfMemoryError("made up")
        for i in (2, 3):
            energy = torch.rand(16, 3, 256)
            for h in range(16):
                loader.get((i, h))
                loader.release()
            plan.saw(i - 2, energy)
            tick()
        return video * .5, audio * .5


session.Model, session.Clip = Model, lambda model, text, w, h, s, seed, fps, noise: type("Clip", (), dict(
    video=torch.ones(48, 2, 4, 4), audio=torch.ones(5, 64), grid=(2, 4, 4)))()
session.log.setLevel('ERROR')
lines, calls, away = [], [0], []


def run(s, stop_after=None, **k):
    calls[0] = 0

    def check():
        calls[0] += 1
        if stop_after and calls[0] > stop_after:
            raise KeyboardInterrupt
    with torch.inference_mode():                                    # as ComfyUI does
        return s.run(torch.zeros(5, 5120), root, "trunk", 896, 512, 5., 1, **dict(dict(ram_gb=.06, levels=steps.schedule(3)), **k), device=torch.device("cpu"), say=lines.append, check=check)


def prepare(s, **k):
    s.prepare(root, "trunk", 896, 512, 5., **dict(dict(ram_gb=.06, levels=steps.schedule(3)), **k), device=torch.device("cpu"), say=lines.append)


def clean():
    assert not limits or limits[-1] == 1. and .7 < limits[-2] < .97, "PyTorch's limit"
    gc.collect()
    assert not [t for t in threading.enumerate() if "MAGI-2" in t.name], "threads left"
    assert not [m for m in models if m()], "a model is still alive"


a = session.Session()
v, u = run(a); clean()
assert v.shape == (48, 2, 4, 4) and torch.isfinite(v).all() and not v.is_inference()
share, kept = a.loader.arena.data_ptr(), a.loader
print("clip 1:", [round(x / 1e6) for x in a.loader.per_step], "MB per step, bits", a.report["bits"], "card", a.report["card_gb"], "RAM", round(a.report["ram_gb"], 1))
run(a); clean()
assert a.loader is kept and a.loader.arena.data_ptr() == share
print("clip 2, same settings:", [round(x / 1e6) for x in a.loader.per_step], "MB per step: the RAM share stayed")
for n in (1, 3, 6):
    try:
        run(a, stop_after=n); raise SystemExit("did not stop")
    except KeyboardInterrupt:
        pass
    clean()
run(a); clean()
print("stopped three times, then a clip:", [round(x / 1e6) for x in a.loader.per_step])
full[0] = 2
run(a); clean()
print("card full twice: finished with", a.report["card_gb"], "GB on the card")
full[0] = 1
try:
    run(a, card_gb=3.); raise SystemExit("no error")
except S.SetupError as e:
    print("card full, share set by hand:", e)
clean()
run(a, ram_gb=.04); clean()
assert a.loader is not kept and not kept.memory
print("other RAM setting: old share given back, new one", round(a.loader.host_bytes / 1e9, 3), "GB")
prepare(a, ram_gb=.04)
thread = a.thread
run(a, ram_gb=.04); clean()
assert not thread.is_alive()
print("read ahead, other loader kept:", [round(x / 1e6) for x in a.loader.per_step])
prepare(a, ram_gb=.06); a.thread.join()
run(a); clean()
print("read ahead to the end, new loader:", [round(x / 1e6) for x in a.loader.per_step])
prepare(a, ram_gb=.06)
run(a, ram_gb=.04); clean()
print("prepared for .06 GB, run with .04 GB:", round(a.loader.host_bytes / 1e9, 3), "GB")
real, session.Loader = session.Loader, lambda *k, **kw: (_ for _ in ()).throw(MemoryError("made up"))
prepare(a, ram_gb=.06)
try:
    run(a); raise SystemExit("no error")
except MemoryError:
    print("RAM refused in the background: the run says so")
session.Loader = real
clean()
c = session.Session()
prepare(c); thread = c.thread
c = None
thread.join(); del thread; clean()
print("node dropped while it reads ahead: clean")
run(a, ram_gb=.04); clean()
b, old = session.Session(), a.loader
run(b); clean()
assert a.loader is None and not old.memory
print("a second node: the first one gave its RAM back")
run(b, bits=[1., 4., 4.]); clean()
assert b.report["bits"][0] == 1 and b.report["bits"][1] > 2.9 and b.report["bits"][2] > 3.99, b.report["bits"]   # with 2 layers, all learn late in step 2
print("last steps at 4 bits:", b.report["bits"], [round(x / 1e6) for x in b.loader.per_step])
memory = b.loader.memory
del old
b = None
gc.collect()
assert all(m.data is None for m in memory)
print("node dropped: RAM given back")
torch.cuda.mem_get_info = lambda d: (int(15e9), int(17e9))
d = session.Session()
prepare(d); run(d); clean()
kept, trunk = d.loader, d.trunk
assert away[-1] == len(trunk.away) > 20, away[-1]
run(d); clean()
assert d.trunk is trunk and d.loader is kept
print("card with 16 GB:", away[-1], "layers wait in RAM, also for the next clip")
full[0] = 1
run(d); clean()
assert d.report["layers_in_ram"] == away[-1] and sum(sizes[i] for i in d.trunk.away) > trunk.size + 2e9, away
assert not trunk.open and d.trunk.open and d.key[-1] == tuple(d.trunk.away)
print("card full once:", away[-1], "layers wait in RAM")
run(d, trunk_layers=0); clean()
assert away[-1] == 40
trunk = d.trunk
torch.cuda.mem_get_info = lambda d: (int(32e9), int(34e9))
run(d); clean()
print("more room on the card:", away[-1], "layers wait in RAM")
assert away[-1] == 0 and d.trunk is None and not trunk.open
torch.cuda.mem_get_info = lambda d: (int(6.5e9), int(8.5e9))
try:
    run(d); raise SystemExit("no error")
except S.SetupError as e:
    print("card with 8 GB:", e)
print(lines[-1])
