"""A whole session without a card: a stand-in for the model takes every head from the real loader (made-up file of test_loader.py).
Checks what stays between clips, stopping, too little card memory, two nodes, and clean ends. python tests/test_session.py FOLDER"""
import contextlib, gc, os, sys, threading, types, weakref
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L, references as R, session, settings as S, steps

torch.set_num_threads(1)
session.OPTIONS["read_ahead"] = "on"                                # whatever this PC has free
for name in ("empty_cache", "synchronize", "reset_peak_memory_stats"):
    setattr(torch.cuda, name, lambda *a: None)
torch.cuda.device, torch.cuda.OutOfMemoryError = lambda d: contextlib.nullcontext(), torch.cuda.OutOfMemoryError
torch.cuda.max_memory_reserved = torch.cuda.max_memory_allocated = lambda: 0
torch.cuda.mem_get_info = lambda d: (int(32e9), int(34e9))
torch.cuda.host_memory_stats = lambda: {}
torch.cuda.get_device_properties = lambda d: type("Card", (), {"multi_processor_count": 170, "major": 12, "minor": 0})()
torch.cuda.memory_reserved, torch.cuda.memory_allocated, limits = lambda d: 0, lambda d: 0, []
torch.cuda.get_per_process_memory_fraction, torch.cuda.set_per_process_memory_fraction = lambda d: 5e8, lambda x, d: limits.append(x)
L.HEADS, L.UNIT, root = 32, 4096, sys.argv[1]
index = L.read_index(root)
S.check_card, S.check_experts = lambda d: None, lambda f: index
S.disk_speed = lambda f: 7.
session.LAYERS = 2
session.make_plan = lambda index, budget, least=None: L.Plan([1., 2., 4.], torch.tensor([[.28] * 32, [.115] * 32, [.04] * 32]), torch.ones(2, 3), budget)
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
    def __init__(self, file, device, check, trunk, loras=None):
        assert trunk is None or trunk.open
        models.append(weakref.ref(self))
        away.append(len(trunk.away) if trunk else 0)
        self.device, self.text, self.embed = device, None, {"text": None}

    def project(self, *texts):
        pass

    def step(self, clips, states, tv, ta, plan, loader, tick):
        together.append(len(clips))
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
        return [(video * .5, audio * .5) for video, audio in states]


session.Model, session.Clip = Model, lambda model, text, w, h, s, seed, fps, noise, refs, frames, sound: seen.append(refs) or type("Clip", (), dict(T=1000,
    video=torch.ones(48, 2, 4, 4), audio=torch.ones(5, 64), grid=(2, 4, 4), frames=frames, sound=sound))()
session.log.setLevel('ERROR')
lines, calls, away, together, seen = [], [0], [], [], []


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
refs = types.SimpleNamespace(audios=[torch.ones(90, 64)], images=[torch.ones(48, 1, 64, 64)], videos=[], audio_parents=[-1], audio_normalized=False)       # as ComfyUI-MAGI2Wrapper has them
prepare(a, refs=refs); ready, thread = a.setup, a.thread
made = session.make_plan
session.make_plan = lambda *k: used.append(a.setup) or made(*k)
used = []
run(a, refs=refs); clean()
session.make_plan = made
assert used[-1] is ready and seen[-1].audio_normalized and not torch.equal(seen[-1].audios[0], refs.audios[0]) and seen[-2] is None
assert ready.tokens == session.token_count(896, 512, 5., S.TEXT, refs=refs) + 1000 == session.token_count(896, 512, 5., S.TEXT) + 1000 + 90 + 64 * 64
refs.images[0][0, 0, 0, 0] = float("nan")
try:
    run(a, refs=refs); raise SystemExit("no error")
except ValueError as e:
    print("references: counted, normalised, and checked:", e)
clean()
assert torch.equal(run(a, sound=torch.full((3, 64), 2.))[1][:3], torch.full((3, 64), 2.)); clean()
frame = torch.ones(48, 1, 32, 56)
for wrong in (dict(frames={-1: frame[..., :50]}), dict(frames={0: frame, -1: frame}, fps=.1), dict(sound=torch.ones(64, 3))):
    try:
        run(a, **wrong); raise SystemExit("no error")
    except S.SetupError as e:
        print("  ", e)
clean()
print("a given sound stays, wrong frames and sounds are refused")
session.OPTIONS["read_ahead"], free = "auto", S.free_ram_gb
for gb, early in ((20., False), (60., True)):
    S.free_ram_gb = lambda: gb
    prepare(a)
    assert (a.thread is not None) == early == a.setup.read_ahead[0], a.setup.read_ahead
    run(a); clean()
    assert a.report["read_ahead"][0] == early
print("too little RAM for the text and the experts at once: read after the text;", a.report["read_ahead"][1])
session.OPTIONS["read_ahead"], S.free_ram_gb = "on", free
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

def led(passes, **k):
    """A sampler of ComfyUI leads, with two texts, and asks `passes` times although the plan has 3."""
    def drive(call):
        asked.append(0)
        for i in range(passes):
            x = call(i % 2, torch.ones(48, 2, 4, 4), torch.ones(5, 64), .5, .4)
            asked[-1] += 1
        return x[0] + 1
    with torch.inference_mode():
        return e.run([torch.zeros(5, 5120), torch.zeros(7, 5120)], root, "trunk", 896, 512, 5., 1, ram_gb=.06, levels=steps.schedule(3), drive=drive, device=torch.device("cpu"), say=lines.append, **k)


e, asked = session.Session(), []
for passes in (3, 2, 14):
    r = led(passes); clean()
    assert asked[-1] == passes and torch.equal(r, torch.full((48, 2, 4, 4), 1.5))
    print(f"another sampler leads, {passes} passes for a plan of 3:", [round(x / 1e6) for x in e.loader.per_step], "MB per pass")
full[0] = 1
led(3); clean()
assert asked[-2:] == [0, 3]
print("card full once while it leads: the sampler began again")
e = None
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
S.told()
run(d); clean()
said = S.told()
assert "By our calculation this needs" in said[0] and "Trying anyway" in said[0] and d.report["card_gb"] == 0 and away[-1] > 30, said
print("card with 8 GB, tried anyway:", said[0])
full[0] = 1
try:
    run(d); raise SystemExit("no error")
except S.SetupError as e:
    assert "ran out of memory in step 1" in str(e) and "At 896 x 512" in str(e) and full[0] == 0, e
    print("and when it is really full:", e)
clean()
print(lines[-1])
torch.cuda.mem_get_info, S.free_ram_gb = lambda d: (int(22.5e9), int(24e9)), lambda: 26.
for clips in (2, 4, 8, 5):
    e, bar = session.Session(), []
    with torch.inference_mode():
        made = e.run([torch.zeros(5, 5120)] * clips, root, "trunk", 896, 512, 5., list(range(clips)), ram_gb=None, ssd_gb_s=4.6, levels=steps.schedule(3), device=torch.device("cpu"), say=lines.append,
                     progress=lambda *p: bar.append(p[:2]))
    clean()
    groups = [r["clips"] for r in e.reports]
    assert len(made) == clips == sum(groups) and bar[-1][0] == bar[-1][1] and all(v.shape == (48, 2, 4, 4) for v, _ in made), (groups, bar[-1])
    assert max(groups) - min(groups) < 2
    print(f"{clips} clips on 24 GB with 26 GB of RAM free: groups of {groups}, {away[-1]} layers in RAM, {e.report['bits']}")
refs.images[0][0, 0, 0, 0] = 0.
for more in ({}, dict(refs=refs, sound=torch.full((3, 64), 2.))):
    f = session.Session()
    with torch.inference_mode():
        made = f.run([torch.zeros(5, 5120)] * 3, root, "trunk", 896, 512, 5., [1, 2, 3], ram_gb=None, ssd_gb_s=4.6, levels=steps.schedule(3), device=torch.device("cpu"), say=lines.append, **more)
    clean()
    added = 90 + 64 * 64 if more else 0
    assert all(r["ref_tokens"] == added and r["ref_pictures"] == (len(refs.images) if more else 0) and r["tokens"] == session.token_count(896, 512, 5., S.TEXT) + added for r in f.reports)
    assert not more or all(torch.equal(sound[:3], more["sound"]) for _, sound in made) and all(r is not None for r in seen[-3:])
f = None
print("3 clips share references and a given sound; every clip counts the references")
full[0] = 1
with torch.inference_mode():
    made = e.run([torch.zeros(5, 5120)] * 5, root, "trunk", 896, 512, 5., list(range(5)), ram_gb=None, ssd_gb_s=4.6, levels=steps.schedule(3), device=torch.device("cpu"), say=lines.append)
clean()
assert len(made) == 5
print("5 clips, card full once: all there;", lines[-1])

# several clips with a LoRA, and with min_bits: each value arrives where it belongs, and the clips are made
import inspect
real, size, asked = session.share_out, session.lora.size_gb, []
session.lora.size_gb = lambda specs, experts=False: .3 * len(specs)
load, session.lora.load = session.lora.load, lambda *a: {}


def share_out(*a, **k):
    asked.append(inspect.signature(real).bind(*a, **k).arguments)
    return real(*a, **k)


session.share_out = share_out
one = {"path": "a.safetensors", "strength": 1., "skip": ()}
for loras, least in (((), None), ([one], None), ([one, {**one, "path": "b.safetensors"}], None), ((), 2), ([one], 2)):
    f = session.Session()
    with torch.inference_mode():
        made = f.run([torch.zeros(5, 5120)] * 4, root, "trunk", 896, 512, 5., [1, 2, 3, 4], ram_gb=None, ssd_gb_s=4.6, levels=steps.schedule(6), device=torch.device("cpu"), say=lines.append, loras=loras, min_bits=least)
    clean()
    got = asked.pop()
    assert len(made) == 4 and not asked and got.get("card") is None and got.get("free_ram") is None and got["loras"] == loras and got["min_bits"] == least, got
    print(f"4 clips, {len(loras)} LoRAs, min_bits {least}: groups of {[r['clips'] for r in f.reports]}")
f, session.share_out, session.lora.size_gb, session.lora.load = None, real, size, load

# the pool: 3 GB of freed blocks are given back before the next layer could take what should stay free, and not earlier
card, S.LAYERS = [0, 0], 40
real = torch.cuda.mem_get_info, torch.cuda.memory_reserved, torch.cuda.memory_allocated, torch.cuda.empty_cache
torch.cuda.mem_get_info, torch.cuda.memory_reserved, torch.cuda.memory_allocated = lambda d: (card[0], int(25e9)), lambda d: int(20e9), lambda d: int(17e9)
torch.cuda.empty_cache = lambda: card.__setitem__(1, card[1] + 1)
spare = S.Spare("cuda", 1., 30000)
for layer, free, times in ((5, 1.8e9, 0), (5, 1.7e9, 1), (0, 2.3e9, 1), (0, 2.1e9, 2), (37, 2.1e9, 3), (20, 2.1e9, 3)):
    card[0] = int(free)
    spare(layer)
    assert card[1] == spare.times == times, (layer, free, card)
assert spare.least == int(1.7e9)
torch.cuda.memory_allocated = lambda d: int(19.9e9)                   # nothing to give back
card[0] = 0
spare(5)
assert spare.times == 3
torch.cuda.mem_get_info, torch.cuda.memory_reserved, torch.cuda.memory_allocated, torch.cuda.empty_cache = real
print("the pool is emptied in time")
