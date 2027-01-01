"""Going on after a stop: a run that ends early and is started again by a new session gives the same clip, bit for bit, as one in one go. Without a card.
python tests/test_resume.py FOLDER (as for test_session.py)"""
import os, sys, tempfile, time, shutil
source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_session.py")).read().split("\na = session.Session()")[0]
exec(compile(source, "test_session.py", "exec"))                    # the made-up card and weights
from types import SimpleNamespace
from engine import cancel as C, resume, small as X
from engine.layout import lengths, noise
from engine.mamad import SETTLED

where, W, H, SECONDS = tempfile.mkdtemp(), 256, 128, 2.
count, stop, crash, steps_seen = [0], [None], [None], []


class Patient(L.Plan):
    """With 2 layers instead of 40, the reader could overtake the card. This one waits for what the step before used, so that two runs are alike."""
    def begin(self, r):
        self.now = r
        super().begin(r)

    def layer(self, i):
        while (self.now or self.follows) and i not in self.coming and not self.cancelled: time.sleep(.0002)
        super().layer(i)


acts = {}                                                            # step: what happens in it


class Lively(Model):
    """Its answer depends on the clip, the text, the bits that every expert got and the strength of the LoRA, so nothing can go wrong unseen."""
    def __init__(self, file, device, check, trunk, loras=None):
        super().__init__(file, device, check, trunk, loras)
        self.parts = None

    def leave(self): pass
    def back(self, *more): pass

    def step(self, clips, states, tv, ta, plan, loader, tick):
        count[0] += 1
        acts.get(count[0], int)()
        if count[0] == stop[0]:
            raise KeyboardInterrupt
        if count[0] == crash[0]:                                     # the file as a crash would leave it
            while a.keeper.thread: time.sleep(.001)
            shutil.copy(a.keeper.path, a.keeper.path + ".crash")
        total, levels = 0., []
        for i in (2, 3):
            for h in range(16):
                levels.append(loader.get((i, h))["level"].flatten().double())
                loader.release()
            for c in clips:                                          # as Mamad-Attn 0.6: directions that go on from step to step until they are settled
                now = c.sparse.kept.setdefault(i, SimpleNamespace(uq=torch.ones(64, 128, 16), sorted_at=1.))
                if now.sorted_at >= SETTLED:
                    now.uq = (now.uq * 1.7 + total + i + float(tv.max() if torch.is_tensor(tv) else tv)).sin()
                    now.uk, now.look, now.R = now.uq[:8] * 2, now.uq[:8] * 3, torch.nn.functional.pad((now.uq.transpose(1, 2) * 127).to(torch.int8), (0, 0, 0, 112))
                    now.sorted_at -= .015
                total += float(now.R.double().sum() + now.look.double().sum()) / 1e3
            total += float((torch.stack(levels[-16:]) * torch.arange(1, 4097).reshape(16, 256)).sum()) / 1e8
            seed = int(sum(float(v.double().abs().sum() + s.double().abs().sum()) for v, s in states) * 1e3) % 2 ** 31
            plan.saw(i - 2, torch.rand(16, 3, 256, generator=torch.Generator().manual_seed(seed + i)) ** 8)
            tick()
        steps_seen.append((round(torch.stack(levels).mean().item(), 4), total))
        return [((v * .5 + total).sin() + c.text.sum(), (s * .5 - total).cos()) for c, (v, s) in zip(clips, states)]


def clip(model, text, w, h, s, seed, fps, start, refs, frames, sound):
    (t, n), grid = lengths(s, fps), None
    grid = t, h // 16, w // 16
    v, u = start or (noise((48, *grid), seed, "base_video", "cpu"), noise((n, 64), seed, "base_audio", "cpu"))
    return type("Clip", (), dict(T=grid[0] * grid[1] * grid[2] + n, V=grid[0] * grid[1] * grid[2], video=v.clone(), audio=u.clone(), grid=grid, frames=frames, sound=sound, text=text, sparse=SimpleNamespace(kept={}, notes=[])))()


session.Model, session.Clip = Lively, clip
session.make_plan = lambda index, budget, least=None: Patient([1., 2., 4.], torch.tensor([[.28] * 32, [.115] * 32, [.04] * 32]), torch.ones(2, 3), budget, least=least)


def go(s, at=None, crash_at=None, text=1., seed=1, n=6, **k):
    count[0], stop[0], crash[0] = 0, at, crash_at
    steps_seen.clear(); lines.clear()
    several = isinstance(seed, list)
    texts = [torch.full((5, 5120), text + i) for i in range(len(seed))] if several else torch.full((5, 5120), text)
    first = []
    with torch.inference_mode():
        try:
            return s.run(texts, root, k.pop("trunk", None), k.pop("w", W), H, SECONDS, seed, **{**dict(ram_gb=.06, levels=steps.schedule(n), options=dict(resume=where), progress=lambda d, t, c: first.append((d, t))), **k}, device=torch.device("cpu"), say=lines.append)
        except KeyboardInterrupt:
            return None
        finally:
            stopped[:] = first[:1]
            clean()


stopped, files = [], lambda: sorted(os.listdir(where))
trunk_file = type("File", (), {"at": {f"block.layers.{i}.x": ("I8", (int(n),), 0, int(n)) for i, n in enumerate(sizes)}})
S.check_trunk = lambda p: trunk_file
same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b))

a = session.Session()
whole = go(a); bits = list(steps_seen)
assert len(bits) == 6 and len({b[1] for b in bits}) > 3 and not files(), (bits, files())
assert same(whole, go(a, options=dict(resume=False)))
for k in range(2, 7):                                                # stopped while step k is computed
    assert go(a, k) is None and len(files()) == 1, files()
    a.close(); a = session.Session()
    v = go(a)
    assert count[0] == 7 - k and same(v, whole) and not files() and steps_seen == bits[k - 1:], (k, count, steps_seen, bits, files())
    assert f"Going on after step {k - 1} of 6." in lines and stopped[0] == (2 * (k - 1), 12) and len(a.report["rows"]) == 6 and a.report["load_seconds"] >= 0, (lines, stopped, a.report)
print("stopped in steps 2 to 6 and started again in a new session: the same clip, with the same bits for every expert")
uni = go(a, solver="uni_pc"); assert not same(uni, whole) and not files()
for k in range(2, 7):
    assert go(a, k, solver="uni_pc") is None and len(files()) == 1, files()
    a.close(); a = session.Session()
    assert same(go(a, solver="uni_pc"), uni) and count[0] == 7 - k and not files(), (k, count, files())
assert go(a, 3) is None and go(a, 2, solver="uni_pc") is None and count[0] == 2 and len(files()) == 2, (count, files())
assert same(go(a), whole) and same(go(a, solver="uni_pc"), uni) and not files()
print("the same with uni_pc, which goes on with the model's last ideas. Its steps and those of euler are never mixed up")
learning, session.make_plan = session.make_plan, lambda index, budget, least=None: L.Plan([1.5], torch.tensor([[.2] * 32]), torch.ones(2, 3), budget, least=least)
one_size = go(a, seed=4); assert count[0] == 6 and not files()
for k in (2, 3, 6):
    assert go(a, k, seed=4) is None and len(files()) == 1, files()
    a.close(); a = session.Session()
    assert same(go(a, seed=4), one_size) and count[0] == 7 - k and not files(), (k, count, files())
session.make_plan = learning
print("the same with weights of one size, where nothing is learned from step to step")
assert go(a, 1) is None and not files() and same(go(a), whole)
assert go(a, 3) is None and go(a, 3) is None and count[0] == 3 and same(go(a), whole) and count[0] == 2
print("stopped twice")
go(a, crash_at=5); os.rename(os.path.join(where, *files()), os.path.join(where, files()[0][:-6])); a.close(); a = session.Session()
assert same(go(a), whole) and count[0] == 2
print("after a crash")

lora = os.path.join(where, "made_up.txt"); open(lora, "w").write("x")
session.lora.stages, session.lora.size_gb = lambda *k: [(None, None)], lambda *k: 0.
session.when.timed, session.when.lines = lambda stages, levels: stages, lambda *k: []
one = dict(path=lora, strength=.8, skip=(0, 1))
usual = dict(loras=[one])
kept = lambda: [f for f in files() if f.startswith("clip_")]
assert go(a, 4, **usual) is None and len(kept()) == 1
for name, other in dict(seed=dict(seed=2), prompt=dict(text=2.), strength=dict(loras=[dict(one, strength=.7)]), layers=dict(loras=[dict(one, skip=(0,))]), part=dict(loras=[dict(one, noise=(1., .9))]), one_set=dict(loras=[dict(one, set="a.", prefixes=("a.",), set_name="a")]), no_lora=dict(loras=[]), size=dict(w=W + 16), steps=dict(n=7),
                        bits=dict(bits=[2.] * 6), quality=dict(quality="best"), sound=dict(sound=torch.ones(3, 64)), frame=dict(frames={0: torch.ones(48, 1, H // 16, W // 16)}),
                        references=dict(refs=SimpleNamespace(audios=[torch.ones(9, 64)], images=[], videos=[], audio_parents=[-1], audio_normalized=True))).items():
    before = kept()
    assert go(a, 2, **{**usual, **other}) is None and count[0] == 2 and len(kept()) == 2 and not any("Going on" in l for l in lines), (name, count, kept(), lines)
    os.remove(os.path.join(where, *(set(kept()) - set(before))))
assert go(a, **usual, ram_gb=.04) and count[0] == 3 and not kept(), count
print("another seed, prompt, LoRA, size, or anything else that shapes the clip starts from the beginning; another ram_gb goes on")

turns = dict(loras=[dict(one, noise=(1., .8), set="a.", prefixes=("a.", "b."), set_name="a"), dict(one, noise=(.8, 0.), set="b.", prefixes=("a.", "b."), set_name="b")])
assert go(a, 5, **turns) is None and go(a, 2, **{"loras": [dict(x, noise=(x["noise"][0] and 1., x["noise"][1])) for x in turns["loras"]]}) is None and len(kept()) == 2
assert go(a, **turns) and count[0] == 2 and any("Going on" in l for l in lines); os.remove(os.path.join(where, *kept()))
print("two sets of a LoRA file: goes on with the same ones, not with others")

go(a, 4); path = os.path.join(where, *kept())
found, _ = resume.Keeper(path).find(SimpleNamespace(budget=[0.] * 6, least=[1] * 6, together=1), lambda i, j: SimpleNamespace(scores={}, seen={}))
for x in (*found.states[0], found.plan.scores[3], found.plan.seen[2][0][0]):
    assert x.untyped_storage().nbytes() <= 2 * x.numel() * x.element_size(), "still mapped from the file"
data = open(path, "rb").read()
for bad in (data[:len(data) // 2], data[:-5], b"", data[:-9000] + bytes([data[-9000] ^ 1]) + data[-8999:]):
    open(path, "wb").write(bad)
    assert same(go(a), whole) and count[0] == 6 and not kept(), (len(bad), count)
print("a damaged file is ignored")

go(a, 4)
for i in range(3):
    open(os.path.join(where, f"clip_{i}.safetensors"), "wb").write(bytes(1000)); os.utime(os.path.join(where, f"clip_{i}.safetensors"), (time.time() - (8 if i == 0 else 2 - i) * 86400,) * 2)
resume.clean(where); assert len(kept()) == 3 and "clip_0.safetensors" not in kept()
resume.MOST, most = os.path.getsize(path) + 1500, resume.MOST
resume.clean(where, path); assert len(kept()) == 2 and "clip_1.safetensors" not in kept() and os.path.exists(path) and os.path.exists(lora)
resume.MOST = most; go(a)
os.remove(os.path.join(where, "clip_2.safetensors")); assert not kept()
print("old and too many files are removed, nothing else")

room, real_usage, usage = [10e9], shutil.disk_usage, type(shutil.disk_usage(where))
shutil.disk_usage = lambda p: usage(int(1e12), 0, int(room[0] - sum(os.path.getsize(os.path.join(where, name)) for name in kept())))         # like a disk: a removed file makes room, however many steps are written
for i in range(2):
    open(os.path.join(where, f"clip_{i}.safetensors"), "wb").write(bytes(20_000_000)); os.utime(os.path.join(where, f"clip_{i}.safetensors"), (time.time() - 90 + i,) * 2)
room[0] = 1e9 + 39e6                                                                                 # 1 MB too little beside both
assert go(a, 4) is None and len(kept()) == 2 and "clip_0.safetensors" not in kept(), kept()          # the oldest clip gives way to this one
assert same(go(a), whole) and count[0] == 3 and kept() == ["clip_1.safetensors"]
room[0] = 1e8
assert same(go(a), whole) and count[0] == 6 and kept() == ["clip_1.safetensors"]                     # too full: nothing is lost, and the clip is made


def more_room():
    while a.keeper.thread: time.sleep(.001)
    room[0] = 10e9


acts[4] = more_room
assert go(a, 6) is None and len(kept()) == 2; acts.clear()
assert same(go(a), whole) and count[0] == 1, count                                                   # kept again as soon as there is room
os.remove(os.path.join(where, "clip_1.safetensors")); shutil.disk_usage = real_usage
print("a full disk: older clips give way, the clip goes on, and later steps are kept when there is room again")

seeds = [1, 2, 3]
for together in (3, 1):
    session.share_out = lambda *k, **more: together
    several = go(a, seed=seeds)
    for k in range(2, count[0] + 1):
        assert go(a, k, seed=seeds) is None
        a.close(); a = session.Session()
        v = go(a, seed=seeds)
        assert all(same(x, y) for x, y in zip(v, several)) and len(v) == 3 and not kept(), (together, k)
        assert count[0] == (6 if together == 3 else 18) - k + 1, (together, k, count)
print("three clips in one run, at once and one after the other")

for sizes_ in ((.5,), (.5, .75)):
    def tiny():
        t, n = lengths(SECONDS, 12.5)
        choices = [X.Choice(2 * i + 2, s, None, enlarge=lambda x, h, w: torch.nn.functional.interpolate(x, size=(h, w)) * 1.1) for i, s in enumerate(sizes_)]
        return X.for_clips(choices, noise((48, t, H // 16, W // 16), 1, "base_video", "cpu")[None], None, steps.schedule(6), [noise((n, 64), 1, "base_audio", "cpu")], {}, (7., 3.), torch.device("cpu"))
    full_run = go(a, small=tiny(), fps=12.5)
    assert not same(full_run, go(a, fps=12.5))
    for k in range(2, 7):
        assert go(a, k, small=tiny(), fps=12.5) is None
        a.close(); a = session.Session()
        v = go(a, small=tiny(), fps=12.5)
        assert same(v, full_run) and count[0] == 7 - k and not kept(), (sizes_, k, count)
one, key = tiny(), lambda x: resume.key(None, None, [], x)
plain = key(one); one.detail = .3; assert key(one) != plain; one.detail = 0.; assert key(one) == plain       # another `detail` starts from the beginning
assert not one.light; one.light = 1.; assert key(one) != plain; one.light = 0.; assert key(one) == plain
print("with one and two small sizes, stopped before and after each change")

def drive(call):
    x = torch.ones(48, 2, 4, 4), torch.ones(5, 64)
    for i in range(3):
        x = call(0, *x, .5, .4)
    return x
with torch.inference_mode():
    a.run([torch.zeros(5, 5120)], root, None, W, H, SECONDS, 1, ram_gb=.06, levels=steps.schedule(3), drive=drive, options=dict(resume=where), device=torch.device("cpu"), say=lines.append)
assert not kept()
print("another sampler leads: nothing is kept")
class Levels(tuple): pass
rows = Levels(steps.schedule(6)); rows.rows = ((1., 2.),)
name = lambda levels: resume.key([root], None, [], None, levels=levels)
assert name(steps.schedule(6)) == name(Levels(steps.schedule(6))) != name(rows)
keeper = resume.Keeper(os.path.join(where, "clip_more.safetensors"))
c, more = SimpleNamespace(budget=[2.] * 6, least=[1] * 6, together=2), [[torch.randn(3, i + 1) for i in range(5)], [torch.randn(2) for _ in range(3)]]
keeper.keep(c, SimpleNamespace(step=2, plan_step=0, plan=SimpleNamespace(start=torch.ones(2)), states=more, clock=[(0., 0.)] * 3, earlier=([], [], 0.)), [])
keeper.close(False); back, _ = keeper.find(c, lambda i, j: SimpleNamespace())
assert [len(s) for s in back.states] == [5, 3] and all(torch.equal(x, y) for s, t in zip(back.states, more) for x, y in zip(s, t)); keeper.close(True)
print("a sampler with rows of its own is another clip, and everything it carries from step to step is kept")
session.share_out = lambda *k, **more: 3                             # all three at once, so that clip 2 has begun when it is stopped
three = [1, 2, 3]
every = go(a, seed=three); assert len(every) == 3 and not kept()
with C.ClipCancel(3) as ctl:
    acts[2] = lambda: ctl.request(1)
    assert go(a, 4, seed=three) is None and ctl.cancelled and len(kept()) == 1
acts.clear(); a.close(); a = session.Session()
back = go(a, seed=three); assert len(back) == 3 and all(same(x, y) for x, y in zip(back, every)) and any("Going on" in l for l in lines) and not kept(), lines
with C.ClipCancel(3) as ctl:
    acts[2] = lambda: ctl.request(1)
    back = go(a, seed=three); acts.clear()
assert len(back) == 2 and a.numbers == [0, 2] and not kept() and any("clips 1 and 3" in l for l in lines), lines
print("one of three clips stopped, then the run: started again, all three come out as in one go")
# what went wrong
def fail(kind, text=""):
    def act(): raise kind(text)
    return act
class InterruptProcessingException(Exception): pass
for kind, stays in ((FloatingPointError, 0), (KeyError, 0), (OSError, 1), (InterruptProcessingException, 1), (S.SetupError, 1)):
    assert go(a, 4) is None and len(kept()) == 1
    acts[1] = fail(kind)
    try: go(a); raise SystemExit("no error")
    except kind: pass
    acts.clear(); assert len(kept()) == stays, (kind, kept())
    assert same(go(a), whole) and count[0] == (3 if stays else 6) and not kept(), (kind, count)
acts[3] = fail(FloatingPointError)                                   # not in the first step after going on: the steps before were good
assert go(a, 2) is None
try: go(a)
except FloatingPointError: pass
acts.clear(); assert len(kept()) == 1 and same(go(a), whole)
session.share_out = lambda *k, **more: 1
def fails_at(n):
    acts[n] = fail(FloatingPointError)
    try: go(a, seed=seeds); raise SystemExit("no error")
    except FloatingPointError: acts.clear()
assert go(a, 16, seed=seeds) is None                                 # in step 4 of the last clip
fails_at(1); v = go(a, seed=seeds)
assert count[0] == 6 and len(v) == 3 and all(same(x, y) for x, y in zip(v, several)) and not kept(), count      # the two finished clips stay
assert go(a, 4, seed=seeds) is None
fails_at(7); v = go(a, seed=seeds)                                   # the first clip went on after step 3 and is finished; the second fails after its own step 3
assert count[0] == 9 and all(same(x, y) for x, y in zip(v, several)) and not kept(), count
session.share_out = lambda *k, **more: 3
print("a clip that can't go on from its kept steps starts from the beginning the next time, finished clips of the run stay")
a.failed = OSError("of the run before"); a.prepare(root, None, W, H, SECONDS, .06, levels=steps.schedule(6), device=torch.device("cpu"), ahead=False); assert a.failed is None
again = tiny(); first = again.chain()[0]; begin = first.begin
def full_once(*k):
    first.begin = begin; raise torch.cuda.OutOfMemoryError("full")
first.begin = full_once; acts[7] = lambda: time.sleep(.4)
ended = go(a, small=again, fps=12.5); acts.clear()
assert count[0] == 7 and same(ended, full_run) and abs(sum(r[2] for r in a.report["rows"]) - 6 * a.report["step_seconds"]) < .1, (count, a.report["rows"], a.report["step_seconds"])
print("the card ran full between two sizes: the times of the steps stay right")
real, moves = os.replace, []
def held(x, y):
    moves.append(x)
    if len(moves) < 3: raise PermissionError(13, "held")
    real(x, y)
resume.time, resume.os.replace = SimpleNamespace(sleep=lambda s: None, time=time.time), held
open(os.path.join(where, "x"), "w").close(); resume._replace(os.path.join(where, "x"), os.path.join(where, "y")); os.replace = real; resume.time = time
assert len(moves) == 3 and os.path.exists(os.path.join(where, "y"))
resume.key, real = lambda **k: 1 / 0, resume.key
assert same(go(a), whole)
resume.key = real
a.close(); shutil.rmtree(where)
print("all fine")
