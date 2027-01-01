"""Shortcuts: which steps take old results, and that they get exactly those; every other step, and a clip without the node, stays bit for bit as it was.
Without a card: the real Model.step, session, loader and plans with the stand-ins of test_together.py. python tests/test_shortcuts.py FOLDER"""
import dataclasses, os, sys, tempfile
source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_together.py")).read().split("\njobs = dict(")[0]
exec(compile(source.replace("moe=i >= 2", "moe=2 <= i < 6").replace("4096, 96, 4096", "4096, 64, 4096").replace("] * 96", "] * 64").replace("torch.rand(6, 3", "torch.rand(4, 3"), "test_together.py", "exec"))      # layers 2 to 5 have experts, 0, 1, 6 and 7 have none
from engine import against as A, estimate, resume, shortcuts as X, small as Y, when
from engine.layout import noise as seeded
session.EXPERT_LAYERS = X.EXPERT_LAYERS = MOE = range(2, 6)
OPTIONS, same = session.OPTIONS, lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b))
TRUNK = tempfile.mkstemp()[1]                                       # a real file: its size and date are part of a kept clip's name

usual_ff = M.feed_forward


def feed_forward(layer, x, sizes, split=True):
    ff, src = usual_ff(layer, x, sizes)
    return ff, src if split else None


def mix(s, last=None, nxt=None, sizes=None, first=None):
    """The four streams of every token are mixed by a matrix of its own, whose rows add up to 1, as in the model. Then the result is added to them."""
    y = s.view(-1, 4, D)
    z = y.float()
    for out, post, res in filter(None, (first, last)):
        z = torch.baddbmm(post.float()[..., None] * out.float()[:, None], res.float().view(-1, 4, 4), z)
    if last:
        y.copy_(z)
    if nxt is None:
        return None
    ask = z[:, :, :5].tanh()
    return (z[:, 0] + .5 * z[:, 1] - .3 * z[:, 2] + .2 * z[:, 3]).mul(nxt[0]).bfloat16(), ask[..., 4].bfloat16(), (ask[..., :4] * 2).softmax(-1).flatten(1).bfloat16()


M.feed_forward, M.k.mix = feed_forward, mix

# ---- which steps
people = lambda choice, n: [i + 1 for i in range(n) if i not in X.reads(choice, n)]
assert people(X.choose("balanced"), 16) == [5, 7, 9, 11, 13, 15] and people(X.choose("balanced"), 8) == [5, 7] and people(X.choose("balanced"), 4) == []          # Alisson's {4, 6, 8, 10, 12, 14}, counted from 0
assert people(X.choose("balanced", in_a_row=2), 16) == [5, 6, 8, 9, 11, 12, 14, 15] and people(X.choose("balanced", first_step=2, last_step=6), 8) == [2, 4, 6]
assert people(X.choose("fast"), 16) == [] and sorted(i + 1 for i in X.taken(X.choose("fast"), 16)) == [5, 7, 9, 11, 13] and sorted(i + 1 for i in X.taken(X.choose("turbo"), 16)) == [4, 5, 7, 8, 10, 11, 13, 14]
assert sorted(i + 1 for i in X.taken(X.choose("fast"), 8)) == [5] and sorted(i + 1 for i in X.taken(X.choose("turbo"), 8)) == [4, 5]
assert sorted(i + 1 for i in X.taken(X.choose("balanced"), 8, [4])) == [7]             # the clip grows after step 4, so step 5 has no old results
assert X.choose("off") is None and X.taken(None, 16) == set() and X.ram_gb(None, 9e9) == 0. and X.known(None, (1, 2)) is None
level = steps.schedule(8)[0]
step_at = lambda border: 1 + sum(v > border for v in level[:-1])    # the first step, from 1, that begins at this noise level or below
clip = lambda **more: N(levels=level, **more)
assert X.breaks(clip()) == [] and X.breaks(clip(stages=[(1e9, {}), (level[4], {}), (level[5], {})])) == [4, 5]       # a LoRA starts at step 5 and ends before step 6
for more, border in ((dict(until=.5), when.border(.5)), (dict(pictures_after=.3), when.border(.3)), (dict(near=[1], whole=.5), when.border(.5))):       # a continued clip loses sight of its memory, reference pictures come into sight, nearby seconds
    assert X.breaks(clip(**more)) == [step_at(border) - 1], (more, X.breaks(clip(**more)))
assert X.breaks(clip(against=N(on=lambda x: .75 <= x <= .96))) == [step_at(.96) - 1, step_at(.75 - 1e-9) - 1]                                         # a negative prompt starts and ends
assert people(X.known(X.choose("balanced"), (5, 4)), 8) == [7]

# ---- how far a clip has moved: only what it makes itself counts
some, count = X.own(N(grid=(3, 2, 2), V=12, S=20, A=4, frames={0: None}, sound=torch.tensor([[1.], [float("nan")]])))
assert some.tolist() == [*range(4, 12), 21, 22, 23] and count == 8
some, count = X.own(N(grid=(3, 2, 2), V=12, S=12, A=0, frames={}, sound=None))
assert some.tolist() == [*range(12)] and count == 12 and X.own(N(grid=(1, 2, 2), V=4, S=4, A=2, frames={0: None}, sound=None))[1] == 0
some, count = X.own(N(grid=(30, 20, 20), V=12000, S=12000, A=5, frames={}, sound=None))
assert count == len(range(0, 12000, 11)) and some[count:].tolist() == [*range(12000, 12005)]

# ---- a clip
passes, home = [], Home()


def clean():
    gc.collect()
    assert not [t.name for t in threading.enumerate() if "MAGI-2" in t.name], "threads left"


gc.collect()
gc.freeze()                                                         # every later collection is quick
real_step = M.Model.step


def step(self, clips, states, tv, *rest, **more):
    count[0] = 0
    out = real_step(self, clips, states, tv, *rest, **more)
    passes.append(self.short.whole if self.short else True)
    return out


count, settings_of = [0], lambda n, bits, **more: home._begin(**{**dict(width=64, height=48, seconds=.5, trunk=TRUNK, levels=steps.schedule(n), bits=bits or [1.] * n), **more})


def go(choice=None, n=8, text=0, seed=7, options={}, fresh=True, bits=None, seconds=.5, how=step, **more):
    if fresh:
        home.session = session.Session()
    passes.clear()
    M.Model.step = how
    work, settings = settings_of(n, bits, seconds=seconds)
    settings["options"] = {**({"shortcuts": choice} if choice != "absent" else {}), **options}
    try:
        return work.run([texts[t] for t in text] if isinstance(text, list) else texts[text], seed=seed, **settings, **more)
    finally:
        M.Model.step = real_step
        clean()


skipped = lambda: [i + 1 for i, whole in enumerate(passes) if not whole]
rows = lambda: [i + 1 for i, row in enumerate(home.session.report["rows"]) if row[0] == 0 == row[1]]
plain = go("absent")
assert same(go(None), plain) and skipped() == rows() == []
print("off: the same bits as without the node")

real_add, stored = add_head, {}


def by_hand(old, *args, **more):
    """The same clip, but every head gives in the steps `old` what it gave the last time: everything is computed and read, as without shortcuts."""
    def add(weights, src, h, *rest):
        key, found = count[0], real_add(weights, src, h, *rest)
        count[0] += 1
        if len(passes) + 1 in old:
            src[:, h] = stored[key]
        else:
            stored[key] = src[:, h].clone()
        return found
    M.experts.add_head = add
    try:
        return go(None, *args, **more)
    finally:
        M.experts.add_head = real_add


for choice, old in ((X.choose("balanced"), [5, 7]), (X.choose("balanced", 2, 7, 2), [2, 3, 5, 6])):
    got, r = go(choice), home.session.report
    assert skipped() == rows() == old, (old, skipped(), rows())
    assert len(r["rows"]) == 8 and any("Shortcuts, balanced: " in line for line in r["notes"]), r["notes"]
    print(r["notes"][-1])
    assert same(got, by_hand(old)) and not same(got, plain), old
from engine import report
report.text(r)

# a LoRA behind the experts gets its part from the kept results too
adds = lambda k: N(down=lambda x, sizes: x[:, :8] * k, up=lambda low, out, sizes: out.add_(low.mean(1, keepdim=True)))
for i in MOE:
    layers[i].lora = {"mlp.merge_linear": adds(.5)}
with_lora = go(X.choose("balanced"))
assert skipped() == [5, 7] and same(with_lora, by_hand([5, 7])) and not same(with_lora, go(X.choose("balanced"), text=1))
for i in MOE:
    layers[i].lora = {}
print("balanced: exactly these steps, and each gets the results of the last whole one")

# ---- fast and turbo
for way, old in (("fast", [5]), ("turbo", [4, 5])):
    got = go(X.choose(way, change=9.))
    assert skipped() == rows() == old and not same(got, plain), (way, skipped(), rows())
    assert same(go(X.choose(way, change=1e-9)), plain) and skipped() == [] and any("changed too much" in line for line in home.session.report["notes"])
look, passed, after, went_in, branches, checks = X.Shortcuts.look, X.Shortcuts.passed, X.Shortcuts.after, [None], [], []


def looked(self, streams):
    s = streams[0].clone()
    out = look(self, streams)
    if out:                                                         # what these layers would do if every one of their branches gave what it gave then
        z = s.view(-1, 4, D).float()
        for add, post, res in branches:
            z = torch.baddbmm(post[..., None] * add[:, None], res.view(-1, 4, 4), z)
        plain_way = s.view(-1, 4, D).float() + went_in[1]
        off, simple = ((x - z).abs().mean() / z.abs().mean() for x in (streams[0].view(-1, 4, D).float(), plain_way))
        checks.append((off.item(), simple.item()))
    else:
        went_in[:] = [s]
        branches.clear()
    return out


def passed_on(self, j, two):
    if self.crew[j].kept.open:
        branches.extend(tuple(x.float().clone() for x in branch) for branch in two)
    passed(self, j, two)


def behind(self, j, s):
    if self.crew[j].kept.open:
        went_in.append((s.float() - went_in[0].float()).view(-1, 4, D))
        assert len(branches) == 2 * len(MOE)
    after(self, j, s)


X.Shortcuts.look, X.Shortcuts.passed, X.Shortcuts.after = looked, passed_on, behind
go(X.choose("turbo", 2, 7, change=9.))
X.Shortcuts.look, X.Shortcuts.passed, X.Shortcuts.after = look, passed, after
assert len(checks) == 4 and skipped() == [2, 3, 5, 6] and all(off < .004 for off, _ in checks) and all(off < .5 * simple for off, simple in checks), (checks, skipped())
print("fast, turbo: these steps at most, and the layers do to the clip what they did in the last whole step; a clip that changes more is computed whole, bit for bit as without the node")

still = go(X.choose("fast", change=9.), seconds=0.)
assert skipped() == [5] and all(torch.isfinite(x).all() for x in still) and still[0].shape[1] == 1, (skipped(), [x.shape for x in still])
given = dict(frames={0: torch.ones(48, 1, 3, 4)}, sound=torch.ones(3, 64))
go(X.choose("fast", change=9.), **given)
assert skipped() == [5]
print("a still picture, given pictures and given sound")

# ---- a negative prompt: its tokens go through the layers behind the clip, in some of the steps
def pushed(self, layer, x, clip, mixed, usual):
    y, *rest = mixed
    usual()
    y = torch.tanh(y + x.mean(0))
    x[:clip.V] += (.1 * y.mean(0)).to(x.dtype)
    self.first = y, *rest


usual_attention, A.Against.attention = A.Against.attention, pushed
negative = dict(options={"against": (A.Choice(texts[1], texts[0], after=.001),)})
first = step_at(A.UNTIL - 1e-9)
a = go(None, **negative)
assert not same(a, plain) and 3 <= first <= 7, first                # it works in the steps before this one
for choice in (X.choose("balanced", 3, 8, 3), X.choose("turbo", 2, 8, 3, 9.)):
    got, old = go(choice, **negative), skipped()
    assert X.due(choice, first - 1, 8) and first not in old and any(s < first for s in old) and any(s > first for s in old), (choice.way, first, old)
    assert choice.way != "balanced" or same(got, by_hand(old, **negative)), old
A.Against.attention = usual_attention
print(f"a negative prompt has old results of its own, and step {first}, the one after it ends, is computed whole")

# ---- several clips at once, cfg, other samplers
session.share_out = lambda *a, **k: 2
two = go(X.choose("balanced"), text=[0, 1], seed=[7, 8], noise=[None, None])
assert skipped() == [5, 7] and same(two[0], go(X.choose("balanced"))) and same(two[1], go(X.choose("balanced"), text=1, seed=8))


def cfg(choice, twice=False, n=8):
    def drive(call):
        clip, levels = M.Clip(probe, texts[0], 64, 48, .5, 7, FPS, None), steps.schedule(n)
        x, y = clip.video.clone(), clip.audio.clone()
        for i in range(n):
            t, u = levels[0][i], levels[1][i]
            (a, b), (c, d) = call(0, x, y, t, u), call(1, x, y, t, u)
            v, w = c + 2 * (a - c), d + 2 * (b - d)
            if twice and i + 1 < n:                                 # as heun: the model runs again at the next step's level
                z = levels[0][i + 1]
                e, f = call(0, x + (z - t) * v, y, z, levels[1][i + 1]), call(1, x + (z - t) * v, y, z, levels[1][i + 1])
                v = (v + f[0] + 2 * (e[0] - f[0])) / 2
            x, y = x + (levels[0][i + 1] - t) * v, y + (levels[1][i + 1] - u) * w
        return x, y
    home.session = session.Session()
    passes.clear()
    M.Model.step = step
    each = [i for i in range(n) for _ in range(2)] if not twice else [i for k in range(n) for i in ([k] * 2 + ([k + 1] * 2 if k + 1 < n else []))]
    work, settings = settings_of(len(each), None, levels=tuple(tuple(r[i] for i in each) + (0.,) for r in steps.schedule(n)))
    settings["options"] = {"shortcuts": choice}
    try:
        return work.run([texts[0], texts[1]], seed=7, drive=drive, **settings)
    finally:
        M.Model.step = real_step
        clean()


usual, asked, enough = cfg(None), [], X.Shortcuts.enough
X.Shortcuts.enough = lambda self, need, which="": asked.append(need) or enough(self, need, which)
got = cfg(X.choose("balanced"))
X.Shortcuts.enough = enough
assert skipped() == [9, 10, 13, 14] == rows() and not same(got, usual), skipped()          # steps 5 and 7, both prompts
tokens = M.Clip(probe, texts[0], 64, 48, .5, 7, FPS, None).T
assert asked[0] == X.ram_gb(X.choose("balanced"), tokens, 2), (asked, X.ram_gb(X.choose("balanced"), tokens))       # room for two prompts, counted once
got = cfg(X.choose("turbo", change=9.))
assert skipped() == [7, 8, 9, 10], skipped()
asked, near = [0], X.Shortcuts._near
X.Shortcuts._near = lambda self, c, x: bool(asked.__setitem__(0, asked[0] + 1)) or asked[0] % 2 == 1            # every second question would say no
cfg(X.choose("turbo", change=9.))
X.Shortcuts._near = near
assert len(skipped()) % 2 == 0 and all(b == a + 1 for a, b in zip(skipped()[::2], skipped()[1::2])), skipped()
cfg(X.choose("balanced"), True)
assert skipped() and len(skipped()) % 2 == 0 and all(torch.isfinite(x).all() for x in cfg(X.choose("fast", change=9.), True))
print("two clips at once are as each alone; with cfg both prompts take the same shortcut; a sampler that asks twice per step works")

# ---- the card runs full, the user stops and goes on
rising, where = [1., *[1.8] * 7], tempfile.mkdtemp()


def at_step(n, error):
    """The model's step, but step n ends with this error."""
    seen = [0]

    def one(self, *a, **k):
        seen[0] += 1
        if seen[0] == n:
            raise error
        return step(self, *a, **k)
    return one


def stopped(choice, n):
    try:
        go(choice, options=dict(resume=where), bits=rising, how=at_step(n, KeyboardInterrupt()))
        raise AssertionError("not stopped")
    except KeyboardInterrupt:
        assert os.listdir(where), n


whole = go(X.choose("balanced"), bits=rising)
for full in (5, 6):                                                 # in a step with old results, and in the one after it
    assert same(go(X.choose("balanced"), bits=rising, how=at_step(full, torch.cuda.OutOfMemoryError("made up"))), whole), full
real_breaks = X.breaks
for way, some, stops in (("balanced", [], (4, 5, 6, 7, 8)), ("balanced", [4, 6], (4, 5, 6, 7, 8)), ("turbo", [], (4, 6))):      # some: a LoRA starts or ends before these steps, from 0
    choice, X.breaks = X.choose(way, change=9.), lambda clip: some
    whole, old = go(choice, options=dict(resume=where), bits=rising), skipped()
    assert not os.listdir(where) and not {i + 1 for i in some} & set(old)
    for at in stops:
        stopped(choice, at)
        got = go(choice, options=dict(resume=where), bits=rising)
        assert not os.listdir(where) and len(home.session.report["rows"]) == 8 and any(line.startswith("Going on after step ") for line in home.session.report["notes"]), home.session.report["notes"]
        assert len(passes) in (9 - at, 10 - at) and (way != "balanced" or same(got, whole)), (way, some, at, len(passes))        # a step with old results needs the one before it again
X.breaks = real_breaks
stopped(X.choose("balanced"), 7)
less = X.Shortcuts.enough
X.Shortcuts.enough = lambda self, *a: False                         # the RAM was enough for the first try and is not now: the plan gets the steps that it left out
assert all(torch.isfinite(x).all() for x in go(X.choose("balanced"), options=dict(resume=where), bits=rising)) and skipped() == [] and not os.listdir(where)
X.Shortcuts.enough = less
print("the card runs full, or the user stops and goes on: balanced gives the same clip, also where a LoRA starts or ends")

# ---- the size changes
M.Model.leave, M.Model.back = lambda self: None, lambda self, *more: None
t, a = session.lengths(.5, FPS)


def tiny():
    return Y.for_clips([Y.Choice(4, .67, None, enlarge=lambda x, h, w: torch.nn.functional.interpolate(x, size=(h, w)))], seeded((48, t, 3, 4), 7, "base_video", cpu)[None], None, steps.schedule(8), [seeded((a, 64), 7, "base_audio", cpu)], {}, (7., 3.), cpu)


grown = go(None, small=tiny(), bits=rising)
assert same(go(X.choose("balanced", 8, 7), small=tiny(), bits=rising), grown) and skipped() == []
go(X.choose("balanced"), small=tiny(), bits=rising)
assert skipped() == rows() == [7], (skipped(), rows())              # step 5 is the first at the new size
go(X.choose("balanced", 2), small=tiny())
assert skipped() == [2, 4, 6], skipped()
go(X.choose("turbo", 2, 7, change=9.), small=tiny())
assert skipped() == [2, 3, 6, 7], skipped()
print("Small Steps: a change of size begins without old results")

# ---- too little RAM, and the plan
free = S.free_ram_gb


def poor(self, *more):
    S.free_ram_gb = lambda *a: 1.
    try:
        return less(self, *more)
    finally:
        S.free_ram_gb = free


X.Shortcuts.enough = poor
for way in ("balanced", "fast"):
    assert same(go(X.choose(way, change=9.)), plain) and skipped() == [] and any("GB of RAM and 1.0 GB are free" in line for line in home.session.report["notes"]), (way, skipped(), home.session.report["notes"])
X.Shortcuts.enough = less
clip = dict(width=896, height=512, seconds=5., steps=16)
tokens, X.EXPERT_LAYERS = estimate.read_clip(clip).tokens, range(2, 38)
assert 0 < X.ram_gb(X.choose("fast"), tokens) < X.ram_gb(X.choose("balanced"), tokens)
os.remove(TRUNK)
print("too little RAM: every step is computed, and the report says so")
