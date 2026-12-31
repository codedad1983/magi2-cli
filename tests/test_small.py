"""The first steps at a smaller size: the same clip as two parts made by hand, also after the card ran out of memory, when another sampler leads, and with other generations beside it. Without a card.
python tests/test_small.py FOLDER"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

# ---- the time
from engine import estimate as E
pc = dict(card="RTX 5090", card_free_gb=30, ram_free_gb=110, ssd_gb_s=11.)
ask = lambda **k: E.estimate({"clip": dict(dict(width=1280, height=720, seconds=5., steps=8, quality="balanced"), **k), "pc": pc})
part = lambda r, key: next((p["s"] for p in r["parts"] if p["key"] == key), 0)
plain, six, all_, none = ask(), ask(small_steps=6), ask(small_steps=99), ask(small_steps=6, small_scale=1.)
assert part(plain, "steps") > part(six, "steps") > part(all_, "steps") and part(six, "change") > 0 and not part(plain, "change") and none["total_s"] == plain["total_s"]
assert "at 960 × 544, " in six["sentence"] and "at 1280 × 720." in six["sentence"] and not six["exact"] and six["low_s"] < six["total_s"] < six["high_s"], six
direct = E.estimate({"clip": dict(width=1280, height=720, seconds=5., steps=8, quality="balanced", small=[(6, .75, True)]), "pc": pc})
assert part(direct, "change") < part(six, "change") / 2 and part(direct, "steps") == part(six, "steps"), direct["parts"]                    # a network enlarges the latents
several = E.estimate({"clip": dict(width=1280, height=720, seconds=5., steps=8), "generations": [dict(small_steps=6), dict()], "pc": pc})
assert several["fits"] and part(several, "change") > 0
print("time estimate, 5 s at 1280 x 720, 8 steps:", plain["total_s"], "s; 6 of them small:", six["total_s"], "s. Steps", part(plain, "steps"), "and", part(six, "steps"), "s, change", part(six, "change"), "s")

# ---- the clip
code = open(os.path.join(HERE, "test_together.py"), encoding="utf-8").read().split("\ntruth =")[0]                  # its stand-ins
exec(compile(code.replace("os.path.abspath(__file__)", repr(os.path.join(HERE, "test_together.py"))), "test_together.py", "exec"))
from engine import small as X, sparse
from engine.layout import noise as seeded, lengths

# ---- the arithmetic
assert X.size_for(1280, 720, .75) == (960, 544) and X.size_for(1280, 720, .5) == (640, 368)
for w, h in ((1280, 720), (720, 1280), (896, 512), (640, 368), (1920, 1088), (64, 48)):
    for scale in (.1, .333, .5, .6, .75, .9, 1.):
        a, b = X.size_for(w, h, scale)
        assert a % 16 == b % 16 == 0 and 16 <= a <= w and 16 <= b <= h and int(b * w / a + 1e-6) >= h, (w, h, scale, a, b)
for w, h, scale in ((992, 560, .75), (752, 416, .75), (2016, 1136, .75), (2352, 1568, .45), (1280, 720, .75)):         # ratios such as 62 / 47 once lost a column
    a, b = X.size_for(w, h, scale)
    small = torch.zeros(48, 1, b // 16, a // 16)
    assert X.by_latents(cpu)(small, h // 16, w // 16).shape[-2:] == (h // 16, w // 16) and int(a * X.factor(small, h // 16, w // 16)) == w and int(b * X.factor(small, h // 16, w // 16)) >= h, (w, h, scale)
large = steps.schedule(8, 7.)
assert X.small_levels(large[0], .75) == steps.schedule(8, 5.25)[0]
other = [1., .8, .33, 0.]
assert all(abs(b / (1 / .75 - (1 / .75 - 1) * b) - a) < 1e-12 for a, b in zip(X.small_levels(other, .75), other))
n = rand(48, 5, 45, 80)
s = X.part_noise(n, 34, 60)
assert s.shape == (48, 5, 34, 60) and abs(s.std() - 1) < .01 and abs((s[..., 1:] * s[..., :-1]).mean()) < .01 and torch.allclose(X.part_noise(n, 45, 80), n, atol=1e-5)

# ---- a clip in two sizes
K, N_, W, H, SEC = 2, 5, 96, 64, 1.
t, a = lengths(SEC, FPS)
bigger = lambda clean, h, w: torch.nn.functional.interpolate(clean, size=(h, w), mode="nearest") * .9
levels, changes = steps.schedule(N_), []


def small_for(seed, steps_=K, scale=.66, frames={}, sound=None, before=()):
    whole = seeded((48, t, H // 16, W // 16), seed, "base_video", cpu)
    keep = X.shrink
    X.shrink = lambda vae, x, h, w, still, check: torch.nn.functional.interpolate(x, size=(h, w))
    try:
        return X.for_clips([*before, X.Choice(steps_, scale, None, bigger)], whole[None], None, levels, [seeded((a, 64), seed, "base_audio", cpu)], frames, (7., 3.), cpu)
    finally:
        X.shrink = keep


def by_hand(text, bits, seed, frames={}, sound=None, solver="euler", **more):
    """Every size on its own, each with a loader run and a plan of its own."""
    small, whole = small_for(seed, frames=frames, **more), seeded((48, t, H // 16, W // 16), seed, "base_video", cpu)
    loader, model = L.Loader(index, .04, cpu, ring_gb=0.), Model(None, cpu, None, None)
    with torch.no_grad():
        def part(clip, levels, a, b, begin=None, score=None):
            plan, clean = session.make_plan(index, bits[a:b]), []
            if score is not None:
                plan.score = score.clone()
            loader.start(plan, b - a, .02)
            view = N(get=lambda key: loader.get(key), release=loader.release)
            x = steps.sample(model, view, plan, [clip], tuple(l[a:b + 1] for l in levels), after=lambda i, d: clean.append(d[0].clone()), begin=begin and (0, [begin]), solver=solver)[0]
            for i in list(plan.coming):
                plan.learn(i)
            loader.stop()
            return x, clean[-1], plan.score.clone()
        at, begin, score, chain = 0, None, None, small.chain()
        for one, after in zip(chain, [*chain[1:], None]):
            clip = M.Clip(model, texts[text], one.width, one.height, SEC, seed, FPS, frames=one.frames, sound=sound)
            clip.video = X.part_noise(whole, *one.grid[1:])
            x, clean, score = part(clip, (one.levels, levels[1]), at, one.steps, begin, score)
            at, b = one.steps, (after.levels if after else levels[0])[one.steps]
            large = torch.nn.functional.interpolate(clean.transpose(0, 1), scale_factor=after.width / one.width, mode="bicubic")[..., :after.grid[1], :after.grid[2]].transpose(0, 1) if after else bigger(clean, H // 16, W // 16)
            begin = [(1 - b) * large + b * (X.part_noise(whole, *after.grid[1:]) if after else whole), x[1]]
        out, _, _ = part(M.Clip(model, texts[text], W, H, SEC, seed, FPS, frames=frames, sound=sound), levels, at, N_, begin, score)
    loader.close()
    return out


def fresh(self, file, device, check, trunk, loras=None):             # Model.back() loads everything again
    self.__dict__.update({k: v for k, v in Model(None, cpu, None, None).__dict__.items() if k not in ("parts", "look", "sets")})
    changes.append("back")


M.Model.__init__, M.Model.loras = fresh, {}


def in_session(text, bits, seed, frames={}, sound=None, home=None, solver="euler", **more):
    work, settings = home._begin(width=W, height=H, seconds=SEC, levels=levels, bits=bits)
    return work.run(texts[text], seed=seed, frames=frames, sound=sound, small=small_for(seed, frames=frames, **more), solver=solver, **settings)


def led(text, bits, seed, home):
    """The same steps by a sampler that leads."""
    small, whole = small_for(seed), seeded((48, t, H // 16, W // 16), seed, "base_video", cpu)
    small.states = None
    work, settings = home._begin(width=W, height=H, seconds=SEC, levels=levels, bits=bits)

    def drive(call):
        x, y = X.part_noise(whole, *small.grid[1:]), seeded((a, 64), seed, "base_audio", cpu)
        for i in range(N_):
            now = small.levels if i < K else levels[0]
            if i == K:
                x = call.change(lambda: (1 - now[i]) * small.finish(d) + now[i] * whole)
            v, w = call(0, x, y, now[i], levels[1][i])
            d, e = x - now[i] * v, y - levels[1][i] * w
            r, q = now[i + 1] / now[i], levels[1][i + 1] / levels[1][i]
            x, y = x * r + d * (1 - r), y * q + e * (1 - q)
        return x, y
    return work.run([texts[text]], seed=seed, drive=drive, small=small, **settings)


bits, frames, sound = B(1.8, N_), {0: torch.ones(48, 1, H // 16, W // 16), -1: -torch.ones(48, 1, H // 16, W // 16)}, torch.ones(3, 64)
frames_ = {0: frames[0], t - 1: frames[-1]}
want, given = by_hand(1, bits, 9), by_hand(1, bits, 9, frames_, sound)
same = lambda x, y: all(torch.equal(p, q) for p, q in zip(x, y))
assert want[0].shape == (48, t, H // 16, W // 16) and not same(want, given)
three = dict(steps_=3, before=(X.Choice(1, .34, None),))                # a second node in front: step 1 smaller still
want3, given3 = by_hand(1, bits, 9, **three), by_hand(1, bits, 9, frames_, sound, **three)
uni, uni3 = by_hand(1, bits, 9, solver="uni_pc"), by_hand(1, bits, 9, frames_, sound, solver="uni_pc", **three)
assert not same(uni, want) and not same(uni3, given3)
assert not same(want, want3) and [(x.steps, x.width, x.height) for x in small_for(9, **three).chain()] == [(1, 32, 32), (3, 64, 48)]
told = lambda choices, n=5: [(c.steps, k) for c, k in X.choose(choices, (1, 48, 5, 45, 80), torch.ones(1), [1 - i / n for i in range(n + 1)])]
C = lambda k, scale: X.Choice(k, scale, None)
assert told([C(3, .75), C(1, .5)]) == [(1, 1), (3, 3)] and told([C(1, .75), C(3, .5)]) == [(1, 1)] and told([C(2, .5), C(2, .75)]) == [(2, 2)] and told([C(3, .5), C(9, .75)]) == [(3, 3), (9, 4)]
assert told([C(1, .5), C(3, .5)]) == [(3, 3)] and told([C(3, 1.)]) == told([]) == told(None) == told([C(0, .5)]) == [] and told([C(4, .5), C(9, .75)]) == [(4, 4)]
home = Home()
home.session = session.Session()
real, asked, notes = M.Model.step, [0, ()], S.told()


def step(self, *args):
    asked[0] += 1
    if asked[0] in asked[1]:
        raise torch.cuda.OutOfMemoryError("made up")
    return real(self, *args)


from engine import report
M.Model.step = step
for spare_ in (int(32e9), int(2e9)):                                   # the model stays on the card, or leaves it
    torch.cuda.mem_get_info = lambda d, spare_=spare_: (spare_, int(34e9))
    for full in ((), (2,), (3,), (4,), (2, 4, 5)):                   # passes in which the card is full
        changes.clear()
        asked[:] = 0, full
        got = in_session(1, bits, 9, home=home)
        r = home.session.report
        assert same(got, want), (spare_, full)
        assert not got[0].is_inference() and len(r["rows"]) == N_ and all(x[2] >= 0 for x in r["rows"]) and bool(changes) == (spare_ < 3e9) and r["small"][0]["stayed"] == (spare_ > 3e9), (spare_, full, changes, r)
        tiny, = r["small"]
        assert tiny["steps"] == K and (tiny["width"], tiny["height"]) == (64, 48) and tiny["tokens"] < r["tokens"]
        text = report.text(r)
        assert "Small steps: 1 to 2 at 64 x 48" in text and "Change to 96 x 64" in text and "Steps 3 to 5" in text and "64 x 48 in steps 1 to 2, then 96 x 64, " in text, text
    for full in ((), (1,), (2,), (3,), (4,), (2, 4, 5)):
        asked[:] = 0, full
        assert same(in_session(1, bits, 9, home=home, **three), want3), ("three sizes", spare_, full)
        r = home.session.report
        asked[:] = 0, full
        assert same(in_session(1, bits, 9, frames_, sound, home=home, solver="uni_pc", **three), uni3), ("uni_pc", spare_, full)
        text = report.text(r)
        assert [(x["steps"], x["width"], x["height"]) for x in r["small"]] == [(1, 32, 32), (3, 64, 48)] and "32 x 32 in step 1, 64 x 48 in steps 2 to 3, then 96 x 64, " in text, text
        assert "Small steps: 1 at 32 x 32" in text and "Change to 64 x 48" in text and "Steps 4 to 5" in text, text
    asked[1] = ()
    assert same(in_session(1, bits, 9, frames_, sound, home=home, **three), given3)
    assert same(in_session(1, bits, 9, frames_, sound, home=home), given)
    assert same(led(1, bits, 9, home), want), "another sampler that does the same"
    assert same(in_session(1, bits, 9, home=home, solver="uni_pc"), uni)
    work, settings = home._begin(width=W, height=H, seconds=SEC, levels=levels, bits=bits)
    one, two = small_for(9), small_for(10)
    one.states, one.noise = one.states + two.states, one.noise + two.noise
    both = work.run([texts[1], texts[0]], seed=[9, 10], small=one, **settings)                            # they share a choice of bits, so they differ a little from each alone
    assert len(both) == 2 and all(x[0].shape == want[0].shape and torch.isfinite(x[0]).all() for x in both)
home.session.close()
print("one clip, given pictures and sound, another sampler: the same as two parts by hand, also when the card ran full")

# ---- with others in one run
jobs = dict(small_uni=lambda home: in_session(1, bits, 9, frames_, sound, home=home, solver="uni_pc", **three), three=lambda home: in_session(1, bits, 9, home=home, **three), small=lambda home: in_session(1, bits, 9, home=home), led=lambda home: led(1, bits, 9, home), given=lambda home: in_session(1, bits, 9, frames_, sound, home=home), **jobs)
home, truth = Home(), {"small_uni": uni3, "three": want3, "small": want, "led": want, "given": given, **{n: alone(n) for n in ("moose", "chess")}}
for spare_ in (int(32e9), int(2e9)):
    torch.cuda.mem_get_info = lambda d, spare_=spare_: (spare_, int(34e9))
    for names, at_once in ((["small"], 0), (["small", "moose"], 0), (["moose", "led", "chess", "given"], 0), (["small", "led", "moose"], 1), (["given", "small"], 2), (["three", "small", "chess"], 0), (["small_uni", "small", "chess"], 0)):
        results, text = together(names, at_once=at_once)
        for n, r in zip(names, results):
            assert equal([r], [n]), f"{n} in {names}, at once: {at_once}, differs from {n} alone"
        assert "The steps up to 2 ran at 64 x 48" in text, text
print("Run Together: clips that change their size and others beside them are the same as alone")

# ---- the attention of the user, counted through the whole clip
calls = []


def give(clip, choice, levels, *more):
    calls.append((clip.name, choice.first, choice.last, len(levels)))
    clip.sparse = N(shift=7.)
    return clip


small = small_for(9)
for first, last, want in ((0, 10000, [("large", 0, 10000, 6)]), (1, 10000, [("tiny", 1, 2, 6), ("large", 3, 5, 6)]), (1, 2, [("tiny", 1, 2, 6)]), (4, 5, [("large", 4, 5, 6)])):
    calls.clear()
    small.dress(N(name="large"), N(name="tiny", sparse=None, V=99999), sparse.Choice("mamad", first=first, last=last), levels[0], give)
    assert calls == want, (first, last, calls)
levels3, small.levels = [1., .9, .8, 0.], [1., .87, .75, 0.]
for V, want in ((999, [("large", 3, 3, 4)]), (99999, [("tiny", 2, 2, 4), ("large", 3, 3, 4)])):             # automatic: full where it is faster
    calls.clear()
    small.dress(N(name="large"), tiny := N(name="tiny", sparse=None, V=V), sparse.Choice("mamad", first=0), levels3, give)
    assert calls == want and hasattr(tiny, "attention_note") == (V == 999), (V, calls)
from engine import upscale as U
U.by_network.__defaults__ = U.by_network.__defaults__[0], torch.float32                      # 16 bits take minutes on a processor
import tempfile
from safetensors.torch import save_file
with tempfile.TemporaryDirectory() as d:                                                    # made-up networks in the authors' forms
    torch.manual_seed(3); lbh, twice, wrong = (os.path.join(d, n) for n in ("lbh.safetensors", "twice.safetensors", "wrong.safetensors"))
    save_file({"upscaler." + k: v.contiguous() for k, v in U.Resizer().state_dict().items()}, lbh); save_file({k: v.contiguous() for k, v in U.Flash().state_dict().items()}, twice); save_file({"a": torch.zeros(2)}, wrong)
    for path, scale, w, h in ((lbh, .75, 1280, 720), (lbh, .5, 896, 512), (twice, .5, 896, 512)):
        s = X.Small(X.Choice(2, scale, None, network=path), 2, 4, w, h, X.small_levels(steps.schedule(4, 7.)[0], scale), cpu, 3)
        out = s.finish(torch.randn(48, 3, *s.grid[1:]))
        assert out.shape == (48, 3, h // 16, w // 16) and torch.isfinite(out).all(), (path, out.shape)
    stretch = lambda x, H, W: torch.nn.functional.interpolate(x, size=(H, W)) * 1.1 + .2       # `light`: the means are what the rule says, for every way to enlarge. This one stands for pixels
    for name, more, into in (("lbh", dict(network=lbh), None), ("twice", dict(network=twice), None), ("pixels", dict(enlarge=stretch), None), ("plain filter", {}, X.size_for(896, 512, .75))):
        ask = lambda light: X.Small(X.Choice(1, .5, None, light=light, **more), 1, 4, 896, 512, X.small_levels(steps.schedule(4, 7.)[0], .5), cpu, 3, into=into)
        mean, plain = lambda x: x.mean((1, 2, 3), keepdim=True), ask(0.); clean = torch.randn(48, 3, *plain.grid[1:]) + torch.randn(48, 1, 1, 1); was = plain.finish(clean); assert "light" not in plain.way
        for light in (.3, 1., 2.4):
            s = ask(light); out, want = s.finish(clean), (1 - light) * mean(was) + light * (mean(clean) + math.log2(s.full[1] / s.grid[2]) * torch.tensor(X.LIGHT)[:, None, None, None])
            assert torch.allclose(mean(out), want, atol=1e-4) and not torch.allclose(mean(was), want, atol=1e-2) and torch.allclose(out - mean(out), was - mean(was), atol=1e-4) and s.way.endswith(f", light {light:g}"), (name, light)      # the picture itself stays
    make = lambda path, scale: X.Small(X.Choice(2, scale, None, network=path), 2, 4, 1280, 720, X.small_levels(steps.schedule(4, 7.)[0], scale), cpu, 3)
    S.told(); s = make(wrong, .5); assert s.network is None and "holds no network" in " ".join(S.told())
    S.told(); s = make(twice, .75); assert s.network is None and s.way == "through the pictures" and "only doubles" in " ".join(S.told()), s.way                                    # pixels, and a note
    s = X.Small(X.Choice(1, .5, None, network=twice), 1, 4, 1280, 720, X.small_levels(steps.schedule(4, 7.)[0], .5), cpu, 3, into=X.size_for(1280, 720, .75))             # between two small sizes: a plain filter in the latents
    said = " ".join(S.told()); assert s.network is None and s.way == "in the latents" and "a plain filter instead of twice" in said and "1.5 times" in said, (s.way, said)
    for path, scale, word in ((wrong, .5, "holds no network"), (twice, .75, "only doubles")):                                                                                     # with a network of ours on the PC, the clip stays in the latents
        s = X.Small(X.Choice(2, scale, None, network=path, spare=(wrong, lbh)), 2, 4, 1280, 720, X.small_levels(steps.schedule(4, 7.)[0], scale), cpu, 3)
        said = " ".join(S.told()); assert s.network == lbh and s.way == "in the latents, lbh.safetensors" and f"lbh.safetensors instead of {os.path.basename(path)}" in said and word in said, (s.way, said)
        assert torch.equal(s.finish(clean := torch.randn(48, 3, *s.grid[1:])), X.Small(X.Choice(2, scale, None, network=lbh), 2, 4, 1280, 720, X.small_levels(steps.schedule(4, 7.)[0], scale), cpu, 3).finish(clean)) and not S.told()
# `light` with given frames, a first picture or the clip before: nothing is added at any size, so nothing jumps where they meet. The clip is the one with light 0
mean, keep = lambda x: x.mean((1, 2, 3)), X.shrink
X.shrink = lambda vae, x, h, w, still, check: torch.nn.functional.interpolate(x, size=(h, w))
def two(light, given): return X.for_clips([X.Choice(k, scale, None, lambda x, h, w: torch.nn.functional.interpolate(x, size=(h, w)) * 1.2 - .3, light=light) for k, scale in ((1, .5), (3, .75))], torch.randn(1, 48, 5, 32, 48), None, steps.schedule(5), [torch.zeros(4, 64)], given, (7., 3.), cpu).chain()
for given in ({i: torch.randn(48, 1, 32, 48) for i in (0, 4)}, {}):
    for one, plain in zip(two(1., given), two(0., given)):
        clean = torch.randn(48, 5, *one.grid[1:]); out, was = one.finish(clean), plain.finish(clean)
        assert torch.equal(out, was) and one.way == plain.way and not one.light if given else one.way == plain.way + ", light 1" and torch.allclose(mean(out), mean(clean) + math.log2(one.full[1] / one.grid[2]) * torch.tensor(X.LIGHT), atol=1e-4), (bool(given), one.steps)
# cells that begin from pure noise beside a given clip: at the small size too
noise, given, new = torch.randn(1, 48, 5, 32, 48), torch.randn(1, 48, 5, 32, 48), torch.zeros(5, 32, 48, dtype=torch.bool); new[1:, :, 40:] = True
low = [tuple(.9 * x for x in level) for level in steps.schedule(8)]
one = X.for_clips([X.Choice(2, .5, None, lambda x, h, w: x)], noise, given, low, [None], {}, (7., 3.), cpu, new=new)
begun, pure, level = one.states[0][0], X.part_noise(noise[0], *one.grid[1:]), one.levels[0]
assert one.new.shape == one.grid and one.new[1:, :, 20:].all() and not one.new[0].any() and not one.new[:, :, :20].any() and level < 1
assert torch.equal(begun[:, one.new], pure[:, one.new]) and torch.allclose(begun, torch.where(one.new, pure, level * pure + (1 - level) * X.shrink(None, given[0], *one.grid[1:], False, None)), atol=1e-5)
assert X.for_clips([X.Choice(2, .5, None, lambda x, h, w: x)], noise, given, low, [None], {}, (7., 3.), cpu).new is None
X.shrink = keep
with tempfile.TemporaryDirectory() as d:                                                    # LBH's network trained further: it looks back, so it has to remember the frames before
    ours, lbh, net, clean = os.path.join(d, "ours.safetensors"), os.path.join(d, "lbh.safetensors"), U.Resizer(more=True, fine=64), torch.randn(48, 9, 6, 9)
    def ask(path, clean=clean, together=4):
        U.TOGETHER, keep = together, U.TOGETHER
        try: return U.by_network(path, cpu, kind=torch.float32)(clean, 8, 12)
        finally: U.TOGETHER = keep
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, ours); save_file({k: v.contiguous() for k, v in net.state_dict().items() if not k.startswith(("first", "grow", "fine", "in_past", "out_past"))}, lbh)
    assert torch.allclose(ask(ours), ask(lbh), atol=1e-5), "untrained, our additions must change nothing"
    for name, v in net.named_parameters():
        if name.startswith(("first", "grow", "fine", "in_past", "out_past")) and not v.any(): torch.nn.init.normal_(v, std=.02)
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, ours)
    whole, later = ask(ours, together=100), clean.clone(); later[:, 5:] += 1
    assert not torch.allclose(whole, ask(lbh), atol=1e-2) and all(torch.allclose(whole, ask(ours, together=n), atol=1e-4) for n in (1, 2, 4, 5)), "the result depends on how the frames are grouped"
    assert torch.allclose(ask(ours, later)[:, :5], whole[:, :5], atol=1e-4) and not torch.allclose(ask(ours, later)[:, 5:], whole[:, 5:], atol=1e-2), "a frame sees a later one"
    two = torch.cat([clean.transpose(0, 1), later.transpose(0, 1)])
    with torch.no_grad(): both = U.load(ours)[0](two, 4 / 3, {}, clips=2)
    assert torch.allclose(both[:9].transpose(0, 1), whole, atol=1e-4) and torch.allclose(both[9:].transpose(0, 1), ask(ours, later), atol=1e-4), "two clips at once, as in training"
with tempfile.TemporaryDirectory() as d:                                                    # a network for the pictures between decoding and encoding
    path, net = os.path.join(d, "pictures.safetensors"), U.Pictures(16, 3, 1)
    save = lambda: save_file({k: v.contiguous() for k, v in net.state_dict().items()}, path)
    save(); same, twice = U.load(path)
    assert U.look(path, 4 / 3) == ("pictures", "") and not twice and (len(same.small), len(same.large), same.open.out_channels) == (3, 1, 16)
    x = torch.rand(9, 3, 48, 80); own, _ = U.load(U.OURS)
    assert U.look(U.OURS)[0] == "pictures" and own.float()(x, 4 / 3, {}).isfinite().all(), "the network that comes with the nodes"
    for H, W, ratio in ((64, 106, 4 / 3), (72, 120, 1.5), (96, 160, 2.)):                    # untrained: the plain filter
        out = same(x, ratio, {}); assert torch.allclose(out, torch.nn.functional.interpolate(x, scale_factor=ratio, mode="bicubic")[..., :out.shape[-2], :out.shape[-1]], atol=1e-6) and out.shape[-2:] == (H, W), out.shape
    for v in net.parameters(): torch.nn.init.normal_(v, std=.05)
    save(); same, _ = U.load(path); whole = same(x, 1.5, {})
    for n in (1, 2, 4):                                                                        # in groups, each with the picture that follows
        keep = {}; parts = [same(some, 1.5, keep, after) for some, after in X._with_next(x.split(n))]
        assert torch.allclose(torch.cat(parts), whole, atol=1e-5), n
    vae = N(patcher=None); plain = [X.Small(X.Choice(2, .75, vae, network=n), 2, 4, 1280, 720, X.small_levels(steps.schedule(4, 7.)[0], .75), cpu, 3, into=into) for n in (None, path) for into in (None, (960, 544))]
    assert [s.way for s in plain] == ["through the pictures", "in the latents", "through the pictures, pictures.safetensors", "in the latents"] and plain[2].gb == plain[0].gb, [s.way for s in plain]
print("the networks that enlarge latents: sizes, a wrong file is found before the first step, and the one that looks back gives the same in groups of any size")
print("the node is right without a card")
