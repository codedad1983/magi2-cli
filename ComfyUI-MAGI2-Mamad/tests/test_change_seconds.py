"""A part of a clip made again: outside it, every picture and every sample of the sound is the old one; inside, the model's frames stand in the right places.
python tests/test_change_seconds.py COMFYUI, without a card"""
import os
source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_continue.py"), encoding="utf-8").read()
top, rest = source.split("\n# which frames, and how large\n")
exec(compile(top + "\n# stand-ins" + rest.split("\n# stand-ins")[1].split("\nold = clip(63)")[0], "test_continue.py", "exec"))      # ComfyUI, the nodes and the stand-ins

S = importlib.import_module(O.__package__ + ".seconds")
S._part = K._part
Node = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeChangeSeconds"]
given = []


def make(self, text, noise=None, frames=None, sound=None, drive=None, small=None, **k):
    given.append((frames, sound, small))
    out = old_run(self, text, noise, frames, None, drive, **k)
    for _, s in out if drive is None else ():
        if sound is not None:
            there = sound.isfinite().all(1)
            s[:len(sound)][there] = sound[there]
    return out


old_run, Session.run = Session.run, make

# the window
for count, fps in ((63, 12.5), (127, 25.), (120, 24.), (300, 60.), (250, 50.), (40, 8.), (5, 12.5)):
    for x in range(int(count / fps * 10)):
        for y in (0, *range(x + 1, int(count / fps * 10) + 4)):
            for seen in (0, 1, 3, 99):
                w = S.window(count, fps, x / 10, y / 10, seen)
                n, frames = math.ceil(count / w.step), lambda i: range(w.start + 4 * i - 3 if i else w.start, w.start + 4 * i + 1)
                free = {m for i in range(w.T) if not w.given(i) for m in frames(i)}
                assert {m for m in free if 0 <= m < n} == set(range(w.a, w.b)), (count, fps, x, y, seen, w)
                assert w.a <= x / 10 * w.fps + 1e-3 and -1e-3 <= w.b - (min(y / 10 * w.fps, n) if y else n) < 4 and w.fps <= 32 and (w.still >= 2) == (w.b == n), (count, fps, x, y, seen, w)
assert S.window(300, 60., 1, 2).fps == 30 and S.window(300, 60., 1, 2, 3, 12.5).fps == 12 and S.window(120, 24., 1, 2).fps == 24
print("the gap begins where it was asked for and ends at most three frames later, at any length and frame rate")


def change(name, video, audio, fps, start, end, n=1, sampler="euler", **more):
    latent, = Node().make(video, Vae, start, end, audio=audio, fps=fps, match_colors=False, **more)
    old, sound = (video.images, video.audio) if isinstance(video, Video) else (video, audio)
    fps = video.frame_rate if isinstance(video, Video) else fps
    own, what = latent[I.OWN], more.get("change", S.BOTH)
    w = own.at
    assert I.NOTES in latent and O.clip_fps(latent["samples"].unbind()[0].shape[2], latent["samples"].unbind()[1].shape[2], latent.get(O.RATE)) == w.fps, name
    out, samples, _ = run(latent, n, sampler)
    found = list(zip(*Decode().decode([out], [Vae])))
    assert all(torch.equal(a, b) for one, two in zip(found, zip(*Decode().decode(samples, [Vae]))) for a, b in ((one[0], two[0]), (one[1]["waveform"], two[1]["waveform"]))), name
    a, b = w.a * w.step, min(len(old), w.b * w.step)
    for images, wave, rate in found:
        assert rate == fps and images.shape == old.shape, (name, rate, images.shape)
        assert torch.equal(images[:a], old[:a]) and torch.equal(images[b:], old[b:]), (name, "pictures outside changed")
        if what == S.SOUND:
            assert torch.equal(images, old), name
        elif sampler == "euler" and what == S.BOTH and own.size[0] - old.shape[2] in range(16):
            want = torch.tensor([f // w.step - w.start for f in range(a, b)]).float()
            assert torch.allclose(images[a:b, 0, 0, 0] - MADE, want, atol=.01), (name, images[a:b, 0, 0, 0], want)
        hz, wave = wave["sample_rate"], wave["waveform"][0]
        length = round(len(old) * hz / fps)
        assert wave.shape == (2, length) and wave.isfinite().all(), (name, wave.shape)
        before = K.whole(I.R.sound(sound), len(old) / fps).expand(2, -1)[:, :length] if sound else torch.zeros(2, length)
        if sound and sound["sample_rate"] != hz:
            continue
        x, y = (round(g * hz) for g in own.gap) if own.gap else (length, length)
        assert torch.equal(wave[:, :x], before[:, :x]) and torch.equal(wave[:, y:], before[:, y:]), (name, "sound outside changed")
        if own.gap:
            assert not torch.equal(wave[:, x:y], before[:, x:y]) and x <= start * hz + 1 and y >= (min(end, len(old) / fps) if end else len(old) / fps) * hz - 1, (name, x / hz, y / hz)
            assert x > start * hz - 1024 * hz / 44100 - 1 - hz / w.fps and (not end or y < end * hz + 4 * hz / w.fps + 1024 * hz / 44100 + 1), (name, x / hz, y / hz)
        if sound and own.gap:
            jump, most = wave.diff(dim=1).abs(), before.diff(dim=1).abs().max()
            assert all(jump[:, i - 1].max() <= 2 * most for i in (x, y) if 0 < i < length), (name, "a click")
    print("right:", name)
    return latent


old, voice = clip(63), tone(5.04)
latent = change("the middle", old, voice, 12.5, 2., 3.5)
frames, sound, _ = given[-1]
w = latent[I.OWN].at
assert sorted(frames) == [i for i in range(w.T) if w.given(i)] and len(frames) == w.T - 5 and sound[:80].isfinite().all() and sound[90:150].isnan().all() and sound[160:200].isfinite().all()
full = I.wan(Vae, S.resized(old, 192, 128))
assert all(torch.allclose(frames[i][:4], full[:4, i:i + 1], atol=1e-4) for i in frames if i < full.shape[1])
change("from the start", old, voice, 12.5, 0., 1.)
change("to the end", old, voice, 12.5, 3., 0.)
change("to behind the end", old, voice, 12.5, 3., 9.)
change("all of it", old, voice, 12.5, 0., 0.)
change("the sound", old, voice, 12.5, 2., 3.5, change=S.SOUND)
change("the sound from the start", old, voice, 12.5, 0., 1.5, change=S.SOUND)
change("the picture", old, voice, 12.5, 2., 3.5, change=S.PICTURE)
assert given[-1][1].isfinite().all()
change("the picture from the start", old, voice, 12.5, 0., 1.5, change=S.PICTURE)
for rate in (8., 15., 24., 25., 29.97, 50., 60.):
    change(f"{rate:g} fps", clip(round(5 * rate)), tone(5, 48000), rate, 2., 3.)
change("a VIDEO", Video(clip(120), tone(5, 48000), 24.), None, 0, 2., 3.)
change("without sound", old, None, 12.5, 2., 3.5)
change("one channel, 16 kHz", old, tone(5.04, 16000, 1), 12.5, 2., 3.5)
change("a sound that is too short", old, tone(3), 12.5, 2., 3.5)
change("a size that 16 doesn't divide", clip(63, 130, 198), voice, 12.5, 2., 3.5)
change("a large clip", clip(30, 1080, 1920), tone(2.4), 12.5, 1., 1.5)
change("a size typed by hand", clip(63, 270, 480), voice, 12.5, 2., 3.5, width=192)
long = change("a long clip", clip(750), tone(60), 12.5, 30., 31.)
assert long["samples"].unbind()[0].shape[2] < 25                     # the model sees only what is near
change("two versions", old, voice, 12.5, 2., 3.5, batch_size=2)
change("two prompts", old, voice, 12.5, 2., 3.5, n=2)
change("another sampler", old, voice, 12.5, 2., 3.5, sampler="heun")
for start, end in ((6., 7.), (3., 2.)):
    try:
        Node().make(old, Vae, start, end, audio=voice)
        raise SystemExit("no error")
    except S.SetupError as e:
        print("  ", e)

# the tones: a new part with harder contrast gets those of the clip
torch.manual_seed(0)
scene = torch.nn.functional.interpolate(torch.rand(1, 3, 8, 12), size=(128, 192), mode="bilinear").movedim(1, -1).expand(63, -1, -1, -1).clone() * .8 + .1
hard = scene + .06 * torch.sin(2 * math.pi * (scene - .5))
own = Node().make(scene, Vae, 2., 3.5, audio=voice)[0][I.OWN]
images, _, _ = own.finish(hard[:65].clone(), dict(waveform=torch.zeros(1, 2, 44100 * 6), sample_rate=44100), 12.5)
assert (images - scene)[25:45].abs().mean() < .004 < .03 < (hard - scene).abs().mean() and torch.equal(images[:25], scene[:25])
print("the new part gets the tones of the clip around it")

# the steps: what was given stays, whatever the model says, and the model hears that it is clean
Steps = importlib.import_module(O.__package__ + ".steps")
seen, heard = [], torch.rand(30, 64)
heard[10:20] = torch.nan
one = type("Clip", (), dict(video=torch.rand(48, 3, 2, 2), audio=torch.rand(40, 64), grid=(3, 2, 2), frames={0: torch.zeros(48, 1, 2, 2), 2: torch.ones(48, 1, 2, 2)}, sound=heard))()
model = type("Model", (), dict(step=lambda self, clips, x, tv, ta, *more: seen.append((tv, ta, x[0][1].clone())) or [(torch.rand_like(v), torch.rand_like(s)) for v, s in x]))()
(video, wave), = Steps.sample(model, None, None, [one], Steps.schedule(4))
there = torch.tensor([i < 10 or 20 <= i < 30 for i in range(40)])
assert torch.allclose(wave[there], heard[:30][there[:30]], atol=1e-6) and wave.isfinite().all() and torch.allclose(video[:, 2], torch.ones(48, 2, 2), atol=1e-6)
assert all(((ta == 0) == there).all() and torch.equal(x[there], heard[:30][there[:30]]) and x.isfinite().all() for _, ta, x in seen)
print("the steps keep given sound on both sides of a gap")

# Small Steps: what lies behind the gap is made smaller as a video
calls = []
N.shrink, N.leave_card = lambda vae, x, h, w, still=False, check=None: calls.append(x.shape[1]) or torch.zeros(48, x.shape[1], h, w), lambda vae: None
small = type("Small", (), dict(frames={}, grid=(17, 4, 6), chain=lambda self: [self]))()
parts = K.beginning({i: full[:, i:i + 1] for i in (0, 1, 2, 9, 10, 14)})
assert sorted(parts) == [0, 1, 2, 9, 10] and not K.beginning({0: 1, 9: 1})
K.small_beginning(small, [type("C", (), dict(vae=1))], parts, None, full)
assert calls == [full.shape[1]] and sorted(small.frames) == [0, 1, 2, 9, 10]
print("all fine")
