"""A continued clip: the model gets the last second of the old one, and Decode gives the old frames and the old sound unchanged, then the new ones, none twice and none missing.
python tests/test_continue.py COMFYUI, without a card"""
import asyncio, importlib, logging, math, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
K, N, V, F, X, I = (importlib.import_module(O.__package__ + "." + name) for name in ("continued", "small", "ear_vae", "frames", "rescue", "inputs"))
from comfy_extras import nodes_lt as LT
from comfy.nested_tensor import NestedTensor
Continue, Decode = (nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + name] for name in ("Continue", "Decode"))
assert Decode is K.MAGI2HomeDecode
P = sys.modules[O.__package__.rsplit(".", 1)[0] + ".nodes"]
O._part = K._part = P._part = lambda name, what: name
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)

# which frames, and how large
for count, fps, wanted, n in ((63, 12.5, 12.5, 13), (127, 25., 25., 25), (120, 24., 25., 25), (150, 30., 25., 25), (300, 60., 12.5, 13), (40, 8., 12.5, 13)):
    at = K.last(count, fps, wanted, n)
    assert len(at) == n and at == sorted(at) and at[-1] in (count - 1, count - 1 - math.floor(.5 * fps / wanted)), (fps, at)
    assert abs((count - 1 - at[0]) - (n - 1) * fps / wanted) <= max(1, (n - 1) * fps * .05), (fps, at)
assert K.last(120, 24., 25., 25) == list(range(95, 120))             # no frame twice
assert K.at_rate(50, 25., 24.) == sorted(set(K.at_rate(50, 25., 24.))) and len(K.at_rate(50, 25., 24.)) == 48 and len(K.at_rate(63, 12.5, 30.)) == 151
assert [K.size_for(*s) for s in ((896, 512), (854, 480), (1920, 1080), (1080, 1920), (10, 10))] == [(896, 512), (848, 480), (1280, 720), (720, 1280), (16, 16)]
assert K.size_for(1920, 1080, 896, 512) == (896, 512) and K.size_for(1920, 1080, 960) == (960, 544) and K.size_for(1920, 1080, 0, 1088) == (1936, 1088)
assert K.shape(1920, 1080, 240, 24., 5., 1.) == (1280, 720, 25., 25, 125, 39) and K.shape(896, 512, 63, 12.5, 5., 1.) == (896, 512, 12.5, 13, 63, 21)
short = I.R.Sound(torch.rand(2, 44100), 44100)
assert torch.equal(K.whole(short, 1.02)[:, :44100], short.waveform) and K.whole(short, 1.02).shape[1] == round(1.02 * 44100) and K.whole(short, 1.02)[:, 44100:].any()
assert not K.whole(short, 2)[:, 44100:].any() and torch.equal(K.whole(short, .5), short.waveform[:, :22050])
wide = torch.rand(3, 482, 854, 3)
assert torch.equal(K.fitted(wide, 848, 480), wide[:, 1:481, 3:851])  # cut, not scaled
for how in ("crop", "pad", "stretch"):
    assert K.fitted(wide, 320, 320, how).shape == (3, 320, 320, 3)
torch.manual_seed(0)
scene = torch.nn.functional.interpolate(torch.rand(1, 3, 8, 14), size=(128, 224), mode="bilinear").movedim(1, -1).expand(4, -1, -1, -1) * .8 + .1
scene = scene[0]
harder = (scene + .06 * torch.sin(2 * torch.pi * (scene - .5))).clone()      # darker blacks, brighter whites
harder[:40, :60] = torch.rand(40, 60, 3)                             # something new walks in
again = harder[None].clone()
K.bent(again, K.match(scene, harder))
assert (again[0, 48:] - scene[48:]).abs().mean() < .004 < .03 < (harder[48:] - scene[48:]).abs().mean()
same = scene[None].clone()
K.bent(same, K.match(scene, scene))
assert (same[0] - scene).abs().max() < 1e-3
other = torch.rand(128, 224, 3).round()[:8, :14].repeat_interleave(16, 0).repeat_interleave(16, 1)
same = other[None].clone()
K.bent(same, K.match(scene, other))                                  # another scene stays as it is
assert torch.allclose(same[0], other, atol=1e-5)


# stand-ins. A picture is one grey value, and a latent frame holds those of its pictures: so every frame can be followed through the whole way
def encode(file, stats, wave, device, interrupt=None):
    return wave[:, :wave.shape[1] // 1024 * 1024].reshape(2, -1, 32, 32).mean(-1).movedim(0, 1).flatten(1) * 4


V.encode, V.decode = encode, lambda file, stats, sound, device, interrupt=None: (sound.reshape(len(sound), 2, 32).movedim(1, 0).flatten(1).repeat_interleave(32, 1) / 4 * .9)[None]


class Vae:
    latent_channels = 48

    @staticmethod
    def encode(x):
        grey, out = x.float().mean((1, 2, 3)), torch.zeros(1, 48, (len(x) + 3) // 4, x.shape[1] // 16, x.shape[2] // 16)
        out[0, :4, 0] = grey[0]
        for i in range(1, out.shape[2]):
            out[0, :4, i] = grey[4 * i - 3:4 * i + 1, None, None]
        return out


def pictures(vae, z, check, progress):
    values = torch.cat([z[0, :1, 0, 0, 0], z[0, :4, 1:, 0, 0].T.flatten()])
    return values[:, None, None, None].expand(-1, z.shape[3] * 16, z.shape[4] * 16, 3).clone(), None


F.decode = pictures
MADE = 1000.                                                         # what the stand-in model makes: 1000, 1001 ...


class Session:
    numbers = None
    refs = None

    def run(self, text, noise=None, frames=None, sound=None, drive=None, **k):
        from comfy.latent_formats import Wan22
        if drive is not None:
            return drive(lambda which, video, heard, a, b: (video * .1, heard * .1))
        out = []
        for v, s in noise:
            z = torch.zeros(1, *v.shape)
            z[0, :4] = MADE + (4 * torch.arange(v.shape[1])[None] + torch.arange(4)[:, None] - 3)[..., None, None].clamp(min=0)
            v, s = Wan22().process_in(z)[0], s.float().clone() * .2
            for i, frame in (frames or {}).items():
                v[:, i:i + 1] = frame
            if sound is not None:
                s[:len(sound)] = sound
            out.append((v, s))
        return out


class Home:
    screen = None

    def _begin(self, *a, refs=None, **k):
        Session.refs = refs
        return Session(), {}

    def _end(self, session):
        return "report"


text = lambda n=1: [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None, **({O.TEXTS: [torch.rand(6, 5120) for _ in range(n)]} if n > 1 else {})}]]
clip = lambda n, h=128, w=192: (torch.arange(n).float() / n)[:, None, None, None].expand(n, h, w, 3).clone()


def tone(seconds, rate=44100, channels=2):
    t = torch.arange(round(seconds * rate)) / rate
    return dict(waveform=torch.stack([.4 * torch.sin(2 * math.pi * (220 + 110 * c) * t + 1) for c in range(channels)])[None], sample_rate=rate)


class Video:
    """ComfyUI's VIDEO"""
    def __init__(self, images, audio, fps):
        self.images, self.audio, self.frame_rate = images, audio, fps

    def get_components(self):
        return self


def run(latent, n=1, sampler="euler", model={}):
    node = O.MAGI2HomeKSampler()
    node.home = Home()
    return node.sample(model=model, seed=1, steps=3, sampler_name=sampler, scheduler="simple", positive=text(n), latent_image=latent, denoise=1., quality="balanced")


def check(name, video, audio, fps, seconds=5., n=1, **more):
    """The whole way, and what comes out: [(frames, sound, fps)]"""
    latent, = Continue().make(video, Vae, seconds, audio=audio, fps=fps, match_colors=False, **more)
    old, sound = (video.images, video.audio) if isinstance(video, Video) else (video, audio)
    fps = video.frame_rate if isinstance(video, Video) else fps
    own, size = latent[I.OWN], [16 * x for x in latent["samples"].unbind()[0].shape[-2:]]
    assert O.clip_fps(latent["samples"].unbind()[0].shape[2], latent["samples"].unbind()[1].shape[2]) == own.model_fps, name
    keep, heard = O.kept(latent["noise_mask"].unbind(), *latent["samples"].unbind())
    assert sorted(keep) == list(range((own.given + 3) // 4)) and own.given % 4 == 1 and (heard is None) == (sound is None), (name, sorted(keep), own.given)
    assert "Continues a clip of" in latent[I.NOTES][-1]
    out, samples, _ = run(latent, n)
    found = list(zip(*Decode().decode([out], [Vae])))
    assert [torch.equal(a, b) for one, two in zip(found, zip(*Decode().decode(samples, [Vae]))) for a, b in ((one[0], two[0]), (one[1]["waveform"], two[1]["waveform"]))] == [True] * 2 * len(found), name
    for images, wave, rate in found:
        assert rate == fps and list(images.shape[1:3]) == size, (name, rate, images.shape)
        new = images[len(old):, 0, 0, 0]
        assert torch.equal(images[:len(old), 8, 8, 0], old[:, 8, 8, 0]) or size != list(old.shape[1:3]), (name, "the old frames changed")
        assert abs(len(new) / fps - seconds) <= 1 / fps + 1 / own.model_fps, (name, len(new) / fps)
        step = new.diff()
        assert round(new[0].item() - MADE) in (own.given, own.given + 1) and step.min() >= -.01 and step.max() <= own.model_fps / fps + 1.01, (name, "frames missing", new[:4], step.max())
        if fps == own.model_fps:                                     # the first new frame follows the last given one
            assert torch.allclose(new - MADE, own.given + torch.arange(len(new)).float(), atol=.01), (name, new[:3])
        hz, wave = wave["sample_rate"], wave["waveform"][0]
        assert wave.shape == (2, round(len(images) * hz / fps)), (name, wave.shape)
        if sound is not None and sound["sample_rate"] == hz:
            end = min(sound["waveform"].shape[-1], round(len(old) * hz / fps))
            assert torch.equal(wave[:, :end], sound["waveform"][0][:, :end].expand(2, -1)), (name, "the old sound changed")
            jump, end = wave.diff(dim=1).abs(), round(len(old) * hz / fps)
            assert jump[:, end - 10:end + 10].max() <= 1.3 * jump[:, :end - 10].max(), (name, "a click")
        assert wave[:, round((len(old) / fps + .1) * hz):].any(), (name, "no new sound")
    print("right:", name)
    return found


old = clip(63)
images, sound, fps = check("a clip of ours", old, tone(5.04), 12.5)[0]
check("again", images, sound, fps)
check("25 fps", clip(127), tone(5.08), 25.)
for rate in (8., 15., 24., 29.97, 30., 60.):
    check(f"{rate:g} fps", clip(round(4 * rate)), tone(4, 48000), rate)
check("a VIDEO", Video(clip(96), tone(4, 48000), 24.), None, 0)
check("a VIDEO without sound", Video(clip(96), None, 24.), None, 0)
check("without sound", old, None, 12.5)
check("one channel, a sound that ends a little early", old, tone(5.02, channels=1), 12.5)
check("a sound that is much too short", old, tone(2), 12.5)
check("a sound that is too long", old, tone(9), 12.5)
check("16 kHz", old, tone(5.04, 16000), 12.5)
check("another size", clip(63, 270, 480), tone(5.04), 12.5, width=192, height=128)
check("nearly the same size", clip(63, 130, 198), tone(5.04), 12.5)
check("two frames", clip(2), tone(.16), 12.5)
check("one picture", clip(1), tone(.08), 12.5)
check("half a second more, 3 s seen", old, tone(5.04), 12.5, seconds=.5, seen_seconds=3.)
check("only the last picture", old, tone(5.04), 12.5, seen_seconds=0.)
check("12.5 frames per second for a clip with 24", clip(96), tone(4), 24., model_fps=12.5)
assert len(check("three prompts", old, tone(5.04), 12.5, n=3)) == 3 == len(check("a batch of three", old, tone(5.04), 12.5, batch_size=3))

# ComfyUI's KSampler gets only the latent itself: it finds the clip before by its first picture
video = Continue().make(old, Vae, 5.)[0]["samples"].unbind()[0]
assert K.found(None, video).before == 4.8 and K.found(None, video + 1) is None and K.found(None, video[:, :, :1, :2]) is None
video = Continue().make(old, Vae, 5., memory_seconds=0.)[0]["samples"].unbind()[0]
assert K.found(None, video) is None                               # without a memory now: not the one of the run before, from the same picture

# a file is read in pieces, exactly as ComfyUI reads it
import tempfile
from dataclasses import replace
from fractions import Fraction
from comfy_api.latest import InputImpl, Types
with tempfile.TemporaryDirectory() as folder:
    file = os.path.join(folder, "clip.mp4")
    InputImpl.VideoFromComponents(Types.VideoComponents(images=torch.rand(70, 8, 12, 3).repeat_interleave(16, 1).repeat_interleave(16, 2), audio=tone(2.8), frame_rate=Fraction(25))).save_to(file)
    for film in (InputImpl.VideoFromFile(file), InputImpl.VideoFromFile(file, start_time=1., duration=1.)):
        parts, sound = film.get_components(), []
        assert torch.equal(torch.cat(list(K.pieces(film, sound))), parts.images) and torch.equal(sound[0], parts.audio["waveform"][0]) and sound[1] == parts.audio["sample_rate"]
        end, fps, heard = K.read(film, None, 0, .5)
        assert end.count == len(parts.images) and fps == 25 and len(end.frames) < 32 and torch.equal(end[[end.count - 9, end.count - 1]], parts.images[[-9, -1]]) and heard.seconds > .9
    film, done = InputImpl.VideoFromFile(file), lambda x, **more: Decode().decode([run(Continue().make(x, Vae, 5., **more)[0])[0]], [Vae])
    parts = film.get_components()
    (a, b, _), (c, d, _) = done(film), done(parts.images, audio=parts.audio, fps=25.)
    assert torch.equal(a[0], c[0]) and torch.equal(b[0]["waveform"], d[0]["waveform"]) and torch.allclose(a[0][:70], parts.images.to(a[0]), atol=1e-6)

# another sampler, all frames kept, through other nodes
latent, = Continue().make(old, Vae, 5., seen_seconds=1., memory_seconds=0., audio=tone(5.04), match_colors=False)
frames = lambda x, **more: Decode().decode([x], [Vae], **more)[0][0]
assert torch.equal(frames(run(latent, sampler="heun")[0])[:63], old)
out = run(latent)[0]
raw = frames(out, drop_last_frames=(False,))
assert len(raw) == 81 and torch.allclose(raw[:13, 0, 0, 0], old[-13:, 0, 0, 0], atol=1e-4)
apart = LT.LTXVConcatAVLatent.execute(*LT.LTXVSeparateAVLatent.execute(out))[0]
assert torch.equal(frames(apart), frames(out)), "Separate AV Latent and Concat AV Latent"
lost = {k: out[k] for k in ("samples", "noise_mask", "magi2_still", "magi2_lead")}
assert len(frames(lost)) == 81 - 13 - 2                              # the old clip is gone: the new part alone

# Small Steps: the beginning becomes small as one video, a last picture as a picture
calls = []
N.shrink = lambda vae, x, h, w, still=False, check=None: calls.append((x.shape[1], still)) or torch.zeros(48, x.shape[1], h, w)
N.leave_card = lambda vae: None
keep = {i: torch.full((48, 1, 8, 12), float(i)) for i in (0, 1, 2, 3, 20)}
assert sorted(K.beginning(keep)) == [0, 1, 2, 3] and K.beginning({0: 0, 20: 0}) == {}
small = type("Small", (), dict(chain=lambda self: [self], grid=(21, 6, 9), frames={20: "last"}))()
K.small_beginning(small, [N.Choice(1, .75, Vae)], K.beginning(keep), None)
assert calls == [(4, False)] and sorted(small.frames) == [0, 1, 2, 3, 20] and small.frames[2].shape == (48, 1, 6, 9)
# with ComfyUI's own sampler loop, which gets the clips of a batch one by one: `light` does nothing beside a picture or a kept area, and adds LIGHT without one
N.shrink = lambda vae, x, h, w, still=False, check=None: torch.nn.functional.interpolate(x, size=(h, w)) * .5
apart, same = torch.stack([torch.full((48, 5, 8, 12), v) for v in (2., 6.)]), type("Same", (), dict(process_latent_in=staticmethod(lambda x: x), process_latent_out=staticmethod(lambda x: x)))
for given in ("first", "area", "none"):
    mask = torch.ones(1, 48, 5, 8, 12)
    if given == "first":
        mask[:, :, 0] = 0
    if given == "area":
        mask[..., :6] = 0
    for b in range(2):
        two = O._TwoSizes(2, N.Choice(2, .5, None, lambda x, h, w: torch.nn.functional.interpolate(x, size=(h, w)), light=1.), None, [torch.randn(1, 48, 5, 8, 12), torch.zeros(1, 64, 4)], [apart[b:b + 1], torch.zeros(1, 64, 4)],
                          [mask, torch.ones(1, 64, 4)], torch.tensor([1., .8, .5, 0.]), [(1, 48, 5, 8, 12), (1, 64, 4)], (7., 3.), same, torch.device("cpu"), lambda: None)
        assert torch.allclose(two.small.finish(torch.zeros(48, *two.small.grid)).mean((1, 2, 3)), torch.tensor(N.LIGHT) if given == "none" else torch.zeros(48), atol=1e-4), (given, b)
# and the whole way through our node: 'Continue Clip' with Small Steps, two sizes, and a clip without anything given
made, real = [], Session.run
Session.run = lambda self, text, small=None, frames=None, **k: made.append((small, frames)) or real(self, text, frames=frames, **k)
steps_ = {"small": [N.Choice(k, scale, Vae, lambda x, h, w: torch.nn.functional.interpolate(x, size=(h, w)), light=1.) for k, scale in ((1, .5), (2, .75))]}
for more in (dict(seen_seconds=1., memory_seconds=0.), {}):          # the last second, made smaller as a video, and only the last picture beside a memory
    run(Continue().make(old, Vae, 5., **more)[0], model=steps_)
run(nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"]().make(192, 128, 5., 12.5)[0], model=steps_)
Session.run = real
assert [sorted(whole) for _, whole in made] == [[0, 1, 2, 3], [0], []], [sorted(whole) for _, whole in made]
assert all([sorted(s.frames) for s in small.chain()] == [sorted(whole)] * 2 and [s.light for s in small.chain()] == ([0, 0] if whole else [1, 1]) for small, whole in made)
# the same seed gives other noise for every clip that goes on, but the same for the same clip
key = lambda x: Continue().make(x, Vae, 5.)[0][K.AFTER]
assert key(old) == key(old.clone()) != key(old.flip(0))
noises, real = [], O.seeded
O.seeded = lambda shape, seed, stream, device: noises.append(stream) or real(shape, seed, stream, device)
run(latent), run(Continue().make(old.flip(0), Vae, 5.)[0]), run(nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"]().make(192, 128, 5., 12.5)[0])
O.seeded = real
assert noises[0].startswith("base_video") and len(noises) == 6 == len(set(noises)) and noises[4:] == ["base_video", "base_audio"], noises
# what the model sees at half size: on the timeline of one whole clip, before the clip
L, latent = importlib.import_module(O.__package__ + ".layout"), Continue().make(clip(63, 128, 192), Vae, 5., audio=tone(5.04), seen_seconds=0., memory_seconds=5.)[0]
past = latent[K.PAST]
assert past.videos[0].shape[1:] == (16, 4, 6) and past.before == 4.8 and past.audio_parents == [0] and abs(len(past.audios[0]) - 4.8 * L.SOUND_FPS) <= 1, (past.videos[0].shape, past.before, len(past.audios[0]))
new, sound = (x.shape[2] for x in latent["samples"].unbind())
both = K.with_past(I.R.Latents(images=[torch.zeros(48, 1, 2, 2)]), latent)
assert len(both.images) == 1 and both.before == 4.8 and K.with_past(None, {}) is None
both = K.with_past(I.R.Latents(images=[torch.zeros(48, 1, 2, 2)], keep=[torch.tensor([0])]), latent)
assert len(both.keep) == 1 + len(both.videos) and both.keep[0] is not None and both.keep[-1] is None        # what 'leave out what looks alike' chose stays chosen
# memory_scale 0.05: it hears those seconds, at the same place on the timeline, and sees no small pictures of them
heard = Continue().make(clip(63, 128, 192), Vae, 5., audio=tone(5.04), seen_seconds=0., memory_seconds=5., memory_scale=.05)[0]
deaf = Continue().make(clip(63, 128, 192), Vae, 5., seen_seconds=0., memory_seconds=5., memory_scale=.05)[0]
assert K.PAST not in deaf and heard[K.PAST].before == 4.8 and torch.equal(heard[K.PAST].audios[0], past.audios[0]) and [len(x) for x in heard[K.PAST].keep] == [0], heard[K.PAST].keep
A = importlib.import_module(O.__package__ + ".alike")
places = []
for old in (None, I.R.Latents(images=[torch.zeros(48, 1, 2, 2)]), I.R.Latents(images=[torch.zeros(48, 1, 2, 2)], keep=[torch.tensor([0, 3])])):
    for one in (latent, heard):
        refs = I.R.ready(K.with_past(old, one), None, "cpu")
        rows = L.rope((new, 8, 12), sound, 3, "cpu", 12.5, refs)
        rows = A.positions(rows, refs, new * 8 * 12)
        n = 0 if old is None else 4 if old.keep is None else 2
        assert A.count(refs) == n + (0 if one is heard else 16 * 4 * 6) and len(rows) == new * 96 + A.count(refs) + sound + len(refs.audios[-1]) + 3, (A.count(refs), len(rows))
        places.append(torch.cat((rows[:new * 96 + n], rows[new * 96 + A.count(refs):])))
    assert torch.equal(*places[-2:])                                 # everything else stands where it stood

# through the Refiner of MAGI-2-ComfyUI: a frame between every two, twice the frame rate, the same length
own = K.Before(None, 0, 0., None, torch.zeros(20, 4, 4, 3), 20, 12.5, 5, 10, 12.5, None, "crop", False)
for k in (1, 2):
    n = k * 14 + 1
    images, _, fps = K.join(own, (torch.arange(n) / 100).view(-1, 1, 1, 1).expand(n, 4, 4, 3).clone(), {"waveform": torch.ones(1, 2, 24000), "sample_rate": 16000}, 12.5 * k)
    assert len(images) == 30 and fps == 12.5 and images[20, 0, 0, 0] * 100 > 4 * k and images[-1, 0, 0, 0] * 100 > 14 * k - k
# the new part begins with another shot, and its first latent frame holds pieces of the old one: they go, nothing of the old shot is mixed into the new one, and the node says so
still = lambda seed: torch.nn.functional.interpolate(torch.rand(1, 3, 6, 9, generator=torch.Generator().manual_seed(seed)), size=(128, 192), mode="bicubic")[0].clamp(0, 1).movedim(0, -1)
a, b, said = still(1), still(2), []
own = K.Before(None, 0, 0., None, a.expand(20, -1, -1, -1).clone(), 20, 12.5, 1, 24, 12.5, None, "crop", True, 1.)
torn, light = b.expand(25, -1, -1, -1).clone(), torch.linspace(0, .05, 25).view(-1, 1, 1, 1)
torn = torn * (1 - light)                                            # it moves on a little, so that every picture is another one
torn[0], torn[1:5, 40:90, 30:80] = a, a[40:90, 30:80]
quiet = K.join(own, torn.clone(), {"waveform": torch.ones(1, 2, 32000), "sample_rate": 16000}, 12.5)[0]
images = K.join(replace(own, match=False), torn.clone(), {"waveform": torch.ones(1, 2, 32000), "sample_rate": 16000}, 12.5, said.append)[0]
assert len(images) == 44 and torch.equal(images[20:44], torch.cat([torn[5:6]] * 4 + [torn[5:]])) and len(said) == 1 and "another shot" in said[0], said
assert not torch.equal(quiet[20], quiet[24])                          # without clean_cuts, all stays
same = K.join(own, a.expand(25, -1, -1, -1).clone(), {"waveform": torch.ones(1, 2, 32000), "sample_rate": 16000}, 12.5, said.append)[0]
assert len(said) == 1 and torch.allclose(same, a.expand(44, -1, -1, -1), atol=.02)
# the new part goes on for a picture or more and then cuts to a shot with far more detail: that shot stays as the model made it
sharp = (b + .25 * (torch.rand(128, 192, 1, generator=torch.Generator().manual_seed(3)) - .5)).clamp(0, 1).expand(23, -1, -1, -1) * (1 - light[2:])
for first in (1, 3, 9):
    made = torch.cat([a.expand(1 + first, -1, -1, -1), sharp[:24 - first]])
    images = K.join(own, made.clone(), {"waveform": torch.ones(1, 2, 32000), "sample_rate": 16000}, 12.5, said.append)[0]
    assert len(said) == 1 and torch.equal(images[20 + first:44], made[1 + first:]), (first, said, (images[20 + first:44] - made[1 + first:]).abs().max())
large = I.R.Latents(videos=[torch.zeros(48, 16, 8, 12)])
large.before = 4.8
one, two = L.rope((15 + new, 8, 12), 1, 5, "cpu"), L.rope((new, 8, 12), 1, 5, "cpu", refs=large)
place, tail = 8 * 12, 8 * 12 * new
assert torch.allclose(two[tail:tail + 16 * place], one[:16 * place], atol=2e-3) and torch.allclose(two[place:tail], one[16 * place:(15 + new) * place], atol=2e-3)
check("the clip before at half size", clip(63, 256, 384), tone(5.04), 12.5)
assert Session.refs.before == 4.8 and len(Session.refs.videos) == 1
check("the last second at full size alone", clip(63, 256, 384), tone(5.04), 12.5, seen_seconds=1., memory_seconds=0.)
assert Session.refs is None
check("the same with a shorter clip", clip(9, 256, 384), tone(.72), 12.5, seen_seconds=0., memory_seconds=5.)
check("the same without sound, 24 fps", clip(96, 256, 384), None, 24., seen_seconds=1., memory_seconds=2.)
# a little noise on what the model sees of the old clip, and the model is told so
from types import SimpleNamespace
M, Steps = (importlib.import_module(O.__package__ + "." + name) for name in ("model", "steps"))
fake = SimpleNamespace(device=torch.device("cpu"), project=lambda text: text)
past = I.R.Latents(videos=[torch.ones(48, 2, 1, 2)], video_fps=[12.5]); past.before = .64
found = []
for soft in (0., .25):
    past.soft = soft
    refs = I.R.ready(K.with_past(I.R.Latents(images=[torch.ones(48, 1, 2, 2)]), {K.PAST: past}), None, "cpu")
    assert refs.soft == soft
    clips = [M.Clip(fake, torch.zeros(3, 8), 64, 32, 1., seed, 12.5, refs=refs, frames={0: torch.ones(48, 1, 2, 4)}) for seed in (1, 1, 2)]
    c = clips[0]
    assert (c.refs[0][:4] == 1).all() and (c.refs[0][-4:] == 1).all() == (not soft) and torch.equal(c.refs[0], clips[1].refs[0]) and c.past == (4 if soft else 0)
    class Look:
        def step(self, some, states, tv, ta, *rest, schedule_level=None):
            found.append((states[0][0][:, 0].clone(), tv.clone(), schedule_level))
            return [[torch.zeros_like(x) for x in state] for state in states]
    done = Steps.sample(Look(), None, None, clips, ((1., .5, 0.), (1., .5, 0.)))
    seen, level, schedule_level = found[-1]
    assert schedule_level == (.5 if soft else None)
    assert (level[:8] == soft).all() and (level[8:] == .5).all() and (seen == 1).all() == (not soft) and torch.equal(found[-2][0], seen)
    assert all((video[:, 0] == 1).all() for video, _ in done)       # the finished clip has the given frame without noise
# frames in a row are seen as they are, whatever memory_noise says: with 0.08 there were coloured patches in the first half second of the new part. Only a picture that stands alone gets the noise
class Whole(Look):
    def step(self, some, states, tv, ta, *rest, schedule_level=None):
        found.append((states[0][0].clone(), states[0][1].clone(), tv.clone(), schedule_level))
        return [[torch.zeros_like(x) for x in state] for state in states]
def seen_of(soft, given, heard):
    own = I.R.Latents(videos=[torch.ones(48, 2, 1, 2)], video_fps=[12.5], keep=[torch.zeros(0, dtype=torch.int64)] if heard else None)
    own.before, own.soft, found[:] = .64, soft, []
    c = M.Clip(fake, torch.zeros(3, 8), 64, 32, 1., 1, 12.5, refs=I.R.ready(K.with_past(I.R.Latents(images=[torch.ones(48, 1, 2, 2)]), {K.PAST: own}), None, "cpu"), frames={i: torch.full((48, 1, 2, 4), i + 1.) for i in given})
    return c, Steps.sample(Whole(), None, None, [c], ((1., .5, 0.), (1., .5, 0.))), list(found)
for heard in (True, False):
    (a, one, plain), (b, two, noisy) = (seen_of(soft, (0, 1), heard) for soft in (0., .08))
    assert len(plain) == len(noisy) == 2 and all(x is y is None or torch.equal(x, y) for p, q in zip(plain, noisy) for x, y in zip(p, q)) and all(torch.equal(x, y) for p, q in zip(one, two) for x, y in zip(p, q))
    assert b.past == (0 if heard else 4) and torch.equal(a.refs[0], b.refs[0]) == heard and b.loose == []
b, _, noisy = seen_of(.08, (0, 1, 3), True)
for video, _, times, level in noisy:
    assert b.loose == [3] and level is not None and (times.view(-1, 8)[:2] == 0).all() and (times.view(-1, 8)[3] == torch.tensor(.08)).all() and all((video[:, i] == i + 1).all() for i in (0, 1)) and not (video[:, 3] == 4).any()

# in the later steps the memory is pure noise. The level of the step decides, whatever the schedule. Seen in all steps, nothing changes
Parts, When = (importlib.import_module(O.__package__ + "." + name) for name in ("parts", "when"))
torch.manual_seed(1)
fake = M.Model.__new__(M.Model)
fake.device, fake.project, fake.embed = torch.device("cpu"), lambda text: text, {name: (torch.randn(M.STREAMS * M.WIDTH, n), torch.randn(M.STREAMS * M.WIDTH)) for name, n in (("video", 48), ("audio", 64))}
def steps_of(until, soft, levels):
    """What the model sees in every step, whole and in pieces with a cut through the memory."""
    past.soft, past.until = soft, until
    c = M.Clip(fake, torch.zeros(3, M.STREAMS * M.WIDTH), 64, 32, 1., 1, 12.5, refs=I.R.ready(K.with_past(I.R.Latents(images=[torch.ones(48, 1, 2, 2)]), {K.PAST: past}), None, "cpu"), frames={0: torch.ones(48, 1, 2, 4)})
    out = []
    class Embed:
        def step(self, model, clips, states, tv, ta, *rest):
            whole, some = M.Model.embed_state(model, clips[0], *states[0], tv, ta), []
            Parts.Parts.embed(SimpleNamespace(device=fake.device, safe=lambda make, p: make(), store=lambda p, s: some.append(s)), model, clips[0], [SimpleNamespace(a=a, b=b, n=b - a) for a, b in ((0, c.S - 2), (c.S - 2, c.T))], *states[0], tv, ta)
            assert torch.equal(torch.cat(some), whole), (until, soft, tv)
            out.append(whole)
            return [[torch.zeros_like(x) for x in state] for state in states]
    fake.parts = Embed()
    Steps.sample(fake, None, None, [c], levels)
    return c, out
for soft, levels, wanted in ((.08, Steps.schedule(8), {0.: 0, .5: 4, .85: 7}), (0., Steps.schedule(4), {.5: 2}), (1., Steps.schedule(16), {.5: 8}),
                             (.08, Steps.schedule(8, 3.), {.5: 3}), (.08, Steps.schedule(sigmas=(.99, .9, .8755, .87, .3, 0.)), {.5: 2})):
    _, every = steps_of(1., soft, levels)
    for until, seen in wanted.items():
        c, some = steps_of(until, soft, levels)
        for i, (a, b) in enumerate(zip(every, some)):
            other = (a != b).any(1).nonzero().flatten().tolist()
            assert other == ([] if i < seen else list(range(c.S - c.past, c.S))), (until, soft, i, other)
assert Continue.INPUT_TYPES()["optional"]["memory_until"][1]["default"] == .5 and Continue().make(clip(63, 128, 192), Vae, 5., memory_until=.25)[0][K.PAST].until == .25
assert Continue().make(clip(63, 128, 192), Vae, 5.)[0][K.PAST].until == 1      # a saved run without it stays as it was
assert Continue.INPUT_TYPES()["optional"]["memory_noise"][1]["default"] == 0

print("a continued clip has every frame once, and the old part is unchanged")
