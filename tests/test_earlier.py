"""What happened before a clip, 'Continue Clip' with where = before: Decode gives the new frames, then the clip unchanged, none of its frames twice and none missing, and its sound without a gap.
python tests/test_earlier.py COMFYUI, without a card"""
import asyncio, importlib, logging, math, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
B, E, K, V, F, I = (importlib.import_module(O.__package__ + "." + name) for name in ("bridge", "earlier", "continued", "ear_vae", "frames", "inputs"))
from comfy.nested_tensor import NestedTensor
Continue, Decode = (nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + name] for name in ("Continue", "Decode"))
P = sys.modules[O.__package__.rsplit(".", 1)[0] + ".nodes"]
O._part = K._part = P._part = B._part = lambda name, what: name
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)

torch.manual_seed(0)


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
                s[:len(sound)] = torch.where(sound.isnan(), s[:len(sound)], sound)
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


def run(latent, n=1, sampler="euler"):
    node = O.MAGI2HomeKSampler()
    node.home = Home()
    return node.sample(model={}, seed=1, steps=3, sampler_name=sampler, scheduler="simple", positive=text(n), latent_image=latent, denoise=1., quality="balanced")


def make(video, seconds=3., **more):
    return Continue().make(video, Vae, seconds, where="before", **more)[0]


def check(name, video, sound=None, fps=12.5, seconds=3., n=1, sampler="euler", **more):
    """The whole way: the new part, then the clip."""
    latent = make(video, seconds, audio=sound, fps=fps, match_colors=False, **more)
    old, rate = (video.images, video.frame_rate) if isinstance(video, Video) else (video, fps)
    sound = video.audio if isinstance(video, Video) and sound is None else sound
    own, (film, voice), lead = latent[I.OWN], latent["samples"].unbind(), latent["magi2_lead"]
    T, size = film.shape[2], [16 * x for x in film.shape[-2:]]
    assert O.clip_fps(T, voice.shape[2], latent.get(O.RATE)) == own.model_fps and own.new == max(1, math.ceil(seconds * own.model_fps - 1e-6)), name
    given, heard = O.kept(latent["noise_mask"].unbind(), film, voice)
    seen = len(given)
    assert sorted(given) == list(range(T - seen, T)) and seen >= 2 and 5 <= lead <= 8 and 1 + 4 * (T - 1) == lead + own.new + 4 * seen, (name, sorted(given), lead)
    at = B.first(len(old), rate, own.model_fps, 4 * seen)            # every given frame is where it belongs
    if size == list(old.shape[1:3]):
        assert torch.allclose(film[0, :4, -seen:, 0, 0].T.flatten(), old[at, 0, 0, 0], atol=1e-4), (name, "the given pictures")
    out, _, _ = run(latent, n, sampler)
    z = out["samples"].unbind()[0]
    assert torch.allclose(z[:, :, -seen:], film[:, :, -seen:].expand(len(z), -1, -1, -1, -1), atol=1e-3), (name, "the given pictures changed")
    found = list(zip(*Decode().decode([out], [Vae])))
    for images, wave, out_fps in found:
        assert out_fps == rate and list(images.shape[1:3]) == size, (name, out_fps, images.shape)
        new = len(images) - len(old)
        assert abs(new / rate - own.new / own.model_fps) <= .5 / rate + 1e-6, (name, new)
        assert size != list(old.shape[1:3]) or torch.equal(images[new:, 8, 8, 0], old[:, 8, 8, 0]), (name, "the clip changed")
        if sampler == "euler":
            grey = images[:new, 0, 0, 0] - MADE
            assert grey[0] >= lead - .01 and lead + own.new - 1 - max(1, own.model_fps / rate) <= grey[-1] <= lead + own.new - 1 + .01 and (new < 2 or grey.diff().min() >= -.01), (name, grey[:3], grey[-3:])
            if rate == own.model_fps:
                assert torch.allclose(grey, lead + torch.arange(new).float(), atol=.01), (name, grey[:4])
        hz, wave = wave["sample_rate"], wave["waveform"][0]
        start = round(new / rate * hz)
        assert wave.shape == (2, round(len(images) * hz / rate)) and wave.isfinite().all(), (name, wave.shape)
        assert wave[:, :start - round(.05 * hz)].any(), (name, "no new sound")
        if sound is not None and hz == sound["sample_rate"]:
            there = min(sound["waveform"].shape[-1], wave.shape[1] - start)
            assert torch.equal(wave[:, start:start + there], sound["waveform"][0][:, :there].expand(2, -1)), (name, "the clip's sound changed")
            jump = wave.diff(dim=1).abs()
            assert start < 10 or jump[:, start - 10:start + 10].max() <= 1.3 * jump[:, start + 10:].max(), (name, "a click")
    print("right:", name)
    return latent, found


for seconds, rate, seen, there in ((3., 12.5, 0., 63), (.1, 12.5, 0., 1), (5., 25., 1., 500), (2.4, 12.5, 9., 20), (30., 12.5, 1., 100)):
    new, lead, m, T = E.lengths(seconds, rate, seen, there)
    assert lead + new + 4 * m == 1 + 4 * (T - 1) and 5 <= lead <= 8 and m >= 2 and m <= max(2, math.ceil(there / 4)), (seconds, new, lead, m, T)
assert E.numbers(10, 12.5, 12.5, 20) == list(range(10)) and E.numbers(10, 25., 12.5, 20) == [0, 2, 4, 6, 8] and E.numbers(100, 12.5, 12.5, 5) == list(range(5))
for n in (0, 1, 2, 5, 6):
    assert torch.equal(E.turned(torch.arange(n)[:, None, None, None].float().clone()), torch.arange(n)[:, None, None, None].float().flip(0))

old = clip(63)
latent, found = check("a clip of ours", old, tone(5.04))
images, sound, fps = found[0]
check("again, in front of that", images, sound, fps)
film, voice = latent["samples"].unbind()
mask, begins = latent["noise_mask"].unbind()[1][0, 0], (latent["magi2_lead"] + latent[I.OWN].new) / 12.5
token = int((mask == 0).nonzero()[0])
assert (mask[:token] == 1).all() and (mask[token:] == 0).all() and 0 <= token * 1024 / 44100 - begins < 1024 / 44100, "from the clip's first moment on, its sound is given"
at = round((token * 1024 / 44100 - begins) * 44100)
assert torch.allclose(voice[0, :, token:token + 5].T, encode(None, None, tone(5.04)["waveform"][0][:, at:at + 5 * 1024], None), atol=2e-3), "the sound is where its pictures are"
check("25 fps", clip(127), tone(5.08), 25.)
for rate in (8., 15., 24., 29.97, 30., 60.):
    check(f"{rate:g} fps", clip(round(4 * rate)), tone(4, 48000), rate)
check("a VIDEO", Video(clip(96), tone(4, 48000), 24.))
check("a VIDEO without sound", Video(clip(96), None, 24.))
check("without sound", old)
check("one channel, a sound that ends a little early", old, tone(5.02, channels=1))
check("a sound that is much too short", old, tone(2))
check("a sound that is too long", old, tone(9))
check("16 kHz", old, tone(5.04, 16000))
check("another size", clip(63, 270, 480), tone(5.04), width=192, height=128)
check("a rate of its own", old, tone(5.04), model_fps=16.)
check("few frames per second", old, tone(5.04), model_fps=2.)
check("two frames", clip(2), tone(.16))
check("one picture", clip(1), tone(.08))
check("a tenth of a second", old, tone(5.04), seconds=.1)
check("3 s seen", old, tone(5.04), seen_seconds=3.)
check("long views", clip(200), tone(16), seen_seconds=8., memory_seconds=60.)
check("no memory", old, tone(5.04), memory_seconds=0.)
check("another sampler", old, tone(5.04), sampler="heun")
assert len(check("three prompts", old, tone(5.04), n=3)[1]) == 3 == len(check("a batch", old, tone(5.04), batch_size=3)[1])

# where = after, or nothing chosen: as before
a, b = (Continue().make(old, Vae, 3., audio=tone(5.04), **more)[0] for more in ({}, {"where": "after"}))
assert a[K.AFTER] == b[K.AFTER] and isinstance(b[I.OWN], K.Before) and all(torch.equal(x, y) for x, y in zip(a["samples"].unbind(), b["samples"].unbind())) and not b[K.PAST].later
assert list(Continue.INPUT_TYPES()["optional"])[-1] == "where" and Continue.INPUT_TYPES()["optional"]["where"][1]["default"] == "after"

# what follows the given pictures lies behind the clip, as if all of it were one long clip
R, L = K.R, importlib.import_module(O.__package__ + ".layout")
latent = make(clip(80, 128, 192), audio=tone(6.4), memory_seconds=4.8, memory_until=.5, memory_noise=.08)
past, (film, voice) = latent[K.PAST], latent["samples"].unbind()
assert past.later and past.before == 4.8 and past.videos[0].shape[1:] == (16, 4, 6) and past.audio_parents == [0] and (past.soft, past.until) == (.08, .5)
shown = B.wan(Vae, clip(80, 64, 96)[7:68])                           # the last given picture, then what follows it
assert torch.allclose(past.videos[0], shown, atol=.01), "the pictures of the memory"   # made smaller in steps of 255; one frame further is .027
A, T = voice.shape[2], film.shape[2]
start = round((A * 1024 / 44100 - (latent["magi2_lead"] + latent[I.OWN].new) / 12.5) * 44100)
assert torch.allclose(past.audios[0][:5], encode(None, None, tone(6.4)["waveform"][0][:, start:start + 5 * 1024], None), atol=2e-3), "its sound goes on where the clip's ends"
refs = R.ready(K.with_past(R.Latents(images=[torch.ones(48, 1, 2, 2)]), latent), None, "cpu")
assert refs.later and refs.before == 4.8 and len(refs.images) == 1
large = R.Latents(videos=[torch.zeros(48, 16, 8, 12)])
large.before, large.later = 4.8, True
place, sounds = 8 * 12, 5
one, two = L.rope((T + 15, 8, 12), 1, sounds, "cpu"), L.rope((T, 8, 12), 1, sounds, "cpu", refs=large)
assert torch.allclose(two[:T * place], one[:T * place], atol=2e-3) and torch.allclose(two[(T + 1) * place:(T + 16) * place], one[T * place:(T + 15) * place], atol=2e-3), "on one timeline"
with_sound, whole = R.Latents(videos=[torch.zeros(48, 16, 8, 12)], audios=[torch.zeros(40, 64)], audio_parents=[0]), L.rope((T, 8, 12), A, 1, "cpu")
with_sound.before, with_sound.later = 4.8, True
rows = L.rope((T, 8, 12), A, 1, "cpu", refs=with_sound)[(T + 16) * place:-1]
far = L.rope((T, 8, 12), A + 40, 1, "cpu")[T * place:-1]
assert len(rows) == A + 40 and torch.allclose(rows[:A], whole[T * place:-1]) and (rows[A:] - far[A:]).abs().max() < .3, "the sound of the memory follows the clip's"
extra = R.Latents(images=[torch.zeros(48, 1, 2, 2)], videos=[torch.zeros(48, 16, 4, 6)])
rope = {}
for later in (False, True):
    extra.before, extra.later = 4.8, later
    rope[later] = L.rope((T, 8, 12), 1, sounds, "cpu", refs=extra)[T * place:T * place + 4]
assert torch.equal(rope[False], rope[True]), "references stay behind all of it"

# ComfyUI's KSampler gets only the latent itself: it finds the memory by the last picture
assert K.found(None, film).later and K.found(None, film + 1) is None
bare = make(clip(80, 128, 192), memory_seconds=0.)["samples"].unbind()[0]
assert K.found(None, bare) is None
after = Continue().make(clip(80, 128, 192), Vae, 3.)[0]["samples"].unbind()[0]
assert not K.found(None, after).later and K.found(None, film) is None    # the run without a memory was the last one with these pictures

# memory_scale 0.05
heard = make(clip(80, 128, 192), audio=tone(6.4), memory_seconds=4.8, memory_scale=.05)[K.PAST]          # it only hears them, at the same place
assert heard.later and heard.before == 4.8 and torch.equal(heard.audios[0], past.audios[0]) and [len(x) for x in heard.keep] == [0] and importlib.import_module(O.__package__ + ".alike").count(heard) == 0
assert K.PAST not in make(clip(80, 128, 192), memory_seconds=4.8, memory_scale=.05)

# a saved LATENT remembers on which side the memory lies
import tempfile
file = importlib.import_module(O.__package__ + ".latent_file")
with tempfile.TemporaryDirectory() as folder:
    file.write(latent, os.path.join(folder, "x.latent"))
    K._past.clear()
    back = file.read(os.path.join(folder, "x.latent"))
    assert back[K.PAST].later and K.found(None, film).later

# through the Refiner of MAGI-2-ComfyUI: a frame between every two, twice the frame rate, the same length
own = E.Later(None, 0, 0., None, B.Clip(torch.zeros(20, 4, 4, 3), 12.5, 20, None, None, None), 10, 12.5, "crop", False)
for k in (1, 2):
    n = k * 18
    images, _, fps = own.finish((torch.arange(n) / 100).view(-1, 1, 1, 1).expand(n, 4, 4, 3).clone(), {"waveform": torch.ones(1, 2, 24000), "sample_rate": 16000}, 12.5 * k)
    assert len(images) == 30 and fps == 12.5 and not images[10:].any() and 10 * k - k <= round(images[9, 0, 0, 0].item() * 100) < 10 * k, images[9, 0, 0, 0]

# tones and detail of the new part follow the clip's first picture
torch.manual_seed(0)
scene = torch.nn.functional.interpolate(torch.rand(1, 3, 8, 14), size=(128, 224), mode="bilinear")[0].movedim(0, -1) * .7 + .1
scene = (scene + .02 * torch.randn(128, 224, 1)).clamp(0, 1)
wrong = ((scene - .5) * 1.08 + .52).clamp(0, 1)                      # harder and lighter
own = E.Later(None, 0, 0., None, B.Clip(scene.expand(20, -1, -1, -1).clone(), 12.5, 20, None, None, None), 10, 12.5, "crop", True, 1.)
images, _, _ = own.finish(wrong.expand(18, -1, -1, -1).clone(), {"waveform": torch.zeros(1, 2, 24000), "sample_rate": 16000}, 12.5)
assert torch.equal(images[10:], scene.expand(20, -1, -1, -1)) and (images[:10] - scene).abs().mean() < .3 * (wrong - scene).abs().mean(), (images[9] - scene).abs().mean()
print("all right")
