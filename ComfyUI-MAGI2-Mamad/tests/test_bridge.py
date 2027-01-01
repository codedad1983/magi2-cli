"""A bridge between two clips: Decode gives both unchanged and the new frames between them, none twice and none missing. Without a second clip: a loop.
python tests/test_bridge.py COMFYUI, without a card"""
import asyncio, importlib, logging, math, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
B, K, V, F, I = (importlib.import_module(O.__package__ + "." + name) for name in ("bridge", "continued", "ear_vae", "frames", "inputs"))
from comfy.nested_tensor import NestedTensor
Bridge, Decode = (nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + name] for name in ("Bridge", "Decode"))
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


def check(name, a, b=None, sound=None, next_sound=None, fps=12.5, next_fps=12.5, seconds=3., n=1, **more):
    """The whole way: a, the new part and b, none of their frames twice, missing or changed."""
    latent, = Bridge().make(a, Vae, seconds, next_video=b, audio=sound, next_audio=next_sound, fps=fps, next_fps=next_fps, match_colors=False, **more)
    own, (film, voice), loop = latent[I.OWN], latent["samples"].unbind(), b is None or b is a
    assert (own.a is own.b) == loop and O.clip_fps(film.shape[2], voice.shape[2], latent.get(O.RATE)) == own.model_fps, name
    given, heard = O.kept(latent["noise_mask"].unbind(), film, voice)
    m = film.shape[2] - 1 - own.new // 4
    assert sorted(given) == [0, *range(film.shape[2] - m, film.shape[2])] and (abs(own.new / own.model_fps - seconds) <= 2 / own.model_fps + 1e-6 or own.new == 4), (name, sorted(given), own.new)
    out, samples, _ = run(latent, n)
    found = list(zip(*Decode().decode([out], [Vae])))
    old, rate = (a.images, a.frame_rate) if isinstance(a, Video) else (a, fps)
    other, other_rate = (None, 0) if loop else (b.images, b.frame_rate) if isinstance(b, Video) else (b, next_fps)
    whole = more.get("result") != B.PART
    for images, wave, out_fps in found:
        assert out_fps == rate, (name, out_fps)
        middle, same = images, lambda x: list(images.shape[1:3]) == list(x.shape[1:3])
        if whole:
            behind = 0 if loop else len(K.at_rate(len(other), other_rate, rate))
            middle = images[len(old):len(images) - behind]
            assert not same(old) or torch.equal(images[:len(old), 8, 8, 0], old[:, 8, 8, 0]), (name, "the first clip changed")
            assert loop or behind != len(other) or not same(other) or torch.equal(images[-behind:, 8, 8, 0], other[:, 8, 8, 0]), (name, "the next clip changed")
        grey = middle[:, 0, 0, 0] - MADE
        assert abs(len(middle) / rate - own.new / own.model_fps) <= 1 / rate and grey[0] >= .99 and grey[-1] <= own.new + .01 and (len(grey) < 2 or grey.diff().min() >= -.01), (name, grey[:3], grey[-3:], own.new)
        if rate == own.model_fps:
            assert torch.allclose(grey, 1 + torch.arange(own.new).float(), atol=.01), (name, grey[:4])
        hz, wave = wave["sample_rate"], wave["waveform"][0]
        assert wave.shape == (2, round(len(images) * hz / rate)) and wave.isfinite().all(), (name, wave.shape)
        if sound is not None and hz == sound["sample_rate"] and whole:
            end, soft = min(sound["waveform"].shape[-1], round(len(old) * hz / rate)), round(I.FADE * hz)
            assert torch.allclose(wave[:, soft:end], sound["waveform"][0][:, soft:end].expand(2, -1)), (name, "the first sound changed")
    print("right:", name)
    return latent, found


assert B.first(100, 24., 25., 8) == list(range(8)) and B.first(100, 50., 25., 4) == [0, 2, 4, 6] and B.first(3, 12.5, 12.5, 8) == [0, 1, 2, 2, 2, 2, 2, 2] and B.first(100, 12.5, 25., 4) == [0, 1, 1, 2]
a, b = clip(40), clip(50) * .5 + .4
latent, _ = check("two clips", a, b, tone(3.2), tone(4))
film, voice = latent["samples"].unbind()
seen = film[0, :4, :, 0, 0]
assert torch.allclose(seen[:, 0], a[-1, 0, 0, 0].expand(4), atol=1e-4) and torch.allclose(seen[:, -3:].T.flatten(), b[:12, 0, 0, 0], atol=1e-4), "the model's first and last pictures"
mask = latent["noise_mask"].unbind()[1][0, 0]
begins, still = (1 + latent[I.OWN].new) / 12.5, (mask == 0).nonzero().flatten()
gap = still[still.diff().argmax()], still[still.diff().argmax() + 1]
assert int(gap[0]) + 1 == round(44100 / 12.5) // 1024 and 0 <= int(gap[1]) * 1024 / 44100 - begins < 1024 / 44100 and still[-1] == len(mask) - 1, (gap, begins)
at = round((int(gap[1]) * 1024 / 44100 - begins) * 44100)
assert torch.allclose(voice[0, :, gap[1]:gap[1] + 5].T, encode(None, None, tone(4)["waveform"][0][:, at:at + 5 * 1024], None), atol=2e-3), "the next clip's sound is where its pictures are"
check("a loop", a, None, tone(3.2))
check("the same clip twice is a loop", a, a, tone(3.2))
check("only the new part", a, b, tone(3.2), tone(4), result=B.PART)
check("only the new part of a loop", a, None, tone(3.2), result=B.PART)
check("without sound", a, b)
check("sound only before", a, b, tone(3.2))
check("sound only after", a, b, None, tone(4))
check("another size and rate", a, Video(clip(96, 256, 256), tone(4, 48000), 24.), tone(3.2))
check("two VIDEOs", Video(clip(96), tone(4, 48000), 24.), Video(clip(150), tone(5, 48000), 30.))
check("25 fps", clip(127), clip(60), tone(5.08), tone(2.4), 25., 25.)
check("a rate of its own", a, b, tone(3.2), tone(4), model_fps=16.)
check("one picture each", clip(1), clip(1) + .5, seconds=1.)
check("short", clip(3), clip(2), tone(.24), tone(.16), seconds=.1)
check("no memory", a, b, tone(3.2), tone(4), memory_seconds=0.)
check("long views", a, b, tone(3.2), tone(4), next_seconds=30., memory_seconds=60.)
assert len(check("three prompts", a, b, n=3)[1]) == 3 == len(check("a batch", a, b, batch_size=3)[1])
frames = Decode().decode([run(Bridge().make(a, Vae, 3., next_video=b, match_colors=False)[0], sampler="heun")[0]], [Vae])[0][0]
assert torch.equal(frames[:40], a) and torch.equal(frames[-50:], b)   # another sampler

# the tones of the new part pass from those of the first clip into those of the next
scene = torch.nn.functional.interpolate(torch.rand(1, 3, 8, 14), size=(128, 224), mode="bilinear")[0].movedim(0, -1) * .7 + .1
new = scene.expand(20, -1, -1, -1).clone()
B.even(new, scene * .97, scene * 1.03, 4)
assert (new[0] - scene * .97).abs().mean() < .004 > (new[-1] - scene * 1.03).abs().mean() and new.mean((1, 2, 3)).diff().min() > -1e-3
B.even(new[:1], scene, scene, 4)
B.even(new[:0], scene, scene, 4)
print("all right")
