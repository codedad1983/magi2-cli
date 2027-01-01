"""'Change Shape': the new clip has the shape that was asked for, the old one lies in it pixel by pixel, and only what is around it is made. Length, frame rate and sound stay.
python tests/test_change_shape.py COMFYUI, without a card"""
import asyncio, importlib, logging, math, os, sys
from fractions import Fraction
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
K, V, F, I, M = (importlib.import_module(O.__package__ + "." + name) for name in ("continued", "ear_vae", "frames", "inputs", "improve"))
P = sys.modules[O.__package__.rsplit(".", 1)[0] + ".nodes"]
from comfy.latent_formats import Wan22
from comfy_api.latest import InputImpl, Types
Shape, Decode = (nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + name] for name in ("ChangeShape", "Decode"))
C = importlib.import_module(O.__package__ + ".change_shape")
O._part = K._part = P._part = lambda name, what: name
import comfy.model_management as mm
O._empty_card = K._empty_card = P._empty_card = lambda *a, **k: mm      # seconds each time on a busy PC, and nothing is on a card
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)

# sizes: steps of 16, the shape that was asked for, the clip's own shape in it, and no strip narrower than a latent cell
assert C.layout(1280, 720, "9:16") == (720, 1280, 720, 405) and C.layout(640, 368, "16:9", C.WHOLE)[:2] == (640, 368)
assert C.layout(1280, 720, "9:16", C.WHOLE) == (1280, 2272, 1280, 720) and C.layout(1280, 720, "21:9", C.WHOLE) == (1680, 720, 1280, 720)
for w, h in ((1280, 720), (640, 368), (854, 480), (1920, 1080), (720, 1280), (333, 777), (64, 64), (3840, 1600)):
    for shape in C.SHAPES:
        a, b = map(int, shape.split(":"))
        for size in C.SIZE:
            for zoom in (1., 1.3, 2.7, 30.):
                W, H, x, y = C.layout(w, h, shape, size, zoom)
                assert W % 16 == H % 16 == 0 and min(W, H, x, y) > 0 and not any(0 < whole - part < 16 for whole, part in ((W, x), (H, y))), (w, h, shape, size, zoom, W, H, x, y)
                assert min(W, H) < 160 or abs(W / H / (a / b) - 1) < .13, (w, h, shape, size, W, H)
                assert min(x, y) < 160 or abs(x / y / (w / h) - 1) < .02
assert C.layout(1280, 720, "9:16", width=512)[:2] == (512, 912) and C.layout(1280, 720, "9:16", width=640, height=640)[:2] == (640, 640)

# where it lies
assert C.offsets((720, 1280), (720, 405)) == [(0, 437)] and C.offsets((720, 1280), (720, 405), "top") == [(0, 0)] and C.offsets((720, 1280), (720, 405), "bottom", (0, -75)) == [(0, 800)]
assert C.offsets((720, 1280), (720, 405), "left", (50, 9999)) == [(0, 875)] and C.offsets((1680, 720), (1280, 720), "right") == [(400, 0)] and C.offsets((100, 200), (150, 80), move=(999, 0)) == [(0, 60)]
walk = torch.zeros(50, 90, 160)
for i in range(50):
    walk[i, 40:50, 20 + 2 * i:30 + 2 * i] = 1
at = C.spots(walk, 12.5)
assert abs(at[25, 0] * 160 - 75) < .01 and abs(at[:, 1] * 90 - 45).max() < .01 and (at[:, 0].diff() > 0).all() and abs(at[0, 0] * 160 - 25) < .5
gone = walk.clone(); gone[10:30] = 0
assert torch.allclose(C.spots(gone, 12.5), at) and C.spots(walk * 0, 12.5) is None and C.spots(walk[:1], 12.5).shape == (1, 2)
lefts = [x for x, _ in C.offsets((300, 600), (800, 450), at=at)]
assert lefts[0] == 0 and lefts[-1] == -(round(at[-1, 0].item() * 800 - 150)) and max(a - b for a, b in zip(lefts, lefts[1:])) <= 12 and min(a - b for a, b in zip(lefts, lefts[1:])) >= 0

# the empty edges go on with the clip's light
x = torch.zeros(2, 96, 192, 3); x[:, :, 96:] = 1
y = C.filled(x, 192, 320, 0, 112)
assert y.shape == (2, 320, 192, 3) and torch.equal(y[:, 112:208], x) and y[:, :, :40].max() < .1 and y[:, :, -40:].min() > .9 and C.filled(x, 192, 96, 0, 0) is x


# stand-ins: a latent frame holds the grey values of its pictures, a sound model that is not exact, a session that makes the clip brighter
def encode(file, stats, wave, device, interrupt=None):
    return wave[:, :wave.shape[1] // 1024 * 1024].reshape(2, -1, 32, 32).mean(-1).movedim(0, 1).flatten(1) * 4


V.encode, V.decode = encode, lambda file, stats, sound, device, interrupt=None: (sound.reshape(len(sound), 2, 32).movedim(1, 0).flatten(1).repeat_interleave(32, 1) / 4 * .9)[None]


class Vae:
    latent_channels = 48

    @staticmethod
    def encode(x):
        x = torch.nn.functional.avg_pool2d(x.float().mean(-1)[:, None], 16)[:, 0]
        out = torch.zeros(1, 48, (len(x) + 3) // 4, *x.shape[1:])
        out[0, :4, 0] = x[0]
        for i in range(1, out.shape[2]):
            out[0, :4, i] = x[4 * i - 3:4 * i + 1]
        return out


def pictures(vae, z, check, progress):
    x = torch.cat([z[0, :1, 0], z[0, :4, 1:].movedim(1, 0).flatten(0, 1)])
    return x.repeat_interleave(16, 1).repeat_interleave(16, 2)[..., None].expand(-1, -1, -1, 3).clone(), None


F.decode = pictures
seen = {}


class Session:
    numbers = None

    def run(self, text, noise=None, frames=None, sound=None, drive=None, **k):
        if drive is not None:
            seen["led by"] = "ComfyUI"
            return drive(lambda which, video, heard, a, b: (video * 0 - 5, heard * 0))
        seen.update({"led by": "us", "noise": noise})
        out = []
        for v, s in noise:
            s = s.float().clone()
            if sound is not None:
                s[:len(sound)] = sound
            out.append((v.float() * 0 + 5, s))
        return out


class Home:
    screen = None

    def _begin(self, *a, **k):
        seen.update(k)
        return Session(), {}

    def _end(self, session):
        return "report"


text = lambda n=1: [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None, **({O.TEXTS: [torch.rand(6, 5120) for _ in range(n)]} if n > 1 else {})}]]
Simple, Advanced = O.MAGI2HomeKSampler, O.MAGI2HomeKSamplerAdvanced


def sample(latent, steps=8, n=1, loras=(), node=Simple, sampler="euler", scheduler="simple", **more):
    node = node()
    node.home = Home()
    seen.clear()
    return node._run({"loras": list(loras)}, 1, steps, 1., sampler, scheduler, text(n), None, latent, **more)


def video(n, fps, w=192, h=128, seconds=None, rate=44100):
    torch.manual_seed(n)
    images = torch.rand(n, h, w, 3)
    t = torch.arange(round((seconds or 0) * rate)) / rate
    audio = dict(waveform=torch.stack([.3 * torch.sin(440 * 2 * math.pi * t), .2 * torch.sin(330 * 2 * math.pi * t)])[None], sample_rate=rate) if seconds else None
    return InputImpl.VideoFromComponents(Types.VideoComponents(images=images, audio=audio, frame_rate=Fraction(fps).limit_denominator(1001))), images, audio


make = lambda v, shape="9:16", **k: Shape().make(v, Vae, shape, **k)[0]
decode = lambda x: tuple(y[0] for y in Decode().decode([x], [Vae]))

# the clip stays pixel by pixel up to the soft edge, all around it is new; length, frame rate and sound stay
for n, fps in ((14, 12.5), (17, 24), (16, 30), (1, 12.5)):
    clip, images, audio = video(n, fps, seconds=n / fps, rate=48000)
    for shape, k in (("9:16", {}), ("21:9", dict(place="left")), ("1:1", dict(place="bottom")))[:3 if fps == 12.5 else 1]:
        latent = make(clip, shape, size=C.WHOLE, soft_edge=16, **k)
        assert "Paints what is missing" in latent[I.NOTES][-1] and "of the picture is new" in latent[I.NOTES][-1]
        made, _, _ = sample(latent)
        assert seen["led by"] == "ComfyUI" and seen["steps"] == 8 and M.KEY not in made
        out, heard, rate = decode(made)
        W, H, w, h = C.layout(192, 128, shape, C.WHOLE)
        (left, top), = C.offsets((W, H), (w, h), k.get("place", "middle"))
        assert out.shape == (n, H, W, 3) and abs(rate - fps) < .001, (n, fps, shape, out.shape, rate)
        inside, new = out[:, top:top + h, left:left + w], torch.ones(H, W, dtype=bool)
        new[top:top + h, left:left + w] = False
        if (w, h) == (192, 128):
            assert torch.equal(inside[:, 16:-16, 16:-16], images[:, 16:-16, 16:-16]), (n, fps, shape)
        begin = torch.cat(list(C.Canvas(clip, 0, shape, C.WHOLE, 1., k.get("place", "middle")).pieces()))
        assert begin.shape == out.shape and (out[:, new] - begin[:, new]).abs().mean() > .5                      # new, not the filling
        if n > 1:
            assert torch.equal(heard["waveform"], audio["waveform"][..., :heard["waveform"].shape[-1]])

# where the clip touches the border, nothing is made again
clip, images, audio = video(13, 12.5, seconds=1.04)
out = decode(sample(make(clip, size=C.WHOLE, soft_edge=16))[0])[0]
W, H, w, h = C.layout(192, 128, "9:16", C.WHOLE)
assert (W, w) == (192, 192) and torch.equal(out[:, (H - h) // 2 + 16:(H - h) // 2 + h - 16], images[:, 16:-16])

# a cut that follows something
bright = torch.zeros(25, 128, 192, 3); mask = torch.zeros(25, 128, 192)
for i in range(25):
    bright[i, 56:72, 30 + 5 * i:42 + 5 * i] = 1; mask[i, 56:72, 30 + 5 * i:42 + 5 * i] = 1
out = decode(sample(make(bright, fps=12.5, audio=audio, size="as the clip", zoom=2., follow=mask, soft_edge=2))[0])[0]
_, H, W, _ = out.shape
where = [(out[i, H // 2, :, 0] > .5).nonzero().float().mean().item() / W for i in range(25)]
assert all(.3 < x < .7 for x in where[5:20]) and all(0 < x < 1 for x in where), where
assert "Raise zoom" in make(clip, follow=mask)[I.NOTES][-1] and "is empty" in make(clip, zoom=2., follow=mask * 0)[I.NOTES][-1]

# all else that a sampler can be asked
assert len(sample(make(clip, batch_size=2))[0]["samples"].unbind()[0]) == 2 and len(sample(make(clip), n=3)[1]) == 3
assert len(decode(sample(make(clip, strength=1., soft_edge=2))[0])[0]) == 13 and seen["led by"] == "ComfyUI"
for more in (dict(sampler="heun"), dict(sampler="res_multistep"), dict(scheduler="beta"), dict(steps=16)):
    assert len(decode(sample(make(clip, "1:1"), **more)[0])[0]) == 13
assert not torch.equal(decode(sample(make(clip, sound="new"))[0])[1]["waveform"], audio["waveform"])
assert make(clip, width=320, height=640)["samples"].unbind()[0].shape[-2:] == (40, 20)
for k in (dict(zoom=50.), dict(shape="16:9", width=192, height=128)):
    try:
        make(clip, **k); assert False
    except Exception as e:
        assert "Nothing is missing" in str(e), e
print("a clip gets another shape: it stays pixel by pixel, what is around it is new, a cut follows what the mask shows")
