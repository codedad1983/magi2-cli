"""'Improve Clip': the strength reaches the sampler by itself, length, frame rate and sound stay, and outside of a painted area every pixel is the old one.
python tests/test_improve.py COMFYUI, without a card"""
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
Improve, Decode = (nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + name] for name in ("Improve", "Decode"))
O._part = K._part = P._part = lambda name, what: name
import comfy.model_management as mm
O._empty_card = K._empty_card = P._empty_card = lambda *a, **k: mm      # seconds each time on a busy PC, and nothing is on a card
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)

# steps
assert [M.count(s, .35) for s in (2, 4, 6, 8, 16, 30)] == [2, 4, 4, 4, 6, 11] and M.count(8, 1) == 8 and M.count(16, .01) == 4
model, n, (video, sound), strength = M.begin({M.KEY: dict(strength=.35, sound=False)}, {"loras": []}, 8, 0)
assert n == 4 and strength == .35 and abs(video[0] - 7 * .35 / (1 + 6 * .35)) < 1e-9 and abs(sound[0] - 3 * .35 / (1 + 2 * .35)) < 1e-9 and video[-1] == sound[-1] == 0 and len(video) == len(sound) == 5
assert M.begin({M.KEY: dict(strength=.35, sound=True)}, {}, 8, 0)[2][1][0] == 1
lora = lambda **k: dict(path="x", strength=1., **k)
even = [.35 * (1 - i / 4) for i in range(5)]
assert M.loras([lora()], 8, 0, even) == [lora()] and M.loras([lora(first=5, last=None)], 8, 0, even) == [lora(first=1, last=None)]
assert M.loras([lora(first=1, last=4)], 8, 0, even) == [] and M.loras([lora(first=8, last=None)], 8, 0, even) == [lora(first=4, last=None)]
assert M.loras([lora(first=1, last=7)], 8, 0, even) == [lora(first=1, last=3)]

# sizes and areas
assert M.size_for(640, 368, "896 x 512") == (896, 512) and M.size_for(1920, 1080, "1280 x 720") == (1280, 720) and M.size_for(854, 480, "as it is") == (848, 480) and M.size_for(368, 640, "896 x 512") == (512, 896)
mask = torch.zeros(1, 128, 192); mask[:, 40:60, 50:90] = 1
soft = M.soft_area(mask, 192, 128, 192, 128, 16).float()
assert (soft[0, 40:60, 50:90] == 1).all() and soft[0, 50, 100] < 1 and soft[0, 50, 106:].max() == 0 and soft[0, :24].max() == 0 and (soft[0, 50, 89:107].diff() <= 0).all()
assert torch.equal(M.soft_area(mask, 192, 128, 192, 128, 0).float(), mask) and M.soft_area(mask, 192, 128, 384, 256, 0).shape == (1, 256, 384)
assert torch.equal(M.soft_area(mask * .7, 192, 128, 192, 128, 16), M.soft_area(mask, 192, 128, 192, 128, 16))   # painted in ComfyUI's mask editor, which leaves 30 % free
rows = M.cells(mask, 9, 3)
assert rows.shape == (1, 1, 3, 8, 12) and rows[0, 0, 1].nonzero().tolist() == [[y, x] for y in (2, 3) for x in (3, 4, 5)]
moving = torch.zeros(9, 128, 192); moving[5] = 1
assert M.cells(moving, 9, 3)[0, 0].flatten(1).amax(1).tolist() == [0, 0, 1]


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


make = lambda v, strength=.35, **k: Improve().make(v, Vae, strength, **k)[0]
decode = lambda x: tuple(y[0] for y in Decode().decode([x], [Vae]))

# length, frame rate and sound stay, with every length and rate, with and without sound
for n, fps in ((63, 12.5), (37, 12.5), (126, 25), (48, 24), (30, 30), (40, 16), (61, 60), (64, 12.5), (65, 12.5), (66, 12.5)):
    clip, images, audio = video(n, fps, seconds=n / fps, rate=48000)
    latent, (samples,), report = sample(make(clip))
    assert seen["led by"] == "us" and seen["steps"] == 4 and abs(seen["levels"][0][0] - .790) < .001 and abs(seen["fps"] - fps) < .001, seen
    assert M.KEY not in latent                                       # a second sampler doesn't take it for a clip to improve
    for x in (latent, samples):
        out, heard, rate = decode(x)
        assert len(out) == n and abs(rate - fps) < .001 and heard["sample_rate"] == 48000 and torch.equal(heard["waveform"], audio["waveform"][..., :heard["waveform"].shape[-1]]), (n, fps, len(out), rate)
clip, images, _ = video(25, 12.5)
latent = make(clip)
assert "stays silent" in latent[I.NOTES][-1] and not decode(sample(latent)[0])[1]["waveform"].any()
assert len(decode(sample(make(images, fps=25., audio=audio))[0])[0]) == 25 and len(decode(sample(make(images[:1]))[0])[0]) == 1

# what the sampler starts from: the clip and as much noise as the strength says. The sound can start from nothing
clip, images, audio = video(25, 12.5, seconds=2.)
latent = make(clip, sound="new")
clean = latent["samples"].unbind()[0].float()
sample(latent)
(v, s), = seen["noise"]
assert seen["levels"][1][0] == 1 and len(seen["levels"][1]) == 5 and abs(seen["levels"][0][0] - .790) < .001
level, given = seen["levels"][0][0], Wan22().process_in(clean)[0]
left = (v - (1 - level) * given) / level
assert abs(left.mean()) < .02 and abs(left.std() - 1) < .02 and K.AFTER in latent and abs(s.std() - 1) < .1

# what is typed in the sampler counts
sample(make(clip), denoise=.5)
assert abs(float(seen["levels"][0][0]) - 7 * .5 / 4) < .02 and seen["steps"] == 8, seen
sample(make(clip), node=Advanced, start=5)
assert seen["steps"] == 3
sample(make(clip, strength=1.))
assert seen["steps"] == 8 and seen["levels"][0][0] == 1
sample(make(clip), steps=16)
assert seen["steps"] == 6
for more in (dict(sampler="heun"), dict(sampler="dpmpp_2m"), dict(sampler="res_multistep"), dict(scheduler="beta")):
    assert len(decode(sample(make(clip), **more)[0])[0]) == 25 and .5 < float(seen["levels"][0][0]) < .95, (more, seen["levels"])

# larger, several versions, several prompts
large = make(clip, size="896 x 512")["samples"].unbind()[0].shape
assert .9 < large[-1] * large[-2] * 256 / (896 * 512) < 1.1
assert make(clip, width=320)["samples"].unbind()[0].shape[-2:] == (13, 20)
assert len(sample(make(clip, batch_size=2))[0]["samples"].unbind()[0]) == 2 and len(sample(make(clip), n=3)[1]) == 3

# an area: only there something new
area = torch.zeros(1, 128, 192); area[:, 48:80, 64:128] = 1
soft = M.soft_area(area, 192, 128, 192, 128, 32)[0]
assert (soft == 0).any()
for sound in ("keep", "new"):
    latent = sample(make(clip, area=area, sound=sound))[0]
    assert seen["led by"] == "ComfyUI" and seen["steps"] == 4, seen
    out, heard, _ = decode(latent)
    assert out.shape == images.shape and torch.equal(out[:, soft == 0], images[:, soft == 0]) and (out[:, soft == 1] - images[:, soft == 1]).abs().mean() > .5
    assert torch.equal(heard["waveform"], audio["waveform"][..., :heard["waveform"].shape[-1]]) == (sound == "keep")
own = make(clip, area=area)["magi2_own_sound"]
for made in (torch.rand(49, 128, 192, 3), torch.rand(25, 256, 384, 3)):  # made larger or smoother in between: nothing old is put in
    assert torch.equal(own.finish(made.clone(), None, 25.)[0], made)
walk = torch.zeros(25, 64, 96); walk[10:12, 10:20, 10:20] = 1         # one for each frame, at another size
out = decode(sample(make(clip, area=walk))[0])[0]
assert torch.equal(out[:10], images[:10]) and torch.equal(out[12:], images[12:]) and not torch.equal(out[10], images[10])
assert "area is empty" in make(clip, area=torch.zeros(1, 64, 64))[I.NOTES][0]
assert len(decode(sample(make(clip, area=area, size="896 x 512"))[0])[0]) == 25
print("a clip goes through the last steps once more, keeps its length and sound, and outside of an area every pixel")
