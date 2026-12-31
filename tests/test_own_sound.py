"""The user's own sound comes back from Decode sample for sample, whichever way the clip took, and fades into the model's sound without a click. Where it can't, the log says so.
python tests/test_own_sound.py COMFYUI [ear_vae.pyt], without a card. With the sound model's file, also: the original starts at the same moment as the decoded sound"""
import asyncio, importlib, json, logging, math, os, sys, tempfile
ROOT, COMFY, FILE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None
os.environ["MAGI2_KEEP"] = "0"                                                  # the stand-ins must not end up in the user's folder
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
PACK = O.__package__.rsplit(".", 1)[0]
N = importlib.import_module(PACK + ".nodes")
I, S, V, A, G, F, X = (importlib.import_module(O.__package__ + "." + name) for name in ("inputs", "settings", "ear_vae", "alisson", "generations", "frames", "rescue"))
import comfy.samplers, folder_paths
from comfy.nested_tensor import NestedTensor
from comfy_extras import nodes_custom_sampler as C, nodes_lt as LT
from safetensors import safe_open
from safetensors.torch import save_file

real = V.encode, V.decode
O._part = I._part = N._part = lambda name, what: FILE or name
torch.manual_seed(5)
said = []


class Hear(logging.Handler):
    def emit(self, record):
        said.append(record.getMessage())


log = logging.getLogger("MAGI-2 Home")
log.addHandler(Hear()); log.setLevel(logging.INFO)


# stand-ins: a sound model that is not exact, a picture decoder without pictures, a session that keeps what it is given as steps.sample() does
def encode(file, stats, wave, device, interrupt=None):
    return wave[:, :wave.shape[1] // 1024 * 1024].reshape(2, -1, 32, 32).mean(-1).movedim(0, 1).flatten(1) * 4


def decode(file, stats, sound, device, interrupt=None):
    return (sound.reshape(len(sound), 2, 32).movedim(1, 0).flatten(1).repeat_interleave(32, 1) / 4 * .9)[None]


V.encode, V.decode = encode, decode
F.decode = lambda vae, latent, check, progress: (torch.zeros(4 * latent.shape[2] - 3, 16, 16, 3), None)


class Session:
    numbers = None
    def run(self, text, noise=None, drive=None, frames=None, sound=None, **k):
        if drive is not None:
            return drive(lambda which, video, heard, a, b: (video * .1, heard * .1))
        out = []
        for v, s in noise if isinstance(noise, list) else [noise]:
            v, s = v.float().clone(), s.float().clone() * .2
            for i, frame in (frames or {}).items():
                v[:, i:i + 1] = frame
            if sound is not None:
                s[:len(sound)] = sound
            out.append((v, s))
        return out


class Home:
    screen = None

    def _begin(self, *a, **k):
        return Session(), {}

    def _end(self, session):
        return "report"


class Vae:
    latent_channels = 48
    encode = staticmethod(lambda x: torch.zeros(1, 48, (len(x) + 3) // 4, x.shape[1] // 16, x.shape[2] // 16))


text = lambda n=1: [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None, **({O.TEXTS: [torch.rand(6, 5120) for _ in range(n)]} if n > 1 else {})}]]
make = lambda seconds=5., fps=12.5, **more: O.MAGI2HomeEmptyLatent().make(192, 128, seconds, fps, **more)[0]
picture = torch.rand(1, 128, 192, 3)


def sound(seconds, rate=44100, channels=2):
    """Tones that differ in every channel and stop in full swing, with a beginning that can be recognised."""
    t = torch.arange(round(seconds * rate)) / rate
    return dict(waveform=torch.stack([.4 * torch.sin(2 * math.pi * (220 + 110 * c) * t + 1) + .2 * torch.sin(2 * math.pi * (3 + c) * t * t) for c in range(channels)])[None], sample_rate=rate)


def ours(node, latent, **more):
    node.home = Home()
    advanced = isinstance(node, O.MAGI2HomeKSamplerAdvanced)
    seed = dict(noise_seed=1, add_noise="enable", cfg=1., start_at_step=0, end_at_step=10000, return_with_leftover_noise="disable", bits="auto", video_shift=O.SHIFT, audio_shift=O.SOUND_SHIFT) if advanced else dict(seed=1, denoise=1.)
    return node.sample(**{**dict(model={}, steps=3, sampler_name="euler", scheduler="simple", positive=text(), latent_image=latent, quality="balanced"), **seed, **more})


def comfy_model():
    return O.sampling_model({}, "balanced", "auto", O.SOUND_SHIFT, Home())


def ksampler(latent, sampler="euler", **more):
    return nodes.common_ksampler(comfy_model(), 1, 3, 1., sampler, "simple", text(), text(), latent, **more)[0]


def custom(latent):
    model = comfy_model()
    guider = C.BasicGuider.execute(model, text())[0]
    return dict(noise=C.RandomNoise.execute(1)[0], guider=guider, sampler=C.KSamplerSelect.execute("euler")[0], sigmas=C.BasicScheduler.execute(model, "simple", 3, 1.)[0], latent_image=latent)


def together(sampler, inputs):
    return [one.make(Home()) for one in (sampler(inputs).split())]


def decoded(samples, **more):
    """Decode as the workflow calls it -> [(wave [2, n], rate, seconds of picture)], and what the log said."""
    said.clear()
    pictures, waves, fps = N.MAGI2HomeDecode().decode([samples], [Vae], **{k: (v,) for k, v in more.items()})
    out = []
    for p, w, f in zip(pictures, waves, fps):
        assert w["waveform"].shape == (1, 2, round(len(p) * w["sample_rate"] / f)), (w["waveform"].shape, len(p), f)
        out.append((w["waveform"][0], w["sample_rate"], len(p) / f))
    return out, " ".join(said)


def loud(x):
    return x.square().mean().sqrt().item()


def same(name, samples, given, clips=1, start=0., **more):
    """Every clip holds the given sound sample for sample, then a fade without a click."""
    found, line = decoded(samples, **more)
    assert len(found) == clips and "own sound, unchanged" in line, (name, len(found), line)
    want = given["waveform"][0].expand(2, -1)
    for wave, rate, seconds in found:
        a = round(start * rate)
        n = min(want.shape[1], wave.shape[1] - a)
        assert rate == given["sample_rate"] and torch.equal(wave[:, a:a + n], want[:, :n]) and not wave[:, :a].any(), name
        after = wave[:, a + n:]
        if after.shape[1] > .1 * rate:
            fade, jump = round(I.FADE * rate), wave.diff(dim=1).abs()
            usual, model = jump[:, a:a + n - 1].max(), jump[:, a + n + fade:].max()
            assert jump[:, a + n - 1] .max() <= usual and jump[:, a + n - 1:a + n + fade].max() <= usual + model * 1.01, (name, "a click")
            quarter = fade // 4                                      # as loud as what it comes from, then as what it goes to
            assert loud(after[:, :quarter]) > .6 * loud(want[:, n - quarter:n]) and torch.isfinite(after).all() and after[:, fade:].any(), (name, "the fade")
    print("the same, sample for sample:", name)


def other(name, samples, word, given, **more):
    found, line = decoded(samples, **more)
    assert word in line, (name, line)
    for wave, rate, _ in found:
        n = min(wave.shape[1], given["waveform"].shape[-1])
        assert rate == 44100 and not torch.equal(wave[:, :n], given["waveform"][0][:, :n]), name
    print("decoded, and the log says so:", name)


simple, advanced = O.MAGI2HomeKSampler, O.MAGI2HomeKSamplerAdvanced
short, whole, long = sound(3), sound(5.2), sound(9)

# every sampler, both outputs
latent, (samples,), _ = ours(simple(), make(guide_audio=short))
for name, x in (("Sampler, latent", latent), ("Sampler, samples", samples)):
    same(name, x, short)
wave = decoded(latent)[0][0][0]
plain = decode(None, None, samples[1], None)[0]
assert torch.equal(wave[:, 3 * 44100 + round(I.FADE * 44100):], plain[:, 3 * 44100 + round(I.FADE * 44100):wave.shape[1]])          # after the fade it is the model's own sound
same("a sound as long as the clip", ours(simple(), make(guide_audio=whole))[0], whole)
same("a sound longer than the clip", ours(simple(), make(guide_audio=long))[0], long)
latent, (samples,), _ = ours(advanced(), make(guide_audio=short))
same("Sampler (Advanced), latent", latent, short); same("Sampler (Advanced), samples", samples, short)
for sampler in ("euler", "heun", "dpmpp_2m", "res_multistep", "lcm", "euler_ancestral"):
    same(f"ComfyUI's KSampler, {sampler}", ksampler(make(guide_audio=short), sampler), short)
    same(f"Sampler, {sampler}", ours(simple(), make(guide_audio=short), sampler_name=sampler)[1][0], short)
for name, x in zip(("output", "denoised_output"), C.SamplerCustomAdvanced.execute(**custom(make(guide_audio=short)))):
    same(f"SamplerCustomAdvanced, {name}", x, short)
simple_inputs = dict(model={}, seed=1, steps=3, sampler_name="euler", scheduler="simple", positive=text(), latent_image=make(guide_audio=short), denoise=1., quality="balanced")
for name, sampler, inputs, n in (("Generation", lambda i: G.Generation(simple, i), simple_inputs, 1), ("two prompts", lambda i: G.Generation(simple, i), dict(simple_inputs, positive=text(2)), 2),
                                 ("Generation (Custom)", lambda i: G.CustomGeneration(None, i), custom(make(guide_audio=short)), 1)):
    pairs = together(sampler, inputs)
    assert len(pairs) == n
    for a, b in pairs:
        same(f"Run Together, {name}, latent", a, short); same(f"Run Together, {name}, samples", b, short)

# batches, prompts, pictures, frame rates, channels
latent, samples, _ = ours(simple(), make(guide_audio=short), positive=text(3))
same("three prompts", latent, short, 3)
for i, one in enumerate(samples):
    same(f"three prompts, clip {i + 1}", one, short)
latent = ours(simple(), make(guide_audio=short, batch_size=2))[0]
same("a batch of two", latent, short, 2); same("the second of a batch", latent, short, 1, video="2")
same("a batch of two in ComfyUI's KSampler", ksampler(make(guide_audio=short, batch_size=2)), short, 2)
for fps in (12.5, 25):
    for pictures in (dict(first_frame=picture), dict(last_frame=picture), dict(first_frame=picture, last_frame=picture)):
        empty = make(fps=fps, guide_audio=short, vae=Vae, **pictures)
        lead = empty["magi2_lead"]
        assert bool(lead) == (list(pictures) == ["last_frame"])
        latent = ours(simple(), empty)[0]
        same(f"{fps} fps with {' and '.join(pictures)}, {lead} extra frames in front", latent, short)
        same("the same with all frames kept", latent, short, start=lead / fps, drop_last_frames=False)
same("25 fps", ours(simple(), make(fps=25, guide_audio=short))[0], short)
same("one channel", ours(simple(), make(guide_audio=sound(3, channels=1)))[0], sound(3, channels=1))
six = sound(3, channels=6)
same("six channels, mixed as before", ours(simple(), make(guide_audio=six))[0], dict(waveform=I.R.stereo(six["waveform"][0])[None], sample_rate=44100))

# sample rates
for rate, length in ((48000, 3), (48000, 9), (96000, 3), (16000, 5.2), (22050, 9)):
    same(f"{rate} Hz, {length} s", ours(simple(), make(guide_audio=sound(length, rate)))[0], sound(length, rate))
for rate, length in ((16000, 3), (192000, 3), (50000, 9)):
    ((wave, now, _),), line = decoded(ours(simple(), make(guide_audio=sound(length, rate)))[0])
    n, want = min(wave.shape[1], round(length * 44100)), sound(length)["waveform"][0]
    assert now == 44100 and f"brought from {rate} to 44100 Hz" in line and (wave[:, 200:n - 200] - want[:, 200:n - 200]).abs().max() < .02, (rate, line)

# saved after an error, and files of older versions
latent, (samples,), _ = ours(simple(), make(guide_audio=sound(3, 48000), last_frame=picture, vae=Vae))
with tempfile.TemporaryDirectory() as out:
    folder_paths.set_output_directory(out)
    path = X.save(samples)
    same("Load Latent after an error", X.load(os.path.basename(path)), sound(3, 48000))
    plain = ours(simple(), make())[1][0]
    said.clear(); back = X.load(os.path.basename(X.save(plain)))
    assert back.own is None and not said
    with safe_open(path, "pt") as f:
        old, about = {k: f.get_tensor(k) for k in f.keys() if not k.startswith("magi2_own")}, json.loads(f.metadata()["magi2"])
    del about["own"]
    save_file(old, path, metadata={"magi2": json.dumps(about)})
    said.clear(); back = X.load(os.path.basename(path))
    assert "older version" in " ".join(said)
    assert decoded(back)[0][0][1] == 44100
    lost = X.load(os.path.basename(X.save(A.Samples.of(*samples[:3], own=False))))
    assert lost.own is False

# through other nodes
latent = ours(simple(), make(guide_audio=short))[0]
apart = LT.LTXVSeparateAVLatent.execute(latent)
same("Separate AV Latent and Concat AV Latent", LT.LTXVConcatAVLatent.execute(*apart)[0], short)
half = {**latent, "samples": NestedTensor([x.half() for x in latent["samples"].unbind()])}
same("a latent in 16 bits", half, short)
same("the same clip again with less denoise, its sound kept", ours(simple(), latent, denoise=.5)[0], short)
other("a node that drops unknown keys", {k: latent[k] for k in ("samples", "noise_mask")}, "did not come along", short)
empty = make(guide_audio=short)
other("such a node before the sampler", ours(simple(), {k: empty[k] for k in ("samples", "noise_mask")})[1][0], "did not come along", short)
found, line = decoded({"samples": latent["samples"]})
assert found[0][1] == 44100 and not line                              # nothing is left that could tell
free = {k: v for k, v in latent.items() if k != "noise_mask"}
for denoise in (1., .5, .1):
    other(f"sampled again with new noise for the sound, denoise {denoise}", ours(simple(), free, denoise=denoise)[0], "was changed", short)
    other(f"the same in ComfyUI's KSampler, denoise {denoise}", ksampler(free, denoise=denoise), "was changed", short)
new = ours(simple(), make())[0]
other("another sound put in its place", {**latent, "samples": NestedTensor([latent["samples"].unbind()[0], new["samples"].unbind()[1]])}, "was changed", short)

# without a sound of one's own nothing changes
for more in ({}, dict(first_frame=picture, vae=Vae)):
    latent, (samples,), _ = ours(simple(), make(**more))
    ((wave, rate, _),), line = decoded(latent)
    assert A.OWN not in latent and samples.own is None and rate == 44100 and not line and torch.equal(wave, decode(None, None, samples[1], None)[0][:, :wave.shape[1]])

# the noise that is left in after a part of the steps
first = ours(advanced(), make(guide_audio=short), end_at_step=2, return_with_leftover_noise="enable")[0]
second = ours(advanced(), first, add_noise="disable", start_at_step=2)[0]
print("two samplers, one after the other:", decoded(second)[1])

if FILE:                                                             # the real sound model: does the original start when the decoded sound does?
    V.encode, V.decode = real
    for rate in (44100, 48000, 16000):
        for lead in (0., 9 / 12.5):
            t = torch.arange(3 * rate) / rate
            beats = sum(torch.where(t >= at, torch.exp(-(t - at).clamp(min=0) * 30) * torch.sin(2 * math.pi * hz * (t - at)), torch.zeros(())) for at, hz in ((.31, 500), (.92, 900), (1.47, 300), (2.2, 1300)))
            mine = dict(waveform=.5 * torch.stack([beats, beats * .7])[None], sample_rate=rate)
            own = I.guide(mine, 5., lambda line: None, lead)
            with torch.inference_mode():
                old = V.decode(FILE, I.STATS, own.latent, "cpu")
            new, now = I.own_sound(own, own.latent, old, lead + 3)
            a, b = (I._resample(x[0].mean(0).clone(), r, 44100) for x, r in ((old, 44100), (new, now)))
            n = 2 ** 19
            match = torch.fft.irfft(torch.fft.rfft(b, n) * torch.fft.rfft(a, n).conj(), n)
            at = int(match.argmax()); at -= n * (at > n / 2)
            print(f"{rate} Hz, {lead:.2f} s in front: the original comes {at / 44.1:+.2f} ms after the decoded sound, likeness {match.max() / (a.norm() * b.norm()):.2f}")
            assert abs(at) <= 44, at
print("the user's own sound comes back unchanged wherever it can, and fades into the model's")
