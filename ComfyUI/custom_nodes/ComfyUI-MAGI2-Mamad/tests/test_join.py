"""Join Clips: exact lengths, every frame and sample unchanged with 'cut', transitions, loudness, clips of other sizes, rates and programs, few frames in the RAM.
python tests/test_join.py            the arithmetic and the sound, without torch
python tests/test_join.py COMFYUI    everything, without a card. With a folder behind it, the videos stay there"""
import importlib.util, os, sys, tempfile
from fractions import Fraction as F
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("join_alone", os.path.join(ROOT, "engine/join.py"))
J = importlib.util.module_from_spec(spec); sys.modules["join_alone"] = J; spec.loader.exec_module(J)

# seconds per clip
assert J.numbers("", 3) == [0, 0, 0] and J.numbers("0.5", 3) == [.5] * 3 and J.numbers("0.5, 0, 1", 4) == [.5, 0, 1, 0] and J.numbers("1\n2", 2) == [1, 2]
for wrong in ("a", "-1", "nan"):
    try:
        J.numbers(wrong, 2)
        raise SystemExit(f"{wrong} was taken")
    except ValueError:
        pass

# lengths
R = F(24000, 1001)
some = J.plan([(100, R), (50, R), (77, R)], R, "cut", 1, [0] * 3, [0] * 3)
assert [(p.start, p.frames, p.first) for p in some] == [(0, 100, 0), (100, 50, 0), (150, 77, 0)]
some = J.plan([(100, F(25)), (100, F(25)), (20, F(25))], F(25), "dissolve", 1, [0, 1, 0], [0, 1, 0])
assert [(p.start, p.frames, p.first, p.fade_in, p.fade_out) for p in some] == [(0, 100, 0, 0, 25), (75, 50, 25, 25, 10), (115, 20, 0, 10, 0)]
some = J.plan([(100, F(25)), (60, F(30))], F(25), "through black", 1, [0] * 2, [0] * 2)
assert [(p.start, p.frames, p.fade_in, p.fade_out) for p in some] == [(0, 100, 0, 12), (100, 50, 13, 0)]
assert [some[1].source(i, F(25)) for i in (0, 1, 49)] == [0, 1, 59]
one, = J.plan([(331, F(24))], F(60), "cut", 0, [0], [.5])                   # half a second is cut off: rounding must not bring its first frame back
assert one.frames == 798 and one.source(797, F(60)) == 318
many = J.plan([(7, R)] * 5000, R, "cut", 0, [0] * 5000, [0] * 5000)          # 24 minutes: every cut on its own sample
assert sum(J.sample(p.end, R, 48000) - J.sample(p.start, R, 48000) for p in many) == round(35000 * 48000 / R) and all(a.end == b.start for a, b in zip(many, many[1:]))
assert J.rate_near(23.976, R) == J.rate_near(23.976, F(25)) == R and J.rate_near(29.97, F(25)) == F(30000, 1001) and J.rate_near(24., R) == 24 and J.rate_near(12.5, R) == F(25, 2)
unit = lambda kind, n: (n + 1).to_bytes(4, "big") + bytes([96 | kind]) + b"\5" * n                   # 5: an IDR. A key picture without one is coded again
avcc = b"\1\x64\0\x1f\xff"
assert J.starts_anew(unit(6, 9) + unit(5, 20), avcc) and not J.starts_anew(unit(6, 9) + unit(1, 20), avcc) and not J.starts_anew(b"", avcc) and not J.starts_anew(unit(5, 9), b"")
assert J.in_order(["clip10.mp4", "clip2.mp4", "Clip1.mp4"]) == ["Clip1.mp4", "clip2.mp4", "clip10.mp4"]

# loudness: a sine of 997 Hz at -23 dBFS on both channels is -23 LUFS (EBU Tech 3341), at every rate. Silence has none
tone = lambda hz, seconds, rate=48000, a=.3: (a * np.sin(np.arange(round(seconds * rate)) * 2 * np.pi * hz / rate)).astype(np.float32)[None].repeat(2, 0)
for rate in (32000, 44100, 48000, 96000):
    assert abs(J.loudness(tone(997, 5, rate, 10 ** (-23 / 20)), rate) + 23) < .1, (rate, J.loudness(tone(997, 5, rate, 10 ** (-23 / 20)), rate))
assert J.loudness(np.zeros((2, 48000), np.float32), 48000) is None and J.loudness(tone(997, .1), 48000) is not None
assert abs(J.loudness(np.concatenate([tone(997, 5, a=10 ** (-23 / 20)), np.zeros((2, 480000), np.float32)], 1), 48000) + 23) < .2   # a pause doesn't count
assert J.gain(-30, -20, tone(440, 1, a=.01)) == 10 ** .5 and J.gain(None, -20, tone(440, 1)) == 1 and abs(J.gain(-30, -20, tone(440, 1, a=.8)) * .8 - J.PEAK) < 1e-3

# the sound at a cut: no jump, every other sample unchanged. Off: all unchanged
a, b = tone(440, 1)[:, :47900], tone(300, 1)[:, 40:]
for fade in (0, 960):
    t = J.Track("cut", fade); x = np.concatenate([t.add(a, 0, 0), t.add(b, 0, 0)], 1); y = np.concatenate([a, b], 1)
    assert x.shape == y.shape and np.array_equal(x[:, :47900], y[:, :47900]) and np.array_equal(x[:, 47900 + fade:], y[:, 47900 + fade:])
    assert (np.abs(np.diff(x)).max() < .03) == bool(fade), (fade, np.abs(np.diff(x)).max())
t = J.Track("dissolve", 0); x = np.concatenate([t.add(a, 0, 4800), t.add(b, 4800, 0)], 1)
assert x.shape[1] == a.shape[1] + b.shape[1] - 4800 and np.array_equal(x[:, :43100], a[:, :43100]) and np.array_equal(x[:, 47900:], b[:, 4800:]) and np.abs(np.diff(x)).max() < .03
assert J.exactly(a, 0, 48000, 48000).shape == (2, 48000) and not J.exactly(a[:, :100], 0, 48000, 48000)[:, 100:].any()

# pictures: numbers stand for frames
flat = lambda *values: (lambda: (np.full((2, 2, 3), v, np.uint8) for v in values))
ps = J.plan([(6, F(10)), (6, F(10))], F(10), "dissolve", .3, [0] * 2, [0] * 2)
assert [int(x[0, 0, 0]) for x in J.film([flat(*[0] * 6), flat(*[200] * 6)], ps, F(10), "dissolve", lambda x: x)] == [0, 0, 0, 50, 100, 150, 200, 200, 200]
ps = J.plan([(6, F(10)), (6, F(10))], F(10), "through black", .4, [0] * 2, [0] * 2)
assert [int(x[0, 0, 0]) for x in J.film([flat(*[90] * 6), flat(*[90] * 6)], ps, F(10), "through black", lambda x: x)] == [90, 90, 90, 90, 60, 30, 30, 60, 90, 90, 90, 90]
ps = J.plan([(6, F(10)), (3, F(10))], F(10), "cut", 0, [.2, 0], [.1, 0])
assert [int(x[0, 0, 0]) for x in J.film([flat(*range(6)), flat(7, 8)], ps, F(10), "cut", lambda x: x)] == [2, 3, 4, 7, 8, 8]          # a file with fewer pictures than it says
print("lengths, sound, transitions: ok")
if len(sys.argv) < 2:
    raise SystemExit

import asyncio
COMFY, KEEP = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import av, torch
import execution, folder_paths, nodes
from comfy_api.latest import InputImpl, Types, _io
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
Node = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeJoinClips"]
M = sys.modules[Node.__module__]
NEUTRAL = dict(folder="", transition="cut", seconds=.5, frame_fit="pad", same_loudness=False, quality="high", cut_start="", cut_end="", sound_fade=0., width=0, height=0, film_fps=0., fps=12.5)
folder = KEEP or tempfile.mkdtemp()
os.makedirs(folder, exist_ok=True); folder_paths.set_temp_directory(folder)
sources = tempfile.mkdtemp()


def moving(n, w, h, seed):
    """Noise that moves, so every frame differs"""
    g = torch.Generator().manual_seed(seed)
    base = torch.nn.functional.interpolate(torch.rand(1, 3, h // 8, w // 8, generator=g), (h, w), mode="bilinear")[0].movedim(0, -1)
    return torch.stack([base.roll(3 * i, 1) for i in range(n)])


def file(name, images, fps, hz=None, rate=48000, a=.3, seconds=None):
    path = os.path.join(sources, name)
    sound = {"waveform": torch.from_numpy(tone(hz, seconds or len(images) / float(fps), rate, a))[None], "sample_rate": rate} if hz else None
    InputImpl.VideoFromComponents(Types.VideoComponents(images=images, audio=sound, frame_rate=F(fps))).save_to(path)
    return path


def run(*clips, **more):
    """As ComfyUI calls the node: every input is a list"""
    inputs = {f"clips.clip_{i}": x if isinstance(x, list) else [InputImpl.VideoFromFile(x) if isinstance(x, str) else x] for i, x in enumerate(clips, 1)}
    inputs.update({k: v if isinstance(v, list) else [v] for k, v in {**NEUTRAL, **more}.items()})
    _, _, v3 = _io.get_finalized_class_inputs(Node.INPUT_TYPES(), {k: None for k in inputs})
    v3["hidden_inputs"] = {}
    result, = asyncio.run(execution._async_map_node_over_list("test", "1", Node, inputs, "EXECUTE_NORMALIZED", v3_data=v3))
    video = result.result[0]
    print(more, os.path.basename(video.get_stream_source()), f"{os.path.getsize(video.get_stream_source()) / 1e6:.2f} MB")
    return video.get_stream_source()


def stored(path):
    """The pictures as the file holds them, and their times"""
    with av.open(path) as box:
        some = [(f.to_ndarray(), f.time) for f in box.decode(video=0)]
    return [x for x, _ in some], [t for _, t in some]


def heard(path):
    x = InputImpl.VideoFromFile(path).get_components().audio
    return (x["waveform"][0].numpy(), x["sample_rate"]) if x else None


same = lambda a, b: len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
one, two, three = file("one.mp4", moving(38, 320, 192, 1), 12.5, 440), file("two.mp4", moving(25, 320, 192, 2), 12.5, 880), file("three.mp4", moving(30, 320, 192, 3), 12.5)
P = {p: stored(p)[0] for p in (one, two, three)}

# made alike: put behind each other as they are, in both qualities. The times are even, the sound is as long as the pictures
for quality in ("high", "lossless"):
    x = run(one, two, three, quality=quality)
    pictures, times = stored(x)
    assert same(pictures, P[one] + P[two] + P[three]), quality
    assert max(abs(t - i / 12.5) for i, t in enumerate(times)) < 1e-3, times[:5]
    wave, rate = heard(x)
    assert abs(wave.shape[1] / rate - 93 / 12.5) < .03, wave.shape
assert np.array_equal(wave[:, :38 * 3840], J.exactly(heard(one)[0], 0, 38 * 3840, 48000)) and np.array_equal(wave[:, 38 * 3840:63 * 3840], J.exactly(heard(two)[0], 0, 25 * 3840, 48000)) and not wave[:, 63 * 3840:].any()

# cut off at the ends, without loss: every other frame and sample stays
x = run(one, two, quality="lossless", cut_start="0.4, 0", cut_end="0, 0.8")
assert same(stored(x)[0], P[one][5:] + P[two][:15])
wave = heard(x)[0]
assert wave.shape[1] == 48 * 3840 and np.array_equal(wave[:, :33 * 3840], J.exactly(heard(one)[0][:, 5 * 3840:], 0, 33 * 3840, 48000))
print("bit for bit: ok")

# pictures from Decode, another size, rate and program, silence in the middle
x = run([moving(25, 320, 192, 5), moving(50, 320, 192, 6)], audio=[{"waveform": torch.from_numpy(tone(440, 2, 44100))[None], "sample_rate": 44100}, {"waveform": torch.from_numpy(tone(660, 2, 44100))[None], "sample_rate": 44100}], fps=[12.5, 25.])
wave, rate = heard(x)
hz = lambda a, b: 0 if np.abs(w := wave[0, round(a * rate):round(b * rate)]).max() < .01 else round(np.abs(np.fft.rfft(w)).argmax() * rate / len(w))
assert len(stored(x)[0]) == 50 and rate == 44100 and (hz(.2, 1.8), hz(2.2, 3.8)) == (440, 660)
tall = file("tall.webm", moving(48, 192, 320, 7), 24, 880, 48000)
for how in ("pad", "crop"):
    x = run(one, three, tall, frame_fit=how)
    images, (wave, rate) = InputImpl.VideoFromFile(x).get_components().images, heard(x)
    assert images.shape[:3] == (38 + 30 + 25, 192, 320) and (images[-1, :, :60].max() < .05) == (how == "pad"), how
    assert hz(.2, 2.9) == 440 and hz(3.1, 5.4) == 0 and hz(5.6, 7.3) == 880, how

# a file that doesn't begin at 0: its sound begins with its first picture
late = os.path.join(sources, "late.ts")
with av.open(late, "w", format="mpegts") as box:
    v, s = box.add_stream("libx264", rate=25), box.add_stream("aac", rate=48000, layout="stereo")
    v.width, v.height, v.pix_fmt = 320, 192, "yuv420p"
    for i, p in enumerate(moving(50, 320, 192, 11)):
        f = av.VideoFrame.from_ndarray(p.mul(255).byte().numpy(), format="rgb24"); f.pts, f.time_base = i + 250, F(1, 25)
        box.mux(v.encode(f))
    for i in range(0, 96000, 1024):
        part = np.ascontiguousarray(tone(440, 2)[:, i:i + 1024]); f = av.AudioFrame.from_ndarray(part, format="fltp", layout="stereo")
        f.sample_rate, f.pts, f.time_base = 48000, i + 480000, F(1, 48000)
        box.mux(s.encode(f))
    box.mux(v.encode(None)); box.mux(s.encode(None))
assert J.Film(late).begin > 9
x = run(late, one)
wave, rate = heard(x)
assert np.abs(wave[0, round(.06 * rate):round(.2 * rate)]).max() > .2 and hz(.1, 1.9) == 440 and len(stored(x)[0]) == 50 + 76

# a phone's video: held upright, with uneven frame times. A flash and a beep at 3 s stay together
import shutil, subprocess
if shutil.which("ffmpeg"):
    flat_file, phone = os.path.join(sources, "flat.mp4"), os.path.join(sources, "phone.mp4")
    ff = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)
    ff("-f", "lavfi", "-i", "color=red:s=320x192:r=30:d=4,drawbox=w=160:h=192:color=blue:t=fill,drawbox=color=white:t=fill:enable='gte(t,3)',select='if(lt(t,2),not(mod(n,3)),1)'", "-f", "lavfi", "-i", "sine=880:r=48000:d=4,volume='if(lt(t,3),0,4)':eval=frame",
       "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", flat_file)
    ff("-display_rotation", "90", "-i", flat_file, "-c", "copy", phone)
    f = J.Film(phone)
    print(f"phone: {len(f.packets)} pictures, taken as {f.count} at {float(f.fps):.2f}, turned {f.turn} times")
    assert f.times and f.turn and abs(f.count / f.fps - 4) < .1
    x = run(phone, one, film_fps=30.)
    images, (wave, rate) = InputImpl.VideoFromFile(x).get_components().images, heard(x)
    assert images.shape[1:3] == (320, 192)
    flash, beep = int((images[:, 160, 96].min(-1).values > .8).int().argmax()) / 30, int((np.abs(wave[0]) > .1).argmax()) / rate
    print(f"flash {flash:.3f} s, beep {beep:.3f} s")
    assert abs(flash - 3) < .06 and abs(flash - beep) < .06
    theirs = InputImpl.VideoFromFile(phone).get_components().images[0]                       # ComfyUI turns it in the same way
    for y, x in ((40, 96), (280, 96)):                              # the middle of the red and of the blue half
        assert (images[0, y, x] - theirs[y, x]).abs().max() < .06, ("turned the wrong way", images[0, y, x], theirs[y, x])

# pictures from Decode, lossless: neighbouring pixels keep their colours
stripes = torch.zeros(5, 192, 320, 3); stripes[:, :, ::2, 0] = 1; stripes[:, :, 1::2, 2] = 1
assert (InputImpl.VideoFromFile(run([stripes], quality="lossless")).get_components().images - stripes).abs().max() < .02

# a typed rate that is the clip's own: not coded again
ntsc = file("ntsc.mp4", moving(24, 320, 192, 12), R, 440)
assert same(stored(run(ntsc, ntsc, film_fps=23.976))[0], stored(ntsc)[0] * 2)

# transitions
x = run(one, two, transition="dissolve", seconds=.8)
wave, rate = heard(x)
assert len(stored(x)[0]) == 53 and abs(wave.shape[1] / rate - 53 / 12.5) < .03 and hz(.1, 2.2) == 440 and hz(3.1, 4.2) == 880
x = run(one, two, transition="through black", seconds=.8)
light = [float(p.mean()) for p in InputImpl.VideoFromFile(x).get_components().images]
assert len(light) == 63 and max(light[37], light[38]) < .15 < .4 < min(light[32], light[44]), light[30:46]

# one loudness, that of the first with sound
loud, quiet = file("loud.mp4", moving(25, 320, 192, 8), 12.5, 440, a=.4), file("quiet.mp4", moving(25, 320, 192, 9), 12.5, 440, a=.15)
wave, rate = heard(run(three, loud, quiet, same_loudness=True))
level = [J.loudness(wave[:, round(a * rate):round(b * rate)], rate) for a, b in ((2.5, 4.3), (4.5, 6.3))]
assert abs(level[0] - level[1]) < .3, level

# a clip that ComfyUI has cut, a sound that begins late, a folder, one clip alone
x = run([InputImpl.VideoFromFile(one, start_time=.8, duration=1.6)], quality="lossless")
assert same(stored(x)[0], P[one][10:30]) and heard(x)[0].shape[1] == 20 * 3840
clips = tempfile.mkdtemp()
for name, p in (("clip10.mp4", two), ("clip2.mp4", one)):
    os.symlink(p, os.path.join(clips, name))
assert same(stored(run(folder=clips))[0], P[one] + P[two]) and same(stored(run(three, folder=clips))[0], P[three] + P[one] + P[two])
assert Node.fingerprint_inputs([clips]) == Node.fingerprint_inputs([clips]) != Node.fingerprint_inputs([sources])
with open(os.path.join(clips, "clip3.mp4"), "wb") as f: f.write(b"no video")      # a broken one in the folder is left out, and the others keep their own numbers
assert same(stored(run(folder=clips, cut_start="0, 9, 0"))[0], P[one] + P[two])
os.remove(os.path.join(clips, "clip3.mp4"))
for wrong in (dict(folder="/not/there"), {}, dict(folder=clips, cut_start="9")):
    try:
        run(**wrong)
        raise SystemExit(f"{wrong} was taken")
    except M.SetupError as error:
        print("says:", error)

# 'Save Video' takes both kinds
for quality in ("high", "lossless"):
    source, target = run(one, two, quality=quality, transition="dissolve"), os.path.join(folder, f"saved_{quality}.mp4")
    InputImpl.VideoFromFile(source).save_to(target)
    assert same(stored(target)[0], stored(source)[0]) and heard(target) is not None, quality

# a long film: never more than a few frames in the RAM
long = file("long.mp4", moving(20, 1280, 720, 4).repeat(8, 1, 1, 1), 25, 440)
import gc; gc.collect()
now = lambda: int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e6
start, most, tick = now(), [0.], M.J.Writer.picture
M.J.Writer.picture = lambda self, frame: (tick(self, frame), most.append(max(most.pop(), now() - start)))[0]
run(*[long] * 3, transition="dissolve")
M.J.Writer.picture = tick
print(f"456 frames of 1280 x 720: {most[0]:.0f} MB more in the RAM, all frames as pictures would be {456 * 1280 * 720 * 12 / 1e6:.0f} MB")
assert most[0] < 1200
print("all ok")
