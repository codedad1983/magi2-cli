"""Cut Clip: seconds, loop points, speed and sound. python tests/test_cut.py: the arithmetic, without torch. python tests/test_cut.py COMFYUI: the node too."""
import importlib.util, os, sys, tempfile
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("cut_alone", os.path.join(ROOT, "engine/cut.py"))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)

assert C.chosen(100, 25., 0, 0) == (0, 100) and C.chosen(100, 25., 1, 3) == (25, 75) and C.chosen(100, 25., 1, 9) == (25, 100) and C.chosen(100, 25., 3.99, 0) == (99, 100) and C.chosen(100, 25., 1, 1.001) == (25, 26)
for wrong in ((4, 0), (2, 2), (3, 1)):
    try:
        C.chosen(100, 25., *wrong)
    except ValueError as e:
        assert "Set '" in str(e)
    else:
        raise AssertionError(wrong)


# a loop: a light that goes round every 40 frames, with grain
def round_and_round(n, period=40, size=(36, 64), grain=.02):
    y, x = np.mgrid[:size[0], :size[1]]
    turn = np.arange(n) * 2 * np.pi / period
    out = np.exp(-((x - 32 - 20 * np.cos(turn)[:, None, None]) ** 2 + (y - 18 - 12 * np.sin(turn)[:, None, None]) ** 2) / 30)
    return np.clip(out[..., None].repeat(3, 3) + np.random.default_rng(1).normal(0, grain, (n, *size, 3)), 0, 1).astype(np.float32)


clip = round_and_round(100)
for lead in (0, 10):
    a, b, jump = C.loop_point(C.small(clip), 0, 100, 25, lead)
    assert b - a == 80 and a >= lead and jump < 1.5, (a, b, jump)
assert C.loop_point(C.small(clip), 0, 60, 0)[:2] == (0, 60) and C.loop_point(C.small(clip), 0, 60, 0)[2] > 2           # nothing may move: as chosen, and the jump is told
swing = clip[np.abs((np.arange(100) + 20) % 40 - 20)]                                                                   # there and back: the same place in the other direction is no loop point
a, b, jump = C.loop_point(C.small(swing), 0, 100, 25)
assert (b - a) % 40 == 0 or min(a % 20, 20 - a % 20) <= 1, (a, b, jump)
still = np.ones((50, 36, 64, 3), np.float32) * .5
assert C.loop_point(C.small(still), 0, 50, 10) == (0, 49, 0.)
for n in (1, 2, 3, 5):
    a, b, _ = C.loop_point(C.small(clip[:n]), 0, n, 25, 3)
    assert 0 <= a < b <= n, (n, a, b)
assert C.small(np.zeros((2, 720, 1280, 3), np.float32)).shape == (2, 18, 32, 3) and C.small(np.zeros((2, 8, 8, 3), np.float32)).shape == (2, 8, 8, 3)

# speed: the length changes, the pitch doesn't
rate, t = 48000, np.arange(96000) / 48000
tone = (.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)[None].repeat(2, 0)
pitch = lambda x: np.argmax(np.abs(np.fft.rfft(x[0] * np.hanning(x.shape[1])))) * rate / x.shape[1]
for speed in (.25, .5, .8, 1.25, 2., 3.):
    kept, tape = C.stretched(tone, speed, rate), C.tape(tone, speed)
    assert kept.shape == tape.shape == (2, round(96000 / speed)) and kept.dtype == tape.dtype == np.float32
    assert abs(pitch(kept) - 440) < 3 and abs(pitch(tape) - 440 * speed) < 3, (speed, pitch(kept), pitch(tape))
    middle = kept[:, 4800:-4800]
    assert abs(np.sqrt((middle ** 2).mean()) - .3 / 2 ** .5) < .01 and np.abs(np.diff(middle)).max() < .03, (speed, np.sqrt((middle ** 2).mean()), np.abs(np.diff(middle)).max())
assert np.array_equal(C.stretched(tone, 1., rate), tone) and np.array_equal(C.tape(tone, 1.), tone)
knocks = np.zeros((1, 240000), np.float32)                          # short noises stay where the picture has them
for k in range(1, 20):
    knocks[0, k * 12000:k * 12000 + 2400] = np.random.default_rng(k).normal(0, .2, 2400) * np.hanning(2400)
for speed in (.5, .8, 1.5, 2.):
    x = np.abs(C.stretched(knocks, speed, rate)[0])
    for k in range(1, 20):
        near = x[int((k * 12000 - 3000) / speed):int((k * 12000 + 6000) / speed)]
        assert near.max() > .1 and abs((near * np.arange(len(near))).sum() / near.sum() - 4200 / speed) < .03 * rate, (speed, k)
for n in (0, 1, 100, 2000):
    assert C.stretched(tone[:, :n], .5, rate).shape[1] == 2 * n

# the sound of a part
assert np.array_equal(C.sound(tone, rate, 25., 0, 50, 50), tone)     # nothing cut: every sample as it was
part = C.sound(tone, rate, 25., 10, 30, 50)
assert part.shape == (2, 38400) and np.array_equal(part[:, 240:-240], tone[:, 19200 + 240:57600 - 240]) and abs(part[:, 0]).max() < .01 and abs(part[:, -1]).max() < .01
noise = np.cumsum(np.random.default_rng(2).normal(0, .003, (1, 96000)), 1).astype(np.float32)
for speed in (1., .5, 2.):
    x = C.sound(noise, rate, 25., 10, 40, 50, speed, True, C.BLEND, 5)
    assert x.shape == (1, round(57600 / speed)) and abs(x[0, -1] - x[0, 0]) < .05, (speed, x.shape, x[0, -1], x[0, 0])               # goes on from its end to its start
assert C.sound(tone[:, :48000], rate, 25., 0, 50, 50).shape == (2, 96000)                                              # a sound that ends too early: silence
assert C.sound(tone, rate, 25., 0, 50, 50, 1., True, C.CUT).shape == (2, 96000)
print("seconds, loops, speed and sound are right")
if len(sys.argv) < 2:
    raise SystemExit

os.chdir(sys.argv[1]); sys.path[:0] = [sys.argv[1], os.path.dirname(ROOT)]; sys.argv = ["main.py", "--cpu"]
import comfy.options; comfy.options.enable_args_parsing()
import torch
from comfy_api.latest import InputImpl, Types
node = __import__(os.path.basename(ROOT) + ".cut_node", fromlist=["x"]).MAGI2HomeCutClip()
images, sound = torch.from_numpy(clip), {"waveform": torch.from_numpy(np.tile(tone, 2))[None], "sample_rate": rate}
v, i, s, f = node.make(images, 0, 0, audio=sound, fps=25.)
assert torch.equal(i, images) and torch.equal(s["waveform"], sound["waveform"]) and f == 25. and v.get_components().frame_rate == 25
v, i, s, f = node.make(images, 1, 3, speed=.5, audio=sound, fps=25.)
assert torch.equal(i, images[25:75]) and s["waveform"].shape[-1] == 4 * rate and f == 12.5
v, i, s, f = node.make(images, 0, 0, C.CUT, audio=sound, fps=25.)
assert len(i) == 80 and any(torch.equal(i, images[k:k + 80]) for k in range(21))
v, i, s, f = node.make(images, 0, 0, C.BLEND, fps=25.)
assert len(i) == 80 and s is None and any(torch.equal(i[:70], images[k:k + 70]) for k in range(10, 21)) and float(i.max()) <= 1
assert len(node.make(images, 1, 1.001, fps=25.)[1]) == 1
with tempfile.TemporaryDirectory() as d:                             # from a file
    big = images.repeat_interleave(4, 1).repeat_interleave(4, 2)
    InputImpl.VideoFromComponents(Types.VideoComponents(images=big, audio=sound, frame_rate=Fraction(24000, 1001))).save_to(os.path.join(d, "x.mp4"))
    source = InputImpl.VideoFromFile(os.path.join(d, "x.mp4"))
    v, i, s, f = node.make(source, 1, 2, speed=2.)
    assert len(i) == 24 and i.shape[1:] == (144, 256, 3) and abs(f - 48000 / 1001) < 1e-6 and abs(s["waveform"].shape[-1] - rate / 2) < 100 and abs(float((i - big[24:48]).mean())) < .02, (i.shape, f, s["waveform"].shape)
    v.save_to(os.path.join(d, "y.mp4"))
    assert len(InputImpl.VideoFromFile(os.path.join(d, "y.mp4")).get_components().images) == 24
    assert len(node.make(source, 0, 0, C.BLEND)[1]) == 80
try:
    node.make(images, 9, 0, fps=25.)
except Exception as e:
    assert "4.00 s long" in str(e), e
else:
    raise AssertionError("9 s of a clip of 4 s")
print("the node is right")
