"""Clips over 30 s in one go: they are told as if they took 30 s. The first four waves of time are so slow that they stay as they are, and so does everything else. python tests/test_long_times.py"""
import importlib.util, math, os, sys

import torch

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("layout", os.path.join(here, "engine", "layout.py"))
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


def times(seconds, on=True, before=None, fps=12.5):
    os.environ["MAGI2_LONG_TIMES"] = "1" if on else "0"
    frames = 1 + math.ceil(seconds * fps / 4)
    refs = type("Refs", (), dict(before=before))() if before else None
    keep, L._references = L._references, lambda *a: ([], [])
    try:
        return L.rope((frames, 4, 6), round(seconds * L.SOUND_FPS), 7, "cpu", fps, refs), frames
    finally:
        L._references = keep


for seconds in (0.4, 5, 15, 30):                                  # up to 30 s: bit for bit as before
    assert torch.equal(times(seconds)[0], times(seconds, False)[0]), seconds

for seconds, fps in ((40, 12.5), (60, 12.5), (120, 12.5), (60, 25)):
    new, frames = times(seconds, fps=fps)
    old, _ = times(seconds, False, fps=fps)
    changed = [i for i in range(96) if not torch.equal(new[:, i], old[:, i])]
    waves = [12 + w for w in range(L.WAVE, 12)]
    assert changed == waves + [48 + w for w in waves], changed    # axis 1 is the time: the sines and the cosines of eight waves
    short, few = times(30, False, fps=fps)
    ends = lambda x, n: (x[(n - 1) * 24, 12 + L.WAVE], x[(n - 1) * 24, 60 + L.WAVE])
    turn = lambda x: torch.atan2(x[:, 12 + L.WAVE], x[:, 60 + L.WAVE]) % (2 * math.pi)
    last = lambda x, n: float(torch.atan2(*ends(x, n)) % (2 * math.pi))
    assert abs(last(new, frames) - last(short, few)) < .04, "the end of the clip feels like 30 s"                 # half a latent picture
    whole, sound = turn(new)[:frames * 24:24], turn(new)[frames * 24:-7]
    at = lambda part, share: float(part[round(share * (len(part) - 1))])
    assert all(abs(at(whole, x) - at(sound, x)) < 1.5 * 2 * math.pi / frames for x in (.1, .5, .7)), "picture and sound no longer have the same time"      # about one latent picture
    assert torch.equal(new[-7:], old[-7:]), "the text has no time"

from importlib import import_module
sys.path.insert(0, here)
T = import_module("engine.long_times")
assert (T.LONG, T.KNOWN) == (L.LONG, L.KNOWN), "the prompt and the clip are told the same"

new, _ = times(20, before=15.)                                    # 15 s of memory before 20 s: 35 s in all
assert not torch.equal(new, times(20, False, before=15.)[0])
print("long times ok")
