"""Clips whose frames don't come evenly, as from phones and screen recorders: every node shows them at their real times. python tests/test_steady.py COMFYUI (a folder), without a card"""
import importlib, io, os, sys
from fractions import Fraction
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path[:0] = [COMFY, os.path.dirname(ROOT)]; sys.argv[1:] = ["--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import numpy as np, torch
pack = os.path.basename(ROOT); importlib.import_module(pack)
load = lambda name: importlib.import_module(f"{pack}.{name}")
C, B, S, N, M, H = (load("engine." + n) for n in ("continued", "bridge", "seconds", "new_sound", "references", "change_shape")); P, K = load("compare_node"), load("look_node")
from comfy_api.latest import InputImpl


def film(times):
    """A file whose pictures get brighter with their time. times: of the pictures, in ms."""
    import av
    out, ms = io.BytesIO(), Fraction(1, 1000)
    with av.open(out, "w", format="mp4") as f:
        s = f.add_stream("libx264"); s.width, s.height, s.pix_fmt, s.time_base, s.codec_context.time_base = 64, 64, "yuv420p", ms, ms
        for t in times:
            x = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 20 + t // 15, np.uint8), format="rgb24"); x.pts, x.time_base = t, ms; f.mux(s.encode(x))
        f.mux(s.encode())
    return InputImpl.VideoFromFile(out)


when = lambda x: (float(x.float().mean()) * 255 - 20) * .015           # the second in the film that a picture comes from
right = lambda frames, fps, start=0.: all(abs(when(x) - start - i / fps) < .15 for i, x in enumerate(frames))
even, wild = film(range(0, 3000, 40)), film([*range(0, 1500, 20), *range(1500, 3000, 100)])
assert C.steady(even) is even and C.steady(wild) is not wild, "an even file stays what it is"
x = torch.rand(5, 8, 8, 3); assert C.steady(x) is x
s = C.steady(wild); frames = torch.cat(list(s.pieces())); assert len(frames) == 73 and right(frames, 25), "every picture at its time, the last one as long as most"
assert C.steady(s) is s and torch.equal(frames, torch.cat(list(C.pieces(s, None, 7)))) and torch.equal(frames, s.get_components().images)
for video, n in ((even, 75), (wild, 73)):
    end, fps, _ = C.read(video, None, 0, 1.); assert end.count == n and abs(fps - 25) < .5 and right(end[list(range(50, n))], 25, 2.), "Continue Clip"
    clip = B.look(video, None, 0, 1, 1, "A"); assert clip.count == n and right(torch.cat(list(C.pieces(clip.video))), 25), "New Seconds Between"
    small, seconds = N.pictures(video, 0, 64, 12.5, lambda: None); assert abs(seconds - n / 25) < .1 and all(abs(when(p) - (i + .5) / 12.5) < .15 for i, p in enumerate(small[:36])), "New Sound"
    c = P.Clip(video, 0); assert all(abs(when(torch.from_numpy(np.array(c.frame(i, 25))) / 255.) - i / 25) < .15 for i in range(n - 1)), "Compare Clips"
    x = H.Canvas(video, 0, "16:9"); assert abs(x.fps - 25) < .5 and right([p[x.H // 2 - 6:x.H // 2 + 6, x.W // 2 - 6:x.W // 2 + 6] for p in torch.cat(list(x.pieces()))], 25), "Change Shape"
    images, fps, _ = K.read(video); assert abs(fps - 25) < .5 and len(images) == n and right(images, 25), "Match Look"
print("clips with a changing frame rate are shown at their real times, all others stay as they were")
