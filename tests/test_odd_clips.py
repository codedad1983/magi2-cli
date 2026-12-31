"""Clips from anywhere through 'Continue Clip', 'Change Seconds', 'Bridge' and 'Improve Clip': odd sizes, any frame rate, one frame or many, no sound, mono, six channels, a sound that is too short or too long.
Whatever comes in: the old pictures stay, and pictures and sound end together.
python tests/test_odd_clips.py COMFYUI [cases] [the number of one case], without a card"""
import os, random, sys, tempfile, traceback
CASES, ONLY = int((sys.argv[2:] or ["60"])[0]), int(sys.argv[3]) if len(sys.argv) > 3 else None
source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_continue.py"), encoding="utf-8").read()
top, rest = source.split("\n# which frames, and how large\n")
exec(compile(top + "\n# stand-ins" + rest.split("\n# stand-ins")[1].split("\ndef check(name")[0], "test_continue.py", "exec"))      # ComfyUI, the nodes and the stand-ins

import comfy.model_management as mm
from comfy_api.latest import InputImpl
S, B, M = (importlib.import_module(O.__package__ + "." + name) for name in ("seconds", "bridge", "improve"))
S._part = B._part = K._part
for module in (O, K, P, S, B):
    module._empty_card = lambda *a, **k: mm
Change, Bridge, Improve = (nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + name] for name in ("ChangeSeconds", "Bridge", "Improve"))
pick = random.Random()
old_run = Session.run


def make(self, text, noise=None, frames=None, sound=None, drive=None, **k):
    """Tokens of the sound that aren't given come as NaN"""
    out = old_run(self, text, noise, frames, None, drive, **k)
    for _, s in out if drive is None and sound is not None else ():
        there = sound.isfinite().all(1)
        s[:len(sound)][there] = sound[there]
    return out


Session.run = make


def saved(images, audio, fps):
    """The clip as a file, as 'Load Video' gives it"""
    import av
    from fractions import Fraction
    path = os.path.join(tempfile.mkdtemp(), "clip.mkv")
    with av.open(path, "w") as out:
        v = out.add_stream("ffv1", rate=Fraction(fps).limit_denominator(1001))
        v.height, v.width, v.pix_fmt = images.shape[1], images.shape[2], "bgr0"
        s = out.add_stream("pcm_s16le", rate=audio["sample_rate"], layout={1: "mono", 2: "stereo", 6: "5.1"}[audio["waveform"].shape[1]]) if audio else None
        for x in images:
            out.mux(v.encode(av.VideoFrame.from_ndarray(x.mul(255).round().byte().contiguous().numpy(), format="rgb24").reformat(format="bgr0")))
        out.mux(v.encode())
        if s:
            wave = audio["waveform"][0].mul(32767).round().short()
            for i in range(0, wave.shape[1], 1024):
                f = av.AudioFrame.from_ndarray(wave[:, i:i + 1024].T.reshape(1, -1).contiguous().numpy(), format="s16", layout=s.layout.name)
                f.sample_rate, f.pts = audio["sample_rate"], i
                out.mux(s.encode(f))
            out.mux(s.encode())
    return InputImpl.VideoFromFile(path)


def any_clip():
    """(what goes into video, fps, audio, its frames)"""
    fps, n = pick.choice([8., 12.5, 24., 25., 30., 60., 24000 / 1001, 30000 / 1001, 50.]), pick.choice([1, 2, 3, 5, pick.randint(4, 60), pick.randint(4, 130)])
    h, w = pick.choice([(128, 192), (90, 160), (101, 77), (64, 64), (135, 240), (33, 47), (240, 135)])
    images, audio = clip(n, h, w), None
    if pick.random() < .7:
        audio = tone(max(.01, n / fps + pick.choice([0, 0, -.03, -.5, .5])), pick.choice([44100, 48000, 16000, 8000, 22050, 96000]), pick.choice([1, 2, 2, 6]))
    kind = pick.choice(["frames", "video", "file"])
    if kind == "frames":
        return images, fps, audio, images, kind
    if kind == "video":
        return Video(images, audio, fps), fps, None, images, kind
    return saved(images, audio, fps), fps, None, images, kind


def one(case):
    pick.seed(case)
    torch.manual_seed(case)
    video, fps, audio, images, kind = any_clip()
    n, (h, w), what = len(images), images.shape[1:3], pick.choice(["Continue", "Change", "Bridge", "Improve"])
    size = dict(zip(("width", "height"), pick.choice([(0, 0), (0, 0), (0, 0), (96, 64), (160, 0)])))
    rate, clips, match = pick.choice([0, 0, 0, 12.5, 25, 24]), pick.choice([1, 1, 2]), pick.random() < .5
    about = f"{what}, {kind}, {n} frames of {w} x {h} at {fps:g}, sound {audio and tuple(audio['waveform'].shape)}, {size}, model_fps {rate}, {clips} clips"
    more = dict(audio=audio, fps=fps, batch_size=clips, **size)
    if what == "Continue":
        seconds = pick.choice([.1, .5, 1, 2.3])
        latent, = Continue().make(video, Vae, seconds, model_fps=rate, match_colors=match, seen_seconds=pick.choice([0, .5, 1, 3]), memory_seconds=pick.choice([0, 1, 5]), frame_fit=pick.choice(["crop", "pad", "stretch"]), match_detail=pick.choice([0, .5]), **more)
        want, keep = (n + seconds * fps - 1 - fps / 12, n + seconds * fps + 1 + fps / 12), range(n)
    elif what == "Change":
        start = round(pick.uniform(0, n / fps * .8), 3)
        end = pick.choice([0, start + round(pick.uniform(.05, n / fps + .3), 2)])
        change = pick.choice(S.WHAT)
        about += f", {change} from {start} to {end}"
        latent, = Change().make(video, Vae, start, end, change=change, seen_seconds=pick.choice([0, 1, 3]), model_fps=rate, match_colors=match, **more)
        at = latent[I.OWN].at
        want, keep = (n, n), range(n) if change == S.SOUND else [*range(at.a * at.step), *range(at.b * at.step, n)]
        size = {}
    elif what == "Bridge":
        b, b_fps, b_audio, b_images, b_kind = any_clip() if pick.random() < .6 else (None, 12.5, None, None, "loop")
        about += f", {b_kind} {b_images is not None and (tuple(b_images.shape), b_fps)}"
        seconds = pick.choice([.1, 1, 2.3])
        latent, = Bridge().make(video, Vae, seconds, next_video=b, next_audio=b_audio, next_fps=b_fps, model_fps=rate, match_colors=match, memory_seconds=pick.choice([0, 1, 5]), next_seconds=pick.choice([.1, 1, 3]), **more)
        whole = n + (len(b_images) / b_fps * fps if b is not None else 0) + seconds * fps
        want, keep = (whole - 2 - fps / 6, whole + 2 + fps / 3), range(n)
    else:
        area = None if pick.random() < .4 else torch.zeros(pick.choice([1, n, 3]), *pick.choice([(h, w), (50, 70)]))
        if area is not None:
            area[:, 5:20, 5:20] = 1
        latent, = Improve().make(video, Vae, pick.choice([.2, .9]), area=area, soft_edge=pick.choice([0, 8, 32]), **more)
        want, keep = (n, n), ()
    out, samples, _ = run(latent, clips)
    images_out, sounds, rates = Decode().decode([out], [Vae])
    assert len(images_out) == len(sounds) == len(rates) == clips, "number of clips"
    for x, wave, r in zip(images_out, sounds, rates):
        assert abs(r - fps) < .01 or n == 1 and what == "Improve", f"frame rate {r}"
        assert want[0] <= len(x) <= want[1], f"{len(x)} frames, expected {want}"
        assert x.isfinite().all(), "pictures"
        s = wave["waveform"]
        assert s.isfinite().all(), f"NaN in the sound, {(~s.isfinite()).sum()} of {s.numel()} samples, the first at {(~s.isfinite()).nonzero()[0].tolist()}"
        assert s.shape[0] == 1 and s.shape[1] == 2, f"sound {tuple(s.shape)}"
        assert abs(s.shape[-1] / wave["sample_rate"] - len(x) / r) < 1.5 / wave["sample_rate"] + (1 / 25 if what == "Improve" else 0), f"{len(x) / r:.4f} s of pictures, {s.shape[-1] / wave['sample_rate']:.4f} s of sound"
        if keep and not any(size.values()):
            old, new = images[list(keep), h // 2, w // 2, 0], x[list(keep), x.shape[1] // 2, x.shape[2] // 2, 0]
            assert (old - new).abs().max() < 1 / 128, "old pictures changed"
    return about


wrong = 0
for case in range(CASES) if ONLY is None else [ONLY]:
    try:
        said = one(case)
        if ONLY is not None:
            print(said)
    except Exception as e:
        wrong += 1
        where = traceback.extract_tb(e.__traceback__)
        print(f"case {case}: {type(e).__name__}: {str(e)[:300]} | {' < '.join(f'{os.path.basename(x.filename)}:{x.lineno}' for x in reversed(where[-4:]))}", flush=True)
        if ONLY is not None:
            traceback.print_exc()
print(f"{CASES if ONLY is None else 1} clips, {wrong} wrong")
sys.exit(bool(wrong))
