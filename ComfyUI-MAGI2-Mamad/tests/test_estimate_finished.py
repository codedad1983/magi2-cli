"""The time estimate for a finished clip: size, length, frame rate, strength and what the model sees of the old clip are those of the LATENT that the node really makes.
python tests/test_estimate_finished.py COMFYUI, without a card"""
import os
source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_continue.py"), encoding="utf-8").read()
top, rest = source.split("\n# which frames, and how large\n")
exec(compile(top + "\n# stand-ins" + rest.split("\n# stand-ins")[1].split("\nold = clip(63)")[0], "test_continue.py", "exec"))      # ComfyUI, the nodes and the stand-ins

import inspect
N = sys.modules[O.__package__.rsplit(".", 1)[0] + ".nodes_estimate"]
E, M = (importlib.import_module(O.__package__ + "." + name) for name in ("estimate", "improve"))
for module in ("seconds", "bridge", "earlier"):
    module = importlib.import_module(O.__package__ + "." + module)
    if hasattr(module, "_part"):
        module._part = K._part
SAMPLER = {"class_type": "MAGI2HomeKSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "latent_image": ["3", 0], "seed": 1, "steps": 8, "sampler_name": "euler", "scheduler": "simple", "denoise": 1., "quality": "best"}}
films = {}
N._media = lambda graph, at, name: films.get(at)


def look(kind, first, after=None, **given):
    """(what the estimate finds, the LATENT) for a node with these settings. first, after: (width, height, frames, frames per second)."""
    pictures = lambda f: torch.rand(f[2], f[1], f[0], 3)
    sound = lambda f: {"waveform": torch.rand(1, 2, round(f[2] / f[3] * 44100)), "sample_rate": 44100}
    films.update({"v": (*first, first[2] / first[3]), "n": after and (*after, after[2] / after[3])})
    node = nodes.NODE_CLASS_MAPPINGS[kind]
    wires = {"next_video": pictures(after), "next_audio": sound(after), "next_fps": after[3]} if after else {}
    latent, = node().make(pictures(first), Vae, audio=sound(first), fps=first[3], **wires, **given)
    spec = node.INPUT_TYPES()
    usual = {k: v[1]["default"] if "default" in v[1] else v[0][0] for part in ("required", "optional") for k, v in spec.get(part, {}).items() if len(v) > 1 and (isinstance(v[0], (list, tuple)) or v[0] in ("INT", "FLOAT", "STRING", "BOOLEAN"))}
    call = {k: p.default for k, p in inspect.signature(node.make).parameters.items() if p.default is not p.empty}
    graph = {"3": {"class_type": kind, "inputs": {**{k: call.get(k, v) for k, v in usual.items()}, **given, "video": ["v", 0], **({"next_video": ["n", 0]} if after else {})}},
             "v": {"class_type": "LoadVideo", "inputs": {"file": "a.mp4"}}, "n": {"class_type": "LoadVideo", "inputs": {"file": "b.mp4"}}, "4": SAMPLER}
    return N.find(graph), latent


def same(kind, *films_, **given):
    found, latent = look(kind, *films_, **given)
    (video, voice), more, clip = latent["samples"].unbind()[:2], found["request"], found["clip"]
    case = kind, films_, given, clip, more
    assert (clip["width"]["value"], clip["height"]["value"]) == (video.shape[4] * 16, video.shape[3] * 16), (case, video.shape)
    assert more["latent_frames"] == video.shape[2] and clip["fps"]["value"] == O.clip_fps(video.shape[2], voice.shape[2], latent.get(O.RATE)), (case, video.shape)
    assert not any(v["from"] == "assumed" for v in clip.values()), case
    past = latent.get(K.PAST)
    near = 2 if past is None or abs(films["v"][3] / past.video_fps[0] - 1) < .05 else 2 + math.prod(past.videos[0].shape[-2:]) + 16      # at another rate, the first picture can come twice: one latent frame less
    assert abs(more.get("past", 0) - (K.R.count(past) if past is not None else 0)) <= near, (case, past is not None and K.R.count(past))
    assert more.get("strength", 1) == latent.get(M.KEY, {}).get("strength", 1), case
    wish = N._wish(found, {}, {})
    c = E.read_clip(wish)
    assert c.audio == voice.shape[2] and c.video == video.shape[2] * video.shape[3] * video.shape[4], (case, c.audio, voice.shape)
    if more.get("strength", 1) < 1:
        assert c.steps == M.count(8, more["strength"]) and abs(c.levels[0] - M.begin(latent, {}, 8, 0)[2][0][0]) < 1e-9, case
    return found, c


A, B24, LONG, SMALL = (160, 96, 63, 12.5), (214, 120, 72, 24.), (160, 96, 150, 12.5), (90, 160, 20, 25.)
for film in (A, B24, SMALL):
    for given in ({}, {"width": 192}, {"strength": .8}, {"strength": 1.}):
        same("MAGI2HomeImprove", film, **{"strength": .35, **given})
    for given in ({"shape": "9:16"}, {"shape": "1:1", "size": "the clip keeps its size"}, {"shape": "21:9", "zoom": 1.1, "height": 128}, {"shape": "4:5", "strength": .7}):
        if film is not SMALL or given["shape"] != "9:16":            # that clip has this shape already
            same("MAGI2HomeChangeShape", film, **{"strength": 1., **given})
for film in (A, B24, LONG, SMALL):
    for given in ({}, {"seen_seconds": 1.}, {"width": 128, "height": 64}, {"memory_seconds": 0.}, {"memory_seconds": 2., "memory_scale": .3, "memory_until": .5}, {"memory_scale": .05}, {"model_fps": 16.}, {"where": "before"}, {"where": "before", "memory_scale": .05}, {"where": "before", "seen_seconds": 1., "memory_seconds": 2.}):
        same("MAGI2HomeContinue", film, seconds=2., **given)
for film in (A, B24, LONG):
    for start, end in ((0., 1.), (1.3, 2.1), (2., 0.)):
        for given in ({}, {"change": "sound"}, {"seen_seconds": 1., "width": 96}):
            same("MAGI2HomeChangeSeconds", film, start=start, end=end, **given)
    for given in ({}, {"next_seconds": 2.4, "memory_seconds": 1.}, {"width": 128, "height": 96}):
        same("MAGI2HomeBridge", film, seconds=1.7, **given)
        same("MAGI2HomeBridge", film, SMALL, seconds=1.7, **given)
print("size, length, frame rate and strength are those of the LATENT, for every node that begins with a finished clip")

# the old clip beside the new one counts in its share of the steps, but wholly for the memory
found, c = same("MAGI2HomeContinue", LONG, seconds=2., memory_until=.5)
_, whole = same("MAGI2HomeContinue", LONG, seconds=2., memory_until=1.)
_, none = same("MAGI2HomeContinue", LONG, seconds=2., memory_seconds=0.)
assert whole.work - none.work == c.past and abs(c.work - none.work - c.past / 2) <= 1 and c.tokens == whole.tokens == none.tokens + c.past

# a file that cannot be read, or a value from a run: assumed, and the page says so
films["v"] = None
graph = {"3": {"class_type": "MAGI2HomeImprove", "inputs": {"video": ["v", 0], "strength": .35, "size": "as it is", "width": 0, "height": 0}}, "v": {"class_type": "LoadVideo", "inputs": {"file": ""}}, "4": SAMPLER}
assert N.find(graph)["clip"]["width"]["from"] == "assumed" and "strength" not in N.find(graph)["request"]
films["v"] = (160, 96, 63, 12.5, None)
assert N.find(graph)["clip"]["width"]["from"] == "" and N.find(graph)["also"] == ["strength 0.35"]
graph["3"]["inputs"]["strength"], graph["x"] = ["x", 0], {"class_type": "Other", "inputs": {}}
assert N.find(graph)["clip"]["width"]["from"] == "assumed"
print("ok")
