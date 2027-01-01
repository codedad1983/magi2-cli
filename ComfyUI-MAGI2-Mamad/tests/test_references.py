"""'MAGI-2 Home References': one input per picture, video or sound, with the names that the prompt uses. Alone, with gaps, and mixed with the old node.
python tests/test_references.py COMFYUI, without a card and without weights"""
import asyncio, importlib, os, sys
from fractions import Fraction
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
from comfy_api.latest import InputImpl, Types, _io as io
Old = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeReference"]
M, R, S, T, N = (importlib.import_module(Old.__module__.removesuffix(".engine.inputs") + "." + name) for name in ("engine.many_references", "engine.references", "engine.settings", "engine.text", "nodes_estimate"))
picture = lambda v=.5, n=1: torch.full((n, 48, 64, 3), v)
sound = lambda s=3: {"waveform": torch.full((1, 2, s * 16000), .1), "sample_rate": 16000}
video = lambda s=3, own=None: InputImpl.VideoFromComponents(Types.VideoComponents(images=torch.rand(s * 10, 32, 32, 3), audio=own, frame_rate=Fraction(10)))
kinds, told = lambda b: [g.kind for g in b.groups], lambda: [str(x) for x in S.told()]
same = lambda a, b: kinds(a) == kinds(b) and all((x.image is None or (x.image == y.image).all()) and (x.video_frames is None or (x.video_frames == y.video_frames).all()) and x.video_fps == y.video_fps
                                                 and (x.audio is None) == (y.audio is None) and (x.audio is None or torch.equal(x.audio.waveform, y.audio.waveform)) for x, y in zip(a.groups, b.groups))

# the same as a chain of the old node
film, a, b = video(own=sound()), picture(.2), picture(.7)
chain = None
for more in (dict(image=a), dict(video=film), dict(audio=sound()), dict(image=b)):
    chain = Old().add(chain, **more)[0]
told()
all_ = M.gather({"ref_1": a, "ref_2": film, "ref_3": sound(), "ref_4": b, "ref_5": None})
assert same(all_, chain) and kinds(all_) == ["image", "video", "audio", "image"] and not told()
assert M.gather({f"ref_{i}": picture(i / 20) for i in (10, 2, 1, 3, 4, 5, 6, 7, 8, 9)}).groups[9].image[0, 0, 0] == round(255 / 2 + .01)           # 10 after 9
assert M.gather({"ref_1": film}, video_sound=False).groups[0].audio is None

# the names: a gap, several pictures on one input, the old node beside it
gap = M.gather({"ref_1": a, "ref_3": film, "ref_12": b})
assert kinds(gap) == ["image", "video", "image"] and gap.shown == (1, 3, 12) and not told() and not all_.shown
assert R.translated("ref_1 and ref_3, @Ref12, xref_3 a.ref_3 ref_2 @Image2 ref_31", gap) == "ref_1 and ref_2, @Ref3, xref_3 a.ref_3 ref_5 @Image2 ref_34"
assert R.translated("ref_2 ref_9", all_) == "ref_2 ref_9"
more = Old().add(gap, image=a)[0]; assert more.shown == (1, 3, 12, 13) and R.translated("ref_13", more) == "ref_4"              # the old node behind it, and before it
said = []; more = M.gather({"ref_2": b}, chain, say=said.append); assert more.shown == (2, 3, 4, 5, 6) and said == ["The references of the other node are ref_3 to ref_6 in the prompt"]
import folder_paths                                                                        # what the text encoder gets
seen = []
T.encode = lambda path, prompts, *a: seen.append((prompts, a[-1])) or [torch.zeros(3, 5120) for _ in prompts]
folder_paths.get_full_path_or_raise = folder_paths.get_full_path = lambda *a: "x"
E = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeTextEncode"].__module__]
E.encode_prompts("q", ["the woman from ref_3", "ref_2"], None, gap)
assert seen[0][0] == ["the woman from ref_2", "ref_5"] and seen[0][1] == gap.groups and told() == ["The prompt names ref_2, but nothing is connected there."]
E.encode_prompts("q", ["ref_3 ref_7 @Image2 @Video1", "@Image3 a@Image4.example"], None, all_, convert="auto")
assert seen[1][0] == ["ref_3 ref_7 figure_2 video_1", "figure_3 a@Image4.example"] and told() == ["The prompt names ref_7, @Image3, but nothing is connected there."]
E.encode_prompts("q", ["@Image1 waves."], convert="auto"); assert seen[2][0] == ["@Image1 waves."] and "'references'" in told()[0]
helper = '{"global_caption": {"core_caption": "@Ref12 waves."}, "shot_timeline": [{"description": "x"}]}'
One, Several = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeTextEncode"], nodes.NODE_CLASS_MAPPINGS["MAGI2HomeTextEncodeSeveral"]
Several.hidden = type("Hidden", (), {"unique_id": None})                                 # as ComfyUI does before a call
made, = One().encode("q", helper, gap, convert="auto")
assert seen[3][0][0].startswith("# global_caption\n\ncore_caption:ref_3 waves.\n") and not told() and made.get("prompt").startswith("# global_caption\n\ncore_caption:@Ref12")
Several.execute("q", {"prompts": "2", "prompt_1": helper, "prompt_2": "<image_1> and @图片2"}, gap, convert="auto")
assert seen[4][0] == [seen[3][0][0], "figure_1 and figure_2"] and not told()
# without 'convert', as in a workflow from before 2.9.0: the text goes in as it did, and the encoded one that was kept is another
old = [helper, "<image_1> [Image 1] @img1 让ref_3走 @Image1 @Ref12 ref_3"]
One().encode("q", old[0], gap); Several.execute("q", {"prompts": "2", "prompt_1": old[0], "prompt_2": old[1]}, gap)
assert seen[5][0] == [helper.replace("@Ref12", "@Ref3")] and seen[6][0] == [seen[5][0][0], "<image_1> [Image 1] @img1 让ref_3走 @Image1 @Ref3 ref_2"]; told()
KT = importlib.import_module(R.__name__.replace("references", "kept_texts")); KT_encoder = os.path.join(ROOT, "pyproject.toml")
assert len(set(KT.paths(KT_encoder, [seen[3][0][0], seen[5][0][0]], gap.groups, "cpu", "x"))) == 2
for C_ in (One.INPUT_TYPES()["optional"], Several.INPUT_TYPES()["optional"]):
    assert "convert" in C_ and C_["convert"][1]["default"] == "auto" and C_["convert"][1]["advanced"]

# as many as MAGI-2 takes: 50 pictures, 10 videos, 10 sounds. The order is that of the inputs, and every kind counts for itself. One more: a line, no stop
short, tone = picture(n=25), sound(2)
mixed = {f"ref_{i}": short if i % 7 == 3 else tone if i % 7 == 5 else picture(i / 80) for i in range(1, 71)}
many = M.gather(mixed); assert [kinds(many).count(k) for k in ("image", "video", "audio")] == [50, 10, 10] and not many.shown
kept, T._look = T._look, lambda group: (group.kind, [])
text = []
T.request(lambda t, **_: text.append(t) or {"input_ids": [] if t.startswith("<|image_pad") else [ord(c) for c in t]}, "@Image50 @Video10 @Audio10 @Ref70", many.groups); T._look = kept
table = [line.split(": ")[0] for line in "".join(text).split("\n") if line.startswith("ref_")]
count = dict.fromkeys(("image", "video", "audio"), 0); want = []
for i, k in enumerate(kinds(many), 1):
    count[k] += 1; want.append(f"ref_{i} / {'figure' if k == 'image' else k}_{count[k]}")
assert table == want and len(table) == 70 and any("figure_50 video_10 audio_10 ref_70" in t for t in text), table
told(); R.check(many.groups); assert not told()
E.encode_prompts("q", ["@Image51 @Image52"], None, M.gather({**mixed, "ref_71": a}), convert="auto")
assert told() == ["MAGI-2 was made for at most 50 references of the kind image, and these are 51. Trying anyway.", "The prompt names @Image52, but nothing is connected there."] and seen[-1][0] == ["figure_51 figure_52"]
frames = M.gather({"ref_1": picture(n=30), "ref_2": a}, fps=10.)
assert kinds(frames) == ["video", "image"] and frames.groups[0].video_fps == 10 and not told()
assert kinds(M.gather({"ref_1": picture(n=3), "ref_2": film}, several_pictures=M.EACH)) == ["image"] * 3 + ["video"] and told() == ["References: in the prompt, write ref_1 to ref_3 for the input ref_1, ref_4 for the input ref_2."]
said = []
mixed = M.gather({"ref_1": b}, chain, say=said.append)
assert kinds(mixed) == ["image", *kinds(chain)] and mixed.groups[0].image[0, 0, 0] == b[0, 0, 0, 0].mul(255).round() and said == ["The references of the other node are ref_2 to ref_5 in the prompt"]
assert kinds(Old().add(all_, image=a)[0]) == [*kinds(all_), "image"] and same(M.gather({}, chain), chain)
long = M.gather({"ref_1": sound(40)}, too_long="cut"); assert long.groups[0].audio.seconds == 30 and M.gather({"ref_1": sound(40)}).groups[0].audio.seconds == 40
assert M.gather({}).groups == () and told() == ["References: none, because nothing is connected to the node."] and Old().add()[0].groups == () and told()      # the clip is made without
nothing = importlib.import_module(Old.__module__).MAGI2HomeEncodeReferences().encode(M.gather({}), None)[0]; assert R.count(nothing) == 0 and told()

# what the clip takes from each: a line before every prompt, with the numbers that the model counts, and nothing without a choice
K = importlib.import_module(Old.__module__.removesuffix(".engine.inputs") + ".engine.take")
said = []
chosen = M.gather({"ref_1": film, "ref_3": a, "ref_4": b}, take={"take": "choose", "ref_1": "camera and cuts", "ref_2": "place", "ref_3": "person", "ref_4": "as written"}, say=said.append)
want = [f"ref_1: {K.LINES['camera and cuts']}", f"ref_3: {K.LINES['person']}"]
assert K.lines(chosen) == want and said == [f"In front of the prompt: {line}" for line in want]
seen.clear()
E.encode_prompts("q", ["cut \ud83d", "whole \U0001f600\r\n"]); assert seen[0][0] == ["cut \ufffd", "whole \U0001f600\r\n"], seen; seen.clear()      # half an emoji
E.encode_prompts("q", ["The woman from ref_3 waits.", " "], None, chosen)
assert seen[0][0] == [f"{want[0]}\nref_2: {K.LINES['person']}\n\nThe woman from ref_2 waits.", " "] and not told()
for none in (None, {"take": None}, {"take": "as written"}, {"take": "choose", "ref_1": "as written"}):
    assert K.written("ref_1", M.gather({"ref_1": a}, take=none)) == "ref_1"
both = M.gather({"ref_1": b}, M.gather({"ref_1": a}, take={"ref_1": "place"}), take={"ref_1": "person"})             # each node has its own choices
assert K.lines(both) == [f"ref_1: {K.LINES['person']}", f"ref_2: {K.LINES['place']}"]
assert K.lines(Old().add(both, image=a)[0]) == K.lines(both)

# as ComfyUI calls it: the inputs that a prompt names arrive as one
C = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeReferences"]
kind = C.INPUT_TYPES()
grown = kind["required"]["refs"][1]["template"]
assert grown["names"][:2] == ["ref_1", "ref_2"] and len(grown["names"]) == 100 and next(iter(grown["input"]["required"].values()))[0] == "IMAGE,VIDEO,AUDIO", grown
assert kind["required"]["too_long"][1]["default"] == "whole" and "references" in kind["optional"]
from comfy_api.latest._io import get_finalized_class_inputs, build_nested_inputs
flow = {"refs.ref_1": ["1", 0], "video_sound": False, "too_long": "whole", "several_pictures": "one video", "fps": 12.5}
asked, _, paths = get_finalized_class_inputs(kind, flow); assert not any(n.startswith("take") for n in (*asked["required"], *asked["optional"]))      # an old workflow
flow.update({"take": "choose", **{f"take.ref_{i}": "person" for i in range(1, 10)}})
asked, _, paths = get_finalized_class_inputs(kind, flow)
assert build_nested_inputs(flow, paths)["take"] == {"take": "choose", **{f"ref_{i}": "person" for i in range(1, 10)}}

# the time estimate counts it like the chain
load = lambda size: {"class_type": "LoadImage", "inputs": {"image": size}}
N._media = lambda graph, at, name: (832, 480, 60, 12.5, 4.8) if graph[at]["class_type"] == "LoadVideo" else (None, None, None, None, 5.) if graph[at]["class_type"] == "LoadAudio" else (900, 700, 1, None, None)
graph = {"1": load("a"), "2": {"class_type": "LoadVideo", "inputs": {"file": "b"}}, "3": {"class_type": "LoadAudio", "inputs": {"audio": "c"}}, "9": {"class_type": "MAGI2HomeEncodeReferences", "inputs": {"references": ["6", 0], "image_scale": .5, "video_scale": .5, "longest_side": 0, "video_fps": 12.5}},
         "4": {"class_type": "MAGI2HomeReference", "inputs": {"image": ["1", 0]}}, "5": {"class_type": "MAGI2HomeReference", "inputs": {"video": ["2", 0], "references": ["4", 0]}}, "6": {"class_type": "MAGI2HomeReference", "inputs": {"audio": ["3", 0], "references": ["5", 0]}}}
old = N._references(graph, "9")
new = N._references({**{k: graph[k] for k in "1239"}, "6": {"class_type": "MAGI2HomeReferences", "inputs": {"refs.ref_1": ["1", 0], "refs.ref_2": ["2", 0], "refs.ref_3": ["3", 0], "too_long": "whole", "video_sound": True}}}, "9")
assert old == new and (new["pictures"], new["videos"], new["sounds"], new["unread"]) == (1, 1, 1, 0), (old, new)
both = N._references({**graph, "7": {"class_type": "MAGI2HomeReferences", "inputs": {"refs.ref_1": ["1", 0], "references": ["6", 0]}}, "9": {**graph["9"], "inputs": {**graph["9"]["inputs"], "references": ["7", 0]}}}, "9")
assert both["pictures"] == 2 and both["videos"] == 1
# grey pictures, strips, and a video that would fill the RAM
I = importlib.import_module(Old.__module__)
for channels in (1, 2):
    grey = torch.full((1, 48, 64, channels), .5)
    assert (R.add(None, image=grey).groups[0].image == 128).all()
    for how in ("crop", "pad", "stretch"):
        seen = []; real, I.wan = I.wan, lambda vae, x: seen.append(x) or torch.zeros(48, 1, 2, 4)
        I.latent_frame("first_frame", grey, "vae", 64, 32, how, print); I.wan = real
        assert seen[0].shape == (1, 32, 64, 3)
for w, h in ((5000, 1), (1, 5000), (9000, 2)):
    for scale in (1., .05):
        assert min(R.fit_image(R.pictures(torch.rand(1, h, w, 3))[0], scale).shape[1:3]) >= 16 and len(R.border(w, h, scale, 0)) == 4


class Long:                                                          # ten minutes; only its first 30 s may be decoded
    def __init__(self, seconds=600.): self.seconds = seconds
    def get_duration(self): return self.seconds
    def get_dimensions(self): return 1920, 1080
    def get_frame_rate(self): return Fraction(30)
    def as_trimmed(self, start, seconds, strict_duration=False): return Long(seconds)
    def get_components(self):
        assert self.seconds == 30; return Types.VideoComponents(images=torch.zeros(900, 8, 8, 3), audio=None, frame_rate=Fraction(30))


real, S.free_ram_gb = S.free_ram_gb, lambda *a: 32.
told(); assert len(R.add(None, video=Long()).groups[0].video_frames) == 900 and "560 GB of RAM, and 32 GB are free" in told()[0]
S.free_ram_gb = lambda *a: 10000.
try:
    R.add(None, video=Long()); raise SystemExit("not decoded whole")
except AssertionError:
    pass                                                             # enough RAM: all of it, as before
S.free_ram_gb = real; told()
def moving(times):
    """A file whose pictures get brighter with their time. times: of the pictures, in ms."""
    import av, io, numpy as np
    out, ms = io.BytesIO(), Fraction(1, 1000)
    with av.open(out, "w", format="mp4") as f:
        s = f.add_stream("libx264"); s.width, s.height, s.pix_fmt, s.time_base, s.codec_context.time_base = 64, 64, "yuv420p", ms, ms
        for t in times:
            x = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 20 + t // 15, np.uint8), format="rgb24"); x.pts, x.time_base = t, ms; f.mux(s.encode(x))
        f.mux(s.encode())
    return InputImpl.VideoFromFile(out)
def seen_at(times):
    g = R.add(None, video=moving(times), own=False).groups[0]
    return [(float(x.mean()) - 20) * .015 for x in R.fit_video(g.video_frames, g.video_fps)[:33]]
for times, most in ((range(0, 3000, 40), .06), ([*range(0, 1500, 20), *range(1500, 3000, 100)], .14)):             # 25 fps; 50 and then 10: every movement at its real time
    at = seen_at(times); assert max(abs(a - i / 12.5) for i, a in enumerate(at)) < most, at
assert R._at_their_times(moving(range(0, 3000, 40)), 75, 25.) is None                       # an even rate: as before
print("one node for all references: the same as the old ones in a row, and the names on its inputs hold")
