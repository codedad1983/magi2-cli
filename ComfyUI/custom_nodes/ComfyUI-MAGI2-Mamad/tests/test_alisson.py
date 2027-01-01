"""The wires to the two other MAGI-2 packs, without them, without weights and without a card. python tests/test_alisson.py"""
import copy, importlib, logging, sys, types
from pathlib import Path
import torch
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(Path(__file__).parent.parent)]; sys.modules["magi2_pack"] = pack
A, S = (importlib.import_module("magi2_pack.engine." + name) for name in ("alisson", "settings"))

def fails(what, call):
    try: call()
    except (ValueError, KeyError) as e: assert what in str(e), e
    else: raise AssertionError("no message: " + what)

n, video, sound = torch.randn(7, 5120).bfloat16(), torch.randn(48, 5, 22, 40), torch.randn(60, 64)
t = A.Text.of([[n[None], {}]], ["a fox"])
for t in (t, copy.deepcopy(t)):
    assert torch.equal(t["text"], n) and t.get("texts") is None and t.get("prompt") == "a fox"                                        # Alisson's reading
    assert t.ndim == 2 and t.shape[1] == 5120 and torch.equal(t.to("cpu"), n)                                                         # mesmerlord's
    assert [x[0].shape for x in t] == [(1, 7, 5120)]                                                                                  # ComfyUI's
m = A.Text.of([[n[None], {A.TEXTS: [n, n[:3]]}]], ["a", "b"])
assert [len(x) for x in m.get("texts")] == [7, 3] and m["prompts"] == ["a", "b"]; assert m.ndim == 2 and len(m.to("cpu")) == 7 and "2 prompts came in" in S.told()[0]             # the first one, and a note
fails("texts", lambda: t["texts"])
s = A.Samples.of(video, sound, 12.5, still=2)
for s in (s, copy.deepcopy(s)):
    (a, b, fps, stats), = A.clips(s); assert a.shape == video.shape and fps == 12.5 and A.clips(s)[0].still == 2
    assert s["width"] == 640 and s["height"] == 352 and torch.equal(s["video_lats"][0], video) and s.get("nothing") is None
s = A.Samples.of(video, sound, 12.5, still=2, lead=1); large = torch.randn(48, 9, 46, 80)                                       # through Alisson's Refiner: twice the frames, a larger picture, the same sound
back = {**s, "video_lat": large, "video_lats": [large], "fps": s["fps"] * 2, "width": 1280, "height": 736}
(a, b, fps, stats), = found = A.clips(back); assert A.is_theirs(back) and torch.equal(a, large) and torch.equal(b, sound) and fps == 25 and (found[0].still, found[0].lead) == (4, 2)
two = dict(video_lat=video, audio_lat=sound, video_lats=[video, video + 1], audio_lats=[sound, sound + 1], batch_size=2, fps=25)
assert A.is_theirs(two) and not A.is_theirs({"samples": video}) and not A.is_theirs(s) and len(A.clips(two)) == 2 and torch.equal(A.clips(two)[1][0], video + 1)
assert A.clips(two)[0][2] == 25. and A.clips(two)[0].still == A.clips((video, sound, 12.5, "x"))[0].still == 0
# the user's own sound, both ways
wave, latent = torch.randn(1, 24000), torch.randn(20, 64); held = torch.cat([latent, torch.randn(40, 64)])
s = A.Samples.of(video, held, 12.5, own=A.Own(wave, 24000, .5, latent)); g = s.get("guide_audio")
assert g["waveform"].shape == (2, 22050 + 44100) and not g["waveform"][:, :22050].any() and g["waveform"][:, 22050:].any() and g["sample_rate"] == 44100 and torch.equal(g["latents"], latent) and "guide_audio" in {**s}
assert A.clips({**s})[0].own is s.own and copy.deepcopy(s).get("guide_audio")["waveform"].shape == g["waveform"].shape
assert "guide_audio" not in {**A.Samples.of(video, sound, 12.5, own=A.Own(wave, 24000, 0., latent))} and "guide_audio" not in {**A.Samples.of(video, sound, 12.5, own=False)}      # another sound since then
own = A.clips(dict(video_lat=video, audio_lat=held, fps=12.5, guide_audio=dict(latents=latent, waveform=g["waveform"], sample_rate=44100)))[0].own
assert own.still_in(held) and own.rate == 44100 and torch.equal(own.wave, g["waveform"]) and A.clips(two | {"guide_audio": None})[0].own is None
fails("without sound", lambda: A.clips(None))
warned = []; logging.getLogger("MAGI-2 Home").addFilter(lambda line: warned.append(line.getMessage()))
def graph(refs, latents, kind="MAGI2W4A8TextEncode", word="text"):
    g = {"1": dict(class_type="MAGI2W4A8ReferenceMedia", inputs={}), "2": dict(class_type=kind, inputs=dict(prompt="x", **({"references": ["1", 0]} if refs else {}))),
         "3": dict(class_type="Reroute", inputs={"": ["2", 0]}), "5": dict(class_type="MAGI2HomeSampler", inputs=dict(width=640, **{word: ["3", 0]}, **({"ref_latents": ["4", 0]} if latents else {})))}
    return g
for word in ("text", "positive"): A.references_wire(graph(1, 0, word=word), "5"); assert "this sampler gets none" in S.told()[0]             # said, not refused
warned.clear()
assert A.references_wire(graph(1, 1), "5") is None and A.references_wire(graph(0, 0), 5) is None and not warned
A.references_wire(graph(0, 1), "5"); assert "does not see" in warned[0]
assert A.references_wire(graph(1, 0, "SomeoneElsesWriter"), "5") is None and A.references_wire(None, "5") is None and A.references_wire({}, None) is None
def texts(*kinds, clip=None):
    g = {str(i): dict(class_type=k, inputs=dict(prompt="x", **({"text": [str(i + 1), 0]} if i + 1 < len(kinds) else {}))) for i, k in enumerate(kinds)}
    if clip: g["8"] = dict(class_type=clip, inputs={"clip_name": "x"}); g[str(len(kinds) - 1)]["inputs"]["clip"] = ["8", 1]
    return A.own_encoder(g, "0")
assert texts("MAGI2HomeSampler", "MAGI2HomeTextEncode") and texts("MAGI2HomeSampler", "Reroute", "MAGI2HomeTextEncodeSeveral") and texts("MAGI2HomeKSampler", "CLIPTextEncode", clip="MAGI2HomeForKSampler")
assert not (texts("MAGI2HomeKSampler", "CLIPTextEncode", clip="CLIPLoader") or texts("MAGI2HomeSampler", "MAGI2W4A8TextEncode") or texts("MAGI2HomeSampler") or A.own_encoder(None, None))
A.frame_size("first_frame", torch.zeros(48, 1, 22, 40), 640, 352); fails("640 x 352", lambda: A.frame_size("first_frame", torch.zeros(48, 1, 22, 40), 896, 512))
assert A.ids({"q": [[(5, 1.), (6, 1.)], [(7, 1.)]]}) == [5, 6, 7]; A.check_layer(-1); assert "layer -3" in S.told()[0]; A.check_layer(-3); assert not S.told()
print("ok")
