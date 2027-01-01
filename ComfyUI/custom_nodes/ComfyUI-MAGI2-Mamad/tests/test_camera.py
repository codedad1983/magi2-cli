"""'MAGI-2 Home Camera Move': the first frame is the picture itself, everything goes the way that the move says, near things farther than far ones, and the words get into the prompt.
python tests/test_camera.py            needs NumPy only
python tests/test_camera.py COMFYUI    and the node with it, without a card"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))
import numpy as np
import camera as C

W, H, N, FPS = 224, 128, 26, 12.5
plain = np.full((H, W, 3), .5, np.float32)
FAR, NEAR = (56, 40), (150, 80)                                      # x, y of two dots, one far away, one near
depth = np.zeros((H, W), np.float32)
for (x, y), color, near in ((FAR, (1, 0, 0), .1), (NEAR, (0, 1, 0), 1.)):
    plain[y - 5:y + 6, x - 5:x + 6], depth[y - 9:y + 10, x - 9:x + 10] = color, near


def dots(frame):
    """Where the red and the green dot are, and how large"""
    out = []
    for c in (0, 1):
        there = np.clip(frame[..., c] - frame[..., 1 - c] - .3, 0, 1)
        y, x = np.nonzero(there > 0)
        assert len(x), "a dot is gone"
        out.append((x.mean(), y.mean(), len(x)))
    return out


def last(move, picture=plain, **more):
    frames, known = zip(*C.film(picture, move, N, FPS, **{"distance": .6, "depth": depth, **more}))
    assert len(frames) == N and all(f.shape == (H, W, 3) and np.isfinite(f).all() and f.min() >= -1e-4 and f.max() <= 1.0001 for f in frames), move
    assert all(k.shape == (H, W) and k.min() >= -1e-4 and k.max() <= 1.0001 for k in known), move
    last.known = known
    return list(frames)


away = dots(plain)
for move in C.MOVES:
    frames = last(move)
    assert np.array_equal(frames[0], plain), move                    # what first_frame shows, bit for bit
    (rx, ry, rn), (gx, gy, gn) = [[b - a for a, b in zip(*pair)] for pair in zip(away, dots(frames[-1]))]
    way, sign = C.MOVES[move]
    if way in ("pan", "slide", "orbit"):                             # the camera goes right, so the picture goes left. An orbit turns against its own way: what is near goes left, what is far right
        assert gx * sign < -2 and (way == "orbit" or rx * sign < -2), (move, rx, gx)
    if way in ("slide", "crane"):
        assert max(abs(gx), abs(gy)) > 1.8 * max(abs(rx), abs(ry)), (move, rx, ry, gx, gy)
    if way == "pan":
        assert abs(gx - rx) < 12, (rx, gx)                       # only what the lens does
    if way == "orbit":
        assert rx * sign > 0, (move, rx)
    if way in ("tilt", "crane"):
        assert gy * sign > 2, (move, gy)
    if way == "push":
        assert gn * sign > 0 and gn * sign > rn * sign, (move, rn, gn)
    if move == C.STILL:
        assert all(np.array_equal(f, plain) for f in frames)
    if move == C.HANDHELD:
        assert not np.array_equal(frames[-1], plain) and abs(gx) < 12

flat = last("slide right", parallax=0.)[-1]
a, b = ([q[0] - p[0] for p, q in zip(away, dots(flat))])
assert abs(a - b) < 1, (a, b)                                        # a flat picture
guessed = last("slide right", depth=None)[-1]
a, b = ([q[0] - p[0] for p, q in zip(away, dots(guessed))])
assert b < a < 0, (a, b)                                             # without a depth picture, what is lower counts as nearer
backwards = last("push in", at=C.END)
assert np.array_equal(backwards[-1], plain) and not np.array_equal(backwards[0], plain) and dots(backwards[0])[1][2] < away[1][2]
trembling = last("push in", at=C.END, hand=1.)
assert np.array_equal(trembling[-1], plain)
one, two, three = (last("handheld", seed=s)[-1] for s in (1, 1, 2))
assert np.array_equal(one, two) and not np.array_equal(one, three)

# what was not in the picture: beside it, and behind what stands in front
for move, side in (("pan right", np.s_[:, -12:]), ("pan left", np.s_[:, :12]), ("slide right", np.s_[-20:, -4:]), ("tilt up", np.s_[:8]), ("pull back", np.s_[-6:])):
    last(move, depth=None, distance=1.)
    assert last.known[0].min() == 1 and last.known[-1][side].max() < .01 and last.known[-1][H // 2, W // 2] > .99, move
last("push in", depth=None)
assert min(k.min() for k in last.known) > .99
flat_back = np.full((H, W, 3), .5, np.float32); flat_back[40:100, 90:130] = 1, 0, 0
stands = np.zeros((H, W), np.float32); stands[40:100, 90:130] = 1
last("slide right", picture=flat_back, depth=stands, distance=1.)
assert last.known[-1][70, 60:130].min() < .3 and last.known[-1][20, 60:130].min() > .9       # the thing has moved to the left: what it hid can be seen now

# a finished clip: every frame from where the camera is at that moment
clip = np.zeros((N, H, W, 3), np.uint8)
for i in range(N):
    clip[i] = 100 + i
moved = last("pan right", picture=clip, depth=None)
assert np.array_equal(moved[0], clip[0].astype(np.float32) / 255) and all(abs(f.mean() * 255 - 100 - i) < .01 for i, f in enumerate(moved))
still = [f for f, _ in C.film((plain * 255).astype(np.uint8)[None].repeat(N, 0), "orbit left", N, FPS, depth=depth[None].repeat(N, 0))]
assert max(np.abs(a - b).max() for a, b in zip(still, (f for f, _ in C.film((plain * 255).astype(np.uint8).astype(np.float32) / 255, "orbit left", N, FPS, depth=depth)))) < 1e-6

# the way: waits, moves, rests
way = C.path(63, 12.5, 2., "steady", 1., 2.)
assert not way[:13].any() and abs(way[25] - 1) < 1e-9 and np.allclose(way[38:], 2) and np.all(np.diff(way) >= 0)
for name in C.EASINGS:
    way = C.path(63, 12.5, 1., name)
    assert way[0] == 0 and abs(way[-1] - 1) < 1e-9 and np.all(np.diff(way) >= 0), name
assert np.array_equal(C.path(1, 12.5), [0.]) and len(list(C.film(plain, "orbit left", 1, 12.5))) == 1
for move in C.MOVES:                                                 # as far as it goes: nothing breaks
    for shape in ((64, 112), (112, 64), (16, 256), (16, 16)):
        for d in (None, np.random.default_rng(1).random(shape).astype(np.float32), np.ones(shape, np.float32)):
            for frame, _ in C.film(np.random.default_rng(0).random((*shape, 3)).astype(np.float32), move, 3, 1., 3., hand=3., parallax=2., depth=d):
                assert frame.shape == (*shape, 3) and np.isfinite(frame).all() and frame.min() >= -1e-3 and frame.max() <= 1.001, (move, shape)

assert C.size_for(1920, 1080) == (896, 512) or C.size_for(1920, 1080)[0] % 16 == 0 and np.prod(C.size_for(1920, 1080)) <= C.AREA * 1.03
assert C.size_for(320, 176) == (320, 176) and C.size_for(1000, 1000, 1280, 720)[0] > C.size_for(1000, 1000, 1280, 720)[1] and C.size_for(1000, 1000, 0, 512) == (512, 512)
d = C.nearness(np.linspace(3, 9, 200).reshape(10, 20))
assert d[0, 0] == 0 and d[-1, -1] == 1 and C.nearness(np.linspace(3, 9, 200).reshape(10, 20), False)[0, 0] == 1 and (C.nearness(np.zeros((4, 4))) == .5).all()

# the words
assert C.words("push in") == "Slow push-in, the camera moves steadily forward." and C.words("still") == "Static camera, the camera stays still."
assert C.words("pan left", 1, 1, then_still=True) == "Fast pan, the camera turns quickly to the left. Then the camera stays still."
assert C.words("orbit right", hand=.5).endswith("around the subject. Handheld camera with a subtle drift.")
assert all(C.words(m, d, s).endswith(".") and "  " not in C.words(m, d, s) for m in C.MOVES for d in (.1, 1, 3) for s in (.5, 5, 30))
word = C.words("push in")
assert C.with_words("", word) == word
assert C.with_words("A fox in the snow. Audio: wind.", word) == f"A fox in the snow. {word} Audio: wind."
assert C.with_words("A fox.\n\nAudio: wind.\nMore.", word) == f"A fox. {word}\n\nAudio: wind.\nMore."
assert C.with_words("A fox. Slow tilt, the camera tilts up. Audio: wind.", word, ["Slow tilt, the camera tilts up."]) == f"A fox. {word} Audio: wind."
assert C.with_words("# global_layer\n\n## camera_cinematography\n\noverall_camera_style:Close-up.\n\n# dynamic_layer\nx", word) == f"# global_layer\n\n## camera_cinematography\n\noverall_camera_style:Close-up. {word}\n\n# dynamic_layer\nx"
assert C.with_words("# global_layer\n\ncontext:x\n\n# dynamic_layer\ny", word) == f"# global_layer\n\ncontext:x\n\n## camera_cinematography\n\noverall_camera_style:{word}\n\n# dynamic_layer\ny"

if len(sys.argv) > 1:
    import asyncio, importlib
    COMFY = os.path.abspath(sys.argv[1])
    sys.path[0] = COMFY; os.chdir(COMFY); sys.argv = ["main.py"]
    from comfy.cli_args import args
    args.cpu = True
    import tempfile
    import folder_paths
    folder_paths.set_temp_directory(tempfile.mkdtemp())
    import torch
    import nodes
    assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
    node = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeCameraMove"]
    picture = torch.rand(1, 360, 640, 3)
    for more in ({}, dict(depth=torch.rand(1, 90, 160, 3)), dict(depth=torch.rand(1, 360, 640), depth_colors="black is near"), dict(width=512, height=512, handheld=1.)):
        out = node().make(picture, "orbit left", 1., 2., "steady", "A fox. Audio: wind.", **more)
        video, text, _ = out["result"]
        parts = video.get_components()
        assert parts.images.shape[0] == 25 and float(parts.frame_rate) == 12.5 and parts.images.shape[1] % 16 == parts.images.shape[2] % 16 == 0 and "orbit" in text and text.endswith("Audio: wind."), parts.images.shape
        shown = out["ui"]["images"][0]
        assert os.path.getsize(os.path.join(folder_paths.get_temp_directory(), shown["filename"])) > 1000
        assert ("width" in more) == (parts.images.shape[1] == parts.images.shape[2])
    assert node().make(picture, "still", 1., 2., "steady", "As it is.", camera_words=False)["result"][1] == "As it is."
    refs = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeReferences"]
    R = sys.modules[refs.__module__]
    bundle = R.gather({"ref_1": video}, take={"ref_1": "camera and cuts"})
    assert bundle.groups[0].kind == "video" and bundle.groups[0].video_frames.shape[0] == 25 and bundle.groups[0].audio is None
    E = importlib.import_module(node.__module__.rsplit(".", 1)[0] + ".nodes_estimate")
    graph = {"1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}, "2": {"class_type": "PrimitiveFloat", "inputs": {"value": 2.}},
             "3": {"class_type": "MAGI2HomeCameraMove", "inputs": {"picture": ["1", 0], "seconds": ["2", 0], "width": 0, "height": 0, "fps": 12.5}},
             "4": {"class_type": "MAGI2HomeReferences", "inputs": {"refs.ref_1": ["3", 0]}}}
    E._media = lambda graph, at, name: (640, 360, 1, None, None)
    found = E._references(graph, "4")
    assert E._camera(graph, "3")[:3] == (*C.size_for(640, 360), 25) and found["videos"] == 1 and found["unread"] == 0 and found["tokens"] > 0, found
    graph.update({"5": {"class_type": "MAGI2HomeKSampler", "inputs": {"latent_image": ["3", 2], "steps": 8, "seed": 1}}, "6": {"class_type": "LoadVideo", "inputs": {"file": "a.mp4"}}})
    asked = lambda: tuple(E.find(graph)["clip"][k]["value"] for k in ("width", "height", "seconds", "fps", "steps"))
    big, size = (1920, 1080, 1, None, None), lambda graph, at, name: big if graph[at]["class_type"] == "LoadImage" else (1280, 720, 45, 30., None)
    E._media = size                                                  # the clip that begins with it: the shape of the picture, your own size, a finished clip's size and length
    assert asked() == (*C.size_for(1920, 1080), 2., 12.5, 8), asked()
    graph["3"]["inputs"].update(width=1280, height=720); assert asked()[:2] == (1280, 720), asked()
    graph["3"]["inputs"].update(picture=["6", 0], width=0, height=0); assert asked()[:3] == (1280, 720, 1.52), asked()
    graph["3"]["inputs"]["picture"] = ["1", 0]
    E._media = lambda graph, at, name: None                          # the picture isn't there yet
    assert E._references(graph, "4")["unread"] == 1 and asked()[:2] == (896, 512)
print("all moves go their way, the first frame is the picture, the words are in the prompt")
