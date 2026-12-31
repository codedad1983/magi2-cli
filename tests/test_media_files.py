"""`files` of 'MAGI-2 Home References': pictures, videos and sounds by path, their numbers, what a saved clip says about them, and the tiny decoder of the preview in its places.
python tests/test_media_files.py COMFYUI, without a card and without weights"""
import asyncio, importlib, json, os, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import av, folder_paths, nodes, numpy as np, torch, wave
from PIL import Image
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
Node = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeReferences"]
base = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeReference"].__module__.removesuffix(".engine.inputs")
F, M, S, L, C, N, P, T = (importlib.import_module(f"{base}.{n}") for n in ("engine.media_files", "engine.many_references", "engine.settings", "engine.latent_file", "engine.scenes", "nodes_estimate", "engine.preview", "engine.trouble"))


def fails(text, *words):
    try:
        F.find(text)
    except S.SetupError as e:
        assert all(w in str(e) for w in words) and tmp not in str(e), e
        assert Node.validate_inputs(files=text) == str(e)
    else:
        raise AssertionError(text)


with tempfile.TemporaryDirectory() as tmp:
    tmp = os.path.realpath(tmp)
    folder_paths.set_input_directory(os.path.join(tmp, "input")); os.makedirs(os.path.join(tmp, "input"))
    far = lambda name: os.path.join(tmp, "far away", name)
    os.makedirs(far(""))
    Image.new("RGB", (64, 48), (255, 0, 0)).save(far("red one.png")); Image.new("RGB", (32, 32), (0, 0, 255)).save(os.path.join(tmp, "input", "blue.jpg"))
    with av.open(far("walk.mp4"), "w") as out:
        s = out.add_stream("mpeg4", rate=10); s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(30):
            out.mux(s.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 8, np.uint8), "rgb24")))
        out.mux(s.encode())
    with wave.open(far("voice.wav"), "wb") as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(16000); out.writeframes(b"\0\1" * 48000)
    open(far("notes.txt"), "w").write("x"); open(far("broken.png"), "w").write("x")

    text = f'"{far("red one.png")}"\n\n  {far("walk.mp4")}  \nblue.jpg\n{far("voice.wav")}'
    assert [k for k, _ in F.find(text)] == ["image", "video", "image", "audio"] and Node.validate_inputs(files=text) is True and Node.validate_inputs(files=None) is True and F.find("") == []
    said = []
    got = M.gather(F.add({"ref_1": torch.zeros(1, 8, 8, 3), "ref_2": None}, text, said.append))
    assert [g.kind for g in got.groups] == ["image", "image", "video", "image", "audio"] and got.groups[1].image[0, 0].tolist() == [255, 0, 0] and len(got.groups[2].video_frames) == 30 and round(got.groups[4].audio.seconds) == 3
    assert said[0] == "ref_2: the picture in line 1 of `files`" and len(said) == 4 and not any("away" in x or "red" in x for x in said)
    gap = M.gather(F.add({"ref_3": torch.zeros(1, 8, 8, 3)}, "blue.jpg")); assert gap.shown == (3, 4)                    # after the highest input
    before = Node.fingerprint_inputs(files=text); os.utime(far("voice.wav"), (1, 1)); assert Node.fingerprint_inputs(files=text) != before
    fails(far("gone.png"), "line 1", "gone.png", "was not found"); fails("blue.jpg\n" + far("notes.txt"), "line 2", "not a picture"); fails(far(""), "line 1"); fails("https://example.com/a.png", "line 1")
    try:
        F.add({}, far("broken.png")); raise AssertionError("a broken picture passed")
    except S.SetupError as e:
        assert "broken.png can't be read as a picture" in str(e) and tmp not in str(e), e

    # Windows: a stranger's workflow must not make this PC log in at a server
    import ntpath, types
    looked, true = [], F.os
    F.os = types.SimpleNamespace(name="nt", path=types.SimpleNamespace(join=ntpath.join, splitext=ntpath.splitext, basename=ntpath.basename, expanduser=ntpath.expanduser, isfile=lambda path: looked.append(path) or True))
    try:
        for bad in (r"\\srv\s\x.png", "//srv/s/x.png", r"\/srv\s\x.png", r"/\srv/s/x.png", r"\\?\UNC\srv\s\x.png", "//?/UNC/srv/s/x.png", r"\\.\UNC\srv\s\x.png", r"\\?\GLOBALROOT\Device\Mup\srv\s\x.png", r"\??\UNC\srv\s\x.png", r'"\\srv\s\x.png"'):
            for ask in (F.find, F.state, lambda text: F.add({}, text)):
                try:
                    ask("Z:\\a.png\n" + bad)
                except S.SetupError as e:
                    assert "line 2: network paths don't work here" in str(e), e
                else:
                    raise AssertionError(bad)
            assert "network paths" in Node.validate_inputs(files=bad) and set(looked) == {"Z:\\a.png"}, (bad, looked)
        good = [r"\\?\C:\x.png", "Z:\\x.png", "C:/x.png"]
        assert [path for _, path in F.find("\n".join(good))] == good
    finally:
        F.os = true

    # what goes into a clip: no full path, and the run's own workflow stays whole
    graph = {"1": {"class_type": F.NODE, "inputs": {"files": text, "fps": 12.5}}, "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": far("a.png")}}, "3": {"class_type": F.NODE, "inputs": {"files": ["2", 0]}}, "4": {"class_type": "X", "inputs": {"text": "/not/ours"}}}
    flow = {"workflow": {"nodes": [{"type": F.NODE, "widgets_values": [True, "whole", text]}, {"type": "PrimitiveStringMultiline", "widgets_values": [far("a.png")]}, {"type": "X", "widgets_values": ["/not/ours"]}],
                         "definitions": {"subgraphs": [{"nodes": [{"type": F.NODE, "widgets_values": {"files": "C:\\Users\\me\\a.png\nb.png"}}]}]}}}
    old = json.dumps([graph, flow])
    for a, b in (F.shared(graph, flow), (json.loads(L.workflow(graph, flow)["prompt"]), {"workflow": json.loads(L.workflow(graph, flow)["workflow"])}), (lambda m: (m["prompt"], {"workflow": m["workflow"]}))(C._metadata(graph, flow))):
        assert "away" not in json.dumps([a, b]) and "Users" not in json.dumps(b) and a["1"]["inputs"] == {"files": "blue.jpg", "fps": 12.5} and "/not/ours" in json.dumps(a) and "/not/ours" in json.dumps(b)
        assert b["workflow"]["definitions"]["subgraphs"][0]["nodes"][0]["widgets_values"]["files"] == "b.png"
    assert json.dumps([graph, flow]) == old
    plain = {"4": graph["4"]}; assert F.shared(plain, None)[0] is plain and F.shared(None, None) == (None, None)
    assert "red" not in T._short("files", far("red one.png"))

    # the time estimate sees them; a file outside of ComfyUI's folders is counted, but not opened for the page
    encode = {"class_type": "MAGI2HomeEncodeReferences", "inputs": {"references": ["1", 0]}}
    one = N._references({"1": {"class_type": F.NODE, "inputs": {"files": text}}, "9": encode}, "9")
    assert tuple(one[k] for k in ("pictures", "videos", "sounds", "unread", "unsized")) == (2, 1, 1, 2, 1), one

    # the tiny decoder: the best one, wherever it lies
    folder_paths.models_dir = os.path.join(tmp, "models"); os.makedirs(os.path.join(tmp, "models", "magi2")); os.makedirs(os.path.join(tmp, "models", "vae_approx")); os.makedirs(os.path.join(tmp, "models", "vae"))
    for kind in ("vae_approx", "vae"):
        folder_paths.folder_names_and_paths[kind] = ([os.path.join(tmp, "models", kind)], {".safetensors", ".pth"})
    folder_paths.folder_names_and_paths.pop("magi2", None)
    for place, name in (("vae", "taew2_2.safetensors"), ("vae_approx", "lighttaew2_2.safetensors"), ("magi2", "lighttaew2_2_v2.safetensors")):
        folder_paths.filename_list_cache.clear()
        file = os.path.join(tmp, "models", place, name); open(file, "w").close(); os.utime(os.path.dirname(file), (len(name), len(name)))
        assert P.tiny_decoder() == file, (P.tiny_decoder(), file)
print("files by path: numbers, errors, the estimate and saved clips are right, and the preview finds its decoder")
