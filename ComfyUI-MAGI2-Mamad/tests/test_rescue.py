"""A clip whose decoding fails is saved, can be loaded again and is decoded to the same numbers.
python tests/test_rescue.py COMFYUI, without a card"""
import asyncio, importlib, os, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
import comfy.cli_args
comfy.cli_args.args.cpu = True
import folder_paths, torch
import nodes as comfy_nodes
from comfy.latent_formats import Wan22
from comfy.model_management import InterruptProcessingException
assert asyncio.run(comfy_nodes.load_custom_node(ROOT)), "the nodes did not load"
R = sys.modules[comfy_nodes.NODE_CLASS_MAPPINGS["MAGI2HomeLoadLatent"].__module__]
A = importlib.import_module(R.__package__ + ".alisson"); Samples, Own = A.Samples, A.Own


def _held(path):
    raise PermissionError(13, "held")


with tempfile.TemporaryDirectory() as out:
    folder_paths.set_output_directory(out)
    clip = Samples.of(torch.randn(48, 5, 6, 8), torch.randn(60, 64), 12.5, still=2, lead=3)
    assert R.MAGI2HomeLoadLatent.INPUT_TYPES()["required"]["file"][0] == []
    try:
        with R.Rescue(clip): raise ValueError("no memory")
    except RuntimeError as e: said = str(e)
    names = R._names()[1]
    assert len(names) == 1 and "no memory" in said and names[0] in said and R.NODE in said, said
    print(said.replace(out, "output"))
    (back,), whole = R.MAGI2HomeLoadLatent().load(names[0])
    assert torch.equal(back[1], clip[1]) and (back.still, back.lead, back[2]) == (2, 3, 12.5) and (back[0] - clip[0]).abs().max() < 1e-5
    a, b = (Wan22().process_out(x[0][None]) for x in (clip, back))
    assert (a - b).abs().max() < 1e-5
    assert torch.equal(whole["samples"].unbind()[1][0].T, clip[1]) and (whole["magi2_still"], whole["magi2_lead"]) == (2, 3)
    # ComfyUI's own node reads the picture
    folder_paths.set_input_directory(os.path.join(out, R.FOLDER))
    assert torch.equal(comfy_nodes.LoadLatent().load(names[0])[0]["samples"], a)
    try:
        with R.Rescue(clip): raise InterruptProcessingException()
    except InterruptProcessingException: pass
    assert R._names()[1] == names                               # nothing is saved when the user stops it
    with R.Rescue(clip, risky=True) as r: assert len(R._names()[1]) == 2 and os.path.isfile(r.path)
    import safetensors.torch as T
    def half(tensors, path, **k):
        write(tensors, path, **k); os.truncate(path, 5000); raise OSError(28, "No space left on device")
    write, T.save_file = T.save_file, half
    try:
        with R.Rescue(clip): raise ValueError("the real error")
    except ValueError as e: assert str(e) == "the real error"
    T.save_file = write; assert R._names()[1] == names               # no half clip in the menu
    real, R.os.remove = os.remove, _held
    with R.Rescue(clip, risky=True) as r: pass                       # decoding worked: a file that can't be removed changes nothing
    R.os.remove = real; os.remove(r.path)
    assert R._names()[1] == names
    try:
        with R.Rescue(clip, risky=True): raise ValueError("x")
    except RuntimeError: pass
    assert len(R._names()[1]) == 2 and R._names()[1][0] > names[0]
    remove = os.remove
    def held(path): raise PermissionError("held by another program")
    os.remove = held
    with R.Rescue(clip, risky=True) as r: pass                       # the decoded clip counts, not the file beside it
    os.remove = remove; remove(r.path)
    import safetensors.torch
    whole_file, before = safetensors.torch.save_file, sorted(os.listdir(os.path.join(out, R.FOLDER)))
    def half(tensors, path, metadata=None): open(path, "wb").write(bytes(1000)); raise OSError(28, "No space left on device")
    safetensors.torch.save_file = half
    try:
        with R.Rescue(clip): raise ValueError("the real error")
    except ValueError: pass
    safetensors.torch.save_file = whole_file
    assert sorted(os.listdir(os.path.join(out, R.FOLDER))) == before, "half a file stays on the full disk"
    folder_paths.get_save_image_path = lambda *a: (_ for _ in ()).throw(OSError("disk full"))
    try:
        with R.Rescue(clip): raise ValueError("the real error")
    except ValueError as e: assert str(e) == "the real error"

# files of MAGI-2-ComfyUI (Alissonerdx), and a file for them
N = comfy_nodes.NODE_CLASS_MAPPINGS
with tempfile.TemporaryDirectory() as out:
    folder_paths = importlib.reload(folder_paths); folder_paths.set_output_directory(out); os.mkdir(f"{out}/magi2_saved")
    videos, sounds = [torch.randn(48, 5, 6, 8) for _ in range(2)], [torch.randn(60, 64) for _ in range(2)]
    theirs = dict(video_lat=videos[0], audio_lat=sounds[0], video_lats=videos, audio_lats=sounds, batch_size=2, fps=12.5, width=128, height=96, model_path={"path": "x"}, code_dir={"path": "x"}, guide_audio=None)
    torch.save(theirs, f"{out}/magi2_saved/clip_2026-12-30_10-00-00.magi2.pt")
    torch.save([videos[1], sounds[1], 25.0, {"path": "x"}], f"{out}/magi2_saved/clip_2026-12-30_11-00-00.magi2.pt")
    names = R.MAGI2HomeLoadLatent.INPUT_TYPES()["required"]["file"][0]
    assert names == ["magi2_saved/clip_2026-12-30_11-00-00.magi2.pt", "magi2_saved/clip_2026-12-30_10-00-00.magi2.pt"], names
    clips, latent = R.MAGI2HomeLoadLatent().load(names[1])
    assert len(clips) == 2 and all(torch.equal(c[0], v) and torch.equal(c[1], s) and c[2] == 12.5 for c, v, s in zip(clips, videos, sounds)) and latent["samples"].unbind()[0].shape == (2, 48, 5, 6, 8)
    (one,), _ = R.MAGI2HomeLoadLatent().load(names[0])
    assert torch.equal(one[0], videos[1]) and one[2] == 25
    N["MAGI2HomeSaveLatent"]().save([latent], ["fox/take"], format=["MAGI-2-ComfyUI"])
    made, = [n for n in R._names()[1] if "take" in n]
    data = torch.load(f"{out}/{made}", weights_only=True)
    assert set(theirs) - {"guide_audio"} <= set(data) and data["batch_size"] == 2 and (data["video_lats"][1] - videos[1]).abs().max() < 1e-5 and data["width"] == 128 and out not in str(data["model_path"])
    own = Own(torch.randn(1, 8000), 8000, 0., sounds[0][:9])
    kept = R.load_theirs(os.path.relpath(R.save_theirs([Samples.of(videos[0], sounds[0], 12.5, own=own)], "sound"), out).replace(os.sep, "/"))[0].own
    assert kept.wave.shape == (2, 44100) and torch.equal(kept.latent, own.latent)
    N["MAGI2HomeSaveLatent"]().save([latent], ["take"])
    assert R._names()[1][0].startswith("take"), R._names()
    # a file that would run code, a broken one, another one
    class Bad:
        def __reduce__(self): return os.mkdir, (f"{out}/ran",)
    torch.save(dict(video_lat=Bad()), f"{out}/magi2_saved/bad.magi2.pt"); open(f"{out}/magi2_saved/cut.magi2.pt", "wb").write(b"PK12"); torch.save(dict(video_lat=torch.zeros(3), audio_lat=torch.zeros(3), fps=1), f"{out}/magi2_saved/other.magi2.pt")
    for name in ("bad", "cut", "other"):
        try: R.MAGI2HomeLoadLatent().load(f"magi2_saved/{name}.magi2.pt")
        except ValueError as e: print(e)
        else: raise AssertionError(name)
    assert not os.path.exists(f"{out}/ran")
print("a failed decoding saves the clip, and it can be loaded again")
