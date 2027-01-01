"""Save Clip takes the pictures straight out of Decode: the same file as before, less RAM, and every other node still gets its IMAGE.
python tests/test_film.py COMFYUI [seconds width height], without a card. With numbers: also the time and RAM of both ways, with a made-up decoder"""
import asyncio, copy, hashlib, importlib, json, os, subprocess, sys, tempfile, threading, time
from types import SimpleNamespace as N
ROOT, COMFY, SIZE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1]), [int(x) for x in sys.argv[2:5]]
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
import comfy.cli_args
comfy.cli_args.args.cpu = True
import folder_paths, numpy as np, torch
import nodes as comfy_nodes
from comfy import model_management as mm
from comfy.ldm.wan.vae2_2 import WanVAE
assert asyncio.run(comfy_nodes.load_custom_node(ROOT)), "the nodes did not load"
Decode, Save = (comfy_nodes.NODE_CLASS_MAPPINGS[x] for x in ("MAGI2HomeDecode", "MAGI2HomeSaveClip"))
package = sys.modules[Save.__module__].__package__
film, frames, save, ear = (importlib.import_module(f"{package}.engine.{x}") for x in ("film", "frames", "save", "ear_vae"))
Samples = importlib.import_module(package + ".engine.alisson").Samples
main = sys.modules[package + ".nodes"]
main._part = lambda *a: "made up"
ear.decode = lambda file, stats, sound, device, interrupt=None: torch.sin(torch.arange(len(sound) * 1024) * .05).expand(1, 2, -1) * .3
torch.manual_seed(1); torch.set_num_threads(4)


def graph(more=None, **settings):
    return {"1": {"class_type": "MAGI2HomeDecode", "inputs": {"samples": ["9", 0]}},
            "2": {"class_type": "MAGI2HomeSaveClip", "inputs": {"images": ["1", 0], "audio": ["1", 1], "fps": ["1", 2], "while_decoding": True, **settings}}, **(more or {})}


def run(clip, vae, at_once=True, clean=False, **settings):
    """Both nodes -> (path, images, details)"""
    g = graph(while_decoding=at_once)
    (images,), (audio,), (fps,) = Decode().decode([clip], [vae], clean_cuts=[clean], graph=[g], me=["1"])
    values = dict(codec="H.264", quality="high", fits_discord=False, filename_prefix="t", ten_bit=False, sound="AAC", keep_workflow=True, show_settings="off", while_decoding=at_once) | settings
    ui = Save().save(images, fps, audio=audio, graph=g, extra={"workflow": {"x": "#;=\\é"}}, me="2", **values)["ui"]
    return os.path.join(folder_paths.get_output_directory(), ui["images"][0]["filename"]), images, ui["magi2_saved"][0]


def streams(path):
    """The encoded packets with their times, the decoded sound, and what the file says about itself."""
    ask = lambda *a: subprocess.check_output(a)
    packets = ask("ffmpeg", "-v", "error", "-i", path, "-map", "0", "-c", "copy", "-f", "framemd5", "-")
    pcm = ask("ffmpeg", "-v", "error", "-i", path, "-map", "0:a", "-f", "s16le", "-")
    info = json.loads(ask("ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path))
    about = [{k: v for k, v in s.items() if k in ("codec_name", "codec_tag_string", "pix_fmt", "nb_frames", "start_time", "duration", "color_space", "color_primaries", "color_transfer", "r_frame_rate", "bit_rate")} for s in info["streams"]]
    tags = info["format"]["tags"]
    return packets, hashlib.sha256(pcm).hexdigest(), about, {k: json.loads(tags[k]) for k in ("prompt", "workflow") if k in tags}


asked = film.straight
assert asked(graph(), "1") and not asked(None, "1") and not asked(graph(while_decoding=False), "1") and not asked(graph(while_decoding=["5", 0]), "1")
assert not asked(graph({"3": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}}}), "1"), "a second node wants the pictures"
assert not asked({k: v | {"class_type": "SaveVideo"} if k == "2" else v for k, v in graph().items()}, "1")
assert asked(graph({"3": {"class_type": "SaveAudio", "inputs": {"audio": ["1", 1]}}}), "1")

with torch.inference_mode(), tempfile.TemporaryDirectory() as out:
    folder_paths.set_output_directory(out)
    # a tensor for everybody
    real, made = torch.rand(5, 8, 6, 3), []
    fresh = lambda: film.Later(real.shape, lambda: made.append(1) or real.clone(), None)
    x = fresh()
    assert isinstance(x, torch.Tensor) and torch.is_tensor(x) and x.shape == real.shape and len(x) == 5 and x.ndim == 4 and x.dtype == torch.float32 and x.device.type == "cpu"
    assert x.numel() * x.element_size() == real.nbytes and hash(x) and "not decoded" in repr(x) and x.waits() and not made
    uses = [lambda x: x[1:3], lambda x: x.clone(), lambda x: x.numpy(), lambda x: np.asarray(x), lambda x: x.cpu().numpy(), lambda x: torch.cat([x, x]), lambda x: torch.stack([f for f in x]), lambda x: x * 2, lambda x: 1 - x,
            lambda x: x.movedim(-1, 1), lambda x: torch.nn.functional.interpolate(x.movedim(-1, 1), scale_factor=2), lambda x: copy.deepcopy(x), lambda x: x.to(torch.float16), lambda x: x.reshape(-1, 3), lambda x: x[..., :3].mean(),
            lambda x: x.permute(0, 3, 1, 2).contiguous(), lambda x: torch.from_numpy(np.clip(255. * x.cpu().numpy(), 0, 255).astype(np.uint8)), lambda x: [f.shape for f in x], lambda x: x.data, lambda x: x.max().item(), lambda x: x.tolist()]
    for i, use in enumerate(uses):
        made.clear()
        x = fresh()
        a, b = use(x), use(real)
        assert (torch.equal(a, b) if isinstance(b, torch.Tensor) else np.array_equal(a, b)) and len(made) == 1 and not isinstance(a, film.Later), i
    x = fresh(); x[0] = 0.; x.mul_(.5)
    assert x[0].sum() == 0 and torch.equal(x[1], real[1] * .5), "changes stay"

    model = WanVAE(dim=16, dec_dim=16, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_downsample=[False, True, True]).eval()
    for p in model.parameters(): p.copy_(torch.randn_like(p) * .05)
    mm.load_models_gpu = lambda *a, **k: None
    room = [1e15]
    vae = N(first_stage_model=model, latent_channels=48, vae_dtype=torch.float32, device=torch.device("cpu"), patcher=N(get_free_memory=lambda d: room[0]), disable_offload=False, vae_output_dtype=lambda: torch.float32,
            throw_exception_if_invalid=lambda: None, process_output=lambda x: x.add_(1.).div_(2.).clamp_(0., 1.))
    z = torch.randn(1, 48, 5, 6, 8)
    usual = frames.decode(vae, z)[0]
    for deep in (False, True):
        old = np.rint(np.clip(usual.numpy(), 0, 1) * np.float32(65535 if deep else 255)).astype("<u2" if deep else "u1")
        for first, last in ((0, None), (3, 15), (1, 2), (0, 1)):
            got = np.concatenate(list(frames.pieces(vae, z, deep, first, last)))
            assert got.dtype == old.dtype and np.array_equal(got, old[first:last]), (deep, first, last)

    clip = Samples.of(torch.randn(48, 5, 6, 8), torch.randn(60, 64), 12.5, still=2, lead=1)
    for settings in ({}, dict(codec="H.265", ten_bit=True, sound="lossless"), dict(codec="ProRes", sound="lossless"), dict(quality="small")):
        (a, before, said_a), (b, after, said_b) = run(clip, vae, False, **settings), run(clip, vae, True, **settings)
        assert type(before) is torch.Tensor and isinstance(after, film.Later) and after.waits() and after.shape == before.shape == (14, 96, 128, 3), "the pictures were never in RAM together"
        one, two = streams(a), streams(b)
        assert one[:3] == two[:3], (settings, one[2], two[2])
        assert two[3]["workflow"] == {"x": "#;=\\é"} and two[3]["prompt"]["2"]["inputs"]["while_decoding"] is True
        assert torch.equal(after[2:4], before[2:4]), "another node afterwards"
        print(settings, said_a, "|", said_b)
    # Discord and the line: decoded once, kept with 8 bits
    count, whole = [], frames.pieces
    frames.pieces = lambda *a, **k: count.append(1) or whole(*a, **k)
    for settings in (dict(fits_discord=True), dict(show_settings="on"), dict(show_settings="on", codec="ProRes")):
        count.clear()
        (a, _, _), (b, after, _) = run(clip, vae, False, **settings), run(clip, vae, True, **settings)
        assert streams(a)[:3] == streams(b)[:3] and after.waits() and count == [1], settings
    frames.pieces = whole
    # a cut whose pictures show both shots: cleaned the same way, both ways
    real, say, told = frames.stream, main._say, []
    main._say = lambda node: lambda line: told.append((node, line))
    cloud = lambda: torch.nn.functional.interpolate(torch.rand(1, 3, 6, 8), (96, 128), mode="bicubic")[0].clamp(0, 1)
    one, two = cloud(), cloud()
    show = torch.stack([one] * 8 + [one * .6 + two * .4] + [two] * 8, 1)[None] * 2 - 1
    frames.stream = lambda model, z: iter([show[:, :, :1], *show[:, :, 1:].split(4, 2)])
    a, b, c = run(clip, vae, False)[0], run(clip, vae, False, clean=True)[0], run(clip, vae, True, clean=True)[0]
    assert streams(b)[:3] == streams(c)[:3] and streams(a)[0] != streams(b)[0] and [node for node, _ in told] == ["1", "1"] and told[0][1].startswith("1 cut cleaned"), told
    frames.stream, main._say = real, say
    # the card is full in the middle, or something breaks: the usual way takes over
    whole = frames.stream
    for error in (torch.cuda.OutOfMemoryError("out of memory"), ValueError("something else")):
        calls = []
        def full(model, z):
            for i, x in enumerate(whole(model, z)):
                if i == 2 and not calls: calls.append(1); raise error
                yield x
        frames.stream = full
        for settings in ({}, dict(show_settings="on")):
            calls.clear()
            frames.stream = whole; a = run(clip, vae, False, **settings)[0]; frames.stream = full
            b, after, _ = run(clip, vae, True, **settings)
            assert streams(a)[:3] == streams(b)[:3] and not after.waits() and calls, settings
    frames.stream = whole
    room[0] = 0
    b, after, _ = run(clip, vae, True)
    assert not after.waits(), "tiles need the whole clip"
    room[0] = 1e15
    # Stop leaves no file, no thread, no FFmpeg
    files = set(os.listdir(out))
    def stop(model, z):
        for i, x in enumerate(whole(model, z)):
            if i == 2: raise mm.InterruptProcessingException()
            yield x
    frames.stream = stop
    try: run(clip, vae, True); raise SystemExit("not stopped")
    except mm.InterruptProcessingException: pass
    frames.stream = whole
    assert set(os.listdir(out)) == files and not [t for t in threading.enumerate() if t.name == "magi2-save"]
    # an encoder that dies: its own message, no hanging
    (images,), (audio,), (fps,) = Decode().decode([clip], [vae], graph=[graph()], me=["1"])
    tool = os.path.join(out, "bad"); open(tool, "w").write("#!/bin/sh\necho broken >&2\nexit 1\n"); os.chmod(tool, 0o755)
    real_tool, save.ffmpeg = save.ffmpeg, lambda: tool
    try: save.write(out, images, fps, audio); raise SystemExit("no error")
    except RuntimeError as e: assert "broken" in str(e), e
    path, said = save.save(out, images, fps, audio); assert "without FFmpeg" in said and os.path.getsize(path), said              # the clip is there all the same
    save.ffmpeg = real_tool
    # no encoder on this card: the processor, and the node says so
    _, _, said = run(clip, vae, True, encoder="graphics card")
    print(said)
    print("the same file, with and without the pictures in RAM")

    if SIZE:
        seconds, width, height = SIZE
        T = -(-seconds * 25 // 4) + 1
        def quick(model, z):                                       # as long as a card needs: 90 ms per four pictures at 1280 x 720
            y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
            for i in range(z.shape[2]):
                start = time.time()
                n = 4 if i else 1
                yield torch.stack([torch.stack([torch.sin(x * .02 + (4 * i + j) * .1 + c) * torch.cos(y * .03 + c) for c in range(3)]) + .03 * torch.randn(3, height, width) for j in range(n)], 1)[None]
                time.sleep(max(0, .022 * n * width * height / 921600 - time.time() + start))
        frames.stream = quick
        clip = Samples.of(torch.zeros(48, T, height // 16, width // 16), torch.randn(int(seconds * 43.1), 64), 25.)
        page, me = os.sysconf("SC_PAGE_SIZE"), [0, True]
        rss = lambda: int(open("/proc/self/statm").read().split()[1]) * page / 1e9
        def look():
            while me[1]: me[0] = max(me[0], rss()); time.sleep(.02)
        threading.Thread(target=look, daemon=True).start()
        run(clip, vae, True)
        for codec in ("H.264", "H.265"):
            for at_once in (False, True):
                me[0] = base = rss(); start = time.time()
                path, images, _ = run(clip, vae, at_once, codec=codec)
                print(f"{codec} {'at once' if at_once else 'before '}  {time.time() - start:6.1f} s   {me[0] - base:5.2f} GB of RAM at most   {hashlib.md5(streams(path)[0]).hexdigest()}", flush=True)
                del images
