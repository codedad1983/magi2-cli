"""On a card, at most two minutes: is the file of 'while_decoding' the same as before, how much time and RAM does it save, and how good is the card's own encoder?
python tests/film_card.py COMFYUI wan2.2_vae.safetensors ear_vae.pyt CLIP.latent"""
import asyncio, hashlib, importlib, os, subprocess, sys, tempfile, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY, VAE, EAR, LATENT = map(os.path.abspath, sys.argv[1:5])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
import folder_paths, torch
import nodes as comfy_nodes
import comfy.sd, comfy.utils
assert asyncio.run(comfy_nodes.load_custom_node(ROOT)), "the nodes did not load"
Decode, Save = (comfy_nodes.NODE_CLASS_MAPPINGS[x] for x in ("MAGI2HomeDecode", "MAGI2HomeSaveClip"))
package = sys.modules[Save.__module__].__package__
film, save, alisson, main = (importlib.import_module(f"{package}.{x}") for x in ("engine.film", "engine.save", "engine.alisson", "nodes"))
part = main._part
main._part = lambda name, *a: EAR if name == "ear_vae.pyt" else part(name, *a)
rss = lambda: int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
most = [0.]
def look():
    while True: most[0] = max(most[0], rss()); time.sleep(.02)
threading.Thread(target=look, daemon=True).start()
picture = lambda path: hashlib.md5(subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v", "-c", "copy", "-f", "framemd5", "-"])).hexdigest()[:12]

with torch.inference_mode(), tempfile.TemporaryDirectory() as out:
    folder_paths.set_output_directory(out)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE))
    from comfy.latent_formats import Wan22
    f = comfy.utils.load_torch_file(LATENT)                       # a clip of Decode's rescue or of Scenes
    video = Wan22().process_in(f["latent_tensor"])[0]
    large = torch.nn.functional.interpolate(video.float(), (45, 80), mode="bilinear")       # as large as 1280 x 720
    clip, clip_own = (alisson.Samples.of(v, f["magi2_sound"], 12.5) for v in (large, video))
    print(torch.cuda.get_device_name(), tuple(clip[0].shape), clip[2], "fps", flush=True)
    for decoding in ("auto", "same as before"):
        for n, at_once in enumerate((False, False, True, False, True)):       # the first one warms up
            g = {"1": {"class_type": "MAGI2HomeDecode", "inputs": {}}, "2": {"class_type": "MAGI2HomeSaveClip", "inputs": {"images": ["1", 0], "while_decoding": at_once}}}
            most[0] = base = rss(); torch.cuda.reset_peak_memory_stats(); start = time.time()
            (images,), (audio,), (fps,) = Decode().decode([clip], [vae], decoding=[decoding], graph=[g], me=["1"])
            middle = time.time()
            ui = Save().save(images, fps, "H.264", "high", False, "t", False, "AAC", True, audio=audio, while_decoding=at_once, graph=g, me="2")["ui"]
            end = time.time()
            path = os.path.join(out, ui["images"][0]["filename"])
            print(f"RESULT {decoding:14} {'warm up' if n == 0 else 'at once' if at_once else 'before '} {end - start:6.2f} s (Decode {middle - start:5.2f}, Save {end - middle:5.2f})  RAM +{most[0] - base:5.2f} GB  "
                  f"card {torch.cuda.max_memory_allocated() / 1e9:5.2f} GB  {len(images)} frames {picture(path)} {ui['magi2_saved'][0]}{' WHOLE' if at_once and not images.waits() else ''}", flush=True)
            if n < 4: del images
        del images
    (images,), *_ = Decode().decode([clip_own], [vae], decoding=["auto"])
    kept = film.numbers(images, False)
    del images
    # the card's encoder beside the processor's, both against the pictures themselves
    some = kept[:100]
    raw = os.path.join(out, "raw.rgb"); some.tofile(raw)
    h, w = some.shape[1:3]
    size = lambda p: os.path.getsize(p) / 1e6
    def ssim(path):
        text = subprocess.run(["ffmpeg", "-nostdin", "-i", path, "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}", "-framerate", "25", "-i", raw,
                               "-lavfi", "[1:v]scale=out_color_matrix=bt709,format=yuv420p[b];[0:v]format=yuv420p,setpts=N/25/TB[a];[b]setpts=N/25/TB[c];[a][c]ssim", "-f", "null", "-"], capture_output=True, text=True).stderr
        return next(line.split("All:")[1] for line in text.splitlines() if "All:" in line)
    for codec in ("H.264", "H.265"):
        for quality, (crf, _) in list(save.QUALITY.items())[1:]:
            start = time.time(); path, said = save.save(out, some_ := torch.from_numpy(some).float().div(255), 25., codec=codec, quality=quality); print(f"RESULT processor {codec} CRF {crf}: {size(path):6.2f} MB  SSIM {ssim(path)}  {time.time() - start:.1f} s", flush=True)
        for q in (14, 18, 22, 26):
            save.QUALITY["test"] = (q, 0)
            start = time.time(); path, said = save.save(out, some_, 25., codec=codec, quality="test", card=True); print(f"RESULT card      {codec} {q}: {size(path):6.2f} MB  SSIM {ssim(path)}  {time.time() - start:.1f} s  {said}", flush=True)
